"""
Training script for token budget experiments.

Supports different reward functions via command-line arguments:
- reward_type: "excess_penalty", "absolute_penalty", "rl_no_penalty"
- alpha: penalty coefficient (for excess/absolute penalty)
- target_budget: target thinking token budget (for excess penalty)
"""

import asyncio
import sys
import time

import chz
from tinker_cookbook import cli_utils, model_info
from token_budget.token_budget_dataset import TokenBudgetGsm8kDatasetBuilder
from tinker_cookbook.rl import train

# Global state for progress tracking
_progress_start_time = None
_progress_initialized = False

def print_progress_header():
    """Print progress header."""
    global _progress_initialized
    if not _progress_initialized:
        print("\n" + "="*90)
        print("TOKEN BUDGET RL TRAINING - PROGRESS")
        print("="*90)
        print(f"{'Step':<6} {'Tokens':<10} {'Acc%':<7} {'Penalty':<10} {'Reward':<9} {'KL':<8} {'Time':<8}")
        print("-"*90)
        _progress_initialized = True

def print_progress(step: int, metrics: dict):
    """Print progress to console."""
    global _progress_start_time
    
    print_progress_header()
    
    if _progress_start_time is None:
        _progress_start_time = time.time()
    
    # Extract key metrics (with fallbacks)
    thinking_tokens = metrics.get("env/all/thinking_tokens", metrics.get("env/thinking_tokens", 0))
    accuracy = metrics.get("env/all/correct", metrics.get("env/correct", 0)) * 100
    penalty = metrics.get("env/all/token_penalty", metrics.get("env/token_penalty", 0))
    reward = metrics.get("env/all/reward/total", metrics.get("env/reward/total", 0))
    kl = metrics.get("kl/sample_train/mean", 0)
    elapsed = time.time() - _progress_start_time
    
    # Print progress line
    print(f"{step:<6} {thinking_tokens:<10.1f} {accuracy:<7.1f} {penalty:<10.4f} {reward:<9.4f} {kl:<8.5f} {elapsed:<8.1f}s")
    sys.stdout.flush()

# Monkey-patch ml_log.Logger to add progress printing
_original_log_metrics = None

def _patched_log_metrics(self, metrics, step):
    """Patched version that also prints progress."""
    print_progress(step, metrics)
    return _original_log_metrics(self, metrics, step)


def build_config_blueprint(
    batch_size: int = 128,
    group_size: int = 16,
    reward_type: str = "excess_penalty",
    alpha: float = 0.000975,
    target_budget: int = 500,
    dataset_limit: int | None = None,
) -> chz.Blueprint[train.Config]:
    """
    Build training config with token budget reward function.
    
    Args:
        batch_size: Problems per batch
        group_size: Attempts per problem (for GRPO)
        reward_type: "excess_penalty", "absolute_penalty", or "rl_no_penalty"
        alpha: Penalty coefficient (0.000975 = 20% penalty for typical excess)
        target_budget: Target thinking tokens (500 = conservative target from baseline)
        dataset_limit: Limit number of training problems (e.g., 2242 for 30% of 7473)
                      If None, uses full dataset
    
    Training size calculation (for dataset_limit=2242, batch_size=128, group_size=16):
        - Problems: 2,242 (30% of GSM8K train)
        - Steps: ceil(2242 / 128) = 18 steps
        - Rollouts per step: 128 × 16 = 2,048 rollouts
        - Total rollouts: 18 × 2,048 = 36,864 rollouts
        - Estimated time: ~6-8 hours (assuming ~12-15 min/step)
    """
    # Default model: Qwen3-8B (hybrid model with thinking support)
    model_name = "Qwen/Qwen3-8B"
    renderer_name = "qwen3"
    
    # Create dataset builder with system prompt to encourage thinking
    builder = TokenBudgetGsm8kDatasetBuilder(
        batch_size=batch_size,
        group_size=group_size,
        renderer_name=renderer_name,
        model_name_for_tokenizer=model_name,
        reward_type=reward_type,
        alpha=alpha,
        target_budget=target_budget,
        dataset_limit=dataset_limit,
        convo_prefix=[{
            "role": "system",
            "content": "You are a helpful math assistant. When solving problems, show your step-by-step reasoning inside <think></think> tags before providing your final answer."
        }],
    )
    
    return chz.Blueprint(train.Config).apply(
        {
            "model_name": model_name,
            "log_path": "/tmp/tinker-examples/token_budget/default",
            "dataset_builder": builder,
            "learning_rate": 4e-5,
            "max_tokens": 4096,  # Generous buffer for Qwen3-8B reasoning
            "eval_every": 0,  # No eval during training (faster)
        }
    )


def main(config: train.Config):
    """Run training with token budget rewards."""
    # Update log path based on actual reward config (unless explicitly set via CLI)
    builder = config.dataset_builder
    reward_type = builder.reward_type
    alpha = builder.alpha
    target_budget = builder.target_budget
    
    # Only auto-generate log path if not explicitly provided
    if config.log_path == "/tmp/tinker-examples/token_budget/default":
        dataset_suffix = f"_limit{builder.dataset_limit}" if builder.dataset_limit else ""
        config.log_path = f"/tmp/tinker-examples/token_budget/{reward_type}_alpha{alpha}_budget{target_budget}{dataset_suffix}"
    
    # Patch ml_log.Logger to add progress printing
    from tinker_cookbook.utils import ml_log
    global _original_log_metrics
    if _original_log_metrics is None:
        _original_log_metrics = ml_log.Logger.log_metrics
        ml_log.Logger.log_metrics = _patched_log_metrics
    
    # Run training
    try:
        asyncio.run(train.main(config))
    finally:
        # Restore original
        if _original_log_metrics is not None:
            ml_log.Logger.log_metrics = _original_log_metrics
            _original_log_metrics = None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Train token budget RL model. For 30% dataset (2,242 problems), "
                    "use: --dataset-limit 2242 --batch-size 128 --group-size 16 (≈18 steps)"
    )
    parser.add_argument("--batch-size", type=int, default=128,
                       help="Problems per batch (default: 128)")
    parser.add_argument("--group-size", type=int, default=16,
                       help="Attempts per problem for GRPO (default: 16)")
    parser.add_argument("--reward-type", type=str, default="excess_penalty",
                       choices=["excess_penalty", "absolute_penalty", "rl_no_penalty"],
                       help="Reward function type")
    parser.add_argument("--alpha", type=float, default=0.000975,
                       help="Penalty coefficient (default: 0.000975 = ~20%% penalty)")
    parser.add_argument("--target-budget", type=int, default=500,
                       help="Target thinking token budget (default: 500)")
    parser.add_argument("--dataset-limit", type=int, default=None,
                       help="Limit training problems (e.g., 2242 for 30%% of 7473). None = full dataset")
    args, remaining = parser.parse_known_args()
    
    # Print configuration summary
    if args.dataset_limit:
        num_steps = (args.dataset_limit + args.batch_size - 1) // args.batch_size
        rollouts_per_step = args.batch_size * args.group_size
        total_rollouts = num_steps * rollouts_per_step
        print(f"\n{'='*70}")
        print(f"Training Configuration:")
        print(f"  Problems: {args.dataset_limit} (limit applied)")
        print(f"  Batch size: {args.batch_size}")
        print(f"  Group size: {args.group_size}")
        print(f"  Steps: {num_steps}")
        print(f"  Rollouts per step: {rollouts_per_step:,}")
        print(f"  Total rollouts: {total_rollouts:,}")
        print(f"  Reward: {args.reward_type}, alpha={args.alpha}, budget={args.target_budget}")
        print(f"{'='*70}\n")
    
    blueprint = build_config_blueprint(
        batch_size=args.batch_size,
        group_size=args.group_size,
        reward_type=args.reward_type,
        alpha=args.alpha,
        target_budget=args.target_budget,
        dataset_limit=args.dataset_limit,
    )
    blueprint.make_from_argv(remaining)
    main(blueprint.make())

