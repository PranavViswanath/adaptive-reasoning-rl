"""
TokenBudgetMathEnv - Math environment with token-penalized rewards.

Extends MathEnv to add token counting and reward functions that penalize
excessive thinking tokens, enabling adaptive token allocation via RL.

Works with Qwen3 models which use <think></think> tags for reasoning.
"""

import logging
from typing import Literal

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.recipes.math_rl.math_env import MathEnv
from tinker_cookbook.rl.problem_env import StepResult
from tinker_cookbook.rl.types import Action

logger = logging.getLogger(__name__)

# Target budget for thinking tokens (will be calibrated from baseline)
DEFAULT_TARGET_BUDGET = 1500


def count_thinking_tokens(action: Action, renderer: renderers.Renderer) -> int:
    """
    Count tokens in thinking/reasoning blocks from the action.
    
    Works with Qwen3 <think></think> tags and DeepSeek thinking blocks.
    The renderer parses these into structured parts with type="thinking".
    
    Args:
        action: List of token IDs (the generated response)
        renderer: Renderer used to parse the response
        
    Returns:
        Number of tokens in thinking/reasoning blocks
    """
    # Parse response to extract thinking parts
    message, parse_success = renderer.parse_response(action)
    
    if not parse_success:
        return 0
    
    content = message.get("content", "")
    
    # If content is a string, no structured thinking blocks
    if isinstance(content, str):
        return 0
    
    # Count tokens in all thinking/analysis parts
    thinking_tokens = 0
    tokenizer = renderer.tokenizer
    
    for part in content:
        part_type = part.get("type", "")
        # Qwen3/DeepSeek use "thinking" type for <think> blocks
        if part_type == "thinking":
            thinking_text = part.get("thinking", "")
            tokens = tokenizer.encode(thinking_text, add_special_tokens=False)
            thinking_tokens += len(tokens)
    
    return thinking_tokens


class TokenBudgetMathEnv(MathEnv):
    """
    Math environment with token-penalized rewards for adaptive allocation.
    
    Extends MathEnv to add token counting and various reward functions:
    - Excess penalty: penalizes tokens above target budget
    - Absolute penalty: penalizes all thinking tokens
    - RL-no-penalty: baseline with only correctness reward
    
    NOTE: The convo_prefix is used by the parent class's initial_observation() method
    to prepend messages (e.g., system prompts, few-shot examples) before the problem.
    """
    
    def __init__(
        self,
        problem: str,
        answer: str,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        grader: Literal["sympy", "math_verify"] = "sympy",
        timeout: float = 1.0,
        reward_type: str = "excess_penalty",
        alpha: float = 0.01,
        target_budget: int = DEFAULT_TARGET_BUDGET,
    ):
        """
        Args:
            problem: Math problem text
            answer: Ground truth answer
            renderer: Renderer for the model
            convo_prefix: Optional conversation prefix (e.g., system prompt, few-shot examples)
            grader: Grading method ("sympy" or "math_verify")
            timeout: Timeout for grading
            reward_type: Type of reward function:
                - "excess_penalty": penalty = alpha * max(0, thinking_tokens - target_budget)
                - "absolute_penalty": penalty = alpha * thinking_tokens
                - "rl_no_penalty": no token penalty (baseline)
            alpha: Penalty coefficient
            target_budget: Target number of thinking tokens (for excess penalty)
        """
        super().__init__(problem, answer, renderer, convo_prefix, grader, timeout)
        self.reward_type = reward_type
        self.alpha = alpha
        self.target_budget = target_budget
    
    async def step(self, action: Action) -> StepResult:
        """
        Compute reward with token penalty.
        
        Reward structure:
        - Base: correctness (1.0 if correct, 0.0 if wrong)
        - Format: format_coef * (format_valid - 1)  [from parent class]
        - Token penalty: depends on reward_type
        """
        # Parse response
        message, parse_success = self.renderer.parse_response(action)
        content = renderers.get_text_content(message)
        
        # Check format and answer (from parent class)
        correct_format = float(parse_success) and float(self.check_format(content))
        correct_answer = float(self.check_answer(content))
        
        # Base reward: correctness + format
        base_reward = self.format_coef * (correct_format - 1) + correct_answer
        
        # Count thinking tokens
        thinking_tokens = count_thinking_tokens(action, self.renderer)
        
        # Compute token penalty based on reward type
        token_penalty = 0.0
        if self.reward_type == "excess_penalty":
            excess = max(0, thinking_tokens - self.target_budget)
            token_penalty = self.alpha * excess
        elif self.reward_type == "absolute_penalty":
            token_penalty = self.alpha * thinking_tokens
        elif self.reward_type == "rl_no_penalty":
            token_penalty = 0.0
        else:
            raise ValueError(f"Unknown reward_type: {self.reward_type}")
        
        # Total reward
        total_reward = base_reward - token_penalty
        
        # Log metrics (using ASCII-safe characters for Windows compatibility)
        from tinker_cookbook.utils import logtree
        logtree.log_text(f"Problem: {self.get_question()}")
        logtree.log_text(f"Response: {message.get('content', '')}")
        logtree.log_text(f"Reference Answer: {self.get_reference_answer()}")
        logtree.log_text(
            f"Format: {'OK' if correct_format else 'FAIL'}, "
            f"Correct: {'OK' if correct_answer else 'FAIL'}, "
            f"Thinking tokens: {thinking_tokens}, "
            f"Token penalty: {token_penalty:.4f}, "
            f"Total reward: {total_reward:.4f}"
        )
        
        return StepResult(
            reward=total_reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),  # Empty for episode end
            next_stop_condition=self.stop_condition,
            metrics={
                "format": correct_format,
                "correct": correct_answer,
                "thinking_tokens": thinking_tokens,
                "token_penalty": token_penalty,
                "base_reward": base_reward,
            },
        )

