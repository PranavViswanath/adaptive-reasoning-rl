"""
Dataset builder for token budget experiments using TokenBudgetMathEnv.
"""

from functools import partial
from typing import Literal, cast

import chz
from datasets import Dataset, load_dataset

from tinker_cookbook import renderers
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDataset, extract_gsm8k_final_answer
from token_budget.token_budget_env import TokenBudgetMathEnv
from tinker_cookbook.rl.problem_env import ProblemGroupBuilder
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer


class TokenBudgetGsm8kDataset(RLDataset):
    """
    GSM8K dataset using TokenBudgetMathEnv for token-penalized rewards.
    """
    
    def __init__(
        self,
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        split: Literal["train", "test"] = "train",
        seed: int = 0,
        reward_type: str = "excess_penalty",
        alpha: float = 0.01,
        target_budget: int = 1500,
        dataset_limit: int | None = None,
    ):
        """
        Args:
            batch_size: Number of problems per batch
            group_size: Number of attempts per problem (for GRPO)
            renderer: Renderer for the model
            convo_prefix: Optional conversation prefix
            split: Dataset split ("train" or "test")
            seed: Random seed for shuffling
            reward_type: Reward function type (see TokenBudgetMathEnv)
            alpha: Penalty coefficient
            target_budget: Target thinking token budget
            dataset_limit: Limit number of problems used (e.g., 2242 for 30% of 7473)
        """
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.ds = cast(Dataset, load_dataset("openai/gsm8k", name="main", split=split))
        if split == "train":
            self.ds = self.ds.shuffle(seed=seed)
        # Limit dataset size if specified
        if dataset_limit is not None and split == "train":
            self.ds = self.ds.select(range(min(dataset_limit, len(self.ds))))
        self.batch_size = batch_size
        self.group_size = group_size if split == "train" else 1
        self.renderer = renderer
        self.convo_prefix = convo_prefix
        self.reward_type = reward_type
        self.alpha = alpha
        self.target_budget = target_budget
    
    @classmethod
    def question_suffix(cls) -> str:
        return " Provide a numerical answer without units, written inside \\boxed{}."
    
    def get_batch(self, index: int) -> list[ProblemGroupBuilder]:
        batch_start = index * self.batch_size
        batch_end = min((index + 1) * self.batch_size, len(self.ds))
        batch_rows = self.ds.select(range(batch_start, batch_end))
        
        builders = []
        for row in batch_rows:
            try:
                problem = row["question"]
                answer = extract_gsm8k_final_answer(row["answer"])
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to parse GSM8K row: {e}")
                continue
            
            builder = ProblemGroupBuilder(
                env_thunk=partial(
                    TokenBudgetMathEnv,
                    problem=problem,
                    answer=answer,
                    renderer=self.renderer,
                    convo_prefix=self.convo_prefix,
                    reward_type=self.reward_type,
                    alpha=self.alpha,
                    target_budget=self.target_budget,
                ),
                num_envs=self.group_size,
                dataset_name="token_budget_gsm8k",
            )
            builders.append(builder)
        
        return builders
    
    def __len__(self) -> int:
        return (len(self.ds) + self.batch_size - 1) // self.batch_size


@chz.chz
class TokenBudgetGsm8kDatasetBuilder(RLDatasetBuilder):
    """
    Builder for TokenBudgetGsm8kDataset with configurable reward function.
    """
    
    batch_size: int
    group_size: int
    renderer_name: str
    model_name_for_tokenizer: str
    reward_type: str = "excess_penalty"
    alpha: float = 0.01
    target_budget: int = 1500
    convo_prefix: list[renderers.Message] | None = None
    seed: int = 0
    dataset_limit: int | None = None  # Limit number of training problems (e.g., 2242 for 30% of 7473)
    
    async def __call__(self) -> tuple[TokenBudgetGsm8kDataset, TokenBudgetGsm8kDataset]:
        if self.convo_prefix is None:
            # Use standard few-shot prefix from MathEnv
            from tinker_cookbook.recipes.math_rl.math_env import MathEnv
            convo_prefix = MathEnv.standard_fewshot_prefix()
        else:
            convo_prefix = self.convo_prefix
        
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        
        train_dataset = TokenBudgetGsm8kDataset(
            batch_size=self.batch_size,
            group_size=self.group_size,
            renderer=renderer,
            convo_prefix=convo_prefix,
            split="train",
            seed=self.seed,
            reward_type=self.reward_type,
            alpha=self.alpha,
            target_budget=self.target_budget,
            dataset_limit=self.dataset_limit,
        )
        
        test_dataset = TokenBudgetGsm8kDataset(
            batch_size=self.batch_size,
            group_size=1,  # No grouping for test
            renderer=renderer,
            convo_prefix=convo_prefix,
            split="test",
            seed=self.seed,
            reward_type=self.reward_type,
            alpha=self.alpha,
            target_budget=self.target_budget,
        )
        
        return train_dataset, test_dataset

