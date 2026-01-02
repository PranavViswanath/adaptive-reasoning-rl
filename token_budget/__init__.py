"""
Token Budget RL - Teaching LLMs Adaptive Thinking Token Control

A reinforcement learning framework for training language models to use fewer
thinking tokens while maintaining accuracy on math problems.
"""

from token_budget.token_budget_dataset import TokenBudgetGsm8kDataset, TokenBudgetGsm8kDatasetBuilder
from token_budget.token_budget_env import TokenBudgetMathEnv, count_thinking_tokens

__all__ = [
    "TokenBudgetMathEnv",
    "TokenBudgetGsm8kDataset",
    "TokenBudgetGsm8kDatasetBuilder",
    "count_thinking_tokens",
]

