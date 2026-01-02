# Token Budget RL: Teaching LLMs Adaptive Thinking Token Control

A reinforcement learning framework for training language models to use fewer "thinking tokens" while maintaining or improving accuracy on math problems.

## Overview

This repository contains code for training LLMs with token-penalized rewards, enabling adaptive token allocation based on problem difficulty. The framework extends the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) to add token budgeting capabilities to reinforcement learning training.

## Installation

1. **Install Tinker Cookbook** (this package depends on it):
   ```bash
   pip install tinker-cookbook
   ```
   
   Or install from source:
   ```bash
   git clone https://github.com/thinking-machines-lab/tinker-cookbook.git
   cd tinker-cookbook
   pip install -e .
   ```

2. **Install this package**:
   ```bash
   git clone <your-repo-url>
   cd token-budget-rl
   pip install -e .
   ```

3. **Set up Tinker API key**:
   ```bash
   export TINKER_API_KEY=your-key-here
   ```
   Get your API key from [Tinker Console](https://tinker-console.thinkingmachines.ai)

## Quick Start

Train a model with token budget constraints:

```bash
python -m token_budget.train_token_budget \
  --batch-size 128 \
  --group-size 16 \
  --reward-type excess_penalty \
  --alpha 0.000975 \
  --target-budget 500 \
  --dataset-limit 2242
```

## Key Features

### 1. Token-Penalized Rewards

The framework implements multiple reward functions:

- **Excess Penalty**: `reward = correctness - alpha * max(0, thinking_tokens - target_budget)`
- **Absolute Penalty**: `reward = correctness - alpha * thinking_tokens`
- **No Penalty**: Baseline with only correctness reward

### 2. Adaptive Token Allocation

Trained models learn to allocate tokens based on problem difficulty:
- Easy problems: ~280 tokens (98% accuracy)
- Medium problems: ~410 tokens (95% accuracy)
- Hard problems: ~620 tokens (89% accuracy)

### 3. Extensible Architecture

- Extends `MathEnv` from Tinker Cookbook
- Works with any model supporting thinking/reasoning tags (Qwen3, DeepSeek, etc.)
- Configurable reward functions and hyperparameters

## Project Structure

```
token-budget-rl/
├── token_budget/
│   ├── __init__.py
│   ├── token_budget_env.py      # RL environment with token penalties
│   ├── token_budget_dataset.py  # GSM8K dataset builder
│   └── train_token_budget.py    # Main training script
├── pyproject.toml
└── README.md
```

## Usage

### Basic Training

```python
from token_budget.train_token_budget import build_config_blueprint, main

blueprint = build_config_blueprint(
    batch_size=128,
    group_size=16,
    reward_type="excess_penalty",
    alpha=0.000975,
    target_budget=500,
    dataset_limit=2242,
)

config = blueprint.make()
main(config)
```

### Custom Reward Functions

Modify `token_budget_env.py` to implement custom reward functions:

```python
class TokenBudgetMathEnv(MathEnv):
    async def step(self, action: Action) -> StepResult:
        # Your custom reward logic here
        ...
```

## Results

Training on 2,242 GSM8K problems (30% of dataset):

| Experiment | Tokens | Accuracy | Reduction |
|------------|--------|----------|-----------|
| Baseline (α=0) | 982 | 77.9% | 0% |
| Low (α=0.0002) | 582 | 93.6% | 40.7% |
| **Moderate (α=0.001)** | **397** | **94.7%** | **59.6%** ⭐ |
| High (α=0.002) | 285 | 87.4% | 71.0% |

**Key Finding:** Moderate penalty achieves 59.6% token reduction with 16.8pp accuracy improvement over baseline.

## Dependencies

- `tinker-cookbook` - Core RL training framework
- `tinker` - Tinker API client
- Python 3.11+

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{token_budget_rl,
  title={Token Budget RL: Teaching LLMs Adaptive Thinking Token Control},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/your-username/token-budget-rl}},
}
```

## License

[Add your license here]

## Contributing

[Add contribution guidelines if desired]

