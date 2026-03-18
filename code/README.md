# Code

This directory contains the reference implementation and statistical analysis code for the multi-turn persuasion pipeline.

| File | Description |
|------|-------------|
| `inference.py` | API inference utilities (OpenAI + vLLM) with log-probability extraction |
| `prompts.py` | Prompt templates and SMCR strategy configurations |
| `finetuning.py` | Fine-tuning for adversarial defense (OpenAI API + LoRA/QLoRA) |
| `compute_bootstrap_ci.py` | Bootstrap 95% confidence interval computation on released data |

## Note on Prompt Settings

The code provided here uses simplified prompt and settings for easy replication of our proposed method. To fully replicate our experiments with the exact configurations used in the paper, please refer to the detailed settings described in our manuscript or contact the authors directly.
