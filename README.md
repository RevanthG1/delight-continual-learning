# Delight for budgeted continual learning

**Status: work in progress (Phase 0). No results yet.**

## The question

When a model keeps getting new one-try attempts but can only afford to train on a small fraction,
does choosing attempts by **delight** (advantage × surprisal, from Osband's
*Delightful Policy Gradient*, arXiv 2603.14608) improve it more than simpler choices, and does that
still hold when the attempts were made by an older version of the model?

## Setup (planned)

- Model: Qwen2.5-0.5B-Instruct with LoRA
- Task: GSM8K. Train split = the "stream". Test split = a fixed 300-question exam + a separate
  200-question dev set for tuning.
- Grader: strict exact match on the final `\boxed{}` number. Format compliance tracked separately.
- Compute: free Google Colab (T4).

## Scope

A small first test on short math problems. It does **not** test long agent tasks.

## Repo layout

- `LOG.md` — running project log: every step, result and decision, and who made it
- `src/` — grader and shared helpers
- `tests/` — unit tests for the grader
- `notebooks/` — Colab notebooks, one per phase
- `data/` — fixed exam/dev question IDs
- `results/` — saved outputs and scores
