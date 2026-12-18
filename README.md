# Which attempts should a model learn from when it can only afford a few?

<!-- DRAFT 2026-12-17: ⟨TBD⟩ marks numbers that fill in when the runs finish. Nothing here is final. -->

A small, pre-registered experiment on budgeted continual learning: a model answers a stream of questions
**once each**, and can afford to train on only **10%** of its attempts. Does choosing those attempts by
**delight** (advantage × surprisal, from Osband's *Delightful Policy Gradient*, arXiv 2603.14608) teach it more
than simpler choices?

## Result in one paragraph

⟨TBD after Phase 3: one honest sentence on delight vs highest-grade and vs random at round 10, with the 97.5% CIs,
and what it means. One sentence on the Phase 1 context. One sentence on the main limit.⟩

![Exam accuracy vs training attempts used](results/figures/phase3/accuracy_vs_examples.png)

## Why this question

In production, a model usually gets **one attempt per task** (no group of samples to compare), the attempts were
made by an **older version** of the model, and grading and training cost money, so you train on a **small subset**.
Delight scores each attempt by how much better than expected it went (advantage) times how surprising it was to the
model (surprisal). If that picks the attempts worth learning from, it is a cheap filter. Our literature search found
no prior work that picks attempts by delight in a streaming, budgeted language-model setting (`docs/prior_work.md`).

## What was run

- **Model / task:** Qwen2.5-0.5B-Instruct + LoRA (r16), GSM8K grade-school math, strict exact-match grader
  (hand-checked 20/20). One MacBook (M5 Pro). Base model: 46.7% on a fixed 300-question held-out exam.
- **Phase 1 (does RL training help at all here?):** plain GRPO, 3 seeds, 150 steps, LR chosen on a separate dev set.
- **Phase 3 (the main experiment):** a stream of 10 rounds × 256 new questions, one attempt each. Each round a rule
  picks 26 attempts (10%) to train on with the same loss. Rules: **delight**, **highest-grade** (correct attempts,
  random order: isolates whether *surprise* adds anything), **random**, **newest**, and an **upper bound** (train on all).
  3 seeds each. The exam is never used for any choice; choices use a separate 200-question dev set.
- **Pre-registered:** the plan, primary comparisons and statistics were written before results and every later
  change is an amendment that says which results had been seen (`docs/PREREGISTRATION.md`). Full step-by-step log:
  `LOG.md`.

## Results

| | Exam accuracy (300 q) |
|---|---|
| Base model | 46.7% |
| Plain GRPO, 150 steps (seeds 1 / 2 / 3) | 45.3% / 52.3% / 52.3% (mean 50.0%) |
| Phase 3, round 10 (mean of 3 seeds): delight / highest-grade / random / newest / upper | ⟨TBD⟩ |

- **Phase 1:** +3.3 points over the base on average, but the 95% CI is −3.0 to +9.3 and one seed got worse,
  so plain training did not clearly help. Training reward rose and the model became more confident (surprisal fell), but greedy exam
  accuracy moved by about as much as seed-to-seed noise (~5 points).
- **A failure worth knowing:** training 4 passes over each small picked set made the model collapse (0% on dev,
  answers no longer in the required format). The pre-registered pilot caught this before the main experiment.
- **Phase 3:** ⟨TBD⟩

## What this does not show

- One small model on short math problems, not long agent tasks. Effects may differ at scale.
- 3 seeds with ~5-point seed-to-seed spread: we can only detect differences of roughly 5+ points.
- Rewards are exact 0/1, so delight mostly reduces to "correct answers, ranked by surprise".
- Not run (cut for time, see Amendment 8): recomputing surprisal under the current model (staleness fix), the
  delight-gated loss, noisy-grader and similarity-baseline variants, longer Phase 1 training.

## Who did what

⟨Revanth to write in their own words.⟩ The code, runs and analysis were done by Claude (Anthropic's AI model)
working as a research agent under Revanth's direction; every decision and who made it is in `LOG.md`.

## Reproduce

`pip install -r requirements.txt`, then `scripts/train_grpo.py` (Phase 1) and `scripts/stream.py` (Phase 3); exact
commands are in `LOG.md` and `docs/STATUS.md`. Tests: `python -m unittest` (142 pass).
