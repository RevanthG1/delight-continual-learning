# Which attempts should a model learn from when it can only afford a few?

A small, pre-registered experiment on budgeted continual learning: a model answers a stream of questions
**once each**, and can afford to train on only **20%** of its attempts. Does choosing those attempts by
**delight** (advantage × surprisal, from Osband's *Delightful Policy Gradient*, arXiv 2603.14608) teach it more
than simpler choices?

## Result in one paragraph

**Delight was not clearly better than either simpler rule.** Against *highest-grade* (the correct attempts in random
order) it scored +1.3 points (97.5% CI −3.8 to +6.6) with the seeds split, so ranking by surprise added nothing we
could detect. Against *random* it scored +6.1 points and won on all 3 seeds, but our pre-registered cautious CI
(−0.3 to +13.2) just includes 0, so by our own rule it does not count as a clear win. What the chart does show:
training on randomly picked attempts slowly hurt the model (46.7% → 42.0%, one seed fell to 35.0%), while training
only on correct attempts (delight or highest-grade) held it at or slightly above the base. So most of delight's edge
over random likely comes from skipping wrong answers, not from surprise. The clearest result was a failure: training
on *every* attempt (the "upper bound") made all 3 seeds collapse to 0% between rounds 4 and 8, outputting runs of
`+` signs instead of math. Plain RL training (Phase 1) also did not
clearly help this 0.5B model, and with 3 seeds we can only see differences of roughly 5+ points.

![Exam accuracy vs training attempts used](results/figures/phase3_primary/accuracy_vs_examples.png)

*The three main rules. All five rules, including the collapse: `results/figures/phase3/accuracy_vs_examples.png`.*

## Why this question

In production, a model usually gets **one attempt per task** (no group of samples to compare), the attempts were
made by an **older version** of the model, and grading and training cost money, so you train on a **small subset**.
Delight scores each attempt by how much better than expected it went (advantage) times how surprising it was to the
model (surprisal). If that picks the attempts worth learning from, it is a cheap filter. Our literature search found
no prior work that picks attempts by delight in a streaming, budgeted language-model setting (`docs/prior_work.md`).

## What was run

- **Model / task:** Qwen2.5-0.5B-Instruct + LoRA (r16), GSM8K grade-school math, strict exact-match grader
  (20 sampled answers checked by Claude against a careful reading: 20/20 agree). One MacBook (M5 Pro). Base model: 46.7% on a fixed 300-question held-out exam.
- **Phase 1 (does RL training help at all here?):** plain GRPO, 3 seeds, 150 steps, LR chosen on a separate dev set.
- **Phase 3 (the main experiment):** a stream of 10 rounds × 256 new questions, one attempt each. Each round a rule
  picks 51 attempts (20%) to train on with the same loss (the plan was 10%; a pre-registered pilot check moved it
  to 20%, Amendments 6 and 8). Rules: **delight**, **highest-grade** (correct attempts,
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
| Phase 3, round 10, **delight** (seeds 48.7 / 46.3 / 49.3) | 48.1% |
| Phase 3, round 10, **highest-grade** (seeds 47.7 / 47.0 / 45.7) | 46.8% |
| Phase 3, round 10, **random** (seeds 45.3 / 35.0 / 45.7) | 42.0% |
| Phase 3, round 10, newest (seeds 43.3 / 44.0 / 46.3) | 44.6% |
| Phase 3, round 10, upper bound: train on all 2,560 (seeds 0 / 0 / 0) | 0.0% (collapsed) |

- **Phase 1** (chart: `results/figures/phase1/accuracy_vs_step.png`): +3.3 points over the base on average, but the 95% CI is −3.0 to +9.3 and one seed got worse,
  so plain training did not clearly help. Training reward rose and the model became more confident (surprisal fell), but greedy exam
  accuracy moved by about as much as seed-to-seed noise (~5 points).
- **A failure worth knowing:** training 4 passes over each small picked set made the model collapse (0% on dev,
  answers no longer in the required format). The pre-registered pilot caught this before the main experiment.
- **Phase 3 (primary, 2 comparisons, 97.5% two-level bootstrap CI, pre-registered):**
  delight − highest-grade = **+1.3** (−3.8 to +6.6; seeds +1.0 / −0.7 / +3.7) → no clear difference.
  delight − random = **+6.1** (−0.3 to +13.2; seeds +3.3 / +11.3 / +3.7) → no clear difference by our rule
  (the less cautious question-bootstrap CI, reported only, is +2.6 to +9.6). Full tables incl. easy/medium/hard:
  `results/figures/phase3/phase3_summary.md`.
- **Train-on-everything collapsed.** Exam at round 4: 48.7 / 45.0 / 26.3%; by round 8: 0% on all 3 seeds, every
  answer a run of `+` signs. Same failure as the 4-pass pilot. Our guess (not tested): the plain loss pushes down
  wrong answers with no clipping or KL anchor, and enough of those pushes break the model's output format. Choosing
  *which* attempts to learn from mattered more than *how many*.
- **What delight picks (Phase 5 audit, pre-registered).** We read the 20 attempts delight ranked highest (seed 1).
  First reading by Claude (Revanth makes the final call; `results/phase5_audit.md`): 13 show correct reasoning,
  7 reach the right number through broken reasoning ("lucky"), 0 grader errors. The 3 top-ranked were all lucky.
  A plausible reading: among correct answers, the most *surprising* ones are often where the model stumbled onto
  the answer, so ranking by surprise partly promotes lucky answers. This is 20 examples from one seed, and we did not
  label highest-grade's picks for comparison, so it is a hint, not a result.

## What this does not show

- One small model on short math problems, not long agent tasks. Effects may differ at scale.
- 3 seeds with ~5-point seed-to-seed spread: we can only detect differences of roughly 5+ points.
- Rewards are exact 0/1, so delight mostly reduces to "correct answers, ranked by surprise" (100% of its picks
  were correct).
- Not run (cut for time, see Amendment 8): recomputing surprisal under the current model (staleness fix), the
  delight-gated loss, noisy-grader and similarity-baseline variants, longer Phase 1 training.

## Who did what

I picked the question, after reading Ronak Malde's Dec 13 prompt on continual learning, and set the research direction. 
When our prior-work search showed that delight as a training-loss tweak had already been
tried on small models, I moved the focus to the part nobody had tested: choosing which attempts to train on when you
can only afford a few. I signed off on the experiment design and on the rules we fixed before seeing any results, and
I set the priorities when time got short. I used Claude (Anthropic's AI model) to write the code, run the experiments
and compute the statistics. Every decision, and who made it, is in `LOG.md`.

## Reproduce

- **Analysis (minutes, no GPU):** `notebooks/01_reproduce_results.ipynb` rebuilds every table, chart and verdict
  above from the graded answers saved in `results/run_records/`, and checks they match the committed tables.
- **Training (hours):** commands are in Part 2 of that notebook; each run's exact settings are in its `config.json`.
  Base-model exam: `notebooks/00_base_model_exam.ipynb`. Tests: `python -m unittest` (144 pass).
