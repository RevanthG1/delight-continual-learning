# Project log: delight for budgeted continual learning

A running record of what we did, what happened, what we decided and why.
Each entry says **who** did what: "Claude" (Claude Code and its helper agents) or "Revanth".

---

## Research question

When a model keeps getting new one-try attempts but can only afford to train on a small fraction,
does choosing attempts by **delight** (advantage × surprisal) improve it more than simpler choices,
and does that still hold when the attempts were made by an older version of the model?

Scope we commit to: this is a small first test of the *continual-learning* half of Ronak Malde's
Dec 13, 2026 question. It does **not** test long agent tasks.

## Science rules (fixed before any results)

- Metrics, seeds and comparisons are written here **before** we look at results.
- At least 3 seeds per condition. Report mean and 95% confidence interval. Report every seed.
- Paired comparisons where possible (same questions, same seed order).
- A difference only counts if its 95% CI excludes zero; otherwise "no clear difference."
- Every setting is identical across rules except the rule itself. Delight gets no extra tuning.
- Ship rule (from Revanth's poker work): ship a change only if it's better overall **and** not
  significantly worse on any slice.
- If something looks too good, assume a bug first (exam leak, parser error, format learning).

---

## 2026-12-16 — Phase 0 kickoff

**Claude:**
- Read the handoff prompt and restated the research question (above).
- Started three helper agents in parallel:
  1. Prior-work search, academic papers (arXiv, Semantic Scholar, citations of arXiv 2603.14608).
  2. Prior-work search, code and social (GitHub, Hugging Face, X, blogs, Trajectory's public material).
  3. Draft of the Phase 0 code: strict grader + unit tests, pinned requirements, and a Colab
     notebook that scores the base model on the exam.
- Created this log.

**Proposed decisions (waiting for Revanth to approve):**
- **Prompt format:** Qwen's standard math prompt, "Please reason step by step, and put your final
  answer within \boxed{}." Reason: the base model already follows it, which reduces the
  "format learning" trap.
- **Three scores, not one:** strict accuracy (boxed answer correct), format compliance (a boxed
  number exists), and lenient accuracy (last number in the answer is correct). Reason: if strict
  accuracy rises but lenient doesn't, the model learned formatting, not math.
- **Exam + dev split:** from GSM8K's 1,319 test questions, a fixed 300-question **exam** and a
  separate 200-question **dev** set (seed 0, saved to files, never regenerated). Reason: we'll tune
  learning rate etc. on dev only, so the exam score is never quietly overfit by our own choices.
  This adds to the original plan, so it needs Revanth's OK.
- **Phase 0 metric:** strict accuracy on the 300-question exam, greedy decoding,
  max 512 new tokens, with a 95% Wilson confidence interval.

**Revanth decided (2026-12-16):**
- Approved the separate 200-question dev set (and with it, the other proposed decisions above).
- Chose to have Claude upload the project folder to Revanth's Google Drive (`MyDrive/delight-project/`)
  so Colab can read it.
- Asked Claude to create the private GitHub repo (account RevanthG1). Stays private until Revanth says otherwise.

**Claude (later, same day):**
- Reviewed the code agent's work: grader, 65 passing unit tests, pinned versions (confirmed on PyPI),
  notebook (not yet run: needs a GPU).
- Pushed to the private GitHub repo and uploaded the project folder to Revanth's Drive.
- Both prior-work searches finished; summary in `docs/prior_work.md`. Claude personally re-checked the
  two findings that matter most (open-instruct PR #1628; UAACC/grpo_exploration repo).

**Key prior-work finding:** delight as a *loss gate* on small LLMs has been tried informally (several
GitHub projects, incl. one with our exact model and task) with null results. Delight as a rule for
*choosing which one-try attempts to train on under a budget*, especially stale ones, appears untested.

**Proposed change :** shrink Phase 2 to a short replication; make Phases 3–4 the
core; add a pick-by-|advantage| baseline (Phase 3) and an importance-sampling baseline (Phase 4).

**Revanth decided (2026-12-16): shift focus.**
- Phase 2 becomes a short replication/calibration of delight as a GRPO loss gate (cite UAACC/grpo_exploration,
  teilomillet/retrain and others). Its job is to confirm our training setup works, not to claim novelty.
- Phases 3–4 (choosing one-try attempts under a 10% budget; stale vs. recomputed surprisal) are the core.
- Added baselines: pick-by-|advantage| in Phase 3; an importance-sampling-corrected baseline in Phase 4.
- We will never claim "first to implement delight for LLMs" (open-instruct PR #1628 and others did).

**Results:** none yet.

---

## 2026-12-16 (evening) — Phase 0 result, delegation, pre-registration

**Revanth decided:** "Continue working on this project until it is complete … swarm it … I allow everything.
You don't need to ask me any permissions." Target: done in ~2–3 days, resume automatically after usage resets.
Limits Claude keeps regardless: no spending money (free Colab / Kaggle / this Mac only), no making the repo
public, no posting or applying anywhere. Decisions Claude makes under this delegation are marked
**"Claude decided (delegated)"** so Revanth can review, overrule, and explain them.

**Phase 0 result (Colab T4, run by Claude driving Revanth's Chrome; Revanth approved the Drive connection):**
- Strict accuracy **46.7%** (140/300), 95% Wilson CI **41.1%–52.3%**. Qwen reports 49.6% for this model; consistent.
- Format compliance 94.0%; lenient accuracy 45.3%; truncated at 512 tokens 4.0%; mean answer length 307 tokens.
- Only 3 answers had the right number without being strict-correct, so formatting costs very little:
  there isn't much room for a "format-only" gain, which is good for us.
- Grader: 65/65 unit tests passed in Colab. Hand-check of 20 answers: sheet saved to
  `results/phase0_handcheck.csv` on Drive; Claude will do a first pass, Revanth makes the final call.
- Environment: Python 3.13, torch 2.14.1+cu130, Tesla T4, pinned libraries as in requirements.txt.

**Claude decided (delegated):**
- Main compute = this Mac (Apple M5 Pro, 24 GB, Metal GPU), which runs unattended without disconnects.
  Colab is the backup and the cross-check. Phase 0 will be re-run on the Mac so every comparison uses the same hardware.
- Full design for Phases 1–4 written in `docs/PREREGISTRATION.md` **before any training result exists.**

**Phase 0 hand-check, first pass (Claude):** read all 20 sampled answers (10 graded correct, 10 incorrect).
The grader agreed with a careful reading on **20/20**. All 10 "incorrect" answers are real model mistakes
(e.g. 204 + 160 + 330 written as 794; coin total $30 instead of $31; misread questions), not parsing errors.
Saved as `results/phase0_handcheck_review.csv`; the `human_verdict` column is left for Revanth's final call.
Also copied the Colab Phase 0 outputs into `results/phase0_colab_*` and confirmed the exam/dev id lists on
the Mac are byte-identical to Colab's.

**Stats/harness agent results + Amendment 1 (Claude, delegated, before any training result):**
- Exam difficulty slices: easy 148, medium 112, hard 40. No GSM8K test question exactly matches a train
  question (one near-duplicate exists, and it's in dev, not the exam), so there's no exam leakage through training data.
- "Probe the Harness" read in full: its four fake-win bugs were all harness/bookkeeping issues (attempts reused
  for many updates, a seed that never reached one arm, recomputed log-probs making an importance ratio exactly 1).
  Our checks for these are in `docs/harness_checklist.md`.
- The original statistics plan was too cautious (simulated 95% CIs covered 99–100%). Changed it **before seeing
  any result**: the primary CI is now a bootstrap over questions of seed-averaged differences, plus the requirement
  that all 3 seeds agree in sign; 97.5% CIs for the two Phase 3 primaries; a pilot (seed 0, dev set, no delight)
  to choose how many passes over the picked attempts per round. Full text: Amendment 1 in `docs/PREREGISTRATION.md`.
- Amendment 2 (before results): the new CI rule is reliable only if seed-to-seed spread is small, so we'll measure
  that spread in Phase 1 and switch to the more cautious CI if it's above 1.5 points. Honest power note: with 3 seeds we
  can reliably see effects of about 5+ points, not 2–3. Simulation in `results/stats_simulation_2026-12-16.txt`.
- Revanth asked that the project be strong enough to show Trajectory, with Sonnet/Haiku research deep dives after the
  20:10 usage reset. Planned in `docs/STATUS.md`. Amendment 3 (before results) adds optional production-relevant
  extensions: a noisy-grader "false delight" stress test, the GS1-style baseline as a main condition, and
  compute-cost reporting per rule.

**Training code built and checked on the Mac (Claude, RL-code agent, 2026-12-16, before any Phase 1 run):**
- `src/rl.py` (sampling, log-probs, GRPO advantages, pg / delight losses, micro-batched train step, Phase-0-identical
  evaluation, checkpoints), `scripts/train_grpo.py` (Phases 1–2, resumable), `scripts/eval_base_mac.py`,
  `tests/test_rl.py` (21 tests, CPU, tiny random Qwen2 + real tokenizer; full suite 114 tests pass).
- **Precision: fp32 on the Mac.** bf16 is only ~1.3–1.5× faster (64 attempts: sampling 13.9 s vs 21.2 s; train step
  18.0 s vs 23.2 s) but its stored log-probs differ from `generate()`'s by up to 0.26 nats (mean 0.008); fp32: max
  3.9e-5, mean 1.7e-6. `generate()`'s processed scores equal its raw logits exactly (no hidden top-k/top-p/penalty).
- **Batch sizes:** sampling 128 at once (64 → 21 s, 128 → 32 s); training micro-batch 8 with gradient checkpointing
  (64 answers ≈ 23 s; without checkpointing memory reached 17 GB and swapped). Eval batch 32 (fixed), 300 exam ≈ 203 s.
- **Phase 0 on the Mac** (fp32, `rl.evaluate`, fresh LoRA): strict **46.7% (140/300)**, format 93.7%, lenient 45.3%,
  truncated 4.7%. Colab: 140/300, format 94.0%. 254/300 answers word-for-word identical; 2 strict flips (one each way),
  3 format flips. Mac greedy eval is deterministic: a repeat at batch 32 and a run at batch 8 both gave 300/300
  identical answers.
- Smoke runs (3 steps each loss, `runs/smoke/`): all work; a resumed run reproduced the uninterrupted run exactly
  (same rewards, loss, grad norm). Training sampling (T=1.0, 400 tokens) truncates ~25% of attempts at step 0.
- Interpretations of under-specified details (decided before results): group std = sample std (n−1, as TRL);
  warm-up LR = (step+1)/6 × LR for steps 0–4; token-mean denominator N counts all 64 answers' tokens, including
  zero-advantage ones; if every advantage is 0 the optimizer does not step at all.

## 2026-12-16 ~19:55 — training code reviewed; Phase 1 LR pilot launched

**Claude (review):** read `src/rl.py`'s core math line by line (batch building with left padding and position ids,
log-prob slicing, GRPO advantages, policy-gradient loss sign, delight token/sequence gates, micro-batched train step).
No bugs found. 114/114 tests pass. Mac Phase 0 = Colab Phase 0 (140/300); Mac evaluation is deterministic
(identical answers on repeat and at batch 8).

**Smoke-test observations (3 steps; not results):** ~83% of tokens get a delight gate between 0.45 and 0.55 (mean
surprisal ≈ 0.23), the "dead gate" others reported. Greedy exam answers change a lot even after 3 steps (146/300
changed text), so single evaluations are noisy and we rely on 3 seeds.

**Claude decided (delegated):** Amendment 4 (training answers may be up to 512 tokens, fp32, confirmed details).
Compute estimate: ~45 GPU-hours on the Mac for everything, so runs go back to back; the pre-registered cut order
applies if needed.

**Launched:** Phase 1 LR pilot: GRPO, seed 1, 60 steps, LR 1e-5 / 3e-5 / 1e-4, dev set. Two runs at a time if
memory allows.

## 2026-12-16 ~20:15 — after the usage reset
- Launched (Claude): an Opus agent building `scripts/stream.py` (Phases 3/4) with tests for every harness-checklist
  item; four Sonnet research agents writing `docs/research/{small_model_rl_recipes,selection_baselines,
  trajectory_context,delight_formulas}.md`. LR pilot at step ~15/60 in both lanes.
- 20:27: a usage limit paused all five agents for a few minutes; resumed them where they stopped. GPU runs were unaffected (LR pilot at step 21/60 in both lanes).
- Research note 1 in (small-model RL recipes): expect a modest Phase 1 gain (~+2 to +6 points). Added an optional random-reward control (Amendment 5).
- Research notes 2–3 in: no published multi-rollout selection method fits a one-try stream; |advantage| picking added to Phase 4c only. Trajectory's GS1 = similarity-weighted baseline over other rollouts; ours is a simplified version and will be called that. Funding figures conflict across sources, so the write-up won't quote any.
- Research note 4 in (delight formulas): our gate matches the papers; delight selection now requires χ > 0 (paper's λ=0 variant). All four research notes are in docs/research/.
- 20:44 (scheduled check, Claude; another session active, so no jobs touched): LR pilot both lanes alive, at step 21/60, but step 21 took ~32 min instead of ~1 min.
  The Mac is swapping hard (14.5 of 15 GB swap used), likely two training lanes plus the five agents. Suggest running one lane at a time if steps stay slow.
- ~21:00 (Opus agent, before any Phase 3 result): `scripts/stream.py` + `tests/test_stream.py` built. Phase 3/4 choices where
  the pre-registration is silent (full list in the script's docstring and every run's config.json "notes"):
  **minibatch normaliser = tokens in that minibatch** (incl. U = 0 answers), the same for every rule; Amendment 1's
  "at most 8 (26 → 9/9/8)" contradicts itself, so the worked example is followed: round(n/8) near-equal minibatches;
  minibatch membership shuffled per (seed, round, epoch); warm-up counts optimizer steps actually taken; picked U = 0
  attempts count as used; rules see the training (possibly noisy) reward; TIS weight computed right before each
  minibatch against the stored log-probs; kNN neighbours = other questions observed so far incl. the current round.

## 2026-12-16 ~21:30 — stream experiment built and reviewed
- `scripts/stream.py` + `tests/test_stream.py` (Opus agent): 142/142 tests pass. Verified by tests: identical round-1
  attempts across rules, no attempt trained twice, correct example counts, noise only flips training rewards, TIS uses
  stored log-probs and caps at 2, byte-identical resume. Its 11 small implementation choices are in every run's
  config.json and the agent's LOG entry above.
- Claude fixed `src/stats.py` so it reads Phase 1/2 configs (settings stored under "args").
- **Known confounds to report honestly (by design, not bugs):** (1) the pool keeps every untrained attempt, so rules
  that prefer correct attempts (delight, highest-grade) train on older attempts than "newest" does; picked-attempt ages
  are logged per round and will be shown. (2) "upper bound" takes 10× more optimizer steps, not only 10× more data.
- Timing: ~1.3 h per Phase 3 run with another job sharing the GPU. Three model processes at once cause heavy swapping,
  so we run at most two.
- LR pilot at step 30 (dev): 1e-5 → 53.5%, 1e-4 → 44.5% (base 52.0%). Decision waits for step 60 (Amendment 4).
- 22:20 LR pilot, 2 of 3 done (dev, 200 questions, base 52.0%): **1e-5 → 50.0%**, **1e-4 → 51.0%** at step 60
  (step 30: 53.5% and 44.5%). Training reward rose (1e-5: 0.48 → 0.52; 1e-4: 0.50 → 0.59 from the first to the last
  20 steps), but dev accuracy didn't. Plain-English reading: with 200 dev questions, ±7 points is normal noise, so
  these differences mean little; the rising training reward says the model is learning *something* about sampled
  answers, which doesn't yet show up in its greedy answers. 3e-5 started at 22:21; the pre-registered rule (best dev
  at step 60, ties → smaller LR) decides.

## 2026-12-16 23:00 — chat handoff (~360k tokens)
- Main chat stopped at a clean point; nothing mid-edit. Background: the 3e-5 pilot (lane A) and `auto_phase1.sh`
  (which launches Phase 1 + the E-pilot). Handoff prompt: `docs/HANDOFF_PROMPT.md`; live state: `docs/STATUS.md`.

## 2026-12-16 23:10 — new session resumed from handoff
- Checked jobs: 3e-5 pilot alive (lane A, step 6/60, ~70 s/step → done ~00:20); `auto_phase1.sh` waiting.
- Claude decided (delegated): added `scripts/keep_awake.sh` (runs `caffeinate -i` while any training job is alive,
  exits on its own; changes no settings), because a Mac sleep stalled a step for 27 min. Background watcher armed for
  the LR choice.
- Claude (built + smoke-tested on fake runs): `scripts/phase1_gate.py` (step-0 = base harness check; gate = step 150 vs
  base, Amendment 1 rule; seed SD and the Amendment 2 switch, which also re-judges the gate with the two-level CI) and
  `scripts/auto_phase3.sh` (applies the pre-registered E rule and both gates, then starts Phase 3 only if both pass).
  Claude decided (delegated): Phase 3 waits for the Phase 1 gate as well as the budget gate (more cautious than STATUS
  required); run order seed 1 → 2 → 3, rules delight/highest_grade/random/newest/upper alternating across 2 lanes.
- 2026-12-17 01:55: the 3e-5 pilot paused ~1 h 50 min (step 34: 5886 s). Cause (from `pmset -g log`): lid closed on
  battery at 00:02 (7% charge) → clamshell sleep; woke when plugged in at 01:50. `caffeinate -i` can't stop lid-close
  or low-battery sleep. No harm to the run (it resumed); Phase 1 start slips to ~02:45.

## 2026-12-17 02:25 — learning rate chosen (pre-registered rule); Phase 1 + E-pilot launched
- LR pilot, dev (200 q, base 52.0%), step 30 → step 60: **1e-5: 53.5 → 50.0%**, **3e-5: 49.0 → 54.5%**,
  **1e-4: 44.5 → 51.0%**. Rule (best dev at step 60, ties → smaller): **LR = 3e-5** (auto, `runs/phase1_lr/CHOSEN_LR.json`).
- Plain English: all three are within normal noise for 200 questions (about ±7 points), so this picks a reasonable
  middle step size rather than proving 3e-5 is best. Format compliance rose with training (93% → 95.5–98%).
- 02:24 lanes C (seed 1, seed 3, then random E=2, upper E=1) and D (seed 2, then random E=1, E=4) started.

## 2026-12-17 08:25 — Phase 1 seeds 1–2 done (150 steps); gate cannot pass at 150; Amendment 7
- Exam strict accuracy (300 q; base 46.7%), steps 0/50/100/150: **seed 1: 46.7 / 47.3 / 47.7 / 45.3%**;
  **seed 2: 46.7 / 47.3 / 50.7 / 52.3%**. Step-0 = base for every seed (300/300 identical answers: harness check OK).
- Provisional 2-seed gate (`scripts/phase1_gate.py`): +2.2 points, question-bootstrap CI −2.7 to +7.0, two-level
  −5.2 to +9.3; seeds disagree (−1.3, +5.7). Seed SD ≈ 5 points (2 seeds).
- Training curves (mean per 30 steps): reward on sampled answers rose (seed 1: 0.51 → 0.56–0.59; seed 2:
  0.51 → 0.63); mean token surprisal fell (0.22–0.26 → 0.11–0.12); format compliance rose to ~97%.
  Plain English: the model became more confident and better formatted, and its *sampled* answers improved, but its
  *greedy* exam answers (the pre-registered metric) didn't clearly improve. This "sharpening" pattern is common in
  small-model RL; it's an observation, not a tested claim.
- Each Phase 1 run took ~5 h 50 min with two lanes sharing the GPU (estimate was 2.5 h). Plan timings are ~2× too short.
- **Claude decided (delegated), Amendment 7:** the gate fails at 150 by rule (b) regardless of seed 3; the
  pre-registered fix (300 steps, fixed in Amendment 5) is run by continuing each seed from its step-150 checkpoint
  (`scripts/auto_phase1_ext.sh`: lane G = seeds 1, 2 after lane D; lane H = seed 3 after lane C; config match
  verified). 300 is the last extension. Phase 3 now depends only on the E-pilot budget gate; the Phase 1 gate is
  recorded and reported. `scripts/auto_phase3.sh` restarted with these rules.

## 2026-12-17 11:00 PST — check-in (E-pilot partial, seed 3 step 50)
- E-pilot random E1 (seed 0, dev): round 10 = 53.0% (106/200) vs base 52.0% — no real change (within noise).
- E-pilot random E4 is collapsing: training reward 0.50 (round 3) → 0.24 → 0.004 → 0.000 (round 7), gradient clipped every step. Training 4 passes over each small picked set overfits/breaks the model. This is exactly what the pilot is for; the pre-registered E rule will simply not pick E4 if its dev score is worse. Run left to finish as planned.
- Phase 1 seed 3: exam 43.0% at step 50 (base 46.7%).
- Power: Mac is on a 20 W adapter; battery at 6–7% and draining slightly under load. Risk of a low-battery sleep; asked Revanth for a stronger charger.

## 2026-12-17 11:05 PST — handoff (Claude decided (delegated), at Revanth's request)
- Stopped at a clean point for a new chat. All background jobs untouched and healthy (lanes C/D, auto_phase1_ext,
  auto_phase3, keep_awake). This chat's watcher stopped so only one chat acts. STATUS.md heartbeat says HANDED OFF.
- Next chat: paste the block in `docs/HANDOFF_PROMPT.md`; STATUS.md is the single source of truth.

## 2026-12-17 11:02 PST — new chat took over
- All jobs healthy: lane C = Phase 1 seed 3 (step 53/150), lane D = E-pilot random E4 (round 8/10), auto_phase1_ext,
  auto_phase3, keep_awake. Mac on AC, battery 10% and charging.
- Added `scripts/watch_next.sh` (background watcher: refreshes the STATUS heartbeat every 20 min, exits on seed 3
  step 150, a failed lane, or auto_phase3 activity). Claude decided (delegated).

- 2026-12-17 11:04: charger swapped to Apple 96 W USB-C (macOS reads 94 W); battery 12% and charging. Low-battery sleep risk removed.

## 2026-12-17 13:39 PST — check-in
- Phase 1 seed 3: exam 46.7 / 43.0 / 49.7% at steps 0/50/100 (base 46.7%); training at step 126/150.
- E-pilot random E4 finished (11:22): dev 0.0% at round 10 (format compliance 1%), i.e. fully collapsed. E rule will not pick it.
- Lane G (seeds 1, 2 → step 300) started 11:22; seed 1 exam at step 200 = 44.0% (132/300).
- Battery 100% on the 96 W charger. Steps now ~2 min (were ~3 min).

## 2026-12-17 13:47 PST — deadline plan (Amendment 8)
- Revanth will submit the application ~17:00 PST 2026-12-18 and asked to keep only what matters for the main goal.
- Claude decided (delegated): Phase 3 (the core question) gets the GPU first. Phase 1's extension to 300 steps is
  paused (seed 1 checkpoint at step 220; resumable); Phase 1 is reported at step 150 for all 3 seeds. Phase 3 evals at
  rounds 4/8/10 (pre-registered cut), round 0 = base. Phase 2, Phase 4, extensions and seeds 4–5 are cut.
  Primary rules (delight, highest_grade, random) run first; newest and upper last.
- Old launchers (auto_phase1_ext, auto_phase3, lane C/G runners) stopped; `scripts/auto_deadline.sh` now runs the
  E-pilot (upper E1 now, random E2 after seed 3), the pre-registered E/budget decision, and Phase 3.
- Plain English: instead of training the plain model longer (a side question), the computer now goes straight to the
  main experiment, so it can finish tonight and leave tomorrow for the write-up.

## 2026-12-17 14:19 PST — Phase 1 result (3 seeds, step 150; Amendment 8: this is the Phase 1 result)
- Exam (300 q, base 46.7%) at step 150: **seed 1 45.3%, seed 2 52.3%, seed 3 52.3%** (mean 50.0%, seed SD 4.0 pts).
  Seed 3 curve: 46.7 / 43.0 / 49.7 / 52.3% at steps 0/50/100/150.
- Difference vs base **+3.3 points**; primary (two-level, Amendment 2) 95% CI **−3.0 to +9.3**; question-bootstrap CI
  −1.2 to +7.8. Seeds disagree in sign (−1.3, +5.7, +5.7). **Gate not passed** ().
  Step-0 harness check 300/300 identical for all 3 seeds.
- Plain English: on average plain RL training added about 3 points on the exam, but that is within what luck can
  produce (the error bar crosses zero) and one seed got slightly worse. So we can't claim plain training helps
  here. Two of three seeds did improve ~6 points, which hints at a small real effect that 3 seeds can't confirm.
- E-pilot: upper E1 at round 4/10, random E2 started 14:19 (after seed 3). Phase 3 starts automatically after both.

- 2026-12-17 14:56 PST (scheduled run; another chat active, heartbeat 14:39 → check only): E-pilot upper_E1 finished training round 10 (now evaluating); random_E2 at round 6/10; auto_deadline.sh and watch_next.sh alive.
  Seed 3 finished (52.3% at step 150). No action taken.

## 2026-12-17 15:07 PST — E-pilot done; budget gate FAILED → pre-registered fix applied; Phase 3 launched
- Dev (200 q, base 52.0%) at round 10, seed 0: **random E1 53.0%**, **random E2 27.5%**, **random E4 0.0%**
  (collapsed), **upper E1 43.5%** (95% CI 36.8–50.4; format compliance 97.5%).
- Pre-registered rules (Amendment 6), applied automatically by `scripts/auto_deadline.sh`: E = 1 (best random);
  budget gate needs upper > 52.0% → **failed** → budget raised to **51 (20%)**. Phase 3 launched 15:06 with E=1,
  LR 3e-5, budget 51, exam evals at rounds 4/8/10 (`runs/phase3_pilot/DECISION.json`).
- Plain English: training on the stream with this simple loss made the model *worse* the more it trained:
  training on all 256 attempts each round lost ~8.5 points; re-using a small set twice lost ~25; four times broke it.
  One light pass over 26 random attempts did nothing either way. So the gate failed because training hurts, not
  because the budget was too small (which is what the pre-registered fix assumed). We follow the pre-registered rule
  anyway (no post-hoc change) and say this clearly in the write-up.
- Likely reason (hypothesis, not tested): about half of the trained-on attempts are wrong answers with negative
  advantage; pushing down their probability without any clipping or KL penalty can damage the model, and repeating
  the same examples makes it worse. Rules that pick mostly correct attempts (delight, highest_grade) avoid most of
  these, so Phase 3 may separate "picks correct answers" from "random", while delight vs highest_grade still tests
  whether surprise adds anything.

## 2026-12-17 16:03 PST — Phase 3 sanity check + analysis tooling
- First 2 Phase 3 runs (delight seeds 1, 2) finished ~55 min each. Check: budget 51 used (510 picks over 10 rounds),
  delight picked only correct attempts (as predicted: shared baseline, 0/1 rewards), picks almost all from the
  current round. Their exam numbers were seen while testing the tooling (round 10: 48.7%, 46.3%); nothing is
  decided from them (all Phase 3 choices were fixed before launch).
- `src/stats.py`: `two_level_primary` option (Amendment 2: two-level CI decides when seed SD > 1.5);
  `scripts/make_figures.py`: `--two-level-primary`, `--round0-base` (Amendment 8: base exam as round 0).
  2 new tests; 144 pass. Dry run on copied runs OK. Claude decided (delegated).

## 2026-12-17 19:35 — Pause from sleep (no data lost)
- 18:30 macOS forced a "Thermal Emergency Sleep" (laptop too hot); 19:01 charger unplugged + lid closed → clamshell sleep until 19:31.
- Jobs paused, not killed: random seeds 1–2 alive at round 6. Done so far: delight ×3, highest_grade ×3 (6/15).
- ~1 h lost. Asked Revanth to keep it plugged in, lid open, on a hard surface.

## 2026-12-17 21:45 — PRIMARY RESULT (Phase 3, round 10, exam)
- Battery hit 1% → Low Power Sleep 20:52 (~13 min); now on AC. 10/15 runs done (delight, highest_grade, random ×3; newest seed 1).
- Pre-registered analysis (`make_figures.py --two-level-primary`, on the 9 primary runs via links):
  - delight 48.1% (48.7/46.3/49.3), highest_grade 46.8% (47.7/47.0/45.7), random 42.0% (45.3/35.0/45.7); base 46.7%.
  - delight − highest_grade = +1.3, 97.5% CI −3.8 to +6.6, seeds split → no clear difference.
  - delight − random = +6.1, 97.5% CI −0.3 to +13.2, seeds agree → no clear difference (question-bootstrap +2.6 to +9.6, reported only).
  - Verdict: DOES NOT SHIP vs either. Honest reading: surprisal adds nothing detectable over "correct answers only"; random training on wrong answers slowly hurts.
- README filled with these numbers (also fixed 10%/26 → 20%/51). newest/upper still running.

## 2026-12-18 03:45 — Phase 3 complete (15/15)
- newest 44.6% (43.3/44.0/46.3). upper (train on all) 0.0% on all seeds: exam r4 48.7/45.0/26.3 → r8 0/0/0; outputs are runs of "+" (format 0%). Real collapse, not a grading bug (checked raw outputs). Same failure family as E4 pilot; hypothesis (untested): unclipped negative-advantage updates, no KL.
- Primary verdicts unchanged (re-ran on all 15; identical tables). README final except Revanth's "Who did what" line.
- Front-page chart = 3 primary rules only (`results/figures/phase3_primary/`), since the upper collapse squashes the axis; full 5-rule chart kept and linked. Claude decided (delegated).

## 2026-12-18 14:40–15:30 PST — scheduled run: final pieces (Phase 1 chart, Phase 5 audit, repro notebook)
- Nothing was running (heartbeat 03:50, stale), so this run did the remaining Claude-side steps. No new training.
- **Phase 1 chart** `results/figures/phase1/accuracy_vs_step.png` (steps 0–150 only; seed 1's step-200 eval was
  left out on purpose, Amendment 8 reports Phase 1 at 150). Fixed a chart bug in `make_figures.py`: y-axis labels
  were rounded (a tick at 42.5% read "42%"); ticks now fall on whole numbers. All charts were redrawn; every
  table is byte-identical to before (only tick labels changed). Claude decided (delegated).
- **Phase 5 audit (pre-registered)** `scripts/phase5_audit.py` → `results/phase5_audit.md` (readable) and
  `.csv` (labels). The 20 highest-delight attempts delight picked in Phase 3 seed 1. Claude's first reading:
  **13 breakthrough** (correct reasoning, sometimes messy), **7 lucky** (right number, broken reasoning: e.g.
  divides 50 by 9 cars then rounds to 5), **0 grader errors**. The 3 top-ranked were all lucky.
  #20 boxed "50\text{R}" and the grader read 50: lenient, but the answer is right, so not a grader error.
  - Plain English: delight likes correct answers the model found *surprising*. Reading them, many of the most
    surprising correct answers are ones where the model stumbled onto the right number with nonsense steps. That
    fits the main result (surprise added nothing over "just pick correct answers"), but it is 20 examples from one
    seed and we did not read highest-grade's picks for comparison, so it is a hint, not a finding.
  - **Revanth: please fill `revanth_label` in the CSV** (your call is final), and `human_verdict` in
    `results/phase0_handcheck_review.csv` if you have time.
- **Reproducibility:** `results/run_records/` (28 MB) holds compact copies of all 15 Phase 3 runs and 3 Phase 1
  runs (settings, training log, picks, graded exam answers; answers cut at 600 characters; local paths scrubbed).
  `notebooks/01_reproduce_results.ipynb` rebuilds every table/chart/verdict from them and checks they match;
  tested here: Phase 1 and Phase 3 tables identical. Claude decided (delegated).
- README: added the Phase 5 audit paragraph, the Phase 1 chart link, and the notebook in "Reproduce". 144 tests pass.
- Not done, on purpose: Phase 1 seed 1 → step 300 (optional; would not change any reported result, and a long
  hot GPU job right before submission risks the laptop sleeping/overheating). Claude decided (delegated).
- **Project status: all Claude-side phases are done.** What remains is Revanth's: the "Who did what" line in the
  README, their audit labels, deciding how to share the private repo (privacy check before any public step), and
  writing + submitting the application note. Scheduled task `delight-project-resume` disabled.

## 2026-12-19 — Repo cleanup (Revanth's request)
- Project wrapped up.
- Removed all comments and docstrings from the Python code (Revanth asked). stream.py's config "notes" no longer copies the docstring. 144 tests pass.
- README "Who did what" rewritten in Revanth's voice.
- 2026-12-19: Added short one-line comments to the Python code (Revanth asked): file purpose, one per function, a few at key steps. Code unchanged (syntax-tree check), 144 tests pass.
- 2026-12-19: Revanth hand-checked the 20 sampled answers (human_verdict column, Claude typed Revanth's spoken verdicts): 20/20 agree with the grader. README wording restored to "hand-checked".
