# Pre-registration: Phases 1–4

Written **2026-12-16, before any training result exists.** Only the Phase 0 base-model exam score
(46.7%) was known when this was written. Decided by Claude under Revanth's standing delegation
("continue until complete, I allow everything"); Revanth should review and may overrule. Any later
change to this file must be logged in `LOG.md` with the reason, and must say whether it was made
before or after seeing the results it affects.

## Shared setup (all phases)

| Item | Value |
|---|---|
| Model | Qwen/Qwen2.5-0.5B-Instruct, LoRA on all linear layers (q,k,v,o,gate,up,down), rank 16, alpha 32, dropout 0 |
| Prompt | `src/common.py` `build_prompt` (identical to Phase 0) |
| Reward | `grader.grade(...)["strict_correct"]` → 1 or 0 |
| Training sampling | temperature 1.0, top_p 1.0, max_new_tokens 400 |
| Evaluation | greedy, max_new_tokens 512, batch size 32, same code as Phase 0 |
| Exam | the fixed 300 questions in `data/exam_ids.json`. Never trained or tuned on. |
| Dev | the fixed 200 questions in `data/dev_ids.json`. Used for the one learning-rate choice in Phase 1. |
| Optimizer | AdamW, betas (0.9, 0.99), weight decay 0, grad-norm clip 1.0, constant LR after 5 warmup steps |
| Seeds | 3 per condition: 1, 2, 3. A seed fixes question order, sampling and LoRA init. Within a seed, every condition sees the **same questions in the same order** (paired design). |
| Precision | bf16/fp32 autocast as the hardware allows; recorded in each run's `config.json` |

**Statistics (all phases).** Primary metric: exam strict accuracy. Comparisons between two conditions are
**paired**: for each seed, take the per-question difference (0/1 vs 0/1) on the same 300 exam questions;
the 95% CI comes from a bootstrap that resamples questions *and* seeds (10,000 resamples). A difference
counts only if its CI excludes 0; otherwise "no clear difference." Every seed is reported. Format
compliance and lenient accuracy are reported alongside to catch format-only gains.

**Difficulty slices** (for the ship rule): number of lines in the GSM8K reference solution before `####`
(a proxy for reasoning steps): **easy ≤ 3, medium 4–5, hard ≥ 6.**

**Ship rule** (Revanth's poker rule): delight "ships" only if it's better than the reference rule overall
(CI excludes 0) **and** not significantly worse (CI entirely below 0) on any slice.

## Phase 1: plain GRPO baseline

- Each step: 8 training questions × 8 samples = 64 attempts. Advantage = (r − group mean) / (group std + 1e-4);
  groups with all-same rewards give 0 advantage (we log what fraction that is).
- Loss: on-policy policy gradient, `−A · log π(token)`, averaged over all generated tokens in the step
  (token-level aggregation). One gradient update per batch of attempts, so no ratio clipping is needed. No KL term.
- **LR choice (the only tuning):** seed 1 only, 60 steps each at LR ∈ {1e-5, 3e-5, 1e-4}; pick the best
  dev accuracy. Then 3 seeds × 150 steps at that LR. Exam evaluated at steps 0, 50, 100, 150.
- **Gate to continue:** step-150 exam accuracy beats the base model with a paired CI excluding 0.
  If not, fix the setup (steps, LR, rank) using **dev** only, log it, and repeat.

## Phase 2: delight as a loss gate (replication, not a novelty claim)

Same as Phase 1 at the chosen LR, 3 seeds × 150 steps, plus:
- **delight-token:** per token, χ = A · ℓ with ℓ = −log π(token) under the current policy (= the sampling
  policy, since we're on-policy); w = sigmoid(χ / η), η = 1, w detached. Loss `−w · A · log π`.
- **delight-seq:** ℓ = mean token surprisal of the whole answer; one w per answer, applied to all its tokens.
- Logged diagnostics: mean surprisal; share of tokens with w in [0.45, 0.55] (the "dead gate"); mean w.
- Known confound, stated up front: the neutral gate is 0.5, so delight roughly halves the effective step
  size vs. GRPO. We report this rather than retuning delight (no extra tuning for delight).

## Phase 3: the budgeted stream (the core experiment)

Per seed, a stream of GSM8K **train** questions in a seed-fixed order. 10 rounds. Each round:
1. The current model answers the next **256** questions, **one attempt each** (temperature 1.0).
   Stored per attempt: text, reward, per-token log-probs at sampling time, round number.
2. **Baseline (primary):** running mean reward over all attempts so far (including this round).
   Advantage U = r − baseline. **Baseline (secondary, if compute allows):** mean reward of the 16 most similar
   earlier questions by text-embedding cosine similarity (a simple GS1-style baseline).
3. Attempts join a pool of not-yet-trained attempts.
4. A picking rule selects **26** attempts (10% of 256) from the pool. They are trained on with the plain PG
   loss `−U · log π` (no gate, so rules differ **only** in what they pick), one pass, minibatch 8.
   Picked attempts leave the pool.
5. Exam evaluated after rounds 0, 2, 4, 6, 8, 10.

**Rules** (identical settings otherwise):
- **delight:** top 26 by χ = U · ℓ̄, ℓ̄ = mean token surprisal from the **stored** sampling-time log-probs.
- **random:** 26 uniformly at random from the pool.
- **highest-grade:** 26 at random among correct attempts (fill with random others if fewer than 26).
- **newest:** the 26 most recent attempts (ties broken at random).
- **upper bound:** train on all 256 attempts of the round (no budget).
- **lower bound:** no training.

Why "highest-grade" is the key comparison: with 0/1 rewards and a shared baseline below 0.5, every correct
attempt has the same positive U and every wrong one has a negative U. So delight's top 26 are almost always
correct attempts, sorted by how surprising they were. "highest-grade" picks correct attempts **without** looking
at surprise. delight vs highest-grade therefore isolates whether surprise adds anything. Picking by |U| alone
would be identical to highest-grade under this baseline, so it's not run separately for the primary baseline.
Under the secondary (similar-questions) baseline, U differs by question, and a "top-U" rule is added there.

**Primary comparison:** delight vs highest-grade, and delight vs random, at round 10 (paired, as above).
**Chart:** exam accuracy vs number of training attempts used, every rule, mean ± 95% CI over seeds.

## Phase 4: staleness

Using the Phase 3 stream at the same settings, 3 seeds:
- **delight-stored** (= Phase 3 delight) vs **delight-recomputed:** before picking, re-score every pool attempt
  under the *current* model (one forward pass) and use that surprisal.
- Report: overlap between the two picked sets, exam accuracy difference (paired), and the cost of the
  recompute (seconds and tokens processed per round).
- **IS variant (secondary):** delight-recomputed pick + loss weighted by the truncated importance ratio
  min(π_current / π_sampling, 2) at the sequence level (geometric mean over tokens).

## Phase 5 (analysis, decided now so it isn't chosen after the fact)

- The 20 highest-delight attempts from seed 1 of Phase 3 are labelled: real breakthrough / lucky right answer
  with wrong reasoning / grader or parsing error. Claude gives a first reading; Revanth makes the final call.
- Slice analysis exactly as defined above.

## Compute fallbacks (decided in advance)

If compute runs short, cut in this order: (1) Phase 4 IS variant, (2) Phase 3 secondary baseline,
(3) evaluation rounds 2/6 (keep 0, 4, 8, 10), (4) Phase 2 delight-seq. Seeds are never cut below 3 for any
reported comparison.

---

## Amendment 1 (2026-12-16 ~19:10 PST, BEFORE any training result exists)

Made by Claude (delegated) after the stats helper agent simulated the original plan. No Phase 1–4 run had
started, so no result could have influenced these changes.

1. **Primary CI method changed.** The original two-level bootstrap (resample seeds *and* questions) counts part of
   the noise twice. In simulation (3 seeds × 300 questions) its 95% CI was about 1.5× too wide (99–100% coverage).
   **New primary:** for each exam question, average the paired difference over the 3 seeds; bootstrap those 300
   per-question values (10,000 resamples) for the 95% CI. **A difference counts only if (a) this CI excludes 0 AND
   (b) all 3 per-seed differences have the same sign.** Rule (b) guards against seed luck, which the question
   bootstrap alone doesn't fully capture with only 3 seeds. The old two-level CI is still reported as a cautious
   secondary.
2. **Two primary comparisons in Phase 3** (delight vs highest-grade, delight vs random): each uses a **97.5%** CI
   (Bonferroni correction for 2 comparisons) instead of 95%.
3. **Phase 3/4 learning rate** = the Phase 1 learning rate (the original text didn't say).
4. **Phase 3/4 per-round training:** split the picked attempts into near-equal minibatches of at most 8
   (26 → 9/9/8); loss = token-mean within each minibatch; one optimizer step per minibatch; **E** passes (epochs)
   over the picked set. **E ∈ {1, 2, 4} is chosen in a pilot on the dev set**, using **seed 0** (not one of the
   reported seeds 1–3) and only the **random**, **upper-bound** and **lower-bound** rules. Delight is never used to
   choose E, so it can't be tuned in delight's favour. Pilot gate: the upper bound must beat the lower bound on dev
   at round 10. If no E passes, the budget is too small to show anything; we'd then log that and raise the budget
   to 20% (51 per round) before running any reported seed.
5. **Slices:** exam slice sizes are easy 148 / medium 112 / hard 40. The hard slice is small (CI roughly ±18 points),
   so "not significantly worse on any slice" is a weak check there. We'll say that plainly in the write-up.
6. **Harness checks** from `docs/harness_checklist.md` become required tests before Phase 3: unique attempt IDs
   (no attempt trained twice; `train_examples_used` counted from unique IDs); within a seed, all rules share question
   order and the round-0 attempts; the picking rule has its own random generator; stored sampling log-probs are kept
   separate from recomputed ones; the step-0 exam equals the base model; greedy-eval noise is measured on the Mac
   (exam re-run at batch 32, plus once at batch 8).

## Amendment 2 (2026-12-16 ~19:30 PST, BEFORE any training result exists)

Simulation of Amendment 1 (`results/stats_simulation_2026-12-16.txt`): the question bootstrap is well calibrated
when seed-to-seed spread is small (≤ ~1.5 accuracy points), but under-covers when it's larger. Power with 3 seeds is
low: a +3 point effect is usually missed; +5 points is found about half the time.

Decision (Claude, delegated):
1. **Measure the seed spread first.** After Phase 1, compute the SD of exam accuracy across the 3 GRPO seeds at step 150.
2. **If that SD ≤ 1.5 points:** keep Amendment 1 as the primary rule.
   **If it's > 1.5 points:** for every reported comparison, the primary CI becomes the **two-level bootstrap**
   (seeds × questions, which over-covers rather than under-covers), and Phase 3 adds seeds 4 and 5 for every rule if
   compute allows.
3. **The write-up will state the detectable effect size honestly** ("with this many seeds we could reliably detect
   differences of about X points; smaller effects can't be ruled out"), so a "no clear difference" is never presented as
   "no difference."
4. Slices block shipping only if they're clearly worse by the same amended rule (CI below 0 AND all seeds negative).

## Amendment 3 (2026-12-16 ~19:40 PST, BEFORE any training result exists): optional extensions

Added because they matter for a production continual-learning setting (noisy graders, compute cost). They run
**only after** Phases 1–4 are complete, in this order, if compute allows. They're reported as secondary.
- **4b. Noisy grader ("false delight" stress test):** repeat Phase 3's delight, highest-grade and random rules with
  10% of training rewards flipped at random (the exam is still graded correctly). Question: does delight amplify
  grader mistakes more than the simpler rules? 3 seeds.
- **4c. GS1-style baseline as a main condition:** Phase 3 with the similar-questions baseline (secondary baseline in
  the original plan) for delight, top-U and random. This is the closest match to how Trajectory computes advantages
  for one-try attempts.
- **Cost reporting (all phases):** wall-clock seconds and tokens processed per rule, split into sampling, scoring
  (forward only) and training (forward + backward), so results can be read as "accuracy per unit of compute."

## Amendment 4 (2026-12-16 ~19:55 PST, BEFORE any training result exists)

From the training-code smoke tests (3 steps each; not results):
1. **Training max_new_tokens 400 → 512** (same as evaluation). At 400, about 25% of sampled attempts were cut off and
   scored 0, which would partly reward *shorter* answers instead of better math. Applies to all phases.
2. **Precision fp32** for sampling and training: bf16's log-prob rounding error (up to 0.26 nats) is as large as the
   surprisal effects we measure. Costs ~35% more time.
3. Confirmed implementation details: group std uses n−1; LR warm-up = (step+1)/6 × LR for steps 0–4; the token-average
   denominator counts all tokens in the step (including zero-advantage answers); if every advantage is 0, no optimizer
   step at all.
4. LR pilot (Phase 1) evaluates on dev at steps 0, 30 and 60; the LR with the best dev accuracy at step 60 wins
   (ties → the smaller LR).

## Amendment 5 (2026-12-16 ~20:40 PST, BEFORE any Phase 1 result exists; only LR-pilot training curves have been seen)

From `docs/research/small_model_rl_recipes.md`: the closest published number (verl's GRPO-LoRA baseline) is
Qwen2.5-0.5B-Instruct GSM8K 49.6 → 54.3 (+4.7) with far more compute than ours; our budget plausibly gives +2 to +6.
"Spurious Rewards" shows Qwen models can gain from random rewards. Therefore:
1. **Optional control (after the core phases, if compute allows): GRPO with random 0/1 rewards** (same settings,
   3 seeds). If it gains as much as real GRPO, Phase 1's gain isn't evidence of learning from the reward signal.
2. The Phase 1 gate stays as written. If it fails, the first fix is more steps (300), chosen on dev, not on the exam.
3. (Amendment 5, cont.) From `docs/research/selection_baselines.md`: published selection methods (PODS, GRESO,
   difficulty/learnability filtering) need several attempts per question, so they don't apply to one-try streams.
   The applicable one is picking by |advantage| (as in prioritized rollout replay, 2606.04560). Under the running-mean
   baseline, |U| ranks all correct attempts first when the baseline is < 0.5 and all wrong ones first when it's > 0.5,
   so it's degenerate there; it is added as **top_abs_u** only in Phase 4c (similar-questions baseline), alongside top_u.
4. From `docs/research/trajectory_context.md`: GS1's baseline is a similarity-weighted average of *other* rollouts'
   rewards (self excluded); its similarity kernel isn't public. Our kNN baseline (16 nearest other questions by
   base-model embedding, self excluded) is described as "a simplified GS1-style baseline," never as GS1 itself.
5. (Amendment 5, cont.) From `docs/research/delight_formulas.md`: our token gate matches the papers and DeepMind's
   `egg` code. Change: **delight picks only attempts with χ > 0** (the paper's λ = 0 variant); if fewer than `budget`
   qualify, it trains on fewer and logs it. (Expected to almost never bind: each round has ~100+ correct attempts.)
   Kept as designed, with reasons recorded: mean (not summed) token surprisal for the sequence score, so long answers
   aren't favoured just for being long; running-mean rather than per-question baseline (one try per question).

## Amendment 6 (2026-12-16 ~22:40 PST): clarifications and run order. Only LR-pilot dev numbers have been seen
(1e-5 → 50.0%, 1e-4 → 51.0%; 3e-5 pending); no Phase 1–4 result exists.
1. **Phase 3 E-pilot, exactly:** seed 0, dev set, 10 rounds. Rule *random* at E = 1, 2, 4, plus *upper* at E = 1.
   Choose the E with the best random-rule dev accuracy at round 10 (ties → smaller E). Gate: upper (E=1) must beat
   the base model's dev score (52.0%, = the lower bound) at round 10; if not, raise the budget to 20% as already stated.
2. **Run order** (Phase 3 is the core, so it goes before the Phase 2 replication): Phase 1 (3 seeds) and the E-pilot
   in parallel → Phase 3 → Phase 4 → Phase 2 → extensions (4b, 4c, random-reward control).

## Amendment 7 (2026-12-17 ~08:25 PST). Seen at this point: Phase 1 exam accuracy at steps 0/50/100/150 for seeds 1 and 2 (seed 1: 46.7/47.3/47.7/45.3; seed 2: 46.7/47.3/50.7/52.3), seed 3 step 0 (46.7), and their training curves. No E-pilot or Phase 3/4 result exists.
1. **The Phase 1 gate cannot pass at 150 steps.** Seed 1 is below the base (−1.3 points), so rule (b) of Amendment 1
   (all seeds same sign) fails whatever seed 3 shows. Seed 3 still runs to step 150 and all three are reported.
2. **Pre-registered fix (Amendment 5.2): 300 steps.** 300 was fixed before any Phase 1 result, so nothing is chosen
   from data and no dev search is needed. Implementation: each seed's run **continues from its own step-150 checkpoint
   to step 300** (exam evals at 200, 250, 300). This is the same computation as a fresh 300-step run (constant LR after
   warm-up; question order and random state come from the seed and the checkpoint; resume was tested to reproduce an
   uninterrupted run exactly). The gate is then judged at step 300 with `scripts/phase1_gate.py --step 300`.
3. **No further looks.** 300 is the last Phase 1 extension. If the gate fails at 300 too, Phase 1 is reported as
   "plain GRPO did not clearly beat the base model within our compute," and Phase 3 still runs **if and only if** the
   E-pilot budget gate passes (upper bound beats base on dev). Reason: Phase 3's question is relative (which rule is
   better), and the E-pilot gate checks directly whether the stream's training moves the model. The Phase 1 null would
   then be stated prominently next to every Phase 3 result.
4. **Seed spread.** With 2 seeds the step-150 seed SD is ~5 points, far above Amendment 2's 1.5 threshold, so the
   two-level CI will very likely be primary, and the honest detectable-effect statement will be large. Phase 3 adds
   seeds 4 and 5 if compute allows (Amendment 2).

## Amendment 8 (2026-12-17 ~13:45 PST): deadline plan. Seen at this point: Phase 1 seeds 1–2 at steps 0–150 (Amendment 7), seed 3 at steps 0/50/100 (46.7/43.0/49.7), seed 1 at step 200 (44.0); E-pilot dev at round 10: random E1 53.0%, random E4 0.0% (collapsed). No E2, upper, Phase 3 or Phase 4 result exists.
Revanth must submit by 2026-12-18 ~17:00 PST. Compute left is ~27 h of a 2-job Mac. Changes, all chosen for compute, none tuning any rule:
1. **Phase 1 extension to 300 steps paused** (seed 1 stopped at step 220, checkpoint kept; seeds 2, 3 not extended).
   Phase 1 is reported at step 150 for all 3 seeds (`phase1_gate.py --step 150`), plus seed 1's step-200 result
   (44.0%) labelled as an unfinished extension. It is resumed only if Phase 3 ends with time to spare. Phase 3 never
   depended on it (Amendment 7.3). Seed 1's step-200 number had been seen; it is reported whatever it is.
2. **Phase 3 exam evals at rounds 4, 8, 10** (the pre-registered compute cut #3 drops 2 and 6). Round 0 is not re-run:
   the evaluation is deterministic and round 0 is the untouched base model, which matched the base 300/300 in every
   Phase 1 seed and on dev in the E-pilot. The base exam score (46.7%) is used as round 0.
3. **Phase 3 run order:** delight, highest_grade, random for seeds 1–3 first (the two primary comparisons), then
   newest, then upper. If time runs out, upper and then newest are cut and reported as not run.
4. **Cut:** Phase 4, Phase 2, extensions (4b, 4c, random-reward control), seeds 4–5. Reported as not done.
   Phase 5 audit (top-20 delight picks, Phase 3 seed 1) is kept. The two-level CI is primary (seed SD > 1.5, Amendment 2).
5. Pilot gate fallback is automated as pre-registered: if upper (E=1) does not beat 52.0% dev, budget = 51 (20%).
