# Harness checklist: setup bugs that could fake (or hide) a result

Written 2026-12-16, before any training result exists. Work through it before trusting any Phase 1–4
comparison, and again before the write-up.

**Source labels.** Each item is marked:
- **[PAPER]**: described in *Probe the Harness* (read by Claude on 2026-12-16 from the arXiv HTML page).
- **[GENERAL]**: standard pitfalls from general knowledge of this setup (Qwen + LoRA + Hugging Face
  `generate` on a Mac GPU). Not from the paper.
- **[CHECKED]**: Claude already ran the check, and the result is written next to it.

## The paper, and what it actually says

Taiheng Pan, *Probe the Harness: Setup Checks for Stale-Data RL Comparisons in Language Models*,
arXiv:2610.02911, v1 submitted 2 Oct 2026 (8 pages, cs.LG). https://arxiv.org/abs/2610.02911

The paper compares SAN, the author's own method (it down-weights tokens that are more surprising than
their answer's average), with truncated importance sampling (TIS) when the training data is stale.
In the first draft SAN won in two setups: verl with vLLM, and a single-GPU Hugging Face trainer.
Four setup details then turned out to be wrong. After fixing them, TIS matched SAN on verl, and in
the single-GPU trainer TIS kept learning steadily, though SAN still led there.
The author calls these "harness details", not bugs, and proposes seven checks ("PTH").

**Corrections to our earlier notes (`docs/prior_work.md`).** The main experiments use
**Qwen2.5-Math-1.5B** on GSM8K, with **full-parameter** updates in the single-GPU trainer.
Qwen2.5-0.5B shows up only in an appendix grid, as SAN-only runs at replay age 16 (no TIS
comparison). LoRA shows up only in one appendix row (Qwen2.5-Math-1.5B, rank 64, single runs).
So the setup is close to ours, but it is **not** "Qwen 0.5B + LoRA" as the main experiment.
The paper cites Osband's *Delightful distributed policy gradient* only in passing, as one of the
"behaviour-free" methods. It never tests delight.

**What the paper does not cover.** It does not discuss padding, position ids, EOS handling, dropout,
dtype, evaluation nondeterminism, test-set leakage, or format-only gains. Items on those topics
below are [GENERAL].

---

## Part A. The four harness details found in the paper, mapped to our code

### A1. The "old policy" in the ratio was recomputed, so the correction never fired [PAPER]
- **What happened.** The PPO/TIS ratio needs the probabilities the *sampler* used, π_sampling.
  verl was set to use probabilities *recomputed by the learner* instead. With one update per batch,
  that makes the ratio exactly 1, so clipping never activated and the "corrected" arm was really
  uncorrected GRPO. Two clues gave it away: the clip fraction was exactly 0 on every update, and
  the sampler-to-learner KL grew to about 7–9 nats/token.
- **How it would show up for us.**
  (a) **Phase 4 IS variant:** the weight min(π_current/π_sampling, 2) must use the log-probs
  **stored at sampling time** as the denominator. If the code recomputes them, every ratio is 1
  and "IS" turns silently into "delight-recomputed".
  (b) **Phase 4 delight-stored vs delight-recomputed:** if the "stored" surprisal is accidentally
  recomputed under the current model (or the "recomputed" one silently reads the stored field),
  the two arms become identical.
  (c) **Phase 3 delight** must use the stored sampling-time log-probs, as the pre-registration says.
- **Checks.**
  1. Log the distribution of π_current/π_sampling (min, median, max, and the share clipped at 2)
     every round. **All exactly 1.0 after round 1 means the bug.**
  2. Log the mean |stored − recomputed| log-prob per round. It should be about 0 in round 0
     (same model) and grow in later rounds. If it stays 0, both arms read the same numbers.
  3. Overlap between the delight-stored and delight-recomputed picked sets: 100% overlap in every
     round after round 1 is suspicious. (We report this overlap anyway.)
  4. Phase 1/2 are on-policy with one update per batch, so a ratio of 1 is correct there *by
     design*. That is why the pre-registration has no clipping. Make sure no ratio code is
     "accidentally" used there.

### A2. The data seed never reached one arm [PAPER]
- **What happened.** In verl's launch script, a variable holding extra arguments was overwritten
  when importance sampling was switched on. That dropped the seed, so all three "seeds" of TIS used
  the same data order. Fixing it shrank SAN's paired lead to 0.9 points.
- **How it would show up for us.** The paired design depends on every condition seeing **the
  same questions in the same order within a seed**. A launch script with per-rule special cases, or
  a default `seed=0` inside a function, would break the pairing without any error.
- **Checks.**
  1. Each run writes the ordered question IDs of its first 3 batches (Phase 1/2) or its first
     round's stream (Phase 3/4). Within a seed they must be **identical across all
     conditions/rules**; across seeds they must **differ**.
  2. Phase 3/4: the round-0 sampled attempts come before any training, so within a seed they
     should be identical across rules: the same texts, or at least the same question IDs and
     rewards. Keep the picking rule's randomness (e.g. `random`, tie-breaks in `newest`) on its
     **own** random generator, so picking can't shift the sampling randomness.
  3. Print each run's full resolved `config.json`, and diff configs across arms of the same seed.
     Only the intended field (`loss` / `rule`) may differ. (PTH check 2.)

### A3. The replay queue reused its first batch for 33 updates [PAPER]
- **What happened.** In the single-GPU trainer, the replay queue served batch 0 again and again until
  it had filled. The first 33 updates all trained on the same 48 answers, and 100 updates used only
  68 distinct batches. The data *age* looked right, but the *identity* of the batches was wrong.
  Under this bug TIS's reward collapsed to about 0. With unique batches it reached about 0.70.
- **How it would show up for us.** Phase 3/4's pool: an attempt might be picked twice (not removed
  after training), the pool might not refill, or `upper bound` might retrain old attempts. Also,
  `train_examples_used` (the x-axis of the main chart) might count picks instead of unique attempts.
- **Checks.**
  1. Give every attempt a unique ID (seed, round, position). Log the IDs trained on each round.
     Assert that **no ID is trained twice**, and that the count per round is 26 (or 256 for
     upper bound, 0 for lower bound).
  2. Assert `train_examples_used` = the cumulative number of distinct trained IDs.
  3. Log the age distribution of picked attempts (current round minus sampled round) per rule.
     `newest` should be mostly age 0; `delight` and `highest_grade` will vary. This also tells
     Phase 4 how stale the data really is.

### A4. The implemented loss didn't match the written equation [PAPER]
- **What happened.** Two SAN variants were described as "the same, but with a different anchor".
  In the code they also used a different **normaliser**, so two things changed at once. The numbers
  stayed the same, but what they meant changed.
- **How it would show up for us.**
  (a) The pre-registration says the loss is "averaged over all generated tokens in the step". If the code
  averages per answer and then over answers, long answers are weighted differently.
  (b) **Phase 3 minibatches:** 26 picks split into minibatches of 8 gives sizes 8, 8, 8, 2. If each
  minibatch is averaged over its own tokens, the 2-answer minibatch gets as much weight per update
  as an 8-answer one. Whatever rule's attempts land there get extra weight.
  (c) Delight halves the gradient (the neutral gate is 0.5). This is already stated in the
  pre-registration, but the write-up must not describe delight as "the same step size".
- **Checks.**
  1. A unit test for each loss (`pg`, `delight_tok`, `delight_seq`, Phase 3 PG, Phase 4 IS) on a
     tiny fixed input, comparing loss and gradient with the equation worked out by hand. (PTH check 4.)
     `src/rl.py` documents token-level aggregation with N = all tokens in the step. Confirm that
     `tests/test_rl.py` covers it.
  2. Write down the exact Phase 3 minibatch normaliser in `LOG.md` (decide *before* results):
     tokens in the minibatch, or tokens in all 26? Use the same for every rule.

### A5. The other PTH checks [PAPER]
- **Baseline stable range (PTH check 5).** Before comparing, find where each baseline breaks down
  at its intended settings. For us: Phase 3 reuses the Phase 1 learning rate, but the batches differ
  (26 single attempts with a running-mean baseline, not 64 grouped attempts), and the
  pre-registration does not state the Phase 3 LR. Check on **dev**, with seed 1 only, that `random`
  and `highest_grade` don't collapse or diverge over 10 rounds at that LR. Log the result before
  running the full grid.
- **Paired differences per seed (PTH check 6).** Already in the pre-registration. `src/stats.py`
  reports per-seed differences next to every CI.
- **Code and log review (PTH check 7).** Before the write-up, check every number in it against the
  run logs, line by line.
- **Gradient clipping as a hidden factor [PAPER, side finding].** In the paper the global clip
  (norm 1) fired on 94–95 of 100 updates for one variant but only 12–19 for another. That changed
  the margins (one seed went from 5.9 to 2.0 points). For us: delight's gate halves gradients, so
  clipping will fire more often for GRPO than for delight, which partly cancels the halving.
  **Check:** log the pre-clip gradient norm every update (`train_step` already returns it).
  Report the fraction of updates that were clipped, per arm.
- **Metric mismatch [PAPER].** The paper's first grid used last-10 training reward, not held-out
  accuracy, and that is part of why rankings flipped. We use held-out greedy exam accuracy only.
  Never report training reward as the result.

---

## Part B. Standard pitfalls for our exact setup [GENERAL]

### B1. Left-padding and position ids
- **What.** Batched generation pads on the left. If the training forward pass builds position ids
  differently from `generate` (e.g. counting pads), log-probs differ depending on how much padding
  a row got.
- **Ours.** `src/rl.py::_build_batch` builds position ids the way `generate` does (cumsum of the
  attention mask). `common.generate_batch` asserts left padding.
- **Check.** Score the same answer (a) alone and (b) in a batch next to a much longer prompt. The
  per-token log-probs must agree to within about 1e-3 (fp32) or about 2e-2 (bf16).

### B2. EOS and pad tokens in the log-probs
- **What.** Qwen2.5-Instruct stops at `<|im_end|>` (151645) and also lists `<|endoftext|>` (151643)
  as an end token, and **the pad token is `<|endoftext|>`**. Building a mask with `ids != pad_id`
  would wrongly drop a real `<|endoftext|>` stop token, and it would also count padding after the
  stop as answer tokens if the cut is wrong.
- **Ours.** `rl.py` cuts at the first stop token, keeps it (so the model learns to stop), and masks
  by explicit lengths, not by pad id. That is good.
- **Check.** For a handful of samples, assert that `len(logprobs) == num_tokens`, that the last kept
  token is a stop id (unless truncated), and that no pad id appears after it. Truncated answers (no
  stop within 400 tokens) get reward 0. Log the truncation rate per arm, because a rule that picks
  long answers could change it.

### B3. Sampling log-probs vs training forward pass
- **What.** The stored "sampling-time" log-probs and the training forward pass can differ because of
  dtype (bf16 vs fp32), dropout being on, a non-1 temperature, top-k/top-p, or a repetition penalty
  (Qwen's shipped `generation_config.json` says top-k 20, top-p 0.8, temperature 0.7, repetition penalty 1.1 — checked 2026-12-16). Then
  surprisal measures the wrong distribution.
- **Ours.** `rl.sample` overrides all sampling settings to plain temperature 1.0. Log-probs come
  from a separate teacher-forced pass, and `rl.verify_sampling_logprobs` compares them with
  `generate`'s own logits. LoRA dropout is 0.
- **Checks.** (1) Run `verify_sampling_logprobs` on the Mac (MPS) and record max/mean |diff| in
  `LOG.md`. (2) Check that `model.config.attention_dropout == 0` (it is 0.0 in the shipped config) and LoRA dropout is 0. Otherwise
  `model.train()` vs `model.eval()` changes log-probs. (3) Log the dtype used for sampling and for
  training in `config.json`, and log the mean |stored − recomputed| in round 0 (it should be about 0).

### B4. LoRA adapter accidentally disabled (or not saved) at evaluation
- **What.** Evaluating inside `with model.disable_adapter()`, loading a checkpoint into a fresh base
  model without the adapter, or merging wrongly all silently grade the **base model**.
- **Ours.** `rl.evaluate` refuses to run if an adapter is disabled.
- **Checks.** (1) Step-0 exam answers must match the base model exactly: LoRA's B matrix starts at 0,
  so the outputs should be identical apart from known batch effects. (2) At later steps, log the
  LoRA weight norm and the number of exam answers that **changed** from step 0. Zero changed
  answers after training means the adapter isn't active. (3) After reloading a checkpoint,
  re-score 5 exam answers and compare with the saved log-probs.

### B5. Exam leakage [GENERAL + CHECKED]
- **What.** If exam questions also appear in the training stream, exam accuracy measures memorisation.
- **[CHECKED] 2026-12-16:** GSM8K `main` test (1319) vs train (7473), questions compared after
  whitespace normalisation: **0 exact matches** (also 0 ignoring case). Near-duplicates (shared
  10-word runs): 9 test questions share at least one run with a train question. Only 1 shares ≥ 50%
  of its runs, and it is a reused template with different numbers and a different answer. That
  question is in **dev**, not in the exam. **No exam question has a near-duplicate in train.**
- **Remaining risks.** (1) The Phase 3 stream and Phase 1 batches must draw **only** from the train
  split. Assert at startup that no training index comes from the test split, and that exam ∩ dev =
  ∅ (already asserted). (2) Qwen2.5 may have seen GSM8K test during pretraining. We can't check
  that. It affects the absolute level, but not differences between arms, which all share the
  same base model.
- **Note.** `data/exam_ids.json` / `dev_ids.json` on this Mac were (re)created with the Phase 0
  recipe (first exam IDs 11, 12, 16, 19, 23). **Compare them with the copies on Drive** before
  Phase 1.

### B6. Greedy evaluation is not perfectly deterministic
- **What.** Different batch sizes (different padding), different hardware (Colab T4 vs Mac MPS),
  or different kernels can flip a few greedy answers. That is noise of about 1 point that is not a
  training effect.
- **Ours.** Batch size fixed at 32, questions in sorted-ID order (the same batches as Phase 0), and
  Phase 0 is re-run on the Mac.
- **Checks.** (1) Run the base-model exam on the Mac twice at batch 32: count answers that differ
  (it should be 0; if not, MPS is nondeterministic and that sets our noise floor). (2) Run it once
  at batch 8 and count the flips. (3) Never compare a Colab number with a Mac number in a paired
  test.

### B7. Format-only gains
- **What.** RL can raise strict accuracy just by teaching the `\boxed{}` format, without better math.
- **Ours.** Phase 0: format compliance 94.0%, so at most about 6 points could come from format
  alone. `make_figures.py` puts format compliance and lenient accuracy next to strict accuracy.
- **Check.** For every claimed gain, compare the change in strict accuracy with the change in format
  compliance and in lenient accuracy. If strict rises but lenient doesn't, the gain is formatting.

### B8. Other things worth a line in the log
- **Truncation and length bias [GENERAL].** Token-level averaging weights long answers more, and
  truncated answers always get reward 0. Log mean answer length and truncation per arm and round.
- **Grader exploits [GENERAL].** Hand-check 20 high-delight attempts (already Phase 5) **and** 20
  random correct attempts, so reward hacking isn't attributed to delight alone.
- **Zero-advantage share [GENERAL].** In Phase 1/2, the fraction of groups that are all right or all
  wrong (already logged). If it is above about 80%, very few tokens get any gradient, and that
  explains null results (as UAACC/grpo_exploration found).

---

## Top 5 to act on before Phase 3 results are trusted
1. **A3**: unique attempt IDs; assert no attempt is trained twice; `train_examples_used` = distinct IDs.
2. **A2**: within a seed, identical question order and round-0 attempts across rules; separate RNG for picking.
3. **A1**: stored sampling-time log-probs used for delight-stored and as the IS denominator; log ratio
   spread, stored-vs-recomputed gap, and pick overlap every round.
4. **A4 + A5 clipping**: unit-test every loss against its equation; fix the Phase 3 minibatch
   normaliser (8/8/8/2 split) in `LOG.md`; log the clipped-update fraction per arm.
5. **B4 + B6**: step-0 equals base model; count answers changed by training; measure greedy noise on
   the Mac (a repeat run at batch 32, and batch 8).
