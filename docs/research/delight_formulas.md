# Delight formulas: papers vs our implementation

Sources: Osband 2603.14608 (DG); 2603.20521 (distributed friction); 2603.20526 v2 (Kondo gate); Mei & Osband 2605.11908; google-deepmind/egg `losses/dg.py`, `losses/kondo.py`.

## 1. Exact definitions

- Surprisal: l_t = -log pi_theta(A_t | H_t), per action, under the **current learner** policy. For LMs the action is a token in the egg code.
- Advantage U_t: any advantage estimate. Delight chi_t = U_t * l_t.
- DG gate: w_t = sigmoid((chi_t - lambda)/eta). eta = 1 throughout. The original DG paper has no lambda (lambda = 0). Gate is held fixed (stop-gradient).
- Update: Delta theta ∝ sum_t w_t * U_t * grad log pi_theta(A_t|H_t).
- Gate origin: argmax_w chi*w + eta*H(w), which gives w* = sigmoid(chi/eta).
- Kondo: argmax_w chi*w - lambda*w + eta*H(w), so w* = sigmoid((chi - lambda)/eta). lambda is the "price" of a backward pass. eta -> 0 gives the hard rule 1{chi > lambda}.
- Continuous actions (DG paper): log-density clipped to [-10, 10], or batch-whitened delight.

## 2. Advantage and baseline

- DG paper: transformer task uses an empirical mean baseline.
- Friction paper: oracle baseline on MNIST, b = 1/2 in the bandit, **per-prompt mean reward** on token reversal. Rewards lie in [-1, 1] with no normalisation.
- Kondo paper: grouped baseline, 10 prompts x 10 samples, mean per prompt, no std normalisation (GRPO-like).
- egg: `rewards - group_mean` (or global batch mean), detached. Sequence-level advantage broadcast to every token.
- The paper warns the gate is nonlinear in U. Doubling rewards pushes the gate toward a hard threshold, so U should be O(1). A different baseline moves DG's expected direction, not just its variance. DG still wins under four baselines, including zero.

## 3. Surprisal: per token, current policy

- egg computes `surprisal_tok = -lp_pol_answer` from the learner forward pass. Behaviour log-probs (`sample_log_probs`) are used **only** in an optional KL anchor, never in the gate or importance weights.
- Per-token delight = sequence advantage x token surprisal. There is no sequence-level aggregate in either egg file.

## 4. Kondo selection rule (egg and paper)

- Fixed-rate mode: **deterministic top-k** over the whole batch. Paper: top ceil(rho*|B|) samples. egg: top k = round(pct_learn * valid tokens) tokens, pooled across the batch, with ties kept via a 1e-6 slack. rho in {0.03, 0.05, 0.1, 0.2, 0.5, 1}; the headline result uses rho = 0.03.
- Fixed-price mode: G ~ Bernoulli(sigmoid((chi - lambda)/eta)), **stochastic**. lambda = 0 gives the "adaptive" variant with variable rho.
- Survivors get **uniform weight**: the plain PG term U * grad log pi, with no sigmoid reweighting. egg divides the loss by *all* valid tokens, not by the number kept.
- lambda is not tuned directly in fixed-rate mode. Selecting top-rho is equivalent to setting lambda to the (1-rho) quantile of chi in the batch.

## 5. Staleness (friction paper)

- Surprisal comes from the **learner's current** policy. No behaviour probabilities and no importance weights.
- Actors use a uniformly sampled checkpoint from the last D+1 learner checkpoints.
- Results:
  - Token reversal, D = 30: DG reaches near-zero error, baselines stall about 10x higher. At D = 100 DG beats every baseline at D = 1.
  - MNIST up to D = 1000: DG beats importance-weighted PG that was given exact behaviour probabilities.
  - Logit mismatch sigma = 0.3: DG error < 1%, baselines > 30%.
  - Actor bugs p = 3e-3 (all-zeros trajectories): handled.
  - Combined frictions: DG solves H* ≈ 13 vs PMPO 8, PPO 5, PG 3.5.
- Proposition 2: any gate that depends only on learner probability must suppress rare successes along with rare failures. The advantage sign is required.
- All of this is controlled diagnostics, not an end-to-end distributed system.

## 6. Mei & Osband

- Tabular bandits and MDPs: zero-temperature DG (EG, update theta += eta*[U]_+) escapes a suboptimal corner in time logarithmic in the initial probability ratio. It has global O(1/t) convergence.
- At eta > 0, harmful actions are suppressed polynomially. The surprisal factor is essential: gating by advantage alone is not enough.
- Counterexample: with shared parameters and conflicting states, DG can have a suboptimal fixed point.

## 7. Author-stated failure modes

- Gambling regime: a rare suboptimal arm with sigma/Delta >> 1 yields lucky "breakthroughs". No per-sample statistic can tell them apart.
- Token-level credit assignment: a surprising token in a successful response may be incidental. Span or trajectory-level gates "may be more appropriate" for LMs.
- Advantage or baseline errors change which samples are kept.
- Positive-delight gating discards negative evidence, such as rare catastrophic failures.
- Deliberate bias; convergence is open. Reward corruption above about 1e-2 hurts DG. At sigma >= 3 mismatch, all methods fail.
- Savings are counted in backward passes, not wall-clock. A kept token still backpropagates through its prefix.
- Untested at LLM or RLHF scale, and tasks have unambiguous rewards.

## 8. Mismatches with our implementation

| # | Ours | Papers | Verdict |
|---|------|--------|---------|
| 1 | Token gate sigmoid(A*(-log pi_cur)/1), detached, times -A log pi | Identical to DG and egg | Match |
| 2 | Sequence version uses **mean** token surprisal | Per-action surprisal. egg is per token only. Appendix E suggests span or sequence gates for LMs | Defensible, but a deviation. Mean is length-invariant but compresses chi toward 0 (~0.1-2 nats), so the gate sits near 0.5 and eta = 1 is weak. Consider the sum (true sequence surprisal), or tune eta/lambda. Document it as non-paper |
| 3 | Baseline = **running mean** across a stream | Per-prompt group mean (or oracle). Baseline shifts DG's direction | Defensible, since one attempt per prompt allows no group baseline. Problem difficulty is mixed in, so U is biased by prompt. Prefer a per-prompt or per-bucket baseline if it is available. Keep U in [-1, 1] |
| 4 | Surprisal under current learner, detached | Same | Match. Recompute at train time and **do not** reuse stored behaviour log-probs |
| 5 | Selection: top 10% of attempts by chi = U * mean surprisal | Top rho of the batch, deterministic, rho in 0.03-1 (egg pools tokens) | Defensible. The unit is sequence, not token. Needs a defined pool (batch or sliding window). Rate 10% is in range |
| 6 | Top 10% regardless of sign | Fixed-rate paper variant also ignores sign. Adaptive lambda = 0 keeps only chi > 0 | **Change**: add chi > 0 floor, otherwise a batch of all failures trains on its least-bad failures |
| 7 | Train kept samples with plain PG | Matches DG-K (uniform weight U * grad log pi) | Match. Normalise as egg does (by all tokens) or know the effective LR scales with kept fraction |
| 8 | No lambda, no stochastic gate | lambda = 0 default. Stochastic only in fixed-price mode | Fine |
| 9 | Stale stream data, no importance weights | Paper says none are needed for DG | Defensible, but evidence is small-scale diagnostics only. Monitor learner-vs-behaviour log-prob gap (egg's `logp_stats`) |
| 10 | Failures nearly never trained on | Authors flag lost negative evidence and the gambling regime | Defensible for verifiable rewards. If rewards are noisy or preference-based, add a gamble check or a |chi| gate |

Caveat: no single-source result covers LMs. Evidence is token reversal (2 layers, d = 64), MNIST, and tabular bandits.
