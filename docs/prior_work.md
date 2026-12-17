# Prior-work search (Phase 0), 2026-12-16

Done by a Claude helper agent (academic sources). "VERIFIED" means the agent opened the source.
Claude has not yet re-checked every item personally; items we lean on in the write-up must be
re-read by Revanth or Claude before citing.

## Verdict

**Partially.** No paper applies delight or the Kondo gate to language-model RL as its method, and
nothing picks attempts by delight in a streaming / budgeted LLM setting. Closest:

- **Probe the Harness** (arXiv 2610.02911, Taiheng Pan, Oct 2026). Stale-data RL on GSM8K. Correction
  after reading the paper: main experiments are Qwen2.5-Math-1.5B with full fine-tuning; Qwen2.5-0.5B and LoRA
  each appear only in one appendix row. Still close to our setup. Cites Delightful Distributed PG
  but uses its own surprisal-based down-weighting (SAN), not delight. Main point: four setup bugs
  produced a fake win; ends with a checklist ("PTH"). **Read before Phase 3/4.**
- **Target Policy Optimization** (2604.06159, Kaddour, Apr 2026): delight only as a toy-task baseline.
- **Training LMs to Fail Gracefully** (2610.20401, Oct 2026): delight only as a baseline on a small maze task.
- **open-instruct PR #1628** (allenai/open-instruct), "Add Delightful Policy Gradient loss and Kondo
  Gate to GRPO", by Finbarr Timbers, opened 20 Apr 2026, **closed unmerged as stale on 8 Nov 2026**.
  VERIFIED by Claude via `gh`. It implements per-token delight gating and the Kondo gate in AI2's GRPO
  code. Its test plan only checks that the code runs (loss decreases, gate skips ~50% of samples);
  it reports **no accuracy comparison** against plain GRPO. Side note: the description says the gate
  "skips high-chi samples and passes low-chi samples", which is the opposite of the paper's intent;
  might be a wording slip or a bug — we can't tell without reading the code.
  Meaning for us: delight *has* been coded into an LLM RL library, so we must not claim "first
  implementation." What still appears unclaimed is a measured comparison, and the budgeted-stream +
  staleness question.

## The delight papers (verified facts)

1. **Delightful Policy Gradient**, Osband, 2603.14608, v1 only (15 Mar 2026). **Published in the
   Reinforcement Learning Journal / RLC 2026** (corrects the handoff note that it listed no venue).
   Tests: bandits, MNIST contextual bandit, 2-layer Transformer token reversal, 28 DM Control tasks.
   Conclusion names large-scale transformer training and RLHF as open.
2. **2603.20521**, Osband. Now titled **"Delightful Policy Gradient under Distributed Friction"** (v3,
   20 Nov 2026). NeurIPS 2026 poster. Controlled diagnostics incl. staleness and reward corruption.
3. **Does This Gradient Spark Joy?**, Osband, 2603.20526 (v2 20 Nov 2026). NeurIPS 2026 poster.
   Kondo gate: keeping ~3% of gradient terms beats standard PG on MNIST/bandits/token reversal.
   Known failure: rare actions with high reward variance.
4. **Delightful Gradients Accelerate Corner Escape**, Mei & Osband, 2605.11908. Mostly theory.

Also by Osband, no language models: Delightful Exploration (2605.13287), Planning to Learn (2610.03667).

## Related work to position against

- **Token weighting by surprisal/entropy:** STARE (2606.19236; advantage × surprisal four quadrants,
  conceptually closest, doesn't cite Osband); Relative Surprisal Index (2606.31575); high-entropy
  minority tokens (2506.01939); low-probability tokens over-dominate (2505.12929); EAPO (2609.33781).
- **Choosing samples under a budget:** PODS (2504.13818, subset of rollouts by reward variance);
  GRESO (2506.02177); online difficulty filtering (2504.03380); learnability (2502.12272);
  DAPO dynamic sampling (2503.14476); advantage-prioritized replay (2606.04560, pick by |advantage|).
- **One rollout per prompt:** FlashREINFORCE (2611.18627, batch-mean baseline); BASIS (2605.27293);
  SPO (2509.13232, per-prompt value tracker); REINFORCE++ (2501.03262); Rethinking Groups (2606.17250).
  Trajectory's "You Only Rollout Once" field note (2 Nov 2026): GS1 = similarity-weighted baseline.
- **Stale rollouts:** M2PO (2510.01161); AReaL (2505.24298); Async RLHF (2410.18252); collapse
  scaling laws for async GRPO (2607.01083); TOPR (2503.14286).
- **Small models on GSM8K:** Qwen reports 49.6 for Qwen2.5-0.5B-Instruct. SimpleRL-Zoo (2503.18892):
  0.5B base 36.7 → 49.5 with RL. Warnings that gains may be format or contamination: Spurious Rewards
  (2506.10947), 1-shot RLVR (2504.20571), Wu et al. (2507.10532).

## Suggested changes to the plan (agent's suggestions, not yet decided)

1. Read Probe the Harness; adopt its checklist; consider a truncated-importance-sampling baseline in Phase 4.
2. Add a "pick by |advantage|" baseline in Phase 3, so delight must beat more than random / correct-only / newest.
3. Choose the one-rollout baseline deliberately (running mean vs. similarity-weighted, GS1-style).
4. Keep reporting format compliance separately (already planned).

---

## Code, Hugging Face and social search (second helper agent), 2026-12-16

**Verdict: yes, people have tried delight on language-model RL in code and informal experiments.
Every reported result so far is null or within noise.** None of it is a peer-reviewed paper.

- **google-deepmind/egg** (Apr 2026): Osband's own JAX code, "RL on LLMs" simulated with tiny
  transformers on token tasks. Delight loss + a Kondo variant. No real LLM runs.
- **UAACC/grpo_exploration** (VERIFIED by Claude: repo exists; student is Qwen2.5-0.5B-Instruct,
  GSM8K among datasets, delight applied to *teacher* rollouts from Qwen2.5-Math-7B). Agent-reported
  numbers (Claude did not re-check them): GSM8K base 47.92; delight-offline 50.16 vs. plain
  imitation of correct answers 50.21. Their conclusion: the gate isn't the bottleneck; most tokens sit
  in groups with zero advantage. **Closest to our Phase 2. Must cite.** Difference from us: their
  extra data comes from a bigger teacher; ours is the model's own one-try attempts under a budget.
- **teilomillet/retrain** + blog teilo.xyz/posts/sepa: delight on Qwen3-4B and bigger, math. Found the
  raw gate is "dead": mean token surprisal ≈ 0.06, so ~99% of tokens get gate ≈ 0.5. Final results
  null (±0.5 percentage points), single seeds.
- **radixark/miles PR #2348** (open): same "gate barely fires at η=1" observation; also notes plain
  delight halves the effective learning rate (neutral gate = 0.5) and adds a 2·sigmoid "unit gain" option.
- **NVIDIA-NeMo/RL PR #2357**, **BY571/triebwerk**: delight added in code, no results.
- **rrmuller-ml/checkers PR #1** (Dec 2026, a checkers game, not an LLM): with stale rollouts, delight
  lost to importance-sampling clipping + centering.
- Confirmed absent (repo search): TRL, verl, OpenRLHF, prime-rl, ART, SkyRL, torchtune, slime.
- Hugging Face: no models/Spaces trained with delight.
- Trajectory "You Only Rollout Once" (Nov 2, 2026): GS1 = similarity-weighted baseline from other
  rollouts in the batch. No sample selection, staleness handling or surprise weighting.

## Claude's synthesis: what this means for the project

1. **Phase 2 (delight as a GRPO loss gate) is no longer new.** Others found it null on our exact model
   and task. Keep it only as a short replication/calibration step and cite them.
2. **The "dead gate" problem matters for loss weighting but NOT for picking.** Choosing the top 10% by
   delight is a *ranking*. Multiplying every delight score by the same positive number doesn't change
   the ranking, so tiny surprisal values don't break Phase 3 the way they break the loss gate.
3. **Phase 3 + 4 (picking one-try attempts under a budget, including stale ones) still looks unclaimed.**
   That is now the core contribution.
4. Stronger baselines needed: pick-by-|advantage| (or by advantage), and for staleness, an
   importance-sampling-corrected baseline. Report the share of attempts with zero advantage.
