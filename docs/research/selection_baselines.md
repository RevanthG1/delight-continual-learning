# Selection baselines for the one-try budgeted stream (2026-12-16)

Setting: one attempt per question, 0/1 reward, baseline = running mean, train on 10% of attempts per round.
VERIFIED = page opened and read this session (arXiv abs and/or HTML). UNVERIFIED = seen only in a search snippet or recalled.

## Summary table

| Source | Selects on | Needs several rollouts per prompt? | Fits one-try? |
|---|---|---|---|
| PODS | reward variance of a subset | Yes (n per prompt) | No |
| GRESO | prompt's recent zero-variance history | Yes | No |
| Online difficulty filtering | per-prompt pass rate | Yes (G=16) | No |
| Learnability | per-question success variance | Yes | No |
| Advantage-prioritized replay | per-rollout abs advantage | Group advantage; sampling itself is per-rollout | Yes, partly |
| RFT / RAFT / ReST-EM | correct only | Usually several, but the filter is per-sample | Yes (= our highest-grade) |
| RIFT, ProFit, InfoSFT | reward-weighted loss, or token probability | No | Loss weights, not picking |

## Each source

**PODS** (Xu, Savani, Fang, Kolter; https://arxiv.org/abs/2504.13818) VERIFIED (abs and HTML).
- Rule: from n rollouts per prompt, train on m < n chosen as S = argmax over |S|=m of Var({r_i : i in S}). For binary rewards this is the m/2 highest and m/2 lowest rewards. Advantages are recomputed over the selected m.
- Needs a group per prompt. With one try per question there is no within-prompt variance to maximise. Not applicable.
- Gain: reaches vanilla GRPO's peak test accuracy at least 1.7x faster; Table 3 gives 1.7x to 3.0x (e.g. Qwen2.5-3B GSM8K 2.0x). The page gives no exact accuracy points.

**GRESO** (https://arxiv.org/abs/2506.02177) VERIFIED.
- Rule: before rollout, skip prompt i with probability pf = 1 - pe^z_i, where z_i is the count of its most recent consecutive zero-variance results. 8 responses per prompt.
- Selects questions, using per-prompt history. In a stream where each question is seen once there is no history. Not applicable.
- Gain: up to 2.4x rollout speedup, 2.0x total time, up to 3.35x fewer rollouts, no accuracy loss (e.g. 57.5 vs 57.8 average vs Dynamic Sampling).

**Online difficulty filtering** (https://arxiv.org/abs/2504.03380) VERIFIED.
- Rule: keep a prompt only if T_low <= (1/G) sum r <= T_high; best setting 0.3 < pass rate < 0.7. G = 16.
- Needs a pass rate per prompt. Not applicable to one try. A proxy exists: use a kNN estimate of pass rate from similar earlier questions (see Recommendation).
- Gain: up to +12% (AMC, 7B); averages 26.3 to 30.1 (3B) and 39.6 to 41.8 (7B).

**Learnability** (Foster and Foerster, "Learning to Reason at the Frontier of Learnability"; https://arxiv.org/abs/2502.12272) PARTLY VERIFIED: abstract only; the HTML URL returned 404.
- Prioritises questions the model sometimes solves. From memory the score is p(1-p) with p the per-question success rate (UNVERIFIED formula). Needs many attempts per question. Not applicable to one try.
- Gain: abstract says "consistently" better training; no numbers seen.

**Advantage-prioritized rollout replay** (https://arxiv.org/abs/2606.04560) VERIFIED (abs and first 100k characters of HTML).
- Rule: priority p_i = |A_i| + eps; replayed rollout i drawn with P(i) = p_i^alpha / sum_j p_j^alpha, alpha = 0.5. Evict rollouts older than tau_max = 10 steps. Buffer cap 30,000. Group size G not seen.
- Selection is per rollout, so the idea transfers. Its A_i comes from a group baseline; we would substitute our running-mean U. This matches our "top-U / |U|" rule, which prior_work.md already asks for. Under our primary baseline (mean below 0.5), |U| picks wrong answers too, not only correct ones, so it differs from highest-grade unless we pick by signed U.
- Gain: +1.66 points on the five-benchmark average at 4B (Qwen3-Base) over GRPO; positive at every scale.

## Single-rollout and surprise-based selection

- **Rejection-sampling fine-tuning** (RFT, Yuan et al. 2308.01825; RAFT, Dong et al. 2304.06767; ReST-EM, Singh et al. 2312.06585). UNVERIFIED (recalled, not opened). Keep samples that pass the verifier, then SFT. Selection is per sample, with no surprise term. This is our "highest-grade" rule. ReST-EM caps samples per problem; RFT de-duplicates by distinct reasoning paths.
- **RIFT** (https://arxiv.org/abs/2601.09253) UNVERIFIED (search snippet). Reweights the loss by reward so negatives are used too. A loss weight, not a pick rule.
- **ProFit** (https://arxiv.org/abs/2601.09195) UNVERIFIED (snippet). Masks low-probability tokens in SFT because they dominate gradients. The opposite direction from delight, which favours surprising successes. Cite as a counter-argument.
- **InfoSFT** (NeurIPS 2026, https://neurips.cc/virtual/2026/poster/155588) UNVERIFIED (snippet). Information-aware token weighting; says prior work filters or down-weights low-likelihood data.
- **Hallucination and upweighting study** (https://arxiv.org/abs/2502.08666) UNVERIFIED (snippet). Upweighting rare facts gave no gain.
- Targeted search for "upweight rare correct samples" found no paper that picks single low-probability correct attempts under a budget. This supports the gap already noted in prior_work.md, but the search was shallow (two queries), so it is absence-of-evidence only.

## Recommendation

- Our one-try setting rules out PODS, GRESO, online difficulty filtering and learnability as written. They all need several rollouts per prompt. Do not add them, and say why in the write-up.
- Highest-grade already covers rejection-sampling fine-tuning, the standard correct-only baseline. Nothing to add there.
- Add ONE extra baseline: **top-|U| selection (advantage-prioritized, after 2606.04560)**, with a signed-U variant noted. It costs nothing (no extra forward pass), uses only stored data, and matches the replay paper's actual rule. It answers "is delight just advantage-based picking?" Under the primary baseline, signed top-U equals highest-grade up to ties, so it only separates from highest-grade under the kNN baseline in Phase 4c, where the plan already adds top-U. So the cheapest honest step is to run |U| in Phase 3 as a single extra rule and keep signed top-U for 4c.
- Optional, not run: a kNN-pass-rate difficulty filter (keep attempts whose similar-question pass rate is in 0.3 to 0.7). It would be a proxy for online difficulty filtering, but needs the kNN machinery from 4c. Defer to 4c if compute allows.
- Before citing any formula above, re-read the paper. Only the items marked VERIFIED were opened, and some figure-level accuracy numbers were not visible in the extracted text.
