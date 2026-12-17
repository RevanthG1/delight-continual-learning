# Small-model RL recipes: evidence for Qwen2.5-0.5B-Instruct / GSM8K / LoRA GRPO

Date of research: 2026-12-16. "VERIFIED" = page opened and read this session (via fetch tool, which summarises). "UNVERIFIED" = seen only in search snippets. Evidence is thin for our exact setting (0.5B-Instruct + LoRA + 150 small steps); no source found that matches it.

## 1. Reported gains on Qwen2.5-0.5B(-Instruct), GSM8K

- **verl baselines page** (https://verl.readthedocs.io/en/latest/algo/baseline.html, page updated 2025-06-18). VERIFIED. Qwen2.5-0.5B-Instruct GSM8K: HF checkpoint 49.6, GRPO-LoRA 54.3 (+4.7), PPO full 56.7 (+7.1). Hyperparameters (lr, steps) not on the page; log filenames hint batch 64, response length 1024, LoRA rank 32 (filename inference, not confirmed). This is the closest analogue to us: about +5 for LoRA GRPO, after an unknown (likely larger) budget.
- **SimpleRL-Zoo** (https://github.com/hkust-nlp/simpleRL-reason, README v1; paper arXiv 2503.18892, Mar 2025). VERIFIED (README). Qwen2.5-0.5B BASE, full-FT zero-RL: GSM8K 36.7 -> 49.5 (+12.8), MATH500 15.8 -> 34.4. Settings: GRPO, 8 rollouts, train batch 1024, 8K examples, KL coef 1e-4, max response 8192; steps/lr not given for 0.5B. Large part of the base gain is likely format/instruction-following, which our Instruct model already has, so do not expect +12.
- **RLOO on Qwen2.5-0.5B** (https://huggingface.co/jaygala24/Qwen2.5-0.5B-RLOO-math-reasoning, undated). VERIFIED. lr 1e-6 full-FT, 1500 steps, batch 256, 16 rollouts, no KL: GSM8K 54.39 pass@1, pass@32 89.7. No baseline reported. Shows a large pass@1 vs pass@32 gap (headroom for RL sharpening).
- **GR-PSPO paper** (https://arxiv.org/html/2509.21282v1, Sep 2025). VERIFIED. Qwen2.5-0.5B, TRL defaults, effective batch 64, 4 generations, 128-token cap, 500 steps: base 8.3 -> GRPO-clip 17.6, noclip 40.7 (lr 1e-6 vs 5e-6). Shows 0.5B GRPO can be very lr-sensitive and can underperform badly. Unusual setup (128 tokens, base model), weak comparability.
- **Dutch BSc thesis** (https://fse.studenttheses.ub.rug.nl/36470/1/bAI2025SteringaQE.pdf). UNVERIFIED snippet: GRPO on a GSM8K subset hurt the 0.5B model (multi-objective reward). Anecdotal.
- **emre/Qwen-0.5B-GRPO** (https://huggingface.co/emre/Qwen-0.5B-GRPO). VERIFIED but contains no numbers or hyperparameters; ignore as evidence.

## 2. LoRA LR and rank for RL

- **LoRA Without Regret** (Schulman et al., Thinking Machines, 2025-09-29, https://thinkingmachines.ai/blog/lora/). VERIFIED. LoRA matches full FT in policy-gradient RL even at rank 1 (RL gives ~O(1) bit/episode); optimal LoRA LR ~10x full-FT LR, ~15x for runs under ~100 steps; alpha=32 used; 1/r scaling makes optimal LR roughly rank-independent; apply to all linear layers.
- **TRL "LoRA Without Regret" guide** (https://huggingface.co/docs/trl/main/en/lora_without_regret). VERIFIED. RL rank 1-32 recommended; examples: SmolLM3-3B LoRA lr 1e-5 vs full 1e-6 (500 steps, 4096 tokens); Qwen3-0.6B GRPO rank 1, alpha 32, lr 5e-5 (python snippet) and 1e-6 in the jobs script (inconsistent, the doc is not a tuned recipe); effective batch < 32 recommended because LoRA tolerates large batches less. Our rank 16 sits inside the recommended range; rank is not the bottleneck.
- **Kaitchup rank-1 replication** (via search summary of a Substack post; snippet only). UNVERIFIED: reports rank 64 beat rank 1 in their runs.
- **Tina** (arXiv 2504.15777, 2025-04-22). Abstract VERIFIED; rank/LR numbers NOT read. Claims LoRA-RL on 1.5B distill model gains by quickly adapting to reasoning format and preserving knowledge.

Implication: with full-FT RL commonly at 1e-6 (RLOO page, TRL), the 10-15x rule gives LoRA ~1e-5 to 3e-5 for short runs. Our pilot grid {1e-5, 3e-5, 1e-4} brackets this; 1e-4 is above the guidance and is the likeliest to collapse.

## 3. Is 150 steps x 64 samples enough?

Thin evidence, honest answer: probably borderline. Our budget (9.6k rollouts, 1,200 distinct prompts, batch of 8 prompts) is 1-2 orders smaller than the sources above (verl/RLOO/SimpleRL use batch 64-1024 prompts, 100-1500 steps). The one comparable LoRA number is +4.7 (verl). Our noise: with a ~500-1300 problem eval, 1 SE is roughly 1.4-2.2 points, so a +5 gain is detectable only on a large eval and with paired comparison. Gradient noise with 8 prompts/step is high; many groups will be all-correct or all-wrong (base ~47-52% accuracy gives decent mixed groups, which helps). Expect plausible +2 to +6; no source guarantees >5. No published curve for exactly this setup was found.

## 4. Pitfalls

- **Spurious Rewards** (arXiv 2506.10947, v1 2025-06-12, v2 2026-02-25). VERIFIED (abstract). On Qwen2.5-Math-7B, random rewards gave +21.4 MATH500 (vs +29.1 true); effect attributed to GRPO clipping bias amplifying pretrained behaviours (code reasoning); often absent on Llama/OLMo. Lesson: on Qwen, a gain proves little about the reward signal. Our strict 0/1 reward is real, but run a shuffled-reward or zero-reward control if the claim matters. Note we have no clipping if fully on-policy single-update, so the specific clipping mechanism may not apply (my inference).
- **Format/length collapse**: GR-PSPO result (17.6 vs 40.7 with different lr/clipping) shows instability at 0.5B; Tina attributes much LoRA-RL gain to format adaptation. UNVERIFIED for entropy collapse specifically: no opened source quantified entropy collapse on 0.5B. Monitor entropy, mean length, fraction truncated at 512, and boxed-format rate per step.
- **Contamination**: Qwen2.5 training-data contamination on math benchmarks is a known concern (not opened this session; UNVERIFIED). GSM8K is the weakest benchmark for this; report on held-out dev/exam splits and ideally a perturbed or GSM-Symbolic-style check.

## Recommendations for our setup

- Keep rank 16, alpha 32, all-linear: inside TRL's 1-32 RL range and capacity is not limiting (TML, TRL guide).
- Centre the LR search at 1e-5 to 3e-5 (10-15x full-FT 1e-6 for sub-100-step runs, TML); treat 1e-4 as a collapse-risk arm, and consider adding 5e-5 or 2e-5.
- Set expectations: target about +3 to +6 over 49.6-type baselines (verl +4.7 LoRA); do not promise >5. Pre-register the success threshold and evaluate paired on a large split.
- Log per step: reward, entropy, mean length, truncation rate, boxed-format rate; stop/flag at length or entropy collapse (small-model instability evidence from GR-PSPO).
- Consider more prompts per step (16 x 8) or more steps if compute allows; 8 prompts/step is noisy, though TRL suggests batch <32 is fine for LoRA.
- Add a control (shuffled/zero reward, same seed) to rule out Qwen-specific spurious gains (Spurious Rewards).
