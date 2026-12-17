# Trajectory (trajectory.ai) context

Status tags: VERIFIED = page opened via fetch (fetch tool returns model-generated summaries, so numbers are as relayed). UNVERIFIED = search snippet only. Not opened: careers (Ashby), docs.trajectory.ai, X posts, other field notes (Multi-LoRA, GLM-5.3, Geometry, Metering, Manifesto, Pioneers, Adam Smith, Harvey/Nemotron posts).

## 1. GS1 ("You Only Rollout Once", field note) - VERIFIED
- Setting: GRPO needs repeated rollouts per task. FlashREINFORCE (FlashRF) uses one batch-wide mean baseline, so it treats all tasks as equally hard. GS1 (Group Size 1) changes only the baseline; the FlashRF objective is kept.
- Baseline: b(x_i) = sum_{j!=i} w_ij r_j / sum_{j!=i} w_ij; advantage A_i = r_i - b(x_i). Weights are higher for tasks with similar expected reward ("soft groups", not fixed clusters). w_ii = 0 and the kernel may use only prompts and OTHER rollouts' rewards, never the rollout's own reward/actions/length, so the baseline stays unbiased.
- Similarity measure: GS1's actual kernel is NOT public ("the recipe for finding one is"). The only concrete example (Appendix B) is TF-IDF cosine: w_ij = exp(cos/T), T = 0.1. Do not claim GS1 uses embeddings or TF-IDF.
- Metric: effective batch size B_eff = B*s2_eps/(s2_eps + MSE(b)); perfect baseline gives B_eff = B. Measured offline from 8 rollouts per task at the starting policy, simulating batches of 32.
- Compared against: GRPO (8 rollouts/task, group mean/std; 4 tasks per 32-rollout step) and FlashRF (32 distinct tasks, batch mean). GS1 uses 32 distinct tasks.
- B_eff at B=32, FlashRF -> GS1: AutomationBench 9.3 -> 13.0 (1.39x); LABBench2 10.9 -> 12.6 (1.16x); Harvey LAB 23.8 -> 24.4 (1.02x); PRBench 5.2 -> 5.3 (1.03x). Kernel ablation on AutomationBench: batch mean 9.4, prompt-length buckets 11.5, TF-IDF 11.5, GS1 13.0, perfect 32.0.
- Training results (model Inkling-Small, 276B total/12B active): LABBench2 held-out 63% -> 68% and holds, while FlashRF rises then falls to 65%. AutomationBench at LR 2e-4: GS1 21.0, FlashRF 19.5, GRPO 21.4. At LR 3e-4 FlashRF collapses 21.7% -> 7.2%; GS1 and GRPO stay stable. PRBench: FlashRF +2.0 rubric pts vs GRPO +0.8. Harvey LAB: FlashRF matches GRPO, and the appendix says GRPO is better (possibly from per-group std normalization).
- Honest limits stated: gains are small on Harvey LAB/PRBench; GS1 staleness is not analyzed (only "FlashRF performs well asynchronously").
- Decision model (Appendix C): GRPO error bound c1/B + c2/(BG) + c3/(BG^2); optimal G* = sqrt(c3/c1); group size 1 wins when the outside baseline's relative error rho = B/B_eff - 1 is below a threshold in kappa = c1/c3. Described as a worst-case bound, not a prediction.

## 2. Other stack parts (one line each)
- Decision models (VERIFIED, Dec 7 note): small "system one" models for fast decisions; example Qwen 3.5 4B trained on Trajectory is 99.8% sure vs 29% for a generally trained model on one image-classification example.
- Metagraders / Continual Grading (VERIFIED): a metagrader (prompts+code around a fixed judge model) writes a task-specific grader for tasks with no expert labels, learned from ~30-60 expert-graded tasks via meta-harness search and best-of-N on ranking accuracy. Results: tau3-Bench held-out reward 80.0 -> 84.9 vs 87.8 with the original grader; Harvey-LAB generated rubrics 6.6% all-pass vs 4.4% expert (CIs overlap, they say so); evolutionary search overfit (80.3 -> 72.4 held-out).
- Density Aware Training (VERIFIED, "Intelligence Density"): rewards the right amount of effort; cost per completed task, not per token. Harvey LAB pass rate held 8.3% with output tokens 90k -> 37k; Sierra Tau3 55.6% vs 5.7% for standard RL (which reward-hacked via length). On by default.
- SDPO / self-distillation (VERIFIED, "Scaling SDPO"): model is its own teacher (policy with a hint, e.g. successful sibling rollout, answer, user feedback); per-token reverse KL; no reward model or group. Their SDPO++ adds off-policy stabilization (PPO clip, 3x advantage clip). APEX-Agents GPT-OSS-120B: 25% vs 5% zero-shot; staleness K up to 3 gives ~2x wall-clock speedup with no accuracy loss.
- Platform (VERIFIED, homepage/launch note): Data, Signals, Datasets, Models, Training runs, Evaluations, Graders, Deployments; capture.py SDK; eval suite and approval workflow before deploy; auditable runs; SOC 2. Artemis (AI research partner), trace import, spec marketplace listed as "coming next".

## 3. Problems they say matter
- Staleness: published SDPO assumes on-policy (K=0); production rollouts arrive off-policy (VERIFIED).
- One attempt per task: production gives a single rollout per query, so GRPO groups are unavailable (VERIFIED).
- Grader noise/cost: expert grading is slow (10,000 tasks x 30 min ~ 5,000 h); generic judges give ~no training gain; graders overfit (VERIFIED).
- Compute/token cost: tokens per task, "continual learning cheap enough to meter", Nemotron Lightning matching Opus 5.5 at "100x lower cost" (launch note VERIFIED; metering post UNVERIFIED).
- Evaluation/promotion: held-out evals, approval workflow, auditability before deploy (homepage VERIFIED; detailed promotion method not found in notes opened).
- Expert judgment ("taste") is the unused signal; models freeze after launch.

## 4. Vocabulary to use correctly
continual learning; own your value function; value function (the expert's definition of "good"); post-training; traces; signals; graders; metagrader; meta-harness; Continual Grading; Group Size 1 / GS1; FlashREINFORCE (FlashRF); baseline, advantage, kernel, soft groups; effective batch size (B_eff); difficulty SNR; leave-one-out; critic-free / group-free; staleness (K); single rollout; off-policy; all-pass rate; ranking accuracy; held-out; intelligence density; density-aware training; decision model ("system one"); SDPO/SDPO++; frozen models. "Research preview" labels GS1 and Continual Grading.

## 5. Evidence style (what reads as convincing to them)
- Held-out pass rates on named benchmarks (Harvey LAB, AutomationBench, LABBench2, PRBench, tau3-Bench, APEX-Agents, BigFinanceBench), with training curves and explicit baselines (GRPO, FlashRF, standard RL).
- Named models and real scale (276B MoE, 120B, 30B-A3B, 4B), step counts, seeds (often 3), bootstrap CIs, ablation tables.
- Admits negative or null results (GRPO wins on Harvey LAB; CIs overlap; audit not independent). Includes appendices with formulas and benchmark/grader details.
- Customer proof: Harvey, Rogo, Mercor, NVIDIA; cost/speed multiples; "within 24 hours of release".
- A write-up should match this: held-out numbers, named baselines, stated limits, no inflated claims.

## Caveats
- Funding figures conflict across sources ($45M Series A at $300M valuation on launch note; "$60M Series A plus seed" on homepage; $40M in a secondary report). Avoid quoting.
- Founders: Ronak Malde (CEO, ex-Windsurf/Google DeepMind), Michael Elabd (ex-GDM robotics), Arjun Karanam (ex-Apple) - UNVERIFIED (search snippet). Talks exist (Sequoia podcast, AI Engineer World's Fair "Scaling up continual learning") but were not opened. Malde frames today's agents as "pseudo continual learning" - UNVERIFIED.
- Homepage X links: x.com/trajectorylabs, x.com/rronak_ - not fetched.
