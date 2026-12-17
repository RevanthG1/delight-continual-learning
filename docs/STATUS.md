# STATUS (live): read this first when resuming

Last heartbeat: 2026-12-16 22:40 PST (main session, Claude)
PREVIOUS heartbeat: 2026-12-16 21:30 PST (main session, Claude)

## Where things are
- Phase 0: DONE on Colab and Mac (both 140/300 = 46.7%).
- Phase 1 LR pilot RUNNING (started 19:40): `runs/phase1_lr/lr{1e-5,3e-5,1e-4}`, two lanes via
  `scripts/run_queue.sh` (logs `runs/lane_A.log`, `runs/lane_B.log`; PIDs `runs/lane_*.pid`). Lane A: 1e-5 then 3e-5.
  Lane B: 1e-4. Each run ~45–60 min. Pick the LR by dev accuracy at step 60 (Amendment 4), log it, then queue Phase 1.
- Design for Phases 1–4: `docs/PREREGISTRATION.md` (fixed; changes must be logged in LOG.md).
- Code DONE + reviewed: `src/rl.py`, `scripts/train_grpo.py`, `src/stats.py`, `scripts/make_figures.py`,
  `docs/harness_checklist.md`. 114 tests pass. DONE: `scripts/stream.py` (Phase 3/4) built by an Opus
  agent after 20:10 (complex, harness-bug-prone), following PREREGISTRATION Amendments 1 and 4 + harness_checklist.
- Python env: `.venv/` (uv, Python 3.12). Always run `.venv/bin/python`.

## Done since last update
- Phase 0 re-run on the Mac: 140/300 (46.7%), identical to Colab; only 2 questions differ (one each way); the Mac
  repeat run is identical (0/300 changed). Exam takes ~3.4 min on MPS (fp32).
- Stats tools + Amendments 1–3 (all before any training result). 93 tests pass.

## After the 20:10 usage reset (Revanth asked to wait for it): research deep dives on Sonnet/Haiku
Launch in parallel (model: sonnet; Haiku for simple fetch/summaries), each writes a short doc in docs/research/:
1. Small-model RL recipes: GRPO/LoRA settings that actually move Qwen2.5-0.5B on GSM8K (LR, rank, group size,
   steps, KL or not), so Phase 1 isn't null because the setup was too weak.
2. Selection/curriculum for LLM RL under a budget (PODS, GRESO, learnability, prioritized replay): strongest fair
   baselines and how they report results.
3. Trajectory's public material (GS1 field note, decision models, metagraders, any posts by Ronak Malde / Michael
   Elabd): what they'd find convincing, and their vocabulary for the write-up (don't contradict their stack).
4. Delight follow-ups' exact formulas (Kondo gate threshold/quantile, distributed-friction staleness results), so our
   implementation matches the papers.
Opus (main session) reviews the docs and turns anything actionable into a logged, pre-results change.

## AUTOMATION RUNNING (22:40)
`scripts/auto_phase1.sh` (nohup) waits for the 3e-5 pilot, writes `runs/phase1_lr/CHOSEN_LR.json`, then starts
lanes C and D (`runs/queue_C.txt`, `runs/queue_D.txt`): Phase 1 GRPO seeds 1–3 (exam) + Phase 3 E-pilot (seed 0,
dev). Log: `runs/auto.log`, `runs/lane_{C,D}.log`. When the E-pilot ends: pick E (Amendment 6), check its gate, then
queue Phase 3 (7 rules? no: delight, random, highest_grade, newest, upper; lower = base eval) × seeds 1–3 on the exam.

## Next steps, in order
1. Review agent code, run all tests (`.venv/bin/python -m unittest`).
2. Phase 1 LR choice: seed 1, 60 steps, LR ∈ {1e-5, 3e-5, 1e-4}, eval on dev → pick best (log it).
3. Phase 1: 3 seeds × 150 steps GRPO at chosen LR (exam evals at 0/50/100/150). Check the gate in PREREGISTRATION.
4. Phase 2: delight_tok and delight_seq, 3 seeds each, same settings.
5. Build `scripts/stream.py` (Phase 3/4) on top of `src/rl.py`; then Phase 3 (6 rules × 3 seeds), Phase 4.
6. Phase 5: false-delight audit, slices, figures, write-up, README, single repro notebook.

## How experiments run
- Long runs are launched with `nohup` so they survive a Claude session ending. Each writes to `runs/<phase>/<condition>/seed<k>/`
  and is resumable from `ckpt/`. PIDs are in `runs/*.pid`. Check with `ps -p <pid>` and `tail runs/.../metrics.jsonl`.
- Run only ONE GPU job at a time on the Mac unless benchmarks show two fit (24 GB unified memory).

## Rules for a resuming session
- If "Last heartbeat" above is less than 30 minutes old, another session is active: only check progress, don't start jobs.
- Otherwise update the heartbeat, then continue from "Next steps." Update this file and LOG.md as you go; commit and push to
  the private repo (github.com/RevanthG1/delight-continual-learning) after each milestone.
- Never: spend money, make the repo public, post/apply/submit anything, train on exam questions, or tune delight more than baselines.
