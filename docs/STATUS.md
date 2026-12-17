# STATUS (live): read this first when resuming

Last heartbeat: 2026-12-16 18:50 PST (main session, Claude)

## Where things are
- Phase 0: DONE on Colab (46.7% strict, CI 41.1–52.3). Mac re-run pending (rl agent does it).
- Design for Phases 1–4: `docs/PREREGISTRATION.md` (fixed; changes must be logged in LOG.md).
- Code in progress (helper agents, started 18:45): `src/rl.py`, `scripts/train_grpo.py`, `tests/test_rl.py`;
  `src/stats.py`, `scripts/make_figures.py`, `docs/harness_checklist.md`.
- Python env: `.venv/` (uv, Python 3.12). Always run `.venv/bin/python`.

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
