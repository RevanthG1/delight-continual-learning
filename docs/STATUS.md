# STATUS (live): read this first when resuming

Last heartbeat: 2026-12-17 08:30 PST (main session, Claude; Amendment 7, runs queued)

## Done
- **Phase 0:** base model 140/300 = 46.7% exam (Colab T4 = Mac; Mac eval deterministic). Dev base = 52.0%.
  Grader 20/20 hand-check agreement (Claude's first pass in `results/phase0_handcheck_review.csv`; Revanth's
  `human_verdict` column still empty).
- **Design:** `docs/PREREGISTRATION.md` + Amendments 1–6 (all made before any Phase 1–4 result).
- **Code (reviewed; 142 tests pass via `.venv/bin/python -m unittest`):** `src/{grader,common,rl,stats}.py`;
  `scripts/{train_grpo,stream,make_figures,eval_base_mac,simulate_stats_rule}.py`, `scripts/{run_queue,auto_phase1}.sh`.
- **Research:** `docs/prior_work.md`, `docs/harness_checklist.md`, `docs/research/*.md` (4 notes, digested into Amendment 5).
- **LR pilot** (GRPO, seed 1, 60 steps, dev): 1e-5 → 50.0%, 3e-5 → 54.5%, 1e-4 → 51.0% at step 60 → **LR = 3e-5** (logged).

## Running unattended (nohup; survives chat sessions)
- Lanes C/D: Phase 1 seeds 1–3 + E-pilot, started 2026-12-17 02:24 (~2.5 h per Phase 1 run).
- `scripts/auto_phase1.sh` (log `runs/auto.log`): once all 3 pilot runs have `DONE`, writes
  `runs/phase1_lr/CHOSEN_LR.json` (best dev at step 60, ties → smaller LR) and starts:
  - Lane C (`runs/queue_C.txt`): Phase 1 GRPO seed 1, seed 3 (150 steps, exam evals 0/50/100/150) → E-pilot random E=2 → upper E=1.
  - Lane D (`runs/queue_D.txt`): Phase 1 GRPO seed 2 → E-pilot random E=1 → random E=4.
  - ~2.5 h per Phase 1 run, ~1–1.5 h per E-pilot run (2 lanes share the GPU). Never run 3 model jobs at once (swap).
- `scripts/auto_phase3.sh` (log `runs/auto3.log`): once Phase 1 (3 seeds) and the 4 E-pilot runs have `DONE` and lanes
  C/D have exited, runs `scripts/phase1_gate.py` (→ `results/phase1_gate.json`), picks E (Amendment 6), checks the budget
  gate, writes `runs/phase3_pilot/DECISION.json`, and **only if both gates pass** starts Phase 3 on the exam (seeds 1–3 ×
  delight/highest_grade/random/newest/upper) in lanes E and F (`runs/queue_{E,F}.txt`). If a gate fails it stops and logs why.
- `scripts/keep_awake.sh`: `caffeinate -i` while any job runs (exits on its own).
- Check: `pgrep -fl "run_queue|auto_phase1|train_grpo|stream.py"`; `tail runs/lane_*.log`; `cat runs/auto.log`.

## Phase 1 so far (150 steps, exam; base 46.7%)
- seed 1: 45.3%, seed 2: 52.3%, seed 3 running (~14:15). Gate can't pass at 150 (seed 1 < base) → **Amendment 7**:
  each seed continues to step 300 (`scripts/auto_phase1_ext.sh`, lanes G/H after D/C; log `runs/auto_ext.log`).
- `auto_phase3.sh` now waits for step-300 evals + E-pilot; Phase 3 launches iff the budget gate passes (Phase 1 gate
  recorded only, Amendment 7.3). Runs take ~2× the old estimates.

## Next steps, in order
1. ~~LR chosen → log it~~ (done 02:25: 3e-5).
2. (Automated by auto_phase3.sh; verify its decision and log it.) E-pilot done → pick E (Amendment 6: best random-rule dev at round 10, ties → smaller); gate: upper E=1 > 52.0% dev,
   else budget → 51 (20%). Log it. Queue **Phase 3** on the exam, seeds 1–3 (2 lanes, ~10 h):
   `stream.py --rule {delight,random,highest_grade,newest,upper} --seed S --lr LR --epochs E --eval_set exam
   --eval_rounds 0,2,4,6,8,10 --out runs/phase3/<rule>/seed<S>`. Lower bound = base exam (no run needed).
3. Phase 1 done → gate (paired CI vs base, `src/stats.py`), seed SD (Amendment 2 switch at 1.5 points), figures
   (`scripts/make_figures.py`), plain-English result in LOG.md. If the gate fails: 300 steps, chosen on dev (Amendment 5).
4. Phase 4: delight with `--surprisal_source recomputed` (+ `--is_weight tis` secondary), seeds 1–3.
5. Phase 2: `train_grpo.py --loss delight_tok|delight_seq`, seeds 1–3, chosen LR, 150 steps.
6. Extensions if compute allows: 4b `--reward_noise 0.1` (delight, highest_grade, random); 4c `--baseline knn`
   (delight, top_u, top_abs_u, random); random-reward GRPO control (needs a small flag in train_grpo.py).
7. Phase 5: false-delight audit of the top-20 delight picks (Phase 3 seed 1 `picks.jsonl`; Claude first pass,
   Revanth decides), slices + ship verdict, README, write-up (honest limits + who-did-what), one repro notebook.

## Known caveats to report (not bugs)
- Pool keeps all untrained attempts → correct-preferring rules train on older attempts than "newest" (ages logged).
- "upper" takes 10× more optimizer steps, not just 10× more data.

## Rules
- If "Last heartbeat" is < 30 min old, another session is active: only check progress.
- Never: spend money, make the repo public, post/apply/submit, train or tune on the exam, tune delight more than baselines.
- Design change → new Amendment in PREREGISTRATION.md stating what results had been seen.
- Commit + push after each milestone (private repo github.com/RevanthG1/delight-continual-learning).
- Opus plans + builds correctness-critical code; Sonnet routine coding/research; Haiku monitoring.
- Hand off again near ~380k tokens (`docs/HANDOFF_PROMPT.md` pattern).
