# STATUS (live): the single source of truth when resuming. Read all of it.

Last heartbeat: 2026-12-17 11:05 PST — HANDED OFF. The previous chat has stopped and runs no watchers. The next chat
is the active session regardless of this time: replace this line with your own heartbeat, then start a background
watcher for next step 1 (seed 3 `eval_step150_summary.json`, or any `END (exit [1-9]`/Traceback in `runs/lane_*.log`,
or STOPPED in `runs/auto3.log`).
State at handoff: seed 3 step 53/150 (exam 43.0% at step 50); random_E4 round 8/10 (collapsed, reward 0.000);
all launchers alive; battery 8% on a 20 W charger.

## The project in 5 lines
- Question: with a stream of one-try attempts and budget to train on only 10%, does picking by **delight**
  (advantage × surprisal; Osband 2603.14608) beat simpler picks (random, highest_grade, newest), even when stale?
- Setup: Qwen2.5-0.5B-Instruct + LoRA r16/α32, GRPO (8q × 8 samples, no KL, fp32, MPS), GSM8K. Mac M5 Pro only.
- Eval: dev 200q (base 52.0%) for all choices; exam 300q (base 46.7% = 140/300) for reporting only.
- Audience: Trajectory (trajectory.ai). Revanth (UCLA freshman, non-coder, they/them) owns all outward actions.
- Design: `docs/PREREGISTRATION.md` + Amendments 1–7. Read Amendments 6–7 now; other sections only when acting on them.

## Done
- Phase 0: base exam 46.7% (Colab T4 = Mac, deterministic). Grader 20/20 hand-check (Revanth's `human_verdict` in
  `results/phase0_handcheck_review.csv` still empty: remind them occasionally).
- Code reviewed, 142 tests pass (`.venv/bin/python -m unittest`). `src/{grader,common,rl,stats}.py`,
  `scripts/{train_grpo,stream,make_figures,phase1_gate,eval_base_mac,simulate_stats_rule}.py`, `scripts/*.sh`.
- LR pilot (dev, step 60): 1e-5 → 50.0%, 3e-5 → 54.5%, 1e-4 → 51.0% → **LR = 3e-5**.
- Phase 1 seeds 1–2 (150 steps, exam): seed 1 45.3%, seed 2 52.3% (curves 47.3/47.7/45.3 and 47.3/50.7/52.3 at 50/100/150).
  Training reward ↑ (~51% → 56–63%), surprisal ↓, exam not clearly ↑ ("sharpening"). Seed SD ≈ 5 pts →
  two-level CI likely primary (Amendment 2). Gate can't pass at 150 → **Amendment 7**: continue every seed to 300 from
  its step-150 checkpoint; that is the last look (fail at 300 → report Phase 1 as a null).
- E-pilot so far (seed 0, dev, round 10): random E1 = 53.0% (base 52.0). random E4 is collapsing (train reward
  0.50 → 0.00 by round 7, grad clipped every step) — overfitting; E rule won't pick it. E2 and upper E1 still queued.

## Running unattended (nohup; survives chats). Everything below is automatic — just verify and log.
| What | Where | Next |
|---|---|---|
| Lane C (`runs/queue_C.txt`, log `runs/lane_C.log`) | Phase 1 seed 3 (started 08:14, ~6 h) | → E-pilot random E2 → upper E1 |
| Lane D (`runs/queue_D.txt`, log `runs/lane_D.log`) | E-pilot random E4 | then LANE DONE |
| `scripts/auto_phase1_ext.sh` (log `runs/auto_ext.log`) | waits | after D: lane G = seeds 1,2 to step 300; after C: lane H = seed 3 to 300 |
| `scripts/auto_phase3.sh` (log `runs/auto3.log`) | waits for all step-300 evals + 4 E-pilot DONEs + lanes C/D/G/H gone | runs `phase1_gate.py --step 300` → `results/phase1_gate.json`; picks E; writes `runs/phase3_pilot/DECISION.json`; iff upper E1 > 52.0% dev starts Phase 3 (exam, seeds 1–3 × delight/highest_grade/random/newest/upper) in lanes E/F |
| `scripts/keep_awake.sh` | caffeinate while jobs run | exits by itself |

- Check: `pgrep -fl "run_queue|auto_phase|train_grpo|stream.py"`; `tail -3 runs/lane_*.log`; `tail runs/auto*.log`;
  `ls runs/phase1/grpo/seed*/eval_step*_summary.json runs/phase3_pilot/*/DONE`.
- Timing: everything takes ~2× early estimates (Phase 1 run ≈ 6 h; E-pilot run ≈ 1–1.5 h; 2 lanes share the GPU).
  Rough ETA: seed 3 @150 ≈ 14:30 12/17; step-300 extensions ≈ evening 12/17–morning 12/18; Phase 3 ≈ 20+ h after.
- If a lane dies: `train_grpo.py`/`stream.py` resume from `ckpt/state.pt` when rerun with the same args (config check).

## Next steps, in order
1. Seed 3 reaches step 150 → `.venv/bin/python scripts/phase1_gate.py --step 150 --out results/phase1_gate_step150.json`
   (descriptive only; Amendment 7), log 3-seed result + seed SD in plain English, push.
2. auto_phase3 fires → verify `DECISION.json` + `results/phase1_gate.json`, log the E choice, budget gate and step-300
   gate in plain English. If the budget gate failed: budget → 51 (Amendment 6), queue Phase 3 yourself.
3. Figures: `scripts/make_figures.py --phase 1 ...` (Phase 1), later `--phase 3`.
4. Phase 4: delight with `--surprisal_source recomputed` (+ `--is_weight tis` secondary), seeds 1–3.
5. Phase 2: `train_grpo.py --loss delight_tok|delight_seq`, seeds 1–3, LR 3e-5.
6. Extensions if compute allows: `--reward_noise 0.1`; `--baseline knn` (+ top_u/top_abs_u); random-reward control (needs a flag).
7. Phase 5: false-delight audit of top-20 delight picks (Phase 3 seed 1 `picks.jsonl`; Claude first pass, Revanth
   decides), slices + ship verdict, README, write-up (honest limits + who-did-what), one repro notebook.
8. Seeds 4–5 for Phase 3 if compute allows (Amendments 2/7).

## Gotchas learned the hard way
- Lid closed on battery → clamshell sleep paused everything ~2 h (caffeinate can't stop it). Mac is on a **20 W
  charger** and the battery sits at ~7% under load: a low-battery sleep is possible. Ask Revanth for the 70 W+ charger
  and to keep the lid open. Diagnose stalls with `pmset -g log | grep -iE "Sleep |Wake "`.
- File keys: eval rows use `output` and `strict_correct`; metrics use `mean_reward` (not `reward`).
- This project lives in a folder the app made for the original chat; **deleting that chat deletes the folder**
  (code is on GitHub, but `runs/` is not). Don't suggest deleting it.
- Mobile push notifications need Remote Control (only Revanth can turn it on); desktop notifications work.

## Rules (hard)
- Revanth delegated routine decisions ("I allow everything") → mark them "Claude decided (delegated)" in LOG.md.
- Never: spend money; make the repo public; post/apply/submit for Revanth; touch their private poker-bot code; share
  their email; train or tune on the exam; tune delight more than baselines; run 3 model jobs at once; kill runs
  another session started.
- Design change → new Amendment in PREREGISTRATION.md stating which results had been seen.
- Commit + push at milestones (private repo github.com/RevanthG1/delight-continual-learning); end commits with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Update the heartbeat line above each check-in.
- If the heartbeat is < 30 min old another session is active: only check progress. A scheduled task
  ("delight-project-resume", 02:10/08:10/14:10/20:10) may also resume work.
- Wait with background watchers (Bash `run_in_background` until-loops), never polling. Use waits for review/drafts.
- Opus plans + builds correctness-critical code; Sonnet/Haiku subagents for routine work/monitoring (save credits).
- Talk to Revanth: short, plain English (what happened, what it means, what's next); report nulls honestly; never overclaim.
- Near ~380k tokens: stop cleanly, refresh this file + LOG.md, push, and point Revanth to `docs/HANDOFF_PROMPT.md`.
