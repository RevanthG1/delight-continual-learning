# STATUS (live): the single source of truth when resuming. Read all of it.

Last heartbeat: 2026-12-18 15:30 PST — scheduled run. Nothing running.

**PROJECT COMPLETE (Claude side), 2026-12-18 15:30.** All phases done: Phase 0/1/3 results, Phase 5 audit (first pass),
README write-up, figures, repro notebook (`notebooks/01_reproduce_results.ipynb`). Scheduled task disabled.
Left for Revanth only: README "Who did what" line; `revanth_label` in `results/phase5_audit.csv`; how to share the repo;
write + submit the application note (~17:00 12/18).
(The active chat runs `scripts/watch_next.sh` in the background: it refreshes the line above every 20 min and exits on
seed 3 step 150, a failed lane/Traceback, or new auto_phase3 activity. A new chat after a handoff: restart it.)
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

## DEADLINE: Revanth submits the application ~17:00 PST 2026-12-18. Amendment 8 cut everything not needed.
The application is ONE note ("What draws you to Trajectory, and what would you want to work on? Link projects that
show your work.") + a link. So the deliverable = README.md as the landing page (draft in place, ⟨TBD⟩ = numbers to
fill) + one Phase 3 chart at results/figures/phase3_curves.png. Revanth writes the note in their own words (Claude may
give feedback). The repo is private: Revanth decides how to share it (make public after a privacy check, or other).
Target: Phase 3 done by ~10:00 12/18; submission package (short write-up, figures, README) ready for Revanth by ~14:00.

## Running unattended (nohup; survives chats)
| What | Where | Next |
|---|---|---|
| Phase 1 seed 3 (orphaned from old lane C, log `runs/lane_C.log`) | to step 150 (~14:45) | exits; nothing queued after it |
| `scripts/auto_deadline.sh` (log `runs/auto_deadline.log`) | lane P1: E-pilot upper_E1 now; lane P2: random_E2 after seed 3 | then DECISION.json (E rule + budget gate) → Phase 3 lanes E, F pull from `runs/phase3_jobs.txt` (claims in `runs/phase3_claims/`): delight/highest_grade/random × seeds 1–3, then newest, then upper; exam evals at rounds 4, 8, 10 |
| `scripts/keep_awake.sh` | caffeinate while jobs run | exits by itself |
| `scripts/watch_next.sh` (active chat only) | heartbeat every 20 min | exits on milestones/failures |

- Paused (Amendment 8): Phase 1 extension to 300 (seed 1 ckpt at step 220). Old launchers auto_phase1_ext/auto_phase3 stopped.
- Check: `pgrep -fl "auto_deadline|train_grpo|stream.py"`; `tail -3 runs/lane_*.log`; `cat runs/auto_deadline.log`;
  `ls runs/phase3/*/seed*/DONE`.
- Timing: E-pilot run ≈ 1.3 h (upper longer); Phase 3 run ≈ 1.3–1.5 h, upper ≈ 2+ h; 2 jobs share the GPU.
- If a lane dies: `stream.py` resumes from `ckpt/state.pt` when rerun with the same args (config check).

## Next steps, in order
1. DONE 14:20: Phase 1 at 150 = mean 50.0% vs base 46.7%, +3.3, two-level CI −3.0 to +9.3, gate not passed.
2. DONE 15:06: E=1; budget gate FAILED (upper E1 43.5% < 52.0% dev) → budget 51 per Amendment 6; Phase 3 launched.
   Watcher wakes on the first Phase 3 DONE: sanity-check picks.jsonl/metrics (budget 51 used, delight picks mostly correct).
3. DONE 14:50 12/18: Phase 1 figure (`results/figures/phase1/`); README landing page (drafted); teach Revanth the project in plain English (they must be able to explain it themselves).
4. DONE 15:00 12/18: Phase 5 audit first pass (13 breakthrough / 7 lucky / 0 grader errors; top 3 all lucky). Revanth to label.
5. DONE 03:45 12/18: Phase 3 15/15 analysed; README filled (see LOG). Command used (tested 16:30 on copies):
   `.venv/bin/python scripts/make_figures.py --phase 3 --runs "runs/phase3/*/seed*" --candidate delight_b51 --ship-against highest_grade_b51 random_b51 --two-level-primary --round0-base results/phase0_mac_exam.jsonl --out results/figures/phase3`
   (conditions are named <rule>_b51; newest_b51/upper_b51 are reported in the table, not primary) → fill the write-up → Revanth reviews and submits (they do all submitting).
6. Skipped (optional, after submission if wanted): resume Phase 1 seed 1 to 300 (same command as before; it resumes from step 220).

## Gotchas learned the hard way
- Lid closed on battery → clamshell sleep paused everything ~2 h (caffeinate can't stop it). Mac WAS on a **20 W
  charger** and the battery sits at ~7% under load: a low-battery sleep is possible. Fixed 2026-12-17 11:10: now on Apple's 96 W
  adapter (reads 94 W). Still keep the lid open. Diagnose stalls with `pmset -g log | grep -iE "Sleep |Wake "`.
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
