#!/bin/bash
# Waits for Phase 1 (3 seeds, extended to 300 steps by Amendment 7) and the E-pilot, applies the pre-registered rules,
# and starts Phase 3 if allowed.
#   E rule (Amendment 6): best random-rule dev accuracy at round 10 among E = 1, 2, 4; ties -> smaller E.
#   Budget gate (Amendment 6): upper (E=1) dev at round 10 must beat the base dev score 52.0%.
#   Phase 1 gate at step 300 (Amendment 7): computed and recorded; per Amendment 7.3 it no longer blocks Phase 3.
# Phase 3 starts ONLY if the budget gate passes. Otherwise it logs why and stops.
# Log: runs/auto3.log; decision: runs/phase3_pilot/DECISION.json.
cd "$(dirname "$0")/.."
LOG=runs/auto3.log
ready() {
  for s in 1 2 3; do [ -f runs/phase1/grpo/seed$s/eval_step300_summary.json ] || return 1; done
  for d in random_E1 random_E2 random_E4 upper_E1; do [ -f runs/phase3_pilot/$d/DONE ] || return 1; done
}
echo "[$(date '+%F %T')] (re)started (Amendment 7): waiting for Phase 1 step 300 + E-pilot" >> $LOG
until ready; do
  if ! pgrep -f "run_queue.sh|auto_phase1_ext.sh" > /dev/null; then
    sleep 120; ready && break
    echo "[$(date '+%F %T')] STOPPED: no lane is running but a run is unfinished (failed?)" >> $LOG; exit 1
  fi
  sleep 60
done
# make sure every earlier lane has fully exited (never 3 model jobs at once)
while ls runs/lane_C.pid runs/lane_D.pid runs/lane_G.pid runs/lane_H.pid > /dev/null 2>&1; do sleep 30; done

.venv/bin/python scripts/phase1_gate.py --step 300 >> $LOG 2>&1
DECISION=$(.venv/bin/python - <<'PY'
import json
acc = lambda d: json.load(open(f"runs/phase3_pilot/{d}/eval_round10_summary.json"))["strict_accuracy"]
rnd = {E: acc(f"random_E{E}") for E in (1, 2, 4)}
best_E = None
for E in (1, 2, 4):                      # smallest first, so ties keep the smaller E
    if best_E is None or rnd[E] > rnd[best_E]:
        best_E = E
upper = acc("upper_E1"); base_dev = 0.52
budget_ok = upper > base_dev
p1 = json.load(open("results/phase1_gate.json"))
p1_ok = bool(p1.get("gate_passed"))
lr = json.load(open("runs/phase1_lr/CHOSEN_LR.json"))["chosen_lr"]
d = {"random_round10_dev": rnd, "chosen_E": best_E, "upper_E1_round10_dev": upper, "base_dev": base_dev,
     "budget_gate_passed": budget_ok, "phase1_gate_passed": p1_ok, "lr": lr,
     "launch_phase3": budget_ok,  # Amendment 7.3: the Phase 1 gate is recorded, not blocking
     "rules": "E: best random dev@10, ties->smaller (Amendment 6); budget gate: upper E1 > 52.0% dev; "
              "Phase 1 gate (step 300, recorded only, Amendment 7.3)"}
json.dump(d, open("runs/phase3_pilot/DECISION.json", "w"), indent=1)
print(f"{int(d['launch_phase3'])} {best_E} {lr}")
PY
)
read LAUNCH E LR <<< "$DECISION"
echo "[$(date '+%F %T')] decision: $(cat runs/phase3_pilot/DECISION.json | tr -d '\n')" >> $LOG
if [ "$LAUNCH" != "1" ]; then
  echo "[$(date '+%F %T')] STOPPED: the budget gate did not pass; Phase 3 NOT launched (pre-registered fix needed)" >> $LOG
  exit 0
fi
S=".venv/bin/python scripts/stream.py --lr $LR --epochs $E --eval_set exam --eval_rounds 0,2,4,6,8,10"
: > runs/queue_E.txt; : > runs/queue_F.txt
n=0
for seed in 1 2 3; do
  for rule in delight highest_grade random newest upper; do
    q=runs/queue_E.txt; [ $((n % 2)) = 1 ] && q=runs/queue_F.txt
    echo "$S --rule $rule --seed $seed --out runs/phase3/$rule/seed$seed" >> $q
    n=$((n + 1))
  done
done
nohup scripts/run_queue.sh runs/queue_E.txt E > /dev/null 2>&1 &
sleep 2
nohup scripts/run_queue.sh runs/queue_F.txt F > /dev/null 2>&1 &
echo "[$(date '+%F %T')] launched Phase 3 lanes E and F (E=$E, LR=$LR)" >> $LOG
