#!/bin/bash
# Deadline plan (Amendment 8). Two model jobs at most, always.
#  1. now: E-pilot upper_E1 (lane P1). After Phase 1 seed 3 (pid given as $1) exits: E-pilot random_E2 (lane P2).
#  2. When both are DONE: pre-registered E rule + budget gate (Amendment 6) -> runs/phase3_pilot/DECISION.json.
#     Budget gate fails -> budget 51 (20%, pre-registered fix).
#  3. Phase 3: two lanes (E, F) pull jobs from one ordered list (primary rules first), exam evals at rounds 4, 8, 10.
# Log: runs/auto_deadline.log
cd "$(dirname "$0")/.."
LOG=runs/auto_deadline.log; SEED3_PID="$1"
PY=.venv/bin/python
PILOT="$PY scripts/stream.py --seed 0 --eval_set dev --eval_rounds 0,10 --lr 3e-5"
say() { echo "[$(date '+%F %T')] $*" >> $LOG; }
run() {  # $1 lane, rest = command
  local lane=$1; shift
  echo "[$(date '+%F %T')] START $*" >> runs/lane_$lane.log
  eval "$*" >> runs/lane_$lane.log 2>&1
  echo "[$(date '+%F %T')] END (exit $?) $*" >> runs/lane_$lane.log
}
say "started (Amendment 8); waiting for seed 3 pid $SEED3_PID before random_E2"
run P1 "$PILOT --rule upper --epochs 1 --out runs/phase3_pilot/upper_E1" &
( while kill -0 "$SEED3_PID" 2>/dev/null; do sleep 30; done
  run P2 "$PILOT --rule random --epochs 2 --out runs/phase3_pilot/random_E2" ) &
wait
for d in random_E1 random_E2 random_E4 upper_E1; do
  [ -f runs/phase3_pilot/$d/DONE ] || { say "STOPPED: E-pilot $d has no DONE (failed?)"; exit 1; }
done
DECISION=$($PY - <<'PY'
import json
acc = lambda d: json.load(open(f"runs/phase3_pilot/{d}/eval_round10_summary.json"))["strict_accuracy"]
rnd = {E: acc(f"random_E{E}") for E in (1, 2, 4)}
best_E = None
for E in (1, 2, 4):                      # smallest first, so ties keep the smaller E
    if best_E is None or rnd[E] > rnd[best_E]:
        best_E = E
upper = acc("upper_E1"); base_dev = 0.52
budget_ok = upper > base_dev
budget = 26 if budget_ok else 51         # Amendment 6: gate fails -> 20% budget
lr = json.load(open("runs/phase1_lr/CHOSEN_LR.json"))["chosen_lr"]
d = {"random_round10_dev": rnd, "chosen_E": best_E, "upper_E1_round10_dev": upper, "base_dev": base_dev,
     "budget_gate_passed": budget_ok, "budget": budget, "lr": lr,
     "rules": "E: best random dev@10, ties->smaller (Amendment 6); budget gate: upper E1 > 52.0% dev, "
              "else budget 51 (Amendment 6); Phase 1 gate not blocking (Amendment 7.3/8)"}
json.dump(d, open("runs/phase3_pilot/DECISION.json", "w"), indent=1)
print(f"{best_E} {lr} {budget}")
PY
)
read E LR BUDGET <<< "$DECISION"
say "decision: $(tr -d '\n' < runs/phase3_pilot/DECISION.json)"
S="$PY scripts/stream.py --lr $LR --epochs $E --budget $BUDGET --eval_set exam --eval_rounds 4,8,10"
JOBS=runs/phase3_jobs.txt; : > $JOBS
for rule in delight highest_grade random newest upper; do   # primary comparisons first, then newest, then upper
  for seed in 1 2 3; do
    echo "$S --rule $rule --seed $seed --out runs/phase3/$rule/seed$seed" >> $JOBS
  done
done
mkdir -p runs/phase3_claims
lane() {
  local i=0
  while IFS= read -r cmd; do
    i=$((i + 1))
    mkdir runs/phase3_claims/$i 2>/dev/null || continue   # atomic claim
    run $1 "$cmd"
  done < $JOBS
  echo "[$(date '+%F %T')] LANE DONE" >> runs/lane_$1.log
}
say "launched Phase 3 lanes E and F (E=$E, LR=$LR, budget=$BUDGET)"
lane E & sleep 5; lane F &
wait
say "Phase 3 finished"
