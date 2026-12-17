#!/bin/bash
# Waits for the LR pilot, applies the pre-registered rule (best dev accuracy at step 60; ties -> smaller LR),
# saves the choice, then starts Phase 1 (3 seeds) and the Phase 3 E-pilot in two lanes.
cd "$(dirname "$0")/.."
until [ -f runs/phase1_lr/lr1e-5/DONE ] && [ -f runs/phase1_lr/lr3e-5/DONE ] && [ -f runs/phase1_lr/lr1e-4/DONE ]; do sleep 60; done
LR=$(.venv/bin/python - <<'PY'
import json
best=None
for lr in ["1e-5","3e-5","1e-4"]:            # smallest first, so ties keep the smaller LR
    acc=json.load(open(f"runs/phase1_lr/lr{lr}/eval_step60_summary.json"))["strict_accuracy"]
    if best is None or acc > best[1]: best=(lr,acc)
json.dump({"chosen_lr":best[0],"dev_acc_step60":best[1],"rule":"best dev at step 60, ties -> smaller"},open("runs/phase1_lr/CHOSEN_LR.json","w"),indent=1)
print(best[0])
PY
)
echo "[$(date '+%F %T')] chosen LR $LR" >> runs/auto.log
P1=".venv/bin/python scripts/train_grpo.py --loss grpo --steps 150 --eval_steps 0,50,100,150 --eval_set exam --max_new_tokens 512 --lr $LR"
S=".venv/bin/python scripts/stream.py --seed 0 --eval_set dev --eval_rounds 0,10 --lr $LR"
cat > runs/queue_C.txt <<Q
$P1 --seed 1 --out runs/phase1/grpo/seed1
$P1 --seed 3 --out runs/phase1/grpo/seed3
$S --rule random --epochs 2 --out runs/phase3_pilot/random_E2
$S --rule upper --epochs 1 --out runs/phase3_pilot/upper_E1
Q
cat > runs/queue_D.txt <<Q
$P1 --seed 2 --out runs/phase1/grpo/seed2
$S --rule random --epochs 1 --out runs/phase3_pilot/random_E1
$S --rule random --epochs 4 --out runs/phase3_pilot/random_E4
Q
nohup scripts/run_queue.sh runs/queue_C.txt C > /dev/null 2>&1 &
sleep 2
nohup scripts/run_queue.sh runs/queue_D.txt D > /dev/null 2>&1 &
echo "[$(date '+%F %T')] launched lanes C and D" >> runs/auto.log
