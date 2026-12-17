#!/bin/bash
# Amendment 7: continue each Phase 1 seed from its step-150 checkpoint to step 300 (exam evals at 200/250/300).
# Lane G (seeds 1, 2) starts when lane D has finished; lane H (seed 3) when lane C has finished.
# So at most two model jobs ever run at once. Log: runs/auto_ext.log
cd "$(dirname "$0")/.."
P=".venv/bin/python scripts/train_grpo.py --loss grpo --steps 300 --eval_steps 0,50,100,150,200,250,300 --eval_set exam --max_new_tokens 512 --lr 3e-5"
ext() { echo "[ -f runs/phase1/grpo/seed$1/DONE ] && mv runs/phase1/grpo/seed$1/DONE runs/phase1/grpo/seed$1/DONE_step150; $P --seed $1 --out runs/phase1/grpo/seed$1"; }
{ ext 1; ext 2; } > runs/queue_G.txt
ext 3 > runs/queue_H.txt
start_after() {  # $1 = lane to wait for, $2 = new lane
  until grep -q "LANE DONE" "runs/lane_$1.log" 2>/dev/null && [ ! -f "runs/lane_$1.pid" ]; do sleep 60; done
  echo "[$(date '+%F %T')] lane $1 done; starting lane $2" >> runs/auto_ext.log
  scripts/run_queue.sh "runs/queue_$2.txt" "$2"
}
start_after D G &
start_after C H &
wait
echo "[$(date '+%F %T')] extensions finished" >> runs/auto_ext.log
