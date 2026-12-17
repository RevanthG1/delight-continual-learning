#!/bin/bash
# Background watcher for the active chat: refreshes the STATUS heartbeat every 20 min and exits when
# something needs attention (seed 3 step-150 eval, a failed lane, a Traceback, or auto_phase3 STOPPED/finished).
cd "$(dirname "$0")/.." || exit 1
START_AUTO3=$(wc -l < runs/auto3.log)
i=0
while true; do
  if [ -f runs/phase1/grpo/seed3/eval_step150_summary.json ]; then echo "EVENT seed3 step150"; exit 0; fi
  if grep -qE "END \(exit [1-9]" runs/lane_*.log 2>/dev/null; then echo "EVENT lane failure"; grep -E "END \(exit [1-9]" runs/lane_*.log; exit 0; fi
  if grep -q "Traceback" runs/lane_*.log 2>/dev/null; then echo "EVENT traceback"; grep -l Traceback runs/lane_*.log; exit 0; fi
  if tail -n +"$((START_AUTO3+1))" runs/auto3.log | grep -qiE "STOPPED|DECISION|launched"; then echo "EVENT auto3"; tail -5 runs/auto3.log; exit 0; fi
  if [ $((i % 20)) -eq 0 ]; then
    sed -i '' "s/^Last heartbeat: .*/Last heartbeat: $(date '+%Y-%m-%d %H:%M') PST — active chat (watcher running; next: step 1)./" docs/STATUS.md
  fi
  i=$((i+1)); sleep 60
done
