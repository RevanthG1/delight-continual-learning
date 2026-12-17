#!/bin/bash
# Background watcher for the active chat: refreshes the STATUS heartbeat every 20 min and exits when
# something needs attention (seed 3 step-150 eval, a failed lane, a Traceback, or auto_deadline STOPPED/decision/finished).
cd "$(dirname "$0")/.." || exit 1
SEEN=$(grep -ciE "STOPPED|decision|finished" runs/auto_deadline.log 2>/dev/null); SEEN=${SEEN:-0}
P3_START=$(ls runs/phase3/*/seed*/DONE 2>/dev/null | wc -l | tr -d " "); S3_DONE=0; [ -f runs/phase1/grpo/seed3/eval_step150_summary.json ] && S3_DONE=1
i=0
while true; do
  if [ $S3_DONE = 0 ] && [ -f runs/phase1/grpo/seed3/eval_step150_summary.json ]; then echo "EVENT seed3 step150"; exit 0; fi
  if grep -qE "END \(exit [1-9]" runs/lane_[CEFP]*.log 2>/dev/null; then echo "EVENT lane failure"; grep -E "END \(exit [1-9]" runs/lane_[CEFP]*.log; exit 0; fi
  if grep -q "Traceback" runs/lane_[CEFP]*.log 2>/dev/null; then echo "EVENT traceback"; grep -l Traceback runs/lane_[CEFP]*.log; exit 0; fi
  if grep -qiE "STOPPED|decision|finished" runs/auto_deadline.log 2>/dev/null && [ "$(grep -ciE "STOPPED|decision|finished" runs/auto_deadline.log)" -gt "$SEEN" ]; then echo "EVENT auto_deadline"; tail -5 runs/auto_deadline.log; exit 0; fi
  if [ "$P3_START" = 0 ] && ls runs/phase3/*/seed*/DONE >/dev/null 2>&1; then echo "EVENT first Phase 3 run done"; ls runs/phase3/*/seed*/DONE; exit 0; fi
  if [ $((i % 20)) -eq 0 ]; then
    sed -i '' "s/^Last heartbeat: .*/Last heartbeat: $(date '+%Y-%m-%d %H:%M') PST — active chat (watcher running; see Next steps)./" docs/STATUS.md
  fi
  i=$((i+1)); sleep 60
done
