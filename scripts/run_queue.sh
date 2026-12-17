#!/bin/bash
# Runs a list of training commands one after another (one "lane"), so the Mac GPU is never idle.
# Usage: scripts/run_queue.sh <queue_file> <lane_name>
# Each line of the queue file is one full command. Finished runs (folder has DONE) are skipped by the script itself.
cd "$(dirname "$0")/.."
QUEUE="$1"; LANE="$2"
echo $$ > "runs/lane_${LANE}.pid"
while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  echo "[$(date '+%F %T')] START $cmd" >> "runs/lane_${LANE}.log"
  eval "$cmd" >> "runs/lane_${LANE}.log" 2>&1
  echo "[$(date '+%F %T')] END (exit $?) $cmd" >> "runs/lane_${LANE}.log"
done < "$QUEUE"
echo "[$(date '+%F %T')] LANE DONE" >> "runs/lane_${LANE}.log"
rm -f "runs/lane_${LANE}.pid"
