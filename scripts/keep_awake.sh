#!/bin/bash
# Keeps the Mac from idle-sleeping while any training job runs (a sleep stalled one step for 27 min).
# Exits by itself once no job has been running for 10 minutes. Does not change any system setting.
while pgrep -f "run_queue|auto_phase1|train_grpo|stream.py" > /dev/null; do
  caffeinate -i -t 600
done
