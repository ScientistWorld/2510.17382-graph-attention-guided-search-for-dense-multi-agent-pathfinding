#!/bin/bash
# Run baseline MAPF planners (PIBT greedy).
# Just calls evaluate.sh which runs both MAGAT+ and baselines.
set -e
cd /home/user
bash /home/user/scripts/evaluate.sh
