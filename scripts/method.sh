#!/bin/bash
# Run the paper's method (MAGAT+ with CS-PIBT).
# Just calls evaluate.sh which runs both MAGAT+ and baselines.
set -e
cd /home/user
bash /home/user/scripts/evaluate.sh
