#!/bin/bash
# Compute-job entrypoint: run the compact LaGAT reproduction and score it.
set -euo pipefail
cd /home/user

echo "=== Run LaGAT reproduction ==="
bash /home/user/scripts/reproduce.sh

echo "=== Score visible train slice ==="
bash /home/user/scripts/evaluate_train.sh

echo "=== Score held-out test slice ==="
bash /home/user/scripts/evaluate_test.sh
