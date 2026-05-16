#!/bin/bash
# Score the visible train and held-out test evaluation slices.
set -euo pipefail
cd /home/user

echo "=== Evaluate train slice ==="
bash /home/user/scripts/evaluate_train.sh

echo "=== Evaluate held-out test slice ==="
bash /home/user/scripts/evaluate_test.sh
