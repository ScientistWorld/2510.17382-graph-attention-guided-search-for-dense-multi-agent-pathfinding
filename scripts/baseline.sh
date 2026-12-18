#!/bin/bash
# Maintainer only: recompute the frozen baseline rows (lacam3 anytime and lacam3
# initial solution) on both slices and store them in eval/{train,test}/baselines.json.
# The evaluators never run baselines themselves; they re-aggregate these rows.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p tmp
python3 eval/train/evaluate.py --registry method/baseline_solvers.json --freeze-baselines \
  --no-baselines --output tmp/baselines_train_scores.json --details tmp/baselines_train_details.json
python3 eval/test/evaluate.py --registry method/baseline_solvers.json --freeze-baselines \
  --no-baselines --output tmp/baselines_test_scores.json --details tmp/baselines_test_details.json
