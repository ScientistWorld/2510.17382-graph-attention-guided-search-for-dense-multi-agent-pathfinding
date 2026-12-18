#!/bin/bash
# End-to-end reproduction of the gym's stored scores: build the planners, freeze the
# baselines, then score the registered solvers (the paper's method, LaGAT) on the
# train slice and on the hidden test slice. The reference run must be the only
# workload on the machine (the budget is CPU time, but cache contention still matters).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
