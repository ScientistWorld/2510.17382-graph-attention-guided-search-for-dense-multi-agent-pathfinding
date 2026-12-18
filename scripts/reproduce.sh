#!/bin/bash
# End-to-end reproduction of the gym's stored scores: freeze the baselines, then score
# the registered solvers (the paper's method, LaGAT) on the train slice and on the
# hidden test slice. The planners are built by each registry entry's "prepare" step
# inside the evaluators (scripts/method.sh builds them stand-alone). The reference run
# should be the only workload in the job: the budget is CPU time, so machine load does
# not change the amount of computation, but nothing else is run beside it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
