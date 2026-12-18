#!/bin/bash
# Score the registered solvers on the visible train slice and mirror the result to
# scoring/scores.json (the hidden test is scripts/evaluate_test.sh).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/evaluate_train.sh "$@"
rc=$?
if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json scoring/scores.json; fi
exit $rc
