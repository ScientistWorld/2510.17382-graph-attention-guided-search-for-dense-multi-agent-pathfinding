#!/bin/bash
# Hidden test. Runs every solver registered in method/solvers.json on the held-out
# instances in eval/test/ under the fixed CPU-time budget, checks every plan and
# computes the scores itself; also re-aggregates the frozen baselines. Writes
# scoring/scores_test.json (worst values for any method whose run fails).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 eval/test/evaluate.py
