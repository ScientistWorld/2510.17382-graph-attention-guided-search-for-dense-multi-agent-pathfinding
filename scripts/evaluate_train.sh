#!/bin/bash
# Visible train slice: same protocol as the hidden test on eval/train/instances.json.
# Writes scoring/scores_train.json and per-instance rows to scoring/details_train.json.
# Extra arguments are passed through (e.g. --limit 4 for a quick check).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 eval/train/evaluate.py "$@"
