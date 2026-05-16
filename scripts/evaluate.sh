#!/bin/bash
# Evaluate method artifacts without importing method/.
set -euo pipefail
cd /home/user

python3 /home/user/eval/aggregate_lagat.py "$@"
