#!/bin/bash
# Evaluate the visible train slice from method-produced artifacts.
set -euo pipefail
cd /home/user

python3 /home/user/eval/train/evaluate.py "$@"
