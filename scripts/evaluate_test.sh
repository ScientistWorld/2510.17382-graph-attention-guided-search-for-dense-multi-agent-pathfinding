#!/bin/bash
# Evaluate the held-out test slice from method-produced artifacts.
set -euo pipefail
cd /home/user

python3 /home/user/eval/test/evaluate.py "$@"
