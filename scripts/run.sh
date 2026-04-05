#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Installs dependencies and runs evaluation.

set -e

cd /home/user

echo "=== Installing LaGAT repo ==="
cd /home/user/method/lagat_repo
pip install -e . 2>&1 | tail -5

echo "=== Installing POGEMA repo ==="
cd /home/user/method/pogema_repo
pip install -e . 2>&1 | tail -5

echo "=== Running evaluation ==="
cd /home/user
bash /home/user/scripts/evaluate.sh
echo "=== Done ==="
