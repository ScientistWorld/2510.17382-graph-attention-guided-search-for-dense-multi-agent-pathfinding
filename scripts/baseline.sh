#!/bin/bash
# Baseline is run alongside LaGAT in the compact method experiment.
set -euo pipefail
cd /home/user

bash /home/user/scripts/method.sh "$@"
bash /home/user/scripts/evaluate.sh
