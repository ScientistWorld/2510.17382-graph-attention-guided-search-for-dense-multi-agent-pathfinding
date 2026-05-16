#!/bin/bash
# End-to-end compact reproduction of the LaGAT core claim.
set -euo pipefail
cd /home/user

if [ "$#" -eq 0 ]; then
  bash /home/user/scripts/method.sh \
    --num-samples 4 \
    --num-agents 48 \
    --time-limit 10 \
    --max-episode-steps 512
else
  bash /home/user/scripts/method.sh "$@"
fi
bash /home/user/scripts/evaluate.sh
