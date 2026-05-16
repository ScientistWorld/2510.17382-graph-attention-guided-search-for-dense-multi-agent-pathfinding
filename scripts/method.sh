#!/bin/bash
# Run the paper method: LaGAT search guided by the finetuned MAGAT+ model.
set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user/method/lagat_repo:/home/user/method/pogema_repo:${PYTHONPATH:-}"
export WANDB_MODE=disabled

python3 /home/user/method/run_lagat_experiment.py "$@"
