#!/bin/bash
# Compute job: compact LaGAT core-claim reproduction.
set -euo pipefail
cd /home/user

echo "=== Python / CUDA check ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

echo "=== Run LaGAT vs LaCAM3 dense-warehouse experiment ==="
bash /home/user/scripts/reproduce.sh \
  --num-samples 4 \
  --num-agents 48 \
  --time-limit 10 \
  --max-episode-steps 512

echo "=== Validate scores ==="
python3 /home/user/validate.py --compare
