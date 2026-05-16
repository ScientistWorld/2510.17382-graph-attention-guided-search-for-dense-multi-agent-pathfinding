#!/bin/bash
# Final smoke job: validate the packaged, promoted LaGAT reproduction artifact.
set -euo pipefail
cd /home/user

echo "=== Python / CUDA check ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

echo "=== Recompute scores from confirmed raw artifact ==="
bash /home/user/scripts/evaluate.sh

echo "=== Compare confirmed scores against paper reference ==="
python3 /home/user/validate.py --compare
