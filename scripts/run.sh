#!/bin/bash
# Compute job: probe the paper's 128-agent dense warehouse scale beyond the
# official scored 80-agent core-claim-plus artifact.
set -euo pipefail
cd /home/user

echo "=== Python / CUDA check ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

echo "=== Run LaGAT vs LaCAM3 dense-warehouse experiment: 128 agents ==="
bash /home/user/scripts/method.sh \
  --output /home/user/scoring/raw_lagat_results_128_agents_4096.json \
  --num-samples 8 \
  --num-agents 128 \
  --time-limit 30 \
  --max-episode-steps 4096

echo "=== Summarize exploratory 128-agent artifact ==="
python3 - <<'PY'
import json
from pathlib import Path

raw = json.loads(Path("/home/user/scoring/raw_lagat_results_128_agents_4096.json").read_text())
for method, payload in raw["methods"].items():
    summary = payload["summary"]
    print(
        method,
        "success_rate=", summary["success_rate"],
        "soc_normalized=", summary["soc_normalized"],
        "num_solved=", summary["num_solved"],
        "num_evaluated=", summary["num_evaluated"],
    )
PY

echo "=== Validate existing confirmed scores ==="
python3 /home/user/validate.py --compare
