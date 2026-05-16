#!/bin/bash
# Compute job: probe a denser 96-agent warehouse setting with the paper's
# 30 second planning limit, after 128-agent CPU-only inference timed out.
set -euo pipefail
cd /home/user

echo "=== Python / CUDA check ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

echo "=== Run LaGAT vs LaCAM3 dense-warehouse experiment: 96 agents ==="
bash /home/user/scripts/method.sh \
  --output /home/user/scoring/raw_lagat_results_96_agents.json \
  --num-samples 8 \
  --num-agents 96 \
  --time-limit 30 \
  --max-episode-steps 1024

echo "=== Summarize exploratory 96-agent artifact ==="
python3 - <<'PY'
import json
from pathlib import Path

raw = json.loads(Path("/home/user/scoring/raw_lagat_results_96_agents.json").read_text())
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
