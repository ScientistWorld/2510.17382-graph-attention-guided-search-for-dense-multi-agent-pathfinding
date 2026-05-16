#!/bin/bash
# Install Python packages into the overlay's writable layer.
set -euo pipefail
cd /home/user

echo "=== Installing PyTorch 2.5.1 (CUDA 12.1) ==="
uv pip install --system \
    'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cu121' \
    2>&1 | tail -20

echo "=== Installing MAPF Python dependencies ==="
uv pip install --system \
    'numpy>=1.24,<3' 'gymnasium==0.28.1' 'pogema==1.4.0' \
    'pogema-toolbox==0.1.1' 'pydantic<2' 'wandb' 'PyYAML' \
    2>&1 | tail -20

echo "=== Verifying ==="
python3 -c "import torch; print('torch OK', torch.__version__)"
python3 -c "import pogema; print('pogema OK')"
python3 -c "import pogema_toolbox; print('pogema-toolbox OK')"
echo "=== Setup complete ==="
