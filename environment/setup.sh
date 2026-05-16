#!/bin/bash
# Install Python packages into the overlay's writable layer.
# The overlay shadows /home/user/venv. Install packages into /home/user/container_pkgs.
set -euo pipefail
cd /home/user
PIP="python3 -m pip"
TARGET="/home/user/container_pkgs"
mkdir -p "$TARGET"

echo "=== Installing PyTorch 2.5.1 (CUDA 12.1) ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cu121' \
    2>&1 | tail -5

echo "=== Installing numpy, gymnasium, POGEMA ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'numpy>=1.24,<3' 'gymnasium==0.28.1' 'pogema==1.4.0' \
    2>&1 | tail -5

echo "=== Installing pre-built pathtools wheel ==="
$PIP install --no-cache-dir --target "$TARGET" \
    /home/user/tmp/pathtools-0.1.2-py3-none-any.whl \
    2>&1 | tail -3

echo "=== Installing pogema-toolbox ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'pogema-toolbox==0.1.1' \
    2>&1 | tail -5

echo "=== Verifying ==="
python3 -c "import sys; sys.path.insert(0,'${TARGET}'); import torch; print('torch OK')" 2>/dev/null || echo "torch MISSING"
python3 -c "import sys; sys.path.insert(0,'${TARGET}'); import pogema; print('pogema OK')" 2>/dev/null || echo "pogema MISSING"
python3 -c "import sys; sys.path.insert(0,'${TARGET}'); import pathtools; print('pathtools OK')" 2>/dev/null || echo "pathtools MISSING"
echo "=== Setup complete ==="