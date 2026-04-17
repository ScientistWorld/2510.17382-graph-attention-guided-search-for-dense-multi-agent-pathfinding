#!/bin/bash
# Install Python packages into the overlay's writable layer.
# The overlay shadows /home/user/venv. We install packages into /home/user/container_pkgs
# which goes into the overlay's writable layer, bypassing the shadowed venv.
# CUDA toolkit is pre-installed via container.def (nvidia cuda-toolkit-12-4).

set -euo pipefail

cd /home/user

PYTHON="python3"
PIP="$PYTHON -m pip"

TARGET="/home/user/container_pkgs"
mkdir -p "$TARGET"

echo "=== Installing PyTorch 2.5.1 (CUDA 12.4) ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cu124' \
    2>&1 | tail -5

echo "=== Installing numpy and gymnasium ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'numpy>=1.24,<3' 'gymnasium==0.28.1' \
    2>&1 | tail -3

echo "=== Installing POGEMA wheels (from container image /tmp/) ==="
$PIP install --no-cache-dir --target "$TARGET" \
    /tmp/pogema-1.4.0-py3-none-any.whl \
    /tmp/pogema_toolbox-0.1.1-py3-none-any.whl \
    2>&1 | tail -3

echo "=== Verifying packages ==="
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import torch; print(f'torch {torch.__version__}')" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null && echo "  numpy: OK" || echo "  numpy: MISSING"
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import pogema; print(f'pogema {pogema.__version__}')" 2>/dev/null && echo "  pogema: OK" || echo "  pogema: MISSING"

echo "=== Setup complete ==="
