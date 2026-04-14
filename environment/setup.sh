#!/bin/bash
# Install Python packages into the overlay's writable layer.
# The overlay shadows /home/user/venv (broken torch from earlier). We install
# packages into /home/user/container_pkgs via --target, which goes into the
# overlay's writable layer. At runtime, /home/user/container_pkgs takes
# priority over the shadowed venv.

set -euo pipefail

cd /home/user

# Use Python 3.12 from python.org (installed in container.def)
PYTHON="/usr/local/bin/python3.12"
PIP="$PYTHON -m pip"

# Install target directory (goes into overlay writable layer)
TARGET="/home/user/container_pkgs"
mkdir -p "$TARGET"

echo "=== Installing PyTorch 2.5.1 (CUDA 12.1) ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'torch==2.5.1' --index-url 'https://download.pytorch.org/whl/cu121' \
    2>&1 | tail -5

echo "=== Installing numpy and gymnasium ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'numpy==2.4.4' 'gymnasium==0.28.1' \
    2>&1 | tail -3

echo "=== Installing POGEMA wheels ==="
$PIP install --no-cache-dir --target "$TARGET" \
    'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl' \
    2>&1 | tail -3

echo "=== Verifying packages ==="
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import torch; print(f'torch {torch.__version__}')" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null && echo "  numpy: OK" || echo "  numpy: MISSING"
$PYTHON -c "import sys; sys.path.insert(0,'${TARGET}'); import pogema; print(f'pogema {pogema.__version__}')" 2>/dev/null && echo "  pogema: OK" || echo "  pogema: MISSING"

echo "=== Setup complete ==="
