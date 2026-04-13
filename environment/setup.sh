#!/bin/bash
# Install Python packages into the container overlay.
# Venv at /home/user/venv is pre-populated on GPFS and bind-mounted into container.
# This script only installs POGEMA wheels (binary) since GPU packages are in the venv.

set -e

cd /home/user

# Set PYTHONPATH so system Python can find bind-mounted venv packages
export PYTHONPATH="/home/user/venv/lib/python3.12/site-packages:${PYTHONPATH:-}"

echo "=== Verifying pre-installed packages ==="
python3 -c "import torch; print(f'torch {torch.__version__}')" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null && echo "  numpy: OK" || echo "  numpy: MISSING"
python3 -c "import pogema; print(f'pogema {pogema.__version__}')" 2>/dev/null && echo "  pogema: OK" || echo "  pogema: MISSING"

echo "=== Installing POGEMA wheels (binary packages) ==="
python3 -m pip install --quiet --no-deps \
    'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl' 2>/dev/null || \
    pip install --quiet --no-deps \
    'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl'

echo "=== Setup complete ==="