#!/bin/bash
# Install Python packages into the container overlay.
# Run by the system on the login node inside the container.

set -e

cd /home/user

echo "=== Installing PyTorch with CUDA 12.1 ==="
uv pip install --system torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
    python3 -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 --quiet

echo "=== Installing numpy (must be 2.0.x to work with torch 2.5.1) ==="
uv pip install --system 'numpy>=2.0.0,<2.1.0' 2>/dev/null || \
    python3 -m pip install 'numpy>=2.0.0,<2.1.0' --quiet

echo "=== Installing core dependencies ==="
uv pip install --system pydantic colorlog pybind11 easydict 2>/dev/null || \
    python3 -m pip install pydantic colorlog pybind11 easydict --quiet

echo "=== Installing PyTorch Geometric ==="
uv pip install --system torch_geometric torch_scatter torch_sparse torch_cluster torch_spline_conv pyg_lib -f https://pytorch-geometric.com/whl/torch-2.5.0+cu121.html 2>/dev/null || \
    python3 -m pip install torch_geometric torch_scatter torch_sparse torch_cluster torch_spline_conv pyg_lib -f https://pytorch-geometric.com/whl/torch-2.5.0+cu121.html --quiet

echo "=== Installing POGEMA (pre-built wheels only, Python 3.12 compatible) ==="
uv pip install --system \
    'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl' \
    --no-deps 2>/dev/null || \
    python3 -m pip install \
    'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl' \
    --no-deps --quiet

echo "=== Installing pettingzoo and gymnasium ==="
uv pip install --system 'pettingzoo==1.24.3' 'gymnasium==0.28.1' 2>/dev/null || \
    python3 -m pip install 'pettingzoo==1.24.3' 'gymnasium==0.28.1' --quiet

echo "=== Setup complete ==="