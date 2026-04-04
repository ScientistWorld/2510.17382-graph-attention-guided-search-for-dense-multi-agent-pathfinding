#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Installs dependencies and runs evaluation.

set -e

cd /home/user

# ==============================================================================
# Step 1: Install Python dependencies
# ==============================================================================
echo "=== Installing dependencies ==="

# Core PyTorch packages
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3

# PyTorch Geometric
pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://pytorchgeometric.com/whl/torch-2.1.0+cu121.html 2>&1 | tail -3

# Core packages
pip install numpy pydantic pandas tensorboard tensorboardx psutil threadpoolctl colorlog wandb pybind11 cppimport matplotlib seaborn tabulate protobuf typing-extensions importlib-metadata loguru easydict Pillow scikit-image scikit-learn scipy 2>&1 | tail -3

# POGEMA and toolbox
pip install pogema==1.3.0 pogema-toolbox==0.1.0 2>&1 | tail -3

# Additional packages
pip install gymnasium==0.28.1 pettingzoo==1.22.3 sample-factory==2.1.1 torchsummaryX pytest 2>&1 | tail -3

echo "Dependencies installed."

# ==============================================================================
# Step 2: Run evaluation
# ==============================================================================
echo "=== Running evaluation ==="
bash /home/user/scripts/evaluate.sh
echo "=== Done ==="
