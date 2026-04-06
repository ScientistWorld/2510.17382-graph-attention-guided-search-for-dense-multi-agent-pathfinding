#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Installs dependencies and runs evaluation.

set -e

cd /home/user

echo "=== Installing PyTorch with CUDA 12.1 ==="
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -10

echo "=== Verifying PyTorch installation ==="
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" || { echo "FAILED: PyTorch import"; exit 1; }

echo "=== Installing PyTorch Geometric ==="
pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://pytorch-geometric.com/whl/torch-2.1.0+cu121.html 2>&1 | tail -10

echo "=== Installing other dependencies ==="
pip install numpy pydantic pytest pandas tensorboard tensorboardx psutil threadpoolctl colorlog wandb pybind11 cppimport matplotlib seaborn tabulate protobuf typing-extensions importlib-metadata dask loguru easydict Pillow scikit-image scikit-learn scipy 2>&1 | tail -10

echo "=== Installing POGEMA ==="
pip install pogema==1.3.0 pogema-toolbox==0.1.0 2>&1 | tail -5

echo "=== Installing additional packages ==="
pip install sample-factory==2.1.1 torchsummaryX gymnasium==0.28.1 pettingzoo==1.22.3 2>&1 | tail -5

echo "=== Installing LaGAT repo ==="
cd /home/user/method/lagat_repo
pip install -e . 2>&1 | tail -5 || true

echo "=== Installing POGEMA repo ==="
cd /home/user/method/pogema_repo
pip install -e . 2>&1 | tail -5 || true

echo "=== Running evaluation ==="
cd /home/user
bash /home/user/scripts/evaluate.sh
echo "=== Done ==="
