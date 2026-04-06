#!/bin/bash
# Job script for LaGAT MAPF evaluation.
# Installs dependencies and runs evaluation.

set -e

cd /home/user

echo "=== Installing uv ==="
pip install uv || { echo "FAILED: pip install uv"; exit 1; }

echo "=== Verifying PyTorch installation ==="
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" || { echo "FAILED: PyTorch import"; exit 1; }

echo "=== Installing PyTorch Geometric ==="
uv pip install --system torch_geometric pyg_lib==0.3.1 torch_scatter==2.1.1 torch_sparse==0.6.17 torch_spline_conv==1.2.2 torch_cluster==1.6.1 -f https://pytorch-geometric.com/whl/torch-1.13.1+cu116.html || { echo "FAILED: PyG installation"; exit 1; }

echo "=== Installing other dependencies ==="
uv pip install --system numpy pydantic pytest pandas tensorboard tensorboardx psutil threadpoolctl colorlog wandb pybind11 cppimport matplotlib seaborn tabulate protobuf typing-extensions importlib-metadata dask loguru easydict Pillow scikit-image scikit-learn scipy || { echo "FAILED: dependency installation"; exit 1; }

echo "=== Installing POGEMA ==="
uv pip install --system pogema==1.3.0 pogema-toolbox==0.1.0 || { echo "FAILED: POGEMA installation"; exit 1; }

echo "=== Installing additional packages ==="
uv pip install --system sample-factory==2.1.1 torchsummaryX gymnasium==0.28.1 pettingzoo==1.22.3 || { echo "FAILED: additional packages installation"; exit 1; }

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
