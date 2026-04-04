#!/bin/bash
# Install Python packages into the container overlay.
# Run by the system on the login node inside the container.

set -e

# PyTorch with CUDA 12.1 support
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# PyTorch Geometric
uv pip install --system torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://pytorchgeometric.com/whl/torch-2.1.0+cu121.html

# Core dependencies from LaGAT requirements
uv pip install --system \
    numpy \
    pydantic \
    pytest \
    pandas \
    tensorboard tensorboardx \
    psutil threadpoolctl \
    colorlog \
    wandb \
    pybind11 \
    cppimport \
    matplotlib seaborn \
    tabulate \
    protobuf \
    typing-extensions \
    importlib-metadata \
    dask[distributed] \
    loguru \
    easydict \
    Pillow \
    scikit-image \
    scikit-learn \
    scipy

# POGEMA and POGEMA Toolbox (provides LaCAM3 and other MAPF algorithms)
uv pip install --system pogema==1.3.0 pogema-toolbox==0.1.0

# Other packages needed by LaGAT evaluation
uv pip install --system \
    sample-factory==2.1.1 \
    torchsummaryX \
    gymnasium==0.28.1 \
    pettingzoo==1.22.3

# Install the LaGAT repo itself
cd /home/user/method/lagat_repo
uv pip install --system -e . 2>/dev/null || true
cd /home/user

# Build LaCAM C++ library (used by LaGAT/pogema-toolbox)
cd /home/user/method/lagat_repo/lacam
mkdir -p build && cd build
cmake .. && make -j4
cd /home/user
