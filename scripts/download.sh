#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~2 GB (LaGAT repo + POGEMA + dependencies)
# Estimated disk usage: ~5 GB (including compiled binaries)
#
# The LaGAT repository is cloned into method/lagat_repo/.
# Pretrained MAGAT+ checkpoints are included in the repo:
#   - checkpoints/magat_plus_pretrained/195.pt (pre-trained on 21K instances)
#   - checkpoints/magat_plus_dense_warehouse_finetuned/51.pt (finetuned on dense warehouse)
#   - checkpoints/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt (compiled C++ model)
#
# All Python dependencies are installed via environment/setup.sh.
# No additional downloads are required for the core evaluation.

set -e

cd "$(dirname "$0")/.."

echo "LaGAT repository: already cloned at method/lagat_repo/"
echo "Pretrained checkpoints: already present in method/lagat_repo/checkpoints/"
echo "All Python packages will be installed via environment/setup.sh"
echo "Download complete."
