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

set -e

cd "$(dirname "$0")/.."

echo "LaGAT repository: already cloned at method/lagat_repo/"
echo "Pretrained checkpoints: already present in method/lagat_repo/checkpoints/"

# Download POGEMA wheel files locally so setup.sh can use them without network
echo "Downloading POGEMA wheel files..."
mkdir -p tmp
curl -sL 'https://files.pythonhosted.org/packages/21/1f/de0c00f8480941531fa8a42d27b4e3a84cf103f954ab5b0311a619b36eae/pogema-1.4.0-py3-none-any.whl' -o tmp/pogema-1.4.0-py3-none-any.whl
curl -sL 'https://files.pythonhosted.org/packages/82/7a/e7078d756af69cdb35cd617d95620296067242dc64aec144d803fed24e9a/pogema_toolbox-0.1.1-py3-none-any.whl' -o tmp/pogema_toolbox-0.1.1-py3-none-any.whl
echo "POGEMA wheels: $(ls -lh tmp/*.whl 2>/dev/null | awk '{print $5, $9}')"

echo "All downloads complete."