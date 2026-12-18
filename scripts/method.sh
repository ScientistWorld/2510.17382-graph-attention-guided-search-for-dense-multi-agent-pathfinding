#!/bin/bash
# Prepare the registered solvers (builds the C++ planners). The evaluators also run
# each registry entry's "prepare" command before scoring it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash method/solvers/build.sh
