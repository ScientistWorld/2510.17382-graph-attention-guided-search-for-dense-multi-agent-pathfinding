#!/bin/bash
# End-to-end compact reproduction of the LaGAT core claim.
set -euo pipefail
cd /home/user

bash /home/user/scripts/method.sh "$@"
bash /home/user/scripts/evaluate.sh
