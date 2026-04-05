#!/bin/bash
# End-to-end reproduction script for LaGAT.
# Run this inside the container after data/models are downloaded.
set -e
cd /home/user
bash /home/user/scripts/evaluate.sh
