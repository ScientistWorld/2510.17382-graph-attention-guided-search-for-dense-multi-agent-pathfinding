#!/bin/bash
# End-to-end reproduction script for LaGAT.
# Run this inside the container after data/models are downloaded.

set -e

cd /home/user

echo "=== Reproducing LaGAT results ==="

# Run the evaluation
echo "Running evaluation..."
bash scripts/evaluate.sh

echo "=== Reproduction complete ==="
echo "Results are in scoring/scores.json"
