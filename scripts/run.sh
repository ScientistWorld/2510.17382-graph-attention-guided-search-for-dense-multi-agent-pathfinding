#!/bin/bash
# Compute-job entrypoint: reproduces the gym's stored scores end to end (frozen lacam3
# baselines, then the reference LaGAT on the train slice and on the hidden test slice).
# Hardening evidence jobs are under scripts/hardening/.
set -uo pipefail
cd /home/user
bash scripts/reproduce.sh
