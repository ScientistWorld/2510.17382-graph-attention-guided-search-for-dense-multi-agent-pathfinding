#!/bin/bash
# Compute-job entrypoint. Current job: hardening job 1 (train slice).
set -uo pipefail
cd /home/user
bash scripts/hardening/job1_train.sh
