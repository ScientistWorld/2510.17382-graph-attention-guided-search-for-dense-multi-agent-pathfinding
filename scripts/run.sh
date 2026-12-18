#!/bin/bash
# Compute-job entrypoint. Current job: hardening job 2 (agent-count calibration on
# train, then test-side reference / baselines / variants / shortcuts, official scores).
set -uo pipefail
cd /home/user
bash scripts/hardening/job2.sh
