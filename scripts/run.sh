#!/bin/bash
# Compute-job entrypoint. Current job: hardening job 3 (final): reproduces the reference
# end to end (scripts/reproduce.sh) alone, then extra hardening checks.
set -uo pipefail
cd /home/user
bash scripts/hardening/job3.sh
