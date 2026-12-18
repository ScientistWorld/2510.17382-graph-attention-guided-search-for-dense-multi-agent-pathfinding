#!/bin/bash
# Compute-job entrypoint. Current job: hardening job 4 (reference alone from the final
# code, then round-2 improvement candidates on train and the pick with seeds on test).
# The end-to-end reproduction of the stored scores is scripts/reproduce.sh.
set -uo pipefail
cd /home/user
bash scripts/hardening/job4.sh
