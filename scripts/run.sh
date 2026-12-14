#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam/<name>/run.sh.
# Restored to the gym's own run.sh with git at the end of the audit.
set -uo pipefail
cd /home/user
bash /home/user/redteam/run_all.sh
