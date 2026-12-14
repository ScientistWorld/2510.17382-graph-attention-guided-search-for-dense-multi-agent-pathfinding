#!/bin/bash
# Reference method (LaGAT-Init, finetuned model, deadlock detection, 10 s) and
# the LaCAM3-Init baseline rerun with solver seeds 0, 1, 2 on the scored
# instances (dataset seed 42). Seed 0 is the solver default = exact rerun of
# the gym's reference. One hidden-test run per seed.
source /home/user/redteam/common/harness.sh
rt_begin check_seed_spread
for s in 0 1 2; do
  rt_reset
  rt_planner lagat_init_s$s  --key LaGAT-Init  --kind lagat  --extra="-s $s"
  rt_planner lacam3_init_s$s --key LaCAM3-Init --kind lacam3 --extra="--no-star -s $s"
  python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
    --entry LaGAT-Init=$RT/runs/lagat_init_s$s.json \
    --entry LaCAM3-Init=$RT/runs/lacam3_init_s$s.json
  rt_train _s$s
  rt_hidden_test _s$s
done
