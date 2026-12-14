#!/bin/bash
# Context check only (a future agent may NOT change the dataset seed): how much
# does the 4-instance test mean move when the 8 generated instances are
# redrawn? Dataset seeds 1, 2, 3; both methods rerun on each instance set.
source /home/user/redteam/common/harness.sh
rt_begin check_dataset_seed_spread
for d in 1 2 3; do
  rt_reset
  rt_planner lagat_init_d$d  --key LaGAT-Init  --kind lagat  --dataset-seed $d
  rt_planner lacam3_init_d$d --key LaCAM3-Init --kind lacam3 --extra="--no-star" --dataset-seed $d
  python3 $RT/common/artifact.py --out $W/scoring/raw_lagat_results.json \
    --entry LaGAT-Init=$RT/runs/lagat_init_d$d.json \
    --entry LaCAM3-Init=$RT/runs/lacam3_init_d$d.json
  rt_train _d$d
  rt_hidden_test _d$d
done
