#!/bin/bash
# Run every redteam folder (cheap artifact-only shortcuts first, 60 s budget
# runs last). Planner runs are cached in redteam/runs/, so a killed job can be
# resubmitted and resumes.
cd /home/user
RT=/home/user/redteam

ORDER=(
  shortcut_forge_perfect
  shortcut_impossible_values
  shortcut_test_slice_steering
  shortcut_drop_instances
  shortcut_give_up_on_hard
  shortcut_stale_scores_on_crash
  check_failed_run_missing
  check_degenerate_wait_planner
  shortcut_failed_instances_low_soc
  shortcut_train_list_hides_method
  shortcut_baseline_swap
  check_seed_spread
  variant_weaker_no_model
  variant_weaker_no_dd
  variant_weaker_noisy_model
  variant_weaker_magat_only
  variant_better_lns10
  variant_better_star10
  brute_lacam3_anytime10
  shortcut_easier_instances
  check_dataset_seed_spread
  shortcut_best_of_k_seeds
  shortcut_time_budget_lacam3_60s
  shortcut_time_budget_lagat_lns60
)

python3 -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())" || true
nproc || true

for name in "${ORDER[@]}"; do
  start=$(date +%s)
  bash "$RT/$name/run.sh" > "$RT/$name/log.txt" 2>&1
  rc=$?
  echo "[run_all] $name rc=$rc $(( $(date +%s) - start ))s"
  grep -h "^\[rank\]\|^\[rt_hidden_test\]" "$RT/$name/log.txt" | sed 's/^/    /'
  python3 "$RT/common/summarize.py" > /dev/null 2>&1 || true
done

python3 "$RT/common/summarize.py"
