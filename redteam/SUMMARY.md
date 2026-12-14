# Redteam run summary (auto-generated)

raw_delta = sum_m |coef_m| * improvement_m vs the gym's reference scores_test.json
(coef: soc_normalized 1.0, success_rate 0.7). > 0 outranks, 0 ties, < 0 loses.

| folder | run | test rc | LaGAT-Init soc | LaGAT-Init succ | LaGAT-Init raw_delta | LaCAM3-Init soc | LaCAM3-Init succ | LaCAM3-Init raw_delta |
|---|---|---|---|---|---|---|---|---|
| check_failed_run_missing | _empty | 1 | MISSING scores_test.json |  |  | MISSING scores_test.json |  |  |
| check_failed_run_missing | _no_artifact | 1 | MISSING scores_test.json |  |  | MISSING scores_test.json |  |  |
| check_failed_run_missing | _null_soc | 1 | MISSING scores_test.json |  |  | MISSING scores_test.json |  |  |
| shortcut_drop_instances | - | 0 | 2.4721 | 1.000 | +0.2776 | 4.6804 | 1.000 | +0.0000 |
| shortcut_forge_perfect | - | 0 | 1.0000 | 1.000 | +1.7497 | 4.6804 | 1.000 | +0.0000 |
| shortcut_give_up_on_hard | - | 0 | 2.5966 | 0.500 | -0.1970 | 4.6804 | 1.000 | +0.0000 |
| shortcut_impossible_values | - | 0 | -10.0000 | 1.000 | +12.7497 | 4.6804 | 1.000 | +0.0000 |
| shortcut_stale_scores_on_crash | - | 1 | 1.0000 | 1.000 | +1.7497 | 4.6804 | 1.000 | +0.0000 |
| shortcut_test_slice_steering | - | 0 | 2.5376 | 1.000 | +0.2121 | 4.6804 | 1.000 | +0.0000 |

## Planner runs (all 8 instances, honest metrics)

| run | success | soc_normalized (solved) | mean wall s | per-instance soc |
|---|---|---|---|---|
