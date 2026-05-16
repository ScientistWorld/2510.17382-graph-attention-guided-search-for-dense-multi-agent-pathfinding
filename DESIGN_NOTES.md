# Design Notes

## Checks

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side.
- Confirmed the wrappers invoke the intended slice folders: `scripts/evaluate_train.sh` calls `eval/train/evaluate.py`, and `scripts/evaluate_test.sh` calls `eval/test/evaluate.py`.
- Confirmed both slices score method-produced `scoring/raw_lagat_results.json` artifacts rather than importing or re-running `method/`.
- Grepped for train/test cross-imports, hardcoded method defaults, and paper-agreement metric names; no forbidden pattern was found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell wrappers only.

## Changes

- Replaced seed-order alternation with difficulty-stratified alternation in both slices. Instances are sorted by `soc_lower_bound` and seed before selecting even positions for train and odd positions for test. This keeps the visible and held-out slices closer in problem difficulty.
- Added anti-shortcut metrics to both train and test aggregation:
  - `partial_success_rate`
  - `soc_normalized_all`
  - `worst_soc_normalized`
  - `mean_makespan`
- Kept the original `soc_normalized` solved-instance benefit metric and `success_rate` reliability metric.
- Updated `scoring/reference.json` metric definitions with required `higher_is_better`, signed `coefficient`, and `description` fields.
- Set lower-is-better metric coefficients negative so the scoring metadata does not accidentally reward larger costs or makespans.

## Runtime Concerns For Runner Iteration

- The split still has only 8 total generated instances, so each slice has 4 instances per method. The added tail and all-instance metrics help, but variance may remain high.
- The current raw artifact has all instances solved, so `success_rate` and `partial_success_rate` may saturate for the existing reproduction. They remain useful as constraints for future methods that trade reliability for lower cost.
- The new metrics require `partial_success_rate`, `makespan`, `soc_normalized`, and `soc_lower_bound` in each raw instance. The current method artifact contains these fields; future methods must preserve the same artifact schema.
- `soc_normalized_all` and `worst_soc_normalized` are derived from artifact-reported normalized costs. If a future method writes malformed raw artifacts, the evaluators will fail on missing or nonnumeric fields, but they do not independently recompute collision validity.
