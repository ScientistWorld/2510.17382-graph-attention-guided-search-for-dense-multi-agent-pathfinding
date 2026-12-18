# Progress Report

## Current state (hardening iteration, 2026-12-18)

- **Scored experiment:** `dense_warehouse_budgeted_solution`. It uses the paper's fixed Dense Warehouse map, 64
  agents, start/goal pairs at Manhattan distance ≥ 10, and 30 CPU-seconds per instance for the solver's whole
  process tree, on CPU only. Metrics are `soc_normalized` (SoC / Σ shortest-path distance; failures at the worst
  value) and `success_rate`.
- **Evaluators:** `eval/train/evaluate.py` (16 visible instances) and `eval/test/evaluate.py` (32 held-out
  instances, the hidden test). Both run every entry of `method/solvers.json` and check the plans. They
  re-aggregate the frozen lacam3 baseline rows stored in `eval/{train,test}/baselines.json`.
- **Paper's method:** `LaGAT`, the vendored official C++ planner (`method/lagat_repo/lagat`). It uses the released
  fine-tuned MAGAT+ checkpoint, deadlock detection and sequential LNS refinement until the budget is used up
  (`method/solvers/lagat.sh`).
- **Results (test):**

  | method | soc_normalized | success |
  |---|---|---|
  | LaGAT + LNS | 1.3915 | 1.0 |
  | anytime lacam3 | 1.4733 | 1.0 |
  | LaGAT-Init | 2.400 | 1.0 |
  | LaCAM3-Init | 3.396 | 1.0 |

  Train: LaGAT 1.3539, anytime lacam3 1.4785. See HARDENING.md for variants, ablations, seeds and shortcuts.
- **Reproduce:** `bash scripts/reproduce.sh`. It freezes the baselines, scores train, then scores test; the
  planners are built by the evaluators' `prepare` step. `scripts/run.sh` runs it in a job.

## Deviations from the paper

- 64 agents (the paper's smallest Dense Warehouse point) rather than also 96/128. With CPU-only inference, the
  initial search runs into the 30 s budget at 80+ agents (HARDENING.md, "Scale").
- Inference uses CPU libtorch with one thread instead of a GPU. The budget is CPU time.
- Fewer instances than the paper: 16 train and 32 test.
- No training: the released fine-tuned checkpoint (epoch 51) is used.
- Sequential LNS (one refiner) instead of the default 4 parallel refiners. Under a CPU-time budget, parallel
  refiners only split the same compute.

## History

Earlier iterations scored LaGAT-Init vs LaCAM3-Init initial solutions at 80 agents, with a 10 s wall limit and a
Manhattan lower bound, from method-written artifacts. REDTEAM.md showed that this test measured nothing the
method did not report itself. The hardening iteration replaced it (HARDENING.md, MILESTONES.md).
