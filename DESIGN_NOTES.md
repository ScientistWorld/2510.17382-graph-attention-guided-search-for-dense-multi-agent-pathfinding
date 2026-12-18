# Design Notes

- **Budget in CPU time, not wall time.** On the shared nodes, wall time for 27 CPU-s ranged from 27 to 97 s. Planner
  deadlines (gym patch `--cpu_clock` / `--cpu-clock`) and the evaluator's limit both use CPU time of the solver's
  process tree, so scores do not depend on machine load.
- **Whole-tree accounting.** The solver runs in its own session with RLIMIT_CPU. The evaluator is a child
  subreaper, and leftover descendants are killed and reaped, so RUSAGE_CHILDREN covers threads, children and
  orphans. An instance is voided above budget + 1 s.
- **Worst value for failures, inside the mean.** 1024 × N / LB per failed instance. Dropping or failing hard
  instances never helps, and a method that fails the task cannot outrank one that solves it.
- **Frozen baselines.** lacam3's rows are computed once (`scripts/baseline.sh`), stored with a fingerprint of
  the instance set and budget, and re-aggregated. Their names are reserved.
- **Agent count chosen by a rule fixed in advance on train** (`scripts/hardening/choose.py`): 64, the paper's point.
- **`prepare` CPU allowance** (360 s in total; a fresh build uses 124 s). Building is allowed; solving the instances ahead of time is not.
- **Slices:** train 16 and test 32 instances from the same generator and distribution, with different master seeds.
