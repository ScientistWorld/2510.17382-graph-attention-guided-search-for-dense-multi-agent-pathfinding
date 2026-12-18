# Evaluation

## What is scored

One experiment, `dense_warehouse_budgeted_solution`: the best collision-free plan a
planner returns for a dense-warehouse MAPF instance within a fixed compute budget.

- **Map:** one fixed 23×23 grid whose usable part is a 16×23 warehouse (5 rows × 2
  columns of 8×2 shelf blocks, 1-cell aisles, 3-cell side pads; the 7 rows below it are
  blocked). 208 free cells, 4-connected.
- **Agents:** 64 per instance (≈31% of the free cells). Starts are distinct, goals
  are distinct, and each start/goal pair is at Manhattan distance ≥ 10 in the same
  connected component. `data/dense_warehouse.py` is the public generator of this
  distribution.
- **Budget:** 30 CPU-seconds per instance for the solver's whole process tree (all
  threads and child processes together). CPU only: CUDA devices are hidden from the
  solver.
- **Slices:** the train slice is the 16 instances in `eval/train/instances.json`
  (`scripts/evaluate_train.sh`). The hidden test runs the same protocol on 32 other
  instances that only the test evaluator holds (`scripts/evaluate_test.sh`, no
  arguments).

## Metrics

Both are computed by the evaluator from the plan the solver writes. Nothing the
solver reports about itself is read.

- `soc_normalized` (lower is better, coefficient 1.0): sum-of-costs / Σ_i d(s_i, g_i),
  where d is the shortest-path distance on the grid (the usual lower bound, LB). An
  agent's cost is the time step after which it stays at its goal for the rest of the
  plan. The score is the mean over **all** instances. An instance without a valid plan
  within the budget counts with its worst value, horizon (1024) × agents / LB (about
  50–60 here), so one failure costs far more than any quality gain can recover.
- `success_rate` (higher is better, coefficient 0.5): the fraction of instances
  with a valid plan within the budget. A valid plan starts at the starts, uses only
  wait or 4-connected moves on free cells, has no vertex collisions and no swap
  (edge) collisions, ends with every agent at its goal, and has makespan ≤ 1024.

The stored scores in `scoring/scores_train.json` and `scoring/scores_test.json` hold
the reference planner and the frozen baselines (below). `scoring/details_train.json`
has the per-instance rows of the train slice, useful for paired comparisons.

## Solver contract

The evaluators score every entry of the solver registry `method/solvers.json`:

```json
{
  "MyPlanner": {
    "prepare": ["bash", "method/my_build.sh"],
    "command": ["python3", "method/my_planner.py", "{map}", "{scen}", "{num_agents}",
                "{output}", "{cpu_budget}"],
    "env": {"OPTIONAL_VAR": "value"}
  }
}
```

- `command` runs once per instance from the workspace root. The placeholders are
  replaced with a MovingAI `.map` file, a MovingAI `.scen` file (`x` = column, `y` =
  row; agent i is scenario line i), the agent count, the output path and the budget
  in CPU-seconds.
- The output file must contain a line `solution=` followed by one line per time step,
  `t:(x,y),(x,y),...`, with every agent in scenario order (the lacam output format).
  Only the last `solution=` block is read.
- The budget is enforced with a hard CPU-time limit on the solver. Its whole process
  tree's CPU time is accounted after the run (children, threads and orphaned
  descendants are killed, reaped and counted). An instance whose tree used more than
  the budget plus 1 s is a failure, even if a plan was written. Wall time is not
  limited, except for a hang backstop of 600 s.
- `prepare` (optional) runs once per entry before its instances. For example, it can
  compile the planner; it must not need internet. All `prepare` steps of a registry
  run together get at most 360 CPU-seconds (building the shipped planners from
  scratch takes about 125). Exceeding it, or a non-zero exit, fails the entry.
- An entry without a valid command, a crash, a missing or invalid plan, or a missing
  registry scores the worst value. A planner named in `scoring/reference.json` as the
  proposed method but absent from the registry also scores the worst value.
- The names `LaCAM3` and `LaCAM3-Init` are reserved for the frozen baselines. Registry
  entries with those names are ignored.

## Frozen baselines

`eval/{train,test}/baselines.json` store per-instance rows of two lacam3 runs under the
same budget, made once by the maintainers (`scripts/baseline.sh`). The evaluators only
re-aggregate them. They are tied to the instance set and budget by a fingerprint.

- `LaCAM3`: anytime lacam3 (initial search plus its built-in refinement, until the
  budget is spent).
- `LaCAM3-Init`: lacam3's first solution only.

## Running

```bash
bash scripts/evaluate_train.sh            # train slice -> scoring/scores_train.json
bash scripts/evaluate_train.sh --limit 2  # quick check on 2 instances (not a score)
python3 eval/train/evaluate.py --registry my_registry.json --output /tmp/s.json --details /tmp/d.json
bash scripts/evaluate_test.sh             # hidden test (in the evaluation job)
```

Results depend on CPU time, not on machine load. Wall time per instance is about
30–90 s on a shared node.
