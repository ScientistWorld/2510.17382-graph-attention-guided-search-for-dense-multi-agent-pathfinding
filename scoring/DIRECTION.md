# Research Direction

## Research Problem

Improve dense multi-agent pathfinding on a fixed warehouse grid: within a fixed
CPU-time budget per instance, return collision-free joint plans whose sum-of-costs is
as close as possible to the shortest-path lower bound, without ever failing an
instance.

## Allowed Direction

Any planner that respects the solver contract and the budget. Examples:
- better initial search;
- better guidance or learned policies;
- better conflict handling;
- better refinement of a feasible plan;
- better use of the budget between finding and improving a plan;
- more efficient implementations.

Learned components may be trained offline on instances you generate yourself
(`data/dense_warehouse.py`) or on the train slice. Training compute is not part of the
per-instance budget, but inference is.

## Out of Scope

- Changing the map, instances, agent count, budget, horizon or plan checks of the
  existing experiment.
- Relaxing collision constraints, or reporting results instead of plans.
- Using the held-out test instances or the frozen baseline rows. Solving instances
  inside `prepare`, or reusing solutions across runs.
- GPUs, paid APIs or remote services at evaluation time.

## Extension Guidance

New settings (other maps, agent counts or budgets) belong under new experiment names.
Each must have both a path-quality metric and a reliability metric, and its evaluator
must check the plans itself.
