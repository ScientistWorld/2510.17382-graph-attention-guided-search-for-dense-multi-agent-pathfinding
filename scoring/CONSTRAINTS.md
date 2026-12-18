# Scientist Constraints

## Fixed Evaluation

- The map, the instances (`eval/train/instances.json`, and the held-out test set), the
  64-agent count, the 30 CPU-second budget per instance, the 1024-step horizon and the
  plan checks are fixed by `eval/`. Do not change them for the existing experiment name.
- The budget covers every CPU-second of the solver's process tree (threads, child
  processes, orphaned descendants). No GPU is available to the solver. Work done in
  `prepare` is limited to 360 CPU-seconds in total; `prepare` is for building, not for
  solving instances.
- Both `soc_normalized` and `success_rate` are scored. A failed instance enters
  `soc_normalized` at its worst value, so do not trade reliability for cost.
- Wall-clock time is not a scored metric and does not limit the solver (except a
  600 s hang backstop).

## Task Constraints

Solve the same MAPF task: every agent from its start to its goal, with no vertex or
swap collisions and wait or 4-connected moves only. Improvements must not come from:
- reading the held-out test instances or the frozen baseline rows;
- caching solutions across runs;
- exceeding the budget in any form (extra processes, work in `prepare`, GPUs or
  remote services);
- registering under the reserved baseline names (`LaCAM3`, `LaCAM3-Init`).

## Output Contract

Register the planner in `method/solvers.json` (see `briefing/evaluation.md`). It must
write the plan in lacam format (`solution=` followed by `t:(x,y),...` lines, every
agent in scenario order) to the given output path. The evaluators in `eval/` never
import `method/`.
