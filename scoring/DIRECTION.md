# Research Direction

## Research Problem

Improve dense multi-agent pathfinding on grid maps: find collision-free paths for many agents in constrained layouts while keeping the total path cost low and the solve rate high.

## Allowed Direction

Future agents should work within the MAPF planning problem and compete on the fixed dense-warehouse evaluation contract. Valid improvements include better path selection, better conflict handling, better use of instance structure, improved learning-based guidance, better search prioritization, or other planner changes that preserve the same input/output task and constraints.

## Out of Scope

- Changing the map generator, seed set, agent count, timeout, or episode horizon for the existing experiment name.
- Relaxing vertex or edge collision constraints.
- Reporting only easy instances or dropping failures.
- Optimizing wall-clock speed as a scored metric.
- Using paid APIs or external services at evaluation time.
- Hardcoding actions, paths, seeds, scores, or paper-reported values.

## Extension Guidance

New experiments may be added for additional map families, agent counts, or ablations, but they should use new experiment names and must include both a path-quality metric and a reliability constraint metric.
