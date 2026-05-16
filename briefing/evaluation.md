# Evaluation

## Goal

Evaluate planners for dense grid-based multi-agent pathfinding by measuring whether they solve the same instances reliably and how efficient their resulting paths are.

## Scored Metrics

### Normalized Sum-of-Costs

- Definition: `sum_of_costs / sum_i shortest_path_distance(start_i, goal_i)`.
- Direction: lower is better.
- Interpretation: values closer to 1 mean the joint plan is closer to the trivial shortest-path lower bound.
- Aggregation: the main score averages this value over solved instances. Companion metrics may also average over all instances so failures cannot be hidden.

### Success Rate

- Definition: fraction of instances where every agent reaches its assigned goal within the planning budget and episode horizon.
- Direction: higher is better.
- Interpretation: this is the reliability constraint. A lower path cost is not meaningful if the planner fails on hard cases.

### Companion Reliability Metrics

- `partial_success_rate`: mean fraction of agents that reach their goals.
- `soc_normalized_all`: normalized sum-of-costs averaged across every selected instance.
- `worst_soc_normalized`: worst normalized sum-of-costs in the selected slice.
- `mean_makespan`: mean final arrival timestep, used as a path-quality companion metric rather than a wall-clock speed score.

## Current Scored Protocol

The official scored experiment is `lagat_vs_lacam3_dense_warehouse`.

- Map family: dense warehouse-style grid maps.
- Samples: 8 generated instances.
- Agents: 80.
- Dataset seed: 42.
- Planning limit: 10 seconds per instance.
- Episode horizon: 768 steps.
- Output artifact: `scoring/raw_lagat_results.json`.
- Evaluator output: `scoring/scores.json`.

The paper-scale comparison uses larger dense settings, including 128-agent warehouse maps with a 30 second planning limit. This workspace keeps the same task and metrics but uses the scaled setting above because higher-density CPU-only probes did not reproduce the effect.

## Reusable Evaluation Contract

Any planner can be evaluated if it writes a raw artifact with:

- top-level `methods` object;
- one entry per method identifier;
- per-method `instances` list;
- per-instance numeric fields for `success`, `sum_of_costs`, `soc_lower_bound`, `soc_normalized`, `partial_success_rate`, and `makespan`;
- per-method summary fields for `success_rate` and `soc_normalized`.

`scripts/evaluate.sh` reads that artifact and does not import planner implementation code.
