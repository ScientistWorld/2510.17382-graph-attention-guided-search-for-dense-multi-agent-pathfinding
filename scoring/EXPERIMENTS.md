# Experiment Overview

## dense_warehouse_budgeted_solution

This experiment asks whether a planner returns cheaper collision-free joint plans for
dense warehouse MAPF instances than a strong search baseline, with the same fixed
compute budget per instance. Every planner receives the same fixed map, the same
64-agent instances and the same CPU-time budget. The evaluator itself checks each plan
and computes its cost against the shortest-path lower bound.

- **Benefit:** `soc_normalized`, the mean SoC/LB over all instances (lower is better).
  It establishes how close to the lower bound a planner gets under the budget.
- **Constraint:** `success_rate`, the fraction of instances with a valid plan within
  the budget. A failed instance also enters `soc_normalized` at its worst value, so
  quality cannot be bought by dropping hard instances or exceeding the budget.

The baselines are anytime lacam3 (search plus refinement) and lacam3's first solution,
both under the same budget. The paper's corresponding comparison is the Dense
Warehouse panel of its Fig. 4, at the 64-agent point with a 30 s deadline.
