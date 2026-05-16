# Evaluation Targets

## lagat_vs_lacam3_dense_warehouse

Primary target: reduce normalized sum-of-costs on dense warehouse MAPF instances.

- Metric: `soc_normalized = SoC / sum_i shortest_path_distance(s_i, g_i)`.
- Direction: lower is better.
- Methods compared: `LaGAT` and `LaCAM3`.
- Paper claim: LaGAT should produce lower normalized SoC than LaCAM3 in dense warehouse settings.

Constraint target: maintain solve reliability.

- Metric: `success_rate`.
- Direction: higher is better.
- Requirement: any improvement should preserve high success rate under the same timeout, agent count, map generator, and max episode steps.
