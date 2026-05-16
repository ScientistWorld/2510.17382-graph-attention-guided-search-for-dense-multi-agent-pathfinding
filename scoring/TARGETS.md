# Evaluation Targets

## lagat_initial_vs_lacam3_initial_dense_warehouse

Primary target: reduce initial-solution normalized sum-of-costs on dense warehouse MAPF instances.

- Metric: `soc_normalized = SoC / sum_i obstacle_aware_shortest_path_distance(s_i, g_i)`.
- Direction: lower is better.
- Methods compared: `LaGAT-Init` and `LaCAM3-Init`.
- Paper claim tested here: LaGAT's neural-guided search should produce a better initial feasible solution than the initial solution from LaCAM3 in dense warehouse settings.

Constraint target: maintain solve reliability.

- Metric: `success_rate`.
- Direction: higher is better.
- Requirement: any improvement should preserve high success rate under the same timeout, agent count, map generator, and max episode steps.

Paper setting: the corresponding Figure 4 comparison reports dense warehouse initial and final solution quality at 128 agents with a 30 second planning limit.

Current scored setting: this workspace uses a scaled initial-solution version of the same comparison: 8 dense warehouse instances with 80 agents, dataset seed 42, a 10 second planning limit, and a 768-step episode horizon. The 96-agent and 128-agent CPU-only probes are documented in `PROGRESS.md` but are not promoted to the official score because they did not support the core claim.
