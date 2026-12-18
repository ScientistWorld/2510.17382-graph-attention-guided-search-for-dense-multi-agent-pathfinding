# Evaluation Targets

## dense_warehouse_budgeted_solution

The only scored experiment. Scored on the hidden test (32 instances) and reported on the
visible train slice (16 instances); `scoring/reference.json` holds weights and paper values.

**Benefit target: `soc_normalized`** (lower is better, coefficient 1.0)
- SoC / Σ_i shortest-path distance, averaged over all instances. Failures count at
  their worst value (1024 × agents / LB).
- Paper claim tested: with the same 30 s deadline, the paper's planner (LaGAT with
  refinement) returns cheaper final plans than anytime lacam3 on the Dense Warehouse
  map (Fig. 4, 64 agents: ~1.6 vs ~3.3).
- Gym reference (LaGAT + LNS, 30 CPU-s, CPU inference): test 1.3915, train 1.3539.
  Anytime lacam3 under the same budget: test 1.4733, train 1.4785. LaCAM3's first
  solution: test 3.3962. The reference's seed-to-seed sd is ≈ 0.006 on test.

**Constraint target: `success_rate`** (higher is better, coefficient 0.5)
- Fraction of instances with a valid collision-free plan within the CPU budget.
- Paper claim: near-100% success on dense warehouse at these agent counts. Reference: 1.0 on
  both slices. Baselines: 1.0.

**Fixed for both:** map, the 64-agent instances, 30 CPU-s per instance for the
solver's whole process tree, horizon 1024, and plan checking by the evaluator. The
hidden test runs the registered solvers itself; nothing a solver reports about itself
is scored.
