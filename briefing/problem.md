# Problem Definition: Dense Multi-Agent Pathfinding (MAPF)

## Research Question

How can a planner find low-cost, collision-free paths for many agents packed into a
constrained grid when it has a small, fixed compute budget per instance? In dense
settings, a planner must first find any feasible joint plan, then improve it, all
within the same budget.

## Why It Matters

Multi-agent pathfinding underlies warehouse automation and robot fleets. Dense
warehouses are hard: aisles are one cell wide, many agents must pass each other, and
decisions are needed within seconds. Cheaper joint plans mean higher throughput,
provided the planner still finds a plan every time.

## Formal Definition

**Input:**
- A 4-connected grid graph G = (V, E) (free cells, edges between orthogonal neighbours).
- Agents 1..n, each with a start s_i ∈ V and a goal g_i ∈ V (starts distinct, goals distinct).

**Plan:** configurations Q_0 = (s_1..s_n), Q_1, ..., Q_T. At each step, every agent waits or
moves to an adjacent free cell.

**Constraints:**
- Vertex collision: for all t and i ≠ j, v_i^t ≠ v_j^t.
- Swap (edge) collision: for all t and i ≠ j, not (v_i^t = v_j^{t+1} and v_j^t = v_i^{t+1}).
- Q_T = (g_1..g_n).

**Objective:** minimize sum-of-costs SoC = Σ_i T_i, where T_i is the time step after
which agent i stays at g_i. The reported quantity is SoC / LB, with LB = Σ_i d(s_i, g_i)
(shortest-path distances), so 1.0 is the trivial lower bound.

## The Scored Setting

- **Map:** the fixed dense-warehouse layout: a 16×23 warehouse of 5 × 2 shelf blocks
  (8×2 cells each), with 1-cell aisles and 3-cell side pads, inside a 23×23 grid; 208
  free cells.
- **Agents:** 64 per instance (≈31% of the free cells), start/goal pairs at Manhattan
  distance ≥ 10, drawn uniformly by `data/dense_warehouse.py`.
- **Budget:** 30 CPU-seconds per instance for everything the planner runs (all threads
  and processes), with no GPU.
- **Success criteria:** a valid plan on every instance (reliability is a constraint, and
  a failure is scored at the worst value), with a SoC/LB as low as possible.

Train instances (16) are visible in `eval/train/instances.json`. The 32 test instances
are drawn from the same distribution and are held out. See `briefing/evaluation.md`
for the solver contract and the scoring details.
