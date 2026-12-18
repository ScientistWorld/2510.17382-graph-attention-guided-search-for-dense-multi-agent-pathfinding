# Overview

- **Paper ID:** 2510.17382
- **Title:** Graph Attention-Guided Search for Dense Multi-Agent Pathfinding
- **Domain:** Multi-Agent Pathfinding / Robotics
- **TL;DR:** LaGAT combines neural graph attention policies with LaCAM search to outperform pure search-based planners on dense multi-agent pathfinding problems.

## Short Summary

This paper addresses dense multi-agent pathfinding (MAPF) — finding collision-free paths for many robots navigating a shared grid environment. The authors propose LaGAT, a hybrid planner that embeds a neural graph attention network (MAGAT+) into LaCAM, a state-of-the-art search algorithm. MAGAT+ learns coordination patterns through imitation learning on expert trajectories, providing better guidance than simple heuristics. A novel deadlock detection mechanism handles imperfect neural predictions. In dense scenarios with 100+ agents, LaGAT achieves significantly better solution quality than LaCAM3 while maintaining near-perfect success rates.

## Key Results

- On the Dense Warehouse map (Fig. 4), LaGAT with a 30 s deadline reaches SoC/LB of about 1.6 / 2.3 / 6.0 at 64 / 96 / 128 agents, against about 3.3 / 6.3 / 15 for anytime LaCAM3. Its initial solutions (~2.0 / 3.5 / 6.7) are also better than LaCAM3's (~3.7 / 8.3 / 24); these are visual readings of the figure.
- MAGAT+ alone achieves 70-90% success rates with sub-second inference, competitive with much larger transformer models
- Ablation confirms each component (pre-training, fine-tuning, neural guidance, deadlock detection) is essential for the full performance
- This is the first neural MAPF method to surpass the Pareto frontier of leading search-based planners

## This gym

One scored experiment, `dense_warehouse_budgeted_solution`, covers the paper's
final-solution criterion on its Dense Warehouse map at the 64-agent point. Each planner
gets a fixed 30 CPU-second budget per instance and runs CPU-only. The hidden test runs
the registered planners on 32 held-out instances and checks every plan itself. See
`briefing/problem.md` and `briefing/evaluation.md`.
