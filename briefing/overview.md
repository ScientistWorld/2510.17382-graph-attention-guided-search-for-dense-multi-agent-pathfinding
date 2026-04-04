# Overview

- **Paper ID:** 2510.17382
- **Title:** Graph Attention-Guided Search for Dense Multi-Agent Pathfinding
- **Domain:** Multi-Agent Pathfinding / Robotics
- **TL;DR:** LaGAT combines neural graph attention policies with LaCAM search to outperform pure search-based planners on dense multi-agent pathfinding problems.

## Short Summary

This paper addresses dense multi-agent pathfinding (MAPF) — finding collision-free paths for many robots navigating a shared grid environment. The authors propose LaGAT, a hybrid planner that embeds a neural graph attention network (MAGAT+) into LaCAM, a state-of-the-art search algorithm. MAGAT+ learns coordination patterns through imitation learning on expert trajectories, providing better guidance than simple heuristics. A novel deadlock detection mechanism handles imperfect neural predictions. In dense scenarios with 100+ agents, LaGAT achieves significantly better solution quality than LaCAM3 while maintaining near-perfect success rates.

## Key Results

- On dense warehouse/maze/room maps with 128 agents, LaGAT achieves normalized SoC of ~1.5-2.0 vs ~2.2-2.5 for LaCAM3 — a 25-40% improvement in solution quality
- MAGAT+ alone achieves 70-90% success rates with sub-second inference, competitive with much larger transformer models
- Ablation confirms each component (pre-training, fine-tuning, neural guidance, deadlock detection) is essential for the full performance
- This is the first neural MAPF method to surpass the Pareto frontier of leading search-based planners
