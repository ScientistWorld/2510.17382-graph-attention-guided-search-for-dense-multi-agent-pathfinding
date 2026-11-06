# Graph Attention-Guided Search for Dense Multi-Agent Pathfinding

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.17382"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.17382-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.17382](https://arxiv.org/abs/2510.17382) |
|:---|:---|
| **Domain** | Multi-Agent Pathfinding / Robotics |
| **TL;DR** | LaGAT combines neural graph attention policies with LaCAM search to outperform pure search-based planners on dense multi-agent pathfinding problems. |

## Summary

This paper addresses dense multi-agent pathfinding (MAPF) — finding collision-free paths for many robots navigating a shared grid environment. The authors propose LaGAT, a hybrid planner that embeds a neural graph attention network (MAGAT+) into LaCAM, a state-of-the-art search algorithm. MAGAT+ learns coordination patterns through imitation learning on expert trajectories, providing better guidance than simple heuristics. A novel deadlock detection mechanism handles imperfect neural predictions. In dense scenarios with 100+ agents, LaGAT achieves significantly better solution quality than LaCAM3 while maintaining near-perfect success rates.

## Problem

How to find high-quality collision-free paths for multiple agents on a grid map, where agents must navigate from their start positions to goal positions without colliding with each other? The challenge is especially acute in dense scenarios with many agents in constrained spaces.

## The paper's method

LaGAT combines a neural graph attention policy (MAGAT+) with LaCAM search to outperform pure search-based planners in dense MAPF scenarios. The key insight is that neural policies can provide better long-horizon coordination guidance than simple heuristics, but need safeguards (deadlock detection) to handle imperfect predictions.

## Key results of the paper

- On dense warehouse/maze/room maps with 128 agents, LaGAT achieves normalized SoC of ~1.5-2.0 vs ~2.2-2.5 for LaCAM3 — a 25-40% improvement in solution quality
- MAGAT+ alone achieves 70-90% success rates with sub-second inference, competitive with much larger transformer models
- Ablation confirms each component (pre-training, fine-tuning, neural guidance, deadlock detection) is essential for the full performance
- This is the first neural MAPF method to surpass the Pareto frontier of leading search-based planners

## Run it

```bash
pip install sciworld
sw research 2510.17382 --mode innovate --agent claude-code
sw evaluate 2510.17382
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

