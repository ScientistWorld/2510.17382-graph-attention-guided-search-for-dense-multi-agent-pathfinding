# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-13] - Attempting method_runs
- Paper 2510.17382: LaGAT (Graph Attention-Guided Search for Dense Multi-Agent Pathfinding)
- Implementing MAGAT+ graph attention policy + CS-PIBT collision shielding
- Evaluating on POGEMA: 32 warehouse instances × 128 agents, 512 step limit
- Core claim: MAGAT+ achieves ~87% success rate vs PIBT's ~45% on dense maps
- Build issues resolved: overlay shadowing → use container_pkgs in overlay writable layer
- Minimal container: Debian slim + Python 3.12 from python.org (bypasses apt cache)

## Stop Justification
- Completed at milestone `method_runs`.
