# Research Direction

## Research Problem
This paper demonstrates that neural graph attention policies can be integrated into classical search algorithms (LaCAM) to achieve better solution quality than pure search-based methods in dense multi-agent pathfinding scenarios. The core question is: how can we leverage learned coordination patterns to improve planning quality?

## Core Contribution
The paper's novelty is the combination of:
1. MAGAT+ — a graph attention network that learns coordination from expert trajectories
2. LaCAM search — which explores configuration space systematically
3. Deadlock detection — to handle imperfect neural guidance

The scientist should work on improving this integration. Key aspects:
- Better neural policies for coordination
- Better integration strategies between neural guidance and search
- Better mechanisms for handling failures

## Approach Scope
The scientist may:
- Improve the MAGAT+ training pipeline (loss, curriculum, data augmentation)
- Modify the GNN architecture within the GAT family (attention mechanisms, message passing)
- Improve the collision shielding strategy
- Improve the search integration (different guidance mechanisms, constraint handling)
- Add new components to handle specific failure modes

The scientist may NOT:
- Replace the graph attention architecture with a fundamentally different approach (e.g., pure Transformer, LSTM)
- Use external pre-trained models not trained on MAPF data
- Bypass the search integration (pure neural policy is the baseline)

## Out of Bounds
- Replacing MAGAT+ with a large language model or visual transformer
- Using a pre-trained policy from a different domain
- Swapping LaCAM search for a fundamentally different planner (A*, CBS)
- Ensemble methods combining fundamentally different paradigms
