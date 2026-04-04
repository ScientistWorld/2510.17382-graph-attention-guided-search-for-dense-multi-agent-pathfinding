# Progress

## What Works

- Paper analyzed and key components identified
- LaGAT repository cloned into method/lagat_repo
- Pretrained MAGAT+ checkpoints available (195.pt pretrained, 51.pt finetuned)
- Grid config generator from LaGAT repo
- POGEMA 1.3.0 for grid-based MAPF environment
- Evaluation pipeline written (scripts/evaluate.sh)

## Results

(Results will be added after first evaluation run)

## Remaining

- Run first GPU job to install dependencies and verify evaluation pipeline
- Demonstrate MAGAT+ standalone achieves competitive success rates on dense maps
- Compare with PIBT baseline
- Implement LaCAM search with neural guidance
- Run full comparison with LaCAM3

## Issues

- Complex dependency chain (PyTorch, PyTorch Geometric, POGEMA, etc.)
- Need to verify LaGAT evaluation code imports correctly
- C++ compilation for LaCAM may have issues

## Deviations from Paper

- **Dataset**: Using POGEMA's grid environment instead of generating custom maps from scratch
- **Scale**: Evaluating on 32 instances per setting instead of 3000+ (for faster iteration)
- **Training**: Using pretrained checkpoint directly instead of training from scratch (200 epochs would take 100+ hours)
- **LaCAM integration**: Full LaGAT (neural-guided LaCAM) not yet implemented — evaluating standalone MAGAT+ first
