# Progress Report

## What Works

- Paper analyzed and key components identified
- LaGAT repository cloned into method/lagat_repo
- Pretrained MAGAT+ checkpoints available (195.pt pretrained, 51.pt finetuned)
- Grid config generator from LaGAT repo for POGEMA-based MAPF environment
- Evaluation pipeline written (scripts/evaluate.sh)
- reference.json validated - passes all checks
- Environment setup (container.def + setup.sh) for PyTorch 2.1 + CUDA 12.1

## Results

(Results will be added after GPU job completes)

## Remaining

- Run GPU job to test MAGAT+ evaluation pipeline
- Demonstrate MAGAT+ with CS-PIBT achieves competitive success rates on dense maps
- Compare with PIBT baseline
- If time permits: Implement full LaGAT (neural-guided LaCAM search)

## Issues

- Previous GPU job may have failed due to package version issues
- PyTorch Geometric compatibility with PyTorch 2.11
- The eval/evaluate_magat.py has bugs (uses non-test args with testing=True)
- Full LaGAT requires C++ compilation of the LaCAM model

## Deviations from Paper

- **Dataset**: Using POGEMA's grid environment instead of generating custom maps from scratch (but same warehouse map parameters)
- **Scale**: Evaluating on 32 instances per setting instead of 3000+ (for faster iteration)
- **Training**: Using pretrained checkpoint directly instead of training from scratch (200 epochs would take 100+ hours)
- **LaCAM integration**: Full LaGAT (neural-guided LaCAM) not yet implemented — evaluating standalone MAGAT+ first, which is the core neural component
