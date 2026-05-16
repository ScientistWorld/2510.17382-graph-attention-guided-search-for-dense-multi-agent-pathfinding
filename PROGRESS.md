# Progress Report

## What Works

- Paper analyzed: the core claim is LaGAT search with MAGAT+ guidance and deadlock detection improves dense MAPF solution quality over LaCAM3.
- The official LaGAT repository is vendored under `method/lagat_repo/`.
- The active reproduction path now runs the full hybrid LaGAT C++/Torch solver via `method/run_lagat_experiment.py`, not only standalone MAGAT+.
- `scripts/evaluate.sh` is method-agnostic: it reads `scoring/raw_lagat_results.json` and writes `scoring/scores.json` without importing `method/`.
- `validate.py --compare` passes on a dummy LaGAT artifact, confirming the score schema and separation rules.

## Results Achieved

- Previous recorded scores were from a failed standalone MAGAT+ run and do not support the paper's core claim.
- A new compute job is prepared to run `LaGAT` versus `LaCAM3` on the same compact dense warehouse instances.
- The first full-method submission did not reach the planner: setup imported a broken PyTorch install from an incompatible container/Python stack. The container has been adjusted to a Python 3.11 base so the CUDA 12.1 PyTorch wheel can install cleanly.
- The next submission reached LaGAT's C++ build, but Torch's CUDA CMake configuration required a CUDA toolkit path not available in the runtime container. The environment now installs the CPU PyTorch wheel so the official C++ solver can build without CUDA-toolkit headers; this preserves the search algorithm and quality metrics while avoiding a speed-only dependency.
- Job `59963639-f3b` confirmed CPU PyTorch installs and Torch is discovered by CMake. CMake still exits nonzero after generating Makefiles because the PyTorch wheel emits unresolved imported-target generator expressions during validation. The wrapper now continues only when a usable Makefile exists, then lets `make` be the deciding build step.
- Job `10f7a5de-692` compiled `liblagat.so` and ran LaGAT on all 4 dense warehouse instances, so the paper method now executes. The job failed only when the LaCAM3 baseline attempted to configure CMake with missing hardcoded `/usr/bin/gcc-11` and `/usr/bin/g++-11` paths.

## Current Job Plan

- Run 4 dense warehouse instances with 48 agents, 10 second planner limit, and 512 step horizon.
- Score `soc_normalized` and `success_rate` for `LaGAT` and `LaCAM3`.
- Validate `scoring/scores.json` against `scoring/reference.json`.
- Smoke-test the rebuilt container first; this remains a `method_runs` submission until real scores are produced.
- Rebuild LaGAT from a clean CMake directory on each missing-library import to avoid stale failed configuration caches.
- Retry the same compact experiment with the tolerant CMake wrapper; if `make` fails, inspect the compiler/linker error directly.
- Build LaCAM3 with the container default compiler and retry the comparison. The run now writes raw results after each method so successful LaGAT runs are preserved even if a later baseline fails.

## Deviations from Paper

- The current core job uses 48 agents and 4 instances instead of the paper's 128 agents and 32 instances to smoke-test the full method within budget.
- The time limit is 10 seconds instead of 30 seconds for the next full-method run.
- The provided finetuned dense-warehouse TorchScript checkpoint is used instead of retraining MAGAT+ for 52 epochs.

## Remaining

- Inspect job results after completion.
- If the full method runs and LaGAT improves normalized SoC while preserving success, update `MILESTONES.md` to `core_claim`.
- If the job fails, fix container/C++/Torch integration and resubmit.
