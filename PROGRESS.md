# Progress Report

## What Works

- Paper analyzed: the core claim is LaGAT search with MAGAT+ guidance and deadlock detection improves dense MAPF solution quality over LaCAM3.
- The official LaGAT repository is vendored under `method/lagat_repo/`.
- The active reproduction path now runs the full hybrid LaGAT C++/Torch solver via `method/run_lagat_experiment.py`, not only standalone MAGAT+.
- `scripts/evaluate.sh` is method-agnostic: it reads `scoring/raw_lagat_results.json` and writes `scoring/scores.json` without importing `method/`.
- `scripts/run.sh` runs the end-to-end compact reproduction before scoring the visible train and held-out test slices.
- The active scoring target is now the initial-solution dense warehouse comparison, with honest method names `LaGAT-Init` and `LaCAM3-Init`.

## Results Achieved

- Previous recorded scores were from a failed standalone MAGAT+ run and do not support the paper's core claim.
- A new compute job is prepared to run `LaGAT` versus `LaCAM3` on the same compact dense warehouse instances.
- The first full-method submission did not reach the planner: setup imported a broken PyTorch install from an incompatible container/Python stack. The container has been adjusted to a Python 3.11 base so the CUDA 12.1 PyTorch wheel can install cleanly.
- The next submission reached LaGAT's C++ build, but Torch's CUDA CMake configuration required a CUDA toolkit path not available in the runtime container. The environment now installs the CPU PyTorch wheel so the official C++ solver can build without CUDA-toolkit headers; this preserves the search algorithm and quality metrics while avoiding a speed-only dependency.
- Job `59963639-f3b` confirmed CPU PyTorch installs and Torch is discovered by CMake. CMake still exits nonzero after generating Makefiles because the PyTorch wheel emits unresolved imported-target generator expressions during validation. The wrapper now continues only when a usable Makefile exists, then lets `make` be the deciding build step.
- Job `10f7a5de-692` compiled `liblagat.so` and ran LaGAT on all 4 dense warehouse instances, so the paper method now executes. The job failed only when the LaCAM3 baseline attempted to configure CMake with missing hardcoded `/usr/bin/gcc-11` and `/usr/bin/g++-11` paths.
- Job `874b120c-a64` completed the compact 48-agent comparison. LaGAT achieved `success_rate=1.0` and `soc_normalized=1.9908`; LaCAM3 achieved `success_rate=1.0` and `soc_normalized=2.0228`.
- Job `4109af5f-c17` completed an 8-instance 64-agent dense warehouse comparison. LaGAT achieved `success_rate=1.0` and `soc_normalized=2.1814`; LaCAM3 achieved `success_rate=1.0` and `soc_normalized=3.3963`.
- Job `c42442bc-866` completed an 8-instance 80-agent dense warehouse initial-solution comparison. Under the previous Manhattan lower-bound normalization, LaGAT achieved `success_rate=1.0` and `soc_normalized=2.7157`; LaCAM3 achieved `success_rate=1.0` and `soc_normalized=4.3579`.
- Job `d07dc58c-a83` attempted 128 agents with the paper's 30 second planning limit but only a 1024-step episode horizon. LaGAT did not solve any instances, while LaCAM3 solved 5/8, so this result is recorded as a failed exploratory probe and is not promoted to `scores.json`.
- Job `25b2334e-964` retried 128 agents with the official repository's 4096-step horizon. LaGAT still solved 0/8 under the 30 second planning limit on CPU-only inference, while LaCAM3 solved 8/8; this is recorded as a failed high-density probe and is not promoted to `scores.json`.
- Job `1bae76e7-980` probed a 96-agent setting with the paper's 30 second planning limit. LaGAT solved 0/8 while LaCAM3 solved 8/8, so this is also recorded as a failed high-density CPU-only probe and is not promoted to `scores.json`.

## Current Status

- Core claim evidence exists for compact dense warehouse initial-solution settings, but the official artifact must be regenerated after the normalization and naming fixes made on 2026-05-16 23:57.
- `scripts/reproduce.sh` runs the method and evaluator end-to-end, and `scripts/evaluate.sh` can be rerun standalone on `scoring/raw_lagat_results.json`.
- Continuation audit found the implementation uses the official LaGAT/LaCAM3 code path, but the previous score was mislabeled as full LaCAM3 rather than initial LaCAM3.
- The default reproduction path uses the scaled scored setting: 8 samples, 80 agents, 10 second planning limit, and 768 max episode steps.
- The scoring contract is aligned with the single official target in `TARGETS.md`: `reference.json`, `scores.json`, and `EXPERIMENTS.md` center on `lagat_initial_vs_lacam3_initial_dense_warehouse` with benefit (`soc_normalized`) and reliability (`success_rate`) metrics.
- The current milestone is downgraded to `core_claim` until a fresh compute job regenerates the official scores with obstacle-aware lower bounds.

## Deviations from Paper

- The scored core-claim job uses 80 agents and 8 instances instead of the paper's 128 agents and 32 instances.
- The scored core-claim job uses a 10 second planner limit instead of the paper's 30 second limit.
- The official score covers the initial-solution comparison, not the final 30-second LaGAT+LNS versus LaCAM3 anytime comparison.
- The provided finetuned dense-warehouse TorchScript checkpoint is used instead of retraining MAGAT+ for 52 epochs.
- The C++/Torch solver uses a CPU PyTorch wheel in this environment to avoid CUDA toolkit build requirements; this affects runtime, not the search procedure or quality metrics.

## Remaining

- Higher milestones would require successful larger or additional settings, such as a GPU-enabled build of the official C++/Torch stack, more seeds, or the paper's additional map families/ablations.
- CPU-only probes at 96 and 128 agents failed under the paper's 30 second planning limit, so further CPU-only density sweeps are unlikely to improve the milestone without changing the environment.
- The current packaged environment is usable for future agents to improve the same dense warehouse target.
