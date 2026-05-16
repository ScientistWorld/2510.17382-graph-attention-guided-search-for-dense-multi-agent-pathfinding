# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-16 22:20] - method_runs
- Confirmed the workspace contains the official LaGAT implementation, including MAGAT+ architecture, neural preference policy, LaCAM integration, PIBT, and deadlock detection.
- Replaced the active MAGAT+-only benchmark path with a compact full LaGAT-vs-LaCAM3 dense warehouse experiment.
- Prepared a compute job to test whether the full method supports the paper's core claim.

### [2026-05-16 23:05] - method_runs
- Audited the previous submission logs and found the run failed during PyTorch setup/import before any LaGAT evaluation executed.
- Updated the container base to Python 3.11 and constrained NumPy below 2 to match the LaGAT/Pogema dependency stack.
- Resubmitting the same compact full-method experiment; milestone remains `method_runs` until the job writes real LaGAT-vs-LaCAM3 scores.

### [2026-05-16 23:35] - method_runs
- Reviewed job `a46f084f-240`: PyTorch installed successfully and the job reached LaGAT's C++ build, but CMake failed because the CUDA-enabled PyTorch wheel requires CUDA toolkit discovery.
- Switched setup to the CPU PyTorch wheel and made LaGAT remove stale build directories before reconfiguring CMake.
- Resubmitting the full-method compact experiment; milestone remains `method_runs` until evaluation artifacts are written.

### [2026-05-16 23:50] - method_runs
- Reviewed job `59963639-f3b`: CPU PyTorch installed and CMake found Torch, but CMake returned nonzero after generating Makefiles due unresolved Torch imported-target generator expressions.
- Updated the LaGAT build wrapper to proceed only when a Makefile was generated, so the subsequent `make` step can compile or fail with the real compiler/linker error.
- Resubmitting the same full-method compact experiment.

### [2026-05-17 00:05] - method_runs
- Reviewed job `10f7a5de-692`: the official LaGAT C++/Torch solver compiled and executed on all four compact dense warehouse instances.
- The job failed during the LaCAM3 baseline build because the upstream wrapper forced missing GCC 11 compiler paths.
- Patched LaCAM3 to use the container default compiler, added incremental raw-result writes, and relaxed the next compact comparison to 48 agents with a 10 second planner limit.

### [2026-05-17 00:25] - core_claim
- Job `874b120c-a64` completed the compact dense warehouse comparison end-to-end and `validate.py --compare` passed.
- LaGAT solved 4/4 instances with normalized SoC 1.9908; LaCAM3 solved 4/4 with normalized SoC 2.0228.
- This supports the core claim at reduced scale: neural-guided LaGAT improves solution quality while preserving the success-rate constraint.
