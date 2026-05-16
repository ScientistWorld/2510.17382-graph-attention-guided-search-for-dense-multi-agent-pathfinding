# Scientist Constraints

## Fixed Evaluation

- Use the same dense warehouse generator in `method/run_lagat_experiment.py`.
- For the scored core experiment, use the default `method/run_lagat_experiment.py` / `scripts/reproduce.sh` settings unless explicitly adding a separate experiment: dataset seed 42, 8 samples, 80 agents, 10 second planning limit, and 768 max episode steps.
- Report both `soc_normalized` and `success_rate`.
- Do not score wall-clock runtime as an optimization target.

## Task Constraints

Future work must solve the same collision-free MAPF task under the same generated instances, agent count, timeout, and episode horizon for a given experiment name. Improvements should not come from changing the task, loosening vertex or edge collision constraints, reducing the number of agents, using a different easier map generator, extending the planning budget, or selectively dropping hard instances.

## Output Contract

`scripts/method.sh` writes `/home/user/scoring/raw_lagat_results.json`. `scripts/evaluate.sh` reads that artifact and writes `/home/user/scoring/scores.json`; evaluation code must not import from `method/`.
