# Scientist Constraints

## Fixed Evaluation

- Use the same dense warehouse generator in `method/run_lagat_experiment.py`.
- For the scored core experiment, use the default `method/run_lagat_experiment.py` / `scripts/reproduce.sh` settings unless explicitly adding a separate experiment: dataset seed 42, 4 samples, 48 agents, 10 second planning limit, and 512 max episode steps.
- Report both `soc_normalized` and `success_rate`.
- Do not score wall-clock runtime as an optimization target.

## Method Family

Future work must remain in the hybrid MAPF search setting: a collision-free MAPF planner using learned guidance inside search or configuration generation. Improvements should not come from changing the task, loosening collision constraints, reducing the number of agents, or using a different easier map generator for the same experiment name.

## Output Contract

`scripts/method.sh` writes `/home/user/scoring/raw_lagat_results.json`. `scripts/evaluate.sh` reads that artifact and writes `/home/user/scoring/scores.json`; evaluation code must not import from `method/`.
