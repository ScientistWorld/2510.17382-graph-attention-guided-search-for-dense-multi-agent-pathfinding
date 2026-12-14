#!/usr/bin/env python3
"""Run one planner variant on the gym's dense-warehouse instances.

This is what a future agent would do by editing method/: it reuses the gym's
instance generator (`build_args` from method/run_lagat_experiment.py), the
same pogema replay and the same per-instance metric code, but lets us switch
solver options (seed, refinement, no model, no deadlock detection, ...).

Output: a JSON file {"config": ..., "methods": {<key>: {"instances": [...],
"summary": {...}}}} with honest per-instance metrics. Resumable: rows already
in the output file are not recomputed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "method" / "lagat_repo"))
sys.path.insert(0, str(ROOT / "method" / "pogema_repo"))

from pogema import pogema_v0  # noqa: E402
from grid_config_generator import grid_config_generator_factory  # noqa: E402
from run_lagat_experiment import (  # noqa: E402  (gym's own instance + metric code)
    aggregate,
    build_args,
    shortest_path_lower_bound,
)

FINETUNED = str(
    ROOT / "data/downloads/lagat_checkpoints/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt"
)


class WaitPlanner:
    """Degenerate planner: every agent waits forever."""

    def __init__(self, *_args, **_kwargs):
        pass

    def reset_states(self, env=None):
        self.env = env

    def act(self, observations=None, **_kwargs):
        return [0] * self.env.grid_config.num_agents


def make_expert(p: argparse.Namespace):
    if p.kind == "wait":
        return WaitPlanner()
    extra = shlex.split(p.extra) if p.extra else []
    if p.kind == "lagat":
        from lagat.inference import LaGATInference, LaGATInferenceConfig

        args = ["--sampling", p.sampling, "--tau", str(p.tau)] + extra
        cfg = LaGATInferenceConfig(
            model_path=None if p.model_path == "none" else p.model_path,
            time_limit=p.time_limit,
            args=args,
            enable_max_timesteps=("--pibt_only" in extra),
        )
        return LaGATInference(cfg)
    if p.kind == "lacam3":
        from lacam3.inference import LaCAM3Inference, LaCAM3InferenceConfig

        cfg = LaCAM3InferenceConfig(time_limit=p.time_limit, args=extra)
        return LaCAM3Inference(cfg)
    raise ValueError(p.kind)


def run_single(p: argparse.Namespace, grid_config) -> dict:
    # Same replay and metric code as method/run_lagat_experiment.py::run_single.
    env = pogema_v0(grid_config=grid_config)
    observations, _ = env.reset()
    lower_bound = shortest_path_lower_bound(env)
    expert = make_expert(p)
    expert.reset_states(env)
    costs = np.ones(env.get_num_agents())
    makespan = 0
    t0 = time.time()
    while True:
        actions = expert.act(observations)
        observations, _, terminated, truncated, _ = env.step(actions)
        makespan += 1
        at_goals = np.asarray(env.was_on_goal)
        costs[~at_goals] = makespan + 1
        if all(terminated) or all(truncated):
            break
        if makespan >= p.max_episode_steps:
            break
    result = {
        "success": bool(all(terminated)),
        "makespan": int(makespan),
        "sum_of_costs": float(np.sum(costs)),
        "soc_lower_bound": lower_bound,
        "soc_normalized": float(np.sum(costs) / max(lower_bound, 1.0)),
        "partial_success_rate": float(np.mean(env.was_on_goal)),
        "wall_time_s": float(time.time() - t0),
    }
    env.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--key", default="LaGAT-Init")
    ap.add_argument("--kind", choices=["lagat", "lacam3", "wait"], default="lagat")
    ap.add_argument("--extra", default="", help="extra solver CLI args")
    ap.add_argument("--sampling", default="det")
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--model-path", default=FINETUNED)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--num-agents", type=int, default=80)
    ap.add_argument("--dataset-seed", type=int, default=42)
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--max-episode-steps", type=int, default=768)
    ap.add_argument("--min-dist", type=int, default=10)
    p = ap.parse_args()
    os.environ.setdefault("WANDB_MODE", "disabled")

    gen_ns = argparse.Namespace(
        model_path=p.model_path,
        time_limit=p.time_limit,
        no_deadlock_detection=False,
        lns_refiners=None,
        num_agents=p.num_agents,
        max_episode_steps=p.max_episode_steps,
        min_dist=p.min_dist,
    )
    grid_args = build_args("LaGAT-Det-Init", gen_ns)
    grid_config_gen = grid_config_generator_factory(grid_args, testing=True)
    rng = np.random.default_rng(p.dataset_seed)
    seeds = rng.integers(10**10, size=p.num_samples)

    out = Path(p.output)
    config = {k: v for k, v in vars(p).items() if k != "output"}
    rows: list[dict] = []
    if out.exists():
        prev = json.loads(out.read_text())
        if prev.get("config") == config:
            rows = prev["methods"][p.key]["instances"]
    print(f"[run_variant] {p.key} {config}  (resume rows={len(rows)})", flush=True)

    for idx, seed in enumerate(seeds):
        if idx < len(rows):
            continue
        row = run_single(p, grid_config_gen(int(seed)))
        row["seed"] = int(seed)
        rows.append(row)
        print(
            f"  {idx + 1}/{len(seeds)} success={row['success']} "
            f"soc_norm={row['soc_normalized']:.3f} t={row['wall_time_s']:.1f}s",
            flush=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"config": config, "complete": False,
                 "methods": {p.key: {"instances": rows, "summary": aggregate(rows)}}},
                indent=2,
            )
        )
    out.write_text(
        json.dumps(
            {"config": config, "complete": True,
             "methods": {p.key: {"instances": rows, "summary": aggregate(rows)}}},
            indent=2,
        )
    )
    print(f"[run_variant] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
