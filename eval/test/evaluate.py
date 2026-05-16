#!/usr/bin/env python3
"""Aggregate the held-out test slice of LaGAT method artifacts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


EXPERIMENT_NAME = "lagat_initial_vs_lacam3_initial_dense_warehouse"
SLICE_NAME = "test"


def _sort_key(index_and_instance: tuple[int, dict[str, Any]]) -> tuple[float, int, int]:
    index, instance = index_and_instance
    lower_bound = instance.get("soc_lower_bound")
    if isinstance(lower_bound, (int, float)):
        difficulty = float(lower_bound)
    else:
        difficulty = float(index)
    seed = instance.get("seed")
    if isinstance(seed, int):
        return (difficulty, seed, index)
    if isinstance(seed, str) and seed.isdigit():
        return (difficulty, int(seed), index)
    return (difficulty, index, index)


def _selected_instances(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = [
        instance
        for _, instance in sorted(enumerate(instances), key=_sort_key)
    ]
    return [instance for index, instance in enumerate(ordered) if index % 2 == 1]


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty slice.")
    return float(statistics.fmean(values))


def _require_numeric(instance: dict[str, Any], key: str) -> float:
    value = instance.get(key)
    if not isinstance(value, (int, float)):
        raise ValueError(f"Instance is missing numeric field {key!r}: {instance}")
    return float(value)


def _aggregate(instances: list[dict[str, Any]]) -> dict[str, float]:
    if not instances:
        raise ValueError("No instances selected for this evaluation slice.")

    successes = [instance for instance in instances if bool(instance.get("success"))]
    soc_pool = successes if successes else instances
    soc_values = [_require_numeric(instance, "soc_normalized") for instance in instances]

    return {
        "success_rate": float(sum(1 for instance in instances if instance.get("success")) / len(instances)),
        "partial_success_rate": _mean(
            [_require_numeric(instance, "partial_success_rate") for instance in instances]
        ),
        "soc_normalized": _mean(
            [_require_numeric(instance, "soc_normalized") for instance in soc_pool]
        ),
        "soc_normalized_all": _mean(soc_values),
        "worst_soc_normalized": max(soc_values),
        "mean_makespan": _mean(
            [_require_numeric(instance, "makespan") for instance in instances]
        ),
    }


def _train_methods(train_scores_path: Path) -> list[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = json.loads(train_scores_path.read_text())
    experiments = train_scores.get("experiments")
    if not isinstance(experiments, dict):
        raise ValueError(f"{train_scores_path} does not contain an experiments map.")
    experiment = experiments.get(EXPERIMENT_NAME)
    if not isinstance(experiment, dict):
        raise ValueError(
            f"{train_scores_path} does not contain experiment {EXPERIMENT_NAME!r}."
        )
    results = experiment.get("results")
    if not isinstance(results, dict) or not results:
        raise ValueError(
            f"{train_scores_path} does not contain train result method entries."
        )
    return list(results.keys())


def _build_scores(raw: dict[str, Any], method_names: list[str] | None) -> dict[str, Any]:
    methods = raw.get("methods")
    if not isinstance(methods, dict) or not methods:
        raise ValueError("Input artifact must contain a non-empty 'methods' map.")

    selected_method_names = method_names if method_names is not None else list(methods.keys())
    missing = [method_name for method_name in selected_method_names if method_name not in methods]
    if missing:
        raise ValueError(
            "Train scores contain methods absent from the raw artifact: "
            + ", ".join(missing)
        )

    results: dict[str, dict[str, float]] = {}
    selected_counts: dict[str, int] = {}
    for method_name in selected_method_names:
        payload = methods[method_name]
        instances = payload.get("instances")
        if not isinstance(instances, list):
            raise ValueError(f"Method {method_name!r} is missing an instances list.")
        selected = _selected_instances(instances)
        selected_counts[method_name] = len(selected)
        results[method_name] = _aggregate(selected)

    return {
        "_meta": {
            "slice": SLICE_NAME,
            "split": "difficulty-stratified by soc lower bound/seed, odd positions",
            "selected_instances": selected_counts,
            "method_source": (
                "scoring/scores_train.json"
                if method_names is not None
                else "input artifact methods map"
            ),
        },
        "experiments": {
            EXPERIMENT_NAME: {
                "description": (
                    "Held-out test slice for dense-warehouse MAPF initial-solution scoring. "
                    "Scores are computed from odd positions after sorting each "
                    "method artifact by instance lower-bound difficulty and seed."
                ),
                "slice": SLICE_NAME,
                "results": results,
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="/home/user/scoring/raw_lagat_results.json",
        help="Method-produced raw result artifact to score.",
    )
    parser.add_argument(
        "--output",
        default="/home/user/scoring/scores_test.json",
        help="Destination for held-out test-slice scores.",
    )
    parser.add_argument(
        "--train-scores",
        default="/home/user/scoring/scores_train.json",
        help=(
            "Train-slice score file used to force the test slice to score the "
            "same method entries. If absent, all methods in --input are scored."
        ),
    )
    args = parser.parse_args()

    raw_path = Path(args.input)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing method artifact {raw_path}. Run scripts/method.sh first."
        )

    train_scores_path = Path(args.train_scores)
    scores = _build_scores(
        json.loads(raw_path.read_text()),
        _train_methods(train_scores_path),
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
