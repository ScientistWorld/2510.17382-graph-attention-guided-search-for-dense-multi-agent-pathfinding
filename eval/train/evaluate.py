#!/usr/bin/env python3
"""Aggregate the visible train slice of LaGAT method artifacts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


EXPERIMENT_NAME = "lagat_vs_lacam3_dense_warehouse"
SLICE_NAME = "train"


def _sort_key(index_and_instance: tuple[int, dict[str, Any]]) -> tuple[int, int]:
    index, instance = index_and_instance
    seed = instance.get("seed")
    if isinstance(seed, int):
        return (seed, index)
    if isinstance(seed, str) and seed.isdigit():
        return (int(seed), index)
    return (index, index)


def _selected_instances(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = [
        instance
        for _, instance in sorted(enumerate(instances), key=_sort_key)
    ]
    return [instance for index, instance in enumerate(ordered) if index % 2 == 0]


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty slice.")
    return float(statistics.fmean(values))


def _aggregate(instances: list[dict[str, Any]]) -> dict[str, float]:
    if not instances:
        raise ValueError("No instances selected for this evaluation slice.")

    successes = [instance for instance in instances if bool(instance.get("success"))]
    soc_pool = successes if successes else instances

    return {
        "success_rate": float(sum(1 for instance in instances if instance.get("success")) / len(instances)),
        "soc_normalized": _mean([float(instance["soc_normalized"]) for instance in soc_pool]),
    }


def _build_scores(raw: dict[str, Any]) -> dict[str, Any]:
    methods = raw.get("methods")
    if not isinstance(methods, dict) or not methods:
        raise ValueError("Input artifact must contain a non-empty 'methods' map.")

    results: dict[str, dict[str, float]] = {}
    selected_counts: dict[str, int] = {}
    for method_name, payload in methods.items():
        instances = payload.get("instances")
        if not isinstance(instances, list):
            raise ValueError(f"Method {method_name!r} is missing an instances list.")
        selected = _selected_instances(instances)
        selected_counts[method_name] = len(selected)
        results[method_name] = _aggregate(selected)

    return {
        "_meta": {
            "slice": SLICE_NAME,
            "split": "sorted instance seed/index, even positions",
            "selected_instances": selected_counts,
        },
        "experiments": {
            EXPERIMENT_NAME: {
                "description": (
                    "Visible train slice for dense-warehouse MAPF scoring. "
                    "Scores are computed from even positions after sorting each "
                    "method artifact by instance seed/index."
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
        default="/home/user/scoring/scores_train.json",
        help="Destination for train-slice scores.",
    )
    args = parser.parse_args()

    raw_path = Path(args.input)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing method artifact {raw_path}. Run scripts/method.sh first."
        )

    scores = _build_scores(json.loads(raw_path.read_text()))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
