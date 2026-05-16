#!/usr/bin/env python3
"""Aggregate method-produced LaGAT artifacts into scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="/home/user/scoring/raw_lagat_results.json"
    )
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    raw_path = Path(args.input)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing method artifact {raw_path}. Run scripts/method.sh first."
        )
    raw = json.loads(raw_path.read_text())

    results = {}
    for method_name, payload in raw["methods"].items():
        summary = payload["summary"]
        results[method_name] = {
            "success_rate": summary["success_rate"],
            "soc_normalized": summary["soc_normalized"],
        }

    scores = {
        "experiments": {
            "lagat_vs_lacam3_dense_warehouse": {
                "description": (
                    "Compact dense-warehouse MAPF reproduction: LaGAT search "
                    "with finetuned MAGAT+ guidance and deadlock detection "
                    "versus LaCAM3 initial solution."
                ),
                "results": results,
            }
        }
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
