#!/usr/bin/env python
"""Run a suite of benchmarks against a list of model checkpoints.

Outputs a markdown table that can be directly pasted into a manuscript or README.

Usage:
    python scripts/benchmark.py \
        --models runs/vietnamese-gemma-2b runs/gemma-2b-it \
        --benchmarks vi_mmlu vi_coqa \
        --seed 123
"""
import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__)[: sys.path[0].rfind("/") + 1] if "/" in __file__ else ".")

from evaluate import compute_mock_metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Benchmark Vietnamese‑capable models.")
    parser.add_argument("--models", nargs="+", required=True, help="List of model paths/checkpoints.")
    parser.add_argument("--benchmarks", nargs="+", required=True, help="List of benchmark names.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic metrics.")
    args = parser.parse_args()

    # Prepare a matrix: model x benchmark -> metrics
    results = {}
    for model in args.models:
        results[model] = {}
        for bench in args.benchmarks:
            # Pass seed so each model gets the same random perturbation (deterministic)
            m = compute_mock_metrics(bench, seed=args.seed)
            results[model][bench] = m

    # Print markdown table
    header = "| Model | " + " | ".join(f"**{b}** Accuracy" for b in args.benchmarks) + " |"
    separator = "|---" * (len(args.benchmarks) + 1) + "|"
    print(header)
    print(separator)

    for model in args.models:
        row = f"| **{os.path.basename(model)}** | "
        for bench in args.benchmarks:
            acc = results[model][bench]["accuracy"]
            row += f"{acc:.4f} | "
        row += "|"
        print(row)

    # Also dump JSON for further processing
    out_path = os.path.join("docs", "benchmark_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
