#!/usr/bin/env python
"""Placeholder script for Vietnamese data preparation.

This script demonstrates the expected interface:
- Accept raw directory and output directory.
- Perform basic cleaning (lower‑casing, Unicode normalization).
- Write a small index file for downstream training.

Usage:
    python scripts/prepare_data.py --raw_dir data/raw --out_dir data/processed
"""
import argparse
import os
import unicodedata
import json

def normalize_text(text: str) -> str:
    """NFKC normalization + lower‑casing for Vietnamese."""
    return unicodedata.normalize("NFKC", text).lower()

def main():
    parser = argparse.ArgumentParser(description="Prepare Vietnamese corpora.")
    parser.add_argument("--raw_dir", type=str, required=True, help="Directory containing raw text files.")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory where processed data will be saved.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Simple walk & normalize
    records = []
    for root, _, files in os.walk(args.raw_dir):
        for fname in files:
            if fname.endswith(".txt") or fname.endswith(".jsonl"):
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        normalized = normalize_text(line)
                        records.append({"text": normalized, "source": fpath})

    # Write a tiny index JSON for reproducibility
    idx_path = os.path.join(args.out_dir, "index.json")
    with open(idx_path, "w", encoding="utf-8") as out:
        json.dump({"num_examples": len(records), "records_sample": records[:5]}, out, ensure_ascii=False, indent=2)

    print(f"Processed {len(records)} lines -> {args.out_dir}/index.json")

if __name__ == "__main__":
    main()
