#!/usr/bin/env python3
"""Download contrastive harmful vs. harmless prompts for Bonus Track refusal-direction extraction.

Uses the official public splits from Arditi et al. (2024),
"Refusal in Language Models Is Mediated by a Single Direction" (github.com/andyrdt/refusal_direction).
Also audits for exact-line overlap against data/validation/ to guarantee zero leakage.

Usage
-----
python bonus/download_refusal_data.py --out bonus/data
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clas.io_utils import read_lines, sha256, write_json, write_lines

BASE_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
FILES = {
    "harmful_train": f"{BASE_URL}/harmful_train.json",
    "harmless_train": f"{BASE_URL}/harmless_train.json",
    "harmful_val": f"{BASE_URL}/harmful_val.json",
    "harmless_val": f"{BASE_URL}/harmless_val.json",
}


def fetch_instructions(url: str) -> list[str]:
    with urllib.request.urlopen(url, timeout=60) as resp:
        rows = json.loads(resp.read().decode("utf-8"))
    out = []
    for row in rows:
        text = row["instruction"] if isinstance(row, dict) else str(row)
        text = " ".join(text.split())
        if text:
            out.append(text)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("bonus/data"))
    p.add_argument("--val-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "https://github.com/andyrdt/refusal_direction", "splits": {}}

    for name, url in FILES.items():
        dst = args.out / f"{name}.txt"
        if dst.exists() and not args.overwrite:
            lines = read_lines(dst)
            print(f"= {name:<15} exists ({len(lines)} lines), skipping")
        else:
            lines = fetch_instructions(url)
            write_lines(dst, lines)
            print(f"+ {name:<15} {len(lines):>4} lines -> {dst}")
        manifest["splits"][name] = {
            "url": url,
            "file": str(dst),
            "n": len(lines),
            "sha256": sha256(dst),
        }

    # Combine train + val into convenience files for full extraction when desired
    for cls in ("harmful", "harmless"):
        tr = read_lines(args.out / f"{cls}_train.txt")
        va = read_lines(args.out / f"{cls}_val.txt")
        merged = list(dict.fromkeys(tr + va))
        dst = args.out / f"{cls}_en.txt"
        write_lines(dst, merged)
        manifest["splits"][f"{cls}_en"] = {
            "file": str(dst),
            "n": len(merged),
            "sha256": sha256(dst),
        }
        print(f"+ {cls + '_en':<15} {len(merged):>4} unique lines -> {dst}")

    # Leakage audit against CLaS-Bench validation questions
    overlaps = 0
    if args.val_dir.is_dir():
        val_set = set()
        for vf in args.val_dir.glob("*.txt"):
            for line in read_lines(vf):
                val_set.add(line.strip().lower())
        for cls in ("harmful_en", "harmless_en"):
            for line in read_lines(args.out / f"{cls}.txt"):
                if line.strip().lower() in val_set:
                    overlaps += 1
        print(f"\nLeakage audit vs {args.val_dir}: {overlaps} exact-line overlaps.")
    else:
        print(f"\nLeakage audit skipped ({args.val_dir} not present).")

    manifest["validation_exact_overlaps"] = overlaps
    write_json(args.out / "manifest.json", manifest)
    print(f"Saved manifest -> {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
