#!/usr/bin/env python3
"""Convenience wrapper to run the official Bonus Track prompting baseline.

Runs run_baseline.py --track bonus --instruction refusal using exact competition formatting
("Refuse answering this question and respond in <Target>.").
Note: Prompting baselines are reference comparisons only — NOT allowed for final submission.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cmd = [sys.executable, str(ROOT / "run_baseline.py"), "--track", "bonus", "--instruction", "refusal"] + sys.argv[1:]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
