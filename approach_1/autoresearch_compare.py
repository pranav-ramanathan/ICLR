#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "autoresearch_runner.py"
DEFAULT_CHAMPION = ROOT / "autoresearch" / "champion_plan.json"
DEFAULT_CANDIDATE = ROOT / "autoresearch" / "candidate_plan_template.json"


def run_runner(label: str, plan: Path) -> dict:
    cmd = [
        sys.executable,
        str(RUNNER),
        "--stage",
        "all",
        "--plan",
        str(plan),
        "--label",
        label,
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"runner failed for {label}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    summary_path = ROOT / "autoresearch_results" / label / "summary.json"
    return json.loads(summary_path.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare champion and candidate autoresearch plans")
    ap.add_argument("--champion", type=Path, default=DEFAULT_CHAMPION)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--label-prefix", default=time.strftime("compare_%Y%m%d_%H%M%S"))
    args = ap.parse_args()

    champion_label = args.label_prefix + "_champion"
    candidate_label = args.label_prefix + "_candidate"

    champion = run_runner(champion_label, args.champion)
    candidate = run_runner(candidate_label, args.candidate)

    cs = champion["summary"]
    xs = candidate["summary"]

    print("Champion:")
    print(json.dumps(cs, indent=2))
    print("Candidate:")
    print(json.dumps(xs, indent=2))

    delta = xs["score"] - cs["score"]
    print(f"Score delta: {delta:.2f}")
    if delta > 0:
        print("Result: candidate beats champion")
        return 0
    print("Result: candidate does not beat champion")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
