#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "autoresearch_results"
JULIA_BIN = os.environ.get("JULIA_BIN", "/Users/pranavr/.juliaup/bin/julia")
DEFAULT_PLAN = {
    "inner_loop": [
        {"n": 10, "R": 1024, "solver": "metal", "batch_size": 512, "max_batches": 2, "repair_steps": 1},
        {"n": 11, "R": 2048, "solver": "metal", "batch_size": 512, "max_batches": 4, "repair_steps": 2, "init_bias_scale": 2.2},
        {"n": 12, "R": 1024, "solver": "metal", "batch_size": 512, "max_batches": 2, "repair_steps": 1},
    ],
    "promotion": [
        {"n": 14, "R": 2048, "solver": "metal", "batch_size": 512, "max_batches": 4, "repair_steps": 1},
        {"n": 15, "R": 2048, "solver": "metal", "batch_size": 512, "max_batches": 4, "repair_steps": 1},
        {"n": 16, "R": 2048, "solver": "metal", "batch_size": 512, "max_batches": 4, "repair_steps": 1},
    ],
}


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def parse_metrics(text: str) -> dict:
    out = {
        "success": False,
        "time": None,
        "tried": None,
        "rate": None,
        "best_violations": None,
        "solution_traj": None,
    }

    if "SUCCESS" in text or "✓✓✓ SUCCESS" in text or "SOLUTION!" in text:
        out["success"] = True

    m = re.search(r"Time:\s*([0-9.]+)s", text)
    if m:
        out["time"] = float(m.group(1))

    m = re.search(r"Tried:\s*(\d+)", text)
    if m:
        out["tried"] = int(m.group(1))

    m = re.search(r"Rate:\s*([0-9.]+)/s", text)
    if m:
        out["rate"] = float(m.group(1))

    m = re.search(r"Best(?: violations)?:\s*(\d+)", text)
    if m:
        out["best_violations"] = int(m.group(1))

    m = re.search(r"traj(?:ectory_id)?=(\d+)|traj\s*(\d+)", text)
    if m:
        vals = [g for g in m.groups() if g is not None]
        if vals:
            out["solution_traj"] = int(vals[0])

    return out


def solver_command(run_cfg: dict) -> list[str]:
    n = str(run_cfg["n"])
    if run_cfg["solver"] == "metal":
        cmd = [
            JULIA_BIN, "--project=.", "main_metal_v3.jl", n,
            "--R", str(run_cfg["R"]),
            "--batch-size", str(run_cfg.get("batch_size", 512)),
            "--max-batches", str(run_cfg.get("max_batches", 0)),
            "--use-policy",
            "--outdir", "autoresearch_solutions",
        ]
        if "repair_steps" in run_cfg:
            cmd += ["--repair-steps", str(run_cfg["repair_steps"])]
        if "init_bias_scale" in run_cfg:
            cmd += ["--init-bias-scale", str(run_cfg["init_bias_scale"])]
    else:
        cmd = [
            JULIA_BIN, "--project=.", "--threads=auto", "main_v6.jl", n,
            "--R", str(run_cfg["R"]),
            "--T", str(run_cfg.get("T", 15.0)),
            "--outdir", "autoresearch_solutions",
        ]
    return cmd


def summarize(records: list[dict]) -> dict:
    solved = sum(1 for r in records if r["metrics"]["success"])
    total = len(records)
    times = [r["metrics"]["time"] for r in records if r["metrics"]["time"] is not None]
    trajs = [r["metrics"]["tried"] for r in records if r["metrics"]["tried"] is not None]
    crashes = sum(1 for r in records if r["returncode"] != 0 and not r["metrics"]["success"])
    median_time = statistics.median(times) if times else float("inf")
    median_traj = statistics.median(trajs) if trajs else float("inf")
    score = 10_000.0 * (solved / total if total else 0.0) - 25.0 * median_time - 0.01 * median_traj - 500.0 * crashes
    return {
        "solved": solved,
        "total": total,
        "median_time": median_time,
        "median_traj": median_traj,
        "crashes": crashes,
        "score": score,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run constrained autoresearch benchmark suite for approach_1")
    ap.add_argument("--stage", choices=["inner_loop", "promotion", "all"], default="inner_loop")
    ap.add_argument("--plan", type=Path, help="Optional JSON file overriding the default experiment plan")
    ap.add_argument("--label", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--candidate-plan", type=Path, help="Optional JSON candidate plan for champion-vs-candidate comparison")
    args = ap.parse_args()

    plan = DEFAULT_PLAN
    if args.plan:
        plan = json.loads(args.plan.read_text())
    candidate_plan = None
    if args.candidate_plan:
        candidate_plan = json.loads(args.candidate_plan.read_text())

    stages = [args.stage] if args.stage != "all" else ["inner_loop", "promotion"]
    run_root = RESULTS_DIR / args.label
    run_root.mkdir(parents=True, exist_ok=True)

    all_records = []
    for stage in stages:
        stage_records = []
        active_plan = candidate_plan if candidate_plan is not None else plan
        for cfg in active_plan[stage]:
            cmd = solver_command(cfg)
            started = time.time()
            proc = run_cmd(cmd, ROOT)
            duration = time.time() - started
            text = proc.stdout + "\n" + proc.stderr
            metrics = parse_metrics(text)
            metrics.setdefault("time", duration)
            record = {
                "stage": stage,
                "config": cfg,
                "command": cmd,
                "returncode": proc.returncode,
                "metrics": metrics,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
            stage_records.append(record)
            all_records.append(record)

        summary = summarize(stage_records)
        (run_root / f"{stage}.json").write_text(json.dumps({"summary": summary, "records": stage_records}, indent=2))
        print(f"[{stage}] solved={summary['solved']}/{summary['total']} score={summary['score']:.2f} median_time={summary['median_time']:.2f} median_traj={summary['median_traj']:.1f}")

    overall = summarize(all_records)
    (run_root / "summary.json").write_text(json.dumps({"summary": overall, "records": all_records}, indent=2))
    print(json.dumps(overall, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
