## Overview
Autonomous research solver for the **No-Three-in-Line (N3L)** problem: place 2n points on an n×n grid with no three collinear. Uses continuous relaxation + RK4 gradient flow on Apple Metal GPU. Targets n=11–19.

## Quick Start
- Requirements: Julia, Apple Silicon Mac (Metal GPU)
- Install: `julia --project=. -e 'using Pkg; Pkg.instantiate()'`
- Run: `bash autorun.sh <n>` (e.g. `bash autorun.sh 11`)
- Check result: `grep "Best violations:" run.log | tail -1`

## Structure
- `autoresearch_n3l.jl` — main solver (only file to edit during experiments)
- `autorun.sh` — fixed-budget runner (8192 trajectories, output → `run.log`)
- `logging_utils.jl` — logging helpers (do not modify)
- `solutions/` — saved solutions with full hyperparams
- `results/` — per-branch TSV experiment logs
- `logs/` — run logs by experiment index
- `old/` — archived solver variants

## Configuration
- `--alpha FLOAT` — collinearity penalty strength (α)
- `--gamma FLOAT` — binary regularization strength (γ)
- `--T FLOAT` — integration horizon
- `--dt FLOAT` — RK4 timestep
- `--batch-offset INT` — seed window shift for fresh trajectories
- `--coeff-mode STR` — coefficient mode (`normalized`/`legacy`/`density`)

## Scripts / Tasks
- `autorun.sh <n>` — run fixed-budget experiment, log to `run.log`
- `checker.py` — validate solution correctness

## Notes
- `MAX_STATE_DIM = 1024` caps n ≤ 32.
- First run after Metal kernel change takes 30–60s to recompile.
- Primary metric: `best_viols` (zero = valid solution).
- Never commit `results.tsv`; never merge experiment branches to main.
