# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Autonomous research loop for the **No-Three-in-Line (N3L)** problem: place 2n points on an n×n grid such that no three points are collinear. The solver uses continuous relaxation + RK4 gradient flow on Apple Metal GPU. The agent modifies the solver, runs experiments, and keeps or reverts changes based on whether `best_viols` improved.

**Primary metric**: `best_viols` — minimum violation count across all trajectories. Zero = valid solution.

## Commands

```bash
# Run experiment (fixed budget: 8192 trajectories, output → run.log)
bash autorun.sh <n>

# With CLI overrides (bypass editing the file)
bash autorun.sh 11 --alpha 12.0 --gamma 5.0
bash autorun.sh 11 --T 15.0 --dt 0.004

# Extract metric after run
grep "Best violations:" run.log | tail -1
grep -E "Best violations:|SUCCESS|NO SOLUTION|traj/s" run.log | tail -5

# Full reproduction command is printed on success — copy it from run.log
```

## Experiment Loop

```
1. git checkout -b autoresearch/<tag>   # once per session
2. create results/<tag>/results.tsv     # header-only, untracked
3. LOOP:
   a. edit autoresearch_n3l.jl
   b. git add autoresearch_n3l.jl && git commit -m "<short>"
   c. bash autorun.sh <n> > run.log 2>&1
   d. grep "Best violations:" run.log | tail -1
   e. improved? → keep | equal/worse → git reset --hard HEAD~1
   f. append to results/<tag>/results.tsv
```

TSV columns: `commit  n  best_viols  found  traj_rate  status  description`
Do NOT commit results.tsv. Use -1 / 0.0 for crashes.

**Never stop the loop.** If out of ideas, re-read the code and try combining near-misses or more radical gradient/IC changes.

## Architecture

**Pipeline**: CPU precompute → batched Metal GPU RK4 → CPU validate + log

### Key Functions in `autoresearch_n3l.jl`

| Function | Purpose |
|----------|---------|
| `compute_lines()` | Enumerates all collinear triples → CSR (`line_offsets`, `line_points`). **Do not modify.** |
| `count_violations_lines()` | Ground-truth violation counter. **Do not modify.** |
| `compute_point_collinearity_scale()` | Per-point normalization: `scale[i] = (mean_inc / inc[i])^power` |
| `choose_coefficients()` | Selects α, γ based on `--coeff-mode` (normalized/legacy/density) |
| `generate_initial_conditions()` | Beta(a,b) sampling with `splitmix64` seeding — deterministic per trajectory |
| `rk4_gradient_flow_lines_kernel!()` | Metal GPU kernel: one thread per trajectory, RK4 with α/γ ramps, clamp to [0,1] |
| `topk_mask()` | Selects top-2n values → binary solution |
| `solve_metal()` | Outer batch loop: IC → GPU → validate → log |
| `save_solution()` | Writes solution + full hyperparams to `solutions/<n>/` for reproducibility |

### Data Flow

```
Config (hyperparams)
  → compute_lines()         → line_offsets[L+1], line_points[] (CSR)
  → point_col_scale[N]      ← compute_point_collinearity_scale()
  → state[N, R] Float32     ← generate_initial_conditions() (Beta dist, splitmix64 seed)
      → MtlArray()           [host → GPU]
          → RK4 kernel       (α_ramp, γ_ramp, collinearity penalty, binary reg, clamp)
      → Array()              [GPU → host]
  → topk_mask(x, 2n)        → binary {0,1}^N
  → count_violations_lines() → best_viols
      → 0: save_solution()
      → always: log to TSV + terminal
```

### `Config` Struct (line 53)

Key tunable fields: `α` (collinearity penalty), `γ` (binary regularization), `β=1.0` (fixed bias), `T` (integration horizon), `dt` (timestep), `alpha_ramp_start`, `gamma_ramp_power`, `gamma_late_boost`, `init_shape_scale`, `init_shape_floor`, `init_shape_scale_jitter`, `cardinality_weight`, `mean_line_weight`.

## What You Can and Cannot Modify

**ONLY edit `autoresearch_n3l.jl`.** Everything in it is fair game:
- α, γ, β defaults and scaling formulas
- `generate_initial_conditions`: Beta params, jitter, mixed strategies
- RK4 clamping, integration horizon, timestep
- Gradient formula for the collinearity term
- Any new regularization, perturbation, or restart logic
- `--coeff-mode` and `--col-normalization` defaults

**Do NOT modify:**
- `logging_utils.jl`
- `compute_lines` and `count_violations_lines`
- CLI flag interface (existing flags must keep working)
- `Project.toml` / add new packages

## Reproducibility Controls

- **Deterministic seeding**: `splitmix64` + `Xoshiro` → same (n, seed, shape params) = bitwise-identical ICs
- **Fixed budget**: `autorun.sh` enforces `--R 9999 --max-batches 8` regardless of changes
- **Batch offset**: `--batch-offset INT` shifts seed window for fresh trajectories without re-running earlier batches
- **Solution capture**: `save_solution()` writes full hyperparams + seed → full reproduction command printed on success
- **Rollback**: `git reset --hard HEAD~1` on non-improvements

## Notes

- First run after a Metal kernel change takes 30–60s to recompile — normal, don't count as experiment time.
- `MAX_STATE_DIM = 1024` caps n ≤ 32 (kernel private scratch limit).
- Current default: `--coeff-mode normalized --col-normalization mean-incidence` — stable for n=11..19.
- Results branches named `autoresearch/<tag>`, e.g. `autoresearch/mar27-n11`. Never merge to main.
