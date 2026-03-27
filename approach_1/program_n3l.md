# autoresearch-n3l

Autonomous research loop for the **No-Three-in-Line (N3L)** problem using a Metal GPU gradient-flow solver.

## The Problem

Place **2n** points on an **n×n** grid such that no three points are collinear (no three lie on a common line through any direction). This is the N3L problem. The solver attacks it via continuous relaxation + gradient flow integrated with RK4 on the Metal GPU.

The state is an `n²`-vector `x ∈ [0,1]^(n²)`, evolved under:
- **Collinearity penalty** (α): pushes triples off lines
- **Binary regularization** (γ): pushes values toward 0 or 1
- **Bias term** (β=1.0): encourages selection

After integration, the top-`2n` values are rounded to 1 (selected), the rest to 0. The result is checked against all collinear line triples.

**Metric: `best_viols`** — the minimum violation count across all trajectories in a run. Lower is better. Zero means a valid N3L solution was found.

## Setup

To set up a new experiment session:

1. **Agree on a run tag** with the user: propose one based on today's date and target n (e.g. `mar27-n11`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files** for full context:
   - `program_n3l.md` — this file (instructions)
   - `autoresearch_n3l.jl` — the file you modify. Full solver: kernel, coefficients, initial conditions, RK4 loop.
   - `logging_utils.jl` — fixed logging utility. Do not modify.
4. **Initialize results.tsv**: Create `results/<tag>/results.tsv` with just the header row (see Logging section).
5. **Confirm setup** and kick off experimentation.

## Running an Experiment

Each experiment runs the solver for a **fixed trajectory budget**:

```bash
bash autorun.sh <n> [extra julia args]
```

The default budget is `--R 9999 --max-batches 8` (8192 trajectories). This keeps wall-clock time bounded regardless of what changes you make. Results are written to `run.log`.

**You can also pass overrides**, e.g.:
```bash
bash autorun.sh 11 --alpha 12.0 --gamma 5.0
bash autorun.sh 11 --T 15.0 --dt 0.004
```

But prefer editing `autoresearch_n3l.jl` directly for changes that go deeper than CLI flags.

Extract the key metric after a run:
```bash
grep "Best violations:" run.log | tail -1
grep "traj/s" run.log | tail -1
```

Or use the combined summary grep:
```bash
grep -E "Best violations:|SUCCESS|NO SOLUTION|traj/s" run.log | tail -5
```

## What You CAN Modify

**`autoresearch_n3l.jl` is the only file you edit.** Everything is fair game:

- `α`, `γ`, `β` default values and scaling formulas
- `--coeff-mode` default (normalized / legacy / density)
- `--col-normalization` default (mean-incidence / none)
- `density_coefficients` and `normalized_coefficients` formulas
- Initial condition distribution in `generate_initial_conditions` (Beta params `a`, `b`)
- RK4 clamping strategy (currently hard-clamp to `[0,1]` at each substep)
- Integration horizon `T`, timestep `dt`, batch size defaults
- Gradient formula for the collinearity term
- Any new regularization, perturbation, or restart logic

## What You CANNOT Modify

- `logging_utils.jl` — fixed logging infrastructure
- `compute_lines` and `count_violations_lines` — these define the problem ground truth
- The CLI interface contract (keep existing flags working)
- Install new Julia packages. Only use what's already in `Project.toml`.

## Output Format

A successful run prints (among other things):

```
[Batch 8/8] Launching 1024 trajectories on GPU...
  Best violations: 2 | 8192 tried | 1823.4 traj/s
```

Or if a solution is found:
```
  SOLUTION! batch=3, traj=47, time=1.82s
  Best violations: 0 | ...
```

Use `grep "Best violations:" run.log | tail -1` to extract the metric.

## Logging Results

Log every experiment to `results/<tag>/results.tsv` (tab-separated, NOT comma-separated).

Header:
```
commit	n	best_viols	found	traj_rate	status	description
```

Columns:
1. `commit` — short git hash (7 chars)
2. `n` — board size
3. `best_viols` — minimum violations seen (integer; use -1 for crashes)
4. `found` — true if a 0-violation solution was found, false otherwise
5. `traj_rate` — trajectories/sec from the last batch line (e.g. 1823.4); use 0.0 for crashes
6. `status` — `keep`, `discard`, or `crash`
7. `description` — short text description of what this experiment tried

Example:
```
commit	n	best_viols	found	traj_rate	status	description
a1b2c3d	11	3	false	1823.4	keep	baseline
b2c3d4e	11	2	false	1901.2	keep	increase alpha to 12.0
c3d4e5f	11	4	false	1810.0	discard	remove collinearity normalization
d4e5f6g	11	0	true	1755.6	keep	widen Beta IC distribution a=1.5
e5f6g7h	11	3	false	0.0	crash	negative dt (typo)
```

Do NOT commit `results.tsv` — leave it untracked.

## The Experiment Loop

The experiment runs on the dedicated branch (e.g. `autoresearch/mar27-n11`).

**Fix `n` for the entire session.** Pick one board size (e.g. `n=11`) and optimize for it.

LOOP FOREVER:

1. Check current git state (branch, last commit).
2. Propose one experimental change to `autoresearch_n3l.jl`.
3. `git add autoresearch_n3l.jl && git commit -m "<short description>"`
4. Run: `bash autorun.sh <n> > run.log 2>&1`
5. Extract metric: `grep "Best violations:" run.log | tail -1`
6. If the grep is empty → crash. Run `tail -50 run.log` to diagnose. If trivially fixable (typo, off-by-one), fix and re-run. If the idea is broken, log as crash and revert.
7. Log to `results/<tag>/results.tsv`.
8. If `best_viols` improved (strictly lower) → **keep** the commit, advance the branch.
9. If equal or worse → `git reset --hard HEAD~1` (discard).
10. If `found=true` → log it, celebrate briefly, then keep going — try to find solutions faster (higher traj_rate) or reduce the trajectory index of first solution.

**Timeout**: If a run exceeds 15 minutes wall clock, kill it (`Ctrl+C`) and treat as a crash.

**Crashes**: Use judgment. Trivial fix → fix and rerun. Fundamentally broken idea → log crash, move on.

**Julia compilation**: The first run after a code change may take 30–60s to recompile the Metal kernel. This is normal. Do not count it as experiment time.

**NEVER STOP**: Once the experiment loop has begun, do NOT ask the human whether to continue. The human may be asleep. You are autonomous. If you run out of ideas, re-read the code for new angles, try combining near-misses, try more radical changes to the gradient or initialization. Loop until manually interrupted.

## Research Ideas to Explore

Start simple, escalate complexity only when simple ideas are exhausted:

**Hyperparameter tuning (fast, no recompile):**
- α in range 8–20, γ in range 3–7
- T in range 5–20, dt in 0.003–0.01
- batch-size (256, 512, 1024, 2048)

**Initial conditions:**
- Adjust Beta distribution params `a`, `b` relative to `target_density`
- Try uniform init (a=b=1)
- Try near-binary init (high a, high b)
- Try mixed strategies within a batch

**Gradient / energy:**
- Modify the collinearity scale formula in `density_coefficients`
- Try annealing α over integration time (start high, decay)
- Modify the binary regularization term (currently quartic)

**RK4 / integration:**
- Relax or remove intermediate clamping (currently clamps xtmp at each substep)
- Try Euler steps (simpler, faster, more trajectories per second)
- Try adaptive restarts mid-trajectory if stuck

**Architecture of search:**
- After a near-miss (e.g. 1 violation), perturb that solution and re-integrate
- Keep a pool of best partial solutions and re-seed from them
