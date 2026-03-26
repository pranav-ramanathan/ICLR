# AutoResearch for `approach_1`

You are operating a constrained autoresearch loop for the No-Three-In-Line SciML solver in this directory.

## Goal
Improve the solver policy around the existing dynamics, not by rewriting the whole project blindly.

The target is to improve the aggregate benchmark score produced by `autoresearch_runner.py`.

Primary objective:
- maximize solved instances across the benchmark suite

Secondary objectives:
- reduce median wall-clock time
- reduce median trajectories tried before success
- avoid crashes and numerical instability

## Editable surface
You may edit only these files unless explicitly promoted to a wider search:
- `autoresearch_policy.jl`
- `autoresearch_runner.py`
- small helper files created under `autoresearch/`

Avoid editing these unless there is a very strong, benchmark-backed reason:
- `main_metal_v3.jl`
- `main_v6.jl`

If you do need to touch the solver, keep changes minimal, local, and reversible.

## Allowed research directions
Good directions:
- better per-`n` policy selection
- adaptive coefficient schedules
- improved initialization policies
- lightweight post-threshold repair or local search
- benchmark design improvements that reduce overfitting
- promotion gates and holdout checks
- better extraction of candidate solutions from the same trajectory batch

Bad directions:
- broad rewrites of the whole solver
- adding heavy dependencies
- changing the mathematical objective without a benchmark reason
- removing validation

## Evaluation protocol
1. Run the inner loop benchmark first.
2. Keep a candidate only if its score improves.
3. If it improves, run the promotion benchmark.
4. Reject changes that win on the inner loop but regress badly on promotion.
5. Always preserve reproducibility and log outputs.

## Notes
- All saved solutions must remain valid under `checker.py`.
- Prefer fewer, high-signal changes over many noisy ones.
- The first job is to optimize the research loop, not just the raw solver.
