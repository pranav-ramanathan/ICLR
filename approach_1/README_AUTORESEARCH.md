# AutoResearch scaffold for `approach_1`

This branch adds a constrained autoresearch-style harness around the existing N3L SciML solver.

## What was added
- `autoresearch_policy.jl`: small mutable policy surface for per-`n` solver policy.
- `autoresearch_runner.py`: benchmark runner that executes fixed suites, parses logs, and computes an aggregate score.
- `program.md`: instructions for an agent or researcher running the loop.

## Design
This is intentionally not a full Karpathy-style self-modifying repo yet. The first step is to make the search surface small and evaluable.

The current harness treats the existing Metal and CPU solvers as engines and optimizes the policy around them.

## Default benchmark stages
Inner loop:
- n = 10, 11, 12 on Metal with bounded batches

Promotion:
- n = 14, 15, 16 on Metal with larger bounded batches

## Usage
From `approach_1/`:

```bash
python3 autoresearch_runner.py --stage inner_loop
python3 autoresearch_runner.py --stage promotion
python3 autoresearch_runner.py --stage all
python3 autoresearch_compare.py
```

Outputs are written under `autoresearch_results/<timestamp>/`.

Plan templates live in `autoresearch/`:
- `champion_plan.json`
- `candidate_plan_template.json`

## Next steps
Likely high-signal next changes:
- improve the local repair strategy beyond one-swap hillclimbing
- expose more initialization families as policy-controlled choices
- add holdout drift checks and automatic promotion rejection
- wire the same policy pathway into CPU / UDE variants
