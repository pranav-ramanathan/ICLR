# SciML-N3L Implementation Progress

**Last updated:** 2026-04-25

## Status: 🟡 Pipeline verified, full sweep pending

## Acceptance Criteria Tracking

### §5.1 Code structure
- [x] `sciml_n3l/` directory exists
- [x] `Project.toml` declares deps; `Pkg.instantiate()` succeeds (282 deps in 136s)
- [x] All 8 module files present and loadable: `grid.jl`, `energy.jl`, `dynamics.jl`, `discretize.jl`, `train.jl`, `metrics.jl`, `experiment.jl`, `SciMLN3L.jl`
- [x] Top-level module exports public API
- [x] Scripts: `scripts/smoke.jl`, `scripts/train_smoke.jl`, `scripts/run_gf.jl`, `scripts/run_node.jl`, `scripts/plot_results.jl`

### §5.2 Correctness
- [x] `compute_collinear_triples(n)` validated for n=3 (8 triples), n=4 (44 triples)
- [x] Energy gradient: ForwardDiff vs analytic max-diff = 5.3e-15 ✓ (well within 1e-5 spec)
- [x] Local repair always feasible: 20 random trials at n=4 all repair to feasible ✓
- [x] `threshold` is invertible / idempotent on feasible input ✓

### §5.3 Smoke runs
- [x] **smoke.jl** at n=4: E0=9.17 → ET=-386.6 (decrease 396), feasible=true, 8 points
- [x] **train_smoke.jl** at n=4 GF, ADAM=20, B=2: 25.9s wall; loss -582 → -854; params drift α 5.00→5.18, β 1.00→1.18, γ 2.00→1.82; no NaN
- [x] NODE RHS callable, finite output ✓
- [ ] Full n=8 GF training run (in progress)

### §5.4 Experimental sweep
- [ ] Mini sweep n=8 R=20 GF (in progress)
- [ ] Full sweep n∈{8,10,12,14,16,19} R=100 GF (pending)
- [ ] Full sweep n∈{8,10,12,14,16,19} R=100 NODE (pending)
- [ ] Aggregate report `REPORT.md` (pending)

### §5.5 Tests
- [x] `test_collinear.jl`: passes
- [x] `test_energy_grad.jl`: passes
- [x] `test_discretize.jl`: passes
- [x] `test_dynamics.jl`: passes
- [x] **Full suite: 95/95 tests pass in 5.6s** ✓

### §5.6 Verification
- [ ] Architect/verifier confirmation pending full sweep results

## Key Engineering Notes

1. **AD stack**: Uses `ForwardDiffSensitivity()` for ODE adjoint (NOT `InterpolatingAdjoint(ReverseDiffVJP)`). Latter caused infinite hang at n=8 due to nested-AD compilation. ForwardDiff inner ∇E + ForwardDiff sensitivity is fast and stable for N ≤ 400.
2. **Cached collinear triples**: JLD2-cached per n in `.cache/`.
3. **Two-stage optimizer**: ADAM → LBFGS (skipped if `lbfgs_iters=0`).
4. **Per-iter batch resampling**: makes loss curve noisy but improves generalization across initial conditions.

## Verified File Contents

- src/SciMLN3L.jl    — module + 30 exports
- src/grid.jl        — 110 lines
- src/energy.jl      — 70 lines, 4 grad backends
- src/discretize.jl  — 80 lines, threshold+repair
- src/metrics.jl     — 60 lines
- src/dynamics.jl    — 80 lines, GF + NODE RHS, MLP builder
- src/train.jl       — 130 lines, predict + losses + ADAM→LBFGS
- src/experiment.jl  — 110 lines, sweep + JLD2 save
- test/{4 files}.jl  — 95 tests
- scripts/{5 files}.jl — runnable entry points

## Next Steps

1. Complete n=8 GF mini sweep (running now)
2. Run NODE n=8 mini sweep
3. Validate JLD2 outputs + plotting works
4. Decision point: scale to full sweep or finalize as-is for v1
