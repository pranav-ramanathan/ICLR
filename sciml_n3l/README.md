# SciML-N3L

Scientific Machine Learning approach to the **No-Three-In-Line** problem: place
points on an n×n integer grid so no three lie on a line.

Implements the formulation in `Pranav_Sciml_Approach.pdf`:

- Continuous relaxation x_ij ∈ [0,1]
- Energy E = E_col + E_count + E_bin
- Two dynamics:
  - **SciML-GF**: pure gradient flow `dx/dt = -∇E`
  - **SciML-NODE**: physics-informed Neural ODE `dx/dt = -∇E + g_θ(x,t)`
- Threshold + greedy local repair → discrete configuration

## Layout

```
sciml_n3l/
  src/
    SciMLN3L.jl      # top-level module
    grid.jl          # collinear-triple precompute (cached via JLD2)
    energy.jl        # E_col, E_count, E_bin (Zygote / ForwardDiff / analytic)
    discretize.jl    # threshold + greedy local repair
    metrics.jl       # feasible rate, point count, best-of-R
    dynamics.jl      # GF + NODE ODE RHS, MLP correction
    train.jl         # ADAM → LBFGS pipeline, energy + teacher loss
    experiment.jl    # n-sweep runner, JLD2 dumps
  scripts/
    smoke.jl         # quickest end-to-end check
    run_gf.jl        # SciML-GF sweep
    run_node.jl      # SciML-NODE sweep
    plot_results.jl  # build REPORT.md + plots
  test/
    runtests.jl
    test_collinear.jl
    test_energy_grad.jl
    test_discretize.jl
    test_dynamics.jl
  results/           # JLD2 outputs
  .cache/            # cached collinear triples per n
```

## Quick start

```bash
cd sciml_n3l
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/smoke.jl
julia --project=. test/runtests.jl
```

Sweep:

```bash
SCIML_NS='[8,10,12]' SCIML_R=20 julia --project=. scripts/run_gf.jl
SCIML_NS='[8,10,12]' SCIML_R=20 julia --project=. scripts/run_node.jl
julia --project=. scripts/plot_results.jl
```

Env vars: `SCIML_NS`, `SCIML_R`, `SCIML_ADAM_ITERS`, `SCIML_LBFGS_ITERS`,
`SCIML_T`, `SCIML_B`.
