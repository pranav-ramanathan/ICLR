"""
Bootcamp-style SciML No-Three-In-Line solver.

Mirrors the structure of the bootcamp UDE examples
(/Users/pranavr/Developer/Prep/ML_Bootcamp/bootcamp/UDEs/epidemiology.jl,
LotkaVolterra.jl): top-level globals, inline OptimizationProblem,
single ODE problem reused via `remake`, two-stage ADAM → LBFGS.

Difference from the original `solve_n.jl`: no call into `train!` —
all training logic is at module scope so intermediate state is
inspectable from the REPL.

Usage:
    cd sciml_n3l
    N=8  ITERS=200 julia --project=. scripts/solve_bootcamp.jl
    N=10 ITERS=500 julia --project=. scripts/solve_bootcamp.jl
    N=12 ITERS=500 LBFGS=200 LR=0.005 B=8 R=20 julia --project=. scripts/solve_bootcamp.jl

Env vars: N, ITERS, LBFGS, T, LR, B, R, SEED, MODE (gf|node), HIDDEN, DEPTH
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L                      # for energy, grid, discretize, helpers only
using Lux, ComponentArrays
using OrdinaryDiffEq, SciMLSensitivity
using Optimization, OptimizationOptimisers, OptimizationOptimJL, LineSearches
using Random, StableRNGs, Statistics, Printf, LinearAlgebra
using Zygote

# ---------------------------------------------------------------- 1. Setup
const N      = parse(Int,     get(ENV, "N",      "8"))
const ITERS  = parse(Int,     get(ENV, "ITERS",  "200"))
const LBFGS  = parse(Int,     get(ENV, "LBFGS",  "0"))
const T      = parse(Float64, get(ENV, "T",      "5.0"))
const LR     = parse(Float64, get(ENV, "LR",     "0.01"))
const B      = parse(Int,     get(ENV, "B",      "4"))
const R      = parse(Int,     get(ENV, "R",      "5"))
const SEED   = parse(Int,     get(ENV, "SEED",   "1234"))
const MODE   = Symbol(get(ENV, "MODE",   "gf"))      # :gf or :node
const HIDDEN = parse(Int, get(ENV, "HIDDEN", "64"))
const DEPTH  = parse(Int, get(ENV, "DEPTH",  "2"))

println("=" ^ 70)
@printf("SciML-N3L (bootcamp style) | n=%d MODE=%s ITERS=%d LBFGS=%d T=%.1f LR=%.4f B=%d R=%d SEED=%d\n",
        N, MODE, ITERS, LBFGS, T, LR, B, R, SEED)
println("=" ^ 70)

const Nv = N * N
const rng = StableRNG(SEED)

# ---------------------------------------------------------------- 2. Pre-compute
println("\n[1] Pre-compute collinear triples and maximal lines...")
t0 = time()
const TRIPLES = compute_collinear_triples(N)
const LINES   = grid_lines(N)
@printf("    |L|=%d triples, %d lines  (%.2fs)\n", length(TRIPLES), length(LINES), time()-t0)

f64(model) = Lux.f64(model)

# ---------------------------------------------------------------- 3. (Optional) Neural correction
if MODE === :node
    layers = Any[Lux.Dense(Nv, HIDDEN, tanh)]
    for _ in 1:(DEPTH - 1)
        push!(layers, Lux.Dense(HIDDEN, HIDDEN, tanh))
    end
    push!(layers, Lux.Dense(HIDDEN, Nv))
    const NN_corr = Lux.Chain(layers...) |> f64
    p_nn, st_nn = Lux.setup(rng, NN_corr)
    const _st = st_nn

    p0_vec = (α=5.0, β=1.0, γ=2.0, θ=p_nn)
    p0_vec = ComponentArray{Float64}(p0_vec)
    println("\n[2] Built MLP correction g_θ : ℝ^$Nv → ℝ^$Nv (hidden=$HIDDEN, depth=$DEPTH)")
else
    p0_vec = (α=5.0, β=1.0, γ=2.0)
    p0_vec = ComponentArray{Float64}(p0_vec)
    println("\n[2] Pure gradient flow (no neural correction)")
end

# ---------------------------------------------------------------- 4. Top-level RHS
# Sigmoid-wrapped: state z ∈ ℝ^Nv, x = σ(z) ∈ (0,1)^Nv. Bounded by construction.
function dxdt_pred!(du, z, p, t)
    α = p.α
    β = p.β
    γ = p.γ
    x = @. 1 / (1 + exp(-z))
    gx = SciMLN3L.grad_energy_fd(x, TRIPLES, α, β, γ)
    if MODE === :node
        correction, _ = NN_corr(z, p.θ, _st)
        @. du = -x * (1 - x) * gx + correction
    else
        @. du = -x * (1 - x) * gx
    end
    return nothing
end

const z0_template = zeros(Nv)
const tspan = (0.0, T)
const prob_pred = ODEProblem{true}(dxdt_pred!, z0_template, tspan)

# ---------------------------------------------------------------- 5. Adjoint solve
# Pick sensealg by parameter count:
#   GF   (3 params)        → ForwardDiffSensitivity (cheap forward sensitivity)
#   NODE (thousands)       → InterpolatingAdjoint + ReverseDiffVJP (reverse-mode)
const _SENSE = MODE === :node ?
    InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)) :
    ForwardDiffSensitivity()

function predict_adjoint(θ, x0)
    z0 = to_z(x0)
    sol = solve(remake(prob_pred; u0 = z0, p = θ),
                Tsit5();
                saveat = T,
                abstol = 1e-6, reltol = 1e-6,
                sensealg = _SENSE)
    return Array(sol)
end

# ---------------------------------------------------------------- 6. Loss
function loss_adjoint(θ)
    s = zero(Float64)
    @inbounds for _ in 1:B
        x0 = rand(rng, Nv)
        z_arr = predict_adjoint(θ, x0)         # (Nv, n_save) ; we save once at T
        zT = z_arr[:, end]
        xT = @. 1 / (1 + exp(-zT))
        s += energy(xT, TRIPLES, θ.α, θ.β, θ.γ)
    end
    return s / B
end

# ---------------------------------------------------------------- 7. Callback
iter = 0
losses = Float64[]
function callback(state, l)
    global iter
    iter += 1
    push!(losses, l)
    if iter % max(1, ITERS ÷ 20) == 0
        @printf("    [iter %4d] loss = %.6f\n", iter, l)
    end
    return false
end

# ---------------------------------------------------------------- 8. Optimize
println("\n[3] Stage-1: ADAM($(LR)) for $ITERS iterations")
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss_adjoint(x), adtype)
optprob = Optimization.OptimizationProblem(optf, p0_vec)

t_train = time()
res1 = Optimization.solve(optprob, OptimizationOptimisers.Adam(LR);
                          callback = callback, maxiters = ITERS)
@printf("    ADAM time: %.1fs   final loss = %.6f\n", time() - t_train, losses[end])

p_after = res1.u
if LBFGS > 0
    println("\n[3b] Stage-2: LBFGS for $LBFGS iterations")
    iter = 0
    t_lb = time()
    optprob2 = Optimization.OptimizationProblem(optf, p_after)
    res2 = try
        Optimization.solve(optprob2, LBFGS(linesearch = BackTracking());
                           callback = callback, maxiters = LBFGS)
    catch err
        @warn "LBFGS failed; using ADAM result" exception=(err, catch_backtrace())
        res1
    end
    p_after = res2.u
    @printf("    LBFGS time: %.1fs   final loss = %.6f\n", time() - t_lb, losses[end])
end

@printf("\n    trained params:  α=%.4f  β=%.4f  γ=%.4f\n", p_after.α, p_after.β, p_after.γ)

# ---------------------------------------------------------------- 9. Evaluate
println("\n[4] Evaluate on $R random initial conditions...")
results = NamedTuple[]
let best_pts = -1, best_feas = false, best_grid = nothing
    for r in 1:R
        x0 = rand(rng, Nv)
        z_arr = predict_adjoint(p_after, x0)
        zT = z_arr[:, end]
        xT = @. 1 / (1 + exp(-zT))
        g_thr = threshold(xT, 0.5)
        g_rep = local_repair(g_thr, LINES)
        feas  = is_feasible(g_rep, TRIPLES)
        pts   = count(g_rep)
        push!(results, (run=r, pts_thr=count(g_thr), pts_repaired=pts, feasible=feas))
        if feas && pts > best_pts
            best_pts = pts; best_feas = true; best_grid = g_rep
        elseif !best_feas && pts > best_pts
            best_pts = pts; best_grid = g_rep
        end
    end

    println("\n    per-run results:")
    for r in results
        @printf("      run %d:  thr=%2d  →  repaired=%2d   feasible=%s\n",
                r.run, r.pts_thr, r.pts_repaired, r.feasible)
    end
    n_feas = count(r -> r.feasible, results)
    @printf("\n    feasibility rate:           %d/%d (%.0f%%)\n", n_feas, R, 100 * n_feas / R)
    @printf("    best feasible point count:  %d\n", best_feas ? best_pts : 0)

    println("\n[5] Best grid found ($N×$N, X=point, ·=empty):")
    @printf("    points = %d   feasible = %s\n", count(best_grid), best_feas)
    println()
    mat = reshape(BitArray(best_grid), N, N)
    for i in 1:N
        print("    ")
        for j in 1:N
            print(mat[i, j] ? " X " : " · ")
        end
        println()
    end

    known_optima = Dict(
        2=>4, 3=>6, 4=>8, 5=>10, 6=>12, 7=>14, 8=>16, 9=>18, 10=>20,
        11=>22, 12=>22, 13=>24, 14=>26, 15=>28, 16=>30, 17=>32, 18=>32,
        19=>34, 20=>36,
    )
    opt = get(known_optima, N, nothing)
    if opt !== nothing
        pct = best_feas ? round(100 * best_pts / opt, digits=1) : 0.0
        @printf("\n[6] vs known optimum: %d / %d  (%.1f%%)\n",
                best_feas ? best_pts : 0, opt, pct)
    else
        println("\n[6] No reference optimum recorded for n=$N")
    end
end

println()
println("=" ^ 70)
println("Done.")
