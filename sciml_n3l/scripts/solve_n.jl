"""
Solve a single No-Three-In-Line instance and print the resulting grid.

Usage:
    cd sciml_n3l
    N=8  julia --project=. scripts/solve_n.jl
    N=10 ITERS=50 julia --project=. scripts/solve_n.jl
    N=12 ITERS=100 T=5.0 LR=0.01 B=4 R=20 julia --project=. scripts/solve_n.jl

Env vars:
  N      - grid size (default 8)
  ITERS  - ADAM iterations (default 30)
  T      - ODE terminal time (default 5.0)
  LR     - learning rate (default 0.01)
  B      - batch size for training (default 4)
  R      - eval trajectories (default 5)
  SEED   - random seed (default 1234)

Reports:
  * |L| triples, training time, loss curve
  * Best-of-R grid with point count and feasibility
  * Visual grid printout (X = active, · = empty)
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L
using ComponentArrays, Random, StableRNGs, Statistics, Printf

const N      = parse(Int,     get(ENV, "N",     "8"))
const ITERS  = parse(Int,     get(ENV, "ITERS", "30"))
const T      = parse(Float64, get(ENV, "T",     "5.0"))
const LR     = parse(Float64, get(ENV, "LR",    "0.01"))
const B      = parse(Int,     get(ENV, "B",     "4"))
const R      = parse(Int,     get(ENV, "R",     "5"))
const SEED   = parse(Int,     get(ENV, "SEED",  "1234"))

println("=" ^ 60)
println("SciML-N3L solver | n=$N  ITERS=$ITERS  T=$T  LR=$LR  B=$B  R=$R  SEED=$SEED")
println("=" ^ 60)

rng = StableRNG(SEED)
Nv = N * N

println("\n[1] Precompute collinear triples + maximal lines...")
t0 = time()
triples = compute_collinear_triples(N)
lines = grid_lines(N)
@printf("    |L| = %d triples, %d lines  (%.2fs)\n", length(triples), length(lines), time()-t0)

println("\n[2] Build sigmoid-wrapped GF dynamics + initial parameters")
rhs! = make_gf_rhs_sigmoid(triples)
p0 = ComponentVector(α=5.0, β=1.0, γ=2.0)

sample_batch_fn = function (r)
    (x0=[rand(r, Nv) for _ in 1:B],)
end

println("\n[3] Train ($(ITERS) ADAM iters)...")
t_train = time()
p_trained, losses = train!(p0, rhs!, sample_batch_fn, T, triples;
                           adam_iters=ITERS, lbfgs_iters=0, lr=LR,
                           verbose=true, log_every=max(1, ITERS÷10),
                           rng=rng, wrap_sigmoid=true)
@printf("    train time: %.1fs\n", time() - t_train)
@printf("    loss: %.4f → %.4f\n", losses[1], losses[end])
@printf("    params: α=%.4f β=%.4f γ=%.4f\n", p_trained.α, p_trained.β, p_trained.γ)

println("\n[4] Evaluate on $R random initial conditions...")
all_results = NamedTuple[]
best_grid, best_pts, best_feas = let bg=nothing, bp=-1, bf=false
    for r in 1:R
        x0 = rand(rng, Nv)
        z0 = to_z(x0)
        zT = predict(rhs!, z0, (0.0, T), p_trained; saveat=T)[:, end]
        xT = from_z(zT)
        g_thr = threshold(xT, 0.5)
        g_rep = local_repair(g_thr, lines)
        feas = is_feasible(g_rep, triples)
        pts = count(g_rep)
        push!(all_results, (run=r, pts_thr=count(g_thr), pts_repaired=pts, feasible=feas))
        if feas && pts > bp
            bp = pts; bf = true; bg = g_rep
        elseif !bf && pts > bp
            bp = pts; bg = g_rep
        end
    end
    (bg, bp, bf)
end

println("\n    per-run results:")
for r in all_results
    @printf("      run %d: thr=%d pts → repaired=%d  feasible=%s\n",
            r.run, r.pts_thr, r.pts_repaired, r.feasible)
end

n_feas = count(r -> r.feasible, all_results)
@printf("\n    feasibility rate: %d/%d (%.0f%%)\n", n_feas, R, 100 * n_feas / R)
@printf("    best feasible point count: %d\n", best_feas ? best_pts : 0)

println("\n[5] Best grid found ($N×$N, X=point, ·=empty):")
println("    points = $(count(best_grid))   feasible = $best_feas")
println()
mat = reshape(BitArray(best_grid), N, N)
for i in 1:N
    print("    ")
    for j in 1:N
        print(mat[i, j] ? " X " : " · ")
    end
    println()
end

# Known optima from OEIS A000769 for reference
known_optima = Dict(
    2=>4, 3=>6, 4=>8, 5=>10, 6=>12, 7=>14, 8=>16, 9=>18, 10=>20,
    11=>22, 12=>22, 13=>24, 14=>26, 15=>28, 16=>30, 17=>32, 18=>32,
    19=>34, 20=>36,
)
opt = get(known_optima, N, nothing)
if opt !== nothing
    pct = best_feas ? round(100 * best_pts / opt, digits=1) : 0.0
    @printf("\n[6] vs known optimum: %d / %d (%.1f%% of best known)\n",
            best_feas ? best_pts : 0, opt, pct)
else
    println("\n[6] No reference optimum recorded for n=$N")
end

println()
println("=" ^ 60)
println("Done.")
