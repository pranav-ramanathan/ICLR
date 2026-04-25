"""
Quick smoke test: verify the package loads, energy + gradient work, and a
single GF integration completes on a tiny grid.

Usage:
    julia --project=. scripts/smoke.jl
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L
using ComponentArrays, Random

println("=== Smoke test ===")

n = 4
N = n*n
println("n = $n, N = $N")

println("[1] Loading collinear triples...")
triples = compute_collinear_triples(n)
lines = grid_lines(n)
println("    |L| = $(length(triples)) triples; $(length(lines)) lines")

println("[2] Energy + gradient on random state...")
rng = MersenneTwister(42)
x = rand(rng, N)
α, β, γ = 5.0, 1.0, 2.0
E = energy(x, triples, α, β, γ)
g = grad_energy_analytic(x, triples, α, β, γ)
println("    E = $E, ||∇E|| = $(sqrt(sum(g.^2)))")

println("[3] Compare ForwardDiff vs analytic...")
g_fd = grad_energy_fd(x, triples, α, β, γ)
println("    max |g_fd - g_ana| = $(maximum(abs.(g_fd - g)))")

println("[4] Integrate GF dynamics, n=$n, T=5.0...")
rhs! = make_gf_rhs(triples)
p = ComponentVector(α=α, β=β, γ=γ)
x0 = rand(rng, N)
E0 = energy(x0, triples, α, β, γ)
xT = predict(rhs!, x0, (0.0, 5.0), p; saveat=5.0)[:, end]
ET = energy(xT, triples, α, β, γ)
println("    E0 = $E0  →  ET = $ET   (decrease: $(E0 - ET))")

println("[5] Discretize + check feasibility...")
gd = discretize(xT, triples, lines; τ=0.5, repair=true)
println("    feasible = $(is_feasible(gd, triples)), points = $(count(gd))")

println("[6] NODE RHS sanity check...")
nn, ps, st = build_nn(N; hidden=16, depth=2, rng=rng)
rhs_n! = make_node_rhs(triples, nn, st)
p_n = ComponentVector(α=α, β=β, γ=γ, θ=ComponentVector(ps))
du = similar(x0)
rhs_n!(du, x0, p_n, 0.0)
println("    NODE RHS: max |du| = $(maximum(abs.(du)))")

println("\n=== Smoke OK ===")
