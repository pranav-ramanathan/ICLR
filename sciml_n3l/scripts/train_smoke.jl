"""
Tiny training pipeline smoke test (sigmoid-wrapped GF, n=6, B=2).

Sigmoid wrap: integrate ODE in unconstrained logit space z, where x=σ(z)∈(0,1)
by construction. Eliminates the runaway count-term blowup observed in raw
x-space gradient flow.
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L
using ComponentArrays, Random, StableRNGs

println("=== Train smoke (n=8 GF + sigmoid wrap, ADAM=10, T=5.0) ===")

n = 8
N = n * n
T = 5.0
B = 2
rng = StableRNG(7)

triples = compute_collinear_triples(n)
println("|L| = $(length(triples))")

# Sigmoid-wrapped RHS — integrate in z = logit(x); x bounded to (0,1).
rhs! = make_gf_rhs_sigmoid(triples)
p0 = ComponentVector(α=5.0, β=1.0, γ=2.0)

sample_batch_fn = function (r)
    (x0=[rand(r, N) for _ in 1:B],)
end

println("Starting training (first AD compile may take 1-3 min)...")
t0 = time()
p_trained, losses = train!(p0, rhs!, sample_batch_fn, T, triples;
                           adam_iters=10, lbfgs_iters=0, lr=0.01,
                           verbose=true, log_every=1, rng=rng,
                           wrap_sigmoid=true)
println("Train time: $(round(time() - t0, digits=1))s")
println("Initial loss: $(losses[1])")
println("Final loss:   $(losses[end])")
println("Trained params: α=$(p_trained.α) β=$(p_trained.β) γ=$(p_trained.γ)")

# Verify final state stays in (0, 1)
x0_test = rand(rng, N)
z0_test = to_z(x0_test)
zT = predict(rhs!, z0_test, (0.0, T), p_trained; saveat=T)[:, end]
xT = from_z(zT)
println("\nFinal-state diagnostics:")
println("  min(xT) = $(minimum(xT))   max(xT) = $(maximum(xT))")
println("  count(xT >= 0.5) = $(count(xT .>= 0.5))")

println("=== Train smoke OK ===")
