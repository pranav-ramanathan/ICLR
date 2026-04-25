"""
Tiny training pipeline smoke test: n=4 GF, B=2, ADAM=20 iters.
Verifies AD stack works end-to-end before bigger sweeps.
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L
using ComponentArrays, Random, StableRNGs

println("=== Train smoke (n=6 GF, ADAM=10, T=1.0) ===")

n = 6
N = n*n
T = 1.0
B = 2
rng = StableRNG(7)

triples = compute_collinear_triples(n)
println("|L| = $(length(triples))")

rhs! = make_gf_rhs(triples)
p0 = ComponentVector(α=5.0, β=1.0, γ=2.0)

sample_batch_fn = function (r)
    (x0=[rand(r, N) for _ in 1:B],)
end

println("Starting training (this is the first AD compile, may take 1-3 min)...")
t0 = time()
p_trained, losses = train!(p0, rhs!, sample_batch_fn, T, triples;
                           adam_iters=10, lbfgs_iters=0, lr=0.01,
                           verbose=true, log_every=1, rng=rng)
println("Train time: $(round(time() - t0, digits=1))s")
println("Initial loss: $(losses[1])")
println("Final loss:   $(losses[end])")
println("Trained params: α=$(p_trained.α) β=$(p_trained.β) γ=$(p_trained.γ)")
println("=== Train smoke OK ===")
