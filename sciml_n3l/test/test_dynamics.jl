using Test
using SciMLN3L
using OrdinaryDiffEq, ComponentArrays, Random

@testset "GF energy decreases" begin
    n = 4
    N = n*n
    triples = compute_collinear_triples(n)
    rhs! = make_gf_rhs(triples)
    p = ComponentVector(α=5.0, β=1.0, γ=2.0)
    rng = MersenneTwister(99)
    x0 = rand(rng, N)
    E0 = energy(x0, triples, p.α, p.β, p.γ)
    xT = predict(rhs!, x0, (0.0, 5.0), p; saveat=5.0)[:, end]
    ET = energy(xT, triples, p.α, p.β, p.γ)
    @test ET < E0
end

@testset "GF reaches near-binary state" begin
    # Binary regularizer should push values away from 0.5
    n = 3
    N = n*n
    triples = compute_collinear_triples(n)
    rhs! = make_gf_rhs(triples)
    p = ComponentVector(α=5.0, β=1.0, γ=2.0)
    x0 = fill(0.5, N) .+ 0.01 .* randn(MersenneTwister(1), N)
    xT = predict(rhs!, x0, (0.0, 10.0), p; saveat=10.0)[:, end]
    # Most values pushed toward 0 or 1
    near_binary = sum(@. (xT < 0.2) | (xT > 0.8))
    @test near_binary >= div(N, 2)
end

@testset "NODE RHS callable" begin
    n = 3
    N = n*n
    rng = MersenneTwister(7)
    triples = compute_collinear_triples(n)
    nn, ps, st = build_nn(N; hidden=16, depth=2, rng=rng)
    rhs! = make_node_rhs(triples, nn, st)
    p = ComponentVector(α=5.0, β=1.0, γ=2.0, θ=ComponentVector(ps))
    x0 = rand(rng, N)
    du = similar(x0)
    rhs!(du, x0, p, 0.0)
    @test all(isfinite, du)
end
