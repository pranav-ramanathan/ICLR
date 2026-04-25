using Test
using SciMLN3L
using Random

@testset "energy components positivity" begin
    n = 4
    triples = compute_collinear_triples(n)
    rng = MersenneTwister(42)
    x = rand(rng, n*n)
    α, β, γ = 5.0, 1.0, 2.0
    @test SciMLN3L.energy_col(x, triples, α) >= 0
    @test SciMLN3L.energy_count(x, β) <= 0           # reward → negative
    @test SciMLN3L.energy_bin(x, γ) >= 0
end

@testset "energy on extreme states" begin
    n = 3
    triples = compute_collinear_triples(n)
    α, β, γ = 5.0, 1.0, 2.0
    # All-zero: only count=0, bin=0, col=0 → 0
    @test isapprox(energy(zeros(9), triples, α, β, γ), 0.0; atol=1e-10)
    # All-one: col = α*8, count = -β*9, bin = 0
    @test isapprox(energy(ones(9), triples, α, β, γ), α*8 - β*9; atol=1e-10)
    # All-half: each x²(1-x)² = (0.25)²=1/16; bin = γ*9/16
    e_half = energy(fill(0.5, 9), triples, α, β, γ)
    expected = α * 8 * 0.5^3 + (-β * 4.5) + γ * 9 * (0.5^2) * (0.5^2)
    @test isapprox(e_half, expected; atol=1e-10)
end

@testset "Zygote vs analytic gradient" begin
    n = 4
    triples = compute_collinear_triples(n)
    rng = MersenneTwister(7)
    x = rand(rng, n*n)
    α, β, γ = 5.0, 1.0, 2.0
    g_zyg = grad_energy_zygote(x, triples, α, β, γ)
    g_ana = grad_energy_analytic(x, triples, α, β, γ)
    @test isapprox(g_zyg, g_ana; atol=1e-10)
end

@testset "ForwardDiff vs analytic gradient" begin
    n = 4
    triples = compute_collinear_triples(n)
    rng = MersenneTwister(11)
    x = rand(rng, n*n)
    α, β, γ = 5.0, 1.0, 2.0
    g_fd  = grad_energy_fd(x, triples, α, β, γ)
    g_ana = grad_energy_analytic(x, triples, α, β, γ)
    @test isapprox(g_fd, g_ana; atol=1e-10)
end

@testset "Gradient vs central finite difference" begin
    n = 3
    triples = compute_collinear_triples(n)
    rng = MersenneTwister(13)
    x = rand(rng, n*n)
    α, β, γ = 5.0, 1.0, 2.0
    g = grad_energy_analytic(x, triples, α, β, γ)
    h = 1e-6
    for k in 1:length(x)
        xp = copy(x); xp[k] += h
        xm = copy(x); xm[k] -= h
        ep = energy(xp, triples, α, β, γ)
        em = energy(xm, triples, α, β, γ)
        gk = (ep - em) / (2 * h)
        @test isapprox(g[k], gk; atol=1e-4)
    end
end
