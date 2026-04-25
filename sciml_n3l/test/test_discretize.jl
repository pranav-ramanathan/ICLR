using Test
using SciMLN3L
using Random

@testset "threshold" begin
    x = [0.1, 0.4, 0.5, 0.6, 0.9]
    g = threshold(x, 0.5)
    @test g == BitVector([false, false, true, true, true])
    g2 = threshold(x, 0.7)
    @test g2 == BitVector([false, false, false, false, true])
end

@testset "count_violating_triples" begin
    triples = [(1, 2, 3), (2, 3, 4)]
    g_all = BitVector([true, true, true, true])
    @test count_violating_triples(g_all, triples) == 2
    g_one = BitVector([true, true, true, false])
    @test count_violating_triples(g_one, triples) == 1
    g_none = BitVector([false, false, false, false])
    @test count_violating_triples(g_none, triples) == 0
end

@testset "is_feasible" begin
    triples = [(1, 2, 3)]
    @test is_feasible(BitVector([true, true, false]), triples)
    @test !is_feasible(BitVector([true, true, true]), triples)
end

@testset "local_repair always feasible" begin
    n = 4
    triples = compute_collinear_triples(n)
    lines = grid_lines(n)
    rng = MersenneTwister(101)
    for trial in 1:20
        # Start with a random near-full configuration
        g = BitVector(rand(rng, Bool, n*n))
        repaired = local_repair(g, lines)
        @test count_violating_triples(repaired, triples) == 0
        # Repair monotone: cannot add cells
        @test all(.!repaired .| g)
    end
end

@testset "local_repair idempotent on feasible input" begin
    n = 4
    lines = grid_lines(n)
    triples = compute_collinear_triples(n)
    g = BitVector([false for _ in 1:(n*n)])
    g[1] = true; g[2] = true   # only two points → trivially feasible
    repaired = local_repair(g, lines)
    @test repaired == g
end

@testset "discretize end-to-end" begin
    n = 4
    triples = compute_collinear_triples(n)
    lines = grid_lines(n)
    rng = MersenneTwister(202)
    xT = rand(rng, n*n)
    g = discretize(xT, triples, lines; τ=0.5, repair=true)
    @test is_feasible(g, triples)
    g2 = discretize(xT, triples, lines; τ=0.5, repair=false)
    @test g2 == threshold(xT, 0.5)
end
