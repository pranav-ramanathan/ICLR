using Test
using SciMLN3L

@testset "linear_index" begin
    @test linear_index(1, 1, 4) == 1
    @test linear_index(1, 4, 4) == 4
    @test linear_index(2, 1, 4) == 5
    @test linear_index(4, 4, 4) == 16
end

@testset "is_collinear basic" begin
    @test is_collinear((1, 1), (1, 2), (1, 3))           # horizontal row
    @test is_collinear((1, 1), (2, 1), (3, 1))           # vertical col
    @test is_collinear((1, 1), (2, 2), (3, 3))           # main diag
    @test is_collinear((1, 3), (2, 2), (3, 1))           # anti-diag
    @test !is_collinear((1, 1), (1, 2), (2, 1))          # L-shape
    @test !is_collinear((1, 1), (2, 3), (3, 2))          # arbitrary triangle
end

@testset "compute_collinear_triples small" begin
    # n=3: 8 maximal lines (3 rows, 3 cols, 2 diags). Each contributes C(3,3)=1 triple.
    triples_3 = compute_collinear_triples(3)
    @test length(triples_3) == 8

    # All triples are valid 3-collinear sets
    for (i, j, k) in triples_3
        @test 1 <= i < j < k <= 9
    end

    # n=4: rows (4 lines × C(4,3)=4 triples) = 16
    #       cols (4 lines × 4 triples) = 16
    #       main diag (1 line × 4) = 4
    #       anti-diag (1 line × 4) = 4
    #       2 length-3 diagonals each direction × 4 directions × C(3,3)=1 = 8
    #       knight-style lines (slope ±1/2, ±2/1) of length ≥3 = various
    # Just sanity-check count > 40 and < 200
    triples_4 = compute_collinear_triples(4)
    @test length(triples_4) > 40
    @test length(triples_4) < 200
end

@testset "load_or_compute_triples cache" begin
    cache_dir = mktempdir()
    a = SciMLN3L.load_or_compute_triples(4; cache_dir=cache_dir)
    b = SciMLN3L.load_or_compute_triples(4; cache_dir=cache_dir)
    @test a == b
    @test isfile(joinpath(cache_dir, "triples_n4.jld2"))
end

@testset "grid_lines" begin
    lines = grid_lines(3)
    # Each line has length ≥ 3
    @test all(length(l) >= 3 for l in lines)
    # rows + cols + 2 diags = 8 lines on 3x3
    @test length(lines) == 8
end
