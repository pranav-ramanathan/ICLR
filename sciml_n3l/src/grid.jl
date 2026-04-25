"""
Grid utilities: collinear-triple precomputation for n×n integer lattice.
"""

using JLD2

linear_index(i::Int, j::Int, n::Int) = (i - 1) * n + j

"""
    is_collinear((x1,y1), (x2,y2), (x3,y3)) -> Bool

Triangle-area test. Three lattice points collinear iff
x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2) == 0.
"""
@inline function is_collinear(p1::Tuple{Int,Int}, p2::Tuple{Int,Int}, p3::Tuple{Int,Int})
    (x1, y1) = p1
    (x2, y2) = p2
    (x3, y3) = p3
    return x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2) == 0
end

"""
    compute_collinear_triples(n::Int) -> Vector{NTuple{3,Int}}

Returns all collinear triples on n×n grid as triples of LINEAR indices
(1-based, row-major). |L| = O(n^3).
"""
function compute_collinear_triples(n::Int)
    coords = [(i, j) for i in 1:n for j in 1:n]
    N = length(coords)
    triples = NTuple{3,Int}[]
    @inbounds for a in 1:(N - 2)
        p1 = coords[a]
        for b in (a + 1):(N - 1)
            p2 = coords[b]
            for c in (b + 1):N
                p3 = coords[c]
                if is_collinear(p1, p2, p3)
                    i1 = (p1[1] - 1) * n + p1[2]
                    i2 = (p2[1] - 1) * n + p2[2]
                    i3 = (p3[1] - 1) * n + p3[2]
                    push!(triples, (i1, i2, i3))
                end
            end
        end
    end
    return triples
end

"""
    load_or_compute_triples(n::Int; cache_dir) -> Vector{NTuple{3,Int}}

JLD2-cached wrapper. Stores under `cache_dir/triples_n{n}.jld2`.
"""
function load_or_compute_triples(n::Int; cache_dir::String=joinpath(@__DIR__, "..", ".cache"))
    isdir(cache_dir) || mkpath(cache_dir)
    f = joinpath(cache_dir, "triples_n$(n).jld2")
    if isfile(f)
        return JLD2.load(f, "triples")::Vector{NTuple{3,Int}}
    end
    triples = compute_collinear_triples(n)
    JLD2.save(f, "triples", triples)
    return triples
end

"""
    grid_lines(n::Int) -> Vector{Vector{Int}}

All maximal collinear lines on the n×n grid as vectors of linear indices.
Used by `local_repair`.
"""
function grid_lines(n::Int)
    coords = [(i, j) for i in 1:n for j in 1:n]
    lines = Set{Vector{Int}}()
    for a in 1:length(coords) - 1
        for b in (a + 1):length(coords)
            (x1, y1) = coords[a]
            (x2, y2) = coords[b]
            members = Int[]
            for k in 1:length(coords)
                (xk, yk) = coords[k]
                if x1 * (y2 - yk) + x2 * (yk - y1) + xk * (y1 - y2) == 0
                    push!(members, (xk - 1) * n + yk)
                end
            end
            if length(members) >= 3
                sort!(members)
                push!(lines, members)
            end
        end
    end
    return collect(lines)
end
