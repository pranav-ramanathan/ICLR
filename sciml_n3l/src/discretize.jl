"""
Discretization: threshold continuous solution + greedy local repair.
"""

"""
    threshold(xT, τ=0.5) -> BitVector

Elementwise: 1 if x ≥ τ else 0.
"""
threshold(xT::AbstractVector{<:Real}, τ::Real=0.5) = BitVector(xT .>= τ)

"""
    count_violating_triples(grid, triples) -> Int

Number of collinear triples with all three cells active.
"""
function count_violating_triples(grid::AbstractVector{Bool}, triples::Vector{NTuple{3,Int}})
    c = 0
    @inbounds for (i, j, k) in triples
        if grid[i] & grid[j] & grid[k]
            c += 1
        end
    end
    return c
end

"""
    is_feasible(grid, triples) -> Bool
"""
is_feasible(grid::AbstractVector{Bool}, triples::Vector{NTuple{3,Int}}) =
    count_violating_triples(grid, triples) == 0

"""
    local_repair(grid, lines) -> BitVector

Greedy: while any line has ≥3 active cells, deactivate the cell that participates
in the most violating lines. Ties broken arbitrarily. Output guaranteed feasible.
"""
function local_repair(grid::AbstractVector{Bool}, lines::Vector{Vector{Int}})
    g = BitVector(grid)
    while true
        violating = Int[]
        violating_idx = Int[]
        for (li, line) in enumerate(lines)
            active = sum(@view g[line])
            if active >= 3
                push!(violating_idx, li)
            end
        end
        isempty(violating_idx) && return g

        # Score each active cell by how many violating lines it lies on
        score = Dict{Int,Int}()
        for li in violating_idx
            for cell in lines[li]
                if g[cell]
                    score[cell] = get(score, cell, 0) + 1
                end
            end
        end
        # Deactivate top-scoring cell
        best_cell = argmax(score)
        g[best_cell] = false
    end
end

"""
    discretize(xT, triples, lines; τ=0.5, repair=true) -> BitVector
"""
function discretize(
    xT::AbstractVector{<:Real},
    triples::Vector{NTuple{3,Int}},
    lines::Vector{Vector{Int}};
    τ::Real=0.5,
    repair::Bool=true,
)
    g = threshold(xT, τ)
    if repair
        g = local_repair(g, lines)
    end
    return g
end
