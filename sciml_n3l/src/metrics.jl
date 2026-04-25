"""
Metrics for evaluating SciML-N3L runs.
"""

using Statistics

"""
    feasible_rate(results) -> Float64

Fraction of trajectories where the discrete grid has zero collinear triples.
`results` is a Vector of NamedTuples with field `:feasible::Bool`.
"""
feasible_rate(results::AbstractVector) = mean(r.feasible for r in results)

"""
    point_count(grid::BitVector) -> Int

Number of active cells.
"""
point_count(grid::AbstractVector{Bool}) = count(grid)

"""
    avg_points(results) -> Float64
    avg_points_feasible_only(results) -> Float64
"""
avg_points(results::AbstractVector) = mean(r.points for r in results)

function avg_points_feasible_only(results::AbstractVector)
    feas = filter(r -> r.feasible, results)
    isempty(feas) && return NaN
    return mean(r.points for r in feas)
end

"""
    best_of_R(results) -> Int

Maximum feasible point count across the batch (0 if none feasible).
"""
function best_of_R(results::AbstractVector)
    feas = filter(r -> r.feasible, results)
    isempty(feas) && return 0
    return maximum(r.points for r in feas)
end

"""
    summarize(results) -> NamedTuple

One-line summary across a batch.
"""
function summarize(results::AbstractVector)
    return (
        n_runs = length(results),
        feasible_rate = feasible_rate(results),
        avg_points = avg_points(results),
        avg_points_feasible = avg_points_feasible_only(results),
        best_of_R = best_of_R(results),
    )
end

"""
    @timed_run expr -> (value, elapsed_seconds)

Convenience timer wrapper.
"""
macro timed_run(ex)
    quote
        local t0 = time()
        local v = $(esc(ex))
        local t1 = time()
        (v, t1 - t0)
    end
end
