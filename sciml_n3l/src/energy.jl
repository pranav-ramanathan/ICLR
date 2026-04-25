"""
Energy functional E(x; α, β, γ) for the No-Three-In-Line continuous relaxation.

E_col   = α Σ_{(i,j,k)∈L} x_i x_j x_k
E_count = -β Σ x_i
E_bin   = γ Σ x_i^2 (1 - x_i)^2
E       = E_col + E_count + E_bin

All ops broadcast/reduce — no mutation, AD-safe (Zygote / ForwardDiff).
"""

using ForwardDiff, Zygote

"""
    energy_col(x, triples, α) -> Real

`triples` may be either a `Vector{NTuple{3,Int}}` (used for analytic / FD paths)
or a 3-tuple of `Vector{Int}` index columns `(is, js, ks)` (preferred for AD
because it lets Zygote handle the entire energy via broadcast + sum, avoiding
per-element loop tracing).
"""
function energy_col(x::AbstractVector, triples::Vector{NTuple{3,Int}}, α::Real)
    s = zero(eltype(x))
    @inbounds for (i, j, k) in triples
        s += x[i] * x[j] * x[k]
    end
    return α * s
end

function energy_col(x::AbstractVector,
                    idx::Tuple{Vector{Int},Vector{Int},Vector{Int}}, α::Real)
    is, js, ks = idx
    return α * sum(x[is] .* x[js] .* x[ks])
end

"""
    triples_to_idx(triples) -> (is, js, ks)

Convert `Vector{NTuple{3,Int}}` to three index vectors for AD-friendly use.
"""
function triples_to_idx(triples::Vector{NTuple{3,Int}})
    n = length(triples)
    is = Vector{Int}(undef, n)
    js = Vector{Int}(undef, n)
    ks = Vector{Int}(undef, n)
    @inbounds for t in 1:n
        is[t], js[t], ks[t] = triples[t]
    end
    return (is, js, ks)
end

"""
    energy_count(x, β) -> Real
"""
energy_count(x::AbstractVector, β::Real) = -β * sum(x)

"""
    energy_bin(x, γ) -> Real

Double-well: minima at x=0 and x=1.
"""
energy_bin(x::AbstractVector, γ::Real) = γ * sum(@. x^2 * (1 - x)^2)

"""
    energy(x, triples, α, β, γ) -> Real

Total energy. Pure function, AD-friendly.

`triples` accepts both `Vector{NTuple{3,Int}}` and `(is, js, ks)` index-vector
tuple (the latter is faster for Zygote/AD on large |L|).
"""
function energy(x::AbstractVector, triples, α::Real, β::Real, γ::Real)
    return energy_col(x, triples, α) + energy_count(x, β) + energy_bin(x, γ)
end

"""
    grad_energy_zygote(x, triples, α, β, γ) -> Vector

Gradient of energy via Zygote reverse-mode AD.
"""
function grad_energy_zygote(x, triples, α, β, γ)
    return Zygote.gradient(z -> energy(z, triples, α, β, γ), x)[1]
end

"""
    grad_energy_fd(x, triples, α, β, γ) -> Vector

Gradient via ForwardDiff. Often more robust inside ODE solvers
when nested with outer Zygote (avoids Zygote-of-Zygote).
"""
function grad_energy_fd(x, triples, α, β, γ)
    return ForwardDiff.gradient(z -> energy(z, triples, α, β, γ), x)
end

"""
    grad_energy_analytic(x, triples, α, β, γ) -> Vector

Hand-derived gradient. Faster than Zygote for very large |L|.
∂E/∂x_k = α Σ_{triples containing k} (product of other two)
        + (-β)
        + γ * 2 x_k (1 - x_k)(1 - 2 x_k)
"""
function grad_energy_analytic(x::AbstractVector{T}, triples::Vector{NTuple{3,Int}},
                              α::Real, β::Real, γ::Real) where {T<:Real}
    g = zeros(T, length(x))
    @inbounds for (i, j, k) in triples
        xi, xj, xk = x[i], x[j], x[k]
        g[i] += α * xj * xk
        g[j] += α * xi * xk
        g[k] += α * xi * xj
    end
    @inbounds for k in eachindex(x)
        xk = x[k]
        g[k] += -β + γ * 2 * xk * (1 - xk) * (1 - 2 * xk)
    end
    return g
end
