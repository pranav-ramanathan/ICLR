"""
Muon optimizer (Momentum Orthogonalized by Newton-Schulz iteration).

Reference: Keller Jordan, "Muon: An optimizer for hidden layers in neural
networks" (2024).

Algorithm per parameter array P with gradient G:

    B  ← β B + G                          (momentum buffer)
    if ndims(P) >= 2:
        U  ← NewtonSchulz_5(B)            (orthogonalize)
        P  ← P − η · √(max(d_out, d_in) / d_min) · U
    else:
        P  ← P − η · B                    (plain SGD-momentum for vectors/scalars)

Newton-Schulz polynomial iteration (a, b, c) = (3.4445, −4.7750, 2.0315),
5 iterations, applied to row-normalized X (Frobenius norm).

This file plugs into Optimisers.jl as a custom `AbstractRule`, so it works
with Optimization.jl through the existing OptimizationOptimisers pathway.
"""

module MuonOpt

using OptimizationOptimisers: Optimisers
using LinearAlgebra

import .Optimisers: AbstractRule, init, apply!

export Muon

"""
    Muon(eta=0.02; beta=0.95, ns_steps=5, ns_a=3.4445, ns_b=-4.7750, ns_c=2.0315)

Hidden-layer optimizer. Use this for ≥2D weight matrices; for 1D / 0D
parameters Muon falls back to plain momentum SGD.
"""
struct Muon{T} <: AbstractRule
    eta::T
    beta::T
    ns_steps::Int
    ns_a::T
    ns_b::T
    ns_c::T
end

function Muon(eta::Real=0.02; beta::Real=0.95, ns_steps::Int=5,
              ns_a::Real=3.4445, ns_b::Real=-4.7750, ns_c::Real=2.0315)
    e, b, a, bb, cc = promote(eta, beta, ns_a, ns_b, ns_c)
    return Muon(e, b, ns_steps, a, bb, cc)
end

# Per-parameter state = momentum buffer of same type/shape.
init(::Muon, p::AbstractArray) = zero(p)
init(::Muon, p) = zero(p)        # for scalars (rare)

"""
    newton_schulz!(X, ns_a, ns_b, ns_c, ns_steps) -> X

In-place quintic Newton-Schulz iteration computing X ≈ orthogonalized version
of input. Operates on the matrix as if rows are vectors. Returns the same X.
"""
function newton_schulz!(X::AbstractMatrix, a::Real, b::Real, c::Real, ns_steps::Int)
    # Normalize so spectral norm < ~1
    nrm = sqrt(sum(abs2, X)) + eps(eltype(X))
    X ./= nrm
    transposed = false
    if size(X, 1) > size(X, 2)
        X = transpose(X) |> Matrix
        transposed = true
    end
    for _ in 1:ns_steps
        A = X * transpose(X)
        B = b .* A .+ c .* (A * A)
        X = a .* X .+ B * X
    end
    return transposed ? Matrix(transpose(X)) : X
end

# 2D parameter: orthogonalize, apply scale, return update direction
function _muon_update(buf::AbstractMatrix, o::Muon)
    U = newton_schulz!(copy(buf), o.ns_a, o.ns_b, o.ns_c, o.ns_steps)
    # Aspect-ratio scaling (Jordan 2024)
    scale = sqrt(max(size(U, 1), size(U, 2)))
    return o.eta .* scale .* U
end

# Reshape ≥3D arrays as (size_1, prod(rest)) matrix for orthogonalization
function _muon_update(buf::AbstractArray, o::Muon)
    if ndims(buf) >= 2
        sh = size(buf)
        flat = reshape(buf, sh[1], prod(sh[2:end]))
        upd = _muon_update(Matrix(flat), o)
        return reshape(upd, sh)
    else
        # 1D / 0D fallback: plain SGD-momentum direction
        return o.eta .* buf
    end
end

# Optimisers.jl rule: returns (new_state, update_to_subtract)
function apply!(o::Muon, state, p, g)
    β = o.beta
    # Update momentum buffer in-place
    @. state = β * state + g
    upd = _muon_update(state, o)
    return state, upd
end

end # module MuonOpt
