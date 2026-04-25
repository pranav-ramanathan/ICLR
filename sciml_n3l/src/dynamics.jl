"""
ODE vector fields for SciML-N3L.

SciML-GF:   dx/dt = -∇E(x; α, β, γ)
SciML-NODE: dx/dt = -∇E(x; α, β, γ) + g_θ(x, t)
"""

using Lux, Random, ComponentArrays

"""
    build_nn(N::Int; hidden::Int=64, depth::Int=2, rng) -> (Chain, ps, st)

MLP correction g_θ: R^N → R^N. tanh activations.
"""
function build_nn(N::Int; hidden::Int=64, depth::Int=2, rng::AbstractRNG=Random.default_rng())
    layers = Any[Lux.Dense(N, hidden, tanh)]
    for _ in 1:(depth - 1)
        push!(layers, Lux.Dense(hidden, hidden, tanh))
    end
    push!(layers, Lux.Dense(hidden, N))
    nn = Lux.Chain(layers...)
    ps, st = Lux.setup(rng, nn)
    return nn, ps, st
end

"""
    make_gf_rhs(triples; grad_fn=grad_energy_fd) -> rhs!(du, x, p, t)

Pure gradient-flow RHS. Parameters `p = (α, β, γ)` (Tuple, NamedTuple, or
ComponentArray with those keys).

Uses ForwardDiff for ∇E by default (safe under outer Zygote adjoint).
"""
function make_gf_rhs(triples::Vector{NTuple{3,Int}}; grad_fn=grad_energy_fd, use_idx::Bool=false)
    triples_arg = use_idx ? triples_to_idx(triples) : triples
    function rhs!(du, x, p, t)
        α = _get(p, :α, 1)
        β = _get(p, :β, 2)
        γ = _get(p, :γ, 3)
        g = grad_fn(x, triples_arg, α, β, γ)
        @. du = -g
        return nothing
    end
    return rhs!
end

"""
    make_node_rhs(triples, nn, st; grad_fn=grad_energy_fd) -> rhs!

Physics-informed Neural ODE RHS. `p` must be a ComponentArray with fields
`:α, :β, :γ, :θ` (`θ` are NN params).
"""
function make_node_rhs(triples::Vector{NTuple{3,Int}}, nn, st;
                       grad_fn=grad_energy_fd, use_idx::Bool=true)
    triples_arg = use_idx ? triples_to_idx(triples) : triples
    function rhs!(du, x, p, t)
        α = p.α
        β = p.β
        γ = p.γ
        θ = p.θ
        g = grad_fn(x, triples_arg, α, β, γ)
        correction, _ = nn(x, θ, st)
        @. du = -g + correction
        return nothing
    end
    return rhs!
end

# Helper: extract scalar from p whether it's a Tuple, NamedTuple, ComponentArray, or Vector.
@inline _get(p::NamedTuple, sym::Symbol, idx::Int) = getproperty(p, sym)
@inline _get(p::ComponentVector, sym::Symbol, idx::Int) = getproperty(p, sym)
@inline _get(p::Tuple, sym::Symbol, idx::Int) = p[idx]
@inline _get(p::AbstractVector, sym::Symbol, idx::Int) = p[idx]

# ============================================================================
# Sigmoid-wrapped variants — solve the ODE in unconstrained logit space.
#
#   x      = σ(z)   ∈ (0,1)  always (bounded by construction)
#   dz/dt  = - ∂E/∂z = -σ'(z) · ∂E/∂x  =  -x(1-x) · ∇_x E(x)
#
# Initial condition transform: z0 = logit(x0). Final state recovery:
# x_final = σ(z_final). This eliminates the runaway count-term blowup
# observed in the raw x-space gradient flow.
# ============================================================================

@inline _sigmoid(z) = 1 / (1 + exp(-z))
@inline _logit(x; ε=1e-6) = log(clamp(x, ε, 1 - ε) / (1 - clamp(x, ε, 1 - ε)))

"""
    to_z(x; ε=1e-6) -> Vector

Map x ∈ [0,1]^N to z ∈ R^N via logit(clamp(x, ε, 1-ε)).
"""
to_z(x::AbstractVector; ε::Real=1e-6) = _logit.(x; ε=ε)

"""
    from_z(z) -> Vector

Map z ∈ R^N back to x = σ(z) ∈ (0,1)^N.
"""
from_z(z::AbstractVector) = _sigmoid.(z)

"""
    make_gf_rhs_sigmoid(triples; grad_fn=grad_energy_fd) -> rhs!(du, z, p, t)

Pure gradient-flow RHS in logit (z) space. Bounded by construction.
"""
function make_gf_rhs_sigmoid(triples::Vector{NTuple{3,Int}}; grad_fn=grad_energy_fd)
    function rhs!(du, z, p, t)
        α = _get(p, :α, 1)
        β = _get(p, :β, 2)
        γ = _get(p, :γ, 3)
        x = _sigmoid.(z)
        gx = grad_fn(x, triples, α, β, γ)
        @. du = -x * (1 - x) * gx
        return nothing
    end
    return rhs!
end

"""
    make_node_rhs_sigmoid(triples, nn, st; grad_fn=grad_energy_fd) -> rhs!

Physics-informed Neural ODE in logit (z) space. The neural correction g_θ
acts directly on z (still unconstrained), in addition to the chain-ruled
energy gradient.
"""
function make_node_rhs_sigmoid(triples::Vector{NTuple{3,Int}}, nn, st;
                               grad_fn=grad_energy_fd)
    function rhs!(du, z, p, t)
        α = p.α
        β = p.β
        γ = p.γ
        θ = p.θ
        x = _sigmoid.(z)
        gx = grad_fn(x, triples, α, β, γ)
        correction, _ = nn(z, θ, st)
        @. du = -x * (1 - x) * gx + correction
        return nothing
    end
    return rhs!
end
