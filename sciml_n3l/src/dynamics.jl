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
