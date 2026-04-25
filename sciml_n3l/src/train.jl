"""
Training pipeline: predict, losses, two-stage ADAM → LBFGS optimization.
"""

using OrdinaryDiffEq, SciMLSensitivity, Optimization, OptimizationOptimisers,
      OptimizationOptimJL, LineSearches, ComponentArrays, Random, Statistics, Zygote

"""
    predict(rhs!, x0, tspan, p; solver=Tsit5(), kw...) -> Array

Solve the ODE forward.
"""
function predict(rhs!, x0::AbstractVector, tspan::Tuple{<:Real,<:Real}, p;
                 solver=Tsit5(),
                 saveat=tspan[2],
                 abstol=1e-6, reltol=1e-6,
                 sensealg=ForwardDiffSensitivity())
    prob = ODEProblem(rhs!, x0, tspan, p)
    sol = solve(prob, solver; saveat=saveat, abstol=abstol, reltol=reltol, sensealg=sensealg)
    return Array(sol)
end

"""
    sample_init(N, B; rng) -> Vector{Vector{Float64}}

B random initial conditions in [0,1]^N (uniform).
"""
function sample_init(N::Int, B::Int; rng::AbstractRNG=Random.default_rng())
    return [rand(rng, N) for _ in 1:B]
end

"""
    energy_loss(p, rhs!, x0_batch, T, triples_or_idx) -> Real

Unsupervised energy loss (Eq. 7): L = (1/B) Σ_b E(x^(b)(T); α, β, γ).

`triples_or_idx` should be the AD-friendly index-tuple form `(is, js, ks)`
when called inside Zygote — see `triples_to_idx`.
"""
function energy_loss(p, rhs!, x0_batch::AbstractVector, T::Real, triples_or_idx;
                     wrap_sigmoid::Bool=false)
    α = _get_p_field(p, :α, 1)
    β = _get_p_field(p, :β, 2)
    γ = _get_p_field(p, :γ, 3)
    s = zero(Float64)
    for x0 in x0_batch
        if wrap_sigmoid
            z0 = to_z(x0)
            zT = predict(rhs!, z0, (0.0, T), p; saveat=T)[:, end]
            xT = from_z(zT)
        else
            xT = predict(rhs!, x0, (0.0, T), p; saveat=T)[:, end]
        end
        s += energy(xT, triples_or_idx, α, β, γ)
    end
    return s / length(x0_batch)
end

"""
    teacher_loss(p, rhs!, x0_batch, y_batch, T) -> Real

Squared error between sigmoid(x(T)) and teacher labels (Eq. 8).
"""
function teacher_loss(p, rhs!, x0_batch::AbstractVector, y_batch::AbstractVector, T::Real)
    losses = map(zip(x0_batch, y_batch)) do (x0, y)
        xT = predict(rhs!, x0, (0.0, T), p; saveat=T)[:, end]
        ŷ = @. 1 / (1 + exp(-xT))
        sum(abs2, ŷ .- y) / length(y)
    end
    return mean(losses)
end

"""
    total_loss(p, rhs!, batch, T, triples; λ_teacher=0.0) -> Real
"""
function total_loss(p, rhs!, batch, T, triples; λ_teacher::Real=0.0,
                    wrap_sigmoid::Bool=false)
    x0_batch = batch.x0
    L_e = energy_loss(p, rhs!, x0_batch, T, triples; wrap_sigmoid=wrap_sigmoid)
    if λ_teacher > 0 && haskey(batch, :y) && batch.y !== nothing
        return L_e + λ_teacher * teacher_loss(p, rhs!, x0_batch, batch.y, T)
    end
    return L_e
end

"""
    train!(p0, rhs!, sample_batch_fn, T, triples;
           adam_iters=2000, lbfgs_iters=500, lr=0.01, λ_teacher=0.0,
           verbose=true, log_every=50)
        -> (p_trained, losses)

Two-stage ADAM → LBFGS. `sample_batch_fn(rng) -> NamedTuple(x0=..., y=...)`
returns a fresh batch each call.
"""
function train!(p0, rhs!, sample_batch_fn, T::Real, triples::Vector{NTuple{3,Int}};
                adam_iters::Int=2000, lbfgs_iters::Int=500, lr::Real=0.01,
                λ_teacher::Real=0.0, verbose::Bool=true, log_every::Int=50,
                rng::AbstractRNG=Random.default_rng(),
                optimizer=nothing,
                wrap_sigmoid::Bool=false)
    losses = Float64[]
    iter = Ref(0)

    # Resample batch every call so we get fresh init conditions during training.
    function loss_fn(p, _)
        batch = sample_batch_fn(rng)
        L = total_loss(p, rhs!, batch, T, triples;
                       λ_teacher=λ_teacher, wrap_sigmoid=wrap_sigmoid)
        return L
    end

    cb = function (state, l)
        iter[] += 1
        push!(losses, l)
        if verbose && iter[] % log_every == 0
            println("[iter $(iter[])] loss = $l")
        end
        return false
    end

    adtype = Optimization.AutoZygote()
    optf = Optimization.OptimizationFunction(loss_fn, adtype)
    optprob = Optimization.OptimizationProblem(optf, p0)

    opt = optimizer === nothing ? OptimizationOptimisers.Adam(lr) : optimizer
    verbose && println("[train!] optimizer = $(typeof(opt).name.name)  lr=$lr")
    res1 = Optimization.solve(optprob, opt;
                              callback=cb, maxiters=adam_iters)

    p_after_adam = res1.u
    if lbfgs_iters <= 0
        return p_after_adam, losses
    end
    optprob2 = Optimization.OptimizationProblem(optf, p_after_adam)
    res2 = try
        Optimization.solve(optprob2, LBFGS(linesearch=BackTracking());
                           callback=cb, maxiters=lbfgs_iters)
    catch err
        @warn "LBFGS stage failed; returning ADAM result." exception=(err, catch_backtrace())
        res1
    end

    return res2.u, losses
end

# Helpers for parameter field extraction (mirror dynamics.jl)
@inline _get_p_field(p::NamedTuple, sym::Symbol, idx::Int) = getproperty(p, sym)
@inline _get_p_field(p::ComponentVector, sym::Symbol, idx::Int) = getproperty(p, sym)
@inline _get_p_field(p::Tuple, sym::Symbol, idx::Int) = p[idx]
@inline _get_p_field(p::AbstractVector, sym::Symbol, idx::Int) = p[idx]
