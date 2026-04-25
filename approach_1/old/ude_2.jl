using JLD2, Lux, DifferentialEquations, DiffEqFlux
using Optimization, OptimizationOptimisers
using ComponentArrays
using Random, Plots

f64(m) = Lux.f64(m)
rng = Random.default_rng()

# ----------------------------
# 1) Load training data (generated from Metal)
# ----------------------------
# Expect something like:
# data[n].t :: Vector{Float64}
# data[n].Z :: Array{Float32,3}  # (N, T, num_traj)  where N=n^2
# data[n].line_offsets, line_points, point_scale

data = load("n3l_train_data.jld2", "data")  # you produce this

train_ns = 2:10
test_n   = 11

# ----------------------------
# 2) UDE model (shared across n)
# pointwise NN: φ_i = [x_i, pair_sum_norm_i, dens_err, invn]
# ----------------------------
H = 32
NN = Chain(Dense(4, H, tanh), Dense(H, 1)) |> f64
pNN, stNN = Lux.setup(rng, NN)

θ0 = ComponentArray(nn = pNN)

# ----------------------------
# 3) Helpers used inside RHS
# ----------------------------
@inline sigmoid(z::Float32) = 1f0 / (1f0 + exp(-z))

# Compute per-point pair_sum (same identity as your kernel)
function pair_sum!(ps::Vector{Float32}, x::Vector{Float32}, line_offsets, line_points, point_scale, α::Float32)
    fill!(ps, 0f0)
    L = length(line_offsets) - 1
    @inbounds for l in 1:L
        s = Int(line_offsets[l])
        e = Int(line_offsets[l+1] - 1)

        s1 = 0f0; s2 = 0f0
        for idx in s:e
            p = Int(line_points[idx])
            v = x[p]
            s1 += v
            s2 += v*v
        end

        for idx in s:e
            p = Int(line_points[idx])
            xi = x[p]
            s1o = s1 - xi
            s2o = s2 - xi*xi
            ps[p] += 0.5f0 * (s1o*s1o - s2o) * point_scale[p] # scaled
        end
    end
    # ps[p] is "pair_sum" aggregated over all lines containing p (scaled)
    return ps
end

# Analytic drift in x-space (your v4, but CPU)
function analytic_fx!(fx, x, ps, n::Int; α=10f0, β=0f0, γ=4.5f0, δ=0.1f0)
    N = length(x)
    target_mass = Float32(2n)
    sumx = 0f0
    @inbounds for i in 1:N
        sumx += x[i]
    end
    dens_grad = δ * (sumx - target_mass)

    @inbounds for i in 1:N
        xi = x[i]
        fx[i] = β - γ*xi*(2f0 - 6f0*xi + 4f0*xi*xi)     # binariser poly
        fx[i] -= α * ps[i]                              # line penalty (via ps)
        fx[i] -= dens_grad                              # density target
    end
    return fx
end

# ----------------------------
# 4) "Lotka-style" RHS: dz/dt = x(1-x) * ( fx + eps*gθ )
# Make it allocation-free by using buffers stored in p (closure pattern).
# ----------------------------
function make_rhs_for_n(n::Int, line_offsets, line_points, point_scale;
                        α=10f0, β=0f0, γ=4.5f0, δ=0.1f0, eps=0.1f0)

    N = n*n
    x  = Vector{Float32}(undef, N)
    ps = Vector{Float32}(undef, N)
    fx = Vector{Float32}(undef, N)
    feats = Matrix{Float64}(undef, 4, N)   # Lux f64 model

    invn = 1.0 / Float64(n)

    function n3l_ude!(dz, z, θ, t)
        # z :: Vector{Float32} length N
        @inbounds for i in 1:N
            x[i] = sigmoid(z[i])
        end

        pair_sum!(ps, x, line_offsets, line_points, point_scale, α)
        analytic_fx!(fx, x, ps, n; α=α, β=β, γ=γ, δ=δ)

        # global density error normalised by 2n
        sumx = 0f0
        @inbounds for i in 1:N
            sumx += x[i]
        end
        dens_err = Float64((sumx - Float32(2n)) / Float32(2n))

        # build features
        @inbounds for i in 1:N
            # normalise ps: crude but works; improve later with incidence stats
            ps_norm = Float64(ps[i] / max(1f0, Float32(n)))  # simple scale
            feats[1,i] = Float64(x[i])
            feats[2,i] = ps_norm
            feats[3,i] = dens_err
            feats[4,i] = invn
        end

        g, _ = NN(feats, θ.nn, stNN)  # g is (1,N) Float64

        @inbounds for i in 1:N
            xi = x[i]
            gate = xi*(1f0 - xi)
            dz[i] = gate * (fx[i] + Float32(eps * g[1,i]))
        end
        return nothing
    end

    return n3l_ude!
end

# ----------------------------
# 5) Predict + loss over multiple n (train on 2..10)
# ----------------------------
function predict_for_n(θ, n::Int; traj_id=1)
    d = data[string(n)]
    t = d["t"]
    Ztrue = d["Z"][:,:,traj_id]            # (N,T) Float32
    z0 = Vector{Float32}(Ztrue[:,1])

    rhs = make_rhs_for_n(n, d["line_offsets"], d["line_points"], d["point_scale"];
                         α=d["α"], β=d["β"], γ=d["γ"], δ=d["δ"], eps=0.1f0)

    prob = ODEProblem(rhs, z0, (Float64(t[1]), Float64(t[end])), θ)
    sol = Array(solve(prob, Tsit5(); saveat=t,
                      sensealg=InterpolatingAdjoint()))
    return sol, Ztrue, t
end

function loss_adjoint(θ)
    l = 0.0
    count = 0
    for n in train_ns
        # pick a couple trajectories per n for speed
        for traj_id in 1:2
            Zhat, Ztrue, t = predict_for_n(θ, n; traj_id=traj_id)
            l += sum(abs2, Float64.(Zhat) .- Float64.(Ztrue))
            count += length(Ztrue)
        end
    end
    return l / count
end

iter = 0
function cb(θ, l)
    global iter
    iter += 1
    if iter % 25 == 0
        @show iter l
    end
    return false
end

# ----------------------------
# 6) Optimisation (like your example)
# ----------------------------
adtype = Optimization.AutoZygote()
optf = OptimizationFunction((x, p) -> loss_adjoint(x), adtype)
optprob = OptimizationProblem(optf, θ0)
res = Optimization.solve(optprob, OptimizationOptimisers.Adam(1e-3);
                         callback=cb, maxiters=500)

# ----------------------------
# 7) Visualise generalisation on n=11
# ----------------------------
Zhat, Ztrue, t = predict_for_n(res.u, test_n; traj_id=1)

# Plot a nice summary: density over time
function density_curve(Z)
    N,T = size(Z)
    d = zeros(T)
    for k in 1:T
        s = 0.0
        for i in 1:N
            x = 1/(1+exp(-Float64(Z[i,k])))
            s += x
        end
        d[k] = s
    end
    d
end

plot(t, density_curve(Ztrue); label="Metal (true) density", lw=3)
plot!(t, density_curve(Zhat); label="UDE density", lw=3)