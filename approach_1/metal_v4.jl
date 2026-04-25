#!/usr/bin/env julia
#=
N3L Pure Gradient Flow — Metal GPU Accelerated (Line-Based RK4, v4)
===================================================================
v4 changes vs v3:
  - State is unconstrained logits z ∈ ℝ^N stored in `state` (no hard clamping).
  - Physical occupancy values are x = sigmoid(z) ∈ (0,1)^N computed in-kernel.
  - Optional smooth density target term:
        E_dens = (δ/2) * (sum(x) - target_mass)^2
    implemented as a uniform drift in x-space:
        -δ*(sum(x) - target_mass)
  - Dynamics are integrated in z-space with a stabilising gate:
        dz/dt = x(1-x) * f_x(x)
    where f_x is the same RHS you had in v3 (β push, γ binariser poly, α line penalty),
    plus density term if δ>0.

Evaluation stays identical: after integration, convert z->x on CPU, take top-k to get
exactly 2n points, then count exact line violations.

NOTE: RK4 scratch buffers use global device memory for Metal GPU compatibility.
=#

using Metal
using KernelAbstractions
using Random
using Printf
using Dates
using ArgParse
include("logging_utils.jl")

# ============================================================================
# Deterministic RNG Helpers
# ============================================================================

@inline function splitmix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    z = x
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# ============================================================================
# Top-k Mask Helper (CPU)
# ============================================================================

function topk_mask(x::AbstractVector{<:Real}, k::Int)
    idx = partialsortperm(x, 1:k; rev=true)
    m = falses(length(x))
    @inbounds for i in idx
        m[i] = true
    end
    return BitVector(m)
end

# ============================================================================
# Configuration
# ============================================================================

Base.@kwdef struct Config
    n::Int
    R::Int = 5000
    T::Float32 = 10.0f0
    dt::Float32 = 0.005f0
    α::Float32 = 10.0f0
    β::Float32 = 1.0f0
    γ::Float32 = 4.5f0
    δ::Float32 = 0.0f0   # NEW: smooth density target strength (0 disables)
end

@inline function legacy_coefficients(n::Int)
    α = n <= 10 ? Float32(10.0 * (n / 6)) : 40.0f0
    γ = n <= 10 ? 5.0f0 : 15.0f0
    return α, γ
end

function density_coefficients(n::Int, line_offsets::Vector{Int32})
    N = n * n
    L = length(line_offsets) - 1

    triple_incidence_sum = 0.0
    @inbounds for l in 1:L
        len = Int(line_offsets[l + 1] - line_offsets[l])
        triple_incidence_sum += len * ((len - 1) * (len - 2) / 2)
    end

    avg_triples_per_var = triple_incidence_sum / max(1, N)
    target_density = 2.0 / n
    col_scale = avg_triples_per_var * target_density * target_density

    α = clamp(105.0 / max(col_scale, 1e-6), 10.0, 28.0)

    γ = if n <= 16
        4.5
    else
        4.0
    end

    return Float32(α), Float32(γ), avg_triples_per_var, col_scale
end

@inline function normalized_coefficients(n::Int, normalization_mode::String)
    norm_mode_l = lowercase(normalization_mode)

    α = if norm_mode_l == "mean-incidence"
        10.0f0
    else
        n <= 16 ? 10.0f0 : 8.0f0
    end

    γ = n <= 16 ? 4.5f0 : 4.0f0
    return α, γ
end

function choose_coefficients(
    n::Int,
    line_offsets::Vector{Int32};
    mode::String="normalized",
    normalization_mode::String="mean-incidence",
    alpha_override=nothing,
    gamma_override=nothing,
)
    mode_l = lowercase(mode)

    base_α::Float32 = 0.0f0
    base_γ::Float32 = 0.0f0
    avg_triples_per_var = NaN
    col_scale = NaN

    if mode_l == "legacy"
        base_α, base_γ = legacy_coefficients(n)
    elseif mode_l == "density"
        base_α, base_γ, avg_triples_per_var, col_scale = density_coefficients(n, line_offsets)
    elseif mode_l == "normalized"
        base_α, base_γ = normalized_coefficients(n, normalization_mode)
    else
        error("Invalid --coeff-mode '$mode'. Expected one of: legacy, density, normalized")
    end

    α = isnothing(alpha_override) ? base_α : Float32(alpha_override)
    γ = isnothing(gamma_override) ? base_γ : Float32(gamma_override)

    return α, γ, base_α, base_γ, mode_l, avg_triples_per_var, col_scale
end

# ============================================================================
# CLI Argument Parsing
# ============================================================================

function parse_cli_args(args)
    s = ArgParseSettings(
        description = "N3L Gradient Flow — Metal GPU (Line-Based Custom Kernel v4, sigmoid logits + optional density target)",
        version = "5.0.0",
        add_version = true
    )

    @add_arg_table! s begin
        "n"
            help = "Board size (n x n grid)"
            arg_type = Int
            required = true
        "--R"
            help = "Number of trajectories to try"
            arg_type = Int
            default = 5000
        "--T"
            help = "Integration horizon"
            arg_type = Float64
            default = 10.0
        "--dt"
            help = "RK4 timestep"
            arg_type = Float64
            default = 0.005
        "--alpha"
            help = "Override alpha penalty coefficient"
            arg_type = Float64
        "--gamma"
            help = "Override gamma binary regularization"
            arg_type = Float64
        "--delta"
            help = "Smooth density target strength δ (0 disables). Suggested 0.05–0.2. If δ>0, consider setting β=0."
            arg_type = Float64
            default = 0.0
        "--beta"
            help = "Override beta density push (default 1.0). If using --delta, try --beta 0.0."
            arg_type = Float64
            default = 1.0
        "--coeff-mode"
            help = "Coefficient strategy when not overridden: normalized | legacy | density"
            arg_type = String
            default = "normalized"
        "--col-normalization"
            help = "Collinearity normalization: mean-incidence | none"
            arg_type = String
            default = "mean-incidence"
        "--seed"
            help = "Random seed"
            arg_type = UInt64
        "--outdir"
            help = "Output directory"
            arg_type = String
            default = "solutions"
        "--quiet", "-q"
            help = "Suppress output"
            action = :store_true
        "--batch-size"
            help = "Trajectories per GPU batch"
            arg_type = Int
            default = 1024
        "--max-batches"
            help = "Maximum number of batches (0 = unlimited until R)"
            arg_type = Int
            default = 0
    end

    return parse_args(args, s)
end

# ============================================================================
# Precompute Collinear Lines (Exact Triple-Equivalent Representation)
# ============================================================================

@inline function normalize_direction(dx::Int, dy::Int)
    g = gcd(abs(dx), abs(dy))
    dx = div(dx, g)
    dy = div(dy, g)

    if dy < 0 || (dy == 0 && dx < 0)
        dx = -dx
        dy = -dy
    end
    return dx, dy
end

function compute_lines(n::Int)
    line_sets = Dict{NTuple{3,Int32}, BitSet}()

    for x1 in 1:n, y1 in 1:n
        p1 = (x1 - 1) * n + y1
        for x2 in 1:n, y2 in 1:n
            (x2, y2) <= (x1, y1) && continue
            dx, dy = normalize_direction(x2 - x1, y2 - y1)
            c = dy * x1 - dx * y1

            key = (Int32(dx), Int32(dy), Int32(c))
            pts = get!(line_sets, key, BitSet())
            push!(pts, p1)
            push!(pts, (x2 - 1) * n + y2)
        end
    end

    keys_sorted = sort!(collect(keys(line_sets)))

    line_offsets = Int32[1]
    line_points = Int32[]

    for key in keys_sorted
        pts = sort!(collect(line_sets[key]))
        length(pts) < 3 && continue
        append!(line_points, Int32.(pts))
        push!(line_offsets, Int32(length(line_points) + 1))
    end

    return line_offsets, line_points
end

function line_stats(line_offsets::Vector{Int32})
    L = length(line_offsets) - 1
    sum_len = 0
    max_len = 0
    triples_equiv = 0

    @inbounds for l in 1:L
        len = Int(line_offsets[l + 1] - line_offsets[l])
        sum_len += len
        max_len = max(max_len, len)
        triples_equiv += (len * (len - 1) * (len - 2)) ÷ 6
    end

    return L, sum_len, max_len, triples_equiv
end

function compute_point_collinearity_scale(
    n::Int,
    line_offsets::Vector{Int32},
    line_points::Vector{Int32};
    mode::String="mean-incidence",
)
    mode_l = lowercase(mode)
    N = n * n

    if mode_l == "none"
        return ones(Float32, N), NaN, NaN, NaN, mode_l
    elseif mode_l != "mean-incidence"
        error("Invalid --col-normalization '$mode'. Expected one of: mean-incidence, none")
    end

    L = length(line_offsets) - 1
    incidence = zeros(Float64, N)

    @inbounds for l in 1:L
        start_idx = Int(line_offsets[l])
        stop_idx = Int(line_offsets[l + 1] - 1)
        len = stop_idx - start_idx + 1
        len < 3 && continue

        local_inc = (len - 1) * (len - 2) / 2
        for idx in start_idx:stop_idx
            p = Int(line_points[idx])
            incidence[p] += local_inc
        end
    end

    mean_inc = sum(incidence) / max(1, N)
    min_inc = minimum(incidence)
    max_inc = maximum(incidence)

    if mean_inc <= 0
        return ones(Float32, N), mean_inc, min_inc, max_inc, mode_l
    end

    scale = Vector{Float32}(undef, N)
    @inbounds for i in 1:N
        denom = max(1.0, incidence[i])
        scale[i] = Float32(mean_inc / denom)
    end

    return scale, mean_inc, min_inc, max_inc, mode_l
end

# ============================================================================
# GPU Kernel: RK4 Gradient Flow Integrator (Line-Based) — LOGIT STATE (v4)
# ============================================================================
# state stores z (logits). We compute x = sigmoid(z) inside.
# We compute f_x(x) (same as v3, plus optional density term) and then integrate z:
#   dz/dt = x(1-x) * f_x(x)
#
# This keeps x bounded in (0,1) without clamping, and makes the system friendlier
# for later differentiable/UDE work.

@inline function sigmoid(z::Float32)
    return 1.0f0 / (1.0f0 + exp(-z))
end

@kernel function rk4_gradient_flow_lines_kernel_v4!(
    state,                   # N × R matrix (Float32) — z logits, modified in-place
    @Const(line_offsets),    # (L+1) vector (Int32) CSR offsets
    @Const(line_points),     # packed point indices for all lines (Int32)
    @Const(point_col_scale), # N vector (Float32) pointwise collinearity scale
    k_buf,                   # N × R scratch – slopes (global device memory)
    acc_buf,                 # N × R scratch – RK4 accumulation (global device memory)
    xtmp_buf,                # N × R scratch – sigmoid values (global device memory)
    α::Float32,
    β::Float32,
    γ::Float32,
    δ::Float32,              # density target strength
    target_mass::Float32,    # desired sum(x) (typically 2n)
    dt::Float32,
    nsteps::Int32,
    N::Int32,
    L::Int32
)
    traj = @index(Global, Linear)

    for step in Int32(1):nsteps

        half_dt = dt * 0.5f0

        # =========================
        # Stage 1: k = f(state[:,traj])
        # =========================
        sumx = 0.0f0
        for i in Int32(1):N
            zi = state[i, traj]
            xi = sigmoid(zi)
            xtmp_buf[i, traj] = xi
            sumx += xi
            @inbounds k_buf[i, traj] = β - γ * xi * (2.0f0 - 6.0f0 * xi + 4.0f0 * xi * xi)
        end

        for l in Int32(1):L
            start_idx = @inbounds line_offsets[l]
            stop_idx = @inbounds line_offsets[l + Int32(1)] - Int32(1)

            s1 = 0.0f0
            s2 = 0.0f0
            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                x = @inbounds xtmp_buf[p, traj]
                s1 += x
                s2 += x * x
            end

            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                xi = @inbounds xtmp_buf[p, traj]
                s1o = s1 - xi
                s2o = s2 - xi * xi
                pair_sum = 0.5f0 * (s1o * s1o - s2o)
                scale = @inbounds point_col_scale[p]
                @inbounds k_buf[p, traj] -= α * scale * pair_sum
            end
        end

        dens_grad = δ * (sumx - target_mass)
        for i in Int32(1):N
            xi = @inbounds xtmp_buf[i, traj]
            gate = xi * (1.0f0 - xi)
            @inbounds k_buf[i, traj] = gate * (k_buf[i, traj] - dens_grad)
            @inbounds acc_buf[i, traj] = k_buf[i, traj] / 6.0f0           # acc = k1/6
        end

        # =========================
        # Stage 2: k = f(z + dt/2 * k1)
        # =========================
        sumx = 0.0f0
        for i in Int32(1):N
            z_new = state[i, traj] + half_dt * @inbounds k_buf[i, traj]   # read k1
            xi = sigmoid(z_new)
            xtmp_buf[i, traj] = xi
            sumx += xi
            @inbounds k_buf[i, traj] = β - γ * xi * (2.0f0 - 6.0f0 * xi + 4.0f0 * xi * xi)
        end

        for l in Int32(1):L
            start_idx = @inbounds line_offsets[l]
            stop_idx = @inbounds line_offsets[l + Int32(1)] - Int32(1)

            s1 = 0.0f0
            s2 = 0.0f0
            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                x = @inbounds xtmp_buf[p, traj]
                s1 += x
                s2 += x * x
            end

            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                xi = @inbounds xtmp_buf[p, traj]
                s1o = s1 - xi
                s2o = s2 - xi * xi
                pair_sum = 0.5f0 * (s1o * s1o - s2o)
                scale = @inbounds point_col_scale[p]
                @inbounds k_buf[p, traj] -= α * scale * pair_sum
            end
        end

        dens_grad = δ * (sumx - target_mass)
        for i in Int32(1):N
            xi = @inbounds xtmp_buf[i, traj]
            gate = xi * (1.0f0 - xi)
            @inbounds k_buf[i, traj] = gate * (k_buf[i, traj] - dens_grad)
            @inbounds acc_buf[i, traj] += k_buf[i, traj] / 3.0f0          # acc += k2/3
        end

        # =========================
        # Stage 3: k = f(z + dt/2 * k2)
        # =========================
        sumx = 0.0f0
        for i in Int32(1):N
            z_new = state[i, traj] + half_dt * @inbounds k_buf[i, traj]   # read k2
            xi = sigmoid(z_new)
            xtmp_buf[i, traj] = xi
            sumx += xi
            @inbounds k_buf[i, traj] = β - γ * xi * (2.0f0 - 6.0f0 * xi + 4.0f0 * xi * xi)
        end

        for l in Int32(1):L
            start_idx = @inbounds line_offsets[l]
            stop_idx = @inbounds line_offsets[l + Int32(1)] - Int32(1)

            s1 = 0.0f0
            s2 = 0.0f0
            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                x = @inbounds xtmp_buf[p, traj]
                s1 += x
                s2 += x * x
            end

            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                xi = @inbounds xtmp_buf[p, traj]
                s1o = s1 - xi
                s2o = s2 - xi * xi
                pair_sum = 0.5f0 * (s1o * s1o - s2o)
                scale = @inbounds point_col_scale[p]
                @inbounds k_buf[p, traj] -= α * scale * pair_sum
            end
        end

        dens_grad = δ * (sumx - target_mass)
        for i in Int32(1):N
            xi = @inbounds xtmp_buf[i, traj]
            gate = xi * (1.0f0 - xi)
            @inbounds k_buf[i, traj] = gate * (k_buf[i, traj] - dens_grad)
            @inbounds acc_buf[i, traj] += k_buf[i, traj] / 3.0f0          # acc += k3/3
        end

        # =========================
        # Stage 4: k = f(z + dt * k3)
        # =========================
        sumx = 0.0f0
        for i in Int32(1):N
            z_new = state[i, traj] + dt * @inbounds k_buf[i, traj]        # read k3
            xi = sigmoid(z_new)
            xtmp_buf[i, traj] = xi
            sumx += xi
            @inbounds k_buf[i, traj] = β - γ * xi * (2.0f0 - 6.0f0 * xi + 4.0f0 * xi * xi)
        end

        for l in Int32(1):L
            start_idx = @inbounds line_offsets[l]
            stop_idx = @inbounds line_offsets[l + Int32(1)] - Int32(1)

            s1 = 0.0f0
            s2 = 0.0f0
            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                x = @inbounds xtmp_buf[p, traj]
                s1 += x
                s2 += x * x
            end

            for idx in start_idx:stop_idx
                p = @inbounds line_points[idx]
                xi = @inbounds xtmp_buf[p, traj]
                s1o = s1 - xi
                s2o = s2 - xi * xi
                pair_sum = 0.5f0 * (s1o * s1o - s2o)
                scale = @inbounds point_col_scale[p]
                @inbounds k_buf[p, traj] -= α * scale * pair_sum
            end
        end

        dens_grad = δ * (sumx - target_mass)
        for i in Int32(1):N
            xi = @inbounds xtmp_buf[i, traj]
            gate = xi * (1.0f0 - xi)
            @inbounds k_buf[i, traj] = gate * (k_buf[i, traj] - dens_grad)
            @inbounds acc_buf[i, traj] += k_buf[i, traj] / 6.0f0           # acc += k4/6
        end

        # =========================
        # RK4 update: state += dt * (k1/6 + k2/3 + k3/3 + k4/6)
        # =========================
        for i in Int32(1):N
            @inbounds state[i, traj] = state[i, traj] + dt * acc_buf[i, traj]
        end
    end
end

# ============================================================================
# Biased Initial Conditions (CPU) -> logits z, then transfer to GPU
# ============================================================================

@inline function logit(x::Float32)
    eps = 1f-6
    x = min(1.0f0 - eps, max(eps, x))
    return log(x / (1.0f0 - x))
end

function generate_initial_conditions_z(n::Int, R::Int, seed::UInt64)
    N = n * n
    target_density = Float32(2 * n) / Float32(N)
    a = max(0.5f0, 2.0f0 * target_density)
    b = max(0.5f0, 2.0f0 * (1.0f0 - target_density))

    z = Matrix{Float32}(undef, N, R)
    for traj in 1:R
        traj_seed = splitmix64(seed ⊻ UInt64(n) ⊻ (UInt64(traj) << 1))
        rng = Xoshiro(traj_seed)
        for i in 1:N
            u = Float32(rand(rng))^(1.0f0 / a)
            v = Float32(rand(rng))^(1.0f0 / b)
            x0 = u / (u + v)      # (0,1)
            z[i, traj] = logit(x0)
        end
    end
    return z
end

# ============================================================================
# Validation (CPU, line-based) — still exact on binarised top-k mask
# ============================================================================

function count_violations_lines(x_bin::BitVector, line_offsets::Vector{Int32}, line_points::Vector{Int32})
    count = 0
    L = length(line_offsets) - 1

    @inbounds for l in 1:L
        c = 0
        start_idx = line_offsets[l]
        stop_idx = line_offsets[l + 1] - 1
        for idx in start_idx:stop_idx
            c += x_bin[line_points[idx]]
        end
        if c >= 3
            count += (c * (c - 1) * (c - 2)) ÷ 6
        end
    end

    return count
end

# ============================================================================
# GPU Solver
# ============================================================================

function solve_metal(
    cfg::Config,
    line_offsets_cpu::Vector{Int32},
    line_points_cpu::Vector{Int32},
    point_col_scale_cpu::Vector{Float32},
    seed::UInt64,
    outdir::String;
    verbose::Bool=true,
    batch_size::Int=1024,
    max_batches::Int=0,
    col_normalization::String="mean-incidence",
)
    n = cfg.n
    N = Int32(n * n)
    L = Int32(length(line_offsets_cpu) - 1)
    target = 2 * n
    target_mass = Float32(target)
    nsteps = Int32(max(1, floor(Int, cfg.T / cfg.dt)))
    effective_T = Float32(nsteps) * cfg.dt

    line_count, packed_points, max_line_len, triples_equiv = line_stats(line_offsets_cpu)

    verbose && println("="^70)
    verbose && println("N3L Gradient Flow — Metal GPU (Line-Based RK4 Kernel v4)")
    verbose && println("  z-logit state + sigmoid(x) + optional smooth density target")
    verbose && println("="^70)
    verbose && @printf("n=%d, target=%d | α=%.3f, β=%.3f, γ=%.3f, δ=%.3f\n", n, target, cfg.α, cfg.β, cfg.γ, cfg.δ)
    verbose && @printf("Max: %d traj, T=%.3fs (effective %.3fs), dt=%.4f, steps=%d\n",
                       cfg.R, cfg.T, effective_T, cfg.dt, nsteps)
    verbose && @printf("Batch size: %d | Seed: %d\n", batch_size, seed)
    verbose && println("-"^70)
    verbose && @printf("Lines: %d | Packed points: %d | max line len: %d | triple-equivalent terms: %d\n",
                       line_count, packed_points, max_line_len, triples_equiv)
    verbose && @printf("Collinearity normalization: %s\n", col_normalization)
    verbose && @printf("State dim: %d\n", N)
    verbose && println("-"^70)

    d_line_offsets = MtlArray(line_offsets_cpu)
    d_line_points = MtlArray(line_points_cpu)
    d_point_col_scale = MtlArray(point_col_scale_cpu)

    backend = Metal.MetalBackend()
    kern = rk4_gradient_flow_lines_kernel_v4!(backend, 64)

    verbose && print("Warming up Metal GPU (compiling kernel)...")
    try
        warmup_state = MtlArray(rand(Float32, N, 2))
        warmup_k    = MtlArray(zeros(Float32, N, 2))
        warmup_acc  = MtlArray(zeros(Float32, N, 2))
        warmup_xtmp = MtlArray(zeros(Float32, N, 2))
        kern(warmup_state, d_line_offsets, d_line_points, d_point_col_scale,
             warmup_k, warmup_acc, warmup_xtmp,
             cfg.α, cfg.β, cfg.γ, cfg.δ, target_mass, cfg.dt, Int32(1), N, L;
             ndrange=2)
        KernelAbstractions.synchronize(backend)
        verbose && println("\n  ✓ Metal warmup OK")
    catch e
        verbose && println("\n  ⚠ Metal warmup failed: $(typeof(e)): $(sprint(showerror, e))")
        verbose && println("  This is a fatal error — kernel cannot compile.")
        return false, nothing, 0.0, Dict(:success => 0, :tried => 0), seed
    end
    verbose && println("-"^70)

    total_tried = 0
    total_batches = cld(cfg.R, batch_size)
    if max_batches > 0
        total_batches = min(total_batches, max_batches)
    end
    total_traj = min(cfg.R, total_batches * batch_size)

    solution_found = false
    solution_grid = nothing
    solution_traj_id = 0
    best_viols = typemax(Int)
    violation_histogram = Dict{Int, Int}()

    start_time = time()

    # Pre-allocate global device scratch buffers for kernel
    d_k_buf    = MtlArray(zeros(Float32, N, batch_size))
    d_acc_buf  = MtlArray(zeros(Float32, N, batch_size))
    d_xtmp_buf = MtlArray(zeros(Float32, N, batch_size))

    for batch_idx in 1:total_batches
        this_batch = min(batch_size, total_traj - total_tried)
        this_batch <= 0 && break

        verbose && @printf("[Batch %d/%d] Launching %d trajectories on GPU...\n",
                           batch_idx, total_batches, this_batch)

        batch_seed = splitmix64(seed ⊻ UInt64(batch_idx) ⊻ (UInt64(0xBA7C4) << 16))
        ic_cpu = generate_initial_conditions_z(n, this_batch, batch_seed)
        d_state = MtlArray(ic_cpu)

        kern(d_state, d_line_offsets, d_line_points, d_point_col_scale,
             d_k_buf, d_acc_buf, d_xtmp_buf,
             cfg.α, cfg.β, cfg.γ, cfg.δ, target_mass, cfg.dt, nsteps, N, L;
             ndrange=this_batch)
        KernelAbstractions.synchronize(backend)

        result_cpu = Array(d_state)  # z logits

        batch_best = typemax(Int)
        for traj in 1:this_batch
            z_final = @view result_cpu[:, traj]

            # convert z -> x on CPU for top-k evaluation
            x_final = Vector{Float32}(undef, length(z_final))
            @inbounds for i in 1:length(z_final)
                zi = z_final[i]
                x_final[i] = 1.0f0 / (1.0f0 + exp(-zi))
            end

            x_bin = topk_mask(x_final, target)
            viols = count_violations_lines(x_bin, line_offsets_cpu, line_points_cpu)

            violation_histogram[viols] = get(violation_histogram, viols, 0) + 1
            batch_best = min(batch_best, viols)

            if viols == 0 && !solution_found
                solution_found = true
                solution_grid = reshape(x_bin, (n, n))
                solution_traj_id = total_tried + traj
                elapsed = time() - start_time
                verbose && @printf("  SOLUTION! batch=%d, traj=%d, time=%.2fs\n", batch_idx, traj, elapsed)
            end
        end

        total_tried += this_batch
        best_viols = min(best_viols, batch_best)

        elapsed = time() - start_time
        rate = total_tried / elapsed
        verbose && @printf("  Best violations: %d | %d tried | %.1f traj/s\n", best_viols, total_tried, rate)

        if solution_found
            break
        end
    end

    elapsed = time() - start_time
    verbose && println("-"^70)

    if solution_found
        verbose && println("SUCCESS")
        verbose && @printf("Time: %.2fs | Tried: %d/%d (%.1f%%) | Rate: %.1f/s\n",
                           elapsed, total_tried, total_traj,
                           100 * total_tried / max(1, total_traj), total_tried / elapsed)

        if !isempty(violation_histogram)
            verbose && println("\nViolation distribution:")
            for v in sort!(collect(keys(violation_histogram)))
                count = violation_histogram[v]
                pct = 100 * count / total_tried
                bar = repeat("#", min(40, round(Int, pct / 2)))
                verbose && @printf("  %2d violations: %5d (%5.2f%%) %s\n", v, count, pct, bar)
            end
        end

        verbose && println("\nSolution:")
        print_grid(solution_grid)
        save_solution(
            n, solution_grid, solution_traj_id, cfg.R, cfg.T, seed, cfg.α, cfg.β, cfg.γ, cfg.δ, outdir;
            col_normalization=col_normalization
        )

        return true, solution_grid, elapsed, Dict(:success => 1, :tried => total_tried), seed
    else
        verbose && println("NO SOLUTION FOUND")
        verbose && @printf("Time: %.2fs | Tried: %d | Best: %d viols | Rate: %.1f/s\n",
                           elapsed, total_tried, best_viols, total_tried / elapsed)

        if !isempty(violation_histogram)
            verbose && println("\nViolation distribution:")
            for v in sort!(collect(keys(violation_histogram)))
                count = violation_histogram[v]
                pct = 100 * count / total_tried
                bar = repeat("#", min(40, round(Int, pct / 2)))
                verbose && @printf("  %2d violations: %5d (%5.2f%%) %s\n", v, count, pct, bar)
            end
        end

        return false, nothing, elapsed, Dict(:success => 0, :tried => total_tried), seed
    end
end

# ============================================================================
# Utility
# ============================================================================

function print_grid(grid)
    n = size(grid, 1)
    for i in 1:n
        print("  ")
        for j in 1:n
            print(grid[i, j] ? "● " : "· ")
        end
        println()
    end
end

function save_solution(n, grid, traj_id, R, T, seed, α, β, γ, δ, outdir; col_normalization::String="mean-incidence")
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    dir = "$(outdir)/$(n)"
    mkpath(dir)
    filename = "$(dir)/sol_metal_v4_$(timestamp)_traj$(traj_id).txt"

    open(filename, "w") do io
        println(io, "# n=$(n)")
        println(io, "# target=$(2n)")
        println(io, "# trajectory_id=$(traj_id)")
        println(io, "# R=$(R)")
        println(io, "# T=$(T)")
        println(io, "# seed=$(seed)")
        println(io, "# α=$(α), β=$(β), γ=$(γ), δ=$(δ)")
        println(io, "# method=Metal GPU Line-Based Custom RK4 Kernel (v4: logits+sigmoid+density)")
        println(io, "# col_normalization=$(col_normalization)")
        println(io, "# timestamp=$(Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SSZ"))")
        println(io, "#")
        println(io, "# Grid (0/1):")
        for i in 1:n
            println(io, join(Int.(grid[i, :]), " "))
        end
        println(io, "#")
        println(io, "# Coordinates (row, col):")
        for i in 1:n, j in 1:n
            grid[i, j] && println(io, "($i, $j)")
        end
    end

    println("  Saved: $filename")
end

# ============================================================================
# Main
# ============================================================================

function main()
    args = parse_cli_args(ARGS)

    n = args["n"]
    R = args["R"]
    T = Float32(args["T"])
    dt = Float32(args["dt"])
    outdir = args["outdir"]
    quiet = args["quiet"]
    verbose = !quiet
    batch_size = args["batch-size"]
    max_batches = args["max-batches"]
    coeff_mode = args["coeff-mode"]
    col_norm_mode = args["col-normalization"]

    if n < 2
        println("ERROR: n must be >= 2")
        return 1
    end
    if R <= 0
        println("ERROR: R must be > 0")
        return 1
    end
    if T <= 0
        println("ERROR: T must be > 0")
        return 1
    end
    if dt <= 0
        println("ERROR: dt must be > 0")
        return 1
    end
    if batch_size <= 0
        println("ERROR: batch-size must be > 0")
        return 1
    end
    if max_batches < 0
        println("ERROR: max-batches must be >= 0")
        return 1
    end
    if !(lowercase(col_norm_mode) in ("mean-incidence", "none"))
        println("ERROR: col-normalization must be one of: mean-incidence, none")
        return 1
    end

    seed = if isnothing(args["seed"])
        rand(RandomDevice(), UInt64)
    else
        args["seed"]
    end

    verbose && println("Checking Metal GPU...")
    try
        dev = Metal.current_device()
        verbose && println("  Device: $(dev)")
    catch e
        println("ERROR: No Metal GPU available: $e")
        return 1
    end

    verbose && println("Precomputing lines...")
    t0_lines = time()
    line_offsets_cpu, line_points_cpu = compute_lines(n)
    lines_elapsed = time() - t0_lines

    line_count, packed_points, max_line_len, triples_equiv = line_stats(line_offsets_cpu)
    verbose && @printf("  Lines: %d | Packed points: %d | Max len: %d | Triple-equiv: %d | %.3fs\n",
                       line_count, packed_points, max_line_len, triples_equiv, lines_elapsed)

    point_col_scale_cpu, mean_inc, min_inc, max_inc, col_norm_mode_l = compute_point_collinearity_scale(
        n, line_offsets_cpu, line_points_cpu; mode=col_norm_mode
    )

    if verbose
        if col_norm_mode_l == "mean-incidence"
            @printf("  Collinearity normalization: %s | incidence mean=%.3f, min=%.3f, max=%.3f\n",
                    col_norm_mode_l, mean_inc, min_inc, max_inc)
        else
            @printf("  Collinearity normalization: %s\n", col_norm_mode_l)
        end
    end

    alpha_override = args["alpha"]
    gamma_override = args["gamma"]
    δ = Float32(args["delta"])
    β = Float32(args["beta"])

    α, γ, base_α, base_γ, mode_l, avg_triples_per_var, col_scale = choose_coefficients(
        n,
        line_offsets_cpu;
        mode=coeff_mode,
        normalization_mode=col_norm_mode_l,
        alpha_override=alpha_override,
        gamma_override=gamma_override,
    )

    if verbose
        println("Coefficient selection:")
        @printf("  mode=%s | base α=%.3f, γ=%.3f\n", mode_l, base_α, base_γ)
        if mode_l == "density"
            if isnan(avg_triples_per_var)
                println("  density stats: small-n fallback to legacy scaling")
            else
                @printf("  density stats: avg triples/var=%.3f, col-scale=%.4f\n",
                        avg_triples_per_var, col_scale)
            end
        elseif mode_l == "normalized"
            @printf("  normalized mode active with col-normalization=%s\n", col_norm_mode_l)
        end
        if !isnothing(alpha_override) || !isnothing(gamma_override)
            @printf("  overrides applied -> α=%.3f, γ=%.3f\n", α, γ)
        end
        if δ > 0
            println("  density target enabled: δ>0. Consider using --beta 0.0 to avoid double-driving density.")
        end
    end

    cfg = Config(n=n, R=R, T=T, dt=dt, α=α, β=β, γ=γ, δ=δ)

    success, grid, elapsed, stats, used_seed = solve_metal(
        cfg,
        line_offsets_cpu,
        line_points_cpu,
        point_col_scale_cpu,
        seed,
        outdir;
        verbose=verbose,
        batch_size=batch_size,
        max_batches=max_batches,
        col_normalization=col_norm_mode_l,
    )

    if success
        println()
        println("Reproduce exact solution:")
        println("julia --project=. $(PROGRAM_FILE) $(n) --R $(R) --T $(T) --dt $(dt) --coeff-mode $(mode_l) --col-normalization $(col_norm_mode_l) --alpha $(cfg.α) --beta $(cfg.β) --gamma $(cfg.γ) --delta $(cfg.δ) --seed $(used_seed) --batch-size $(batch_size) --max-batches $(max_batches) --outdir $(outdir)")
    end

    return success ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(run_with_terminal_log("metal_v4", ARGS) do
        main()
    end)
end
