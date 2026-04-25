#!/usr/bin/env julia
# N3L Pure Gradient Flow — CPU Version with OrdinaryDiffEq
# ===================================================================
# This version uses OrdinaryDiffEq.jl for time integration, separating
# the physics (gradient computation) from the solver. It is cleaner,
# more modular, and retains all original features (CLI, coefficient modes,
# collinearity normalization, validation, and solution saving).

using OrdinaryDiffEq
using DiffEqCallbacks
using LinearAlgebra
using Random
using Printf
using Dates
using ArgParse
using DiffEqCallbacks

# ============================================================================
# Constants
# ============================================================================
const MAX_STATE_DIM = 1024  # kept for compatibility, not used in CPU version

# ============================================================================
# Deterministic RNG Helpers (unchanged)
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
end

# ============================================================================
# Coefficient Selection (unchanged from your original)
# ============================================================================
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
    γ = n <= 16 ? 4.5f0 : 4.0f0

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
# Precompute Collinear Lines (exact triple-equivalent representation)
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

    line_offsets = Int32[1]  # CSR offsets, 1-based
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
# ODE Definition: N3L Gradient (Clean, Generic)
# ============================================================================
"""
    n3l_gradient!(du, u, p, t)

Compute the in-place derivative for the N3L gradient flow.
`p` is a named tuple containing:
  - line_offsets, line_points, point_col_scale (precomputed line data)
  - α, β, γ (coefficients)
  - N, L (dimensions)
"""
function n3l_gradient!(du, u, p, t)
    # Extract parameters manually to avoid macro dependencies
    line_offsets = p.line_offsets
    line_points = p.line_points
    point_col_scale = p.point_col_scale
    α = p.α
    β = p.β
    γ = p.γ
    N = p.N
    L = p.L

    # Local reaction term (broadcasted)
    @. du = β - γ * u * (2.0f0 - 6.0f0 * u + 4.0f0 * u * u)

    # Non-local triple-energy term: loop over lines
    @inbounds for l in 1:L
        start_idx = line_offsets[l]
        stop_idx = line_offsets[l + 1] - 1

        # Compute S1 = sum(u) and S2 = sum(u^2) on this line
        s1 = 0.0f0
        s2 = 0.0f0
        for idx in start_idx:stop_idx
            p_idx = line_points[idx]
            x = u[p_idx]
            s1 += x
            s2 += x * x
        end

        # For each point on the line, subtract α * scale * (sum of pairs excluding itself)
        for idx in start_idx:stop_idx
            p_idx = line_points[idx]
            xi = u[p_idx]
            s1o = s1 - xi
            s2o = s2 - xi * xi
            pair_sum = 0.5f0 * (s1o * s1o - s2o)
            scale = point_col_scale[p_idx]
            du[p_idx] -= α * scale * pair_sum
        end
    end
    return nothing
end

# ============================================================================
# Box Constraint [0,1] via Manifold Projection
# ============================================================================
# function project_hypercube!(u, integrator)
#     @. u = clamp(u, 0.0f0, 1.0f0)
# end

# # const box_constraint_cb = ManifoldProjection(project_hypercube!; save=true)
# const box_constraint_cb = PositiveDomain(u_max=1.0f0, save=true)

function clamp_step!(integrator)
    @. integrator.u = clamp(integrator.u, 0.0f0, 1.0f0)
    return nothing
end

const box_constraint_cb = DiscreteCallback(
    Returns(true),  # always trigger after each step
    clamp_step!,
    save_positions = (true, true)  # save both pre- and post-step states
)

# ============================================================================
# Initial Conditions (unchanged)
# ============================================================================
function generate_initial_conditions(n::Int, R::Int, seed::UInt64)
    N = n * n
    target_density = Float32(2 * n) / Float32(N)
    a = max(0.5f0, 2.0f0 * target_density)
    b = max(0.5f0, 2.0f0 * (1.0f0 - target_density))

    state = Matrix{Float32}(undef, N, R)
    for traj in 1:R
        traj_seed = splitmix64(seed ⊻ UInt64(n) ⊻ (UInt64(traj) << 1))
        rng = Xoshiro(traj_seed)
        for i in 1:N
            u = Float32(rand(rng))^(1.0f0 / a)
            v = Float32(rand(rng))^(1.0f0 / b)
            state[i, traj] = u / (u + v)
        end
    end
    return state
end

# ============================================================================
# Validation (unchanged)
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
# Solver Wrapper (CPU version)
# ============================================================================
function solve_n3l_cpu(
    cfg::Config,
    line_offsets::Vector{Int32},
    line_points::Vector{Int32},
    point_col_scale::Vector{Float32},
    seed::UInt64,
    outdir::String;
    verbose::Bool=true,
    ensemble::Bool=false,   # if true, use EnsembleProblem for multithreading
)
    n = cfg.n
    N = n * n
    L = length(line_offsets) - 1
    target = 2 * n
    tspan = (0.0f0, cfg.T)

    p = (;
        line_offsets = line_offsets,
        line_points = line_points,
        point_col_scale = point_col_scale,
        α = cfg.α,
        β = cfg.β,
        γ = cfg.γ,
        N = Int32(N),
        L = Int32(L),
    )

    verbose && println("="^60)
    verbose && println("N3L Gradient Flow — CPU with OrdinaryDiffEq")
    verbose && println("="^60)
    verbose && @printf("n=%d, target=%d | α=%.3f, β=%.1f, γ=%.3f\n", n, target, cfg.α, cfg.β, cfg.γ)
    verbose && @printf("T=%.3fs, dt=%.4f, steps=%d\n", cfg.T, cfg.dt, round(Int, cfg.T / cfg.dt))
    verbose && @printf("Seed: %d\n", seed)
    verbose && @printf("Lines: %d | Points per line: %d\n", L, length(line_points))
    verbose && "-"^60

    U0 = generate_initial_conditions(n, cfg.R, seed)

    if ensemble && cfg.R > 1
        verbose && println("Using EnsembleProblem with $(Threads.nthreads()) threads...")
        prob = EnsembleProblem(
            ODEProblem(n3l_gradient!, U0[:, 1], tspan, p),  # prototype
            safetycopy = false,   # ← fixed keyword (was safety_copy)
            output_func = (sol, i) -> (sol.u[end], false),
            prob_func = (prob, i, repeat) -> remake(prob, u0 = U0[:, i])
        )
        sim = solve(prob, RK4(), dt=cfg.dt, adaptive=false,
                    trajectories=cfg.R, callback=box_constraint_cb,
                    ensemble = EnsembleThreads())
        results = hcat(sim.u...)
    else
        # sequential loop (unchanged)
        results = similar(U0)
        verbose && println("Solving $(cfg.R) trajectories sequentially...")
        for traj in 1:cfg.R
            if verbose && mod(traj, max(1, div(cfg.R, 10))) == 0
                @printf("  Trajectory %d/%d\n", traj, cfg.R)
            end
            prob = ODEProblem(n3l_gradient!, U0[:, traj], tspan, p)
            sol = solve(prob, RK4(), dt=cfg.dt, adaptive=false, callback=box_constraint_cb)
            results[:, traj] = sol.u[end]
        end
    end

    # Validate results
    solution_found = false
    solution_grid = nothing
    solution_traj_id = 0
    best_viols = typemax(Int)
    violation_histogram = Dict{Int, Int}()

    for traj in 1:cfg.R
        x_final = @view results[:, traj]
        x_bin = topk_mask(x_final, target)
        viols = count_violations_lines(x_bin, line_offsets, line_points)
        violation_histogram[viols] = get(violation_histogram, viols, 0) + 1
        if viols < best_viols
            best_viols = viols
        end
        if viols == 0 && !solution_found
            solution_found = true
            solution_grid = reshape(x_bin, (n, n))
            solution_traj_id = traj
            verbose && @printf("\n>>> SOLUTION FOUND in trajectory %d <<<\n", traj)
            # Optionally break early if you want
            # break
        end
    end

    # Reporting
    if verbose
        println("-"^60)
        if solution_found
            println("SUCCESS")
        else
            println("NO SOLUTION FOUND")
        end
        @printf("Tried %d trajectories. Best violations: %d\n", cfg.R, best_viols)
        println("\nViolation distribution:")
        for v in sort!(collect(keys(violation_histogram)))
            cnt = violation_histogram[v]
            pct = 100 * cnt / cfg.R
            bar = repeat("#", min(40, round(Int, pct / 2)))
            @printf("  %2d violations: %5d (%5.2f%%) %s\n", v, cnt, pct, bar)
        end
    end

    # Save solution if found
    if solution_found
        save_solution(n, solution_grid, solution_traj_id, cfg.R, cfg.T, seed, cfg.α, cfg.γ, outdir;
                      col_normalization="mean-incidence")  # adjust if needed
    end

    return solution_found, solution_grid, best_viols, violation_histogram
end

# ============================================================================
# Utility: Save solution (unchanged from your original)
# ============================================================================
function save_solution(n, grid, traj_id, R, T, seed, α, γ, outdir; col_normalization::String="mean-incidence")
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    dir = "$(outdir)/$(n)"
    mkpath(dir)
    filename = "$(dir)/sol_cpu_$(timestamp)_traj$(traj_id).txt"

    open(filename, "w") do io
        println(io, "# n=$(n)")
        println(io, "# target=$(2n)")
        println(io, "# trajectory_id=$(traj_id)")
        println(io, "# R=$(R)")
        println(io, "# T=$(T)")
        println(io, "# seed=$(seed)")
        println(io, "# α=$(α), β=1.0, γ=$(γ)")
        println(io, "# method=CPU OrdinaryDiffEq RK4")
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
# CLI Argument Parsing (unchanged from your original)
# ============================================================================
function parse_cli_args(args)
    s = ArgParseSettings(
        description = "N3L Gradient Flow — CPU Version with OrdinaryDiffEq",
        version = "4.0.0",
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
        "--ensemble"
            help = "Use EnsembleProblem with multithreading (experimental)"
            action = :store_true
    end

    return parse_args(args, s)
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
    ensemble = args["ensemble"]
    coeff_mode = args["coeff-mode"]
    col_norm_mode = args["col-normalization"]

    # Basic validation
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
    if !(lowercase(col_norm_mode) in ("mean-incidence", "none"))
        println("ERROR: col-normalization must be one of: mean-incidence, none")
        return 1
    end

    seed = if isnothing(args["seed"])
        rand(RandomDevice(), UInt64)
    else
        args["seed"]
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
    end

    cfg = Config(n=n, R=R, T=T, dt=dt, α=α, γ=γ)

    success, grid, best_viols, hist = solve_n3l_cpu(
        cfg,
        line_offsets_cpu,
        line_points_cpu,
        point_col_scale_cpu,
        seed,
        outdir;
        verbose=verbose,
        ensemble=ensemble,
    )

    if success
        println()
        println("Reproduce exact solution:")
        println("julia --project=. $(PROGRAM_FILE) $(n) --R $(R) --T $(T) --dt $(dt) --coeff-mode $(mode_l) --col-normalization $(col_norm_mode_l) --alpha $(cfg.α) --gamma $(cfg.γ) --seed $(seed) --outdir $(outdir)")
    end

    return success ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end