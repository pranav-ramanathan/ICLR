"""
Experiment runner: sweep n ∈ {8,10,12,14,16,19} for a given method (GF or NODE).
"""

using JLD2, Random, StableRNGs, Statistics

"""
    run_trajectories(rhs!, p, N, T, R, triples, lines; rng, τ=0.5, repair=true)
        -> Vector{NamedTuple}

Run R trajectories from random init conditions. Returns per-trajectory metrics.
"""
function run_trajectories(rhs!, p, N::Int, T::Real, R::Int,
                          triples::Vector{NTuple{3,Int}},
                          lines::Vector{Vector{Int}};
                          rng::AbstractRNG=Random.default_rng(),
                          τ::Real=0.5, repair::Bool=true)
    results = NamedTuple[]
    inference_times = Float64[]
    for r in 1:R
        x0 = rand(rng, N)
        t0 = time()
        xT = predict(rhs!, x0, (0.0, T), p; saveat=T)[:, end]
        push!(inference_times, time() - t0)
        g = discretize(xT, triples, lines; τ=τ, repair=repair)
        feas = is_feasible(g, triples)
        pts = count(g)
        push!(results, (
            run = r,
            feasible = feas,
            points = pts,
            inference_time = inference_times[end],
        ))
    end
    return results
end

"""
    save_results(filepath, n, method, results, p_trained, losses, train_time)

JLD2 dump.
"""
function save_results(filepath::String, n::Int, method::Symbol, results, p_trained, losses, train_time::Real)
    JLD2.jldsave(filepath;
                 n=n, method=String(method),
                 results=results,
                 p_trained=p_trained,
                 losses=losses,
                 train_time=train_time,
                 summary=summarize(results))
end

"""
    sweep(method::Symbol; ns=[8,10,12,14,16,19], R=100, T=5.0, B=8,
          adam_iters=2000, lbfgs_iters=500, lr=0.01,
          α0=5.0, β0=1.0, γ0=2.0, results_dir, seed=1234)

Run full experimental sweep for a method. method ∈ (:GF, :NODE).
"""
function sweep(method::Symbol;
               ns::AbstractVector{Int}=[8, 10, 12, 14, 16, 19],
               R::Int=100, T::Real=5.0, B::Int=8,
               adam_iters::Int=2000, lbfgs_iters::Int=500, lr::Real=0.01,
               α0::Real=5.0, β0::Real=1.0, γ0::Real=2.0,
               results_dir::String=joinpath(@__DIR__, "..", "results"),
               seed::Int=1234,
               verbose::Bool=true)
    @assert method in (:GF, :NODE) "method must be :GF or :NODE"
    isdir(results_dir) || mkpath(results_dir)
    summary_rows = NamedTuple[]
    for n in ns
        verbose && println("\n========== n = $n, method = $method ==========")
        rng = StableRNG(seed + n)
        N = n * n
        triples = load_or_compute_triples(n)
        lines = grid_lines(n)
        verbose && println("|L| = $(length(triples)) triples, $(length(lines)) maximal lines")

        # Build RHS + initial parameters per method
        if method == :GF
            rhs! = make_gf_rhs(triples)
            p0 = ComponentVector(α=Float64(α0), β=Float64(β0), γ=Float64(γ0))
        else
            nn, ps, st = build_nn(N; rng=rng)
            rhs! = make_node_rhs(triples, nn, st)
            p0 = ComponentVector(α=Float64(α0), β=Float64(β0), γ=Float64(γ0),
                                 θ=ComponentVector(ps))
        end

        # Sample-batch closure
        sample_batch_fn = function (r)
            (x0=[rand(r, N) for _ in 1:B],)
        end

        # Train
        t0 = time()
        p_trained, losses = try
            train!(p0, rhs!, sample_batch_fn, Float64(T), triples;
                   adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, lr=lr,
                   verbose=verbose, log_every=max(1, adam_iters ÷ 20),
                   rng=rng)
        catch err
            @warn "Training failed at n=$n method=$method" exception=(err, catch_backtrace())
            (p0, Float64[])
        end
        train_time = time() - t0

        # Evaluate
        results = run_trajectories(rhs!, p_trained, N, Float64(T), R, triples, lines;
                                    rng=rng)
        s = summarize(results)
        push!(summary_rows, (n=n, method=method, train_time=train_time, s...))
        verbose && println("Summary: ", s, "  train_time=$(round(train_time, digits=2))s")

        # Save
        fp = joinpath(results_dir, "n$(n)_$(string(method)).jld2")
        save_results(fp, n, method, results, p_trained, losses, train_time)
        verbose && println("Saved → $fp")
    end
    return summary_rows
end
