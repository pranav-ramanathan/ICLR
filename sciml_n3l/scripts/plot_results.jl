"""
Aggregate results across n and methods, produce plots + REPORT.md.

Usage:
    julia --project=. scripts/plot_results.jl
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using JLD2, Plots, Statistics, Printf, Dates

results_dir = joinpath(@__DIR__, "..", "results")
isdir(results_dir) || error("No results dir: $results_dir")

files = filter(f -> endswith(f, ".jld2"), readdir(results_dir))
isempty(files) && error("No .jld2 files in $results_dir")

records = NamedTuple[]
for f in files
    fp = joinpath(results_dir, f)
    d = JLD2.load(fp)
    push!(records, (
        n = Int(d["n"]),
        method = d["method"],
        train_time = d["train_time"],
        summary = d["summary"],
    ))
end

methods = unique(r.method for r in records)
ns = sort(unique(r.n for r in records))

# Build plots: feasibility-vs-n + best-of-R-vs-n per method
p_feas = plot(xlabel="n", ylabel="feasible rate", legend=:bottomleft, title="Feasibility vs grid size")
p_best = plot(xlabel="n", ylabel="best-of-R points", legend=:topleft, title="Best feasible point count vs n")
p_time = plot(xlabel="n", ylabel="train time (s)", legend=:topleft, title="Training time vs n", yaxis=:log10)

for m in methods
    rs = sort(filter(r -> r.method == m, records); by=r -> r.n)
    xs = [r.n for r in rs]
    feas = [r.summary.feasible_rate for r in rs]
    best = [r.summary.best_of_R for r in rs]
    tt = [r.train_time for r in rs]
    plot!(p_feas, xs, feas, marker=:circle, label=m)
    plot!(p_best, xs, best, marker=:circle, label=m)
    plot!(p_time, xs, tt, marker=:circle, label=m)
end

savefig(p_feas, joinpath(results_dir, "feasibility.png"))
savefig(p_best, joinpath(results_dir, "best_points.png"))
savefig(p_time, joinpath(results_dir, "train_time.png"))

# Markdown report
open(joinpath(results_dir, "REPORT.md"), "w") do io
    println(io, "# SciML-N3L Results Report\n")
    println(io, "Generated: $(string(Dates.now()))\n")
    println(io, "## Summary table\n")
    println(io, "| n | method | feasible_rate | avg_points | avg_points_feasible | best_of_R | train_time (s) |")
    println(io, "|---|--------|---------------|------------|---------------------|-----------|---------------|")
    for r in sort(records; by=x -> (x.n, x.method))
        s = r.summary
        @printf(io, "| %d | %s | %.3f | %.2f | %.2f | %d | %.2f |\n",
                r.n, r.method, s.feasible_rate, s.avg_points,
                s.avg_points_feasible, s.best_of_R, r.train_time)
    end
    println(io, "\n## Plots\n")
    println(io, "![Feasibility](feasibility.png)\n")
    println(io, "![Best points](best_points.png)\n")
    println(io, "![Train time](train_time.png)\n")
end

println("Wrote plots + REPORT.md to $results_dir")
