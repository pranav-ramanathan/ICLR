"""
Run SciML-GF (pure gradient-flow) sweep over n ∈ {8,10,12,14,16,19}.

Usage:
    julia --project=. scripts/run_gf.jl
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L

# Defaults override via env or args if you wish; keep small for first smoke run.
const NS = haskey(ENV, "SCIML_NS") ? eval(Meta.parse(ENV["SCIML_NS"])) : [8, 10, 12]
const R = parse(Int, get(ENV, "SCIML_R", "20"))
const ADAM_ITERS = parse(Int, get(ENV, "SCIML_ADAM_ITERS", "500"))
const LBFGS_ITERS = parse(Int, get(ENV, "SCIML_LBFGS_ITERS", "100"))
const T = parse(Float64, get(ENV, "SCIML_T", "5.0"))
const B = parse(Int, get(ENV, "SCIML_B", "4"))

println("=== SciML-GF sweep ===")
println("ns = $NS, R = $R, adam = $ADAM_ITERS, lbfgs = $LBFGS_ITERS, T = $T, B = $B")

summary = sweep(:GF;
                ns=NS, R=R, T=T, B=B,
                adam_iters=ADAM_ITERS, lbfgs_iters=LBFGS_ITERS,
                verbose=true)

println("\n=== Summary (GF) ===")
for row in summary
    println(row)
end
