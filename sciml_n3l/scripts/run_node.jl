"""
Run SciML-NODE (physics-informed Neural ODE) sweep.

Usage:
    julia --project=. scripts/run_node.jl
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using SciMLN3L

const NS = haskey(ENV, "SCIML_NS") ? eval(Meta.parse(ENV["SCIML_NS"])) : [8, 10, 12]
const R = parse(Int, get(ENV, "SCIML_R", "20"))
const ADAM_ITERS = parse(Int, get(ENV, "SCIML_ADAM_ITERS", "500"))
const LBFGS_ITERS = parse(Int, get(ENV, "SCIML_LBFGS_ITERS", "100"))
const T = parse(Float64, get(ENV, "SCIML_T", "5.0"))
const B = parse(Int, get(ENV, "SCIML_B", "4"))

println("=== SciML-NODE sweep ===")
println("ns = $NS, R = $R, adam = $ADAM_ITERS, lbfgs = $LBFGS_ITERS, T = $T, B = $B")

summary = sweep(:NODE;
                ns=NS, R=R, T=T, B=B,
                adam_iters=ADAM_ITERS, lbfgs_iters=LBFGS_ITERS,
                verbose=true)

println("\n=== Summary (NODE) ===")
for row in summary
    println(row)
end
