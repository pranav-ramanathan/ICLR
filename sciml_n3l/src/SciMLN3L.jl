module SciMLN3L

include("grid.jl")
include("energy.jl")
include("discretize.jl")
include("metrics.jl")
include("dynamics.jl")
include("muon.jl")
using .MuonOpt: Muon
include("train.jl")
include("experiment.jl")

# Public API
export linear_index, is_collinear, compute_collinear_triples, load_or_compute_triples,
       grid_lines
export energy, energy_col, energy_count, energy_bin,
       grad_energy_zygote, grad_energy_fd, grad_energy_analytic
export threshold, local_repair, discretize, count_violating_triples, is_feasible
export feasible_rate, point_count, avg_points, avg_points_feasible_only,
       best_of_R, summarize, @timed_run
export build_nn, make_gf_rhs, make_node_rhs
export make_gf_rhs_sigmoid, make_node_rhs_sigmoid, to_z, from_z
export Muon
export predict, sample_init, energy_loss, teacher_loss, total_loss, train!
export run_trajectories, sweep, save_results

end # module
