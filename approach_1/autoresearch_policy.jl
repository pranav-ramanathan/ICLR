module AutoResearchPolicy

export SearchPolicy, policy_for_n, score_candidate, apply_local_repair!

Base.@kwdef struct SearchPolicy
    alpha::Float64 = 10.0
    gamma::Float64 = 4.5
    coeff_mode::String = "normalized"
    col_normalization::String = "mean-incidence"
    init_mode::String = "beta"
    init_bias_scale::Float64 = 2.0
    repair_steps::Int = 0
end

function policy_for_n(n::Int)
    if n <= 10
        return SearchPolicy(
            alpha = 10.0 * (n / 6),
            gamma = 5.0,
            coeff_mode = "normalized",
            col_normalization = "mean-incidence",
            init_mode = "beta",
            init_bias_scale = 2.0,
            repair_steps = 0,
        )
    elseif n <= 16
        return SearchPolicy(
            alpha = 10.0,
            gamma = 4.5,
            coeff_mode = "normalized",
            col_normalization = "mean-incidence",
            init_mode = "beta",
            init_bias_scale = 2.0,
            repair_steps = 1,
        )
    else
        return SearchPolicy(
            alpha = 8.0,
            gamma = 4.0,
            coeff_mode = "normalized",
            col_normalization = "mean-incidence",
            init_mode = "beta",
            init_bias_scale = 2.2,
            repair_steps = 2,
        )
    end
end

function score_candidate(; solved::Int, total::Int, median_time::Float64, median_traj::Float64, crashes::Int=0)
    solve_rate = total == 0 ? 0.0 : solved / total
    return 10_000.0 * solve_rate - 25.0 * median_time - 0.01 * median_traj - 500.0 * crashes
end

function apply_local_repair!(::Any...)
    return nothing
end

end
