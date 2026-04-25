using Test
using SciMLN3L

@testset "SciMLN3L" begin
    include("test_collinear.jl")
    include("test_energy_grad.jl")
    include("test_discretize.jl")
    include("test_dynamics.jl")
end
