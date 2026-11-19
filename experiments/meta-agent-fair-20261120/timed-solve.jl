# Enable compilation counters before importing the solver and its dependencies.
Base.cumulative_compile_timing(true)
const timing_origin=time_ns()
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"runtime_timing.jl"))
RunTiming.start!(timing_origin)
try
    include(joinpath(ROOT,"sparse_calc_scdm_frozen_band.jl"))
    RunTiming.finish!("success")
catch err
    # Persist even errors during SCDM/MLWF, then let Julia print its full stack.
    RunTiming.finish!("error")
    rethrow()
end
