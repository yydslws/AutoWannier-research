using Test
include(joinpath(@__DIR__, "..", "workflow", "trial_compare.jl"))
using .TrialCompare

T(; kw...) = Dict{String,Any}(String(k) => v for (k, v) in kw)
const BASE = (mode="split_joint_manifold", nb=281, nw=179, kmesh=[4, 4, 4], frozen=0.0, optimizer="cg")

@testset "TrialCompare" begin
    split = T(; BASE..., rms=7.11, max=35.7, sp=0, ms=79, label="split")
    joint = T(; BASE..., mode="joint_manifold", optimizer="lbfgs", rms=4.72, max=22.5, sp=142, ms=0, build_sp=40)
    staged = T(; BASE..., mode="joint_manifold", optimizer="lbfgs", warm="split", rms=4.23, max=25.1, sp=135, ms=0, build_sp=40)

    @test changed_variables(split, joint) == ["mode", "optimizer"]
    @test compare_trials(split, joint) === :tradeoff
    @test nw_effect(split, joint) === :not_comparable

    # task-book replay: Split -> pure Joint / staged must not end in refine_kmesh
    for j in (joint, staged)
        d = next_action([split, j]; tol_meV=1.0)
        @test d["action"] != "refine_kmesh"
        @test d["keep"] == "both"
        @test d["action"] == "adjust_joint"          # extra levels already at build points
    end
    # same route, build complete, internal misses -> Split capacity
    d = next_action([joint, T(; BASE..., rms=7.11, max=35.7, sp=0, ms=79)]; tol_meV=1.0)
    @test d["action"] == "split_capacity"

    # NW ladder judged only on NW-only changes
    a = T(; BASE..., nw=144, rms=23.97, max=287.0, sp=0, ms=3)
    b = T(; BASE..., nw=152, rms=8.06, max=27.4, sp=0, ms=3)
    @test compare_trials(a, b) === :improved            # same 0/3, but the 287 meV anomaly is gone
    @test nw_effect(a, b) === :helped
    a2 = T(; BASE..., nw=144, rms=9.5, max=28.0, sp=0, ms=3)
    @test compare_trials(a2, b) === :rms_only           # RMS alone is not an improvement ...
    @test nw_effect(a2, b) === :no_gain                 # ... so it does not prove NW helped
    c = T(; BASE..., nw=208, rms=8.68, max=28.6, sp=0, ms=46)
    p = T(; BASE..., nw=168, rms=8.10, max=27.5, sp=0, ms=78)
    @test nw_effect(p, c) === :helped
    @test next_action([p, c]; tol_meV=1.0)["action"] == "raise_nw"
    # mesh only after an NW-only increase stopped helping and the back-probe was spent
    q = T(; BASE..., nw=240, rms=8.7, max=28.0, sp=0, ms=45)
    @test next_action([c, q]; tol_meV=1.0, probed_back=true)["action"] == "refine_kmesh"
    # a mesh change is not an NW change
    m = T(; BASE..., nw=168, kmesh=[5, 5, 5], rms=8.26, max=30.0, sp=0, ms=60)
    @test nw_effect(p, m) === :not_comparable
    @test next_action([p, m]; tol_meV=1.0)["action"] == "compare_candidates"
    # accept
    @test next_action([T(; BASE..., rms=0.8, max=2.0, sp=0, ms=0)]; tol_meV=1.0)["action"] == "accept"
end
