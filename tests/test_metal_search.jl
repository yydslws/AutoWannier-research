using Test
include(joinpath(@__DIR__, "..", "workflow", "metal_search.jl"))
using .MetalSearch

em(; rms=8.0, ms=0, sp=0, nm=0, ns=0, dm=0, ds=0) = Dict{String,Any}("rms_meV" => rms, "true_missing" => ms, "true_spurious" => sp,
    "near_ef_missing" => nm, "near_ef_spurious" => ns, "deep_missing" => dm, "deep_spurious" => ds)
R(nw, e; mesh=[5, 5, 5], nb=320, mode="split_joint_manifold") =
    Dict{String,Any}("num_wann" => nw, "edge_match" => e, "kmesh" => mesh, "outer_nb" => nb, "subspace_opt_mode" => mode)

@testset "MetalSearch comparisons (task 47)" begin
    tol = 10.0
    a = R(296, em(rms=8.0, sp=1)); b = R(304, em(rms=7.5, sp=11, ns=3))
    @test !step_better(a, b, tol) && step_worse(a, b)            # missing turned into spurious near E_F: worse
    @test step_better(b, a, tol)
    @test step_better(R(240, em(rms=10.4, ms=2)), R(240, em(rms=9.8, ms=2)), tol)   # RMS from above to within tol
    @test !step_better(R(240, em(rms=8.0, ms=2)), R(240, em(rms=7.9, ms=2)), tol)   # same defects, tiny gain
    @test step_better(R(240, em(rms=6.0, ms=5, dm=2)), R(264, em(rms=9.0, ms=4)), tol)  # deep before total
    @test defect_key(em(ms=3, sp=2, nm=1, dm=1)) == (1, 1, 5)
end

@testset "MetalSearch steps and seeds (task 46)" begin
    tol = 10.0
    rs = [R(264, em(rms=9.0, ms=6, nm=1); mesh=[4, 4, 4], nb=320), R(296, em(rms=7.9, ms=4); mesh=[4, 4, 4], nb=320),
          R(296, em(rms=8.0, sp=1, dm=1)), R(304, em(rms=7.9, sp=11, ns=3))]
    st = last_step(rs, [5, 5, 5], 320)
    @test st.prev["num_wann"] == 296 && st.cur["num_wann"] == 304
    @test nw_step_weak(rs, [5, 5, 5], 320)                        # 296 -> 304 added defects: weak
    @test !nw_step_weak(rs, [4, 4, 4], 320)                       # 264 -> 296 removed near-E_F defects
    @test refine_seed_nw(rs, [4, 4, 4], tol) == 296               # smallest clean-near-E_F NW within tol
    @test isnothing(refine_seed_nw(rs[1:1], [4, 4, 4], tol))
    @test descend_nw(296, 63) == 264 && descend_nw(264, 63) == 240 && descend_nw(72, 70) == 70 && isnothing(descend_nw(70, 70))
    s = search_state(rs, [5, 5, 5], 320, tol; first_nw=296, prev_mesh=[4, 4, 4], prev_nb=320)
    @test !s.down_tried && s.up_tried && s.sp_grew && !s.up_helped
    s0 = search_state(rs[1:3], [5, 5, 5], 320, tol; first_nw=296, prev_mesh=[4, 4, 4], prev_nb=320)
    @test !s0.down_tried && !s0.up_tried && s0.up_helped && !s0.sp_grew   # falls back to the 4x4x4 step
    rs2 = vcat(rs[1:3], [R(264, em(rms=6.5))])
    s2 = search_state(rs2, [5, 5, 5], 320, tol; first_nw=296)
    @test s2.down_tried && s2.down_helped
    st2 = last_step(rs2, [5, 5, 5], 320)
    @test st2.cur["num_wann"] == 264 && !nw_step_weak(rs2, [5, 5, 5], 320)   # a step down is not an NW-up signal
    # other method on the same mesh/NB is not part of the step
    rs3 = vcat(rs[3:3], [R(312, em(rms=5.0); mode="joint_manifold")])
    @test isnothing(last_step(rs3, [5, 5, 5], 320))
end

@testset "MetalSearch screen order (task 50)" begin
    @test screen_order([66, 99, 192]) == [192, 144, 99, 66]
    @test screen_order([156, 234, 264]) == [264, 234, 156]          # 3/4 of the top is not above the next one
    @test screen_order([146, 219, 296]) == [296, 219, 146]          # 224 would sit within one step of 219
    @test screen_order([192]; lo=38) == [192, 144]
    @test screen_order(Int[]) == Int[]
end
