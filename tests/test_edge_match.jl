using Test
include(joinpath(@__DIR__, "..", "workflow", "edge_match.jl"))
using .EdgeMatch

ref(ao, win; ef=0.0) = Dict{String,Any}("window" => win, "ef" => ef, "ref_full" => [ao])

@testset "EdgeMatch" begin
    # true missing level kept (task-book example)
    m = score_reference(ref([-0.3, -0.19, 0.0, 0.10, 0.3], [-0.2, 0.2]), [[-0.3, -0.19, 0.0, 0.3]])
    @test (m["true_missing"], m["true_spurious"], m["cross_lo"], m["cross_hi"]) == (1, 0, 0, 0)
    @test m["deep_missing"] == 1                     # 0.10 eV is 100 meV from the top edge
    m = score_reference(ref([-0.3, -0.19, 0.0, 0.18, 0.3], [-0.2, 0.2]), [[-0.3, -0.19, 0.0, 0.3]])
    @test (m["true_missing"], m["deep_missing"]) == (1, 0)   # 20 meV below the edge: edge zone
    # Cu4-like edge slip: one level slides in at the bottom, one out at the top -> crossings, small error
    ao = [-0.3, -0.256, -0.236, -0.218, -0.2, 0.104, 0.125, 0.135, 0.157, 0.167, 0.194, 0.197, 0.227, 0.246, 0.3]
    w = [-0.3, -0.249, -0.232, -0.219, -0.186, 0.103, 0.12, 0.127, 0.141, 0.168, 0.19, 0.2, 0.229, 0.253, 0.3]
    m = score_reference(ref(ao, [-0.25, 0.25]), [w])
    @test (m["true_missing"], m["true_spurious"], m["cross_lo"], m["cross_hi"]) == (0, 0, 1, 1)
    @test m["max_meV"] < 20
    # near-E_F ghost
    m = score_reference(ref([-0.3, -0.1, 0.1, 0.3], [-0.2, 0.2]), [[-0.3, -0.1, 0.01, 0.1, 0.3]])
    @test (m["true_spurious"], m["near_ef_spurious"]) == (1, 1)
    # selection: complete & within tol beats lower RMS with defects; then smaller NW
    R(nw, rms, ms, sp; nm=0) = Dict{String,Any}("num_wann" => nw, "edge_match" => Dict{String,Any}(
        "rms_meV" => rms, "true_missing" => ms, "true_spurious" => sp, "near_ef_missing" => nm, "near_ef_spurious" => 0))
    rs = [R(240, 7.1, 5, 0), R(179, 5.5, 0, 266; nm=0), R(208, 8.8, 24, 0; nm=3)]
    @test choose_metal(rs, 10.0)["num_wann"] == 240
    rs2 = [R(152, 7.7, 4, 0), R(144, 8.2, 2, 0)]
    @test choose_metal(rs2, 10.0)["num_wann"] == 144
    @test choose_metal([R(208, 9.0, 0, 0), R(240, 8.0, 0, 0)], 10.0)["num_wann"] == 208
    @test metal_passed(R(208, 9.0, 0, 0), 10.0) && !metal_passed(R(208, 9.0, 1, 0), 10.0)
    @test metal_select_active("auto", [6.9, 7.4], 7.2) && !metal_select_active("auto", [6.9, 7.1], 7.2)
end

include(joinpath(@__DIR__, "..", "workflow", "diagnostic_router.jl"))
using .DiagnosticRouter

@testset "DiagnosticRouter metal branch (tasks 37/39/42/44)" begin
    M(; rms=8.0, ms=0, sp=0, near=0, nw=152, deep=0) = Dict{String,Any}("num_wann" => nw, "target_rms_meV" => 30.0,
        "edge_match" => Dict{String,Any}("rms_meV" => rms, "true_missing" => ms, "true_spurious" => sp,
                                         "near_ef_missing" => near, "near_ef_spurious" => 0, "deep_missing" => deep))
    kw = (tol_meV=10.0, nf=40, n_span=60, nb=256, nw_saturated=false, axis_edge_meV=[1.0, 1.0, 1.0],
          next_mesh=[5, 5, 5], can_expand_nb=true)
    act(m; k...) = diagnose_failure(m; kw..., k...)["recommended_action"]
    @test act(M()) == "stop_report_boundary"                                   # complete, within tol
    @test act(M(ms=2)) == "stop_report_boundary"                               # task 44: <= 2 edge states, residue listed
    @test act(M(ms=2, deep=2)) == "refine_anisotropic_kmesh"                   # deep in the window: try the mesh once
    @test act(M(ms=2, deep=2); next_mesh=nothing) == "escalate_nw"            # no mesh: the one NW step
    @test act(M(ms=2, deep=2); next_mesh=nothing, action_stall_counts=Dict("escalate_nw" => 1)) == "stop_report_boundary"
    @test act(M(ms=4)) == "escalate_nw"                                        # near-E_F clean: one NW step
    @test act(M(ms=4); action_stall_counts=Dict("escalate_nw" => 1)) == "stop_report_boundary"   # it did not help
    @test act(M(ms=4); nw_saturated=true) == "stop_report_boundary"            # never expand NB for edge-only defects
    @test act(M(ms=10, near=3); metal_nw_step_weak=true) == "refine_anisotropic_kmesh"   # task 42: weak NW step -> mesh
    @test act(M(ms=10, near=3); metal_nw_step_weak=true, next_mesh=nothing) == "escalate_nw"
    @test act(M(ms=10, near=3)) == "escalate_nw"
    @test act(M(ms=10, near=3); action_stall_counts=Dict("escalate_nw" => 2)) == "refine_anisotropic_kmesh"
    @test act(M(ms=10, near=3); nw_saturated=true, next_mesh=nothing) == "expand_num_band"
    @test act(M(sp=50)) == "switch_disentanglement_or_smooth_freeze"
    @test act(M(ms=2, sp=1, deep=1); nw_saturated=true, next_mesh=nothing) == "stop_report_boundary"   # task 50
    @test act(M(ms=2, sp=1, near=1); nw_saturated=true, next_mesh=nothing) != "stop_report_boundary"   # not clean near E_F
    @test act(M(rms=12.0)) == "switch_disentanglement_or_smooth_freeze"
    @test act(M(nw=30)) == "escalate_nw"                                       # below the NW floor
    # task 46: refined mesh -- one step down first, then one step up only if it is warranted
    S(; dt=false, dh=false, ut=false, uh=false, sg=false) = (down_tried=dt, down_helped=dh, up_tried=ut, up_helped=uh, sp_grew=sg)
    rf = (metal_on_refined=true, next_mesh=nothing)
    @test act(M(ms=3, deep=2); rf..., metal_search=S()) == "descend_nw"
    @test act(M(ms=0, sp=1, deep=1); rf..., metal_search=S()) == "descend_nw"      # deep spurious state
    @test act(M(ms=4); rf..., metal_search=S(sg=true)) == "descend_nw"             # last step up added spurious
    @test act(M(ms=4, near=2); rf..., metal_search=S(sg=true)) == "descend_nw"     # near-E_F missing: down first too
    @test act(M(ms=5, near=3); rf..., metal_search=S()) == "descend_nw"
    @test act(M(ms=2); rf..., metal_search=S()) == "stop_report_boundary"           # only edge states: residue listed
    @test act(M(ms=3); rf..., metal_search=S(dt=true, uh=true)) == "escalate_nw"
    @test act(M(ms=3); rf..., metal_search=S(dt=true, uh=true, ut=true)) == "stop_report_boundary"
    @test act(M(ms=3); rf..., metal_search=S(dt=true, dh=true, uh=true)) == "stop_report_boundary"
    @test act(M(ms=3, deep=2); rf..., metal_search=S(), action_stall_counts=Dict("descend_nw" => 2),
              exhausted_actions=Set(["descend_nw"])) != "descend_nw"
end

@testset "general internal points" begin
    g = FewbandLib_general = EdgeMatch.general_points([4, 4, 4], 8)
    @test length(g) == 8
    @test g == EdgeMatch.general_points([4, 4, 4], 8)
    @test all(k -> !all(a -> abs(k[a] * 4 - round(k[a] * 4)) < 0.15, 1:3), g)
    g2 = EdgeMatch.general_points([6, 6, 1], 4; periodic=[true, true, false])
    @test all(k -> k[3] == 0.0, g2)
end
