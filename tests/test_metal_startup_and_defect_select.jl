using Test, LinearAlgebra, HDF5, JSON

include(joinpath(@__DIR__, "..", "workflow", "edge_match.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_correction.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_select.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_probe.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_delivery_io.jl"))
include(joinpath(@__DIR__, "..", "workflow", "metal_startup_policy.jl"))
include(joinpath(@__DIR__, "..", "workflow", "defect_guided_select.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_auto_hook.jl"))

using .ShiftedCorrection, .ShiftedDeliveryIO, .MetalStartupPolicy, .DefectGuidedSelect, .ShiftedAutoHook

@testset "Task 76: Fast H_k_wann metadata reload & final_em preservation" begin
    mktempdir() do d
        nw, nb, nk = 4, 6, 8
        kb = [Float64[i/2, j/2, l/2] for i in 0:1 for j in 0:1 for l in 0:1]
        Hb = zeros(ComplexF64, nw, nw, nk)
        for b in 1:nk
            Hb[:, :, b] = Diagonal(Float64[1.0, 2.0, 3.0, 4.0] .+ 0.05 * b)
        end
        Rs = [(0,0,0), (1,0,0), (-1,0,0)]
        degs = [1.0, 1.0, 1.0]
        save_hk_wann_with_meta(joinpath(d, "H_k_wann.h5"), Hb, kb, Rs, degs, (2,2,2); nb=nb, n_ao=16)
        # No wannier90_hr.dat and no U_optimized.h5 needed on fast path!
        m = load_base_model(d)
        @test m.nw == nw && m.nb == nb && m.nk == nk && m.n_ao == 16
        @test m.mesh_L == (2, 2, 2) && m.Rs == Rs && m.degs == degs
        @test maximum(abs, m.Hb .- Hb) == 0.0

        # Task 76.3: final_em (independent holdout/off12) must not be overwritten by winner_em (internal)
        em_int = Dict{String,Any}("rms_meV" => 3.25, "max_meV" => 13.0, "true_spurious" => 0, "true_missing" => 0,
                                  "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
        em_ho  = Dict{String,Any}("rms_meV" => 3.99, "max_meV" => 13.1, "true_spurious" => 0, "true_missing" => 1,
                                  "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
        open(io -> JSON.print(io, Dict("edge_match" => em_int)), joinpath(d, "metrics.json"), "w")
        sh_sum = Dict{String,Any}("applied" => true, "exported_hr" => false, "alpha" => 1.0, "keep_frac" => 1.0,
                                  "d_files" => String[], "selection" => Dict{String,Any}("winner_edge_match" => em_int))
        sh_res = (; m=nothing, winner_op=nothing, winner_alphas=(1.0,1.0,1.0), winner_beta=0.0,
                    winner_keep_frac=1.0, winner_em=em_int, summary=sh_sum)
        rep = Dict{String,Any}()
        apply_shifted_final_deliverables!(d, sh_res, nothing, nothing, 0.0, (-0.2, 0.2), rep; export_hr=false, final_em=em_ho)
        @test rep["edge_match"]["true_missing"] == 1
        @test "shifted_delivery_manifest.json" in rep["required_files"]
        @test !("wannier90_tb.dat" in rep["required_files"])
        @test rep["edge_match"]["rms_meV"] == 3.99
        @test rep["selection_edge_match"]["true_missing"] == 0
        @test rep["shifted_correction"]["selection"]["winner_edge_match"]["true_missing"] == 0
        mdoc = JSON.parsefile(joinpath(d, "metrics.json"))
        @test mdoc["edge_match"]["true_missing"] == 1
        @test mdoc["target_rms_meV"] == 3.99
    end
end

@testset "Task 78: MetalStartupPolicy pre-prepare Route B/C/A" begin
    p3 = [true, true, true]
    # Al5 & Cu6: large 3D entangled metal -> Route B goes direct 4^3
    r_al5 = decide_startup_kmesh([2,2,2]; periodic_axes=p3, metal_active=true, n_ao=6487, nf_probe=73, n_span_probe=73, lu_mem_gb=4.43, ram_budget_gb=88.0, route=:direct_444)
    @test r_al5.promoted && r_al5.mesh == [4,4,4] && r_al5.reason == "direct_444_large_3d_entangled_metal"
    r_cu6 = decide_startup_kmesh([2,2,2]; periodic_axes=p3, metal_active=true, n_ao=12096, nf_probe=78, n_span_probe=78, lu_mem_gb=10.51, ram_budget_gb=88.0, route=:direct_444)
    @test r_cu6.promoted && r_cu6.mesh == [4,4,4]
    # Cu4: small lu_mem_gb <= 0.02*ram -> direct 4^3 (unchanged early-exit behavior)
    r_cu4 = decide_startup_kmesh([2,2,2]; periodic_axes=p3, metal_active=true, n_ao=3584, nf_probe=24, n_span_probe=34, lu_mem_gb=1.10, ram_budget_gb=88.0, route=:direct_444)
    @test r_cu4.promoted && r_cu4.mesh == [4,4,4] && r_cu4.reason == "direct_444_small_lu"
    # Small/simple 3D metal that can pass on 3^3 is NOT forced to 4^3
    r_small = decide_startup_kmesh([2,2,2]; periodic_axes=p3, metal_active=true, n_ao=800, nf_probe=16, n_span_probe=20, lu_mem_gb=3.0, ram_budget_gb=88.0, route=:direct_444)
    @test r_small.promoted && r_small.mesh == [3,3,3]
    # User-specified kmesh is never overridden
    r_usr = decide_startup_kmesh([3,3,3]; periodic_axes=p3, user_specified_kmesh=true, metal_active=true, n_ao=6487, nf_probe=73, n_span_probe=73, lu_mem_gb=4.43, ram_budget_gb=88.0)
    @test !r_usr.promoted && r_usr.mesh == [3,3,3]
    # Route C skips coarse opt on large metal
    r_c = decide_startup_kmesh([2,2,2]; periodic_axes=p3, metal_active=true, n_ao=6487, nf_probe=73, n_span_probe=73, lu_mem_gb=4.43, ram_budget_gb=88.0, route=:light_333_to_444)
    @test r_c.mesh == [3,3,3] && r_c.skip_coarse_opt
end

@testset "Task 80: DefectGuidedSelect actions, 4-dim Split, separated costs" begin
    mk_em(rms, sp, ms; nsp=0, nms=0, dsp=0, dms=0) = Dict{String,Any}(
        "rms_meV"=>rms, "true_spurious"=>sp, "true_missing"=>ms,
        "near_ef_spurious"=>nsp, "near_ef_missing"=>nms, "deep_spurious"=>dsp, "deep_missing"=>dms)
    # 1. Uncovered AO -> expand NB
    @test classify_defect_next_action(mk_em(12.0, 0, 2); ao_covers_target=false).action == :expand_nb_from_cache_or_solve
    # 2. P complete, H0 misses -> shifted correction
    @test classify_defect_next_action(mk_em(14.0, 0, 3); proj_em=mk_em(5.0, 0, 0)).action == :run_shifted_correction
    # 3. Upper intruder + deep coverage OK -> trim upper Split keeping B_min
    @test classify_defect_next_action(mk_em(7.0, 1, 0); proj_em=mk_em(6.0, 1, 0), min_sigma_inwin=0.96, max_wout_upper=0.52, upper_spurious=1).action == :trim_upper_split_keep_bmin
    # 4. Deep target sigma drops -> recover lost direction from adjacent candidate
    @test classify_defect_next_action(mk_em(6.0, 0, 2; dms=2); proj_em=mk_em(5.5, 0, 2; dms=2), min_sigma_inwin=0.62).action == :recover_lost_direction_adjacent
    # 5. Edge-only residual -> path delivers, full_window tries targeted step
    @test classify_defect_next_action(mk_em(5.0, 1, 0); purpose="path").action == :deliver_edge_residual
    @test classify_defect_next_action(mk_em(5.0, 1, 0); purpose="full_window").action == :targeted_full_window_try

    # 4-dim local split step avoids snapping back to 8-dim endpoints
    @test local_split_nw_candidates(280, 240, 290; direction=:trim_upper, step=4, max_steps=2) == [276, 272]
    @test local_split_nw_candidates(272, 240, 290; direction=:expand_upper, step=4, max_steps=2) == [276, 280]

    # Separated costs: no fake 63 missing pts when has_next_mesh=false; concurrent TRS rate accurately estimates D
    c_no_next = estimate_separated_costs(; d_already_cached=false, trs_batch_wall_s=18.4, n_trs_batch_pts=6,
                                         n_remaining_d_pts=90, t_ao_miss_s_per_k=30.0, t_same_mesh_cand_s=380.0,
                                         has_next_mesh=false, n_uncached_next_pts=63)
    @test c_no_next.n_uncached_next_pts == 0
    @test isinf(c_no_next.refine_cost_s)
    @test isapprox(c_no_next.corr_cost_s, 276.0; atol=1.0)
    @test c_no_next.corr_cheaper_than_refine

    c_with_next = estimate_separated_costs(; d_already_cached=false, trs_batch_wall_s=91.8, n_trs_batch_pts=6,
                                           n_remaining_d_pts=90, t_ao_miss_s_per_k=65.0, t_same_mesh_cand_s=400.0,
                                           has_next_mesh=true, n_uncached_next_pts=20, t_next_mesh_opt_s=1200.0)
    @test c_with_next.n_uncached_next_pts == 20
    @test isapprox(c_with_next.corr_cost_s, 1377.0; atol=1.0)
    @test isapprox(c_with_next.refine_cost_s, 2500.0; atol=1.0)
end
