using Test
using LinearAlgebra

const REPO_ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(REPO_ROOT, "workflow", "edge_match.jl"))
include(joinpath(REPO_ROOT, "workflow", "nw_feasible.jl"))
include(joinpath(REPO_ROOT, "workflow", "shifted_select.jl"))
include(joinpath(REPO_ROOT, "workflow", "shifted_probe.jl"))
include(joinpath(REPO_ROOT, "workflow", "defect_guided_select.jl"))
include(joinpath(REPO_ROOT, "workflow", "screening_hr_mem.jl"))
using .EdgeMatch, .NWFeasible, .ShiftedSelect, .ShiftedProbe, .DefectGuidedSelect, .ScreeningHRMem

@testset "Task 85 ScreeningHRMem in-memory FT parity" begin
    nw = 6; nk = 8
    E = [sort(randn(nw)) for _ in 1:nk]
    U = zeros(ComplexF64, nw, nw, nk)
    for ik in 1:nk
        Q = Matrix(qr(randn(ComplexF64, nw, nw)).Q)
        U[:, :, ik] = Q
    end
    ks = Matrix{Float64}(undef, 3, nk)
    idx = 0
    for i in 0:1, j in 0:1, k in 0:1
        idx += 1
        ks[:, idx] = [i/2, j/2, k/2]
    end
    hr = ScreeningHRMem.build_hr_in_memory(U, E, ks, [2, 2, 2])
    nR = length(hr.cells_vec)
    @test size(hr.H_R) == (nw, nw, nR)
    @test size(hr.cells_mat) == (nR, 3)
    # Exact FT check at k = [0, 0, 0] (should recover E[1] exactly)
    Hk0 = zeros(ComplexF64, nw, nw)
    for r in 1:nR
        Hk0 .+= (1.0 / hr.degs[r]) .* hr.H_R[:, :, r]
    end
    Hk0 = 0.5 .* (Hk0 .+ Hk0')
    @test maximum(abs.(eigvals(Hermitian(Hk0)) .- E[1])) < 1e-12
    edges = ScreeningHRMem.axis_edge_meV_from_hr(hr.cells_vec, hr.H_R, [2, 2, 2], (true, true, true))
    @test length(edges) == 3 && all(>=(0.0), edges)
end

@testset "Task 86 allow_one_screen_descend & skip_small_step" begin
    r = (; ok=true, A=630, B=720, C=793, D=911, nw_lo=74, nw_hi=282)
    em_pure_ms = Dict("true_spurious"=>0, "true_missing"=>26, "near_ef_spurious"=>0, "near_ef_missing"=>10)
    @test NWFeasible.allow_one_screen_descend(em_pure_ms, r, 251; min_starts=12) == false
    em_near_sp = Dict("true_spurious"=>1, "true_missing"=>1, "near_ef_spurious"=>1, "near_ef_missing"=>0)
    @test NWFeasible.allow_one_screen_descend(em_near_sp, r, 251; min_starts=12) == true
    em_crowded = Dict("true_spurious"=>0, "true_missing"=>3, "near_ef_spurious"=>0, "near_ef_missing"=>0)
    @test NWFeasible.allow_one_screen_descend(em_crowded, r, 280; min_starts=12) == true

    esc_norm = NWFeasible.metal_escalation([251], r; nb=304, skip_small_step=false)
    @test esc_norm.candidates == [264, 280]
    esc_fast = NWFeasible.metal_escalation([251], r; nb=304, skip_small_step=true)
    @test esc_fast.candidates == [280]
end

@testset "Task 83.3/83.4 DefectGuidedSelect upper-evidence & pre-D ranking" begin
    base_em = Dict("true_spurious"=>1, "true_missing"=>3, "near_ef_spurious"=>0, "near_ef_missing"=>0,
                   "deep_spurious"=>1, "deep_missing"=>3, "rms_meV"=>8.5)
    proj_sp = Dict("true_spurious"=>1, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0,
                   "deep_spurious"=>1, "deep_missing"=>0, "rms_meV"=>4.0)
    # Without upper-side evidence, must NOT trigger trim_upper_split_keep_bmin
    d_no_up = DefectGuidedSelect.classify_defect_next_action(base_em; proj_em=proj_sp,
        min_sigma_inwin=0.98, max_wout_upper=0.05, max_wout_lower=0.35, upper_spurious=0, lower_spurious=1)
    @test d_no_up.action != :trim_upper_split_keep_bmin

    # With explicit upper-side evidence and good deep coverage, triggers trim_upper_split_keep_bmin
    d_up = DefectGuidedSelect.classify_defect_next_action(base_em; proj_em=proj_sp,
        min_sigma_inwin=0.98, max_wout_upper=0.41, max_wout_lower=0.02, upper_spurious=1, lower_spurious=0)
    @test d_up.action == :trim_upper_split_keep_bmin

    # Already corrected must NEVER recommend :run_shifted_correction (no duplicate D build)
    proj_ok = Dict("true_spurious"=>0, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0,
                   "deep_spurious"=>0, "deep_missing"=>0, "rms_meV"=>4.0)
    d_post = DefectGuidedSelect.classify_defect_next_action(base_em; proj_em=proj_ok, already_corrected=true)
    @test d_post.action != :run_shifted_correction

    # Pre-D ranking chooses clean P over upper-intruder P (pure physics, zero NW hardcoding)
    c1 = (; nw=280, proj_em=proj_sp, min_sigma_inwin=0.98, max_wout_upper=0.41, max_wout_lower=0.02, upper_spurious=1, lower_spurious=0)
    c2 = (; nw=272, proj_em=proj_ok, min_sigma_inwin=0.99, max_wout_upper=0.03, max_wout_lower=0.02, upper_spurious=0, lower_spurious=0)
    rk = DefectGuidedSelect.select_best_base_for_d([c1, c2])
    @test rk.winner.nw == 272
end

@testset "Task 86.2 cache-hit per-point AO cost guard" begin
    # Cu6 cache-read solve_seconds=37.5s across 32 irr k-pts gives 1.17 s/pt (< 8.0 s/pt)
    # and must NOT trick refine_cost_s into undercutting shifted-D cost!
    n_ao = 12096
    cand_solve_per_pt = 37.5 / 32.0
    t_ao_est = cand_solve_per_pt >= 8.0 ? cand_solve_per_pt : max(20.0, n_ao / 200.0)
    @test t_ao_est >= 60.0
    # Physical lower bound from measured concurrent TRS batch rate (106.1s / 6 = 17.68 s/pt)
    d_rate = 106.08 / 6.0
    t_ao_lb = max(t_ao_est, 1.5 * d_rate)
    ce = DefectGuidedSelect.estimate_separated_costs(;
        d_already_cached=false, trs_batch_wall_s=106.08, n_trs_batch_pts=6,
        n_remaining_d_pts=90, t_ao_miss_s_per_k=t_ao_lb,
        has_next_mesh=true, n_uncached_next_pts=62, t_next_mesh_opt_s=1200.0,
    )
    @test ce.corr_cost_s < ce.refine_cost_s
    @test ce.corr_cheaper_than_refine == true
end
