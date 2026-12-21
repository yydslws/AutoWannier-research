using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "workflow", "shifted_probe.jl"))
using .ShiftedProbe

_em(; rms=5.0, sp=0, ms=0, nsp=0, nms=0, dsp=0, dms=0) = Dict{String,Any}(
    "rms_meV" => Float64(rms), "true_spurious" => sp, "true_missing" => ms,
    "near_ef_spurious" => nsp, "near_ef_missing" => nms,
    "deep_spurious" => dsp, "deep_missing" => dms,
)

@testset "ShiftedProbe Task 65/66 unit tests" begin
    # 1. Separate near-E_F spur & miss accounting (no cancellation)
    d_miss = separate_defect_counts(_em(ms=1, nms=1))
    d_spur = separate_defect_counts(_em(sp=1, nsp=1))
    d_both = separate_defect_counts(_em(sp=1, ms=1, nsp=1, nms=1))
    d_clean = separate_defect_counts(_em(rms=6.0))
    @test d_clean.near_clean && d_clean.near_tot == 0
    @test !d_miss.near_clean && d_miss.near_ms == 1 && d_miss.near_sp == 0
    @test !d_spur.near_clean && d_spur.near_sp == 1 && d_spur.near_ms == 0
    @test d_both.near_tot == 2 && d_both.near_sp == 1 && d_both.near_ms == 1
    @test defect_rank_key(_em(rms=9.0)) < defect_rank_key(_em(rms=3.0, sp=1, nsp=1))
    @test defect_rank_key(_em(rms=9.0)) < defect_rank_key(_em(rms=3.0, ms=1, nms=1))

    # 2. Gauge-consistent matrix average (H0+P)/2 != naive linear average of sorted eigenvalues
    H0 = ComplexF64[0.0 0.0; 0.0 1.0]
    P  = ComplexF64[1.0 0.5; 0.5 0.0]
    e_H0 = eigvals(Hermitian(H0))
    e_P  = eigvals(Hermitian(P))
    e_half_mat   = eigvals(Hermitian(0.5 .* (H0 .+ P)))
    e_half_naive = 0.5 .* (e_H0 .+ e_P)
    @test maximum(abs.(e_half_mat .- e_half_naive)) > 0.10

    # Verify compute_local_gauge_matrices on a synthetic 1-k toy model with non-trivial overlap S
    nw = 2; n_ao = 3
    W = zeros(ComplexF64, n_ao, nw, 1)
    W[:, :, 1] = ComplexF64[1.0 0.2; 0.0 1.0; 0.1 -0.1]
    Hb = zeros(ComplexF64, nw, nw, 1)
    Hb[:, :, 1] = H0
    m_toy = (; nw, nk=1, n_ao, kb=[[0.0, 0.0, 0.0]], Rs=[(0, 0, 0)], degs=[1.0], Hb, mesh_L=(1, 1, 1))
    S_ao = ComplexF64[1.2 0.1 0.0; 0.1 1.1 0.05; 0.0 0.05 1.0]
    H_ao = ComplexF64[6.8 0.3 0.1; 0.3 7.1 -0.2; 0.1 -0.2 6.5]
    d_toy = (; S=S_ao, H=H_ao)
    bloch_fn = (M, k) -> M
    g = compute_local_gauge_matrices(m_toy, W, d_toy, bloch_fn, [0.1, 0.2, 0.3])
    @test norm(g.H0 .- g.H0') < 1e-13
    @test norm(g.P .- g.P') < 1e-13
    @test norm(g.H_half .- 0.5 .* (g.H0 .+ g.P)) < 1e-13
    @test maximum(abs.(g.e_half .- eigvals(Hermitian(0.5 .* (g.H0 .+ g.P))))) < 1e-13
    @test g.gram_min > 0.0

    # 3. Trigger logic: Cu6 NW264 scenario — half recovers cleanly while full P adds spurious -> alpha=0.5!
    b264 = _em(rms=5.58, sp=1, ms=2, dsp=0, dms=1)
    h264 = _em(rms=5.20, sp=0, ms=0)
    p264 = _em(rms=4.90, sp=2, ms=0, nsp=2, dsp=2)
    r264 = evaluate_probe_trigger(b264, b264, h264, p264; tol_meV=10.0)
    @test r264.viable && r264.action == :run_correction
    @test first(r264.suggested_alphas) == 0.5
    @test r264.reason == "half_projection_recovers_full_adds_spurious"

    # 4. Trigger logic: Cu6 NW240 scenario — only full P recovers -> alpha=1.0!
    b240 = _em(rms=7.27, ms=10, nms=1, dms=9)
    h240 = _em(rms=5.50, ms=2, nms=0, dms=1)
    p240 = _em(rms=4.20, sp=0, ms=0)
    # Also test strict case where half does NOT recover (e.g. still misses same count) while P does
    h240_no = _em(rms=7.10, ms=10, nms=1, dms=9)
    r240_only = evaluate_probe_trigger(b240, b240, h240_no, p240; tol_meV=10.0)
    @test r240_only.viable && r240_only.action == :run_correction
    @test first(r240_only.suggested_alphas) == 1.0
    # When both improve but full eliminates remaining misses -> prefer full (1.0)
    r240_both = evaluate_probe_trigger(b240, b240, h240, p240; tol_meV=10.0)
    @test r240_both.viable && first(r240_both.suggested_alphas) == 1.0

    # 5. Trigger logic: near-E_F miss replaced by near-E_F spurious MUST NOT be treated as recovery
    b_ef = _em(rms=6.5, ms=1, nms=1, dms=1)
    p_swap = _em(rms=5.0, sp=1, ms=0, nsp=1, nms=0, dsp=1)
    r_swap = evaluate_probe_trigger(b_ef, b_ef, p_swap, p_swap; tol_meV=10.0)
    @test !r_swap.viable && r_swap.action == :adjust_nw_nb_mesh

    # 6. Trigger logic: 0/0 defects with RMS > tol -> check if projection brings RMS <= tol (Task 66.3)
    b_hi = _em(rms=12.4, sp=0, ms=0)
    h_lo = _em(rms=8.5, sp=0, ms=0)
    p_lo = _em(rms=7.2, sp=0, ms=0)
    p_bad = _em(rms=12.2, sp=0, ms=0)
    r_rms_ok = evaluate_probe_trigger(b_hi, b_hi, h_lo, p_lo; tol_meV=10.0)
    @test r_rms_ok.viable && r_rms_ok.action == :run_correction
    r_rms_no = evaluate_probe_trigger(b_hi, b_hi, p_bad, p_bad; tol_meV=10.0)
    @test !r_rms_no.viable && r_rms_no.action == :adjust_nw_nb_mesh
    # If projection lowers RMS but adds a spurious state -> reject!
    p_rms_sp = _em(rms=7.0, sp=1, ms=0, dsp=1)
    r_rms_sp = evaluate_probe_trigger(b_hi, b_hi, p_rms_sp, p_rms_sp; tol_meV=10.0)
    @test !r_rms_sp.viable && r_rms_sp.action == :adjust_nw_nb_mesh

    # 7. Clean base -> :deliver_base; edge-only residual -> :keep_edge_residual; cost guard -> :adjust_nw_nb_mesh
    @test evaluate_probe_trigger(_em(rms=5.0), _em(rms=5.0), _em(rms=4.0), _em(rms=4.0)).action == :deliver_base
    @test evaluate_probe_trigger(_em(rms=6.0, ms=1), _em(rms=6.0, ms=1), _em(rms=4.0), _em(rms=4.0)).action == :keep_edge_residual
    r_cost = evaluate_probe_trigger(b264, b264, h264, p264; corr_cost_s=900.0, refine_cost_s=500.0)
    @test !r_cost.viable && r_cost.action == :adjust_nw_nb_mesh

    # 8. Isolated cluster multiplicity comparison ignores edge crossings & small jitter, catches real splits
    e_ref = [6.650, 6.750, 6.751, 6.850, 6.950, 6.951, 7.042]
    e_jit = [6.642, 6.751, 6.752, 6.851, 6.951, 6.952, 7.050] # edge crossings + 1 meV jitter
    e_bad = [6.650, 6.750, 6.770, 6.850, 6.950, 6.951, 7.042] # doublet at 6.750 split by 20 meV!
    @test compare_cluster_multiplicities(e_ref, e_jit, 6.646, 7.046; edge=0.015) == 0
    @test compare_cluster_multiplicities(e_ref, e_bad, 6.646, 7.046; edge=0.015) >= 1

    # 9. Task 65 divergence finder: avoids build mesh, filters 15 meV edge-buffer diffs, finds real divergence
    ks_s = sample_ordinary_kpoints((4, 4, 4), 32; seed=12345)
    @test length(ks_s) == 32
    @test all(k -> !is_build_mesh_point(k, (4, 4, 4)), ks_s)
    win = (6.646, 7.046); ef = 6.963
    # Synthetic spectra: k#1 has an edge-only crossing (filtered out!), k#2 has a true missing state near E_F!
    ks_syn = [[0.11, 0.21, 0.31], [0.41, 0.51, 0.61], [0.71, 0.13, 0.23]]
    ev_a = [
        [6.647, 6.800, 6.960, 7.045], # k#1: 6.647 just inside lower edge
        [6.700, 6.850, 6.960, 7.000], # k#2: has 6.960 near E_F
        [6.700, 6.850, 6.960, 7.000], # k#3: identical
    ]
    ev_b = [
        [6.640, 6.800, 6.960, 7.045], # k#1: shifted 7 meV across lower edge (within 15 meV buffer -> filtered!)
        [6.700, 6.850, 7.000],        # k#2: genuinely misses 6.960 near E_F!
        [6.700, 6.851, 6.961, 7.000], # k#3: 1 meV noise
    ]
    div = select_divergent_from_spectra(ks_syn, ev_a, ev_b, win, ef; n_pick=2)
    @test div.n_raw_count_diff == 2
    @test div.n_edge_filtered == 1
    @test div.kpoints[1] == ks_syn[2]
    @test div.details[1]["unm_near"] == 1 && div.details[1]["unm_tot"] == 1
end
