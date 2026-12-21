using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "workflow", "shifted_probe.jl"))
using .ShiftedProbe

_em(; rms=5.0, sp=0, ms=0, nsp=0, nms=0, dsp=0, dms=0) = Dict{String,Any}(
    "rms_meV" => Float64(rms), "true_spurious" => sp, "true_missing" => ms,
    "near_ef_spurious" => nsp, "near_ef_missing" => nms,
    "deep_spurious" => dsp, "deep_missing" => dms,
)

@testset "ShiftedProbe Task 65/66/73 unit tests" begin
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
    @test maximum(abs.(eigvals(Hermitian(0.5 .* (H0 .+ P))) .- 0.5 .* (eigvals(Hermitian(H0)) .+ eigvals(Hermitian(P))))) > 0.10
    nw = 2; n_ao = 3
    W = zeros(ComplexF64, n_ao, nw, 1); W[:, :, 1] = ComplexF64[1.0 0.2; 0.0 1.0; 0.1 -0.1]
    Hb = zeros(ComplexF64, nw, nw, 1); Hb[:, :, 1] = H0
    m_toy = (; nw, nk=1, n_ao, kb=[[0.0, 0.0, 0.0]], Rs=[(0, 0, 0)], degs=[1.0], Hb, mesh_L=(1, 1, 1))
    d_toy = (; S=ComplexF64[1.2 0.1 0.0; 0.1 1.1 0.05; 0.0 0.05 1.0],
               H=ComplexF64[6.8 0.3 0.1; 0.3 7.1 -0.2; 0.1 -0.2 6.5])
    g = compute_local_gauge_matrices(m_toy, W, d_toy, (M, k) -> M, [0.1, 0.2, 0.3])
    @test norm(g.H0 .- g.H0') < 1e-13 && norm(g.P .- g.P') < 1e-13
    @test norm(g.H_half .- 0.5 .* (g.H0 .+ g.P)) < 1e-13
    @test maximum(abs.(g.e_half .- eigvals(Hermitian(0.5 .* (g.H0 .+ g.P))))) < 1e-13 && g.gram_min > 0.0

    # 3. Trigger logic: Cu6 NW264 (half recovers, full adds spur -> 0.5) & Cu6 NW240 (full recovers -> 1.0)
    b264 = _em(rms=5.58, sp=1, ms=2, dms=1); h264 = _em(rms=5.20); p264 = _em(rms=4.90, sp=2, nsp=2, dsp=2)
    r264 = evaluate_probe_trigger(b264, b264, h264, p264; tol_meV=10.0)
    @test r264.viable && r264.action == :run_correction && first(r264.suggested_alphas) == 0.5
    b240 = _em(rms=7.27, ms=10, nms=1, dms=9); h240 = _em(rms=5.50, ms=2, dms=1); p240 = _em(rms=4.20)
    @test first(evaluate_probe_trigger(b240, b240, _em(rms=7.10, ms=10, nms=1, dms=9), p240).suggested_alphas) == 1.0
    @test first(evaluate_probe_trigger(b240, b240, h240, p240).suggested_alphas) == 1.0

    # 4. Near-E_F miss replaced by spur rejected; 0/0 RMS>tol checked; clean/edge/cost guards
    @test !evaluate_probe_trigger(_em(rms=6.5, ms=1, nms=1, dms=1), _em(rms=6.5, ms=1, nms=1, dms=1),
                                  _em(rms=5.0, sp=1, nsp=1, dsp=1), _em(rms=5.0, sp=1, nsp=1, dsp=1)).viable
    @test evaluate_probe_trigger(_em(rms=12.4), _em(rms=12.4), _em(rms=8.5), _em(rms=7.2)).viable
    @test !evaluate_probe_trigger(_em(rms=12.4), _em(rms=12.4), _em(rms=12.2), _em(rms=12.2)).viable
    @test !evaluate_probe_trigger(_em(rms=12.4), _em(rms=12.4), _em(rms=7.0, sp=1, dsp=1), _em(rms=7.0, sp=1, dsp=1)).viable
    @test evaluate_probe_trigger(_em(rms=5.0), _em(rms=5.0), _em(rms=4.0), _em(rms=4.0)).action == :deliver_base
    @test evaluate_probe_trigger(_em(rms=6.0, ms=1), _em(rms=6.0, ms=1), _em(rms=4.0), _em(rms=4.0)).action == :keep_edge_residual
    @test !evaluate_probe_trigger(b264, b264, h264, p264; corr_cost_s=900.0, refine_cost_s=500.0).viable

    # 5. Isolated 2*pad cluster check: immune to <6 meV jitter AND boundary crossings, catches real splits
    e_ref = [6.650, 6.750, 6.751, 6.800, 6.8065, 6.950, 6.951, 7.042]
    e_jit = [6.642, 6.752, 6.753, 6.800, 6.8050, 6.952, 6.953, 7.050]
    e_bad = [6.650, 6.750, 6.770, 6.800, 6.8065, 6.950, 6.951, 7.042]
    @test compare_cluster_multiplicities(e_ref, e_jit, 6.646, 7.046; edge=0.015) == 0
    @test compare_cluster_multiplicities(e_ref, e_bad, 6.646, 7.046; edge=0.015) >= 1

    # 6. Task 73: off-mesh filtering + ZERO AO points when spectra agree or only tiny < min_diff_meV noise
    @test filter_off_mesh_points([[0.0, 0.0, 0.0], [0.25, 0.5, 0.75], [0.205, 0.0, 0.0]], (4, 4, 4)) == [3]
    win = (6.646, 7.046); ef = 6.963
    ks_syn = [[0.11, 0.21, 0.31], [0.41, 0.51, 0.61], [0.71, 0.13, 0.23], [0.83, 0.37, 0.19]]
    ev_same = [[6.700, 6.850, 6.960, 7.000] for _ in 1:4]
    ev_tiny = [[6.701, 6.851, 6.961, 7.001] for _ in 1:4]
    div_zero = select_divergent_from_spectra(ks_syn, ev_same, ev_tiny, win, ef; n_pick=4, min_diff_meV=3.0)
    @test isempty(div_zero.kpoints) && div_zero.n_filtered_tiny == 4 && div_zero.n_divergent == 0
    pl_zero = plan_divergence_probe(div_zero; expected_query_k=1000.0)
    @test pl_zero.action == :no_divergence_keep_light && pl_zero.n_ao_stage1 == 0 && pl_zero.n_ao_max == 0

    # 7. Task 73: Cost-aware guard (mild 6 meV < 10 meV diff & AO > query saving -> skip AO, keep fuller!)
    ev_a_mild = [[6.700, 6.800, 6.960, 7.000] for _ in 1:4]
    ev_b_mild = [[6.706, 6.800, 6.966, 7.000] for _ in 1:4] # 6 meV mild diff (< 10 meV), 0 unm, 0 cl_diff
    div_mild = select_divergent_from_spectra(ks_syn, ev_a_mild, ev_b_mild, win, ef; n_pick=4)
    @test length(div_mild.kpoints) == 4 && !div_mild.has_real_near_ef && !div_mild.has_unmatched
    pl_short = plan_divergence_probe(div_mild; expected_query_k=1000.0, query_save_s_per_k=0.00106, ao_cost_per_pt_s=30.0)
    @test pl_short.action == :skip_ao_keep_fuller && pl_short.n_ao_stage1 == 0
    pl_10k = plan_divergence_probe(div_mild; expected_query_k=10_000.0, query_save_s_per_k=0.00106, ao_cost_per_pt_s=30.0)
    @test pl_10k.action == :skip_ao_keep_fuller && pl_10k.n_ao_stage1 == 0
    pl_bulk = plan_divergence_probe(div_mild; expected_query_k=100_000.0, query_save_s_per_k=0.00106, ao_cost_per_pt_s=30.0)
    @test pl_bulk.action == :probe_ao_staged && pl_bulk.n_ao_stage1 == 2 && pl_bulk.n_ao_max == 2

    # 8. Task 73: Real near-E_F (>= 10 meV or unmatched) MUST probe AO even on short path; 2 -> 4 staged budget
    ev_a_hi = [[6.700, 6.850, 6.960, 7.000] for _ in 1:4]
    ev_b_hi = [
        [6.700, 6.850, 7.000],        # k#1: misses near-E_F 6.960
        [6.700, 6.850, 6.974, 7.000], # k#2: 14 meV near-E_F diff
        [6.700, 6.850, 6.972, 7.000], # k#3: 12 meV near-E_F diff (stage 2 eligible!)
        [6.700, 6.850, 6.971, 7.000], # k#4: 11 meV near-E_F diff (stage 2 eligible!)
    ]
    div_hi = select_divergent_from_spectra(ks_syn, ev_a_hi, ev_b_hi, win, ef; n_pick=4)
    @test div_hi.has_unmatched && div_hi.has_real_near_ef
    pl_hi = plan_divergence_probe(div_hi; expected_query_k=1000.0, query_save_s_per_k=0.00106, ao_cost_per_pt_s=30.0)
    @test pl_hi.action == :probe_ao_staged && pl_hi.n_ao_stage1 == 2 && pl_hi.n_ao_max == 4

    ref0 = Dict{String,Any}("window"=>[win[1], win[2]], "ef"=>6.846, "true_ef"=>ef,
                            "points"=>[[0.205, 0.0, 0.0]], "ref_full"=>[[6.700, 6.850, 6.960, 7.000]])
    ao_calls = Int[]
    ao_fn = klist -> (push!(ao_calls, length(klist)); [[6.700, 6.850, 6.960, 7.000] for _ in klist])
    rescore_sep = ref_a -> begin
        emb = _em(rms=8.0, ms=2, dms=2)
        cs = Any[Dict(:id=>"raw", :is_base=>true, :edge_match=>emb),
                 Dict(:id=>"kf50", :is_base=>false, :edge_match=>_em(rms=4.8, ms=1, nms=1)),
                 Dict(:id=>"kf75", :is_base=>false, :edge_match=>_em(rms=4.5))]
        (emb, cs)
    end
    sel_fn = (emb, cs) -> (; winner=first(c for c in cs if c[:edge_match]["true_missing"] == 0))
    tb_sep = run_staged_divergence_tiebreak(div_hi, ref0, ref0["points"], ao_fn, rescore_sep, sel_fn;
                                            light_id="kf50", full_id="kf75", expected_query_k=1000.0)
    @test tb_sep.n_ao_solved == 2 && tb_sep.stages_run == 1 && tb_sep.reason == "stage1_separated"
    @test tb_sep.sel_aug.winner[:id] == "kf75" && length(tb_sep.cands_aug) == 3 && ao_calls == [2]

    empty!(ao_calls)
    rescore_tie = ref_a -> begin
        emb = _em(rms=8.0, ms=2, dms=2)
        cs = Any[Dict(:id=>"raw", :is_base=>true, :edge_match=>emb),
                 Dict(:id=>"kf50", :is_base=>false, :edge_match=>_em(rms=4.6)),
                 Dict(:id=>"kf75", :is_base=>false, :edge_match=>_em(rms=4.5))]
        (emb, cs)
    end
    sel_tie = (emb, cs) -> (; winner=first(c for c in cs if c[:id] == "kf50"))
    tb_tie = run_staged_divergence_tiebreak(div_hi, ref0, ref0["points"], ao_fn, rescore_tie, sel_tie;
                                            light_id="kf50", full_id="kf75", expected_query_k=1000.0)
    @test tb_tie.n_ao_solved == 4 && tb_tie.stages_run == 2 && ao_calls == [2, 2]
end
