@testset "Stage 3: CLI alignment, position_matrix.h5 exact TB, semicore filter, auto_escalate & dock bridge" begin
    using LinearAlgebra, SparseArrays, HDF5, JSON

    # 1. Full architecture.md CLI parsing + backward compatibility
    c1 = FewbandLib.parse_cli(["./in", "--target", "window:-0.5,0.5", "--tolerance-meV", "1.5", "--kmesh", "6,6,1", "-o", "./out"])
    @test c1.overrides["target_window_relative_eV"] == [-0.5, 0.5]
    @test c1.overrides["tolerance_meV"] == 1.5
    @test c1.overrides["kmesh"] == [6, 6, 1]
    @test basename(c1.out) == "out"

    c2 = FewbandLib.parse_cli(["./in", "-o", "./out", "--target=abs-window:8.28,8.31", "--spin-channel=up", "--from-dft=openmx", "--backend=auto"])
    @test c2.overrides["target_window_eV"] == [8.28, 8.31]
    @test c2.overrides["spin_channel"] == "up"
    @test c2.from_dft == "openmx"
    @test c2.overrides["eigensolver_backend"] == "auto"

    c3 = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "count:4"])
    @test c3.overrides["target_count"] == 4
    c4 = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "auto", "--reference-dft", "./dft_ref"])
    @test c4.auto_target == true
    @test basename(c4.reference_dft) == "dft_ref"
    # Constant-shift band comparison separates global zero shift from true shape + band-gap error
    e_dft_mock = [[-2.0, -1.0, 1.0, 2.0], [-2.5, -1.2, 1.3, 2.2]]
    e_umm_mock = [[-2.0 + 3.5, -1.0 + 3.5, 1.0 + 3.5 + 0.25, 2.0 + 3.5 + 0.25],
                  [-2.5 + 3.5, -1.2 + 3.5, 1.3 + 3.5 + 0.25, 2.2 + 3.5 + 0.25]]
    cmp_m = FewbandLib.constant_shift_band_error(e_umm_mock, e_dft_mock; ef_in=3.5, ef_ref=0.0)
    @test isapprox(cmp_m["constant_shift_eV"], 3.625; atol=1e-9)
    @test isapprox(cmp_m["band_gap_diff_meV"], 250.0; atol=1e-6)
    @test isapprox(cmp_m["aligned_rms_meV"], 125.0; atol=1e-6)
    # Differing deep semicore/virtual bands must not pollute target aligned_rms_meV while preserving band_gap_diff_meV
    e_dft_full_m = [[-40.0, -2.0, -1.0, 1.0, 2.0, 50.0], [-40.0, -2.5, -1.2, 1.3, 2.2, 55.0]]
    e_umm_full_m = [[-2.0 + 3.5, -1.0 + 3.5, 1.0 + 3.5 + 0.03, 2.0 + 3.5 + 0.03, 90.0],
                    [-2.5 + 3.5, -1.2 + 3.5, 1.3 + 3.5 + 0.03, 2.2 + 3.5 + 0.03, 95.0]]
    e_umm_tgt_m = [[-2.0 + 3.5, -1.0 + 3.5], [-2.5 + 3.5, -1.2 + 3.5]]
    cmp_t = FewbandLib.constant_shift_band_error(e_umm_tgt_m, e_dft_full_m; ef_in=3.5, ef_ref=0.0,
                                                 E_in_full=e_umm_full_m, E_ref_full=e_dft_full_m)
    @test isapprox(cmp_t["aligned_rms_meV"], 0.0; atol=1e-6)
    @test isapprox(cmp_t["constant_shift_eV"], 3.5; atol=1e-6)
    @test isapprox(cmp_t["band_gap_diff_meV"], 30.0; atol=1e-6)

    # 2. auto_escalate + spinful even num_wann_candidates + isolated prefix priority
    p_def, _, _ = FewbandLib.resolve_parameters(Dict(), 100)
    @test FewbandLib.num_wann_candidates(Dict(), p_def, 3; auto_escalate=true) == [6, 10, 14]
    @test all(iseven, FewbandLib.num_wann_candidates(Dict(), p_def, 3; auto_escalate=true, spinful=true))
    p_soc, _, _ = FewbandLib.resolve_parameters(Dict(), 190; spinful=true)
    @test p_soc["num_band"] == 80
    c_iso = FewbandLib.num_wann_candidates(Dict(), p_soc, 14; auto_escalate=true, spinful=true, min_nw=20, isolated_nws=[30])
    @test first(c_iso) == 30 && all(iseven, c_iso) && all(>=(20), c_iso)
    @test FewbandLib.num_wann_candidates(Dict(), Dict("num_band" => 18), 12; auto_escalate=true) == [14, 16, 18]
    # 2b. Physics-based recommend_kmesh (1D / 2D / 3D / large supercell), recommend_sigma & refine_kmesh
    @test FewbandLib.recommend_kmesh([true, false, false], Diagonal([2.56, 0.31, 0.31]), 36) == [16, 1, 1]
    @test FewbandLib.recommend_kmesh([true, true, false], Diagonal([2.04, 2.04, 0.36]), 114) == [12, 12, 1]
    @test FewbandLib.recommend_kmesh([true, true, true], Diagonal([1.9, 1.9, 1.9]), 39) == [8, 8, 8]
    @test FewbandLib.recommend_kmesh([true, true, false], Diagonal([0.2, 0.2, 0.3]), 14092) == [4, 4, 1]
    @test FewbandLib.recommend_sigma(3.0) == 2.0
    @test FewbandLib.recommend_sigma(11.0) == 5.5
    @test FewbandLib.recommend_sigma(20.0) == 6.0
    @test FewbandLib.refine_kmesh([8, 8, 8], [true, true, true], Diagonal([2.0, 2.0, 2.0]), 36, 18) == [10, 10, 10]
    @test FewbandLib.refine_kmesh([12, 12, 12], [true, true, true], Diagonal([2.0, 2.0, 2.0]), 36, 18) == [14, 14, 14]
    @test isnothing(FewbandLib.refine_kmesh([14, 14, 14], [true, true, true], Diagonal([2.0, 2.0, 2.0]), 36, 18))
    @test isnothing(FewbandLib.refine_kmesh([12, 12, 12], [true, true, true], Diagonal([2.0, 2.0, 2.0]), 84, 36))
    @test isnothing(FewbandLib.refine_kmesh([8, 8, 8], [true, true, true], Diagonal([2.0, 2.0, 2.0]), 36, 18; max_bytes=1024))
    pts_8 = [[(i - 0.5) / 8, (j - 0.5) / 8, (l - 0.5) / 8] for i in 1:8, j in 1:8, l in 1:8]
    @test FewbandLib.points_disjoint_from_mesh(vec(pts_8), [10, 10, 10])
    pts_12 = [[(i - 0.5) / 12, (j - 0.5) / 12, 0.0] for i in 1:12, j in 1:12]
    @test !FewbandLib.points_disjoint_from_mesh(vec(pts_12), [16, 16, 1])
    pts_irr = [mod.(k .+ [sqrt(2.0)/100, sqrt(2.0)/100, 0.0], 1.0) for k in vec(pts_12)]
    @test FewbandLib.points_disjoint_from_mesh(pts_irr, [12, 12, 1]) && FewbandLib.points_disjoint_from_mesh(pts_irr, [16, 16, 1])

    # 3. position_matrix.h5 deepx_dock (3 x num_entries) parsing (spinless & spinful)
    include(joinpath(@__DIR__, "..", "..", "workflow", "deeph_v1.jl"))
    include(joinpath(@__DIR__, "..", "..", "workflow", "spin_mode.jl"))
    mktempdir() do tmp
        pos_h5 = joinpath(tmp, "position_matrix.h5")
        # 1 atom, 2 spatial orbitals, single R=(0,0,0), diagonal positions (1.2, 2.3, 3.4) & (1.5, 2.5, 3.5), off-diag dipole 0.25
        r0x = [1.2 0.25; 0.25 1.5]
        r0y = [2.3 0.0; 0.0 2.5]
        r0z = [3.4 0.1; 0.1 3.5]
        # Flatten row-major (DeepH convention) into (num_entries, 3) in Julia column-major
        e_x = vec(permutedims(r0x))
        e_y = vec(permutedims(r0y))
        e_z = vec(permutedims(r0z))
        entries = hcat(e_x, e_y, e_z)
        h5open(pos_h5, "w") do f
            f["atom_pairs"] = reshape(Int64[0, 0, 0, 0, 0], 5, 1)
            f["chunk_boundaries"] = Int64[0, 4]
            f["chunk_shapes"] = reshape(Int64[2, 2], 2, 1)
            f["entries"] = entries
        end
        Rx, Ry, Rz = v1_position_blocks(pos_h5, [2], false)
        @test Matrix(Rx[[0, 0, 0]]) ≈ ComplexF64.(r0x) atol=1e-13
        @test Matrix(Ry[[0, 0, 0]]) ≈ ComplexF64.(r0y) atol=1e-13
        @test Matrix(Rz[[0, 0, 0]]) ≈ ComplexF64.(r0z) atol=1e-13
        # Un-doubled spinful expansion replicates identically into up & dn blocks
        Rx_sp, Ry_sp, Rz_sp = v1_position_blocks(pos_h5, [2], true)
        M_sp = Matrix(Rx_sp[[0, 0, 0]])
        @test size(M_sp) == (4, 4)
        @test M_sp[1:2, 1:2] ≈ ComplexF64.(r0x) && M_sp[3:4, 3:4] ≈ ComplexF64.(r0x)
        @test norm(M_sp[1:2, 3:4]) == 0.0
        # Collinear channel_inputs must slice R_pos along with H and S
        d_mock = (; spinful=true, counts=[4], n=4, H=Dict([0,0,0]=>spdiagm(0=>ComplexF64[1,2,3,4])),
                    S=Dict([0,0,0]=>spdiagm(0=>ones(ComplexF64,4))), pos=zeros(3,4), R_pos=(Rx_sp, Ry_sp, Rz_sp))
        d_up = channel_inputs(d_mock, "up")
        @test d_up.n == 2 && size(d_up.R_pos[1][[0,0,0]]) == (2, 2)
    end

    # 4. DeepH-dock subprocess bridge resolves installed dock executable
    include(joinpath(@__DIR__, "..", "..", "workflow", "dock_bridge.jl"))
    dock_exe = resolve_dock_exe()
    @test isnothing(dock_exe) || isfile(dock_exe)

    # 5. Structured failure diagnosis & actionable recommendations
    mock_fail = Dict{String,Any}(
        "target_rms_meV" => 21.4, "target_max_meV" => 293.0, "num_wann" => 14,
        "excess_window_states" => 0, "unmatched_targets" => 0,
        "convergence_stages" => Dict("subspace_opt" => Dict("performed" => true, "converged" => false, "stop_reason" => "iteration_limit", "projected_gradient_inf" => 1.2e-4)),
    )
    diag, recs = FewbandLib.diagnose_quality_failure(mock_fail, Dict("tolerance_meV" => 5.0, "max_ghost_states" => 0, "num_band" => 16))
    @test any(s -> occursin("iteration_limit", s), diag)
    @test any(s -> occursin("localized", s), diag)
    @test any(s -> occursin("tight", s), diag)
    @test !isempty(recs)

    # 6. Auto target mode parsing & honest manual parameter accounting (target + solver + input overrides)
    ca_def = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "auto"])
    @test ca_def.auto_target == true && ca_def.overrides["auto_target_mode"] == "smart"
    @test FewbandLib.target_spec(ca_def.overrides; auto_target=ca_def.auto_target).auto_mode == "smart"
    ca_fermi = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "auto:fermi"])
    @test FewbandLib.target_spec(ca_fermi.overrides; auto_target=ca_fermi.auto_target).auto_mode == "fermi"
    ca_val = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "auto:valence"])
    @test FewbandLib.target_spec(ca_val.overrides; auto_target=ca_val.auto_target).auto_mode == "valence"
    # Zero manual params when using --target auto alone
    _, _, sm0 = FewbandLib.resolve_parameters(ca_def.overrides, 100)
    ma0 = FewbandLib.audit_manual_parameters(ca_def.overrides, sm0)
    @test ma0.count == 0 && isempty(ma0.target) && isempty(ma0.solver) && isempty(ma0.input_overrides)
    # Explicit --target window + --tolerance-meV MUST count BOTH (target + solver = 2, NOT 1!)
    cw = FewbandLib.parse_cli(["./in", "-o", "./out", "--target", "window:-1.5,1.5", "--tolerance-meV", "5.0"])
    _, _, smw = FewbandLib.resolve_parameters(cw.overrides, 100)
    maw = FewbandLib.audit_manual_parameters(cw.overrides, smw)
    @test maw.target == ["target_window_relative_eV"] && maw.target_count == 1
    @test maw.solver == ["tolerance_meV"] && maw.solver_count == 1
    @test maw.count == 2 && maw.all == ["target_window_relative_eV", "tolerance_meV"]
    # Explicit num_wann + target_count + spin_channel MUST all be counted
    opts_full = Dict{String,Any}("target_count" => 4, "num_wann" => 24, "kmesh" => [6,6,1], "spin_channel" => "dn", "tolerance_meV" => 5.0)
    _, _, smf = FewbandLib.resolve_parameters(opts_full, 100)
    maf = FewbandLib.audit_manual_parameters(opts_full, smf)
    @test maf.target == ["target_count"]
    @test maf.solver == ["kmesh", "num_wann", "tolerance_meV"]
    @test maf.input_overrides == ["spin_channel"]
    @test maf.count == 5
    # New solver tuning knobs (virtual_norm2_threshold, contract_overlaps) must also be counted
    opts_ov = Dict{String,Any}("virtual_norm2_threshold" => 80.0, "contract_overlaps" => true)
    _, _, smov = FewbandLib.resolve_parameters(opts_ov, 100)
    maov = FewbandLib.audit_manual_parameters(opts_ov, smov)
    @test maov.solver == ["contract_overlaps", "virtual_norm2_threshold"] && maov.count == 2
end

@testset "Ultra-large supercell defaults & ghost_count" begin
    # n = 145_132 (TBG11164 scale) with zero solver overrides -> controller defaults, 0 manual solver params
    opts0 = Dict{String,Any}()
    p_big, src_big, man_big = FewbandLib.resolve_parameters(opts0, 145_132)
    FewbandLib.recommend_large_supercell_defaults!(p_big, src_big, opts0, 145_132)
    @test p_big["num_band"] == 60 && src_big["num_band"] == "controller"
    @test p_big["subspace_opt_optimizer"] == "lbfgs" && src_big["subspace_opt_optimizer"] == "controller"
    @test p_big["subspace_opt_iters"] == 8000 && src_big["subspace_opt_iters"] == "controller"
    @test p_big["subspace_opt_seconds"] == 900.0 && src_big["subspace_opt_seconds"] == "controller"
    @test FewbandLib.audit_manual_parameters(opts0, man_big).solver_count == 0
    @test FewbandLib.num_wann_candidates(opts0, p_big, 4; auto_escalate=true, n_ao=145_132) == [24, 32]
    # Explicit user overrides must be respected
    opts_pin = Dict{String,Any}("num_band" => 48, "subspace_opt_optimizer" => "cg")
    p_pin, src_pin, _ = FewbandLib.resolve_parameters(opts_pin, 145_132)
    FewbandLib.recommend_large_supercell_defaults!(p_pin, src_pin, opts_pin, 145_132)
    @test p_pin["num_band"] == 48 && src_pin["num_band"] == "config"
    @test p_pin["subspace_opt_optimizer"] == "cg" && src_pin["subspace_opt_optimizer"] == "config"
    # Smaller supercell (n = 14_092) should not trigger >50_000 overrides
    p_med, src_med, _ = FewbandLib.resolve_parameters(opts0, 14_092)
    FewbandLib.recommend_large_supercell_defaults!(p_med, src_med, opts0, 14_092)
    @test p_med["subspace_opt_optimizer"] == "cg"
    @test FewbandLib.ghost_count(Dict("excess_window_states" => 2, "unmatched_inside_target_span" => 3)) == 5
end

@testset "Skewed 3D bct stencil (AlRe2) & moire flat-band auto-select" begin
    # Exact bct AlRe2 lattice (c/a = 3.21) that previously failed [-1,1]^3 stencil search
    lat_alre2 = [-1.49996359  1.49996359  1.49996359;
                  1.49996359 -1.49996359  1.49996359;
                  4.81749425  4.81749425 -4.81749425]
    B_alre2 = 2π * inv(lat_alre2)'
    b_vecs, w_b = kmesh.get_w_b([8, 8, 8], B_alre2, "non_orthogonal")
    @test !isempty(b_vecs) && all(>(0.0), w_b)
    @test norm(sum(w_b[i] * b_vecs[i] * b_vecs[i]' for i in eachindex(b_vecs)) - I) < 1e-9
end

# These helpers live in workflow/fewband.jl, which no earlier test loads (the test failed on dev-lws too).
# Load it in its own module: in Main its `construct` collides with scdm_entanglement.construct.
module _FewbandCLI
include(joinpath(@__DIR__, "..", "..", "workflow", "fewband.jl"))
end
using ._FewbandCLI: _propose_norm_cliff_cuts, _audit_hr_decay

@testset "Norm-cliff cut detector, H(R) decay audit, & mlwf_optimizer audit" begin
    # Synthetic spectrum with norm2 cliff at band 9 (jumps from 60 -> 400)
    E_syn = [collect(Float64, range(-5.0, 25.0; length=12)) for _ in 1:4]
    C_syn = [zeros(ComplexF64, 12, 12) for _ in 1:4]
    n2_vals = [1.0, 1.0, 2.0, 4.0, 8.0, 12.0, 45.0, 60.0, 400.0, 600.0, 800.0, 1000.0]
    for k in 1:4, b in 1:12
        C_syn[k][b, b] = sqrt(n2_vals[b])
    end
    cuts = _propose_norm_cliff_cuts(E_syn, C_syn, 2.0, 6, 4)
    cut_nbs = [c[2] for c in cuts]
    @test 8 in cut_nbs   # stops right before the band-9 norm cliff (400)
    @test !(9 in cut_nbs) # must NOT jump over the cliff
    @test allunique(cut_nbs)

    # Real-space H(R) decay audit
    mktempdir() do d
        hr_p = joinpath(d, "wannier90_hr.dat")
        open(hr_p, "w") do io
            println(io, "test")
            println(io, "1")
            println(io, "2")
            println(io, "1 1")
            println(io, "0 0 0 1 1 2.0 0.0")
            println(io, "3 0 0 1 1 0.02 0.0")
        end
        dec = _audit_hr_decay(hr_p, Diagonal([3.0, 3.0, 3.0]))
        @test dec["num_R"] == 2
        @test isapprox(dec["max_R_angstrom"], 9.0; atol=1e-6)
        @test isapprox(dec["max_H0_eV"], 2.0; atol=1e-6)
        @test isapprox(dec["max_H_edge_eV"], 0.02; atol=1e-6)
        @test isapprox(dec["edge_to_origin_ratio"], 0.01; atol=1e-6)
    end

    # mlwf_optimizer counted as manual solver param when explicitly provided
    opts_opt = Dict{String,Any}("mlwf_optimizer" => "lbfgs")
    _, _, sm_opt = _FewbandCLI.FewbandLib.resolve_parameters(opts_opt, 100)
    ma_opt = _FewbandCLI.FewbandLib.audit_manual_parameters(opts_opt, sm_opt)
    @test "mlwf_optimizer" in ma_opt.solver
end

@testset "Strict TRS-SOC symplectic manifold & non-collinear magnetic detection" begin
    # 1. detect_spin_mode cleanly separates TRS-preserving SOC vs broken-TRS noncollinear magnetism
    # Per-atom [up; dn] basis with 1 atom, 2 orbitals per spin -> 4x4 spinful block
    H_soc = ComplexF64[
         1.0      0.2+0.1im   0.0       0.05-0.08im;
         0.2-0.1im -0.5      -0.05+0.08im  0.0;
         0.0     -0.05-0.08im 1.0       0.2-0.1im;
         0.05+0.08im 0.0      0.2+0.1im -0.5
    ]
    # Verify H_soc is Hermitian and TRS-invariant: H_uu = conj(H_dd), H_ud = -conj(H_du)
    H_soc = 0.5 .* (H_soc .+ H_soc')
    S_id = sparse(Matrix{ComplexF64}(I, 4, 4))
    d_soc = (; spinful=true, counts=[4], H=Dict([0,0,0] => sparse(H_soc)), S=Dict([0,0,0] => S_id))
    mode_soc, c_soc = _FewbandCLI.detect_spin_mode(d_soc)
    @test mode_soc == "noncollinear"
    @test c_soc > 1e-2
    @test _FewbandCLI.trs_breaking_norm(d_soc) < 1e-12

    # Add non-collinear Zeeman/exchange field B = (0.3, 0.4, 0.8) eV -> breaks TRS!
    H_mag = copy(H_soc)
    H_mag[1:2, 1:2] .+= 0.8 .* I(2)
    H_mag[3:4, 3:4] .-= 0.8 .* I(2)
    H_mag[1:2, 3:4] .+= (0.3 - 0.4im) .* I(2)
    H_mag[3:4, 1:2] .+= (0.3 + 0.4im) .* I(2)
    d_mag = (; spinful=true, counts=[4], H=Dict([0,0,0] => sparse(H_mag)), S=Dict([0,0,0] => S_id))
    mode_mag, c_mag = _FewbandCLI.detect_spin_mode(d_mag)
    @test mode_mag == "noncollinear_magnetic"
    @test _FewbandCLI.trs_breaking_norm(d_mag) > 0.5

    # 2. Spinful orbital shell parsing (per-atom [up; dn] layout)
    mktempdir() do d_sh
        write(joinpath(d_sh, "orbital_types.dat"), "0 1 2\n") # 1+3+5 = 9 per spin -> 18 spinful
        write(joinpath(d_sh, "element.dat"), "Fe\n")
        shs = _FewbandCLI.parse_orbital_shells(d_sh, [18]; spinful=true)
        @test length(shs) == 6
        @test sum(length(s.orbs) for s in shs) == 18
        @test sort!(reduce(vcat, [collect(s.orbs) for s in shs])) == collect(1:18)
    end

    # 3. FastTRSSymplecticPowerManifold preserves G(-k) == B_trs[k] * conj(G[k]) * J^T to machine precision
    ML = _FewbandCLI.maximally_localized
    nw_t = 4; nk_t = 4
    # 1D 4-point mesh: k=1 (0, TRIM), k=2 (1/4), k=3 (1/2, TRIM), k=4 (3/4, partner of 2)
    k_part = [1, 4, 3, 2]
    # Construct valid skew-symmetric unitary B_trs at TRIMs and paired B(-k) = -B(k)^T
    J4 = ML.kramers_J(nw_t)
    JT4 = -J4
    rng_t = Random.MersenneTwister(42)
    Q1 = svd(randn(rng_t, ComplexF64, nw_t, nw_t)); U1 = Q1.U * Q1.Vt
    Q3 = svd(randn(rng_t, ComplexF64, nw_t, nw_t)); U3 = Q3.U * Q3.Vt
    B1 = U1 * J4 * transpose(U1)   # skew-symmetric unitary!
    B3 = U3 * J4 * transpose(U3)
    Q2 = svd(randn(rng_t, ComplexF64, nw_t, nw_t)); B2 = Q2.U * Q2.Vt
    B4 = -Matrix(transpose(B2))
    M_trs = ML.FastTRSSymplecticPowerManifold(nw_t, k_part, [B1, B2, B3, B4])
    G_raw = [Matrix(svd(randn(rng_t, ComplexF64, nw_t, nw_t)).U) for _ in 1:nk_t]
    G_proj = ML.trs_project_initial_gauge(M_trs, G_raw)
    for ik in 1:nk_t
        ip = k_part[ik]
        @test norm(G_proj[ik]' * G_proj[ik] - I) < 1e-12
        @test norm(G_proj[ip] .- M_trs.B_trs[ik] * conj(G_proj[ik]) * JT4) < 1e-12
    end
    # Test project_tangent! and retract! preserve TRS to machine precision
    X3 = cat(G_proj...; dims=3)
    G3 = randn(rng_t, ComplexF64, nw_t, nw_t, nk_t)
    _FewbandCLI.Optim.project_tangent!(M_trs, G3, X3)
    for ik in 1:nk_t
        ip = k_part[ik]
        # Tangent is skew-Hermitian in gauge coordinates and TRS-equivariant
        @test norm(X3[:, :, ik]' * G3[:, :, ik] + G3[:, :, ik]' * X3[:, :, ik]) < 1e-12
        @test norm(G3[:, :, ip] .- M_trs.B_trs[ik] * conj(G3[:, :, ik]) * JT4) < 1e-12
    end
    X_step = X3 .+ 0.25 .* G3
    _FewbandCLI.Optim.retract!(M_trs, X_step)
    for ik in 1:nk_t
        ip = k_part[ik]
        @test norm(X_step[:, :, ik]' * X_step[:, :, ik] - I) < 1e-12
        @test norm(X_step[:, :, ip] .- M_trs.B_trs[ik] * conj(X_step[:, :, ik]) * JT4) < 1e-12
    end
end
