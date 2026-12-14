using Test, LinearAlgebra, Random, HDF5, JSON

const _OPS_SOC_ROOT = dirname(dirname(@__DIR__))
isdefined(@__MODULE__, :kmesh) || include(joinpath(_OPS_SOC_ROOT, "kmesh.jl"))
isdefined(@__MODULE__, :spread_functional) || include(joinpath(_OPS_SOC_ROOT, "spread_functional.jl"))
isdefined(@__MODULE__, :subspace_opt) || include(joinpath(_OPS_SOC_ROOT, "subspace_opt.jl"))
isdefined(@__MODULE__, :LargeOperators) || include(joinpath(_OPS_SOC_ROOT, "workflow", "large_operators.jl"))
using .kmesh, .spread_functional, .subspace_opt, .LargeOperators

@testset "Wave 3 S2: LargeOperators streaming engine & invariants" begin
    # 1. Exact spectral k-differentiation on 2D WS grid
    lat_col = [4.0 2.0 0.0; 0.0 3.4641016151377544 0.0; 0.0 0.0 15.0]
    mesh = [4, 4, 1]
    ks = LargeOperators.construct_kgrid(mesh)
    R = hcat([[rx, ry, 0] for rx in -1:1 for ry in -1:1]...)
    deg = ones(Float64, size(R, 2))
    D_mats, _ = LargeOperators.build_spectral_k_diff(ks, R, deg, lat_col)
    # Test function f(k) = exp(2pi i k . [1, 0, 0]) + 0.5 * exp(2pi i k . [0, -1, 0])
    nk = size(ks, 2)
    f_vals = [cis(2π * ks[1, k]) + 0.5 * cis(-2π * ks[2, k]) for k in 1:nk]
    df1_num = D_mats[1] * f_vals
    df2_num = D_mats[2] * f_vals
    df3_num = D_mats[3] * f_vals
    for k in 1:nk
        r1 = lat_col[:, 1]; r2 = -lat_col[:, 2]
        df1_ex = im * r1[1] * cis(2π * ks[1, k]) + 0.5 * im * r2[1] * cis(-2π * ks[2, k])
        df2_ex = im * r1[2] * cis(2π * ks[1, k]) + 0.5 * im * r2[2] * cis(-2π * ks[2, k])
        @test abs(df1_num[k] - df1_ex) < 1e-12
        @test abs(df2_num[k] - df2_ex) < 1e-12
        @test abs(df3_num[k]) < 1e-13
    end

    # 2. Exact Pauli algebra in DeepH atom-local [orb_up; orb_dn] basis
    rng = MersenneTwister(2026)
    spatial_counts = [2, 3]
    n_ao = 2 * sum(spatial_counts)
    V = randn(rng, ComplexF64, n_ao, 4)
    tmp1 = similar(V); tmp2 = similar(V); tmp3 = similar(V)
    for a in 1:3
        LargeOperators._apply_pauli_ao!(tmp1, V, spatial_counts, a)
        LargeOperators._apply_pauli_ao!(tmp2, tmp1, spatial_counts, a)
        @test norm(tmp2 - V) < 1e-14  # Sigma_a^2 == I
    end
    # [Sigma_x, Sigma_y] == 2i Sigma_z
    LargeOperators._apply_pauli_ao!(tmp1, V, spatial_counts, 2)
    LargeOperators._apply_pauli_ao!(tmp2, tmp1, spatial_counts, 1)  # sx sy V
    LargeOperators._apply_pauli_ao!(tmp1, V, spatial_counts, 1)
    LargeOperators._apply_pauli_ao!(tmp3, tmp1, spatial_counts, 2)  # sy sx V
    LargeOperators._apply_pauli_ao!(tmp1, V, spatial_counts, 3)     # sz V
    @test norm((tmp2 .- tmp3) .- (2im .* tmp1)) < 1e-14

    # 3. End-to-end streaming projection on synthetic orthogonal + non-orthogonal DeepH v1 spinful model
    mktempdir() do tmpd
        deeph = joinpath(tmpd, "deeph")
        model = joinpath(tmpd, "model")
        mkpath(deeph); mkpath(model)
        # 1 atom with 2 spatial orbitals (s, p_z-like -> l=[0,0] for simplicity, 2 spin channels -> n_ao = 4)
        open(joinpath(deeph, "POSCAR"), "w") do io
            println(io, "test")
            println(io, "1.0")
            println(io, "4.0 0.0 0.0")
            println(io, "0.0 4.0 0.0")
            println(io, "0.0 0.0 15.0")
            println(io, "C")
            println(io, "1")
            println(io, "Direct")
            println(io, "0.0 0.0 0.0")
        end
        open(joinpath(deeph, "info.json"), "w") do io
            JSON.print(io, Dict("atoms_quantity" => 1, "orbits_quantity" => 4, "spinful" => true,
                                "elements_orbital_map" => Dict("C" => [0, 0])))
        end
        # Trivial identity spatial overlap S(R=0) = I_2, diagonal position X_a(R=0) = diag([0.0, 0.5]), Q_aa(R=0) = diag([0.4, 0.7])
        h5open(joinpath(deeph, "overlap.h5"), "w") do f
            f["atom_pairs"] = reshape(Int64[0, 0, 0, 0, 0], 5, 1)
            f["chunk_shapes"] = reshape(Int64[2, 2], 2, 1)
            f["chunk_boundaries"] = Int64[0, 4]
            f["entries"] = Float64[1.0, 0.0, 0.0, 1.0]
        end
        pao_h5 = joinpath(tmpd, "pao_csr.h5")
        h5open(pao_h5, "w") do f
            f["atom_pairs"] = reshape(Int64[0, 0, 0, 0, 0], 5, 1)
            f["chunk_shapes"] = reshape(Int64[2, 2], 2, 1)
            f["chunk_boundaries"] = Int64[0, 4]
            # Python (3, nnz) -> Julia (nnz, 3): row-major 2x2 block diag(0.0, 0.5)
            X = zeros(Float64, 4, 3)
            X[4, 1] = 0.5; X[4, 2] = -0.3
            Q = zeros(Float64, 4, 6)
            Q[1, 1] = 0.4; Q[4, 1] = 0.75  # Q_xx >= X_x^2 (0.4 >= 0, 0.75 >= 0.25)
            Q[1, 4] = 0.4; Q[4, 4] = 0.55  # Q_yy >= X_y^2 (0.4 >= 0, 0.55 >= 0.09)
            Q[1, 6] = 0.2; Q[4, 6] = 0.2
            f["X_entries"] = X
            f["Q_entries"] = Q
        end
        # Write minimal wannier90_hr.dat for 2x2x1 mesh, nw = 2 (spin-up + spin-down on orbital 1)
        open(joinpath(model, "wannier90_hr.dat"), "w") do io
            println(io, "test")
            println(io, "2")
            println(io, "1")
            println(io, "1")
            for n in 1:2, m in 1:2
                println(io, "0 0 0 $m $n 0.0 0.0")
            end
        end
        # W_AO: nw=2, nk=4: col 1 = spin-up orb 1 (idx 1), col 2 = spin-dn orb 2 (idx 4)
        W = zeros(ComplexF64, 4, 2, 4)
        for k in 1:4
            W[1, 1, k] = 1.0
            W[4, 2, k] = 1.0
        end
        h5open(joinpath(model, "W_AO.h5"), "w") do f
            f["W_AO"] = W
        end
        out_ops = joinpath(tmpd, "ops.h5")
        res = stream_project_large_operators(deeph, model, pao_h5; out_h5=out_ops, kmesh=[2, 2, 1], prefer_cache=false)
        diag = res["diagnostics"]
        @test diag["max_S_orth_err"] < 1e-13
        @test diag["max_r_herm_err"] < 1e-13
        @test diag["max_G_herm_err"] < 1e-13
        @test diag["min_g_cont_eig"] >= -1e-12
        # Check exact projected position & spin:
        # col 1 (orb1 up): x=0.0, y=0.0, sz=+0.5; col 2 (orb2 dn): x=0.5, y=-0.3, sz=-0.5
        rR = res["r_W_R"]
        @test abs(rR[1, 1, 1, 1] - 0.0) < 1e-12
        @test abs(rR[1, 1, 2, 2] - 0.5) < 1e-12
        @test abs(rR[1, 2, 2, 2] - (-0.3)) < 1e-12
        sR = res["S_W_R"]
        @test abs(sR[1, 3, 1, 1] - 0.5) < 1e-12
        @test abs(sR[1, 3, 2, 2] - (-0.5)) < 1e-12
        @test isfile(out_ops)
    end
end

@testset "Wave 3 S3: Core-protected k-selective freeze & Kramers-aware outer continuity smoothing" begin
    # 1. TBG11164-like 16-band frozen manifold with 4 deeply isolated interior flat bands [7..10]
    #    and pinched bottom outer boundary bands [3, 4] touching exterior band 2 at k=3!
    nk = 4; nb = 20; nw = 18
    bvec = [0.2, 0.0, 0.0]
    base_e = vcat([-0.5, -0.25], collect(range(-0.18, -0.05; length=4)),
                  [-0.01, -0.005, 0.005, 0.01],
                  collect(range(0.05, 0.18; length=6)), [0.25, 0.35, 0.45, 0.55])
    energies = [copy(base_e) for _ in 1:nk]
    # At k=3, band 3 pinches against exterior band 2 (gap = 0.002 eV!)
    energies[3][3] = energies[3][2] + 0.002
    K = KPoints(undef, nk)
    for k in 1:nk
        kp = mod1(k + 1, nk); km = mod1(k - 1, nk)
        Mp = Matrix{ComplexF64}(I, nb, nb)
        Mm = Matrix{ComplexF64}(I, nb, nb)
        if k == 3
            c = cos(0.75); s = sin(0.75)
            Mp[2:3, 2:3] = [c -s; s c]
            Mm[2:3, 2:3] = [c  s; -s c]
        end
        K[k] = kmesh.KPoint(k, 2, [kmesh.Neighbor(kp, bvec, 1.0, Mp), kmesh.Neighbor(km, -bvec, 1.0, Mm)])
    end
    frozen_ids = [collect(3:18) for _ in 1:nk]
    target_ids = deepcopy(frozen_ids)
    new_frz, aud = select_k_selective_frozen_ids(K, energies, frozen_ids, target_ids;
                                                 gap_pinch_eV=0.015, leak_thr=0.08, protect_core_gap_eV=0.050)
    @test aud["modified"] == true
    @test !(3 in new_frz[3])
    # All 4 interior flat bands [7..10] AND non-pinched bands MUST stay strictly frozen at EVERY k-point!
    for k in 1:nk, b in 7:10
        @test b in new_frz[k]
    end
    # Never peel more than a tiny fraction of states (regression guard against old `|| true` 93% bug!)
    @test aud["n_states_unfrozen"] <= 4
    @test target_ids == [collect(3:18) for _ in 1:nk]

    # 2. Kramers-TRS paired k-selective freeze: frozen counts stay strictly even & (k, -k) symmetric
    partners = [1, 4, 3, 2]  # 1 & 3 are TRIMs; (2, 4) is a (k, -k) pair
    energies_soc = [[-0.5, -0.5, -0.15, -0.15, -0.01, -0.01, 0.01, 0.01, 0.15, 0.15, 0.5, 0.5] for _ in 1:4]
    energies_soc[2][3] = -0.495; energies_soc[2][4] = -0.495  # pinch only at k=2!
    K_soc = KPoints(undef, 4)
    for k in 1:4
        kp = mod1(k + 1, 4); km = mod1(k - 1, 4)
        Mp = Matrix{ComplexF64}(I, 12, 12); Mm = Matrix{ComplexF64}(I, 12, 12)
        K_soc[k] = kmesh.KPoint(k, 2, [kmesh.Neighbor(kp, bvec, 1.0, Mp), kmesh.Neighbor(km, -bvec, 1.0, Mm)])
    end
    frz_soc = [collect(3:10) for _ in 1:4]
    nf_soc, aud_soc = select_k_selective_frozen_ids(K_soc, energies_soc, frz_soc, deepcopy(frz_soc);
                                                    kramers_trs=true, trs_partners=partners)
    @test aud_soc["modified"] == true
    @test all(k -> iseven(length(nf_soc[k])), 1:4)
    @test nf_soc[2] == nf_soc[4]  # strict (k, -k) symmetry!
    @test !(3 in nf_soc[2]) && !(4 in nf_soc[2])  # peeled entire Kramers pair!
    for k in 1:4, b in 5:8
        @test b in nf_soc[k]  # core Kramers bands strictly protected!
    end

    # 3. smooth_outer_subspace_continuity! cures outer-window discontinuity while preserving frozen states to <1e-12
    nk_c = 6; nb_c = 6; nw_c = 4
    K_c = KPoints(undef, nk_c)
    for k in 1:nk_c
        kp = mod1(k + 1, nk_c); km = mod1(k - 1, nk_c)
        K_c[k] = kmesh.KPoint(k, 2, [
            kmesh.Neighbor(kp, [0.3, 0.0, 0.0], 1.0, Matrix{ComplexF64}(I, nb_c, nb_c)),
            kmesh.Neighbor(km, [-0.3, 0.0, 0.0], 1.0, Matrix{ComplexF64}(I, nb_c, nb_c)),
        ])
    end
    frz_c = [[1, 2] for _ in 1:nk_c]
    # Construct discontinuous SCDM-like initial U: frozen bands 1,2 everywhere,
    # outer bands switch abruptly from [3,4] on k=1..3 to [5,6] (near-orthogonal!) on k=4..6 -> m_min_sv ~ 0.05!
    U_disc = Vector{Matrix{ComplexF64}}(undef, nk_c)
    for k in 1:nk_c
        Uk = zeros(ComplexF64, nb_c, nw_c)
        Uk[1, 1] = 1.0; Uk[2, 2] = 1.0
        if k <= 3
            Uk[3, 3] = 1.0; Uk[4, 4] = 1.0
        else
            # Slight mix (0.05) with [3,4] + dominant [5,6] -> m_min_sv = 0.05 across (3,4) and (6,1)
            th = acos(0.05)
            Uk[3, 3] = cos(th); Uk[5, 3] = sin(th)
            Uk[4, 4] = cos(th); Uk[6, 4] = sin(th)
        end
        U_disc[k] = Uk
    end
    sv0, _, _ = compute_min_subspace_sv(K_c, U_disc)
    @test sv0 < 0.06
    sm_aud = smooth_outer_subspace_continuity!(K_c, U_disc, frz_c; trigger_sv=0.20, target_sv=0.50, iters=150)
    @test sm_aud["performed"] == true
    @test sm_aud["accepted"] == true
    @test sm_aud["m_min_sv_after"] > 0.45
    @test sm_aud["max_frozen_err"] < 1e-12

    # 4. Already-continuous subspace must be a strict NO-OP!
    U_good = copy.(U_disc)
    sm_noop = smooth_outer_subspace_continuity!(K_c, U_good, frz_c; trigger_sv=0.20)
    @test sm_noop["performed"] == false
    @test sm_noop["reason"] == "already_continuous"
end
