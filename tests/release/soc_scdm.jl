@testset "Non-magnetic SOC SCDM: paired QR, even multiplet-safe frozen window, complex H(R) & Kramers" begin
    # 1. Multiplet-safe even frozen window never cuts a Kramers/near-degenerate pair
    e = [-5.0, -5.0, -2.0, -1.999, 0.0, 0.002, 3.599, 3.601, 6.0, 6.0]
    cfg = Dict("fermi_level" => 0.0, "scdm_frozen_bounds" => [-6.0, 3.6], "soc_degeneracy_tol_eV" => 0.005)
    ids, prot = scdm_entanglement.frozen_indices_soc(e, cfg)
    @test ids == [1, 2, 3, 4, 5, 6]  # pair (7,8) split by 3.6 is released whole!
    @test iseven(length(ids))
    @test prot >= 1

    # Odd single state at top is released so frozen count stays even
    e_odd = [-5.0, -5.0, -1.0, -0.999, 2.0, 5.0]
    ids2, _ = scdm_entanglement.frozen_indices_soc(e_odd, cfg)
    @test ids2 == [1, 2, 3, 4]
    @test iseven(length(ids2))

    # 2. Block-2 paired QR selects (up, down) partners together
    rng = MersenneTwister(20261128)
    # 2 atoms, each with 2 spatial orbitals -> site_norbits = [4, 4] (total 8 spinor cols)
    # Per-atom [up, down]: atom1 up=(1,2), dn=(3,4); atom2 up=(5,6), dn=(7,8)
    site_norbits = [4, 4]
    pool = collect(1:8)
    pairs = scdm_entanglement.paired_column_indices(pool, site_norbits)
    @test pairs == [(1, 3), (2, 4), (5, 7), (6, 8)]
    X = [randn(rng, ComplexF64, 6, 8) for _ in 1:4]
    sel, _ = scdm_entanglement.select_columns_paired(X, 4, pairs; anchor="optimal")
    @test length(sel["columns"]) == 4
    @test Set(sel["columns"]) == Set([sel["columns"][1], sel["columns"][2], sel["columns"][3], sel["columns"][4]])
    # Selected columns come in exact (u, d) pairs from pairs
    pair_set = Set(pairs)
    @test (sel["columns"][1], sel["columns"][2]) in pair_set
    @test (sel["columns"][3], sel["columns"][4]) in pair_set

    # 3. End-to-end MoTe2_soc on 4x4x1 mesh: complex H(R), even frozen, Kramers TRIM splitting < 0.01 meV
    pre = normpath(joinpath(@__DIR__, "..", "MoTe2_soc", "preprocessed"))
    if isdir(pre)
        info = JSON.parsefile(joinpath(pre, "info.json"))
        @test info["isspinful"] == true
        types = [parse.(Int, split(l)) for l in readlines(joinpath(pre, "orbital_types.dat"))]
        counts = [sum(2l+1 for l in t) * 2 for t in types]
        n = sum(counts); starts = cumsum(vcat(1, counts[1:end-1]))
        H_R = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64, Int}}()
        S_R = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64, Int}}()
        for (fn, dest, exp_s) in (("hamiltonians_pred.h5", H_R, false), ("overlaps.h5", S_R, true))
            for (key, blk) in scdm_utils._create_dict_h5(joinpath(pre, fn))
                a = key[1:3]; i, j = key[4:5]
                b = exp_s ? vcat(hcat(blk, zeros(eltype(blk), size(blk))), hcat(zeros(eltype(blk), size(blk)), blk)) : blk
                m = get!(dest, a) do; spzeros(ComplexF64, n, n); end
                m[starts[i]:starts[i]+counts[i]-1, starts[j]:starts[j]+counts[j]-1] = b
            end
        end
        # Confirm complex H(R) imaginary part preserved
        @test maximum(maximum(abs.(imag.(Matrix(v)))) for v in values(H_R)) > 1e-3
        B = Matrix{Float64}(readdlm(joinpath(pre, "rlat.dat")))
        pos = scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre, "site_positions.dat"))), counts)
        cfg_soc = Dict(
            "calc_job" => "scdm_entanglement",
            "methods" => Dict("scdm_entanglement" => true),
            "kmesh" => [4, 4, 1], "num_wann" => 26, "fermi_level" => info["fermi_level"],
            "scdm_entanglement" => "erfc", "scdm_basis" => "lowdin", "scdm_anchor" => "optimal",
            "scdm_mu" => -2.3, "scdm_sigma" => 3.3, "scdm_exclude_bands" => 28,
            "common_target_offset" => 28, "common_target_count" => 26,
            "scdm_frozen" => true, "scdm_frozen_bounds" => [-13.4, 3.6],
            "soc_degeneracy_tol_eV" => 0.005, "use_MLWF" => true, "spread_form" => "log",
            "mlwf_iterations" => 20, "mlwf_seconds" => 60.0, "mlwf_initial_global_seed" => 2026112211,
        )
        mktempdir() do td
            rep = job_scdm_entanglement.run(cfg_soc, Dict("deeph_dir" => pre, "scdm_dir" => td), H_R, S_R, B, pos, counts, n, true)
            @test rep["spinful"] == true
            @test rep["frozen_counts_all_even"] == true
            @test rep["orthonormality_error"] < 1e-8
            @test rep["final_frozen_projector_error"] < 1e-8
            @test rep["kramers_trim_max_splitting_meV"] < 0.01
            @test rep["trs_optimization_constrained"] == true   # soc_trs_enforce defaults to true since ade1d54
            @test rep["trs_offgrid_points"] == 64
            @test rep["trs_k_minus_k_ongrid_max_diff_meV"] < 0.01
            @test rep["trs_k_minus_k_offgrid_max_diff_meV"] < 1.0
            @test rep["trs_k_minus_k_max_diff_meV"] >= rep["trs_k_minus_k_offgrid_max_diff_meV"]
        end
    end
end

@testset "Reviewer audit: [1,2] parity loop, multi-atom pairing, rank-deficient pair, symplectic U^T J U = J" begin
    # 1. [1, 2] group sizes inside window -> total 3 (odd) -> while-loop drops [2] then [1] -> 0 (even), never splits [2]
    e_12 = [-5.0, -3.0, -2.999, 2.0, 2.001]
    cfg_12 = Dict("fermi_level" => 0.0, "scdm_frozen_bounds" => [-6.0, 0.0], "soc_degeneracy_tol_eV" => 0.005)
    kept_12, prot_12 = scdm_entanglement.frozen_indices_soc(e_12, cfg_12; offset=0)
    @test isempty(kept_12)
    @test iseven(length(kept_12))
    @test prot_12 == 2

    # 2. [2, 1] group sizes inside window -> total 3 (odd) -> drops [1] -> keeps [2] (even!)
    e_21 = [-5.0, -4.999, -2.0, 2.0, 2.001]
    kept_21, prot_21 = scdm_entanglement.frozen_indices_soc(e_21, cfg_12; offset=0)
    @test kept_21 == [1, 2]
    @test iseven(length(kept_21))

    # 2b. global_band_indices with kramers_trs (Bi2Se3_SOC --target auto regression: must pass k=k!)
    rng_g = MersenneTwister(20261225)
    C_g = [Matrix{ComplexF64}(qr(randn(rng_g, ComplexF64, 8, 6)).Q) for _ in 1:2]
    E_g = [[-3.0, -2.999, -1.0, -0.999, 1.5, 1.501], [-2.8, -2.799, -0.8, -0.799, 1.7, 1.701]]
    S_g = [sparse(Matrix{ComplexF64}(I, 8, 8)) for _ in 1:2]
    cfg_g = Dict{String,Any}(
        "fermi_level" => 0.0,
        "scdm_mu" => 0.0,
        "scdm_sigma" => 2.0,
        "num_wann" => 4,
        "scdm_frozen" => true,
        "scdm_frozen_policy" => "global_band_indices",
        "target_local_ids" => [[3, 4], [3, 4]],
        "scdm_frozen_bounds" => [-2.0, 2.0],
        "scdm_basis" => "pao",
    )
    U_g, aud_g = scdm_entanglement.construct(E_g, C_g, cfg_g; overlaps=S_g, spinful=true, site_norbits=[8])
    @test length(U_g) == 2 && size(U_g[1]) == (6, 4)
    @test aud_g["frozen_counts_all_even"] == true
    @test aud_g["frozen"][1]["frozen_count"] == 2 && aud_g["frozen"][2]["frozen_count"] == 2

    # 3. Multi-atom heterogeneous site_norbits [8, 12] -> per-atom [up, down] pairing
    pool = collect(1:20)
    pairs = scdm_entanglement.paired_column_indices(pool, [8, 12])
    @test length(pairs) == 10
    @test pairs[1] == (1, 5) && pairs[4] == (4, 8)
    @test pairs[5] == (9, 15) && pairs[10] == (14, 20)

    # 4. Rank-deficient column pair handled cleanly in block2_pivoted_columns
    Xa = zeros(ComplexF64, 6, 8)
    Xa[1:4, 1:4] .= Matrix{ComplexF64}(I, 4, 4)
    Xa[1:4, 5:8] .= Matrix{ComplexF64}(I, 4, 4) # collinear up/down block
    Xa[5, 2] = 1.0; Xa[6, 6] = 1.0
    p_rd = [(1,5), (2,6), (3,7), (4,8)]
    chosen = scdm_entanglement.block2_pivoted_columns(Xa, p_rd, 2)
    @test length(chosen) == 4 && iseven(length(chosen))

    # 5. Symplectic seed Sp(nw/2) satisfies U'U = I and U^T J U = J (with J = kron(I_np, [0 1; -1 0]))
    np = 4; nw = 2 * np
    rng_s = MersenneTwister(20261128)
    A_s = randn(rng_s, ComplexF64, np, np); B_s = randn(rng_s, ComplexF64, np, np)
    M_sp = vcat(hcat(A_s, -conj(B_s)), hcat(B_s, conj(A_s)))
    perm = reduce(vcat, [[i, np + i] for i in 1:np])
    f = svd(M_sp[perm, perm])
    U_sp = f.U * f.Vt
    J = zeros(ComplexF64, nw, nw)
    for i in 1:np
        J[2i-1, 2i] = 1.0; J[2i, 2i-1] = -1.0
    end
    @test norm(U_sp' * U_sp - I) < 1e-13
    @test norm(transpose(U_sp) * J * U_sp - J) < 1e-13
end

@testset "SOC off-grid (k, -k) TRS audit catches TRS breaking invisible at TRIMs" begin
    # Construct a 2-band 4x4x1 model with odd sin(2pi kx) term:
    # At all TRIMs (kx in {0, 0.5}), sin(2pi kx) == 0 so TRIM Kramers splitting is 0,
    # while at off-grid k, E(k) != E(-k) so off-grid TRS check MUST detect it!
    mesh = [4, 4, 1]
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    H = zeros(ComplexF64, 2, 2, nk)
    for k in 1:nk
        s = 0.05 * sin(2pi * ks[1, k])
        H[1, 1, k] = s
        H[2, 2, k] = s
    end
    aud = job_scdm_entanglement._soc_trs_audit(H, ks, mesh, 2; n_offgrid=32, seed=2026112902)
    @test aud["kramers_trim_max_splitting_meV"] < 1e-12
    @test aud["trs_k_minus_k_offgrid_max_diff_meV"] > 10.0  # ~100 meV
    @test aud["trs_k_minus_k_max_diff_meV"] == max(aud["trs_k_minus_k_ongrid_max_diff_meV"], aud["trs_k_minus_k_offgrid_max_diff_meV"])
end
