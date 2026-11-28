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
        end
    end
end
