using Test, LinearAlgebra, SparseArrays, Random, HDF5, JSON, SHA
isdefined(Main, :v1_blocks) || include("../../workflow/deeph_v1.jl")
isdefined(Main, :write_w_ao_reconstruction_manifest!) || include("../../workflow/reconstruct_w_ao.jl")

@testset "perf-wave1: real-matrix DeepH-v1 loader, caching & threading" begin
    mktempdir() do tmp
        pairs = Int32[0 0; 0 0; 0 0; 0 0; 0 0][:, 1:1]
        # 2x2 real symmetric block across R=(0,0,0), (1,0,0), (-1,0,0)
        p_all = Int32[0 1 -1; 0 0 0; 0 0 0; 0 0 0; 0 0 0]
        bounds = Int64[0, 4, 8, 12]
        shapes = Int32[2 2 2; 2 2 2]
        entries_real = Float64[1.0, 0.2, 0.2, 2.0,  0.1, 0.05, 0.0, 0.1,  0.1, 0.0, 0.05, 0.1]
        h_real_path = joinpath(tmp, "h_real.h5")
        h5open(h_real_path, "w") do f
            f["atom_pairs"] = p_all
            f["chunk_boundaries"] = bounds
            f["chunk_shapes"] = shapes
            f["entries"] = entries_real
        end
        blks_r = v1_blocks(h_real_path, [2], false)
        @test eltype(blks_r[[0, 0, 0]]) == Float64
        @test blks_r[[0, 0, 0]] isa SparseMatrixCSC{Float64, Int}
        @test kmesh.is_hermitian_R_dict(blks_r)

        # Complex entries with nonzero imag must stay ComplexF64
        entries_cplx = ComplexF64.(entries_real) .+ im * ComplexF64[0, 0.1, -0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        h_cplx_path = joinpath(tmp, "h_cplx.h5")
        h5open(h_cplx_path, "w") do f
            f["atom_pairs"] = p_all
            f["chunk_boundaries"] = bounds
            f["chunk_shapes"] = shapes
            f["entries"] = entries_cplx
        end
        blks_c = v1_blocks(h_cplx_path, [2], false)
        @test eltype(blks_c[[0, 0, 0]]) == ComplexF64
        @test kmesh.is_hermitian_R_dict(blks_c)

        # Complex entries with all-zero imag optimize down to Float64
        h_c0_path = joinpath(tmp, "h_c0.h5")
        h5open(h_c0_path, "w") do f
            f["atom_pairs"] = p_all
            f["chunk_boundaries"] = bounds
            f["chunk_shapes"] = shapes
            f["entries"] = ComplexF64.(entries_real)
        end
        blks_c0 = v1_blocks(h_c0_path, [2], false)
        @test eltype(blks_c0[[0, 0, 0]]) == Float64
        @test Matrix(blks_c0[[0, 0, 0]]) == Matrix(blks_r[[0, 0, 0]])

        # Position blocks preserve Float64 across all 3 axes
        pos_path = joinpath(tmp, "position_matrix.h5")
        h5open(pos_path, "w") do f
            f["atom_pairs"] = p_all
            f["chunk_boundaries"] = bounds
            f["chunk_shapes"] = shapes
            f["entries"] = hcat(entries_real, 2.0 .* entries_real, 3.0 .* entries_real)
        end
        rx, ry, rz = v1_position_blocks(pos_path, [2], false)
        @test eltype(rx[[0, 0, 0]]) == Float64
        @test Matrix(ry[[0, 0, 0]]) ≈ 2.0 .* Matrix(rx[[0, 0, 0]])
        @test Matrix(rz[[0, 0, 0]]) ≈ 3.0 .* Matrix(rx[[0, 0, 0]])
    end
end

@testset "perf-wave1: kmesh symR, SCDM TRS guard & cross-nw cache" begin
    rng = MersenneTwister(20261214)
    n_ao = 8; nb = 6
    mesh = [4, 4, 1]
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    rlat = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0] .* (2π / 4.0)
    pos = rand(rng, 3, n_ao)

    # Real Hermitian S(R) and H(R)
    A0 = randn(rng, n_ao, n_ao); H0 = sparse(0.5 * (A0 + A0'))
    B1 = sparse(0.15 * randn(rng, n_ao, n_ao))
    B2 = sparse(0.12 * randn(rng, n_ao, n_ao))
    H_R = Dict([0,0,0] => H0, [1,0,0] => B1, [-1,0,0] => sparse(B1'), [0,1,0] => B2, [0,-1,0] => sparse(B2'))
    S0 = sparse(Matrix{Float64}(I, n_ao, n_ao) + 0.05 * (A0 + A0') / (1 + norm(A0)))
    S1 = sparse(0.02 * randn(rng, n_ao, n_ao))
    S_R = Dict([0,0,0] => S0, [1,0,0] => S1, [-1,0,0] => sparse(S1'))
    @test kmesh.is_hermitian_R_dict(S_R)

    # Asymmetric S_R must return symR=false
    S_asym = Dict([0,0,0] => S0, [1,0,0] => S1)
    @test !kmesh.is_hermitian_R_dict(S_asym)

    # Solve eigenpairs with independent phases at k and -k (testing general unitary TRS Q check!)
    E = Vector{Vector{Float64}}(undef, nk)
    C = Vector{Matrix{ComplexF64}}(undef, nk)
    S_eager = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, nk)
    for k in 1:nk
        kv = ks[:, k]
        Hk = sum(cis(2π * dot(kv, r)) * v for (r, v) in H_R)
        Sk = sum(cis(2π * dot(kv, r)) * v for (r, v) in S_R)
        f = eigen(Hermitian(Matrix(0.5 * (Hk + Hk'))), Hermitian(Matrix(0.5 * (Sk + Sk'))))
        E[k] = f.values[1:nb]
        # Multiply by random band phases to simulate independent solve without TRS cache folding
        ph = cis.(2π * rand(rng, nb))
        C[k] = f.vectors[:, 1:nb] * Diagonal(ph)
        S_eager[k] = sparse(0.5 * (Sk + Sk'))
    end

    # get_overlap symR=true vs symR=false must agree to < 1e-14
    b1 = [rlat[1, 1] / 4, 0.0]
    M_sym = kmesh.get_overlap(C, 1, 2, S_R, ks, rlat, pos, b1; symR=true)
    M_raw = kmesh.get_overlap(C, 1, 2, S_R, ks, rlat, pos, b1; symR=false)
    @test norm(M_sym - M_raw) < 1e-14

    # Cross-nw cache + TRS parity for both mulliken (lazy S_R) and lowdin (eager S)
    struct _PerfTestLazyS{M} <: AbstractVector{Any}
        S_R::M
        ks::Matrix{Float64}
    end
    Base.size(L::_PerfTestLazyS) = (size(L.ks, 2),)
    Base.getindex(L::_PerfTestLazyS, i::Int) = sum(cis(2π * dot(L.ks[:, i], r)) * v for (r, v) in L.S_R)
    lazy_S = _PerfTestLazyS(S_R, ks)
    for (basis, ov) in (("mulliken", lazy_S), ("lowdin", S_eager))
        scdm_entanglement.clear_cache!()
        for nw in (2, 3, 4)
            cfg = Dict{String,Any}(
                "kmesh" => mesh, "num_band" => nb, "num_wann" => nw,
                "fermi_level" => 0.0, "scdm_mu" => 0.0, "scdm_sigma" => 2.0,
                "scdm_entanglement" => "gaussian", "scdm_basis" => basis,
                "scdm_anchor" => "optimal", "scdm_frozen" => false,
            )
            U_cached, aud_cached = scdm_entanglement.construct(E, C, cfg; overlaps=ov)
            # Compare against explicit uncached weighted_adjoint + select_columns
            X_ref = [scdm_entanglement.weighted_adjoint(C[k], scdm_entanglement.weights(E[k], "gaussian", 0.0, 2.0);
                        basis=basis, overlap=(basis == "mulliken" ? S_eager[k] : ov[k])) for k in 1:nk]
            sel_ref, _ = scdm_entanglement.select_columns(X_ref, nw; anchor="optimal")
            @test aud_cached["selected"]["min_eigenvalue"] ≈ sel_ref["min_eigenvalue"] atol=1e-12
            # Verify projector/gauge invariance against reference columns
            if aud_cached["selected"]["columns"] == sel_ref["columns"]
                for k in 1:nk
                    f = svd(X_ref[k][:, sel_ref["columns"]])
                    @test norm(U_cached[k] - f.U * f.Vt) < 1e-11
                end
            end
        end
    end

    # Broken-TRS magnetic complex H(R): E(-k) != E(k), MUST disable TRS pairing and match brute force!
    H_mag = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64,Int}}(r => ComplexF64.(v) for (r, v) in H_R)
    B_im = sparse(0.3im * randn(rng, n_ao, n_ao))
    H_mag[[1,0,0]] = ComplexF64.(H_mag[[1,0,0]]) + B_im
    H_mag[[-1,0,0]] = sparse(H_mag[[1,0,0]]')
    E_m = Vector{Vector{Float64}}(undef, nk)
    C_m = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        kv = ks[:, k]
        Hk = sum(cis(2π * dot(kv, r)) * v for (r, v) in H_mag)
        Sk = S_eager[k]
        f = eigen(Hermitian(Matrix(0.5 * (Hk + Hk'))), Hermitian(Matrix(Sk)))
        E_m[k] = f.values[1:nb]
        C_m[k] = f.vectors[:, 1:nb]
    end
    scdm_entanglement.clear_cache!()
    cfg_m = Dict{String,Any}(
        "kmesh" => mesh, "num_band" => nb, "num_wann" => 3,
        "fermi_level" => 0.0, "scdm_mu" => 0.0, "scdm_sigma" => 2.0,
        "scdm_entanglement" => "gaussian", "scdm_basis" => "mulliken",
        "scdm_anchor" => "optimal", "scdm_frozen" => false,
    )
    U_m, aud_m = scdm_entanglement.construct(E_m, C_m, cfg_m; overlaps=lazy_S)
    # Verify NO TRS partners were used on broken-TRS magnetic system
    entry_m = scdm_entanglement._BASIS_CACHE[].second
    @test all(==(0), entry_m.partners)
    X_m_ref = [scdm_entanglement.weighted_adjoint(C_m[k], scdm_entanglement.weights(E_m[k], "gaussian", 0.0, 2.0);
                basis="mulliken", overlap=S_eager[k]) for k in 1:nk]
    sel_m_ref, _ = scdm_entanglement.select_columns(X_m_ref, 3; anchor="optimal")
    @test aud_m["selected"]["columns"] == sel_m_ref["columns"]
    @test aud_m["selected"]["min_eigenvalue"] ≈ sel_m_ref["min_eigenvalue"] atol=1e-12
    scdm_entanglement.clear_cache!()
end

@testset "perf-wave1: w_ao_reconstruction_manifest & strict gauge rejection" begin
    rng = MersenneTwister(98765)
    n_ao = 12; nb = 6; nw = 3; nk = 4
    ks = [0.0 0.5 0.0 0.5; 0.0 0.0 0.5 0.5; 0.0 0.0 0.0 0.0]
    E = [sort(randn(rng, nb)) for _ in 1:nk]
    C = [Matrix(qr(randn(rng, ComplexF64, n_ao, nb)).Q) for _ in 1:nk]
    U = Array{ComplexF64,3}(undef, nb, nw, nk)
    W_true = Array{ComplexF64,3}(undef, n_ao, nw, nk)
    for k in 1:nk
        U[:, :, k] = Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q)
        W_true[:, :, k] = C[k] * U[:, :, k]
    end
    data = (; E, C, ks, offset=0)

    mktempdir() do tmp
        cache_dir = joinpath(tmp, "cache", "testkey123")
        model_dir = joinpath(tmp, "model")
        mkpath(cache_dir); mkpath(model_dir)
        # Write eigen_cache entries matching jobs/eigen_cache.jl format
        for k in 1:nk
            kv = ks[:, k]
            a = mod(round(Int64, mod(kv[1], 1.0) * 1_000_000_000), Int64(1_000_000_000))
            b = mod(round(Int64, mod(kv[2], 1.0) * 1_000_000_000), Int64(1_000_000_000))
            c = mod(round(Int64, mod(kv[3], 1.0) * 1_000_000_000), Int64(1_000_000_000))
            fname = "k_$(a)_$(b)_$(c)__dummy$(k).h5"
            h5open(joinpath(cache_dir, fname), "w") do f
                f["energy"] = E[k]
                f["vectors"] = C[k]
            end
        end
        h5open(joinpath(model_dir, "U_optimized.h5"), "w") do f
            f["U_optimized"] = U
        end
        rep = Dict{String,Any}("software_version" => Dict("autowannier_version" => "test", "git_commit" => "abc123"))
        summary = write_w_ao_reconstruction_manifest!(
            model_dir, data, U, [2, 2, 1], rep;
            cache_dir=cache_dir, trs=false, w_ao_saved=false,
        )
        @test summary["reconstructable_from_cache"] == true
        @test isfile(joinpath(model_dir, "w_ao_reconstruction_manifest.json"))

        # Happy path: exact bit-for-bit reconstruction
        out_h5 = joinpath(model_dir, "W_AO_recon.h5")
        reconstruct_w_ao(model_dir; out_path=out_h5)
        W_rec = h5read(out_h5, "W_AO")
        @test W_rec == W_true

        # Adversarial gauge mismatch: flip phase of 1 eigenvector column (same eigenvalues!) -> MUST REJECT!
        C_bad = deepcopy(C)
        C_bad[2][:, 1] .*= cis(0.25)
        out_bad = joinpath(model_dir, "W_AO_bad.h5")
        @test_throws ErrorException reconstruct_w_ao(model_dir; out_path=out_bad, C_override=C_bad, E_override=E)
        @test !isfile(out_bad)

        # Adversarial cache file gauge corruption -> MUST REJECT!
        k2_file = JSON.parsefile(joinpath(model_dir, "w_ao_reconstruction_manifest.json"))["per_k"][2]["cache_file"]
        h5open(joinpath(cache_dir, k2_file), "w") do f
            f["energy"] = E[2]
            f["vectors"] = C_bad[2]
        end
        @test_throws ErrorException reconstruct_w_ao(model_dir; out_path=out_bad)
        @test !isfile(out_bad)
    end
end
