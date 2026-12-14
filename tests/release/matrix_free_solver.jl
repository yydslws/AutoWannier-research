using Test, LinearAlgebra, SparseArrays, Random

if !isdefined(@__MODULE__, :_bks_spmul)
    if isdefined(@__MODULE__, :job_scdm_entanglement)
        using .job_scdm_entanglement: _bks_spmul, _bks_AtB, _bks_mul!, _bks_s_qr2!,
                                      block_krylov_schur_solve, near_fermi,
                                      _nf_is_real_symmetric_hs, _nf_to_real_sym, _nf_pardiso_iparm2
    else
        include(joinpath(@__DIR__, "../../scdm_utils.jl"))
        include(joinpath(@__DIR__, "../../kmesh.jl"))
        include(joinpath(@__DIR__, "../../jobs/block_krylov_schur.jl"))
        include(joinpath(@__DIR__, "../../jobs/near_fermi.jl"))
    end
end
if !isdefined(@__MODULE__, :near_fermi_mixed_precision)
    include(joinpath(@__DIR__, "../../workflow/mixed_precision_solver.jl"))
end
if !isdefined(@__MODULE__, :near_fermi_matrix_free)
    include(joinpath(@__DIR__, "../../workflow/matrix_free_solver.jl"))
end

@testset "Priority A3 & Issue 3: Matrix-Free O(nnz) Solvers & Mixed-Precision Smart Shift Offset" begin
    rng = MersenneTwister(20261214)

    # ------------------------------------------------------------------
    # Build a synthetic gapped mid-gap defect non-orthogonal AO Hamiltonian
    # (12 atoms x 13 orbitals = 156 AOs, atom-block structure, 2.4 eV gap
    #  with 4 isolated mid-gap defect states right near ef = 0.0!)
    # ------------------------------------------------------------------
    n_atoms = 12
    na = 13
    n = n_atoms * na
    atom_counts = fill(na, n_atoms)

    # Construct block-diagonal dominant H0 + weak inter-atom hopping + SPD overlap S
    H_dense = zeros(Float64, n, n)
    S_dense = zeros(Float64, n, n)
    for a in 1:n_atoms
        r = ((a - 1) * na + 1):(a * na)
        # 6 valence orbitals in [-4.5, -1.6], 7 conduction orbitals in [+1.6, +5.0]
        e_loc = vcat(collect(range(-4.5, -1.8; length=6)), collect(range(1.8, 4.8; length=7)))
        if a == 6
            # Defect atom: 4 localized mid-gap states near ef = 0.0!
            e_loc[5:8] .= [-0.12, -0.02, 0.04, 0.15]
        end
        Q_loc, _ = qr(randn(rng, na, na))
        H_dense[r, r] .= Matrix(Q_loc) * Diagonal(e_loc) * Matrix(Q_loc)'
        # Non-orthogonal intra-atom SPD overlap (kappa ~ 5)
        s_eigs = collect(range(0.55, 1.55; length=na))
        S_dense[r, r] .= Matrix(Q_loc) * Diagonal(s_eigs) * Matrix(Q_loc)'
        # Nearest-neighbor inter-atom hopping & overlap
        if a < n_atoms
            rn = (a * na + 1):((a + 1) * na)
            hop = 0.12 .* randn(rng, na, na)
            ov = 0.04 .* randn(rng, na, na)
            H_dense[r, rn] .= hop
            H_dense[rn, r] .= hop'
            S_dense[r, rn] .= ov
            S_dense[rn, r] .= ov'
        end
    end
    Hr = sparse(0.5 .* (H_dense .+ H_dense'))
    Sr = sparse(0.5 .* (S_dense .+ S_dense'))
    ef = 0.0
    nb = 4

    # Exact dense generalized eigenpairs
    F_ref = eigen(Hermitian(Matrix(Hr)), Hermitian(Matrix(Sr)))
    ord_ref = sortperm(abs.(Float64.(F_ref.values) .- ef))
    e_ref = sort(Float64.(F_ref.values[ord_ref[1:nb]]))

    # 1. Test ALL 6 lightweight O(nnz) preconditioners in Harmonic/Folded Block Davidson (real TRIM)
    for prec in (:none, :diag, :atom_block_jacobi, :block_tridiag, :ilu0, :complex_ilu0)
        e_mf, c_mf, info_mf = near_fermi_matrix_free(
            ComplexF64.(Hr), ComplexF64.(Sr), ef, nb;
            method=:harmonic_davidson, preconditioner=prec,
            atom_counts=atom_counts, tol=1e-8, max_iters=90,
        )
        println("  prec=", prec, " conv=", info_mf["converged"], " iters=", info_mf["iters"], " res=", info_mf["eig_residual"], " err=", maximum(abs.(e_mf .- e_ref)))
        @test info_mf["is_real"] == true
        @test info_mf["converged"] == true
        @test info_mf["eig_residual"] <= 1e-8
        @test info_mf["s_orth_err"] < 1e-10
        @test maximum(abs.(e_mf .- e_ref)) < 1e-8
        # Verify strict O(nnz) preconditioner memory (no full dense/LU fill-in!)
        @test info_mf["prec_bytes"] < 20 * sizeof(ComplexF64) * nnz(Hr)
    end

    # 1b. Test S^{-1}-weighted Harmonic Ritz extraction mode explicitly
    e_hr, c_hr, info_hr = near_fermi_matrix_free(
        ComplexF64.(Hr), ComplexF64.(Sr), ef, nb;
        method=:harmonic_davidson, extraction=:harmonic_s_inv,
        preconditioner=:atom_block_jacobi, atom_counts=atom_counts, tol=1e-8, max_iters=60,
    )
    @test info_hr["converged"] == true
    @test info_hr["eig_residual"] <= 1e-8
    @test maximum(abs.(e_hr .- e_ref)) < 1e-8

    # 2. Test Chebyshev-Filtered Folded-Spectrum Subspace Iteration (CheFSI)
    e_ch, c_ch, info_ch = near_fermi_matrix_free(
        ComplexF64.(Hr), ComplexF64.(Sr), ef, nb;
        method=:chebyshev_filter, atom_counts=atom_counts,
        cheb_degree=20, tol=1e-8, max_iters=25,
    )
    @test info_ch["converged"] == true
    @test info_ch["eig_residual"] <= 1e-8
    @test info_ch["s_orth_err"] < 1e-10
    @test maximum(abs.(e_ch .- e_ref)) < 1e-8

    # 3. Test Matrix-Free Rational-Contour FEAST with iterative GMRES (:atom_block_jacobi & :ilu0)
    for prec in (:atom_block_jacobi, :ilu0)
        e_fe, c_fe, info_fe = near_fermi_matrix_free(
            ComplexF64.(Hr), ComplexF64.(Sr), ef, nb;
            method=:feast_iterative, preconditioner=prec,
            atom_counts=atom_counts, radius=0.9, n_quad=4,
            tol=1e-8, gmres_tol=1e-6, gmres_restart=25, max_iters=10,
        )
        @test info_fe["converged"] == true
        @test info_fe["eig_residual"] <= 1e-8
        @test info_fe["s_orth_err"] < 1e-10
        @test maximum(abs.(e_fe .- e_ref)) < 1e-8
    end

    # 4. Test Complex Hermitian general-k matrix-free solving (both Davidson and FEAST)
    Hc_dense = ComplexF64.(H_dense)
    for a in 1:(n_atoms - 1)
        r = ((a - 1) * na + 1):(a * na)
        rn = (a * na + 1):((a + 1) * na)
        ph = cis(0.45)
        Hc_dense[r, rn] .*= ph
        Hc_dense[rn, r] .= Hc_dense[r, rn]'
    end
    Hc = sparse(0.5 .* (Hc_dense .+ Hc_dense'))
    Sc = SparseMatrixCSC{ComplexF64,Int}(Sr)
    Fc_ref = eigen(Hermitian(Matrix(Hc)), Hermitian(Matrix(Sc)))
    ordc = sortperm(abs.(Float64.(Fc_ref.values) .- ef))
    ec_ref = sort(Float64.(Fc_ref.values[ordc[1:nb]]))

    ec_hd, _, infoc_hd = near_fermi_matrix_free(
        Hc, Sc, ef, nb; method=:harmonic_davidson, preconditioner=:atom_block_jacobi,
        atom_counts=atom_counts, tol=1e-8, max_iters=60,
    )
    @test infoc_hd["is_real"] == false
    @test infoc_hd["converged"] == true
    @test infoc_hd["eig_residual"] <= 1e-8
    @test maximum(abs.(ec_hd .- ec_ref)) < 1e-8

    ec_fe, _, infoc_fe = near_fermi_matrix_free(
        Hc, Sc, ef, nb; method=:feast_iterative, preconditioner=:atom_block_jacobi,
        atom_counts=atom_counts, radius=0.9, n_quad=4, tol=1e-8, gmres_tol=1e-6, max_iters=10,
    )
    @test infoc_fe["converged"] == true
    @test infoc_fe["eig_residual"] <= 1e-8
    @test maximum(abs.(ec_fe .- ec_ref)) < 1e-8

    # 4b. Test Matrix-Free Shift-Invert Block Krylov-Schur via |A_atom|-Preconditioned MINRES (:minres_bks)
    e_mr, _, info_mr = near_fermi_matrix_free(
        ComplexF64.(Hr), ComplexF64.(Sr), ef, nb;
        method=:minres_bks, preconditioner=:abs_atom_block,
        atom_counts=atom_counts, tol=1e-8, minres_tol=1e-10, minres_max_iters=300,
    )
    @test info_mr["is_real"] == true
    @test info_mr["converged"] == true
    @test info_mr["eig_residual"] <= 1e-8
    @test info_mr["s_orth_err"] < 1e-10
    @test maximum(abs.(e_mr .- e_ref)) < 1e-9

    ec_mr, _, infoc_mr = near_fermi_matrix_free(
        Hc, Sc, ef, nb;
        method=:minres_bks, preconditioner=:abs_atom_block,
        atom_counts=atom_counts, tol=1e-8, minres_tol=1e-10, minres_max_iters=300,
    )
    @test infoc_mr["is_real"] == false
    @test infoc_mr["converged"] == true
    @test infoc_mr["eig_residual"] <= 1e-8
    @test maximum(abs.(ec_mr .- ec_ref)) < 1e-9

    # ------------------------------------------------------------------
    # 5. Issue 3: Smart Shift Offset rescues near-singular flat-band cluster
    #    sitting directly on ef (mimicking TBG11164 K-point 0.0018/0.111 meV!)
    # ------------------------------------------------------------------
    # Create complex Hermitian matrix with an ultra-tiny 4-fold flat-band cluster
    # directly at ef = 8.3063 eV (splittings 1.8e-6 eV and 1.11e-4 eV!)
    ef_tbg = 8.3063
    e_diag = vcat(
        collect(range(3.0, 8.15; length=70)),
        [ef_tbg - 5.55e-5, ef_tbg - 5.37e-5, ef_tbg + 5.55e-5, ef_tbg + 5.73e-5],
        collect(range(8.46, 13.5; length=70)),
    )
    # Apply local orthogonal mixing within 12-blocks so matrix is genuinely sparse non-diagonal
    n_tbg = length(e_diag)
    H_tbg_d = zeros(ComplexF64, n_tbg, n_tbg)
    for b in 1:12
        r = ((b - 1) * 12 + 1):(b * 12)
        Qb, _ = qr(randn(rng, ComplexF64, 12, 12))
        H_tbg_d[r, r] .= Matrix(Qb) * Diagonal(e_diag[r]) * Matrix(Qb)'
    end
    H_tbg = sparse(0.5 .* (H_tbg_d .+ H_tbg_d'))
    S_tbg = sparse(ComplexF64(1.0) * I, n_tbg, n_tbg)
    nb_tbg = 8
    F_tbg = eigen(Hermitian(Matrix(H_tbg)), Hermitian(Matrix(S_tbg)))
    ord_tbg = sortperm(abs.(Float64.(F_tbg.values) .- ef_tbg))
    e_tbg_ref = sort(Float64.(F_tbg.values[ord_tbg[1:nb_tbg]]))

    # With shift_offset=:auto and adaptive_tol=true, Smart Shift Offset detects the near-singular
    # FP32 probe at ef_tbg, offsets sigma_eff into the remote gap, and converges WITHOUT FP64 fallback!
    e_mp_tbg, c_mp_tbg, info_mp_tbg = near_fermi_mixed_precision(
        H_tbg, S_tbg, ef_tbg, nb_tbg;
        mode=:fp32_ir_gmres, shift_offset=:auto, adaptive_tol=true,
        eig_tol=1e-8, allow_fallback=true,
    )
    @test info_mp_tbg["fallback_triggered"] == false
    @test info_mp_tbg["eig_residual"] <= 1e-8
    @test info_mp_tbg["s_orth_err"] < 1e-10
    @test maximum(abs.(e_mp_tbg .- e_tbg_ref)) < 1e-10
    # Verify exact preservation of the 0.111 meV (1.11e-4 eV) splitting!
    ref_split_meV = (e_tbg_ref[5] - e_tbg_ref[3]) * 1000.0
    mp_split_meV = (e_mp_tbg[5] - e_mp_tbg[3]) * 1000.0
    @test abs(mp_split_meV - ref_split_meV) < 1e-7
end
