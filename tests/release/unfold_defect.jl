using Test, LinearAlgebra, SparseArrays, Statistics

const _UD_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
if !isdefined(Main, :PrimitiveUnfold)
    include(joinpath(_UD_ROOT, "workflow", "primitive_unfold.jl"))
end
if !isdefined(Main, :DefectExtract)
    include(joinpath(_UD_ROOT, "workflow", "defect_extract.jl"))
end
using .PrimitiveUnfold
using .DefectExtract

# ---------------------------------------------------------------------------
# Synthetic non-orthogonal model builders (1D diatomic & 2D gapped hexagonal)
# ---------------------------------------------------------------------------

"""Build a pristine supercell by exact tiling of a primitive `(meta_pc, H_pc, S_pc)` via integer matrix `M`."""
function _tile_supercell(
    meta_pc::StructureMeta,
    H_pc::Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}},
    S_pc::Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}},
    M::Matrix{Int},
)
    n_cells = abs(round(Int, det(Float64.(M))))
    A_pc = meta_pc.lattice
    A_sc = A_pc * Float64.(M)
    M_inv = inv(Float64.(M))

    # Enumerate N_cells distinct primitive cell lattice vectors L_c in Z^3 / M Z^3
    bounds = [sum(abs, M[d, :]) for d in 1:3]
    cell_Ls = Vector{Vector{Int}}()
    for l1 in 0:bounds[1], l2 in 0:bounds[2], l3 in 0:bounds[3]
        L = [l1, l2, l3]
        f_sc = mod.(M_inv * Float64.(L), 1.0)
        for d in 1:3
            (abs(f_sc[d]) < 1e-12 || abs(f_sc[d] - 1.0) < 1e-12) && (f_sc[d] = 0.0)
        end
        if !any(L0 -> maximum(abs.(mod.(M_inv * Float64.(L .- L0) .+ 0.5, 1.0) .- 0.5)) < 1e-9, cell_Ls)
            push!(cell_Ls, L)
            length(cell_Ls) == n_cells && break
        end
    end
    @assert length(cell_Ls) == n_cells

    n_pc = length(meta_pc.elements)
    els_sc = String[]
    cnt_sc = Int[]
    orbl_sc = Vector{Int}[]
    pos_sc = Matrix{Float64}(undef, 3, n_pc * n_cells)
    # Map (p, coset_index) -> supercell atom index
    cell_key(L) = begin
        f = mod.(M_inv * Float64.(L), 1.0)
        (round(Int, f[1] * 1e6) % 10^6, round(Int, f[2] * 1e6) % 10^6, round(Int, f[3] * 1e6) % 10^6)
    end
    key_to_c = Dict(cell_key(L) => c for (c, L) in enumerate(cell_Ls))

    idx = 0
    atom_of = Dict{Tuple{Int,Int},Int}()
    L_of_sc = Matrix{Int}(undef, 3, n_pc * n_cells)
    for (c, L) in enumerate(cell_Ls), p in 1:n_pc
        idx += 1
        push!(els_sc, meta_pc.elements[p])
        push!(cnt_sc, meta_pc.counts[p])
        push!(orbl_sc, copy(meta_pc.orbital_l[p]))
        pos_sc[:, idx] .= meta_pc.positions[:, p] .+ A_pc * Float64.(L)
        atom_of[(p, c)] = idx
        L_of_sc[:, idx] .= L
    end

    starts_pc = cumsum(vcat(0, meta_pc.counts))
    starts_sc = cumsum(vcat(0, cnt_sc))
    n_ao_sc = last(starts_sc)

    function tile_op(O_pc)
        acc = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
        for (r_pc, mat) in O_pc
            M_dense = Matrix{ComplexF64}(mat)
            for p in 1:n_pc, q in 1:n_pc
                blk = M_dense[(starts_pc[p]+1):starts_pc[p+1], (starts_pc[q]+1):starts_pc[q+1]]
                all(iszero, blk) && continue
                for (cI, LI) in enumerate(cell_Ls)
                    target_L = LI .+ r_pc
                    cJ = key_to_c[cell_key(target_L)]
                    LJ = cell_Ls[cJ]
                    # M * R_sc = target_L - LJ
                    r_sc_f = M_inv * Float64.(target_L .- LJ)
                    r_sc = (round(Int, r_sc_f[1]), round(Int, r_sc_f[2]), round(Int, r_sc_f[3]))
                    @assert maximum(abs.(r_sc_f .- collect(r_sc))) < 1e-9
                    i_sc = atom_of[(p, cI)]
                    j_sc = atom_of[(q, cJ)]
                    dest = get!(acc, r_sc) do
                        zeros(ComplexF64, n_ao_sc, n_ao_sc)
                    end
                    dest[(starts_sc[i_sc]+1):starts_sc[i_sc+1], (starts_sc[j_sc]+1):starts_sc[j_sc+1]] .+= blk
                end
            end
        end
        return Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            collect(r) => dropzeros!(sparse(m)) for (r, m) in acc
        )
    end

    meta_sc = StructureMeta(
        A_sc, els_sc, pos_sc, cnt_sc;
        orbital_l=orbl_sc, spinful=meta_pc.spinful,
        orthogonal_basis=meta_pc.orthogonal_basis,
        fermi_energy_eV=meta_pc.fermi_energy_eV,
        occupation=isnothing(meta_pc.occupation) ? nothing : meta_pc.occupation * n_cells,
    )
    return meta_sc, tile_op(H_pc), tile_op(S_pc)
end

"""Build a 1D non-orthogonal diatomic chain primitive cell (atom A: 2 orbitals [s,p], atom B: 1 orbital [s])."""
function _make_1d_nonorth_primitive()
    A_pc = [3.0 0.0 0.0; 0.0 10.0 0.0; 0.0 0.0 10.0]
    els = ["A", "B"]
    pos = [0.0 1.4; 0.0 0.0; 0.0 0.0]
    cnt = [2, 1]
    orbl = [[0, 1], [0]]
    meta_pc = StructureMeta(A_pc, els, pos, cnt; orbital_l=orbl, fermi_energy_eV=0.0)

    # 3x3 Hermitian non-orthogonal H(R), S(R) with complex Peierls phase to test general ComplexF64
    H0 = ComplexF64[
        -1.2   0.15  -0.9+0.2im;
         0.15  0.8   -0.6-0.1im;
        -0.9-0.2im -0.6+0.1im 1.1
    ]
    Hp1 = ComplexF64[
        -0.15  0.05  0.0;
        -0.05  0.10  0.0;
        -0.7+0.15im -0.45  -0.12
    ]
    Hm1 = Matrix(Hp1')

    S0 = ComplexF64[
        1.0  0.0  0.20;
        0.0  1.0  0.12;
        0.20 0.12 1.0
    ]
    Sp1 = ComplexF64[
        0.04 0.0  0.0;
        0.0  0.03 0.0;
        0.15 0.08 0.03
    ]
    Sm1 = Matrix(Sp1')

    H_pc = Dict([0,0,0] => sparse(H0), [1,0,0] => sparse(Hp1), [-1,0,0] => sparse(Hm1))
    S_pc = Dict([0,0,0] => sparse(S0), [1,0,0] => sparse(Sp1), [-1,0,0] => sparse(Sm1))
    return meta_pc, H_pc, S_pc
end

"""Build a 2D non-orthogonal gapped hexagonal (hBN-like) primitive cell: A (1 orb, -2.5 eV) and B (1 orb, +2.5 eV)."""
function _make_2d_hex_gapped_primitive(; a::Float64=2.5, delta::Float64=2.5, t::Float64=-1.1, s_nn::Float64=0.14)
    A_pc = [
        a           -0.5*a        0.0;
        0.0         sqrt(3)/2*a   0.0;
        0.0          0.0         15.0
    ]
    els = ["B", "N"]
    f_pos = [1/3 2/3; 2/3 1/3; 0.5 0.5]
    pos = A_pc * f_pos
    cnt = [1, 1]
    orbl = [[1], [1]]
    meta_pc = StructureMeta(A_pc, els, pos, cnt; orbital_l=orbl, fermi_energy_eV=0.0)

    # Nearest neighbors of B (1/3, 2/3) are N at R=(0,0,0), R=(-1,0,0), R=(0,1,0)
    H0 = ComplexF64[delta t; t -delta]
    H_m10 = ComplexF64[0.0 t; 0.0 0.0]
    H_p10 = Matrix(H_m10')
    H_0p1 = ComplexF64[0.0 t; 0.0 0.0]
    H_0m1 = Matrix(H_0p1')

    S0 = ComplexF64[1.0 s_nn; s_nn 1.0]
    S_m10 = ComplexF64[0.0 s_nn; 0.0 0.0]
    S_p10 = Matrix(S_m10')
    S_0p1 = ComplexF64[0.0 s_nn; 0.0 0.0]
    S_0m1 = Matrix(S_0p1')

    H_pc = Dict(
        [0,0,0] => sparse(H0),
        [-1,0,0] => sparse(H_m10), [1,0,0] => sparse(H_p10),
        [0,1,0] => sparse(H_0p1),  [0,-1,0] => sparse(H_0m1),
    )
    S_pc = Dict(
        [0,0,0] => sparse(S0),
        [-1,0,0] => sparse(S_m10), [1,0,0] => sparse(S_p10),
        [0,1,0] => sparse(S_0p1),  [0,-1,0] => sparse(S_0m1),
    )
    return meta_pc, H_pc, S_pc
end

"""Remove atom `rm_idx` (and its AOs) from `(meta, H_R, S_R)` to create a true vacancy supercell."""
function _remove_atom_vacancy(meta::StructureMeta, H_R, S_R, rm_idx::Int; nn_onsite_shift::Float64=0.0, nn_cutoff::Float64=2.0)
    nat = length(meta.elements)
    keep_atoms = [i for i in 1:nat if i != rm_idx]
    starts = cumsum(vcat(0, meta.counts))
    keep_aos = Int[]
    for i in keep_atoms
        append!(keep_aos, (starts[i]+1):starts[i+1])
    end

    # Find nearest neighbors of the removed atom before deleting
    r_vac = meta.positions[:, rm_idx]
    nn_new_idx = Int[]
    for (new_i, old_i) in enumerate(keep_atoms)
        if min_image_distance(meta.lattice, @view(meta.positions[:, old_i]), r_vac) <= nn_cutoff
            push!(nn_new_idx, new_i)
        end
    end

    new_counts = meta.counts[keep_atoms]
    new_starts = cumsum(vcat(0, new_counts))
    H_vac = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
        r => dropzeros!(mat[keep_aos, keep_aos]) for (r, mat) in H_R
    )
    S_vac = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
        r => dropzeros!(mat[keep_aos, keep_aos]) for (r, mat) in S_R
    )
    if nn_onsite_shift != 0.0
        H0 = Matrix{ComplexF64}(H_vac[[0,0,0]])
        for ni in nn_new_idx
            for a in (new_starts[ni]+1):new_starts[ni+1]
                H0[a, a] += nn_onsite_shift
            end
        end
        H_vac[[0,0,0]] = dropzeros!(sparse(H0))
    end
    meta_vac = StructureMeta(
        meta.lattice, meta.elements[keep_atoms], meta.positions[:, keep_atoms], new_counts;
        orbital_l=meta.orbital_l[keep_atoms], spinful=meta.spinful,
        orthogonal_basis=meta.orthogonal_basis, fermi_energy_eV=meta.fermi_energy_eV,
    )
    return meta_vac, H_vac, S_vac, r_vac
end

# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

@testset "Lever 5: Exact Primitive Unfolding & Isolated Mid-Gap Defect Extraction" begin

    @testset "1. Pristine 1D non-orthogonal supercell: exact collapse & Ku sum rules" begin
        meta_pc, H_pc, S_pc = _make_1d_nonorth_primitive()
        M = [4 0 0; 0 1 0; 0 0 1]
        meta_sc, H_sc, S_sc = _tile_supercell(meta_pc, H_pc, S_pc, M)

        rep = analyze_translational_symmetry(meta_sc, H_sc, S_sc; tol_H=1e-12, tol_S=1e-12)
        @test rep.is_pristine
        @test rep.status == :pristine_supercell
        @test rep.n_cells == 4
        @test rep.M == M
        @test rep.n_ao_pc == 3
        @test rep.max_pos_err_A <= 1e-12
        @test rep.max_H_err_eV <= 1e-13
        @test rep.max_S_err <= 1e-13

        pm = collapse_to_primitive(meta_sc, H_sc, S_sc; tol_H=1e-12, tol_S=1e-12)
        Gs = folded_G_vectors(pm.M)
        @test length(Gs) == 4

        # Check exact machine-precision band parity & exact Ku unfolding sum rules
        for kp in ([0.0, 0.0, 0.0], [0.13, 0.0, 0.0], [0.37, 0.0, 0.0], [0.5, 0.0, 0.0])
            k_sc = fold_kpoint(pm.M, kp)
            Hsc_k = assemble_bloch(H_sc, k_sc; dense=true)
            Ssc_k = assemble_bloch(S_sc, k_sc; dense=true)
            F_sc = eigen(Hermitian(Hsc_k), Hermitian(Ssc_k))
            E_sc = Vector{Float64}(F_sc.values)
            C_sc = Matrix{ComplexF64}(F_sc.vectors)

            # Collect all 4 folded primitive spectra at kp + G_r
            E_pc_all = Float64[]
            W_sum_over_G = zeros(Float64, length(E_sc))
            for g in Gs
                kg = kp .+ g
                Hpc_k = assemble_bloch(pm.H_pc, kg; dense=true)
                Spc_k = assemble_bloch(pm.S_pc, kg; dense=true)
                E_pc = Vector{Float64}(eigvals(Hermitian(Hpc_k), Hermitian(Spc_k)))
                append!(E_pc_all, E_pc)

                W_proj = unfold_spectral_weights(C_sc, Ssc_k, pm, kg; method=:projector)
                W_ku   = unfold_spectral_weights(C_sc, Ssc_k, pm, kg; method=:ku_trace)

                # Non-negativity, <= 1, projector == ku_trace on pristine supercell
                @test minimum(W_proj) >= -1e-12
                @test maximum(W_proj) <= 1.0 + 1e-12
                @test maximum(abs.(W_proj .- W_ku)) <= 1e-12

                # Exact Ku sum rule: sum_n W_n(k_p) == n_ao_pc
                @test isapprox(sum(W_proj), 3.0; atol=1e-12)

                # Bands with unit weight match primitive eigenvalues at kg to machine precision!
                unfolded_idx = findall(w -> w > 0.999, W_proj)
                @test length(unfolded_idx) == 3
                @test maximum(abs.(sort(E_sc[unfolded_idx]) .- sort(E_pc))) <= 1e-12

                W_sum_over_G .+= W_proj
            end
            # Complete folded band spectrum matches supercell spectrum to <= 1e-12 eV!
            @test maximum(abs.(sort(E_pc_all) .- sort(E_sc))) <= 1e-12
            # Every supercell state has total unfolded weight 1 across folded G vectors!
            @test maximum(abs.(W_sum_over_G .- 1.0)) <= 1e-12
        end
    end

    @testset "2. Pristine 2D oblique & non-diagonal rotated supercells: exact HNF collapse" begin
        meta_pc, H_pc, S_pc = _make_2d_hex_gapped_primitive()

        # (a) 3x3x1 diagonal supercell
        M_diag = [3 0 0; 0 3 0; 0 0 1]
        meta_33, H_33, S_33 = _tile_supercell(meta_pc, H_pc, S_pc, M_diag)
        pm33 = collapse_to_primitive(meta_33, H_33, S_33; tol_H=1e-12, tol_S=1e-12)
        @test pm33.n_cells == 9
        @test pm33.report.n_ao_pc == 2
        @test pm33.report.max_H_err_eV <= 1e-13
        @test pm33.report.max_S_err <= 1e-13

        kp = [1/3, 1/3, 0.0]
        k_sc = fold_kpoint(pm33.M, kp)
        F_sc = eigen(Hermitian(assemble_bloch(H_33, k_sc; dense=true)),
                     Hermitian(assemble_bloch(S_33, k_sc; dense=true)))
        E_pc_all = vcat([eigvals(Hermitian(assemble_bloch(pm33.H_pc, kp .+ g; dense=true)),
                                 Hermitian(assemble_bloch(pm33.S_pc, kp .+ g; dense=true)))
                         for g in folded_G_vectors(pm33.M)]...)
        @test maximum(abs.(sort(E_pc_all) .- sort(F_sc.values))) <= 1e-12

        # (b) Non-diagonal sqrt(3) x sqrt(3) supercell M = [2 1 0; -1 1 0; 0 0 1] (det = 3)
        M_rot = [2 1 0; -1 1 0; 0 0 1]
        meta_rot, H_rot, S_rot = _tile_supercell(meta_pc, H_pc, S_pc, M_rot)
        pm_rot = collapse_to_primitive(meta_rot, H_rot, S_rot; tol_H=1e-12, tol_S=1e-12)
        @test pm_rot.n_cells == 3
        @test pm_rot.report.n_ao_pc == 2
        kp2 = [0.21, 0.37, 0.0]
        k_sc2 = fold_kpoint(pm_rot.M, kp2)
        F_sc2 = eigen(Hermitian(assemble_bloch(H_rot, k_sc2; dense=true)),
                      Hermitian(assemble_bloch(S_rot, k_sc2; dense=true)))
        E_pc_all2 = vcat([eigvals(Hermitian(assemble_bloch(pm_rot.H_pc, kp2 .+ g; dense=true)),
                                  Hermitian(assemble_bloch(pm_rot.S_pc, kp2 .+ g; dense=true)))
                          for g in folded_G_vectors(pm_rot.M)]...)
        @test maximum(abs.(sort(E_pc_all2) .- sort(F_sc2.values))) <= 1e-12
        W2 = unfold_spectral_weights(Matrix{ComplexF64}(F_sc2.vectors),
                                     assemble_bloch(S_rot, k_sc2; dense=true), pm_rot, kp2)
        @test isapprox(sum(W2), 2.0; atol=1e-12)
    end

    @testset "3. Strict refusal on symmetry-broken defect, strain, overlap, and vacancy supercells" begin
        meta_pc, H_pc, S_pc = _make_2d_hex_gapped_primitive()
        meta_sc, H_sc, S_sc = _tile_supercell(meta_pc, H_pc, S_pc, [3 0 0; 0 3 0; 0 0 1])

        # (a) 1-site onsite Hamiltonian perturbation
        H_pert = deepcopy(H_sc)
        H0_p = Matrix{ComplexF64}(H_pert[[0,0,0]])
        H0_p[1, 1] += 0.5
        H_pert[[0,0,0]] = sparse(H0_p)
        rep_h = analyze_translational_symmetry(meta_sc, H_pert, S_sc)
        @test !rep_h.is_pristine
        @test rep_h.status == :translational_symmetry_broken
        @test isapprox(rep_h.max_H_err_eV, 0.5; atol=1e-12)
        @test isnothing(rep_h.H_pc)
        @test_throws ArgumentError collapse_to_primitive(meta_sc, H_pert, S_sc)

        # (b) 1-bond overlap perturbation
        S_pert = deepcopy(S_sc)
        S0_p = Matrix{ComplexF64}(S_pert[[0,0,0]])
        S0_p[1, 2] += 0.05
        S0_p[2, 1] += 0.05
        S_pert[[0,0,0]] = sparse(S0_p)
        rep_s = analyze_translational_symmetry(meta_sc, H_sc, S_pert)
        @test !rep_s.is_pristine
        @test rep_s.status == :translational_symmetry_broken
        @test isapprox(rep_s.max_S_err, 0.05; atol=1e-12)
        @test_throws ArgumentError collapse_to_primitive(meta_sc, H_sc, S_pert)

        # (c) Atomic strain / single-atom displacement (0.01 A)
        pos_strain = copy(meta_sc.positions)
        pos_strain[1, 1] += 0.01
        meta_strain = StructureMeta(meta_sc.lattice, meta_sc.elements, pos_strain, meta_sc.counts)
        rep_str = analyze_translational_symmetry(meta_strain, H_sc, S_sc; tol_pos=1e-4)
        @test !rep_str.is_pristine
        @test rep_str.status == :translational_symmetry_broken
        @test_throws ArgumentError collapse_to_primitive(meta_strain, H_sc, S_sc; tol_pos=1e-4)

        # (d) Vacancy supercell
        meta_vac, H_vac, S_vac, _ = _remove_atom_vacancy(meta_sc, H_sc, S_sc, 1)
        rep_vac = analyze_translational_symmetry(meta_vac, H_vac, S_vac)
        @test !rep_vac.is_pristine
        @test rep_vac.status == :translational_symmetry_broken
        @test_throws ArgumentError collapse_to_primitive(meta_vac, H_vac, S_vac)
    end

    @testset "4. Defect extraction, IPR, minimal defect TB model, exact AO parity & host-BZ unfolding" begin
        # 5x5x1 gapped 2D hexagonal supercell (50 atoms, host gap ~ 4.4 eV around E_F = 0)
        meta_pc, H_pc, S_pc = _make_2d_hex_gapped_primitive(; delta=2.5, t=-1.0, s_nn=0.12)
        meta_55, H_55, S_55 = _tile_supercell(meta_pc, H_pc, S_pc, [5 0 0; 0 5 0; 0 0 1])

        # (a) 1-site onsite defect pulling an isolated mid-gap level near E=0
        H_imp = deepcopy(H_55)
        H0_imp = Matrix{ComplexF64}(H_imp[[0,0,0]])
        H0_imp[1, 1] -= 2.6   # atom 1 (B, +2.5 eV) pulled down to -0.1 eV (mid-gap!)
        H_imp[[0,0,0]] = sparse(H0_imp)

        @test_throws ArgumentError collapse_to_primitive(meta_55, H_imp, S_55)
        audit_imp = detect_defect_and_host_sublattice(meta_55, H_imp, S_55)
        @test !audit_imp.is_pristine
        @test audit_imp.has_host_lattice
        @test audit_imp.defect_type == :hamiltonian_perturbation
        @test audit_imp.n_cells == 25
        @test isapprox(audit_imp.max_delta_H_eV, 2.6; atol=1e-12)
        @test audit_imp.defect_sites[1].atom_index == 1

        man_imp = extract_defect_manifold(meta_55, H_imp, S_55, audit_imp; ef=0.0, n_probe=16, dense=true)
        @test length(man_imp.defect_probe_positions) == 1
        dloc = man_imp.probe_localizations[man_imp.defect_probe_positions[1]]
        @test dloc.loc_ratio > 10.0
        @test dloc.core_weight_6A > 0.85
        @test dloc.top_atoms[1][1] == 1
        @test isfinite(dloc.decay_length_xi_A) && dloc.decay_length_xi_A > 0.0
        @test man_imp.host_gap_eV > 3.0

        tb_imp = build_defect_tb_model(meta_55, H_imp, S_55, audit_imp, man_imp; kmesh=[3, 3, 1], dense=true)
        @test tb_imp.num_wann == 1
        @test tb_imp.sigma_min_gauge > 0.99
        kpath_sc, kdist_sc = make_kpath([[0.0,0.0,0.0], [0.5,0.0,0.0], [1/3,1/3,0.0], [0.0,0.0,0.0]], meta_55.B; n_per_seg=4)
        ov_imp = verify_defect_tb_overlay(meta_55, H_imp, S_55, man_imp, tb_imp, kpath_sc, kdist_sc; dense=true)
        @test ov_imp.rms_meV < 0.05
        @test ov_imp.max_meV < 0.1

        # (b) Vacancy defect in 5x5x1 supercell (remove B atom 1, shift its 3 N neighbors by +2.3 eV -> mid-gap states!)
        meta_vac, H_vac, S_vac, r_vac_true = _remove_atom_vacancy(meta_55, H_55, S_55, 1; nn_onsite_shift=2.3, nn_cutoff=1.8)
        @test_throws ArgumentError collapse_to_primitive(meta_vac, H_vac, S_vac)

        audit_vac = detect_defect_and_host_sublattice(meta_vac, H_vac, S_vac)
        @test !audit_vac.is_pristine
        @test audit_vac.has_host_lattice
        @test audit_vac.defect_type == :vacancy
        @test audit_vac.n_cells == 25
        @test length(audit_vac.defect_sites) == 1
        @test audit_vac.defect_sites[1].kind == :vacancy
        @test audit_vac.defect_sites[1].species == "B"
        @test min_image_distance(meta_vac.lattice, audit_vac.defect_center_cart, r_vac_true) < 1e-10
        @test audit_vac.max_delta_H_present_eV >= 2.29
        @test audit_vac.max_delta_H_missing_eV >= 2.49

        man_vac = extract_defect_manifold(meta_vac, H_vac, S_vac, audit_vac; ef=0.0, n_probe=18, dense=true)
        @test 1 <= length(man_vac.defect_probe_positions) <= 4
        for idx in man_vac.defect_probe_positions
            l = man_vac.probe_localizations[idx]
            @test l.loc_ratio > 4.0
            @test l.core_weight_6A > 0.70
        end

        tb_vac = build_defect_tb_model(meta_vac, H_vac, S_vac, audit_vac, man_vac; kmesh=[3, 3, 1], dense=true)
        @test tb_vac.num_wann == length(man_vac.defect_probe_positions)
        @test tb_vac.sigma_min_gauge > 0.95
        ov_vac = verify_defect_tb_overlay(meta_vac, H_vac, S_vac, man_vac, tb_vac, kpath_sc, kdist_sc; dense=true)
        @test ov_vac.rms_meV < 0.2
        @test ov_vac.max_meV < 0.5

        # Write & check wannier90_hr.dat export
        hr_tmp = tempname() * "_hr.dat"
        write_defect_hr(hr_tmp, tb_vac)
        @test isfile(hr_tmp) && filesize(hr_tmp) > 100
        rm(hr_tmp; force=true)

        # Host-BZ unfolding on vacancy supercell: exact full-band sum rule & flat defect vs sharp host weight
        kpath_p, kdist_p = make_kpath([[0.0,0.0,0.0], [0.5,0.0,0.0], [1/3,1/3,0.0], [0.0,0.0,0.0]], audit_vac.B_pc; n_per_seg=4)
        e_def_bounds = (minimum(man_vac.defect_energies_gamma_eV) - 0.1, maximum(man_vac.defect_energies_gamma_eV) + 0.1)
        unf = compute_defect_unfolded_spectrum(
            meta_vac, H_vac, S_vac, audit_vac, kpath_p, kdist_p;
            ef=0.0, n_bands=sum(meta_vac.counts), eta_eV=0.05,
            defect_energy_bounds=e_def_bounds, dense=true,
        )
        # Sum over ALL 49 bands equals exact host primitive AO count (2.0) at every k_p!
        for w_k in unf.weights
            @test minimum(w_k) >= -1e-11
            @test maximum(w_k) <= 1.0 + 1e-11
            @test isapprox(sum(w_k), 2.0; atol=1e-11)
        end
        @test unf.mean_defect_weight < 0.25   # localized defect state spreads weight across BZ (~1/N_cells)
        @test unf.max_host_weight > 0.85      # delocalized host Bloch band retains sharp peak ~1
    end
end
