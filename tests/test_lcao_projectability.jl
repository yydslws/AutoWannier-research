using Test, LinearAlgebra, SparseArrays, Random

include(joinpath(@__DIR__, "..", "workflow", "lcao_projectability.jl"))
using .LCAOProjectability

struct DummyShell
    atom::Int
    species::String
    l::Int
    shell_in_atom::Int
    orbs::UnitRange{Int}
end

function _make_nonorth_problem(n_ao::Int, nb::Int; seed::Int=42, offdiag::Float64=0.12)
    rng = MersenneTwister(seed)
    I_idx = Int[]; J_idx = Int[]; V_val = ComplexF64[]
    for i in 1:n_ao
        push!(I_idx, i); push!(J_idx, i); push!(V_val, 1.0 + 0.0im)
        for d in 1:min(3, n_ao - i)
            v = (offdiag / d) * cis(0.3 * d + 0.1 * i)
            push!(I_idx, i); push!(J_idx, i + d); push!(V_val, v)
            push!(I_idx, i + d); push!(J_idx, i); push!(V_val, conj(v))
        end
    end
    S = sparse(I_idx, J_idx, V_val, n_ao, n_ao)
    S = SparseMatrixCSC{ComplexF64,Int}(0.5 .* (S .+ S'))
    A = randn(rng, ComplexF64, n_ao, n_ao)
    H = Hermitian(0.5 .* (A .+ A'))
    F = eigen(H, Hermitian(Matrix(S)))
    return Float64.(F.values[1:nb]), Matrix{ComplexF64}(F.vectors[:, 1:nb]), S
end

@testset "LCAOProjectability" begin
    @testset "Exact non-orthogonal projectability & Dense vs Sparse PCG agreement" begin
        n_ao = 60; nb = 16; counts = fill(4, 15)
        E1, C1, S1 = _make_nonorth_problem(n_ao, nb; seed=11)
        E2, C2, S2 = _make_nonorth_problem(n_ao, nb; seed=22)
        S_vec = [S1, S2]; C_vec = [C1, C2]
        SC = precompute_SC(S_vec, C_vec)

        A_ids = collect(1:24)
        res_dense = compute_projectability(SC, S_vec, A_ids; need_A=true, pcg_threshold=1024)
        res_chol = compute_projectability(SC, S_vec, A_ids; need_A=false, pcg_threshold=1024)
        res_pcg = compute_projectability(SC, S_vec, A_ids; need_A=false, counts=counts, pcg_threshold=0, cg_tol=1e-10)
        res_pcg_jac = compute_projectability(SC, S_vec, A_ids; need_A=false, counts=nothing, pcg_threshold=0, cg_tol=1e-10)

        for k in 1:2
            @test all(x -> -1e-12 <= x <= 1.0 + 1e-12, res_dense.p[k])
            @test maximum(abs.(res_dense.p[k] .- res_chol.p[k])) < 1e-12
            @test maximum(abs.(res_dense.p[k] .- res_pcg.p[k])) < 1e-8
            @test res_pcg.max_pcg_rel_res < 1e-4
            @test maximum(abs.(res_dense.p[k] .- res_pcg_jac.p[k])) < 1e-8
            @test_throws ArgumentError compute_projectability([SC[k]], [S_vec[k]], collect(1:n_ao); pcg_threshold=0, counts=counts)
            res_full = compute_projectability([SC[k]], [S_vec[k]], collect(1:n_ao); pcg_threshold=0, counts=counts, allow_full_basis=true)
            @test res_full.max_pcg_rel_res < 1e-4
            @test maximum(abs.(res_full.p[1] .- 1.0)) < 1e-7
        end
    end

    @testset "Pure subspace state gives p = 1 and orthogonal complement gives p = 0" begin
        S_A = Matrix{ComplexF64}(I, 8, 8) + 0.15 * diagm(1 => ones(7), -1 => ones(7))
        S_B = Matrix{ComplexF64}(I, 8, 8) + 0.12 * diagm(1 => ones(7), -1 => ones(7))
        S = sparse(cat(S_A, S_B; dims=(1, 2)))
        F_A = eigen(Hermitian(S_A)); F_B = eigen(Hermitian(S_B))
        C = zeros(ComplexF64, 16, 16)
        C[1:8, 1:8] .= F_A.vectors * Diagonal(1.0 ./ sqrt.(F_A.values))
        C[9:16, 9:16] .= F_B.vectors * Diagonal(1.0 ./ sqrt.(F_B.values))
        SC = precompute_SC([S], [C])
        res = compute_projectability(SC, [S], collect(1:8); need_A=true)
        @test maximum(abs.(res.p[1][1:8] .- 1.0)) < 1e-12
        @test maximum(abs.(res.p[1][9:16])) < 1e-12
    end

    @testset "Sparse shell ranking & localized defect IPR detection" begin
        n_atoms = 20; counts = fill(4, n_atoms); n_ao = 80
        shells = DummyShell[]
        for a in 1:n_atoms
            base = (a - 1) * 4 + 1
            push!(shells, DummyShell(a, "Si", 0, 1, base:base))
            push!(shells, DummyShell(a, "Si", 1, 2, (base + 1):(base + 3)))
        end
        S = sparse(Matrix{ComplexF64}(I, n_ao, n_ao))
        C_def = zeros(ComplexF64, n_ao, 4)
        for j in 1:2
            C_def[2:4, j] .= 1.0 / sqrt(6.0)
            C_def[6:8, j] .= (j == 1 ? 1.0 : -1.0) / sqrt(6.0)
        end
        C_def[1, 3] = 1.0; C_def[9, 4] = 1.0
        E = [[-1.0, -0.5, 0.0, 1.0]]
        info_loc = select_target_chemical_shells(shells, counts, E, [C_def], [S], [[1, 2]])
        @test info_loc.is_localized == true
        @test info_loc.ipr_fraction < 0.15
        @test issubset(Set([2, 3, 4, 6, 7, 8]), Set(info_loc.active_ids))
        @test length(info_loc.active_ids) < n_ao

        C_deloc = zeros(ComplexF64, n_ao, 4)
        for a in 1:n_atoms
            base = (a - 1) * 4 + 1
            C_deloc[base + 1, 1] = 1.0 / sqrt(n_atoms)
            C_deloc[base + 2, 2] = 1.0 / sqrt(n_atoms)
        end
        C_deloc[1, 3] = 1.0; C_deloc[5, 4] = 1.0
        info_deloc = select_target_chemical_shells(shells, counts, E, [C_deloc], [S], [[1, 2]])
        @test info_deloc.is_localized == false
        @test info_deloc.ipr_fraction > 0.8
        @test length(info_deloc.active_ids) == 60
        @test length(info_deloc.active_ids) < n_ao
    end

    @testset "Unified (pmax, pmin) classification never force-freezes low-p states" begin
        p_all = [[0.98, 0.50, 0.002, 0.70, 0.40, 0.001, 0.30, 0.20]]
        E_all = [[-0.2, 0.0, 0.1, -0.8, 0.6, 1.5, -1.2, 1.0]]
        cls = classify_states_by_projectability(p_all, E_all, 4; pmax=0.95, pmin=0.01, win=(-0.3, 0.3))
        @test cls.frozen[1] == [1]
        @test 2 in cls.disentangled[1]
        @test 2 in cls.soft_targets[1]
        @test 3 in cls.excluded[1]
        @test cls.low_p_in_window == 1

        cls2 = classify_states_by_projectability(p_all, E_all, 4; pmax=0.45, pmin=0.01, win=(-0.3, 0.3))
        @test cls2.frozen[1] == [1, 2]
        @test !(3 in cls2.frozen[1])
    end

    @testset "Initial subspace builders (exact_shell_pdwf & pw_scdm) + metal shell ladder" begin
        n_ao = 24; nb = 14; nw_exact = 8; nw_comp = 4
        E1, C1, S1 = _make_nonorth_problem(n_ao, nb; seed=101)
        E2, C2, S2 = _make_nonorth_problem(n_ao, nb; seed=102)
        S_vec = [S1, S2]; C_vec = [C1, C2]; E_vec = [E1, E2]
        SC = precompute_SC(S_vec, C_vec)

        A_ex = collect(1:nw_exact)
        proj_ex = compute_projectability(SC, S_vec, A_ex; need_A=true)
        cls_ex = classify_states_by_projectability(proj_ex.p, E_vec, nw_exact; pmax=0.90, pmin=0.01)
        init_ex = build_projectability_initial_subspace(E_vec, C_vec, S_vec, SC, A_ex, proj_ex.p, cls_ex, nw_exact; A_proj=proj_ex.A)
        @test init_ex.mode == "exact_shell_pdwf"
        for k in 1:2
            @test size(init_ex.U[k]) == (nb, nw_exact)
            @test norm(init_ex.U[k]' * init_ex.U[k] - I) < 1e-11
        end

        A_big = collect(1:16)
        proj_big = compute_projectability(SC, S_vec, A_big; need_A=false)
        win = (minimum(E1[4:6]) - 0.01, maximum(E1[4:6]) + 0.01)
        cls_c = classify_states_by_projectability(proj_big.p, E_vec, nw_comp; pmax=0.95, pmin=0.01, win=win)
        init_c = build_projectability_initial_subspace(E_vec, C_vec, S_vec, SC, A_big, proj_big.p, cls_c, nw_comp; win=win)
        @test init_c.mode == "pw_scdm"
        for k in 1:2
            @test size(init_c.U[k]) == (nb, nw_comp)
            @test norm(init_c.U[k]' * init_c.U[k] - I) < 1e-11
        end

        # SVD effective rank + minimum complete chemical shell (min p >= 1 - delta) ladder
        # Build a clean 20-AO block-diagonal system where target states live purely in orbitals 1:8
        S_blk = spdiagm(0 => ones(ComplexF64, 20))
        C_blk1 = zeros(ComplexF64, 20, 10); C_blk2 = zeros(ComplexF64, 20, 10)
        for j in 1:8; C_blk1[j, j] = 1.0; C_blk2[j, j] = 1.0; end
        C_blk1[9, 9] = 1.0; C_blk1[10, 10] = 1.0; C_blk2[9, 9] = 1.0; C_blk2[10, 10] = 1.0
        SC_blk = precompute_SC([S_blk, S_blk], [C_blk1, C_blk2])
        sh_info = (; A_ids=collect(1:8), shell_ladder=[collect(1:4), collect(1:8), collect(1:14)])
        lad = recommend_shell_nw_ladder(sh_info, 4, 10, 4; is_metal=true,
                                        SC=SC_blk, S=[S_blk, S_blk], target_ids=[collect(1:6), collect(1:6)],
                                        counts=[5, 5, 5, 5], proj_delta=0.05)
        @test lad.svd_rank == 6
        @test lad.target_nw == 8
        @test lad.min_shell_p >= 0.95
        @test 8 in lad.tiers
        @test lad.needs_nb_expand == false
    end
end
