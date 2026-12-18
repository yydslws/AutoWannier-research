using Test, LinearAlgebra, SparseArrays, JSON, Random

include(joinpath(@__DIR__, "..", "workflow", "inertia.jl"))
include(joinpath(@__DIR__, "..", "workflow", "atomic_valence.jl"))
include(joinpath(@__DIR__, "..", "workflow", "fermi_level.jl"))
using .AtomicValence, .FermiLevel

function _diag_atom_block(l_list::Vector{Int}, evals_by_l::Dict{Int,Vector{Float64}})
    n = sum(2 * l + 1 for l in l_list)
    H = zeros(ComplexF64, n, n)
    S = Matrix{ComplexF64}(I, n, n)
    # Place exact diagonal onsite eigenvalues per (l, m) shell
    curs = Dict(0 => 1, 1 => 1, 2 => 1, 3 => 1)
    pos = 1
    for l in l_list
        d = 2 * l + 1
        ev_l = evals_by_l[l]
        c0 = curs[l]
        for j in 0:(d - 1)
            H[pos + j, pos + j] = ev_l[c0 + j]
        end
        curs[l] = c0 + d
        pos += d
    end
    return H, S
end

@testset "AtomicValence semicore detection & placeholder Ef" begin
    # 1. C / Si: Z < 11 or 3p core not included => outer valence = 4
    Hc, Sc = _diag_atom_block([0, 0, 1, 1, 2], Dict(
        0 => [-5.9, 15.2],
        1 => [-1.2, -1.2, 6.1, 15.5, 15.5, 21.8],
        2 => fill(30.0, 5),
    ))
    rc = detect_atom_semicore_electrons("C", [0, 0, 1, 1, 2], Hc, Sc)
    @test rc.z_val == 4.0

    # Non-orthogonal basis invariance check on Si (within-l non-orthogonality)
    Hsi, Ssi = _diag_atom_block([0, 0, 1, 1, 2], Dict(
        0 => [-1.6, 12.3],
        1 => [3.3, 3.3, 3.3, 14.8, 14.8, 14.8],
        2 => [16.2, 16.2, 16.2, 17.3, 17.3],
    ))
    B_blk = cat(
        [1.0 0.25; 0.15 1.1],
        Matrix{Float64}(I, 6, 6) + 0.05 * ones(6, 6),
        Matrix{Float64}(I, 5, 5);
        dims=(1, 2),
    )
    rc_nonorth = detect_atom_semicore_electrons("Si", [0, 0, 1, 1, 2], Hermitian(B_blk' * Hsi * B_blk), Hermitian(B_blk' * Ssi * B_blk))
    @test rc_nonorth.z_val == 4.0

    # 2. Mo: 4s (-53 eV) + 4p (-27.3 eV) semicore + 4d/5s valence => 14
    Hmo, Smo = _diag_atom_block([0, 0, 0, 1, 1, 2, 2], Dict(
        0 => [-53.1, -2.4, 15.4],
        1 => [-27.4, -27.4, -27.3, 6.3, 6.3, 6.7],
        2 => [-2.0, -2.0, 2.8, 2.8, 3.9, 8.0, 8.0, 9.7, 10.0, 10.0],
    ))
    rmo = detect_atom_semicore_electrons("Mo", [0, 0, 0, 1, 1, 2, 2], Hmo, Smo)
    @test rmo.z_val == 14.0
    @test rmo.n_semi_s == 1 && rmo.n_semi_p == 1 && rmo.n_semi_d == 0

    # 3. Ni: 3p (-56.1 eV) semicore, NO 3s semicore, 4s at +3.0 and 4s* at +41.4 => 16
    Hni, Sni = _diag_atom_block([0, 0, 0, 1, 1, 2], Dict(
        0 => [3.0, 41.4, 80.7],
        1 => [-56.2, -56.2, -56.1, 7.8, 7.8, 7.8],
        2 => [5.6, 5.6, 5.6, 5.7, 5.7],
    ))
    rni = detect_atom_semicore_electrons("Ni", [0, 0, 0, 1, 1, 2], Hni, Sni)
    @test rni.z_val == 16.0
    @test rni.n_semi_s == 0 && rni.n_semi_p == 1

    # 4. Cu: no semicore despite 4s (+2.1) vs 4s* (+27.4) gap => 11
    Hcu, Scu = _diag_atom_block([0, 0, 0, 1, 1, 2], Dict(
        0 => [2.1, 27.4, 39.6],
        1 => [8.2, 8.2, 8.2, 23.5, 23.5, 23.5],
        2 => [3.8, 3.8, 3.8, 3.9, 3.9],
    ))
    rcu = detect_atom_semicore_electrons("Cu", [0, 0, 0, 1, 1, 2], Hcu, Scu)
    @test rcu.z_val == 11.0
    @test rcu.n_semi_s == 0 && rcu.n_semi_p == 0 && rcu.n_semi_d == 0

    # 5. Ga (3d semicore => 13) and As (3d semicore => 15) vs Ge (no 3d semicore => 4) and Se (=> 6)
    Hga, Sga = _diag_atom_block([0, 0, 0, 1, 1, 2, 2], Dict(
        0 => [-0.8, 15.7, 26.1],
        1 => fill(3.7, 6),
        2 => [-8.44, -8.44, -8.44, -8.38, -8.38, 6.9, 6.9, 6.9, 10.1, 10.1],
    ))
    @test detect_atom_semicore_electrons("Ga", [0, 0, 0, 1, 1, 2, 2], Hga, Sga).z_val == 13.0

    Has, Sas = _diag_atom_block([0, 0, 0, 1, 1, 2, 2], Dict(
        0 => [-4.5, 8.6, 24.9],
        1 => [3.2, 3.2, 3.2, 12.3, 12.3, 12.3],
        2 => [-28.9, -28.9, -28.9, -28.87, -28.87, 11.6, 11.6, 11.6, 12.7, 12.7],
    ))
    @test detect_atom_semicore_electrons("As", [0, 0, 0, 1, 1, 2, 2], Has, Sas).z_val == 15.0

    Hge, Sge = _diag_atom_block([0, 0, 0, 1, 1, 2, 2], Dict(
        0 => [-2.4, 7.7, 23.7],
        1 => [3.3, 3.4, 3.5, 12.7, 12.8, 13.0],
        2 => [7.8, 7.9, 7.9, 9.9, 10.0, 21.8, 22.0, 22.2, 23.8, 23.9],
    ))
    @test detect_atom_semicore_electrons("Ge", [0, 0, 0, 1, 1, 2, 2], Hge, Sge).z_val == 4.0

    Hse, Sse = _diag_atom_block([0, 0, 0, 1, 1, 2, 2], Dict(
        0 => [-5.1, 4.4, 22.8],
        1 => [2.0, 2.0, 2.7, 8.8, 8.8, 10.3],
        2 => [-0.03, -0.03, 7.6, 8.9, 9.0, 20.3, 20.3, 22.1, 22.6, 22.6],
    ))
    @test detect_atom_semicore_electrons("Se", [0, 0, 0, 1, 1, 2, 2], Hse, Sse).z_val == 6.0

    # 6. Energy shift invariance (+100 eV constant shift)
    @test detect_atom_semicore_electrons("Mo", [0, 0, 0, 1, 1, 2, 2], Hmo + 100.0 * Smo, Smo).z_val == 14.0

    # 7. Full structure inference via temp DeepH-pack dir
    mktempdir() do tmp
        open(io -> JSON.print(io, Dict("fermi_energy_eV" => 0.0, "elements_orbital_map" => Dict("Cu" => [0,0,0,1,1,2], "Ni" => [0,0,0,1,1,2]))), joinpath(tmp, "info.json"), "w")
        open(io -> write(io, "CuNi\n1.0\n5 0 0\n0 5 0\n0 0 5\nCu Ni\n3 1\nDirect\n0 0 0\n0 0.5 0\n0.5 0 0\n0.5 0.5 0.5\n"), joinpath(tmp, "POSCAR"), "w")
        Htot = sparse(cat(Hcu, Hcu, Hcu, Hni; dims=(1, 2)))
        Stot = sparse(cat(Scu, Scu, Scu, Sni; dims=(1, 2)))
        d_mock = (; n=56, counts=[14, 14, 14, 14], spinful=false, H=Dict([0,0,0] => Htot), S=Dict([0,0,0] => Stot))
        inf = infer_species_valence_from_hamiltonian(tmp, d_mock)
        @test inf.ok
        @test inf.nelec_neutral == 3 * 11.0 + 16.0
        @test should_verify_placeholder_ef(tmp, 0.0, Dict{String,Any}()) == true
        @test should_verify_placeholder_ef(tmp, 0.0, Dict{String,Any}("fermi_energy_eV" => 0.0)) == false
        @test should_verify_placeholder_ef(tmp, 7.2, Dict{String,Any}()) == false
        open(io -> JSON.print(io, Dict("fermi_energy_eV" => 0.0, "occupation" => 49.0)), joinpath(tmp, "info.json"), "w")
        @test should_verify_placeholder_ef(tmp, 0.0, Dict{String,Any}()) == false
    end

    # 8. Pardiso FP32 inertia matches FP64 on real symmetric & complex Hermitian sparse matrices
    Random.seed!(7)
    n = 32
    Hr0 = sprand(Float64, n, n, 0.25); Hr = 0.5 * (Hr0 + transpose(Hr0)) + 2.0 * I
    Hi0 = sprand(Float64, n, n, 0.20); Hc = ComplexF64.(Hr) + 0.3im * ComplexF64.(Hi0 - transpose(Hi0))
    Hc = 0.5 * (Hc + adjoint(Hc))
    Sr0 = 0.05 * sprand(Float64, n, n, 0.20); Sr = 0.5 * (Sr0 + transpose(Sr0)) + 1.0 * I
    Sc = SparseMatrixCSC{ComplexF64,Int}(Sr)
    evr = sort(eigvals(Hermitian(Matrix(Hr)), Hermitian(Matrix(Sr))))
    evc = sort(real.(eigvals(Hermitian(Matrix(Hc)), Hermitian(Matrix(Sc)))))
    sh_r = InertiaSymbolicHandle(; fp32=true)
    sh_c = InertiaSymbolicHandle(; fp32=true)
    try
        for sh in (-0.5, 1.5, 2.8)
            @test occupied_below(Hr, Sr, sh; sym_real=sh_r, fp32=true) == occupied_below(Hr, Sr, sh; fp32=false) == count(<(sh), evr)
            @test occupied_below(Hc, Sc, sh; sym_complex=sh_c, fp32=true) == occupied_below(Hc, Sc, sh; fp32=false) == count(<(sh), evc)
        end
    finally
        release!(sh_r)
        release!(sh_c)
    end

    # 9. determine_fermi_level_inertia with explicit charge=0.0 & fp32=true recovers shifted Ef
    H_ef = sparse(Diagonal(collect(range(6.0, 10.0; length=16))))
    S_ef = sparse(1.0 * I, 16, 16)
    ef_res = determine_fermi_level_inertia(
        Dict([0,0,0] => H_ef), Dict([0,0,0] => S_ef), zeros(3, 1);
        n_ao=16, spinful=false, electron_count=16.0, charge=0.0,
        spin_mode="spinless", kweights=[1.0], tol_eV=1e-2, fp32=true,
    )
    @test ef_res.status === :ok
    @test abs(ef_res.ef_eV - 8.0) < 0.05
end
