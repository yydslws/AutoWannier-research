using Test, LinearAlgebra, SparseArrays, HDF5, JSON
isdefined(Main, :scdm_utils) || include("../../scdm_utils.jl")
isdefined(Main, :kmesh) || (include("../../kmesh.jl"); using .kmesh)
isdefined(Main, :validate_ao_inputs) || include("../../workflow/input_validate.jl")
isdefined(Main, :v1_blocks) || include("../../workflow/deeph_v1.jl")
isdefined(Main, :near_fermi) || include("../../jobs/near_fermi.jl")

@testset "input validation, dimensionality, v1 overlap & backend parity" begin
    # 1. Valid 2D model passes validation and detects dim == 2.
    H2 = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64,Int}}(
        [0, 0, 0] => sparse(ComplexF64[1.0 0.2; 0.2 -1.0]),
        [1, 0, 0] => sparse(ComplexF64[0.1 0.05; 0.0 0.1]),
        [-1, 0, 0] => sparse(ComplexF64[0.1 0.0; 0.05 0.1]),
        [0, 1, 0] => sparse(ComplexF64[0.08 0.0; 0.0 0.08]),
        [0, -1, 0] => sparse(ComplexF64[0.08 0.0; 0.0 0.08]),
    )
    S2 = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64,Int}}(
        [0, 0, 0] => sparse(ComplexF64[1.0 0.05; 0.05 1.0]),
    )
    v2 = validate_ao_inputs((; n=2, H=H2, S=S2))
    @test v2["status"] == "ok" && v2["dimension"] == 2 && v2["periodic_axes"] == [true, true, false]

    # 1D and 3D detection
    H1 = Dict([0, 0, 0] => H2[[0, 0, 0]], [1, 0, 0] => H2[[1, 0, 0]], [-1, 0, 0] => H2[[-1, 0, 0]])
    @test detect_dimensionality(H1)[1] == 1
    H3 = copy(H2); H3[[0, 0, 1]] = H2[[0, 1, 0]]; H3[[0, 0, -1]] = H2[[0, -1, 0]]
    @test detect_dimensionality(H3)[1] == 3

    # 2. Non-Hermitian Hamiltonian rejected with [ERR_NON_HERMITIAN].
    H_bad = deepcopy(H2)
    H_bad[[1, 0, 0]] = sparse(ComplexF64[0.5 0.0; 0.0 0.5])
    err_h = try validate_ao_inputs((; n=2, H=H_bad, S=S2)); nothing catch e; sprint(showerror, e) end
    @test !isnothing(err_h) && occursin("ERR_NON_HERMITIAN", err_h)

    # 3. Non-positive-definite overlap rejected with [ERR_S_NOT_PD].
    S_bad = Dict([0, 0, 0] => sparse(ComplexF64[1.0 2.0; 2.0 1.0]))
    err_s = try validate_ao_inputs((; n=2, H=H2, S=S_bad)); nothing catch e; sprint(showerror, e) end
    @test !isnothing(err_s) && occursin("ERR_S_NOT_PD", err_s)

    # 4. DeepH v1 spinful overlap supports both un-doubled (no,no) and pre-doubled (2no,2no) formats.
    mktempdir() do td
        p_single = joinpath(td, "ov_single.h5")
        p_double = joinpath(td, "ov_double.h5")
        h5open(p_single, "w") do f
            f["atom_pairs"] = Int32[0; 0; 0; 0; 0;;]
            f["chunk_boundaries"] = Int64[0, 4]
            f["chunk_shapes"] = Int32[2; 2;;]
            f["entries"] = ComplexF64[1.0, 0.1, 0.1, 1.0]
        end
        S_dbl = ComplexF64[1.0 0.1 0.0 0.0; 0.1 1.0 0.0 0.0; 0.0 0.0 1.0 0.1; 0.0 0.0 0.1 1.0]
        h5open(p_double, "w") do f
            f["atom_pairs"] = Int32[0; 0; 0; 0; 0;;]
            f["chunk_boundaries"] = Int64[0, 16]
            f["chunk_shapes"] = Int32[4; 4;;]
            f["entries"] = vec(permutedims(S_dbl))
        end
        b1 = v1_blocks(p_single, [2], true; overlap=true)[[0, 0, 0]]
        b2 = v1_blocks(p_double, [2], true; overlap=true)[[0, 0, 0]]
        @test Matrix(b1) == Matrix(b2)
    end

    # 5. Dense vs shift-invert (sparse) interior eigensolver parity < 1e-8 eV.
    n = 12
    A = zeros(ComplexF64, n, n)
    for i in 1:n
        A[i, i] = -3.0 + 0.55 * (i - 1)
        i < n && (A[i, i+1] = 0.15 + 0.05im; A[i+1, i] = conj(A[i, i+1]))
    end
    H_sp = sparse(A)
    S_sp = spdiagm(0 => ones(ComplexF64, n), 1 => fill(ComplexF64(0.05), n - 1), -1 => fill(ComplexF64(0.05), n - 1))
    e_dense, _ = near_fermi(H_sp, S_sp, 0.0, 4; dense=true)
    e_sparse, _ = near_fermi(H_sp, S_sp, 0.0, 4; dense=false)
    @test maximum(abs.(e_dense .- e_sparse)) < 1e-8
end
