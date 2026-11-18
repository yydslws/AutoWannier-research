module scdm_utils

using DelimitedFiles, LinearAlgebra, JSON
using HDF5
using ArgParse
using SparseArrays
using Pardiso, LinearMaps
using JLD
using SpecialFunctions

export parse_commandline, _create_dict_h5, construct_linear_map
export genlist, k_data2num_ks, k_data2kpath, std_out_array
export lowdin_transform, lowdin_half, check_matrix_identity
export build_orbital_positions, build_local_cell_shifts
export build_coarse_k_indices, build_Psi_local
export choose_reference_cell_anchors, choose_stable_anchors, build_accumulated_projection
export summarize_mlwf_constraints
export ev2Hartree, Bohr2Ang, default_dtype

const ev2Hartree = 0.036749324533634074
const Bohr2Ang = 0.529177249
const default_dtype = Complex{Float64}

function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--deeph_dir", "-d"
            help = "path of rlat.dat, orbital_types.dat, site_positions.dat, hamiltonians_pred.h5, and overlaps.h5"
            arg_type = String
            default = "./"
        "--scdm_dir", "-s"
            help = "path of scdm input/output files (all_k_egval_egvec.jld, chosen_orbitals.dat, etc.)"
            arg_type = String
            default = "./"
        "--config"
            help = "config file in the format of JSON"
            arg_type = String
    end
    return parse_args(s)
end

function _create_dict_h5(filename::String)
    fid = h5open(filename, "r")
    T = eltype(fid[keys(fid)[1]])
    d_out = Dict{Array{Int64,1}, Array{T, 2}}()
    for key in keys(fid)
        data = read(fid[key])
        nk = map(x -> parse(Int64, convert(String, x)), split(key[2 : length(key) - 1], ','))
        d_out[nk] = permutedims(data)
    end
    close(fid)
    return d_out
end

function construct_linear_map(H, S)
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.COMPLEX_HERM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    H_pardiso = get_matrix(ps, H, :N)
    b = rand(ComplexF64, size(H, 1))
    set_phase!(ps, Pardiso.ANALYSIS)
    pardiso(ps, H_pardiso, b)
    set_phase!(ps, Pardiso.NUM_FACT)
    pardiso(ps, H_pardiso, b)
    return (
        LinearMap{ComplexF64}(
            (y, x) -> begin
                set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
                pardiso(ps, y, H_pardiso, S * x)
            end,
            size(H, 1);
            ismutating=true
        ),
        ps
    )
end

function genlist(x)
    return collect(range(x[1], stop = x[2], length = Int64(x[3])))
end

function k_data2num_ks(kdata::AbstractString)
    return parse(Int64, split(kdata)[1])
end

function k_data2kpath(kdata::AbstractString)
    return map(x -> parse(Float64, x), split(kdata)[2:7])
end

function std_out_array(a::AbstractArray)
    return string(map(x -> string(x, " "), a)...)
end

function lowdin_transform(C::Matrix{ComplexF64}, S::AbstractMatrix{ComplexF64})
    S_herm = Hermitian(Matrix(S))
    S_sqrt = sqrt(S_herm)
    return S_sqrt * C
end

"""
    s_orthonormal_eigenpairs(egval, X, S; rtol=1e-10)

Return `(sorted_egval, C)` with eigenvalues ascending and the columns of `C`
S-orthonormal and still paired with `sorted_egval`.

Arpack returns Ritz vectors with unit Euclidean norm, so `M = X'SX` is
(numerically) diagonal with unequal entries. Orthonormalizing with the
eigenvectors of `M` in eigen()'s ascending order (`X*V*D^-1/2`) permutes the
columns and breaks the pairing with `egval`. The symmetric (Löwdin) factor
`M^-1/2 = V*D^-1/2*V'` keeps column order and mixes columns only inside
(near-)degenerate blocks.
"""
function s_orthonormal_eigenpairs(egval::AbstractVector{<:Real}, X::AbstractMatrix, S::AbstractMatrix; rtol::Float64=1e-10)
    order = sortperm(egval)
    E = Vector{Float64}(egval[order])
    Xs = Matrix{ComplexF64}(X[:, order])
    M = Xs' * S * Xs
    F = eigen(Hermitian((M + M') / 2))
    minimum(F.values) > rtol * maximum(abs, F.values) ||
        error("Ritz vectors are linearly dependent in the S metric (min eig $(minimum(F.values))); increase max_iter or check num_band")
    C = Xs * (F.vectors * Diagonal(1 ./ sqrt.(F.values)) * F.vectors')
    return E, C
end
export s_orthonormal_eigenpairs

function build_coarse_k_indices(nkmesh::Vector{Int}, local_supercell::Vector{Int})
    @assert all(nkmesh .% local_supercell .== 0) "local_supercell must divide kmesh evenly"
    
    stride = nkmesh .÷ local_supercell
    L1, L2, L3 = local_supercell
    Nl = L1 * L2 * L3
    
    coarse_indices = Vector{NTuple{3, Int}}()
    coarse_kfrac = Vector{Vector{Float64}}()
    
    for i in 0:L1-1, j in 0:L2-1, k in 0:L3-1
        ix = i * stride[1] + 1
        iy = j * stride[2] + 1
        iz = k * stride[3] + 1
        push!(coarse_indices, (ix, iy, iz))
        
        kx = (i * stride[1]) / nkmesh[1]
        ky = (j * stride[2]) / nkmesh[2]
        kz = (k * stride[3]) / nkmesh[3]
        push!(coarse_kfrac, [kx, ky, kz])
    end
    
    return coarse_indices, coarse_kfrac, stride, Nl
end

function lowdin_half(S::AbstractMatrix; thresh::Float64=1e-10)
    S_herm = Hermitian(Matrix(S))
    F = eigen(S_herm)
    λ = max.(F.values, thresh)
    S_sqrt = F.vectors * Diagonal(sqrt.(λ)) * F.vectors'
    return S_sqrt
end

function check_matrix_identity(M; name="")
    n = size(M, 1)
    if n == 0
        @warn "$name: Matrix is empty"
        return NaN
    end
    
    I_ref = Matrix{ComplexF64}(I, n, n)
    err = norm(M - I_ref)
    
    M_herm = Hermitian((M + M') / 2)
    eigvals_M = eigvals(M_herm)
    eig_range = [minimum(real.(eigvals_M)), maximum(real.(eigvals_M))]
    
    @info "$name: ||M-I||=$err, eig_range=$eig_range"
    return err
end

function summarize_mlwf_constraints(egvec_vec, U_vec, ks, S_R, H_R; label="")
    num_k = length(egvec_vec)
    norbits = size(first(values(S_R)), 1)
    
    err_C = zeros(num_k)
    err_U = zeros(num_k)
    err_W = zeros(num_k)
    
    for ik in 1:num_k
        k_vec = ks[:, ik]
        
        S_k = spzeros(ComplexF64, norbits, norbits)
        for R in keys(S_R)
            S_k += S_R[R] * exp(im * 2π * dot(k_vec, R))
        end
        S_k_dense = Matrix(S_k)
        
        C_k = egvec_vec[ik]
        U_k = U_vec[ik]
        W_k = C_k * U_k
        
        nwann = size(U_k, 2)
        I_wann = Matrix{ComplexF64}(I, nwann, nwann)
        
        err_C[ik] = norm(C_k' * S_k_dense * C_k - Matrix{ComplexF64}(I, size(C_k,2), size(C_k,2)))
        err_U[ik] = norm(U_k' * U_k - I_wann)
        err_W[ik] = norm(W_k' * S_k_dense * W_k - I_wann)
    end
    
    @info "$label: err_C=$(maximum(err_C)), err_U=$(maximum(err_U)), err_W=$(maximum(err_W))"
    return maximum(err_W)
end

function build_local_cell_shifts(local_supercell::Vector{Int}; ref_mode::String="center")
    L1, L2, L3 = local_supercell
    cell_shifts = Vector{NTuple{3, Int}}()
    
    for r1 in 0:L1-1, r2 in 0:L2-1, r3 in 0:L3-1
        push!(cell_shifts, (r1, r2, r3))
    end
    
    if ref_mode == "center"
        c1 = div(L1, 2)
        c2 = div(L2, 2)
        c3 = div(L3, 2)
    else
        c1, c2, c3 = 0, 0, 0
    end
    
    ref_cell = c1 * L2 * L3 + c2 * L3 + c3 + 1
    
    return cell_shifts, ref_cell
end

function build_Psi_local(
    Ct_list::Vector{Matrix{ComplexF64}},
    kfrac_list::Vector{Vector{Float64}},
    local_supercell::Vector{Int},
    norbits::Int,
    num_wann::Int
)
    cell_shifts, _ = build_local_cell_shifts(local_supercell)
    Nl = length(cell_shifts)
    Nk = length(Ct_list)
    
    @assert Nk == Nl "Number of coarse k points must equal Nl"
    
    Psi_l = zeros(ComplexF64, norbits * Nl, num_wann * Nl)
    
    for (ik, kfrac) in enumerate(kfrac_list)
        Ct_k = Ct_list[ik]
        for (iR, R) in enumerate(cell_shifts)
            phase = exp(-im * 2π * (kfrac[1]*R[1] + kfrac[2]*R[2] + kfrac[3]*R[3])) / sqrt(Nl)
            
            row_start = (iR - 1) * norbits + 1
            row_end = iR * norbits
            col_start = (ik - 1) * num_wann + 1
            col_end = ik * num_wann
            
            Psi_l[row_start:row_end, col_start:col_end] = phase * Ct_k
        end
    end
    
    return Psi_l
end

function choose_reference_cell_anchors(
    jpvt::Vector{Int},
    norbits::Int,
    num_wann::Int,
    local_supercell::Vector{Int};
    ref_mode::String="center"
)
    _, ref_cell = build_local_cell_shifts(local_supercell; ref_mode=ref_mode)
    Nl = prod(local_supercell)
    
    ref_cell_start = (ref_cell - 1) * norbits + 1
    ref_cell_end = ref_cell * norbits
    
    anchors_local = Int[]
    for p in jpvt
        if ref_cell_start <= p <= ref_cell_end
            push!(anchors_local, p)
        end
        if length(anchors_local) >= num_wann
            break
        end
    end
    
    if length(anchors_local) < num_wann
        error("Not enough pivots in reference cell. Found $(length(anchors_local)), need $num_wann")
    end
    
    anchors_local = anchors_local[1:num_wann]
    anchor_orbs = [mod(p - 1, norbits) + 1 for p in anchors_local]
    
    return anchor_orbs, anchors_local, ref_cell
end

function choose_stable_anchors(
    jpvt::Vector{Int},
    norbits::Int,
    num_wann::Int,
    local_supercell::Vector{Int}
)
    Nl = prod(local_supercell)
    
    orbit_ranks = [Int[] for _ in 1:norbits]
    
    for (rank, p) in enumerate(jpvt)
        orb = mod(p - 1, norbits) + 1
        push!(orbit_ranks[orb], rank)
    end
    
    avg_rank = zeros(norbits)
    for orb in 1:norbits
        if !isempty(orbit_ranks[orb])
            avg_rank[orb] = sum(orbit_ranks[orb]) / length(orbit_ranks[orb])
        else
            avg_rank[orb] = Inf
        end
    end
    
    sorted_orbs = sortperm(avg_rank)
    anchor_orbs = sorted_orbs[1:num_wann]
    
    return anchor_orbs, avg_rank, orbit_ranks
end

function build_accumulated_projection(
    Ct_list::Vector{Matrix{ComplexF64}},
    norbits::Int
)
    Nk = length(Ct_list)
    
    P = zeros(ComplexF64, norbits, norbits)
    for Ct_k in Ct_list
        P += Ct_k * Ct_k' / Nk
    end
    
    return P
end

function build_orbital_positions(site_positions::Matrix{Float64}, site_norbits::Vector{Int64})
    nsites = size(site_positions, 2)
    norbits = Int(sum(site_norbits))
    orbital_positions = zeros(Float64, 3, norbits)
    
    iorb = 1
    for isite in 1:nsites
        n_orb_site = Int(site_norbits[isite])
        for _ in 1:n_orb_site
            orbital_positions[:, iorb] = site_positions[:, isite]
            iorb += 1
        end
    end
    
    return orbital_positions
end

end
