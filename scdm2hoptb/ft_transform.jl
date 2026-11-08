module FTTransform

using HDF5
using StaticArrays
using LinearAlgebra
using DelimitedFiles
using JSON

export load_scdm_data, fourier_transform_k_to_R, generate_R_list, construct_mesh_kpts, load_lattice, load_info

function load_scdm_data(scdm_dir::String)
    H_k_wann_path = joinpath(scdm_dir, "H_k_wann.h5")
    S_k_wann_path = joinpath(scdm_dir, "S_k_wann.h5")
    
    @assert isfile(H_k_wann_path) "H_k_wann.h5 not found in $scdm_dir"
    @assert isfile(S_k_wann_path) "S_k_wann.h5 not found in $scdm_dir"
    
    H_k_wann = h5open(H_k_wann_path, "r") do f
        read(f["H_k_wann"])
    end
    
    S_k_wann = h5open(S_k_wann_path, "r") do f
        read(f["S_k_wann"])
    end
    
    @assert size(H_k_wann) == size(S_k_wann) "H_k_wann and S_k_wann must have same size"
    
    num_wann = size(H_k_wann, 1)
    num_k = size(H_k_wann, 3)
    
    return H_k_wann, S_k_wann, num_wann, num_k
end

function construct_mesh_kpts(nkmesh::Vector{Int})
    nx, ny, nz = nkmesh
    nkpts = nx * ny * nz
    kpts = zeros(3, nkpts)
    
    ik = 1
    for ikx in 1:nx
        for iky in 1:ny
            for ikz in 1:nz
                kpts[1, ik] = (ikx - 1) / nx
                kpts[2, ik] = (iky - 1) / ny
                kpts[3, ik] = (ikz - 1) / nz
                ik += 1
            end
        end
    end
    
    return kpts
end

function generate_R_list(nkmesh::Vector{Int})
    nx, ny, nz = nkmesh
    
    Rx_range = nx == 1 ? [0] : collect(-nx÷2:nx÷2)
    Ry_range = ny == 1 ? [0] : collect(-ny÷2:ny÷2)
    Rz_range = nz == 1 ? [0] : collect(-nz÷2:nz÷2)
    
    R_list = Vector{SVector{3, Int}}()
    
    for Rx in Rx_range
        for Ry in Ry_range
            for Rz in Rz_range
                push!(R_list, SVector{3, Int}(Rx, Ry, Rz))
            end
        end
    end
    
    return R_list
end

function fourier_transform_k_to_R(
    H_k::Array{ComplexF64, 3},
    S_k::Array{ComplexF64, 3},
    kpts::Matrix{Float64},
    R_list::Vector{SVector{3, Int}}
)
    num_wann = size(H_k, 1)
    num_k = size(H_k, 3)
    
    H_R = Dict{SVector{3, Int}, Matrix{ComplexF64}}()
    S_R = Dict{SVector{3, Int}, Matrix{ComplexF64}}()
    
    nkmesh = [length(unique(kpts[d,:])) for d in 1:3]
    for R in R_list
        # Both +/-N/2 represent the same Fourier mode on even meshes.
        multiplicity = prod(iseven(nkmesh[d]) && abs(R[d])==nkmesh[d]÷2 ? 2 : 1 for d in 1:3)
        H_R[R] = zeros(ComplexF64, num_wann, num_wann)
        S_R[R] = zeros(ComplexF64, num_wann, num_wann)
        
        for ik in 1:num_k
            k = kpts[:, ik]
            phase = exp(-im * 2π * (k[1] * R[1] + k[2] * R[2] + k[3] * R[3]))
            
            H_R[R] += H_k[:, :, ik] * phase / (num_k * multiplicity)
            S_R[R] += S_k[:, :, ik] * phase / (num_k * multiplicity)
        end
    end
    
    return H_R, S_R
end

function load_lattice(deeph_dir::String)
    lat_path = joinpath(deeph_dir, "lat.dat")
    rlat_path = joinpath(deeph_dir, "rlat.dat")
    
    @assert isfile(lat_path) "lat.dat not found in $deeph_dir"
    @assert isfile(rlat_path) "rlat.dat not found in $deeph_dir"
    
    lat = readdlm(lat_path)
    rlat = readdlm(rlat_path)
    
    return lat, rlat
end

function load_info(deeph_dir::String)
    info_path = joinpath(deeph_dir, "info.json")
    
    if isfile(info_path)
        info = JSON.parsefile(info_path)
        fermi_level = get(info, "fermi_level", 0.0)
        isspinful = get(info, "isspinful", false)
    else
        fermi_level = 0.0
        isspinful = false
    end
    
    return fermi_level, isspinful
end

end