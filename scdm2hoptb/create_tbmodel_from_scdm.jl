module CreateTBModelFromSCDM

using HopTB
using JSON
using DelimitedFiles
using StaticArrays
using LinearAlgebra

include(joinpath(@__DIR__, "ft_transform.jl"))
using .FTTransform

export create_tbmodel_from_scdm

function create_tbmodel_from_scdm(scdm_dir::String, deeph_dir::String)
    config_path = joinpath(scdm_dir, "scdm_config.json")
    @assert isfile(config_path) "scdm_config.json not found in $scdm_dir"
    
    config = JSON.parsefile(config_path)
    nkmesh = convert(Vector{Int}, config["kmesh"])
    
    println("[load] Loading Wannier k-space data...")
    H_k_wann, S_k_wann, num_wann, num_k = load_scdm_data(scdm_dir)
    println("[load] num_wann = $num_wann, num_k = $num_k")
    
    println("[load] Loading lattice...")
    lat, rlat = load_lattice(deeph_dir)
    
    fermi_level, _ = load_info(deeph_dir)
    println("[load] Fermi level = $fermi_level eV")
    
    println("[construct] Building k-point mesh...")
    kpts = construct_mesh_kpts(nkmesh)
    
    println("[construct] Generating R-list...")
    R_list = generate_R_list(nkmesh)
    println("[construct] Number of R points = $(length(R_list))")
    
    println("[transform] Fourier transform k -> R...")
    H_R, S_R = fourier_transform_k_to_R(H_k_wann, S_k_wann, kpts, R_list)
    
    println("[model] Creating TBModel...")
    tb_model = build_tb_model(H_R, S_R, lat, num_wann)
    
    println("[done] TBModel created successfully")
    
    return tb_model, fermi_level
end

function build_tb_model(
    H_R::Dict{SVector{3, Int}, Matrix{ComplexF64}},
    S_R::Dict{SVector{3, Int}, Matrix{ComplexF64}},
    lat::Matrix{Float64},
    num_wann::Int
)
    rlat = 2π * inv(lat)
    
    hoppings = Dict{SVector{3, Int}, Matrix{ComplexF64}}()
    overlaps = Dict{SVector{3, Int}, Matrix{ComplexF64}}()
    
    for (R, H) in H_R
        hoppings[R] = H
    end
    
    for (R, S) in S_R
        overlaps[R] = S
    end
    
    positions = Dict{SVector{3, Int}, SVector{3, Matrix{Float64}}}()
    for R in keys(H_R)
        positions[R] = SVector{3, Matrix{Float64}}(
            zeros(Float64, num_wann, num_wann),
            zeros(Float64, num_wann, num_wann),
            zeros(Float64, num_wann, num_wann)
        )
    end
    
    nsites = num_wann
    site_norbits = [1 for _ in 1:num_wann]
    orbital_types = [[0] for _ in 1:num_wann]
    
    site_positions = zeros(Float64, 3, num_wann)
    for i in 1:num_wann
        site_positions[:, i] = [0.0, 0.0, 0.0]
    end
    
    tb_model = HopTB.TBModel{ComplexF64}(
        num_wann,
        transpose(lat),
        rlat,
        hoppings,
        overlaps,
        positions,
        false,
        nsites,
        site_norbits,
        site_positions,
        orbital_types,
        false,
        false
    )
    
    return tb_model
end

end