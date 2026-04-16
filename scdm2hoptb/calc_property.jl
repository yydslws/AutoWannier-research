using HopTB
using DelimitedFiles
using ArgParse
using JSON

include(joinpath(@__DIR__, "create_tbmodel_from_scdm.jl"))
using .CreateTBModelFromSCDM

function parse_commandline()
    s = ArgParseSettings()
    
    @add_arg_table! s begin
        "--data-dir", "-d"
            help = "Data directory containing scdm/ and preprocessed/ subdirectories"
            required = true
            arg_type = String
        
        "--calc-job"
            help = "Calculation job: band, dos, shift, all"
            default = "all"
            arg_type = String
        
        "--kpath"
            help = "k-path for band calculation (JSON format)"
            default = "[[0.0,0.5,0.5,0.666666,0.666666,0.0],[0.0,0.5,0.5,0.333333,0.333333,0.0],[0.0,0.0,0.0,0.0,0.0,0.0]]"
            arg_type = String
        
        "--nkpts"
            help = "Number of k-points per segment for band"
            default = 60
            arg_type = Int
        
        "--nkmesh-dos"
            help = "k-mesh for DOS calculation"
            default = 108
            arg_type = Int
        
        "--nkmesh-shift"
            help = "k-mesh for shift current"
            default = 108
            arg_type = Int
        
        "--alpha"
            help = "Alpha direction for shift current"
            default = 1
            arg_type = Int
        
        "--beta"
            help = "Beta direction for shift current"
            default = 1
            arg_type = Int
        
        "--gamma"
            help = "Gamma direction for shift current"
            default = 1
            arg_type = Int
        
        "--omega-min"
            help = "Minimum photon energy (eV)"
            default = 0.0
            arg_type = Float64
        
        "--omega-max"
            help = "Maximum photon energy (eV)"
            default = 5.0
            arg_type = Float64
        
        "--omega-npts"
            help = "Number of energy points"
            default = 100
            arg_type = Int
        
        "--epsilon"
            help = "Gaussian broadening (eV)"
            default = 0.02
            arg_type = Float64
    end
    
    return parse_args(s)
end

function calc_band(tb_model, output_file::String, kpath::Matrix{Float64}, pnkpts::Int)
    println("[calc] Computing band structure...")
    kdist, eigvals = HopTB.BandStructure.getbs(tb_model, kpath, pnkpts; connect_end_points=false)
    
    open(output_file, "w") do f
        write(f, "# k(A^-1) energy(eV)\n")
        for i in 1:size(eigvals, 1)
            for j in 1:length(kdist)
                write(f, string(kdist[j]), " ", string(eigvals[i, j]), "\n")
            end
            write(f, "\n")
        end
    end
    println("[save] Band saved to: $output_file")
    return kdist, eigvals
end

function calc_dos(tb_model, μ::Float64, output_file::String, nkmesh::Int, ϵ::Float64)
    println("[calc] Computing DOS...")
    nkmesh_vec = [nkmesh, nkmesh, nkmesh]
    ωs = Vector(range(-10.0, 10.0; length=2001))
    dos = HopTB.BandStructure.getdos(tb_model, ωs .+ μ, nkmesh_vec; ϵ=ϵ)
    
    open(output_file, "w") do f
        write(f, "# energy(eV) DOS(eV^-1*A^-3)\n")
        for (i, ω) in enumerate(ωs .+ μ)
            write(f, string(ω), " ", string(dos[i]), "\n")
        end
    end
    println("[save] DOS saved to: $output_file")
    return dos
end

function calc_shift_current(tb_model, μ::Float64, output_file::String,
                            α::Int, β::Int, γ::Int,
                            omega_min::Float64, omega_max::Float64,
                            omega_npts::Int, nkmesh::Int, ϵ::Float64)
    println("[calc] Computing shift current (σ^$α$β$γ)...")
    nkmesh_vec = [nkmesh, nkmesh, nkmesh]
    ωs = Vector(range(omega_min, omega_max; length=omega_npts + 1))[2:end]
    
    shift_cond = HopTB.Optics.get_shift_cond(tb_model, α, β, γ, ωs, μ, nkmesh_vec; ϵ=ϵ, batchsize=1)
    
    open(output_file, "w") do f
        write(f, "# energy(eV) shift_current(μA/V^2)\n")
        for (i, ω) in enumerate(ωs)
            write(f, string(ω), " ", string(shift_cond[i]), "\n")
        end
    end
    println("[save] Shift current saved to: $output_file")
    return shift_cond
end

function main()
    parsed_args = parse_commandline()
    
    data_dir = parsed_args["data-dir"]
    calc_job = parsed_args["calc-job"]
    
    scdm_dir = joinpath(data_dir, "scdm")
    deeph_dir = joinpath(data_dir, "preprocessed")
    
    if !isdir(scdm_dir)
        scdm_dir = joinpath(data_dir, "scdm")
        if !isdir(scdm_dir)
            error("scdm directory not found in $data_dir")
        end
    end
    
    if !isdir(deeph_dir)
        deeph_dir = joinpath(data_dir, "preprocessed")
        if !isdir(deeph_dir)
            error("preprocessed directory not found in $data_dir")
        end
    end
    
    output_dir = data_dir
    
    println("="^60)
    println("SCDM Wannier → HopTB Calculation")
    println("="^60)
    println("Data directory:  $data_dir")
    println("SCDM directory:  $scdm_dir")
    println("DeepH directory: $deeph_dir")
    println("Output directory: $output_dir")
    println("Calculation job: $calc_job")
    println("="^60)
    
    tb_model, fermi_level = create_tbmodel_from_scdm(scdm_dir, deeph_dir)
    
    println()
    println("Model info:")
    println("  Fermi level: $fermi_level eV")
    println("  Number of Wannier orbitals: $(tb_model.norbits)")
    
    if calc_job == "band" || calc_job == "all"
        kpath_json = JSON.parse(parsed_args["kpath"])
        kpath = zeros(3, length(kpath_json[1]))
        for (i, row) in enumerate(kpath_json)
            kpath[i, :] = row
        end
        
        output_file = joinpath(output_dir, "hoptb_band.dat")
        calc_band(tb_model, output_file, kpath, parsed_args["nkpts"])
    end
    
    if calc_job == "dos" || calc_job == "all"
        output_file = joinpath(output_dir, "hoptb_dos.dat")
        calc_dos(tb_model, fermi_level, output_file,
                parsed_args["nkmesh-dos"], parsed_args["epsilon"])
    end
    
    if calc_job == "shift" || calc_job == "all"
        α = parsed_args["alpha"]
        β = parsed_args["beta"]
        γ = parsed_args["gamma"]
        output_file = joinpath(output_dir, "hoptb_shift_$α$β$γ.dat")
        calc_shift_current(tb_model, fermi_level, output_file,
                          α, β, γ,
                          parsed_args["omega-min"], parsed_args["omega-max"],
                          parsed_args["omega-npts"], parsed_args["nkmesh-shift"],
                          parsed_args["epsilon"])
    end
    
    println()
    println("="^60)
    println("Calculation completed!")
    println("="^60)
end

main()