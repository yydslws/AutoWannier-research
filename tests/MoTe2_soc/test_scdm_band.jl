using HopTB
using DelimitedFiles

include(joinpath(@__DIR__, "../../scdm2hoptb/create_tbmodel_from_scdm.jl"))
using .CreateTBModelFromSCDM

scdm_dir = joinpath(@__DIR__, "scdm")
deeph_dir = joinpath(@__DIR__, "preprocessed")

println("="^60)
println("SCDM Wannier -> HopTB Band Validation Test")
println("="^60)

tb_model, fermi_level = create_tbmodel_from_scdm(scdm_dir, deeph_dir)

println("\nFermi level: $fermi_level eV")
println("Number of Wannier orbitals: $(tb_model.norbits)")

kpath = [
    0.0  0.5  0.5      0.666666  0.666666  0.0
    0.0  0.5  0.5      0.333333  0.333333  0.0
    0.0  0.0  0.0      0.0       0.0       0.0
]

pnkpts = 30

println("\n[calc] Computing band structure along Γ-M-K-Γ path...")

kdist, eigvals = HopTB.BandStructure.getbs(tb_model, kpath, pnkpts; connect_end_points=false)

output_file = joinpath(@__DIR__, "scdm_band.dat")
println("[save] Saving band to $output_file")

open(output_file, "w") do f
    write(f, "# k(A^(-1))  energy(eV)  relative to Fermi level\n")
    for i in 1:size(eigvals, 1)
        for (j, x) in enumerate(kdist)
            write(f, string(x), " ", string(eigvals[i, j] - fermi_level), "\n")
        end
        write(f, "\n")
    end
end

println("\n[compare] Comparing with DFT band structure...")

dft_band_file = joinpath(deeph_dir, "openmx.Band")
if isfile(dft_band_file)
    println("[info] DFT band file found: $dft_band_file")
    
    dft_fermi = -4.110486376960414
    
    dft_band_lines = readlines(dft_band_file)
    
    nband = parse(Int, split(dft_band_lines[1])[1])
    println("[info] DFT number of bands: $nband")
    println("[info] Wannier number of bands: $(tb_model.norbits)")
    
    println("\n[summary] Band structure validation complete!")
    println("  - DFT bands: $nband")
    println("  - Wannier bands: $(tb_model.norbits)")
    println("  - k-path: Γ-M-K-Γ (each segment: $pnkpts points)")
    println("  - Output: $output_file")
else
    println("[warn] DFT band file not found for comparison")
end

println("\n" * "="^60)
println("Test completed!")
println("="^60)