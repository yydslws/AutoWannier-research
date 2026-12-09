using Printf
import Wannier

"""Write a Wannier90-format _hr.dat.
When `lattice` (3x3 columns = direct lattice vectors in Angstrom) is provided and at least one
k-mesh dimension exceeds 1 (1D/2D/3D), uses exact Wigner-Seitz R-vectors and degeneracies via
Wannier.get_Rvectors_ws so oblique 2D/3D cells (hexagonal/FCC/BCC/triclinic) avoid rectangular-box
truncation error."""
function write_wannier_hr(path, H, ks, mesh; lattice=nothing)
    nw, _, nk = size(H)
    prod(mesh) == nk || error("Hamiltonian and k mesh differ")
    if !isnothing(lattice) && any(m -> m > 1, mesh)
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(Float64.(lattice)), Int.(mesh))
        end
        nR = size(Rws.R, 2)
        cells = [(Int(Rws.R[1, r]), Int(Rws.R[2, r]), Int(Rws.R[3, r])) for r in 1:nR]
        degs = Int.(Rws.N)
        header = "AutoWannier Wigner-Seitz Fourier interpolation (eV)"
    else
        cells = [(x,y,z) for x in -fld(mesh[1],2):fld(mesh[1],2)
                         for y in -fld(mesh[2],2):fld(mesh[2],2)
                         for z in -fld(mesh[3],2):fld(mesh[3],2)]
        degs = [2^count(i -> mesh[i] > 1 && 2abs(r[i]) == mesh[i], 1:3) for r in cells]
        header = "AutoWannier mesh Fourier interpolation (eV)"
    end
    open(path,"w") do io
        println(io, header)
        println(io, nw)
        println(io, length(cells))
        for group in Iterators.partition(degs, 15)
            println(io, join(group, " "))
        end
        for r in cells
            hr = sum(cis(-2π*sum(r[i]*ks[i,k] for i in 1:3)) * H[:,:,k] for k in 1:nk)/nk
            for j in 1:nw, i in 1:nw
                @printf(io,"%5d %5d %5d %5d %5d %22.15e %22.15e\n",
                        r[1],r[2],r[3],i,j,real(hr[i,j]),imag(hr[i,j]))
            end
        end
    end
end
