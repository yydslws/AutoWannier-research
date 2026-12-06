using Printf

"""Export the mesh Fourier interpolant, splitting even-mesh boundary images."""
function write_wannier_hr(path, H, ks, mesh)
    nw, _, nk = size(H)
    prod(mesh) == nk || error("Hamiltonian and k mesh differ")
    cells = [(x,y,z) for x in -fld(mesh[1],2):fld(mesh[1],2)
                     for y in -fld(mesh[2],2):fld(mesh[2],2)
                     for z in -fld(mesh[3],2):fld(mesh[3],2)]
    degeneracy(r) = 2^count(i -> mesh[i] > 1 && 2abs(r[i]) == mesh[i], 1:3)
    open(path,"w") do io
        println(io,"AutoWannier mesh Fourier interpolation (eV)")
        println(io,nw)
        println(io,length(cells))
        for group in Iterators.partition(cells,15)
            println(io,join(degeneracy.(group)," "))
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
