using Arpack, Pardiso
using ..scdm_utils: construct_linear_map, s_orthonormal_eigenpairs

function bloch_sparse(blocks, k)
    a = sum(cis(2π * dot(k, r)) * v for (r, v) in blocks)
    return (a + a') / 2
end

function near_fermi(h, s, ef, nb; dense=false)
    1 <= nb < size(h, 1)-1 || error("Invalid number of interior eigenpairs")
    if dense
        f = eigen(Hermitian(Matrix(h)), Hermitian(Matrix(s)))
        ids = sort(partialsortperm(abs.(f.values .- ef), 1:nb))
        return f.values[ids], f.vectors[:, ids]
    end
    op, ps = construct_linear_map(h - ef*s, s)
    try
        d, x, nconv = eigs(op; nev=nb, which=:LM, tol=1e-11, maxiter=2000)
        nconv == nb || error("Only $nconv of $nb eigenpairs converged")
        e,c = s_orthonormal_eigenpairs(real.(inv.(d)) .+ ef, x, s)
        sc = s*c
        defect = h*c - sc*Diagonal(e)
        residual = maximum(norm(view(defect,:,i))/max(norm(view(sc,:,i)),eps()) for i in eachindex(e))
        residual < 1e-7 || error("Interior eigenpair residual $residual eV")
        return e,c
    finally
        set_phase!(ps, Pardiso.RELEASE_ALL)
        pardiso(ps)
    end
end

function prepare_interior(config,H_R,S_R,B,pos,deeph,ks,mesh,build_neighbors)
    ef = config["fermi_level"]
    nb = get(config,"num_band",32)
    dense = config["eigensolver"] == "dense_interior"
    E = Vector{Float64}[]
    C = Matrix{ComplexF64}[]
    S = SparseMatrixCSC{ComplexF64,Int}[]
    solve_seconds = @elapsed for k in eachcol(ks)
        h, s = bloch_sparse(H_R,k), bloch_sparse(S_R,k)
        e,c = near_fermi(h,s,ef,nb;dense)
        push!(E,e); push!(C,c); push!(S,s)
    end
    overlap_seconds = @elapsed K = build_neighbors ? kmesh.get_kpoints(mesh,B,C,S_R,pos;config,deeph_dir=deeph) : nothing
    return (;E,C,S,K,ks,offset=0,full_E=E,solve_seconds,overlap_seconds)
end
