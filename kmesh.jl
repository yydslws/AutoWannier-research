module kmesh

using LinearAlgebra
using SparseArrays

export KPoints
export constructmeshkpts, get_kpoints, precompute_S_k


mutable struct Neighbor
    k_index::Int64
    b_vector::Vector{Float64}
    weight::Float64
    overlap::Matrix{ComplexF64}
end

const Neighbors = Vector{Neighbor}

mutable struct KPoint
    k_index::Int64
    n_neighbors::Int64
    neighbors::Neighbors
end

const KPoints = Vector{KPoint}

function phase_b_matrix(b::Vector{Float64}, orbital_positions::Matrix{Float64})
    norbits = size(orbital_positions, 2)
    ndim_b = length(b)
    ndim_pos = size(orbital_positions, 1)

    P = Matrix{ComplexF64}(I, norbits, norbits)
    for μ in 1:norbits
        P[μ, μ] = exp(-im * dot(b, orbital_positions[1:ndim_b, μ]))
    end
    return P
end

function precompute_S_k(
    S_R::Dict{Vector{Int64}, SparseMatrixCSC{ComplexF64, Int64}},
    ks::Matrix{Float64}
)
    norbits = size(first(values(S_R)), 1)
    nkpts = size(ks, 2)
    S_k_dict = Dict{Int64, SparseMatrixCSC{ComplexF64, Int64}}()

    for ik in 1:nkpts
        k = ks[:, ik]
        S_k = spzeros(ComplexF64, norbits, norbits)
        for R in keys(S_R)
            S_k += S_R[R] * exp(im * 2π * dot(k, R))
        end
        S_k_dict[ik] = S_k
    end
    return S_k_dict
end

function get_overlap(egvec_vec, i::Int64, j::Int64, S_R, ks, rlat,
                     orbital_positions, b_vector)
    dim=length(b_vector)
    delta=rlat[1:dim,1:dim] \ b_vector
    mid=copy(ks[:,i]);mid[1:dim].+=delta/2
    n=size(first(values(S_R)),1);S_mid=zeros(ComplexF64,n,n)
    for (R,SR) in S_R
        S_mid .+= Matrix(SR).*exp(2pi*im*dot(mid,R))
    end
    P=phase_b_matrix(b_vector/2,orbital_positions)
    return egvec_vec[i]' * P * S_mid * P * egvec_vec[j]
end

function get_kpoints(
    nkmesh::Vector{Int64},
    rlat::Array{Float64,2},
    egvec_vec::Vector{Matrix{ComplexF64}},
    S_R::Dict{Vector{Int64}, SparseMatrixCSC{ComplexF64, Int64}},
    orbital_positions::Matrix{Float64}; config=Dict(), deeph_dir=nothing
)
    mode=get(config,"overlap_mode","midpoint")
    mode == "midpoint" || error("Only midpoint overlap is supported; exact finite-b overlap is archived")
    ks = constructmeshkpts(nkmesh)
    nkpts = size(ks, 2)

    # 判断维度和晶格类型
    nz = nkmesh[3]
    if nz == 1
        # 2D 情况
        if abs(dot(rlat[:, 1], rlat[:, 2])) > 1e-10
            nn = 6
            type = "non_orthogonal"
        else
            nn = 4
            type = "orthogonal"
        end
    else
        # 3D 情况
        ortho12 = abs(dot(rlat[:, 1], rlat[:, 2])) < 1e-10
        ortho13 = abs(dot(rlat[:, 1], rlat[:, 3])) < 1e-10
        ortho23 = abs(dot(rlat[:, 2], rlat[:, 3])) < 1e-10
        
        if ortho12 && ortho13 && ortho23
            nn = 6
            type = "orthogonal"
        else
            nn = 14
            type = "non_orthogonal"
        end
    end

    b_vectors, weights = get_w_b(nkmesh, rlat, type)
    nn = length(b_vectors)

    kpoints = KPoints(undef, nkpts)

    for ik in 1:nkpts
        neighbors = Neighbors(undef, nn)
        for j in 1:nn
            # 根据维度计算目标 k 点
            if nz == 1
                k_target = rlat[1:2, 1:2] * ks[:, ik][1:2] + b_vectors[j]
            else
                k_target = rlat[1:3, 1:3] * ks[:, ik][1:3] + b_vectors[j]
            end
            
            jk = get_k_index_from_k(
                ks,
                k_target,
                rlat
            )

            overlap = get_overlap(egvec_vec, ik, jk, S_R, ks, rlat, orbital_positions, b_vectors[j])

            neighbors[j] = Neighbor(jk, b_vectors[j], weights[j], overlap)
        end
        kpoints[ik] = KPoint(ik, nn, neighbors)
    end

    return kpoints
end




function get_k_index_from_k(ks::Matrix{Float64}, k::Vector{Float64}, rlat::Array{Float64,2})
    dim = length(k)
    rlat_dim = rlat[1:dim, 1:dim]
    
    rk = inv(rlat_dim) * k
    
    for d in 1:dim
        if (1 - rk[d]) < 1e-8 || (0 - rk[d]) < 1e-8
            rk[d] += 1e-8
        end
    end
    rk = rk .- floor.(rk)
    
    for ik in 1:size(ks, 2)
        if norm(rk - ks[:, ik][1:dim]) < 1e-6
            return ik
        end
    end
    error("No matching k-point found for vector $k")
end

function constructmeshkpts(nkmesh::Vector{Int64}; offset::Vector{Float64}=[0.0, 0.0, 0.0],
    k1::Vector{Float64}=[0.0, 0.0, 0.0], k2::Vector{Float64}=[1.0, 1.0, 1.0])
    length(nkmesh) == 3 || throw(ArgumentError("nkmesh in wrong size."))
    all(nkmesh .> 0) || throw(ArgumentError("kmesh entries must be positive"))
    nkpts = prod(nkmesh)
    kpts = zeros(3, nkpts)
    ik = 1
    for ikx in 1:nkmesh[1], iky in 1:nkmesh[2], ikz in 1:nkmesh[3]
        kpts[:, ik] = [
            (ikx-1)/nkmesh[1]*(k2[1]-k1[1])+k1[1],
            (iky-1)/nkmesh[2]*(k2[2]-k1[2])+k1[2],
            (ikz-1)/nkmesh[3]*(k2[3]-k1[3])+k1[3]
        ]
        ik += 1
    end
    return kpts.+offset
end

# Small Lawson-Hanson active-set solve: stencil weights must be nonnegative.
function nonnegative_stencil(A,c;tol=1e-12)
    x=zeros(size(A,2));passive=falses(length(x))
    for _ in 1:10length(x)^2
        residual=c-A*x;gradient=A'*residual
        norm(residual)<tol && return x
        candidates=findall((.!passive).&(gradient.>tol))
        isempty(candidates) && break
        passive[candidates[argmax(gradient[candidates])]]=true
        while true
            z=zeros(length(x));z[passive]=A[:,passive]\c
            all(z[passive].>0) && (x=z;break)
            bad=findall(passive.&(z.<=0))
            alpha=minimum(x[i]/(x[i]-z[i]) for i in bad)
            x.+=alpha.*(z-x)
            passive[x.<=tol].=false
        end
    end
    norm(A*x-c)<1e-9 || error("No complete nonnegative 3D stencil; use a less skewed reciprocal cell")
    x
end

function three_dimensional_stencil(mesh,B)
    steps=[Float64.(collect(t))./mesh for t in Iterators.product(-1:1,-1:1,-1:1)
           if any(!iszero,t) && first(filter(!iszero,collect(t)))>0]
    vectors=[B*t for t in steps]
    # Paired +/- vectors share one variable and exactly cancel odd moments.
    A=hcat([[2v[1]^2,2v[2]^2,2v[3]^2,2v[1]*v[2],2v[1]*v[3],2v[2]*v[3]] for v in vectors]...)
    weights=nonnegative_stencil(A,[1.,1.,1.,0.,0.,0.])
    ids=findall(weights.>1e-14)
    b=vcat(vectors[ids],[-v for v in vectors[ids]]);w=vcat(weights[ids],weights[ids])
    norm(sum(w[i]*b[i]*b[i]' for i in eachindex(b))-I)<1e-9 || error("Incomplete 3D stencil")
    b,w
end

function get_w_b(nkmesh::Array{Int64,1}, rlat::Array{Float64,2}, type::String)
    all(nkmesh .> 0) || throw(ArgumentError("kmesh entries must be positive"))
    nx, ny, nz = nkmesh
    nz>1 && return three_dimensional_stencil(nkmesh,rlat)
    norm(rlat[3,1:2])<1e-10 || throw(ArgumentError("2D reciprocal vectors must lie in the Cartesian xy plane; rotate the cell before using kmesh[3]=1"))
    
    if nz == 1
        # ===== 2D 情况 =====
        rlat = rlat[1:2, 1:2]
        if type == "non_orthogonal"
            b = Vector{Vector{Float64}}(undef, 6)
            b[1] = rlat * [1/nx, 0]
            b[2] = rlat * [0, 1/ny]
            b[3] = rlat * [-1/nx, 0]
            b[4] = rlat * [0, -1/ny]
            if norm(b[1] + b[2]) < norm(b[1] - b[2])
                b[5] = rlat * [1/nx, 1/ny]
                b[6] = rlat * [-1/nx, -1/ny]
            else
                b[5] = rlat * [1/nx, -1/ny]
                b[6] = rlat * [-1/nx, 1/ny]
            end
            A = zeros(Float64, 3, 6)
            for i in 1:6
                bx, by = b[i][1], b[i][2]
                A[:, i] = [
                    bx^2,
                    by^2,
                    bx * by,
                ]
            end
            c = [1.0, 1.0, 0.0]
            w_b = A \ c
            check = zeros(Float64, 2, 2)
            for i in 1:6
                check += w_b[i] * b[i] * b[i]'
            end
            norm(check-I)<1e-10 || error("Incomplete 2D stencil")
            minimum(w_b)>=-1e-12 || throw(ArgumentError("2D cell/mesh requires a wider positive stencil; use a less skewed reciprocal cell or balanced mesh"))
        elseif type == "orthogonal"
            b = [rlat*[1/nx,0], rlat*[0,1/ny], rlat*[-1/nx,0], rlat*[0,-1/ny]]
            w_b = [1/(2*dot(v,v)) for v in b]
            norm(sum(w_b[i]*b[i]*b[i]' for i in eachindex(b))-I)<1e-10 || error("Incomplete orthogonal stencil")
        end
    end
    
    return b, w_b
end

end # module kmesh
