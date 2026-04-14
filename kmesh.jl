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
        P[μ, μ] = exp(-im * 2π * dot(b, orbital_positions[1:ndim_b, μ]))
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

function get_overlap(
    egvec_vec::Vector{Matrix{ComplexF64}},
    i::Int64,
    j::Int64,
    S_k_dict::Dict{Int64, SparseMatrixCSC{ComplexF64, Int64}},
    orbital_positions::Matrix{Float64},
    b_vector::Vector{Float64}
)
    C_i = egvec_vec[i]
    C_j = egvec_vec[j]

    P_b = phase_b_matrix(b_vector, orbital_positions)
    S_j = S_k_dict[j]

    return C_i' * P_b * S_j * C_j
end

function get_kpoints(
    nkmesh::Vector{Int64},
    rlat::Array{Float64,2},
    egvec_vec::Vector{Matrix{ComplexF64}},
    S_R::Dict{Vector{Int64}, SparseMatrixCSC{ComplexF64, Int64}},
    orbital_positions::Matrix{Float64}
)
    ks = constructmeshkpts(nkmesh)
    nkpts = size(ks, 2)

    S_k_dict = precompute_S_k(S_R, ks)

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

            overlap = get_overlap(
                egvec_vec,
                ik,
                jk,
                S_k_dict,
                orbital_positions,
                b_vectors[j]
            )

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

function get_w_b(nkmesh::Array{Int64,1}, rlat::Array{Float64,2}, type::String)
    nx, ny, nz = nkmesh
    
    if nz == 1
        # ===== 2D 情况 =====
        rlat = rlat[1:2, 1:2]
        if type == "non_orthogonal"
            println("Using 6 neighbors for 2D non-orthogonal lattice.")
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
            println("w_b:", w_b)
            check = zeros(Float64, 2, 2)
            for i in 1:6
                check += w_b[i] * b[i] * b[i]'
            end
            println("check:", check)
        elseif type == "orthogonal"
            error("Orthogonal crystal not supported yet.")
        end
    else
        # ===== 3D 情况 =====
        rlat = rlat[1:3, 1:3]
        if type == "non_orthogonal"
            println("Using 14 neighbors for 3D non-orthogonal lattice.")
            b = Vector{Vector{Float64}}(undef, 14)
            
            # 6 个轴向邻居
            b[1] = rlat * [ 1/nx,    0,    0]
            b[2] = rlat * [   0,  1/ny,    0]
            b[3] = rlat * [   0,    0,  1/nz]
            b[4] = rlat * [-1/nx,    0,    0]
            b[5] = rlat * [   0, -1/ny,    0]
            b[6] = rlat * [   0,    0, -1/nz]
            
            # 8 个对角邻居（从 8 个象限选择最短面对角线）
            # 第1象限 (+,+,+)
            c1 = rlat * [ 1/nx,  1/ny,    0]
            c2 = rlat * [ 1/nx,    0,  1/nz]
            c3 = rlat * [   0,  1/ny,  1/nz]
            b[7] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第2象限 (-,+,+)
            c1 = rlat * [-1/nx,  1/ny,    0]
            c2 = rlat * [-1/nx,    0,  1/nz]
            c3 = rlat * [   0,  1/ny,  1/nz]
            b[8] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第3象限 (-,-,+)
            c1 = rlat * [-1/nx, -1/ny,    0]
            c2 = rlat * [-1/nx,    0,  1/nz]
            c3 = rlat * [   0, -1/ny,  1/nz]
            b[9] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第4象限 (+,-,+)
            c1 = rlat * [ 1/nx, -1/ny,    0]
            c2 = rlat * [ 1/nx,    0,  1/nz]
            c3 = rlat * [   0, -1/ny,  1/nz]
            b[10] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第5象限 (+,+,-)
            c1 = rlat * [ 1/nx,  1/ny,    0]
            c2 = rlat * [ 1/nx,    0, -1/nz]
            c3 = rlat * [   0,  1/ny, -1/nz]
            b[11] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第6象限 (-,+,-)
            c1 = rlat * [-1/nx,  1/ny,    0]
            c2 = rlat * [-1/nx,    0, -1/nz]
            c3 = rlat * [   0,  1/ny, -1/nz]
            b[12] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第7象限 (-,-,-)
            c1 = rlat * [-1/nx, -1/ny,    0]
            c2 = rlat * [-1/nx,    0, -1/nz]
            c3 = rlat * [   0, -1/ny, -1/nz]
            b[13] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 第8象限 (+,-,-)
            c1 = rlat * [ 1/nx, -1/ny,    0]
            c2 = rlat * [ 1/nx,    0, -1/nz]
            c3 = rlat * [   0, -1/ny, -1/nz]
            b[14] = [c1, c2, c3][argmin([norm(c1), norm(c2), norm(c3)])]
            
            # 构造系数矩阵并求解权重
            A = zeros(Float64, 6, 14)
            for i in 1:14
                bx, by, bz = b[i]
                A[:, i] = [bx^2, by^2, bz^2, bx*by, bx*bz, by*bz]
            end
            c = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
            w_b = A \ c
            
            println("w_b:", w_b)
            
            # 验证
            check = zeros(Float64, 3, 3)
            for i in 1:14
                check += w_b[i] * b[i] * b[i]'
            end
            println("Verification (should be ~I(3)):")
            println(check)
            
        elseif type == "orthogonal"
            error("3D orthogonal crystal not supported yet.")
        end
    end
    
    return b, w_b
end

end # module kmesh