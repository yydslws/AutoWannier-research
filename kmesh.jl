module kmesh

using LinearAlgebra
using SparseArrays
using SHA
import JSON, HDF5

export KPoints
export constructmeshkpts, get_kpoints, precompute_S_k
export k_chunks, foreach_k, is_hermitian_R_dict, mul_adjoint_csc_sum!

"""Contiguous index chunks over 1:nk, at most one per Julia thread (a single chunk when single-threaded)."""
function k_chunks(nk::Int)
    nt = Threads.nthreads()
    (nt <= 1 || nk <= 1) && return UnitRange{Int}[1:max(nk, 0)]
    return collect(Iterators.partition(1:nk, cld(nk, min(nt, nk))))
end

"""Call f(ik, c) for every ik in 1:nk, where c is the chunk index from k_chunks(nk).
Chunks run as separate tasks; f may write only ik-local data or buffers owned by chunk c.
With one thread this is the plain serial loop in index order."""
function foreach_k(f::F, nk::Int) where {F}
    nt = Threads.nthreads()
    if nt <= 1 || nk <= 1
        for ik in 1:nk
            f(ik, 1)
        end
    else
        nch = min(nt, nk)
        csz = cld(nk, nch)
        actual_ch = cld(nk, csz)
        @sync for c in 1:actual_ch
            lo = (c - 1) * csz + 1
            hi = min(c * csz, nk)
            Threads.@spawn for ik in lo:hi
                f(ik, c)
            end
        end
    end
    return nothing
end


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
    phases = transpose(view(orbital_positions, 1:length(b), :)) * b
    return Diagonal(cis.(-phases))
end

function _csc_is_adjoint(A::SparseMatrixCSC, B::SparseMatrixCSC, tol::Float64)
    size(A) == size(B) || return false
    m, n = size(A)
    m == n || return false
    cursor = copy(B.colptr)
    rvA = rowvals(A); nzA = nonzeros(A)
    rvB = rowvals(B); nzB = nonzeros(B)
    @inbounds for c in 1:n
        for idx in nzrange(A, c)
            vA = nzA[idx]
            abs(vA) <= tol && continue
            r = rvA[idx]
            q = cursor[r]
            q_end = B.colptr[r + 1]
            while q < q_end && rvB[q] < c
                abs(nzB[q]) <= tol || return false
                q += 1
            end
            if q < q_end && rvB[q] == c
                abs(vA - conj(nzB[q])) <= tol || return false
                cursor[r] = q + 1
            else
                return false
            end
        end
    end
    @inbounds for r in 1:n
        for q in cursor[r]:(B.colptr[r + 1] - 1)
            abs(nzB[q]) <= tol || return false
        end
    end
    return true
end

"""Return true iff S(-R) == S(R)' within `tol` for every R in `S_R` (O(nnz), O(n) scratch).
When true, sum_R exp(i 2π k·R) S(R) is already Hermitian, eliminating the redundant second
adjoint SpMM in midpoint overlaps and lazy S(k)*C products."""
function is_hermitian_R_dict(S_R::AbstractDict; tol::Float64=1e-12)
    isempty(S_R) && return true
    seen = Set{Vector{Int}}()
    for (R, A) in S_R
        R in seen && continue
        mR = -R
        haskey(S_R, mR) || return false
        B = S_R[mR]
        if A isa SparseMatrixCSC && B isa SparseMatrixCSC
            _csc_is_adjoint(A, B, tol) || return false
        else
            size(A) == size(B) || return false
            maximum(abs, A - B'; init=0.0) <= tol || return false
        end
        push!(seen, R)
        push!(seen, mR)
    end
    return true
end

function _phase_b_vec(b_vector::AbstractVector{Float64}, orbital_positions::Matrix{Float64})
    dim = length(b_vector)
    n = size(orbital_positions, 2)
    ph = Vector{ComplexF64}(undef, n)
    if dim == 2
        b1, b2 = b_vector[1], b_vector[2]
        @inbounds for μ in 1:n
            ph[μ] = cis(-0.5 * (orbital_positions[1, μ] * b1 + orbital_positions[2, μ] * b2))
        end
    elseif dim == 3
        b1, b2, b3 = b_vector[1], b_vector[2], b_vector[3]
        @inbounds for μ in 1:n
            ph[μ] = cis(-0.5 * (orbital_positions[1, μ] * b1 + orbital_positions[2, μ] * b2 + orbital_positions[3, μ] * b3))
        end
    else
        @inbounds for μ in 1:n
            s = 0.0
            for d in 1:dim
                s += orbital_positions[d, μ] * b_vector[d]
            end
            ph[μ] = cis(-0.5 * s)
        end
    end
    return ph
end

# Pure-real-FMA cache-friendly adjoint CSC SpMM:
# Y_f (2*nb x n, Float64 interleaved re/im) += ph * (X_f * S)
# Reads S (CSC) exactly once per R-block instead of nb times, keeping z_col in L1 registers.
function _mul_adjoint_real_csc_flat!(Y_f::Matrix{Float64}, X_f::Matrix{Float64},
                                     S::SparseMatrixCSC{Float64, Int}, ph::ComplexF64,
                                     z_col::Vector{Float64})
    nb2, n = size(X_f)
    nb = nb2 >> 1
    rv = rowvals(S)
    nz = nonzeros(S)
    phr = real(ph); phi = imag(ph)
    @inbounds for j in 1:n
        r_rng = nzrange(S, j)
        isempty(r_rng) && continue
        @simd for i in 1:nb2
            z_col[i] = 0.0
        end
        for p in r_rng
            r = rv[p]
            a = nz[p]
            @simd for i in 1:nb2
                z_col[i] += a * X_f[i, r]
            end
        end
        @simd for i in 1:nb
            ir = 2i - 1
            ii = 2i
            zr = z_col[ir]
            zi = z_col[ii]
            Y_f[ir, j] += phr * zr - phi * zi
            Y_f[ii, j] += phr * zi + phi * zr
        end
    end
    return Y_f
end

function _mul_adjoint_complex_csc!(Y_T::Matrix{ComplexF64}, X_T::Matrix{ComplexF64},
                                   S::SparseMatrixCSC{ComplexF64, Int}, ph::ComplexF64)
    nb, n = size(X_T)
    rv = rowvals(S)
    nz = nonzeros(S)
    @inbounds for j in 1:n
        for p in nzrange(S, j)
            r = rv[p]
            s_val = ph * nz[p]
            @simd for i in 1:nb
                Y_T[i, j] += s_val * X_T[i, r]
            end
        end
    end
    return Y_T
end

"""Compute Y_T = X_T * S(k) where S(k) = sum_R cis(2pi k.R) S_R (Hermitian when symR=true),
returning an (nb x n_ao) ComplexF64 matrix. Uses pure-real-FMA row-contiguous CSC accumulation
when all S_R blocks are real Float64 sparse matrices, reading S_R once instead of nb times."""
function mul_adjoint_csc_sum!(X_T::Matrix{ComplexF64}, S_R::AbstractDict,
                              k1::Float64, k2::Float64, k3::Float64, symR::Bool)
    nb, n = size(X_T)
    if symR && !isempty(S_R) && all(v -> v isa SparseMatrixCSC{Float64, Int}, values(S_R))
        nb2 = 2 * nb
        X_f = Matrix{Float64}(undef, nb2, n)
        @inbounds for j in 1:n, i in 1:nb
            v = X_T[i, j]
            X_f[2i - 1, j] = real(v)
            X_f[2i, j] = imag(v)
        end
        Y_f = zeros(Float64, nb2, n)
        z_col = zeros(Float64, nb2)
        for (r, blk) in S_R
            ph = cis(2π * (k1 * r[1] + k2 * r[2] + k3 * r[3]))
            _mul_adjoint_real_csc_flat!(Y_f, X_f, blk, ph, z_col)
        end
        Y_T = Matrix{ComplexF64}(undef, nb, n)
        @inbounds for j in 1:n, i in 1:nb
            Y_T[i, j] = ComplexF64(Y_f[2i - 1, j], Y_f[2i, j])
        end
        return Y_T
    elseif symR && !isempty(S_R) && all(v -> v isa SparseMatrixCSC{ComplexF64, Int}, values(S_R))
        Y_T = zeros(ComplexF64, nb, n)
        for (r, blk) in S_R
            ph = cis(2π * (k1 * r[1] + k2 * r[2] + k3 * r[3]))
            _mul_adjoint_complex_csc!(Y_T, X_T, blk, ph)
        end
        return Y_T
    else
        # Fallback: compute (S(k) * X_T')' via standard mul!
        C_in = Matrix{ComplexF64}(X_T')
        Y = zeros(ComplexF64, n, nb)
        if symR
            for (r, blk) in S_R
                ph = cis(2π * (k1 * r[1] + k2 * r[2] + k3 * r[3]))
                mul!(Y, blk, C_in, ph, one(ComplexF64))
            end
        else
            for (r, blk) in S_R
                ph = cis(2π * (k1 * r[1] + k2 * r[2] + k3 * r[3]))
                mul!(Y, blk, C_in, 0.5 * ph, one(ComplexF64))
                mul!(Y, adjoint(blk), C_in, 0.5 * conj(ph), one(ComplexF64))
            end
        end
        return Matrix{ComplexF64}(Y')
    end
end

function precompute_S_k(
    S_R::Dict{Vector{Int64}, <:SparseMatrixCSC},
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
                     orbital_positions, b_vector;
                     symR::Union{Nothing,Bool}=nothing,
                     ph_b::Union{Nothing,Vector{ComplexF64}}=nothing,
                     Vj_buf::Union{Nothing,Matrix{ComplexF64}}=nothing,
                     Y_buf::Union{Nothing,Matrix{ComplexF64}}=nothing)
    dim = length(b_vector)
    delta = rlat[1:dim, 1:dim] \ b_vector
    mid1 = ks[1, i] + (dim >= 1 ? 0.5 * delta[1] : 0.0)
    mid2 = ks[2, i] + (dim >= 2 ? 0.5 * delta[2] : 0.0)
    mid3 = ks[3, i] + (dim >= 3 ? 0.5 * delta[3] : 0.0)
    phv = ph_b === nothing ? _phase_b_vec(b_vector, orbital_positions) : ph_b
    Cj = egvec_vec[j]
    Ci = egvec_vec[i]
    n_ao, nb = size(Cj)
    Vj = (Vj_buf !== nothing && size(Vj_buf) == (n_ao, nb)) ? Vj_buf : Matrix{ComplexF64}(undef, n_ao, nb)
    Y  = (Y_buf  !== nothing && size(Y_buf)  == (n_ao, nb)) ? Y_buf  : Matrix{ComplexF64}(undef, n_ao, nb)
    @inbounds for col in 1:nb, row in 1:n_ao
        Vj[row, col] = phv[row] * Cj[row, col]
    end
    fill!(Y, zero(ComplexF64))
    is_sym = symR === nothing ? is_hermitian_R_dict(S_R) : symR
    if is_sym && n_ao >= 256 && nb >= 8 && !isempty(S_R) &&
       all(v -> v isa SparseMatrixCSC{Float64, Int}, values(S_R))
        # M = (conj(phv) .* Ci)' * S(mid) * (phv .* Cj) = (X_T * S(mid)) * Vj
        # where X_T[c, r] = phv[r] * conj(Ci[r, c]). Reads S_R once instead of nb times.
        nb_i = size(Ci, 2)
        X_T = Matrix{ComplexF64}(undef, nb_i, n_ao)
        @inbounds for row in 1:n_ao
            p = phv[row]
            for col in 1:nb_i
                X_T[col, row] = p * conj(Ci[row, col])
            end
        end
        Y_T = mul_adjoint_csc_sum!(X_T, S_R, mid1, mid2, mid3, true)
        return Y_T * Vj
    end
    if is_sym
        for (R, block) in S_R
            ph = cis(2π * (mid1 * R[1] + mid2 * R[2] + mid3 * R[3]))
            mul!(Y, block, Vj, ph, one(ComplexF64))
        end
    else
        for (R, block) in S_R
            ph = cis(2π * (mid1 * R[1] + mid2 * R[2] + mid3 * R[3]))
            mul!(Y, block, Vj, 0.5 * ph, one(ComplexF64))
            mul!(Y, adjoint(block), Vj, 0.5 * conj(ph), one(ComplexF64))
        end
    end
    # Reuse Vj buffer for (P' * egvec_vec[i]) so peak memory stays 2x(n_ao, nb) instead of 3x.
    if size(Ci) == (n_ao, nb)
        @inbounds for col in 1:nb, row in 1:n_ao
            Vj[row, col] = conj(phv[row]) * Ci[row, col]
        end
        return Vj' * Y
    else
        Vi = Matrix{ComplexF64}(undef, size(Ci))
        @inbounds for col in axes(Ci, 2), row in 1:n_ao
            Vi[row, col] = conj(phv[row]) * Ci[row, col]
        end
        return Vi' * Y
    end
end

"""Exact finite-b AO overlaps I_R(b) = <phi_mu,0|exp(-i b.r)|phi_nu,R> from OpenMX PAOs
(tools/exact_overlaps.py), one Dict R => dense matrix per entry of `b_vectors`.
Only the half of the b-vectors with a positive leading component is integrated; I_R(-b) = conj(I_R(b))
for real orbitals. Results are cached on disk under `cache_dir`, keyed by the input files, the
OpenMX input, the b-vectors and the quadrature."""
function _spin_lift_sparse(M::SparseMatrixCSC{T,Int}, sc) where {T}
    off = cumsum(vcat(0, sc)); n = off[end]
    atom_of = Vector{Int}(undef, n)
    loc_of = Vector{Int}(undef, n)
    for a in eachindex(sc)
        for p in 1:sc[a]
            idx = off[a] + p
            atom_of[idx] = a
            loc_of[idx] = p
        end
    end
    I0, J0, V0 = findnz(M)
    nnz0 = length(V0)
    I1 = Vector{Int}(undef, 2 * nnz0)
    J1 = Vector{Int}(undef, 2 * nnz0)
    V1 = Vector{T}(undef, 2 * nnz0)
    @inbounds for k in 1:nnz0
        i0, j0, v = I0[k], J0[k], V0[k]
        ai, aj = atom_of[i0], atom_of[j0]
        li, lj = loc_of[i0], loc_of[j0]
        ni, nj = sc[ai], sc[aj]
        oi, oj = 2 * off[ai], 2 * off[aj]
        I1[2k - 1] = oi + li;      J1[2k - 1] = oj + lj;      V1[2k - 1] = v
        I1[2k]     = oi + ni + li; J1[2k]     = oj + nj + lj; V1[2k]     = v
    end
    return sparse(I1, J1, V1, 2n, 2n)
end

function _read_exact_csr_blocks(h5, n_reps::Int; read_I::Bool=true, read_X::Bool=true, read_Q::Bool=false)
    HDF5.h5open(h5, "r") do f
        n_ao = Int(HDF5.read_attribute(f, "n_ao"))
        # Python (n_blocks, 5) -> Julia (5, n_blocks)
        pairs = HDF5.read(f, "atom_pairs")
        bounds = HDF5.read(f, "chunk_boundaries")
        shapes = HDF5.read(f, "chunk_shapes")
        n_blocks = size(pairs, 2)
        # Reconstruct atom orbital offsets from unique atom indices & chunk_shapes
        max_atom = 0
        for b in 1:n_blocks
            max_atom = max(max_atom, Int(pairs[4, b]) + 1, Int(pairs[5, b]) + 1)
        end
        counts = zeros(Int, max_atom)
        for b in 1:n_blocks
            i = Int(pairs[4, b]) + 1; j = Int(pairs[5, b]) + 1
            counts[i] = Int(shapes[1, b]); counts[j] = Int(shapes[2, b])
        end
        off = cumsum(vcat(0, counts))
        # Group block indices by R vector
        r_groups = Dict{Vector{Int}, Vector{Int}}()
        for b in 1:n_blocks
            rv = Int[Int(pairs[1, b]), Int(pairs[2, b]), Int(pairs[3, b])]
            push!(get!(r_groups, rv, Int[]), b)
        end
        function assemble_plane(entries_vec)
            out_dict = Dict{Vector{Int}, SparseMatrixCSC{ComplexF64, Int}}()
            for (rv, blks) in r_groups
                Is = Int[]; Js = Int[]; Vs = ComplexF64[]
                for b in blks
                    i = Int(pairs[4, b]) + 1; j = Int(pairs[5, b]) + 1
                    ni = Int(shapes[1, b]); nj = Int(shapes[2, b])
                    r0 = Int(bounds[b]) + 1
                    oi = off[i]; oj = off[j]
                    # Python row-major (ni, nj): flat idx (p-1)*nj + q
                    idx = r0
                    @inbounds for p in 1:ni, q in 1:nj
                        v = entries_vec[idx]
                        idx += 1
                        if v != 0
                            push!(Is, oi + p); push!(Js, oj + q); push!(Vs, ComplexF64(v))
                        end
                    end
                end
                out_dict[rv] = sparse(Is, Js, Vs, n_ao, n_ao)
            end
            return out_dict
        end
        I_blocks = if read_I && n_reps > 0
            Ire = HDF5.read(f, "I_entries_re") # (nnz, nb) in Julia
            Iim = HDF5.read(f, "I_entries_im")
            [assemble_plane(complex.(view(Ire, :, q), view(Iim, :, q))) for q in 1:n_reps]
        else
            Dict{Vector{Int}, SparseMatrixCSC{ComplexF64, Int}}[]
        end
        X_blocks = if read_X
            Xe = HDF5.read(f, "X_entries") # (nnz, 3) in Julia
            Tuple(assemble_plane(view(Xe, :, a)) for a in 1:3)
        else
            nothing
        end
        Q_blocks = if read_Q && haskey(f, "Q_entries")
            Qe = HDF5.read(f, "Q_entries") # (nnz, 6) in Julia
            Tuple(assemble_plane(view(Qe, :, a)) for a in 1:6)
        else
            nothing
        end
        return I_blocks, X_blocks, Q_blocks
    end
end

function exact_pao_blocks(deeph_dir, openmx_dat, b_vectors; cache_dir=nothing,
                          quality=(100, 60, 32), python=get(ENV, "AW_PYTHON", "python3"), position::Bool=false,
                          spin_counts=nothing, sparse_csr::Bool=false, quadrupole::Bool=false,
                          pure_geometry::Bool=false)
    canon(b) = (s = findfirst(x -> abs(x) > 1e-12, b); isnothing(s) || b[s] > 0 ? (copy(b), 1) : (-b, -1))
    reps = Vector{Vector{Float64}}(); which = Tuple{Int,Int}[]
    for b in b_vectors
        b3 = zeros(3); b3[1:length(b)] .= b          # 1D / 2D stencils carry 1 / 2 components
        c, sgn = canon(b3)
        r = findfirst(x -> norm(x - c) < 1e-10, reps)
        isnothing(r) && (push!(reps, c); r = length(reps))
        push!(which, (r, sgn))
    end
    fmt_tag = sparse_csr ? "csr" : "dense"
    stamp = join([string(f, ":", filesize(joinpath(deeph_dir, f)), ":", mtime(joinpath(deeph_dir, f)))
                  for f in ("overlaps.h5", "lat.dat", "site_positions.dat", "orbital_types.dat", "overlap.h5", "POSCAR", "info.json")
                  if isfile(joinpath(deeph_dir, f))], "|")
    key = bytes2hex(sha256(join((realpath(deeph_dir), stamp, realpath(openmx_dat), string(quality), fmt_tag,
                                 quadrupole ? "q1" : "q0", pure_geometry ? "g1" : "g0",
                                 join([join(round.(b; digits=10), ",") for b in reps], ";")), "#")))[1:24]
    dir = isnothing(cache_dir) ? mktempdir() : cache_dir
    mkpath(dir)
    h5 = joinpath(dir, "exact_pao_" * key * ".h5")
    if isfile(h5)
        valid = HDF5.h5open(h5, "r") do f
            sparse_csr ? (haskey(f, "X_entries") && (!quadrupole || haskey(f, "Q_entries"))) :
                         (haskey(f, "X") && (!quadrupole || haskey(f, "Q")))
        end
        valid || rm(h5)
    end
    if !isfile(h5)
        bj = joinpath(dir, "exact_pao_" * key * "_b.json")
        open(io -> JSON.print(io, reps), bj, "w")
        tool = normpath(joinpath(@__DIR__, "tools", "exact_overlaps.py"))
        tmp = h5 * ".tmp.h5"
        extra_flags = String["--format", fmt_tag]
        quadrupole && push!(extra_flags, "--quadrupole")
        pure_geometry && push!(extra_flags, "--pure-geometry")
        # Retry once on a finer grid if the b = 0 audit fails (large PAO cutoffs such as Y10.0 need it).
        ok = false
        for q in (collect(quality), [2 * quality[1], 2 * quality[2], max(48, quality[3])])
            cmd = `$python $tool $deeph_dir $openmx_dat $bj $tmp --quality $q --workers $(max(1, Sys.CPU_THREADS - 1)) $extra_flags`
            ok = success(run(ignorestatus(cmd)))
            ok && break
        end
        ok || error("exact_overlaps.py failed (b = 0 audit) at both quadrature levels for $deeph_dir")
        mv(tmp, h5; force=true)
        isfile(tmp[1:end-3] * ".json") && mv(tmp[1:end-3] * ".json", h5[1:end-3] * ".json"; force=true)
    end
    if sparse_csr
        I_reps, X, Q = _read_exact_csr_blocks(h5, length(reps); read_I=!isempty(reps), read_X=position, read_Q=quadrupole)
        out = [sgn > 0 ? I_reps[r] : Dict(R => conj.(M) for (R, M) in I_reps[r]) for (r, sgn) in which]
        if !isnothing(spin_counts)
            out = [Dict(R => _spin_lift_sparse(M, spin_counts) for (R, M) in blk) for blk in out]
            if position && !isnothing(X)
                X = Tuple(Dict(R => _spin_lift_sparse(M, spin_counts) for (R, M) in Xa) for Xa in X)
            end
            if quadrupole && !isnothing(Q)
                Q = Tuple(Dict(R => _spin_lift_sparse(M, spin_counts) for (R, M) in Qa) for Qa in Q)
            end
        end
        quadrupole && return (position ? (out, X, Q) : (out, Q))
        position || return out
        return out, X
    end
    Rs, Ire, Iim = HDF5.h5open(h5, "r") do f
        HDF5.read(f, "R"), HDF5.read(f, "I_re"), HDF5.read(f, "I_im")
    end
    # HDF5.jl reverses the axes of the python array (nb, nR, n, n) -> (n, n, nR, nb); undo the n x n transpose.
    blocks = [Dict{Vector{Int},Matrix{ComplexF64}}(Vector{Int}(Rs[:, r]) => Matrix(transpose(complex.(Ire[:, :, r, q], Iim[:, :, r, q])))
                                                for r in 1:size(Rs, 2)) for q in 1:length(reps)]
    out = [sgn > 0 ? blocks[r] : Dict(R => conj.(M) for (R, M) in blocks[r]) for (r, sgn) in which]
    if !isnothing(spin_counts)   # spinor (SOC) basis: spin-diagonal, atom-local [up; dn] blocks as in solver_inputs
        out = [Dict(R => _spin_lift(M, spin_counts) for (R, M) in blk) for blk in out]
    end
    position || return out
    X = _read_exact_position(h5)
    isnothing(spin_counts) || (X = Tuple(Dict(R => _spin_lift_sparse(M, spin_counts) for (R, M) in Xa) for Xa in X))
    return out, X
end

"""Spatial n x n AO matrix -> 2n x 2n spinor matrix with atom-local [up; dn] blocks (spin-diagonal)."""
function _spin_lift(M::AbstractMatrix, sc)
    off = cumsum(vcat(0, sc)); n = off[end]
    out = zeros(eltype(M), 2n, 2n)
    for i in eachindex(sc), j in eachindex(sc)
        blk = M[off[i]+1:off[i+1], off[j]+1:off[j+1]]
        oi, oj, ni, nj = 2off[i], 2off[j], sc[i], sc[j]
        out[oi+1:oi+ni, oj+1:oj+nj] .= blk
        out[oi+ni+1:oi+2ni, oj+nj+1:oj+2nj] .= blk
    end
    return out
end

"""PAO position matrix X_a(R) = <phi_mu,0| r_a |phi_nu,R> (absolute r, Angstrom) from an exact_pao cache file,
in the format of DeepH position_matrix.h5 blocks (one Dict R => sparse matrix per Cartesian axis)."""
function _read_exact_position(h5)
    Rs, X = HDF5.h5open(f -> (HDF5.read(f, "R"), HDF5.read(f, "X")), h5, "r")
    # python (3, nR, n, n) -> julia (n, n, nR, 3) with transposed n x n
    return Tuple(Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(Vector{Int}(Rs[:, r]) => sparse(ComplexF64.(transpose(X[:, :, r, a])))
                                                             for r in 1:size(Rs, 2)) for a in 1:3)
end

"""Finite-difference b-vectors and weights used by get_kpoints for this mesh and reciprocal cell."""
function stencil(nkmesh::Vector{Int64}, rlat::Array{Float64,2})
    n_active = count(>(1), nkmesh)
    type = if n_active == 1
        "1d"
    elseif nkmesh[3] == 1
        abs(dot(rlat[:, 1], rlat[:, 2])) > 1e-10 ? "non_orthogonal" : "orthogonal"
    else
        all(abs(dot(rlat[:, a], rlat[:, b])) < 1e-10 for (a, b) in ((1, 2), (1, 3), (2, 3))) ? "orthogonal" : "non_orthogonal"
    end
    return get_w_b(nkmesh, rlat, type)
end

"""Exact M(k,b) = C_k' [sum_R e^{i(k+b).R} I_R(b)] C_{k+b} (k + b unwrapped, lattice gauge)."""
function exact_overlap(egvec_vec, i, j, I_b, ks, rlat, b_vector)
    dim = length(b_vector)
    kfull = copy(ks[:, i]); kfull[1:dim] .+= rlat[1:dim, 1:dim] \ b_vector
    Vj = egvec_vec[j]
    Y = zeros(ComplexF64, size(egvec_vec[i], 1), size(Vj, 2))
    for (R, blk) in I_b
        mul!(Y, blk, Vj, cis(2π * dot(kfull, R)), one(ComplexF64))
    end
    return egvec_vec[i]' * Y
end

function get_kpoints(
    nkmesh::Vector{Int64},
    rlat::Array{Float64,2},
    egvec_vec::Vector{Matrix{ComplexF64}},
    S_R::Dict{Vector{Int64}, <:SparseMatrixCSC},
    orbital_positions::Matrix{Float64}; config=Dict(), deeph_dir=nothing
)
    mode=get(config,"overlap_mode","midpoint")
    mode in ("midpoint", "exact_pao") || error("overlap_mode must be midpoint or exact_pao")
    ks = constructmeshkpts(nkmesh)
    nkpts = size(ks, 2)

    # 判断维度和晶格类型
    n_active = count(>(1), nkmesh)
    nz = nkmesh[3]
    if n_active == 1
        nn = 2
        type = "1d"
    elseif nz == 1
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

    b_vectors, weights = stencil(nkmesh, rlat)
    nn = length(b_vectors)

    # Precompute target k-indices and exact opposite b-vector pairs so each undirected
    # midpoint overlap edge is evaluated once via reciprocity M(k+b, -b) = M(k, b)'.
    jk_mat = Matrix{Int}(undef, nkpts, nn)
    for ik in 1:nkpts, j in 1:nn
        k_target = length(b_vectors[j]) == 2 ? (rlat[1:2, 1:2] * ks[:, ik][1:2] + b_vectors[j]) :
                                               (rlat[1:3, 1:3] * ks[:, ik][1:3] + b_vectors[j])
        jk_mat[ik, j] = get_k_index_from_k(ks, k_target, rlat)
    end
    opp = zeros(Int, nn)
    for j in 1:nn
        for j2 in 1:nn
            if norm(b_vectors[j] + b_vectors[j2]) < 1e-8
                opp[j] = j2
                break
            end
        end
    end
    tasks = Tuple{Int,Int,Int,Int}[]
    for ik in 1:nkpts, j in 1:nn
        jk = jk_mat[ik, j]
        oj = opp[j]
        if oj == 0 || ik < jk || (ik == jk && j <= oj)
            push!(tasks, (ik, j, jk, oj))
        end
    end
    ov_mat = Matrix{Matrix{ComplexF64}}(undef, nkpts, nn)
    I_exact = mode == "exact_pao" ?
        exact_pao_blocks(deeph_dir, config["exact_pao_openmx"], b_vectors;
                         cache_dir=get(config, "exact_pao_cache", nothing), spin_counts=get(config, "exact_pao_spin_counts", nothing),
                         quality=Tuple(get(config, "exact_pao_quality", [100, 60, 32])),
                         sparse_csr=(size(egvec_vec[1], 1) > 256 || Bool(get(config, "exact_pao_sparse_csr", false)))) : nothing
    symR = isnothing(I_exact) ? is_hermitian_R_dict(S_R) : false
    ph_b_list = isnothing(I_exact) ? [_phase_b_vec(b_vectors[j], orbital_positions) for j in 1:nn] : nothing
    nchunks = length(k_chunks(length(tasks)))
    n_ao0, nb0 = size(egvec_vec[1])
    Vj_bufs = isnothing(I_exact) ? [Matrix{ComplexF64}(undef, n_ao0, nb0) for _ in 1:nchunks] : nothing
    Y_bufs  = isnothing(I_exact) ? [Matrix{ComplexF64}(undef, n_ao0, nb0) for _ in 1:nchunks] : nothing
    foreach_k(length(tasks)) do t, c
        ik, j, jk, oj = tasks[t]
        M = isnothing(I_exact) ? get_overlap(egvec_vec, ik, jk, S_R, ks, rlat, orbital_positions, b_vectors[j];
                                             symR=symR, ph_b=ph_b_list[j], Vj_buf=Vj_bufs[c], Y_buf=Y_bufs[c]) :
                                 exact_overlap(egvec_vec, ik, jk, I_exact[j], ks, rlat, b_vectors[j])
        ov_mat[ik, j] = M
        if oj > 0 && !(ik == jk && j == oj)
            ov_mat[jk, oj] = Matrix(M')
        end
    end
    kpoints = KPoints(undef, nkpts)
    for ik in 1:nkpts
        neighbors = Neighbors(undef, nn)
        for j in 1:nn
            neighbors[j] = Neighbor(jk_mat[ik, j], b_vectors[j], weights[j], ov_mat[ik, j])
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

function kmesh_connected(mesh::AbstractVector{<:Integer}, steps::Vector{Vector{Int}})
    nx, ny, nz = Int(mesh[1]), Int(mesh[2]), Int(mesh[3])
    visited = falses(nx, ny, nz)
    q = [(0, 0, 0)]
    visited[1, 1, 1] = true
    head = 1
    while head <= length(q)
        x, y, z = q[head]; head += 1
        for s in steps
            for sgn in (1, -1)
                nx2 = mod(x + sgn * s[1], nx)
                ny2 = mod(y + sgn * s[2], ny)
                nz2 = mod(z + sgn * s[3], nz)
                if !visited[nx2 + 1, ny2 + 1, nz2 + 1]
                    visited[nx2 + 1, ny2 + 1, nz2 + 1] = true
                    push!(q, (nx2, ny2, nz2))
                end
            end
        end
    end
    return length(q) == nx * ny * nz
end

# Small Lawson-Hanson active-set solve: stencil weights must be nonnegative.
function nonnegative_stencil_try(A, c; tol=1e-12)
    x = zeros(size(A, 2)); passive = falses(length(x))
    for _ in 1:20 * max(1, length(x))^2
        residual = c - A * x; gradient = A' * residual
        norm(residual) < tol && return x, true
        candidates = findall((.!passive) .& (gradient .> tol))
        isempty(candidates) && break
        passive[candidates[argmax(gradient[candidates])]] = true
        while true
            z = zeros(length(x)); z[passive] = A[:, passive] \ c
            all(z[passive] .> 0) && (x = z; break)
            bad = findall(passive .& (z .<= 0))
            alpha = minimum(x[i] / (x[i] - z[i]) for i in bad)
            x .+= alpha .* (z - x)
            passive[x .<= tol] .= false
        end
    end
    return x, norm(A * x - c) < 1e-9
end

function nonnegative_stencil(A, c; tol=1e-12)
    x, ok = nonnegative_stencil_try(A, c; tol=tol)
    ok || error("No complete nonnegative 3D stencil; use a less skewed reciprocal cell")
    return x
end

# Skewed reciprocal cells (e.g. AlRe2) or anisotropic meshes need b-vectors beyond the 26 nearest
# grid steps for a complete nonnegative stencil, as in Wannier90's shell search. Widen the step range
# until a complete, connected stencil is found.
function three_dimensional_stencil(mesh, B; max_range::Int=4)
    for r in 1:max_range
        res = three_dimensional_stencil_range(mesh, B, r)
        isnothing(res) || return res
    end
    error("No complete connected nonnegative 3D stencil within $(max_range) grid steps; use a less skewed reciprocal cell")
end

function three_dimensional_stencil_range(mesh, B, r::Int)
    c = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    int_steps = [collect(t) for t in Iterators.product(-r:r, -r:r, -r:r)
                 if any(!iszero, t) && first(filter(!iszero, collect(t))) > 0 &&
                    (r == 1 || all(abs(t[ax]) <= max(1, (Int(mesh[ax]) - 1) ÷ 2) for ax in 1:3))]
    isempty(int_steps) && return nothing
    vectors = [B * (Float64.(t) ./ mesh) for t in int_steps]
    lens = [norm(v) for v in vectors]
    perm = sortperm(lens)
    if r > 1 && length(perm) > 64
        perm = perm[1:64]
    end
    int_steps = int_steps[perm]; vectors = vectors[perm]; lens = lens[perm]

    # Group into equal-length shells (shortest first, preserving crystal symmetry).
    shells = Vector{Vector{Int}}()
    for i in eachindex(lens)
        if isempty(shells) || abs(lens[i] - lens[shells[end][1]]) > 1e-5 * max(1.0, lens[i])
            push!(shells, [i])
        else
            push!(shells[end], i)
        end
    end
    pair_col(v) = [2v[1]^2, 2v[2]^2, 2v[3]^2, 2v[1]*v[2], 2v[1]*v[3], 2v[2]*v[3]]

    # Pass 1: shortest shells with one equal positive weight per symmetry shell,
    # requiring both tensor completeness and full k-mesh connectivity.
    for ns in 1:length(shells)
        active_shells = shells[1:ns]
        A_s = hcat([sum(pair_col(vectors[i]) for i in sh) for sh in active_shells]...)
        ws, ok = nonnegative_stencil_try(A_s, c)
        if ok
            used_shells = findall(w -> w > 1e-14, ws)
            used_ids = vcat([active_shells[s] for s in used_shells]...)
            if kmesh_connected(mesh, int_steps[used_ids])
                b = Vector{Vector{Float64}}(); w = Float64[]
                for s in used_shells, i in active_shells[s]
                    push!(b, vectors[i]); push!(w, ws[s])
                    push!(b, -vectors[i]); push!(w, ws[s])
                end
                norm(sum(w[i] * b[i] * b[i]' for i in eachindex(b)) - I) < 1e-9 || error("Incomplete 3D stencil")
                return b, w
            end
        end
    end

    # Pass 2: individual pairs incrementally by shortest shell (for low-symmetry cells),
    # with column scaling so shorter vectors have priority, requiring connectivity.
    for ns in 1:length(shells)
        ids = vcat(shells[1:ns]...)
        A = hcat([pair_col(vectors[i]) for i in ids]...)
        sc = [1.0 / max(lens[i]^2, 1e-12) for i in ids]
        xs, ok = nonnegative_stencil_try(A .* transpose(sc), c)
        ws = xs .* sc
        if ok
            used = findall(w -> w > 1e-14, ws)
            used_ids = ids[used]
            if kmesh_connected(mesh, int_steps[used_ids])
                b = vcat([vectors[i] for i in used_ids], [-vectors[i] for i in used_ids])
                w = vcat(ws[used], ws[used])
                norm(sum(w[i] * b[i] * b[i]' for i in eachindex(b)) - I) < 1e-9 || error("Incomplete 3D stencil")
                return b, w
            end
        end
    end
    return nothing
end

function get_w_b(nkmesh::Array{Int64,1}, rlat::Array{Float64,2}, type::String)
    all(nkmesh .> 0) || throw(ArgumentError("kmesh entries must be positive"))
    if count(>(1), nkmesh) == 1
        ax = findfirst(>(1), nkmesh)
        b1 = Vector{Float64}(rlat[:, ax] ./ nkmesh[ax])
        w = 1.0 / (2.0 * dot(b1, b1))
        return [b1, -b1], [w, w]
    end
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
