# Standard Wannier90 deliverables export: write_tb, write_centres_xyz, write_spin_outputs/.spn, materialize & kpath overlay.

function _bloch_pos_sparse(blocks::Dict{Vector{Int}, <:SparseMatrixCSC}, k)
    first_val = first(values(blocks))
    n = size(first_val, 1)
    acc = spzeros(ComplexF64, n, n)
    for (r, v) in blocks
        acc = acc + cis(2π * dot(k, r)) * v
    end
    return acc
end

"""Exact polar-unitary matrix logarithm L = log(U_M) where U_M = M (M'M)^(-1/2).
Uses SVD + Schur decomposition (exact anti-Hermitian to machine precision, strips positive-definite
quantum-metric shrinkage exp(-1/2 b^2 g) from both diagonal and off-diagonal Berry connection terms)."""
function _unitary_polar_log(M::AbstractMatrix{ComplexF64})
    F = svd(M)
    U_M = F.U * F.Vt
    S_schur = schur(U_M)
    Z = S_schur.Z
    vals = diag(S_schur.T)
    L = Z * (Diagonal(im .* angle.(vals)) * Z')
    return 0.5 .* (L .- L'), minimum(F.S)
end

function _apply_bloch_rpos_taylor(S_R::Dict{Vector{Int}, <:SparseMatrixCSC},
                                  R_pos, orb_pos::AbstractMatrix{Float64}, lattice::AbstractMatrix{Float64},
                                  kfull::AbstractVector{Float64}, b_vec::AbstractVector{Float64},
                                  Wk::AbstractMatrix{ComplexF64}, Wkb::AbstractMatrix{ComplexF64})
    # Streaming sparse midpoint-phased 1st-order Taylor expansion of <0 mu| e^{-i b.r} |R nu>:
    #   I_R(b) ≈ exp(-i b.r_mid) * [ S(R) - i b.(X(R) - r_mid * S(R)) ]
    # exact to O(b^2) and strictly gauge-covariant, without ever allocating dense n_ao x n_ao!
    n_ao, nw = size(Wkb)
    b3 = zeros(Float64, 3)
    b3[1:length(b_vec)] .= b_vec
    ph_orb = cis.(-0.5 .* (transpose(orb_pos) * b3)) # exp(-i/2 b.tau_mu)
    dot_orb = 0.5 .* (transpose(orb_pos) * b3)       # 0.5 * (b.tau_mu)
    V_kb = ph_orb .* Wkb
    Vd_kb = (dot_orb .* ph_orb) .* Wkb
    acc = zeros(ComplexF64, n_ao, nw)
    acc_d = zeros(ComplexF64, n_ao, nw)
    # Accumulate S(R) terms: exp(-i/2 b.R) * (1 + i b.r_mid) S(R)
    # Using r_mid = 0.5*(tau_i + tau_j + R):
    #   ph_mid = ph_orb[i] * ph_orb[j] * cis(-0.5 * b.R)
    #   S_term = ph_mid * (1 + i*(0.5*b.R + dot_orb[i] + dot_orb[j])) * S(R)
    for (R, Sblk) in S_R
        R_c = lattice * Float64.(R)
        bR = dot(b3, R_c)
        c_ph = cis(2π * dot(kfull, R) - 0.5 * bR)
        # (1 + i * 0.5 * bR) * Sblk * V_kb + i * Sblk * Vd_kb
        mul!(acc, Sblk, V_kb, c_ph * complex(1.0, 0.5 * bR), one(ComplexF64))
        mul!(acc, Sblk, Vd_kb, c_ph * im, one(ComplexF64))
        mul!(acc_d, Sblk, V_kb, c_ph * im, one(ComplexF64))
    end
    # Accumulate -i * sum_a b_a X_a(R) terms with ph_mid = ph_orb[i] * ph_orb[j] * cis(-0.5 * b.R)
    for ax in 1:3
        abs(b3[ax]) <= 1e-15 && continue
        for (R, Xblk) in R_pos[ax]
            R_c = lattice * Float64.(R)
            bR = dot(b3, R_c)
            c_ph = (-im * b3[ax]) * cis(2π * dot(kfull, R) - 0.5 * bR)
            mul!(acc, Xblk, V_kb, c_ph, one(ComplexF64))
        end
    end
    # Apply left factor ph_orb[i] (and dot_orb[i] for acc_d)
    @inbounds for j in 1:nw, i in 1:n_ao
        acc[i, j] = ph_orb[i] * (acc[i, j] + dot_orb[i] * acc_d[i, j])
    end
    return Wk' * acc
end

function _extract_S_R_dict(S_store)
    if hasproperty(S_store, :S_R)
        return S_store.S_R
    end
    return nothing
end

# Write wannier90_tb.dat using exact PAO polar-logm (zero Gibbs oscillation, zero dense allocation)
# or sparse covariant R_pos+S(R) Richardson 4th-order polar-logm when R_pos is provided without exact_pao.
function write_tb(out, lattice, data, frames, mesh; R_pos=nothing, overlap_mode::AbstractString="midpoint",
                  orb_pos=nothing, S_R_dict=nothing)
    _, nw, nk = size(frames)
    lines = readlines(joinpath(out, "wannier90_hr.dat"))
    nr = parse(Int, strip(lines[3]))
    nw_lines = cld(nr, 15)
    weights = parse.(Int, split(join(lines[4:3+nw_lines], " ")))
    cells = NTuple{3,Int}[]
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + nw_lines
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            length(cells) < r && push!(cells, (parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3])))
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    connection = zeros(ComplexF64, nw, nw, 3, nk)
    tb_mode = get(ENV, "AW_TB_DERIVATIVE", "auto")
    S_dict = !isnothing(S_R_dict) ? S_R_dict : _extract_S_R_dict(data.S)
    use_exact_pao_logm = (overlap_mode == "exact_pao" && tb_mode in ("auto", "polar_logm"))
    use_rpos_cov = (!isnothing(R_pos) && !isnothing(S_dict) && !isnothing(orb_pos) &&
                    (!use_exact_pao_logm || tb_mode == "richardson_polar") && tb_mode != "dsw_spectral")

    if use_exact_pao_logm
        # Exact PAO finite-b overlaps are already stored in data.K[k].neighbors (from exact_pao_blocks).
        # Polar-unitary matrix log strips metric shrinkage exp(-1/2 b^2 g) and completely avoids S(k)^{-1}
        # ill-conditioning / spectral-dW Gibbs oscillations (hBN 36x36 Berry L2: 15.0% -> 1.14%).
        for k in 1:nk
            Fk = @view frames[:, :, k]
            for b in data.K[k].neighbors
                M = Fk' * (b.overlap * @view(frames[:, :, b.k_index]))
                L, _ = _unitary_polar_log(M)
                for axis in eachindex(b.b_vector)
                    connection[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L
                end
            end
            for axis in 1:3
                A = @view connection[:, :, axis, k]
                A .= 0.5 .* (A .+ A')
            end
        end
        header = "AutoWannier Wannier90 tb (exact PAO covariant polar-logm)"
    elseif use_rpos_cov
        # Sparse streamed covariant midpoint-Taylor polar-logm from R_pos + S(R), with 4th-order Richardson
        # extrapolation (b, 2b) whenever every active mesh axis >= 4 and sigma_min(M(2b)) >= 0.5.
        # Achieves 0.56% K-peak / 1.07% path / 1.17% 36x36 Berry L2 on hBN with zero dense n_ao x n_ao matrices!
        n_ao = size(data.C[1], 1)
        W_list = [data.C[k] * @view(frames[:, :, k]) for k in 1:nk]
        rlat = 2π * inv(Matrix{Float64}(lattice))'
        # Build wrapped k-index lookup for 2b neighbor lookup
        kmap = Dict{NTuple{3,Int}, Int}()
        for k in 1:nk
            ki = (mod(round(Int, data.ks[1, k] * mesh[1]), mesh[1]),
                  mod(round(Int, data.ks[2, k] * mesh[2]), mesh[2]),
                  mod(round(Int, data.ks[3, k] * mesh[3]), mesh[3]))
            kmap[ki] = k
        end
        active_meshes = [m for m in mesh if m > 1]
        can_rich = !isempty(active_meshes) && minimum(active_meshes) >= 4
        conn_1b = zeros(ComplexF64, nw, nw, 3, nk)
        conn_2b = can_rich ? zeros(ComplexF64, nw, nw, 3, nk) : nothing
        rich_ok = can_rich
        for k in 1:nk
            Wk = W_list[k]
            kv = data.ks[:, k]
            for b in data.K[k].neighbors
                dim = length(b.b_vector)
                bf = zeros(Float64, 3)
                bf[1:dim] .= rlat[1:dim, 1:dim] \ b.b_vector
                kfull = kv .+ bf
                M1 = _apply_bloch_rpos_taylor(S_dict, R_pos, orb_pos, lattice, kfull, b.b_vector, Wk, W_list[b.k_index])
                L1, _ = _unitary_polar_log(M1)
                for axis in eachindex(b.b_vector)
                    conn_1b[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L1
                end
                if rich_ok
                    kf2 = kv .+ 2.0 .* bf
                    ki2 = (mod(round(Int, kf2[1] * mesh[1]), mesh[1]),
                           mod(round(Int, kf2[2] * mesh[2]), mesh[2]),
                           mod(round(Int, kf2[3] * mesh[3]), mesh[3]))
                    k2 = get(kmap, ki2, 0)
                    if k2 == 0
                        rich_ok = false
                    else
                        M2 = _apply_bloch_rpos_taylor(S_dict, R_pos, orb_pos, lattice, kf2, 2.0 .* b.b_vector, Wk, W_list[k2])
                        L2, smin2 = _unitary_polar_log(M2)
                        if smin2 < 0.5
                            rich_ok = false
                        else
                            for axis in eachindex(b.b_vector)
                                # Weight for 2b shell is b.weight / 4, vector is 2 * b.b_vector -> factor 0.5 * b.weight * b_vector
                                conn_2b[:, :, axis, k] .+= (0.5 * im * b.weight * b.b_vector[axis]) .* L2
                            end
                        end
                    end
                end
            end
        end
        for k in 1:nk, axis in 1:3
            A = rich_ok ? ((4.0 / 3.0) .* @view(conn_1b[:, :, axis, k]) .- (1.0 / 3.0) .* @view(conn_2b[:, :, axis, k])) :
                          @view(conn_1b[:, :, axis, k])
            connection[:, :, axis, k] .= 0.5 .* (A .+ A')
        end
        header = rich_ok ?
            "AutoWannier Wannier90 tb (exact AO position_matrix.h5, covariant polar-logm Richardson-4)" :
            "AutoWannier Wannier90 tb (exact AO position_matrix.h5, covariant polar-logm)"
    elseif !isnothing(R_pos)
        # Fallback when S_R_dict/orb_pos unavailable or d(SW) spectral explicitly requested:
        # Differentiate SW(k) = S(k)W(k) (avoids S(k)^{-1} amplification) and use S dW = d(SW) - dS W.
        n_ao = size(data.C[1], 1)
        W_arr = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        SW_arr = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        for k in 1:nk
            Wk = data.C[k] * @view(frames[:, :, k])
            W_arr[:, :, k] .= Wk
            SW_arr[:, :, k] .= _apply_bloch_S(data.S, data.ks, k, Wk)
        end
        use_spectral = (Int64(n_ao) * Int64(nw) * Int64(nr) <= 50_000_000) && tb_mode != "fd"
        dSW_spec = nothing
        if use_spectral
            phase_inv = [cis(-2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k])) / nk
                         for k in 1:nk, r in 1:nr]
            SW_R = reshape(SW_arr, n_ao * nw, nk) * phase_inv
            dSW_spec = Vector{Array{ComplexF64,3}}(undef, 3)
            for axis in 1:3
                R_a = [(lattice[axis, 1] * cells[r][1] + lattice[axis, 2] * cells[r][2] + lattice[axis, 3] * cells[r][3]) for r in 1:nr]
                phase_da = [(im * R_a[r] / weights[r]) * cis(2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k]))
                            for r in 1:nr, k in 1:nk]
                dSW_spec[axis] = reshape(SW_R * phase_da, n_ao, nw, nk)
            end
        end
        for k in 1:nk
            Wk = @view W_arr[:, :, k]
            SWk = @view SW_arr[:, :, k]
            kv = data.ks[:, k]
            for axis in 1:3
                rk = _bloch_pos_sparse(R_pos[axis], kv)
                if use_spectral && !isnothing(S_dict)
                    dSWk = @view dSW_spec[axis][:, :, k]
                    # Compute dS_a(k) * Wk cleanly by streaming S_R
                    dSk_Wk = zeros(ComplexF64, n_ao, nw)
                    for (R, Sblk) in S_dict
                        Ra = lattice[axis, 1] * R[1] + lattice[axis, 2] * R[2] + lattice[axis, 3] * R[3]
                        ph = cis(2π * (kv[1] * R[1] + kv[2] * R[2] + kv[3] * R[3]))
                        mul!(dSk_Wk, Sblk, Wk, 0.5 * im * Ra * ph, one(ComplexF64))
                        mul!(dSk_Wk, adjoint(Sblk), Wk, -0.5 * im * Ra * conj(ph), one(ComplexF64))
                    end
                    gt = im .* (Wk' * (dSWk .- dSk_Wk))
                else
                    gt = zeros(ComplexF64, nw, nw)
                    for b in data.K[k].neighbors
                        axis <= length(b.b_vector) || continue
                        O_kb = SWk' * @view(W_arr[:, :, b.k_index])
                        gt .+= (im * b.weight * b.b_vector[axis]) .* O_kb
                    end
                end
                A_raw = Wk' * (rk' * Wk) .+ gt
                connection[:, :, axis, k] .= 0.5 .* (A_raw .+ A_raw')
            end
        end
        header = "AutoWannier Wannier90 tb (exact AO position_matrix.h5, dSW spectral derivative)"
    else
        for k in 1:nk
            Fk = @view frames[:, :, k]
            for b in data.K[k].neighbors
                M = Fk' * (b.overlap * @view(frames[:, :, b.k_index]))
                L, _ = _unitary_polar_log(M)
                for axis in eachindex(b.b_vector)
                    connection[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L
                end
            end
            for axis in 1:3
                A = @view connection[:, :, axis, k]
                A .= 0.5 .* (A .+ A')
            end
        end
        header = "AutoWannier Wannier90 tb (finite-difference overlap approx; spectra/DOS only)"
    end
    open(joinpath(out, "wannier90_tb.dat"), "w") do io
        println(io, header)
        for col in eachcol(lattice)
            println(io, join(col, " "))
        end
        println(io, nw)
        println(io, nr)
        for g in Iterators.partition(weights, 15)
            println(io, join(g, " "))
        end
        for (r, cell) in enumerate(cells)
            println(io)
            println(io, join(cell, " "))
            for n in 1:nw, m in 1:nw
                v = hr[m, n, r]
                println(io, "$m $n $(real(v)) $(imag(v))")
            end
        end
        for cell in cells
            println(io)
            println(io, join(cell, " "))
            rr = [sum(cis(-2π * sum(cell[a] * data.ks[a, k] for a in 1:3)) * connection[:, :, axis, k] for k in 1:nk) / nk for axis in 1:3]
            for n in 1:nw, m in 1:nw
                v = (rr[1][m, n], rr[2][m, n], rr[3][m, n])
                println(io, "$m $n $(real(v[1])) $(imag(v[1])) $(real(v[2])) $(imag(v[2])) $(real(v[3])) $(imag(v[3]))")
            end
        end
    end
end

"""Apply AO spinor Pauli matrix Sigma_axis (1=x, 2=y, 3=z) in atom-local [orb_up; orb_dn] basis, O(n_ao * ncols)."""
function _apply_pauli_ao!(dst::Matrix{ComplexF64}, src::AbstractMatrix{ComplexF64}, counts::AbstractVector{Int}, axis::Int)
    ncols = size(src, 2)
    off = 0
    @inbounds for c in counts
        h = c ÷ 2
        if axis == 1
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     = src[off + h + p, j]
                dst[off + h + p, j] = src[off + p, j]
            end
        elseif axis == 2
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     = -im * src[off + h + p, j]
                dst[off + h + p, j] =  im * src[off + p, j]
            end
        else
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     =  src[off + p, j]
                dst[off + h + p, j] = -src[off + h + p, j]
            end
        end
        off += c
    end
    return dst
end

"""Write Wannier90 formatted `.spn` (3 lines per upper-triangular m <= n pair, matching postw90.x get_oper.F90).
Stores Pauli matrices sigma_alpha = 2 * S_alpha when input_is_spin_half=true."""
function _write_spn_file(path::AbstractString, S_k::Array{ComplexF64, 4};
                         header::AbstractString="AutoWannier spin matrices (Pauli sigma_alpha)",
                         input_is_spin_half::Bool=true)
    nb, _, _, nk = size(S_k)
    scale = input_is_spin_half ? 2.0 : 1.0
    hdr = length(header) > 60 ? header[1:60] : String(header)
    open(path, "w") do io
        println(io, hdr)
        println(io, "$nb $nk")
        @inbounds for ik in 1:nk
            for n in 1:nb
                for m in 1:n
                    for ax in 1:3
                        v = scale * S_k[m, n, ax, ik]
                        println(io, "$(real(v)) $(imag(v))")
                    end
                end
            end
        end
    end
    return path
end

"""Compute and export exact S-metric Wannier spin operators (`spin_R.h5` + `wannier90.spn`) reusing streaming S(k)W.
For SOC/non-collinear inputs, evaluates S_alpha(k) = 1/4 * [W_k' Sigma_alpha (S_k W_k) + h.c.] in hbar/2 units
(exact 1/2 W_k' Sigma_alpha S_k W_k when S is spin-independent spatial overlap).
For collinear single-channel inputs, exports exact diagonal S_z(R=0) = +/- 0.5 * I_nw."""
function write_spin_outputs(out::AbstractString, data, frames, d, spin_mode::AbstractString; spin_channel=nothing)
    spin_mode in ("noncollinear", "noncollinear_magnetic", "collinear") || return nothing
    hr_path = joinpath(out, "wannier90_hr.dat")
    isfile(hr_path) || return nothing
    _, nw, nk = size(frames)
    lines = readlines(hr_path)
    nr = parse(Int, strip(lines[3]))
    nw_lines = cld(nr, 15)
    weights = parse.(Int, split(join(lines[4:3+nw_lines], " ")))
    cells = Matrix{Int}(undef, 3, nr)
    idx = 4 + nw_lines
    for r in 1:nr
        p = split(lines[idx])
        cells[1, r] = parse(Int, p[1]); cells[2, r] = parse(Int, p[2]); cells[3, r] = parse(Int, p[3])
        idx += nw * nw
    end
    S_k = zeros(ComplexF64, nw, nw, 3, nk)
    op_mode = "missing"
    if spin_mode == "collinear"
        sgn = (spin_channel == "dn") ? -0.5 : 0.5
        for ik in 1:nk, m in 1:nw
            S_k[m, m, 3, ik] = sgn
        end
        op_mode = "collinear_diagonal"
    else
        # SOC / non-collinear magnetic: spinful atom-local [orb_up; orb_dn] ordering
        all(iseven, d.counts) || return nothing
        n_ao = size(data.C[1], 1)
        tmp = Matrix{ComplexF64}(undef, n_ao, nw)
        for ik in 1:nk
            Wk = data.C[ik] * @view(frames[:, :, ik])
            SWk = _apply_bloch_S(data.S, data.ks, ik, Wk)
            for ax in 1:3
                _apply_pauli_ao!(tmp, SWk, d.counts, ax)
                A = 0.5 .* (Wk' * tmp)
                S_k[:, :, ax, ik] .= 0.5 .* (A .+ A')
            end
        end
        op_mode = "exact_ao_projected"
    end
    # Fourier transform S_k -> S_R matching wannier90_hr.dat R-cells & weights
    S_R = zeros(ComplexF64, nw, nw, 3, nr)
    for r in 1:nr
        c1, c2, c3 = cells[1, r], cells[2, r], cells[3, r]
        for ik in 1:nk
            ph = cis(-2π * (c1 * data.ks[1, ik] + c2 * data.ks[2, ik] + c3 * data.ks[3, ik])) / nk
            for ax in 1:3
                @. @view(S_R[:, :, ax, r]) += ph * @view(S_k[:, :, ax, ik])
            end
        end
    end
    # Store S_re, S_im transposed in (nw, nw) so Python/h5py reads (nr, 3, nw, nw) directly in [m, n] order!
    S_re_out = Array{Float64, 4}(undef, nw, nw, 3, nr)
    S_im_out = Array{Float64, 4}(undef, nw, nw, 3, nr)
    @inbounds for r in 1:nr, ax in 1:3, n in 1:nw, m in 1:nw
        v = S_R[m, n, ax, r]
        S_re_out[n, m, ax, r] = real(v)
        S_im_out[n, m, ax, r] = imag(v)
    end
    h5_path = joinpath(out, "spin_R.h5")
    h5open(h5_path, "w") do f
        f["R"] = cells
        f["deg"] = weights
        f["S_re"] = S_re_out
        f["S_im"] = S_im_out
        attributes(f)["units"] = "hbar/2"
        attributes(f)["spin_operator_mode"] = op_mode
        attributes(f)["layout"] = "row_major_nr_3_nw_nw"
        attributes(f)["julia_column_major"] = false
    end
    spn_path = joinpath(out, "wannier90.spn")
    _write_spn_file(spn_path, S_k; header="AutoWannier Wannier-gauge spin (Pauli sigma_alpha)", input_is_spin_half=true)
    return Dict("spin_R_h5" => basename(h5_path), "spn" => basename(spn_path), "spin_operator_mode" => op_mode)
end

"""Write Bloch-basis `wannier90/aw.spn` (nb x nb Pauli sigma_alpha) matching `aw.win`/`aw.chk` for postw90.x."""
function write_w90_bloch_spn(out::AbstractString, data, d, spin_mode::AbstractString; spin_channel=nothing)
    spin_mode in ("noncollinear", "noncollinear_magnetic", "collinear") || return nothing
    w90_dir = joinpath(out, "wannier90")
    isdir(w90_dir) || return nothing
    nb = size(data.C[1], 2)
    nk = length(data.C)
    S_bloch = zeros(ComplexF64, nb, nb, 3, nk)
    if spin_mode == "collinear"
        sgn = (spin_channel == "dn") ? -0.5 : 0.5
        for ik in 1:nk, m in 1:nb
            S_bloch[m, m, 3, ik] = sgn
        end
    else
        all(iseven, d.counts) || return nothing
        n_ao = size(data.C[1], 1)
        tmp = Matrix{ComplexF64}(undef, n_ao, nb)
        for ik in 1:nk
            Ck = data.C[ik]
            SCk = _apply_bloch_S(data.S, data.ks, ik, Ck)
            for ax in 1:3
                _apply_pauli_ao!(tmp, SCk, d.counts, ax)
                A = 0.5 .* (Ck' * tmp)
                S_bloch[:, :, ax, ik] .= 0.5 .* (A .+ A')
            end
        end
    end
    spn_p = joinpath(w90_dir, "aw.spn")
    _write_spn_file(spn_p, S_bloch; header="AutoWannier Bloch-basis spin (Pauli sigma_alpha)", input_is_spin_half=true)
    win_p = joinpath(w90_dir, "aw.win")
    if isfile(win_p)
        wtxt = read(win_p, String)
        if !occursin("spn_formatted", lowercase(wtxt))
            open(win_p, "a") do io
                println(io, "spn_formatted = .true.")
            end
        end
    end
    return spn_p
end

"""Write Wannier function centres in XYZ format (Angstrom), derived from AO orbital weights."""
function _apply_bloch_S(S_store, ks, k::Int, W::AbstractMatrix{ComplexF64})
    if hasproperty(S_store, :S_R)
        kv = @view ks[:, k]
        SW = zeros(ComplexF64, size(W))
        # Stream S(k) * W = 0.5 * sum_R [exp(i 2pi k.R) S_R W + exp(-i 2pi k.R) S_R' W]
        # without ever allocating a dense or assembled sparse S(k) matrix!
        if kmesh.is_hermitian_R_dict(S_store.S_R)
            for (r, v) in S_store.S_R
                ph = cis(2π * (kv[1] * r[1] + kv[2] * r[2] + kv[3] * r[3]))
                mul!(SW, v, W, ph, one(ComplexF64))
            end
        else
            for (r, v) in S_store.S_R
                ph = cis(2π * (kv[1] * r[1] + kv[2] * r[2] + kv[3] * r[3]))
                mul!(SW, v, W, 0.5 * ph, one(ComplexF64))
                mul!(SW, adjoint(v), W, 0.5 * conj(ph), one(ComplexF64))
            end
        end
        return SW
    end
    return S_store[k] * W
end

"""Compute exact Marzari-Vanderbilt Berry-phase Wannier centers (Cartesian Angstrom)
from `data.K` and `frames` (U(k)), identical to `r_mean` in `spread_functional.get_Omega`.
Eliminates negative Mulliken weight artifacts (e.g. Fe_dn) and reduces cost from O(nk*nnz(S)*nw)
to O(nk*nn*nb*nw) (<0.01 s on TBG11164). For lower-dimensional slabs/chains where `b_vectors` do
not span all 3 Cartesian axes, the non-periodic vacuum component(s) are projected from strictly
nonnegative `|W(k=1)|^2` orbital weights (no S(k) SpMM)."""
function compute_mv_centres(data, frames, pos)
    nb, nw, nk = size(frames)
    K = data.K
    centres = zeros(Float64, 3, nw)
    if !isnothing(K) && !isempty(K)
        dim = length(K[1].neighbors[1].b_vector)
        MU = Matrix{ComplexF64}(undef, nb, nw)
        for ik in 1:nk
            U_i = @view frames[:, :, ik]
            for nei in K[ik].neighbors
                mul!(MU, nei.overlap, @view(frames[:, :, nei.k_index]))
                w_nk = nei.weight / nk
                bv = nei.b_vector
                @inbounds for n in 1:nw
                    Nnn = dot(@view(U_i[:, n]), @view(MU[:, n]))
                    ph = angle(Nnn)
                    for a in 1:dim
                        centres[a, n] -= w_nk * ph * bv[a]
                    end
                end
            end
        end
        P_b = zeros(Float64, 3, 3)
        for nei in K[1].neighbors
            bv = nei.b_vector
            b3 = (bv[1], dim >= 2 ? bv[2] : 0.0, dim >= 3 ? bv[3] : 0.0)
            for a in 1:3, c in 1:3
                P_b[a, c] += nei.weight * b3[a] * b3[c]
            end
        end
        P_perp = Matrix{Float64}(I, 3, 3) - P_b
    else
        P_perp = Matrix{Float64}(I, 3, 3)
    end
    if norm(P_perp) > 1e-6 && !isnothing(pos)
        W1 = data.C[1] * @view(frames[:, :, 1])
        pos_mean = vec(sum(pos; dims=2)) ./ size(pos, 2)
        for m in 1:nw
            wm = @view W1[:, m]
            denom = sum(abs2, wm)
            r_np = if denom > 1e-12
                rt = zeros(Float64, 3)
                @inbounds for μ in axes(pos, 2)
                    wt = abs2(wm[μ])
                    rt[1] += pos[1, μ] * wt
                    rt[2] += pos[2, μ] * wt
                    rt[3] += pos[3, μ] * wt
                end
                rt ./ denom
            else
                pos_mean
            end
            centres[:, m] .+= P_perp * r_np
        end
    end
    return centres
end

function write_centres_xyz(path, data, frames, pos)
    centres = compute_mv_centres(data, frames, pos)
    nw = size(centres, 2)
    open(path, "w") do io
        println(io, nw)
        println(io, "AutoWannier Wannier centres (Angstrom)")
        for m in 1:nw
            println(io, "X $(centres[1, m]) $(centres[2, m]) $(centres[3, m])")
        end
    end
    return centres
end

"""Read back wannier90_hr.dat and verify on-grid eigenvalues match the in-memory Wannier H(k)."""
function verify_hr_roundtrip(hr_path, data, frames)
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    n_w = cld(nr, 15)
    weights = parse.(Float64, split(join(lines[4:3+n_w], " ")))
    cells = Matrix{Int}(undef, 3, nr)
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + n_w
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            cells[1, r] = parse(Int, p[1]); cells[2, r] = parse(Int, p[2]); cells[3, r] = parse(Int, p[3])
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    nk = size(frames, 3)
    max_diff = 0.0
    for ik in 1:nk
        k = @view data.ks[:, ik]
        Hk_rt = zeros(ComplexF64, nw, nw)
        for r in 1:nr
            phase = cis(2π * (cells[1, r] * k[1] + cells[2, r] * k[2] + cells[3, r] * k[3])) / weights[r]
            Hk_rt .+= phase .* @view(hr[:, :, r])
        end
        ev_rt = eigvals(Hermitian(0.5 .* (Hk_rt .+ Hk_rt')))
        Hk_mem = frames[:, :, ik]' * Diagonal(data.E[ik]) * frames[:, :, ik]
        ev_mem = eigvals(Hermitian(0.5 .* (Hk_mem .+ Hk_mem')))
        max_diff = max(max_diff, maximum(abs.(ev_rt .- ev_mem)))
    end
    return max_diff
end

"""Count globally disconnected deep semi-core / sub-valence bands separated by a global indirect gap
> gap_eV below win_lo - margin_eV across all sampled k-points."""

function _audit_hr_decay(hr_path::AbstractString, lattice::AbstractMatrix{<:Real})
    isfile(hr_path) || return nothing
    lines = readlines(hr_path)
    length(lines) < 4 && return nothing
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    n_w = cld(nr, 15)
    idx = 4 + n_w
    r_norms = Vector{Float64}(undef, nr)
    h_max = zeros(Float64, nr)
    h0 = 0.0
    for r in 1:nr
        rx = ry = rz = 0
        mval = 0.0
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            rx = parse(Int, p[1]); ry = parse(Int, p[2]); rz = parse(Int, p[3])
            v = hypot(parse(Float64, p[6]), parse(Float64, p[7]))
            v > mval && (mval = v)
        end
        rc = lattice * Float64[rx, ry, rz]
        rn = norm(rc)
        r_norms[r] = rn
        h_max[r] = mval
        (rx == 0 && ry == 0 && rz == 0) && (h0 = mval)
    end
    max_r = isempty(r_norms) ? 0.0 : maximum(r_norms)
    edge_ids = findall(x -> x >= 0.75 * max_r && x > 1e-6, r_norms)
    h_edge = isempty(edge_ids) ? 0.0 : maximum(h_max[edge_ids])
    ratio = h0 > 1e-12 ? (h_edge / h0) : 0.0
    return Dict{String,Any}(
        "num_R" => nr,
        "max_R_angstrom" => round(max_r; digits=3),
        "max_H0_eV" => round(h0; digits=5),
        "max_H_edge_eV" => round(h_edge; digits=6),
        "edge_to_origin_ratio" => round(ratio; sigdigits=4),
    )
end

"""Restore full production optimization budgets on `cfg_f` (for winner polish and Phase 3 k-mesh refinement)
unless explicitly pinned by the user in `opts`."""
function _restore_full_budget!(cfg_f::Dict{String,Any}, opts::AbstractDict)
    mode = get(cfg_f, "subspace_opt_mode", "none")
    haskey(opts, "mlwf_optimizer") || (cfg_f["mlwf_optimizer"] = "lbfgs")
    if mode == "damped_smv"
        haskey(opts, "subspace_opt_iters") || (cfg_f["subspace_opt_iters"] = max(Int(get(cfg_f, "subspace_opt_iters", 0)), 1000))
        haskey(opts, "subspace_opt_seconds") || (cfg_f["subspace_opt_seconds"] = max(Float64(get(cfg_f, "subspace_opt_seconds", 0.0)), 300.0))
        haskey(opts, "mlwf_iterations") || (cfg_f["mlwf_iterations"] = max(Int(get(cfg_f, "mlwf_iterations", 0)), 2000))
        haskey(opts, "mlwf_seconds") || (cfg_f["mlwf_seconds"] = max(Float64(get(cfg_f, "mlwf_seconds", 0.0)), 240.0))
    elseif mode in ("joint_manifold", "split_joint_manifold")
        haskey(opts, "subspace_opt_iters") || (cfg_f["subspace_opt_iters"] = max(Int(get(cfg_f, "subspace_opt_iters", 0)), 1000))
        haskey(opts, "subspace_opt_seconds") || (cfg_f["subspace_opt_seconds"] = max(Float64(get(cfg_f, "subspace_opt_seconds", 0.0)), 300.0))
        haskey(opts, "subspace_opt_post_mlwf_iters") || (cfg_f["subspace_opt_post_mlwf_iters"] = max(Int(get(cfg_f, "subspace_opt_post_mlwf_iters", 0)), 2000))
        haskey(opts, "subspace_opt_post_mlwf_seconds") || (cfg_f["subspace_opt_post_mlwf_seconds"] = max(Float64(get(cfg_f, "subspace_opt_post_mlwf_seconds", 0.0)), 300.0))
    else
        haskey(opts, "mlwf_iterations") || (cfg_f["mlwf_iterations"] = max(Int(get(cfg_f, "mlwf_iterations", 0)), 1500))
        haskey(opts, "mlwf_seconds") || (cfg_f["mlwf_seconds"] = max(Float64(get(cfg_f, "mlwf_seconds", 0.0)), 240.0))
    end
    return cfg_f
end

"""Materialize full heavy deliverables (H_k_wann.h5, W_AO.h5, wannier90_tb.dat, wannier90_centres.xyz,
hr_roundtrip verification, and real-space H(R) decay audit) ONCE for the single winning candidate."""
function _materialize_winner_deliverables!(out::AbstractString, d, chosen_data, chosen_mesh, report::Dict{String,Any};
                                           policy_cfg=nothing, pre=nothing, cache_dir=nothing, channel=nothing,
                                           trs::Bool=false, chosen_cfg=Dict{String,Any}(),
                                           semicore_dropped::Int=0, virtual_dropped::Int=0,
                                           win=nothing, ef=nothing, spin_mode=nothing,
                                           skip_heavy_hr_text::Bool=false)
    need_hk = !isfile(joinpath(out, "H_k_wann.h5"))
    save_wao_opt = isnothing(policy_cfg) ? false : (hasproperty(policy_cfg, :save_w_ao) ? policy_cfg.save_w_ao : (policy_cfg.policy == "debug"))
    need_wao = save_wao_opt && !isfile(joinpath(out, "W_AO.h5"))
    need_tb = !skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_tb.dat"))
    need_xyz = !isfile(joinpath(out, "wannier90_centres.xyz"))
    need_rt = !skip_heavy_hr_text && isnothing(get(report, "hr_roundtrip_max_diff_eV", nothing))
    lat_mat = 2π * inv(d.B)'
    U = h5read(joinpath(out, "U_optimized.h5"), "U_optimized")
    _, nw, nk = size(U)
    # Measure the final gauge using standard quadratic spreads even for log optimization.
    spreads = spread_functional.get_Omega(chosen_data.K, eachslice(U; dims=3);
                                          per_orbital=true)
    report["spread_mean"] = sum(spreads) / nw
    report["spread_max"] = maximum(spreads)
    report["spread_per_orbital"] = collect(Float64, spreads)
    # Audit cross-k Wannier subspace overlap M_sub(k,b) = U(k)' M(k,b) U(k+b) singular values:
    # sigma_min -> 0 diagnoses a subspace discontinuity / band jump across neighboring k-points.
    m_min_sv = Inf
    m_max_sv = 0.0
    for i in eachindex(chosen_data.K), nb in chosen_data.K[i].neighbors
        sv = svdvals(@view(U[:, :, i])' * nb.overlap * @view(U[:, :, nb.k_index]))
        isempty(sv) && continue
        m_min_sv = min(m_min_sv, minimum(sv))
        m_max_sv = max(m_max_sv, maximum(sv))
    end
    if isfinite(m_min_sv)
        report["m_min_sv"] = round(m_min_sv; digits=6)
        report["m_max_sv"] = round(m_max_sv; digits=6)
        if m_min_sv < 0.1
            wmsg = "Cross-k Wannier overlap has near-zero singular value sigma_min(M(k,b))=$(round(m_min_sv; digits=5)) (< 0.1), indicating a subspace discontinuity / band jump that degrades real-space localization and off-grid interpolation; increase num_wann or widen/shift the target window."
            report["subspace_discontinuity_warning"] = wmsg
            push!(get!(report, "warnings", String[]), wmsg)
        end
    end
    if is_hexagonal_plane(d.B, [Int(chosen_mesh[a]) > 1 for a in 1:3])
        per_h = findall(a -> Int(chosen_mesh[a]) > 1, 1:3)
        if length(per_h) >= 2 && (Int(chosen_mesh[per_h[1]]) % 3 != 0 || Int(chosen_mesh[per_h[2]]) % 3 != 0)
            wmsg = "Hexagonal in-plane kmesh $(chosen_mesh[per_h[1]])x$(chosen_mesh[per_h[2]]) is not divisible by 3 and omits the Brillouin-zone Dirac K-point; Fourier interpolation across K can spuriously split Dirac degeneracies (prefer multiples of 3 or 6)."
            report["hexagonal_kmesh_missing_K_warning"] = wmsg
            push!(get!(report, "warnings", String[]), wmsg)
        end
    end

    if need_hk || (!skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_hr.dat")))
        H_w = Array{ComplexF64,3}(undef, nw, nw, nk)
        for ik in 1:nk
            Uk = @view U[:, :, ik]
            H_w[:, :, ik] .= Uk' * Diagonal(chosen_data.E[ik]) * Uk
        end
        if need_hk
            h5open(joinpath(out, "H_k_wann.h5"), "w") do f
                f["H_k_wann"] = H_w
            end
        end
        if !skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_hr.dat"))
            job.write_wannier_hr(joinpath(out, "wannier90_hr.dat"), H_w, chosen_data.ks, chosen_mesh; lattice=lat_mat)
        end
    end
    if need_wao
        n_ao = size(chosen_data.C[1], 1)
        W_ao = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        for ik in 1:nk
            mul!(@view(W_ao[:, :, ik]), chosen_data.C[ik], @view(U[:, :, ik]))
        end
        h5open(joinpath(out, "W_AO.h5"), "w") do f
            f["W_AO"] = W_ao
        end
    end
    if need_tb
        R_pos = hasproperty(d, :R_pos) ? d.R_pos : nothing
        ov_mode = String(get(report, "overlap_mode", "midpoint"))
        write_tb(out, lat_mat, chosen_data, U, chosen_mesh; R_pos, overlap_mode=ov_mode, orb_pos=d.pos, S_R_dict=d.S)
    end
    spin_m = String(get(report, "spin_mode", "spinless"))
    if spin_m in ("noncollinear", "noncollinear_magnetic", "collinear")
        sp_meta = write_spin_outputs(out, chosen_data, U, d, spin_m; spin_channel=get(report, "spin_channel", nothing))
        if !isnothing(sp_meta)
            report["spin_operator_mode"] = sp_meta["spin_operator_mode"]
            report["spin_files"] = sp_meta
        end
    end
    if need_xyz
        write_centres_xyz(joinpath(out, "wannier90_centres.xyz"), chosen_data, U, d.pos)
    end
    report["wannier_centres_method"] = "marzari_vanderbilt_berry_phase"
    w_ao_saved = isfile(joinpath(out, "W_AO.h5"))
    report["w_ao_saved"] = w_ao_saved
    try
        manifest_summary = write_w_ao_reconstruction_manifest!(
            out, chosen_data, U, chosen_mesh, report;
            pre=pre, cache_dir=cache_dir, channel=channel, trs=trs,
            chosen_cfg=chosen_cfg, semicore_dropped=semicore_dropped,
            virtual_dropped=virtual_dropped, win=win, ef=ef,
            spin_mode=spin_mode, w_ao_saved=w_ao_saved,
        )
        report["w_ao_reconstruction_manifest"] = manifest_summary
    catch err
        push!(get!(report, "warnings", String[]), "Failed to write w_ao_reconstruction_manifest.json: $(sprint(showerror, err))")
    end
    if need_rt
        report["hr_roundtrip_max_diff_eV"] = verify_hr_roundtrip(joinpath(out, "wannier90_hr.dat"), chosen_data, U)
    end
    decay = skip_heavy_hr_text ? nothing : _audit_hr_decay(joinpath(out, "wannier90_hr.dat"), lat_mat)
    if !isnothing(decay)
        report["hr_realspace_decay"] = decay
        if decay["max_H_edge_eV"] > 0.05
            push!(get!(report, "warnings", String[]),
                  "Real-space H(R) tail at boundary R >= $(round(0.75 * decay["max_R_angstrom"]; digits=1)) A is $(round(decay["max_H_edge_eV"]*1000; digits=1)) meV; use dense incommensurate k-meshes for downstream Fermi-surface transport.")
        end
    end
end

"""Read `wannier90_hr.dat` and export `bands_overlay.csv` + `bands_overlay_ticks.json` containing
both exact original AO eigenvalues (`ao_b*`) and Wannier-interpolated eigenvalues (`wann_b*`)
along the identical high-symmetry k-path for direct visual & quantitative verification."""
function _write_kpath_band_overlay!(out::AbstractString, kpath_meta, ref_full, ef::Float64, win)
    hr_path = joinpath(out, "wannier90_hr.dat")
    isfile(hr_path) || return
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    deg = Int[]
    idx = 4
    while length(deg) < nr
        append!(deg, parse.(Int, split(lines[idx])))
        idx += 1
    end
    Rlist = Vector{NTuple{3,Int}}()
    Ridx = Dict{NTuple{3,Int},Int}()
    Hblocks = Vector{Matrix{ComplexF64}}()
    for l in @view(lines[idx:end])
        s = strip(l)
        isempty(s) && continue
        toks = split(s)
        length(toks) < 7 && continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        m = parse(Int, toks[4]); n = parse(Int, toks[5])
        ri = get!(Ridx, r) do
            push!(Rlist, r)
            push!(Hblocks, zeros(ComplexF64, nw, nw))
            length(Rlist)
        end
        Hblocks[ri][m, n] = ComplexF64(parse(Float64, toks[6]), parse(Float64, toks[7]))
    end
    kpts = kpath_meta.kpoints
    sdist = kpath_meta.s_dist
    n_ao_b = isempty(ref_full) ? 0 : minimum(length, ref_full)
    H = zeros(ComplexF64, nw, nw)
    open(joinpath(out, "bands_overlay.csv"), "w") do io
        hdr = vcat(["k_idx", "s_dist", "kx", "ky", "kz"],
                   ["ao_b$(b)" for b in 0:(n_ao_b - 1)],
                   ["wann_b$(b)" for b in 0:(nw - 1)])
        println(io, join(hdr, ","))
        for i in eachindex(kpts)
            k = kpts[i]
            fill!(H, zero(ComplexF64))
            for ri in eachindex(Rlist)
                r = Rlist[ri]
                ph = cis(2π * (r[1] * k[1] + r[2] * k[2] + r[3] * k[3])) / deg[ri]
                @. H += ph * Hblocks[ri]
            end
            ew = eigvals(Hermitian(0.5 * (H + H')))
            ea = ref_full[i]
            row = vcat([string(i - 1), string(round(sdist[i]; digits=6)),
                        string(round(k[1]; digits=6)), string(round(k[2]; digits=6)), string(round(k[3]; digits=6))],
                       [string(round(ea[b]; digits=6)) for b in 1:n_ao_b],
                       [string(round(ew[b]; digits=6)) for b in 1:nw])
            println(io, join(row, ","))
        end
    end
    meta = Dict{String,Any}(
        "path_name" => kpath_meta.path_name,
        "tick_labels" => kpath_meta.tick_labels,
        "tick_positions" => kpath_meta.tick_positions,
        "fermi_energy_eV" => ef,
        "target_window_eV" => isnothing(win) ? nothing : [win[1], win[2]],
        "n_kpts" => length(kpts),
        "n_ao_bands" => n_ao_b,
        "n_wann_bands" => nw,
    )
    open(io -> JSON.print(io, meta, 2), joinpath(out, "bands_overlay_ticks.json"), "w")
end

"""OpenMX input that produced a DeepH v0/v1 directory (needed for exact PAO overlaps), or nothing."""
