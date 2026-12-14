"""Native Wannier90 Checkpoint (.chk) Exporter via WannierIO.jl (Phase C).

Writes a binary Fortran-unformatted Wannier90 `.chk` file (plus `.eig` and `.win`)
directly from AutoWannier's `(U, U_dis, kpts, lattice, overlaps, eigenvalues)` WITHOUT
invoking `wannier90.x` or writing `.mmn`/`.amn` intermediates.

The exported `.chk` is directly consumable by `postw90.x` (DOS, Berry curvature,
anomalous Hall conductivity, BoltzWann transport, etc.) and achieves machine-precision
numerical parity (`<= 1e-8`) with `wannier90.x`-generated `.chk` files.
"""
module ChkExport

using LinearAlgebra
using Dates
using StaticArrays
using Wannier
using WannierIO

import ..kmesh

export compute_bvec_overlaps_w90, compute_mv_centers_spreads,
       build_w90_chk, write_native_chk_bundle

function _quiet(f)
    redirect_stdout(devnull) do
        f()
    end
end

"""Compute Bloch overlap matrices `M_bloch[nb, nb, nbv, nk]` on Wannier90's exact B1 shell
ordering (`Wannier.get_bvectors(ks, recip_lattice)`), preserving exact midpoint reciprocity
`M(k+b, -b) = M(k, b)'`.
"""
function compute_bvec_overlaps_w90(C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                   S_R, pos::AbstractMatrix{Float64},
                                   ks::AbstractMatrix{Float64},
                                   recip_lattice::AbstractMatrix{Float64};
                                   bvecs=nothing)
    recip = SMatrix{3,3,Float64}(recip_lattice)
    bv = bvecs === nothing ? _quiet(() -> Wannier.get_bvectors(ks, recip)) : bvecs
    nb = size(first(C), 2)
    nbv, nk = size(bv.kpb_k)
    M = zeros(ComplexF64, nb, nb, nbv, nk)
    Bmat = Matrix{Float64}(recip)

    bvec(ib, ik) = Bmat * (ks[:, bv.kpb_k[ib, ik]] .+ bv.kpb_b[:, ib, ik] .- ks[:, ik])
    done = falses(nbv, nk)
    for ik in 1:nk, ib in 1:nbv
        done[ib, ik] && continue
        jk = bv.kpb_k[ib, ik]
        ov = kmesh.get_overlap(C, ik, jk, S_R, ks, Bmat, pos, bvec(ib, ik))
        M[:, :, ib, ik] = ov
        done[ib, ik] = true
        g = bv.kpb_b[:, ib, ik]
        for ib2 in 1:nbv
            if !done[ib2, jk] && bv.kpb_k[ib2, jk] == ik && bv.kpb_b[:, ib2, jk] == -g
                M[:, :, ib2, jk] = Matrix(ov')
                done[ib2, jk] = true
                break
            end
        end
    end
    return M, bv
end

"""Rotate Bloch overlaps `M_bloch` (`nb x nb x nbv x nk`) into the Wannier gauge
`M_w[:, :, ib, ik] = U_tot[:, :, ik]' * M_bloch[:, :, ib, ik] * U_tot[:, :, k_pb]`
and compute exact Marzari-Vanderbilt centers `r` (`3 x nw`, Angstrom), per-WF spreads
`omega` (`nw`, Angstrom^2), and gauge-invariant spread `Omega_I` (Angstrom^2) using
Wannier90's exact B1 shell weights and branch-cut convention.
"""
function compute_mv_centers_spreads(M_bloch::Array{ComplexF64,4},
                                    U_tot::Array{ComplexF64,3},
                                    ks::AbstractMatrix{Float64},
                                    recip_lattice::AbstractMatrix{Float64},
                                    bvecs)
    nb, _, nbv, nk = size(M_bloch)
    nw = size(U_tot, 2)
    Bmat = Matrix{Float64}(recip_lattice)

    # Rotate overlaps into Wannier gauge
    M_w = Array{ComplexF64,4}(undef, nw, nw, nbv, nk)
    for ik in 1:nk
        Uk = @view U_tot[:, :, ik]
        for ib in 1:nbv
            jk = bvecs.kpb_k[ib, ik]
            Uj = @view U_tot[:, :, jk]
            M_w[:, :, ib, ik] = Uk' * (@view(M_bloch[:, :, ib, ik]) * Uj)
        end
    end

    # Exact per-(ib, ik) Cartesian b-vectors and shell weights matching Wannier90
    wb = Float64.(bvecs.weights)
    r = zeros(Float64, 3, nw)
    Omega_I = 0.0
    inv_nk = 1.0 / nk

    # Cache per-(ib, ik) Cartesian b-vector
    b_cart = Array{Float64,3}(undef, 3, nbv, nk)
    for ik in 1:nk, ib in 1:nbv
        jk = bvecs.kpb_k[ib, ik]
        b_cart[:, ib, ik] = Bmat * (ks[:, jk] .+ bvecs.kpb_b[:, ib, ik] .- ks[:, ik])
    end

    # Pass 1: centers r_n and Omega_I
    for ik in 1:nk, ib in 1:nbv
        w = wb[ib]
        Mw = @view M_w[:, :, ib, ik]
        Omega_I += w * (nw - sum(abs2, Mw))
        b = @view b_cart[:, ib, ik]
        for n in 1:nw
            mnn = Mw[n, n]
            imlog = (real(mnn) < 0.0 && abs(imag(mnn)) < 1e-12) ? Float64(pi) : imag(log(mnn))
            r[1, n] -= w * b[1] * imlog
            r[2, n] -= w * b[2] * imlog
            r[3, n] -= w * b[3] * imlog
        end
    end
    r .*= inv_nk
    Omega_I *= inv_nk

    # Pass 2: per-Wannier spreads omega_n = (1/Nk) sum_{k,b} w_b [ (1 - |M_nn|^2) + (Im log M_nn + b . r_n)^2 ]
    omega = zeros(Float64, nw)
    for ik in 1:nk, ib in 1:nbv
        w = wb[ib]
        Mw = @view M_w[:, :, ib, ik]
        b = @view b_cart[:, ib, ik]
        for n in 1:nw
            mnn = Mw[n, n]
            imlog = (real(mnn) < 0.0 && abs(imag(mnn)) < 1e-12) ? Float64(pi) : imag(log(mnn))
            br = b[1] * r[1, n] + b[2] * r[2, n] + b[3] * r[3, n]
            omega[n] += w * ((1.0 - abs2(mnn)) + (imlog + br)^2)
        end
    end
    omega .*= inv_nk

    return M_w, r, omega, Omega_I
end

"""Construct a `WannierIO.Chk` object directly from AutoWannier arrays.

Arguments:
  - `lattice`: 3x3 matrix whose COLUMNS are real-space lattice vectors `(a1, a2, a3)` in Angstrom.
  - `recip_lattice`: 3x3 matrix whose COLUMNS are reciprocal lattice vectors `(b1, b2, b3)` in Angstrom^-1
    satisfying `lattice' * recip_lattice == 2π * I`.
  - `kgrid`: 3-element integer vector `[nx, ny, nz]`.
  - `kpoints`: `3 x nk` fractional k-point matrix.
  - `U_total`: `nb x nw x nk` semi-unitary Wannier gauge matrices (or vector of `nb x nw` matrices).
    Alternatively, pass `U_dis` (`nb x nw x nk`) and `U_gauge` (`nw x nw x nk`) separately.
  - `M_bloch`: `nb x nb x nbv x nk` Bloch overlap matrices on `bvecs` shell ordering.
  - `bvecs`: `Wannier.get_bvectors(kpoints, SMatrix{3,3}(recip_lattice))`.
"""
function build_w90_chk(; lattice::AbstractMatrix{Float64},
                       recip_lattice::AbstractMatrix{Float64},
                       kgrid::AbstractVector{<:Integer},
                       kpoints::AbstractMatrix{Float64},
                       M_bloch::Array{ComplexF64,4},
                       bvecs,
                       U_total=nothing,
                       U_dis=nothing,
                       U_gauge=nothing,
                       exclude_bands::Vector{Int}=Int[],
                       centers::Union{Nothing,AbstractMatrix{Float64}}=nothing,
                       spreads::Union{Nothing,AbstractVector{Float64}}=nothing,
                       Omega_I::Union{Nothing,Float64}=nothing,
                       header::Union{Nothing,String}=nothing)
    nk = size(kpoints, 2)
    nb = size(M_bloch, 1)

    # Normalize U representation into (U_tot, U_d, U_g)
    if U_dis !== nothing && U_gauge !== nothing
        Ud_arr = U_dis isa AbstractArray{ComplexF64,3} ? Array{ComplexF64,3}(U_dis) : cat(U_dis...; dims=3)
        Ug_arr = U_gauge isa AbstractArray{ComplexF64,3} ? Array{ComplexF64,3}(U_gauge) : cat(U_gauge...; dims=3)
        nw = size(Ug_arr, 2)
        Utot_arr = Array{ComplexF64,3}(undef, nb, nw, nk)
        for k in 1:nk
            Utot_arr[:, :, k] = Ud_arr[:, :, k] * Ug_arr[:, :, k]
        end
    elseif U_total !== nothing
        Utot_arr = U_total isa AbstractArray{ComplexF64,3} ? Array{ComplexF64,3}(U_total) : cat(U_total...; dims=3)
        nw = size(Utot_arr, 2)
        if nb == nw
            Ud_arr = zeros(ComplexF64, 0, 0, 0)
            Ug_arr = copy(Utot_arr)
        else
            Ud_arr = copy(Utot_arr)
            Ug_arr = Array{ComplexF64,3}(undef, nw, nw, nk)
            for k in 1:nk
                Ug_arr[:, :, k] = Matrix{ComplexF64}(I, nw, nw)
            end
        end
    else
        throw(ArgumentError("Provide either U_total or (U_dis, U_gauge)"))
    end

    have_dis = nb > nw
    dis_bands = have_dis ? trues(nb, nk) : falses(0, 0)

    M_w, r_mv, om_mv, omI_mv = compute_mv_centers_spreads(M_bloch, Utot_arr, kpoints, recip_lattice, bvecs)
    r_use = centers === nothing ? r_mv : Matrix{Float64}(centers)
    om_use = spreads === nothing ? om_mv : Vector{Float64}(spreads)
    omI_use = Omega_I === nothing ? omI_mv : Float64(Omega_I)

    hdr = header === nothing ?
        "AutoWannier native chk " * Dates.format(now(), "dduddyyyy HH:MM:SS") : header
    # Wannier90 binary .chk expects fixed 33-char header (WannierIO pads/truncates safely)
    lat_s = SMatrix{3,3,Float64}(lattice)
    rec_s = SMatrix{3,3,Float64}(recip_lattice)
    kg_s = SVector{3,Int}(Int(kgrid[1]), Int(kgrid[2]), Int(kgrid[3]))

    chk = WannierIO.Chk(
        hdr,
        exclude_bands,
        lat_s,
        rec_s,
        kg_s,
        Matrix{Float64}(kpoints),
        "postwann",
        have_dis,
        omI_use,
        dis_bands,
        Ud_arr,
        Ug_arr,
        M_w,
        r_use,
        om_use,
    )
    return chk, (; M_w, centers=r_use, spreads=om_use, Omega_I=omI_use)
end

"""Write a complete postw90.x-ready bundle (`<seed>.chk`, `<seed>.eig`, `<seed>.win`)
directly from AutoWannier arrays WITHOUT invoking `wannier90.x`.

Returns `(chk_path, eig_path, win_path, chk, diagnostics)`.
"""
function write_native_chk_bundle(outdir::AbstractString, seedname::AbstractString;
                                 lattice::AbstractMatrix{Float64},
                                 recip_lattice::AbstractMatrix{Float64},
                                 kgrid::AbstractVector{<:Integer},
                                 kpoints::AbstractMatrix{Float64},
                                 eigenvalues::AbstractVector{<:AbstractVector{Float64}},
                                 C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                 S_R,
                                 pos::AbstractMatrix{Float64},
                                 U_total=nothing,
                                 U_dis=nothing,
                                 U_gauge=nothing,
                                 atom_frac::Union{Nothing,AbstractMatrix{Float64}}=nothing,
                                 atom_labels::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                                 extra_win_lines::AbstractVector{<:AbstractString}=String[],
                                 binary::Bool=true,
                                 bvecs=nothing,
                                 M_bloch=nothing,
                                 write_mmn::Bool=false)
    t0 = time()
    mkpath(outdir)
    recip = SMatrix{3,3,Float64}(recip_lattice)

    t_ov = time()
    if M_bloch === nothing || bvecs === nothing
        M_bloch, bvecs = compute_bvec_overlaps_w90(C, S_R, pos, kpoints, recip_lattice; bvecs=bvecs)
    end
    ov_sec = time() - t_ov

    t_chk = time()
    chk, mv_info = build_w90_chk(;
        lattice=lattice, recip_lattice=recip_lattice,
        kgrid=kgrid, kpoints=kpoints,
        M_bloch=M_bloch, bvecs=bvecs,
        U_total=U_total, U_dis=U_dis, U_gauge=U_gauge
    )
    chk_path = joinpath(outdir, "$(seedname).chk")
    _quiet(() -> WannierIO.write_chk(chk_path, chk; binary=binary))
    chk_sec = time() - t_chk

    # Write .eig (WannierIO expects Vector{Vector{Float64}} of length nk)
    eig_path = joinpath(outdir, "$(seedname).eig")
    E_mat = reduce(hcat, [Float64.(e) for e in eigenvalues])
    _quiet(() -> WannierIO.write_eig(eig_path, E_mat))
    if write_mmn
        mmn_path = joinpath(outdir, "$(seedname).mmn")
        _quiet(() -> WannierIO.write_mmn(mmn_path, M_bloch, bvecs.kpb_k, bvecs.kpb_b))
    end

    # Build atoms if not provided
    if atom_frac === nothing || atom_labels === nothing
        sites = unique(eachcol(round.(pos; digits=6)))
        a_frac = reduce(hcat, [lattice \ collect(s) for s in sites])
        a_lbl = fill("X", length(sites))
    else
        a_frac = Matrix{Float64}(atom_frac)
        a_lbl = String.(atom_labels)
    end

    # Write minimal postw90-compatible .win
    win_path = joinpath(outdir, "$(seedname).win")
    nb = chk.n_bands
    nw = chk.n_wann
    nk = chk.n_kpts
    open(win_path, "w") do io
        println(io, "# Generated natively by AutoWannier ChkExport (no wannier90.x required)")
        println(io, "num_wann = $nw")
        println(io, "num_bands = $nb")
        println(io, "num_iter = 0")
        println(io, "dis_num_iter = 0")
        println(io, "use_ws_distance = .false.")
        for l in extra_win_lines
            println(io, l)
        end
        println(io, "\nbegin unit_cell_cart\nangstrom")
        for c in 1:3
            println(io, "  ", join([string(round(lattice[r, c]; digits=10)) for r in 1:3], "  "))
        end
        println(io, "end unit_cell_cart")
        println(io, "\nbegin atoms_frac")
        for j in 1:size(a_frac, 2)
            println(io, a_lbl[j], "  ", join([string(round(a_frac[r, j]; digits=10)) for r in 1:3], "  "))
        end
        println(io, "end atoms_frac")
        println(io, "\nmp_grid = $(kgrid[1]) $(kgrid[2]) $(kgrid[3])")
        println(io, "\nbegin kpoints")
        for ik in 1:nk
            println(io, "  ", join([string(round(kpoints[r, ik]; digits=10)) for r in 1:3], "  "))
        end
        println(io, "end kpoints")
    end

    diag = Dict{String,Any}(
        "n_bands" => nb,
        "n_wann" => nw,
        "n_kpts" => nk,
        "n_bvecs" => chk.n_bvecs,
        "have_disentangled" => chk.have_disentangled,
        "Omega_I" => mv_info.Omega_I,
        "Omega_total" => sum(mv_info.spreads),
        "overlap_seconds" => ov_sec,
        "chk_write_seconds" => chk_sec,
        "total_seconds" => time() - t0,
        "chk_bytes" => filesize(chk_path),
    )
    return chk_path, eig_path, win_path, chk, diag
end

end # module ChkExport
