module ScreeningHRMem

using LinearAlgebra
import Wannier

export ws_cells_and_degs, build_hr_in_memory, axis_edge_meV_from_hr,
       score_candidate_once_from_hr, score_candidate_in_memory

"""Compute exact Wigner-Seitz R-vectors and degeneracies matching `jobs/wannier_hr.jl`."""
function ws_cells_and_degs(mesh::AbstractVector{<:Integer}; lattice=nothing)
    if !isnothing(lattice) && any(m -> m > 1, mesh)
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(Float64.(lattice)), Int.(mesh))
        end
        nR = size(Rws.R, 2)
        cells_vec = NTuple{3,Int}[(Int(Rws.R[1, r]), Int(Rws.R[2, r]), Int(Rws.R[3, r])) for r in 1:nR]
        cells_mat = Matrix{Int}(undef, nR, 3)
        @inbounds for r in 1:nR
            cells_mat[r, 1] = cells_vec[r][1]
            cells_mat[r, 2] = cells_vec[r][2]
            cells_mat[r, 3] = cells_vec[r][3]
        end
        degs = Float64.(Rws.N)
        return (; cells_vec, cells_mat, degs)
    else
        cells_vec = NTuple{3,Int}[(x, y, z)
            for x in -fld(mesh[1], 2):fld(mesh[1], 2)
            for y in -fld(mesh[2], 2):fld(mesh[2], 2)
            for z in -fld(mesh[3], 2):fld(mesh[3], 2)]
        nR = length(cells_vec)
        cells_mat = Matrix{Int}(undef, nR, 3)
        degs = Vector{Float64}(undef, nR)
        @inbounds for r in 1:nR
            c = cells_vec[r]
            cells_mat[r, 1] = c[1]; cells_mat[r, 2] = c[2]; cells_mat[r, 3] = c[3]
            degs[r] = Float64(2^count(i -> mesh[i] > 1 && 2 * abs(c[i]) == mesh[i], 1:3))
        end
        return (; cells_vec, cells_mat, degs)
    end
end

"""Task 85 Step 2: Build real-space `H_R` (`nw x nw x nR`) directly in memory from `(U, E, ks, mesh)`
via vectorized BLAS FT, matching `write_wannier_hr` + `FewbandScore.read_hr_dat` to `< 1e-13 eV`
without writing or reading 700-900 MB ASCII `wannier90_hr.dat` files during screening."""
function build_hr_in_memory(
    U::AbstractArray{<:Number,3},
    E::AbstractVector{<:AbstractVector{<:Real}},
    ks,
    mesh::AbstractVector{<:Integer};
    lattice=nothing,
)
    _, nw, nk = size(U)
    Hb = Array{ComplexF64,3}(undef, nw, nw, nk)
    for ik in 1:nk
        Uk = Matrix{ComplexF64}(@view(U[:, :, ik]))
        Hb[:, :, ik] .= Uk' * Diagonal(Float64.(E[ik])) * Uk
    end
    ws = ws_cells_and_degs(mesh; lattice=lattice)
    nR = length(ws.cells_vec)
    inv_nk = 1.0 / nk
    Ph = Matrix{ComplexF64}(undef, nk, nR)
    twopi = -2.0 * Float64(pi)
    if ks isa AbstractMatrix
        @inbounds for i in 1:nR
            r1, r2, r3 = ws.cells_vec[i]
            for b in 1:nk
                Ph[b, i] = cis(twopi * (Float64(ks[1, b]) * r1 + Float64(ks[2, b]) * r2 + Float64(ks[3, b]) * r3)) * inv_nk
            end
        end
    else
        @inbounds for i in 1:nR
            r1, r2, r3 = ws.cells_vec[i]
            for b in 1:nk
                kb = ks[b]
                Ph[b, i] = cis(twopi * (Float64(kb[1]) * r1 + Float64(kb[2]) * r2 + Float64(kb[3]) * r3)) * inv_nk
            end
        end
    end
    H_flat = reshape(Hb, nw * nw, nk)
    HR_flat = H_flat * Ph
    H_R = reshape(HR_flat, nw, nw, nR)
    return (; cells_vec=ws.cells_vec, cells_mat=ws.cells_mat, degs=ws.degs, H_R, nw)
end

"""Precompute 3-axis boundary `max|H(R)|` in meV (matching `DiagnosticRouter.axis_hr_edge_meV`)
so `_cand_hr_edges` never needs to re-open `wannier90_hr.dat`."""
function axis_edge_meV_from_hr(
    cells_vec::AbstractVector{NTuple{3,Int}},
    H_R::Array{ComplexF64,3},
    mesh::AbstractVector{<:Integer},
    periodic_axes,
)::Vector{Float64}
    out = zeros(Float64, 3)
    nR = length(cells_vec)
    nR == 0 && return out
    for ax in 1:3
        Bool(periodic_axes[ax]) || continue
        m = max(1, Int(mesh[ax]))
        r_cut = max(1, fld(m, 2))
        mx = 0.0
        for i in 1:nR
            if abs(cells_vec[i][ax]) >= r_cut
                v = maximum(abs, @view(H_R[:, :, i]))
                v > mx && (mx = v)
            end
        end
        out[ax] = mx * 1000.0
    end
    return out
end

"""Task 85 Step 1: Read HR once (or accept in-memory HR), evaluate `wann_all` ONCE,
and run BOTH `FewbandScore.score_energies` and optional `EdgeMatch.score_reference`."""
function score_candidate_once_from_hr(
    fewband_score_mod,
    edge_match_mod,
    cells_mat::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3},
    ref_dict::AbstractDict;
    compute_edge_match::Bool=false,
    tol_meV::Union{Nothing,Float64}=nothing,
)
    nw = size(H_R, 1)
    wann_all = fewband_score_mod.eval_hr_energies(cells_mat, weights, H_R, ref_dict["points"])
    metrics = fewband_score_mod.score_energies(wann_all, nw, ref_dict)
    if compute_edge_match && !isnothing(edge_match_mod)
        em = edge_match_mod.score_reference(ref_dict, wann_all)
        if !isnothing(em)
            !isnothing(tol_meV) && (em["tol_meV"] = tol_meV)
            metrics["edge_match"] = em
        end
    end
    return metrics, wann_all
end

"""Task 85 Step 2: Build HR in memory, evaluate once, compute 3-axis edges, then allow GC of H_R."""
function score_candidate_in_memory(
    fewband_score_mod,
    edge_match_mod,
    U::AbstractArray{<:Number,3},
    E::AbstractVector{<:AbstractVector{<:Real}},
    ks,
    mesh::AbstractVector{<:Integer},
    ref_dict::AbstractDict;
    lattice=nothing,
    periodic_axes=(true, true, true),
    compute_edge_match::Bool=false,
    tol_meV::Union{Nothing,Float64}=nothing,
)
    hr_mem = build_hr_in_memory(U, E, ks, mesh; lattice=lattice)
    metrics, _ = score_candidate_once_from_hr(
        fewband_score_mod, edge_match_mod, hr_mem.cells_mat, hr_mem.degs, hr_mem.H_R, ref_dict;
        compute_edge_match=compute_edge_match, tol_meV=tol_meV,
    )
    edges = axis_edge_meV_from_hr(hr_mem.cells_vec, hr_mem.H_R, mesh, periodic_axes)
    metrics["hr_edge_meV"] = edges
    return metrics
end

end # module ScreeningHRMem
