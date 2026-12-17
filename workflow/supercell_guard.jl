# Single source of truth for detecting pristine / near-pristine periodic supercell
# band-folding traps (e.g. GaP 4x4x4 with N_cells=64 forced into N_W=16 < N_cells).
#
# Reuses `PrimitiveUnfold.analyze_translational_symmetry` — never duplicates symmetry logic.

module SupercellGuard

using JSON, Printf
import ..PrimitiveUnfold

export SupercellGuardResult,
       extract_requested_nw,
       assess_supercell_folding_trap,
       inspect_supercell_guard,
       guard_to_dict

struct SupercellGuardResult
    checked::Bool
    skip_reason::String
    status::Symbol
    is_pristine::Bool
    is_near_pristine::Bool
    n_cells::Int
    n_atoms_pc::Int
    n_ao_pc::Int
    max_pos_err_A::Float64
    max_H_err_eV::Float64
    rms_H_err_eV::Float64
    max_S_err::Float64
    requested_nw::Vector{Int}
    min_safe_nw::Int
    folding_trap_any::Bool
    folding_trap_all::Bool
    recommended_mode::String
    warning::Union{Nothing,String}
end

function _unchecked_result(reason::String, req_nw::Vector{Int}=Int[])
    return SupercellGuardResult(
        false, reason, :unchecked, false, false, 1, 0, 0,
        NaN, NaN, NaN, NaN, req_nw, 1, false, false, "wannier", nothing,
    )
end

"""Normalize explicit `num_wann` / `num_wann_candidates` from options dict into a sorted `Vector{Int}`."""
function extract_requested_nw(opts::AbstractDict)::Vector{Int}
    # Match fewband_lib controller precedence: explicit num_wann overrides num_wann_candidates
    if haskey(opts, "num_wann") && !isnothing(opts["num_wann"])
        v = Int(opts["num_wann"])
        return v > 0 ? [v] : Int[]
    end
    vals = Int[]
    if haskey(opts, "num_wann_candidates") && !isnothing(opts["num_wann_candidates"])
        cands = opts["num_wann_candidates"]
        if cands isa AbstractVector
            for v in cands
                push!(vals, Int(v))
            end
        end
    end
    return sort!(unique!(filter(>(0), vals)))
end

function _normalize_nw_arg(requested_nw)::Vector{Int}
    isnothing(requested_nw) && return Int[]
    if requested_nw isa Integer
        v = Int(requested_nw)
        return v > 0 ? [v] : Int[]
    elseif requested_nw isa AbstractVector
        return sort!(unique!(Int[Int(v) for v in requested_nw if Int(v) > 0]))
    end
    return Int[]
end

"""
    assess_supercell_folding_trap(sym_rep, requested_nw=nothing;
                                  near_tol_H_eV=2e-3, near_tol_S=1e-4) -> SupercellGuardResult

Evaluate whether a translational-symmetry audit `sym_rep` reveals a pristine or
near-pristine periodic supercell (`n_cells >= 2`) and whether `requested_nw`
falls below `n_cells` (the supercell band-folding trap).
"""
function assess_supercell_folding_trap(
    sym_rep::PrimitiveUnfold.SymmetryReport,
    requested_nw=nothing;
    near_tol_H_eV::Float64=2e-3,
    near_tol_S::Float64=1e-4,
)::SupercellGuardResult
    req = _normalize_nw_arg(requested_nw)
    n_cells = Int(sym_rep.n_cells)
    is_pristine = Bool(sym_rep.is_pristine) && n_cells >= 2
    is_near = (!is_pristine) && n_cells >= 2 &&
              isfinite(sym_rep.max_pos_err_A) && sym_rep.max_pos_err_A <= sym_rep.tol_pos_A &&
              isfinite(sym_rep.max_H_err_eV) && sym_rep.max_H_err_eV <= near_tol_H_eV &&
              isfinite(sym_rep.max_S_err) && sym_rep.max_S_err <= near_tol_S

    is_periodic_sc = is_pristine || is_near
    min_safe = is_periodic_sc ? n_cells : 1
    trap_any = is_periodic_sc && !isempty(req) && minimum(req) < n_cells
    trap_all = is_periodic_sc && !isempty(req) && maximum(req) < n_cells
    # Only recommend automatic primitive-unfold for strictly verified pristine supercells;
    # near-pristine cells require explicit --unfold-tol-H or num_wann >= n_cells.
    rec_mode = is_pristine ? "primitive-unfold" : "wannier"

    warn_msg = if trap_any
        kind = is_pristine ? "pristine" : "near-pristine"
        tol_hint = is_pristine ? "" : @sprintf(" --unfold-tol-H %.1e", max(2e-3, 1.5 * sym_rep.max_H_err_eV))
        @sprintf(
            "PRISTINE_SUPERCELL_FOLDING_TRAP: detected %s periodic supercell with N_cells=%d (%d atoms / %d AO per primitive cell; max|dH|=%.2e eV, max|dS|=%.2e), but requested N_W=%s < N_cells=%d. Compressing a periodic supercell below N_cells forces severe band-folding errors. Use --mode primitive-unfold%s (or --mode auto), or set num_wann >= %d.",
            kind, n_cells, sym_rep.n_atoms_pc, sym_rep.n_ao_pc,
            sym_rep.max_H_err_eV, sym_rep.max_S_err, string(req), n_cells, tol_hint, n_cells,
        )
    elseif is_periodic_sc
        kind = is_pristine ? "pristine" : "near-pristine"
        @sprintf(
            "PRISTINE_SUPERCELL_DETECTED: %s periodic supercell with N_cells=%d (%d atoms / %d AO per primitive cell; max|dH|=%.2e eV). Exact primitive-cell reduction is available via --mode primitive-unfold (or --mode auto); if keeping supercell Wannierization, ensure num_wann >= %d.",
            kind, n_cells, sym_rep.n_atoms_pc, sym_rep.n_ao_pc, sym_rep.max_H_err_eV, n_cells,
        )
    else
        nothing
    end

    return SupercellGuardResult(
        true, "", sym_rep.status, is_pristine, is_near, n_cells,
        Int(sym_rep.n_atoms_pc), Int(sym_rep.n_ao_pc),
        Float64(sym_rep.max_pos_err_A), Float64(sym_rep.max_H_err_eV),
        Float64(sym_rep.rms_H_err_eV), Float64(sym_rep.max_S_err),
        req, min_safe, trap_any, trap_all, rec_mode, warn_msg,
    )
end

"""
    inspect_supercell_guard(pre, requested_nw=nothing; tol_H=1e-4, near_tol_H_eV=2e-3,
                            near_tol_S=1e-4, max_atoms=2048) -> SupercellGuardResult

Fast preflight / runtime guard for DeepH-pack directories. Immediately skips
(> 0.1 ms) when `info.json` is absent or `atoms_quantity > max_atoms`, so 10k-atom
moire/defect supercells incur zero extra I/O overhead.
"""
function inspect_supercell_guard(
    pre::AbstractString,
    requested_nw=nothing;
    tol_H::Float64=1e-4,
    near_tol_H_eV::Float64=2e-3,
    near_tol_S::Float64=1e-4,
    max_atoms::Int=512,
)::SupercellGuardResult
    req = _normalize_nw_arg(requested_nw)
    info_path = joinpath(pre, "info.json")
    poscar_path = joinpath(pre, "POSCAR")
    if !(isfile(info_path) && isfile(poscar_path))
        return _unchecked_result("not_deeph_pack_layout", req)
    end
    nat = try
        info = JSON.parsefile(info_path)
        Int(get(info, "atoms_quantity", 0))
    catch
        0
    end
    if nat <= 0
        return _unchecked_result("missing_atoms_quantity", req)
    end
    if nat > max_atoms
        return _unchecked_result("atoms_exceeds_guard_limit_$(max_atoms)", req)
    end
    loaded = try
        PrimitiveUnfold.load_deeph_pack_system(pre)
    catch err
        return _unchecked_result("load_failed:" * first(sprint(showerror, err), 120), req)
    end
    meta, H_R, S_R = loaded
    sym_rep = PrimitiveUnfold.analyze_translational_symmetry(meta, H_R, S_R; tol_H=tol_H)
    return assess_supercell_folding_trap(sym_rep, req; near_tol_H_eV=near_tol_H_eV, near_tol_S=near_tol_S)
end

function guard_to_dict(g::SupercellGuardResult)::Dict{String,Any}
    return Dict{String,Any}(
        "checked" => g.checked,
        "skip_reason" => g.skip_reason,
        "status" => String(g.status),
        "is_pristine" => g.is_pristine,
        "is_near_pristine" => g.is_near_pristine,
        "n_cells" => g.n_cells,
        "n_atoms_pc" => g.n_atoms_pc,
        "n_ao_pc" => g.n_ao_pc,
        "max_pos_err_A" => isfinite(g.max_pos_err_A) ? g.max_pos_err_A : nothing,
        "max_H_err_eV" => isfinite(g.max_H_err_eV) ? g.max_H_err_eV : nothing,
        "rms_H_err_eV" => isfinite(g.rms_H_err_eV) ? g.rms_H_err_eV : nothing,
        "max_S_err" => isfinite(g.max_S_err) ? g.max_S_err : nothing,
        "requested_nw" => g.requested_nw,
        "min_safe_nw" => g.min_safe_nw,
        "folding_trap_any" => g.folding_trap_any,
        "folding_trap_all" => g.folding_trap_all,
        "recommended_mode" => g.recommended_mode,
        "warning" => g.warning,
    )
end

end # module SupercellGuard
