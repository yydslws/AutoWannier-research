# Task 28: tell "changed the method" apart from "added capacity" before judging a trial.
#
# Single executing source for the capacity / route decision (DiagnosticRouter calls
# `classify_change`; tools/replay_capacity.jl replays histories through `next_action`).
#
# A trial is a Dict{String,Any} with
#   setup  : "mode" (effective subspace mode actually run), "nb", "nw", "kmesh",
#            "frozen" (bounds or margin), "optimizer", "dos_weight", "ghost_weight",
#            "energy_weight", "proj_miss_weight", "side_weight", "warm" (warm-start source)
#   metrics: "rms", "max", "sp", "ms" (internal points; non-edge counts when available),
#            "sp_edge", "ms_edge", "build_sp", "build_ms" (extra / missing levels at build points)

module TrialCompare

export changed_variables, compare_trials, nw_effect, next_action

const SETUP_KEYS = ("mode", "nb", "nw", "kmesh", "frozen", "optimizer", "dos_weight", "ghost_weight",
                    "energy_weight", "proj_miss_weight", "side_weight", "warm")
const ROUTE_KEYS = ("mode", "frozen", "optimizer", "dos_weight", "ghost_weight", "energy_weight",
                    "proj_miss_weight", "side_weight", "warm")

_get(t, k, d=nothing) = get(t, k, d)
_num(t, k) = Float64(something(_get(t, k, 0), 0))
_int(t, k) = Int(something(_get(t, k, 0), 0))

"""Setup keys whose values differ between two trials (missing keys compare as `nothing`)."""
changed_variables(a, b) = String[k for k in SETUP_KEYS if _get(a, k) != _get(b, k)]

"""
    compare_trials(prev, cur; tol_meV, count_abs=2, count_rel=0.2, rms_rel=0.1) -> Symbol

`:improved`  a defect class or the max error fell materially and nothing rose materially;
`:tradeoff`  one class fell while the other (or the max error) rose materially: keep both;
`:worse`     something rose materially, nothing fell;
`:rms_only`  counts unchanged, RMS fell by `rms_rel`: NOT an improvement for capacity decisions;
`:same`      otherwise.
"""
function compare_trials(prev, cur; tol_meV::Real=5.0, count_abs::Int=2, count_rel::Float64=0.2, rms_rel::Float64=0.1)
    thr(x) = max(count_abs, ceil(Int, count_rel * x))
    sp0, sp1, ms0, ms1 = _int(prev, "sp"), _int(cur, "sp"), _int(prev, "ms"), _int(cur, "ms")
    sp_down, sp_up = sp1 <= sp0 - thr(sp0), sp1 >= sp0 + thr(sp0)
    ms_down, ms_up = ms1 <= ms0 - thr(ms0), ms1 >= ms0 + thr(ms0)
    mx0, mx1 = _num(prev, "max"), _num(cur, "max")
    max_up = mx1 > 1.5 * mx0 + Float64(tol_meV)
    max_down = mx0 > 1.5 * mx1 + Float64(tol_meV)     # e.g. Cu4 NW 144 -> 152: 287 -> 27 meV at 0/3 both
    fell = sp_down || ms_down || max_down
    rose = sp_up || ms_up || max_up
    fell && rose && return :tradeoff
    fell && return :improved
    rose && return :worse
    r0, r1 = _num(prev, "rms"), _num(cur, "rms")
    (r0 > 0 && r1 < (1 - rms_rel) * r0) && return :rms_only
    return :same
end

"""
    nw_effect(prev, cur; kw...) -> Symbol

Judge an NW increase only when NW is the ONLY setup change and it actually grew;
otherwise `:not_comparable` (a route change is a candidate comparison, never evidence
that more NW stopped helping).
"""
function nw_effect(prev, cur; kw...)
    ch = changed_variables(prev, cur)
    (ch == ["nw"] && _int(cur, "nw") > _int(prev, "nw")) || return :not_comparable
    v = compare_trials(prev, cur; kw...)
    return v === :improved ? :helped : (v === :tradeoff ? :tradeoff : :no_gain)
end

_ok(t, tol) = _num(t, "rms") <= tol && _int(t, "sp") == 0 && _int(t, "ms") == 0

"""
    next_action(history; tol_meV, nf_max, nfz_max, outer_brackets=true, outer_margin_eV=nothing,
                buffer_eV=0.3, headroom=0.25, nw_step=1.25, probed_back=false, nb_cap=nothing) -> Dict

Order: outer coverage (raise NB) -> NW floor -> route change / trade-off (keep both, act on the
error source: extra levels already at build points -> Joint side constraint; build complete
and internal points miss states -> Split capacity / side allocation) -> accept -> NW ladder
judged only on NW-only changes -> k-mesh only when build points are complete and extra NW no
longer helps.
"""
function next_action(history::AbstractVector; tol_meV::Real=5.0, nf_max::Int=0, nfz_max::Int=0,
                     outer_brackets::Bool=true, outer_margin_eV=nothing, buffer_eV::Real=0.3,
                     headroom::Real=0.25, nw_step::Real=1.25, probed_back::Bool=false)
    cur = history[end]
    prev = length(history) >= 2 ? history[end-1] : nothing
    nb, nw = _int(cur, "nb"), _int(cur, "nw")
    out(action, rule, reason; kw...) = Dict{String,Any}("action" => action, "rule" => rule, "reason" => reason,
                                                       "nb" => nb, "nw" => nw, "kmesh" => _get(cur, "kmesh"),
                                                       (String(k) => v for (k, v) in kw)...)
    if !outer_brackets || (!isnothing(outer_margin_eV) && outer_margin_eV < buffer_eV)
        return out("raise_nb", "R1", "outer spectrum does not bracket the window with the buffer")
    end
    floor_nw = max(nf_max, nfz_max + 1)
    nw < floor_nw && return out("raise_nw_floor", "R2", "NW below max(nf_max, nfz_max+1)";
                                nw=min(nb, ceil(Int, floor_nw * (1 + headroom))))
    tol = Float64(tol_meV)
    source_action() = _int(cur, "build_sp") > 0 ?
        out("adjust_joint", "R5", "extra levels already at build points: constrain Joint (side term), keep the mesh") :
        (_int(cur, "build_ms") == 0 && _int(cur, "ms") > 0 ?
         out("split_capacity", "R5", "build points complete, internal points miss states: Split NW / side allocation") :
         out("compare_candidates", "R5", "keep both, compare on internal points"))
    if prev !== nothing
        ch = changed_variables(prev, cur)
        v = compare_trials(prev, cur; tol_meV=tol)
        route_changed = any(k -> k in ROUTE_KEYS, ch)
        if route_changed
            r = source_action()
            r["route_change"] = ch
            r["verdict"] = String(v)
            r["keep"] = v === :tradeoff ? "both" : (v === :improved ? "current" : (v === :worse ? "previous" : "both"))
            return r
        end
        if v === :tradeoff
            r = source_action(); r["verdict"] = "tradeoff"; r["keep"] = "both"
            return r
        end
    end
    if _ok(cur, tol)
        if !probed_back && prev !== nothing && nw > _int(prev, "nw")
            nb_ = (_int(prev, "nw") + nw) ÷ 2
            _int(prev, "nw") < nb_ < nw && return out("probe_smaller_nw", "accept", "within tolerance; probe a smaller NW once"; nw=nb_)
        end
        return out("accept", "accept", "internal errors within tolerance")
    end
    _int(cur, "build_ms") > 0 && return out("raise_nw", "R3", "target states lost at build points"; nw=min(nb, ceil(Int, nw * nw_step)))
    _int(cur, "build_sp") > 0 && return out("adjust_joint", "R5", "extra levels at build points: Joint constraint before any mesh change")
    eff = prev === nothing ? :first : nw_effect(prev, cur; tol_meV=tol)
    if eff === :first || eff === :helped
        nw2 = min(nb - 1, ceil(Int, nw * nw_step))
        nw2 > nw && return out("raise_nw", "R3", eff === :first ? "first step" : "NW-only increase helped"; nw=nw2)
    end
    if eff === :no_gain && !probed_back && _int(prev, "nw") + 1 < nw
        return out("probe_smaller_nw", "R4", "NW-only increase gave no gain; probe between once"; nw=(_int(prev, "nw") + nw) ÷ 2)
    end
    if eff === :not_comparable
        return out("compare_candidates", "R4", "last change was not NW-only: no evidence about NW; compare candidates")
    end
    km = _get(cur, "kmesh")
    km2 = km === nothing ? nothing : [k > 1 ? k + 1 : k for k in km]
    return out("refine_kmesh", "R4", "build points complete and an NW-only increase no longer helps"; kmesh=km2)
end

end # module TrialCompare
