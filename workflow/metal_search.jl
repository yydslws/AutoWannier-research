"""
    MetalSearch

Tasks 46-47 (metal windows, edge-buffered metrics present on every candidate). One set of physical
quantities decides which candidate is kept, whether a step helped, and where the NW search goes next:

  near  = near-E_F spurious + missing      (first)
  deep  = spurious + missing away from both window edges
  total = true spurious + true missing     (spurious counted too: an NW step that turns missing
                                            states into spurious ones is not progress)
  rms   = edge-buffered RMS of the internal points (`edge_match.rms_meV`), compared with the user's tol

Steps are compared on the same mesh, the same NB and the same method, in the order they were built
(an NW step down counts as a step).
"""
module MetalSearch

export defect_key, step_better, step_worse, last_step, nw_step_weak, refine_seed_nw, descend_nw, search_state, screen_order

_em(r) = isnothing(r) ? nothing : get(r, "edge_match", nothing)
_i(e, k) = Int(get(e, k, 0))
near(e) = _i(e, "near_ef_missing") + _i(e, "near_ef_spurious")
deep(e) = _i(e, "deep_missing") + _i(e, "deep_spurious")
total(e) = _i(e, "true_missing") + _i(e, "true_spurious")
rms(e) = Float64(get(e, "rms_meV", Inf))
defect_key(e) = (near(e), deep(e), total(e))
_nw(r) = Int(get(r, "num_wann", 0))
_method(r) = String(something(get(r, "subspace_opt_mode_effective", nothing), get(r, "subspace_opt_mode", ""), ""))

"""
`cur` is better than `prev`: fewer defects in the order near, deep, total; or the same defects with the
RMS crossing from above tol to within tol, or a clear RMS gain (> max(5 %, tol/4)).
"""
function step_better(prev, cur, tol::Real)
    ep, ec = _em(prev), _em(cur)
    isnothing(ec) && return false
    isnothing(ep) && return true
    kp, kc = defect_key(ep), defect_key(ec)
    kc < kp && return true
    kc > kp && return false
    rp, rc = rms(ep), rms(ec)
    (rp > tol && rc <= tol) && return true
    return rp - rc > max(0.05 * rp, 0.25 * Float64(tol))
end

"""`cur` added near-E_F defects, or kept them and added deep or total defects."""
function step_worse(prev, cur)
    ep, ec = _em(prev), _em(cur)
    (isnothing(ep) || isnothing(ec)) && return false
    near(ec) > near(ep) && return true
    near(ec) < near(ep) && return false
    return deep(ec) > deep(ep) || total(ec) > total(ep)
end

"""Last two candidates built on `mesh` with `nb` bands and the same method, distinct NW, in build order."""
function last_step(results, mesh, nb::Int)
    rs = [r for r in results if !isnothing(_em(r)) && Int.(get(r, "kmesh", Int[])) == Int.(mesh) &&
          Int(get(r, "outer_nb", -1)) == nb]
    isempty(rs) && return nothing
    cur = rs[end]
    i = findlast(r -> _nw(r) != _nw(cur) && _method(r) == _method(cur), rs[1:end-1])
    return isnothing(i) ? nothing : (prev=rs[i], cur=cur)
end

"""
Task 42 signal with the task-47 quantities: the last NW step UP on this mesh/NB did not reduce near-E_F
defects and removed less than half of all window defects (spurious included). Not raised when the
larger NW is already clean near E_F with at most two edge defects and none deep.
"""
function nw_step_weak(results, mesh, nb::Int)
    st = last_step(results, mesh, nb)
    (isnothing(st) || _nw(st.cur) <= _nw(st.prev)) && return false
    ep, ec = _em(st.prev), _em(st.cur)
    (near(ec) == 0 && total(ec) <= 2 && deep(ec) == 0) && return false
    return near(ec) >= near(ep) && total(ec) > 0.5 * total(ep)
end

"""
Task 46: NW to carry onto a denser mesh -- the smallest NW of the old mesh that is clean near E_F with
the RMS within tol; `nothing` if there is none (then the current best is used).
"""
function refine_seed_nw(results, mesh, tol::Real)
    rs = [r for r in results if !isnothing(_em(r)) && Int.(get(r, "kmesh", Int[])) == Int.(mesh) &&
          near(_em(r)) == 0 && rms(_em(r)) <= tol]
    return isempty(rs) ? nothing : minimum(_nw, rs)
end

"""One step down (~10 %, nearest multiple of `q`), inside [nw_lo, nw). `nothing` if no lower NW is legal."""
function descend_nw(nw::Int, nw_lo::Int; frac::Real=0.10, q::Int=8)
    t = q * round(Int, (1 - frac) * nw / q)
    t >= nw && (t = nw - q)
    t = max(t, nw_lo)
    return t < nw ? t : nothing
end

"""
Facts for the metal rules on a refined mesh (task 46), from the candidates of `mesh`/`nb`:
`down_tried` an NW below the first refined-mesh NW was built; `down_helped` the best lower NW is better
than the best higher-or-equal one; `up_tried` an NW above it was built; `up_helped` the last step up on this mesh (or, before any, on the
previous mesh) was better; `sp_grew` the last step up added spurious states.
"""
function search_state(results, mesh, nb::Int, tol::Real; first_nw=nothing, prev_mesh=nothing, prev_nb=nothing)
    rs = [r for r in results if !isnothing(_em(r)) && Int.(get(r, "kmesh", Int[])) == Int.(mesh) &&
          Int(get(r, "outer_nb", -1)) == nb]
    nw0 = isnothing(first_nw) ? (isempty(rs) ? 0 : _nw(rs[1])) : Int(first_nw)
    lower = [r for r in rs if _nw(r) < nw0]; upper = [r for r in rs if _nw(r) >= nw0]
    best(v) = isempty(v) ? nothing : v[argmin([(defect_key(_em(r)), rms(_em(r))) for r in v])]
    down_helped = !isempty(lower) && step_better(best(upper), best(lower), tol)
    st = last_step(results, mesh, nb)
    up = !isnothing(st) && _nw(st.cur) > _nw(st.prev) ? st :
         (isnothing(prev_mesh) ? nothing : last_step(results, prev_mesh, something(prev_nb, nb)))
    up_ok = !isnothing(up) && _nw(up.cur) > _nw(up.prev)
    return (; down_tried=!isempty(lower), down_helped, up_tried=any(r -> _nw(r) > nw0, rs),
              up_helped=up_ok && step_better(up.prev, up.cur, tol),
              sp_grew=up_ok && _i(_em(up.cur), "true_spurious") > _i(_em(up.prev), "true_spurious"))
end

"""
Task 50: order of the first metal screen -- the top candidate first, then a mid-high one (~3/4 of the top,
multiple of `q`) if it lies between the top and the next lower candidate, then the rest downward. The
caller stops at the first candidate that passes and skips lower ones once a candidate misses states.
"""
function screen_order(cands::AbstractVector{<:Integer}; lo::Int=0, q::Int=8, frac::Real=0.75)
    c = sort!(unique(Int.(cands)); rev=true)
    isempty(c) && return c
    mid = max(lo, q * cld(ceil(Int, frac * c[1]), q))
    nxt = length(c) >= 2 ? c[2] : lo - 1
    (nxt + q <= mid < c[1]) && insert!(c, 2, mid)
    return c
end

end # module MetalSearch
