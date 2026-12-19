"""
    InertiaRecover

Recovery of Sylvester inertia counts when the FP32 2N real-block factorization reports an odd or
inconsistent count (task 15). Two cases:

1. The count point lies inside the range of eigenvalues already solved at this k (`e`, sorted and
   complete between its first and last entry, as a shift-invert window is). Count again at two
   pivots placed in the middle of the widest gaps of `e` on each side of the original point. If
   `n(σR) - n(σL)` equals the number of known eigenvalues in `[σL, σR)`, the spectrum between the
   pivots is complete and the original count is exact:
       n(shift) = n(σL) + #{e ∈ [σL, shift)}.
   Otherwise return `nothing` (needs the full eigenvalues in the interval or a higher-precision
   count at this point) – an odd count is never halved and a nudged count is never relabelled.

2. The point lies outside the solved range (window-edge certification). Then only an *outward*
   move is allowed (away from the window: up for an upper edge, down for a lower edge). Extra
   eigenvalues picked up by the move can only make the edge test fail, i.e. ask for more bands;
   it can never certify a window that is not bracketed. The caller must say which direction is
   conservative.
"""
module InertiaRecover

export is_fp32_inertia_failure, safe_pivots, recover_inside, count_with_recovery, window_counter

is_fp32_inertia_failure(err) = occursin("FP32 2N inertia odd/mismatch", sprint(showerror, err)) ||
                               occursin("Inconsistent inertia", sprint(showerror, err))

"""Midpoints of the widest gaps of sorted `e` in `[lo, hi]`, widest first."""
function _gap_midpoints(e::AbstractVector{<:Real}, lo::Real, hi::Real)
    pts = Tuple{Float64,Float64}[]
    for i in 1:length(e)-1
        a, b = Float64(e[i]), Float64(e[i+1])
        (a >= lo && b <= hi) || continue
        push!(pts, (b - a, 0.5 * (a + b)))
    end
    sort!(pts; by=x -> -x[1])
    return [p[2] for p in pts]
end

"""
    safe_pivots(e, shift; min_gap=1e-3, max_tries=3) -> Vector{Tuple{Float64,Float64}}

Candidate `(σL, σR)` pairs with `σL < shift < σR`, each in the middle of a gap of known eigenvalues
at least `min_gap` wide, widest gaps first. Empty if `shift` is outside `(first(e), last(e))`.
"""
function safe_pivots(e::AbstractVector{<:Real}, shift::Real; min_gap::Float64=1e-3, max_tries::Int=3)
    (length(e) < 2 || !(Float64(first(e)) < shift < Float64(last(e)))) && return Tuple{Float64,Float64}[]
    gl = [m for m in _gap_midpoints(e, first(e), shift) if m < shift]
    gr = [m for m in _gap_midpoints(e, shift, last(e)) if m > shift]
    widths(m) = minimum(abs.(Float64.(e) .- m)) * 2
    gl = [m for m in gl if widths(m) >= min_gap]
    gr = [m for m in gr if widths(m) >= min_gap]
    out = Tuple{Float64,Float64}[]
    for i in 1:min(max_tries, length(gl), length(gr))
        push!(out, (gl[i], gr[i]))
    end
    return out
end

"""
    recover_inside(count_fn, e, shift; kw...) -> Union{Int,Nothing}

Case 1 above. `count_fn(σ)::Int` may throw on a bad factorization; such pivots are skipped.
"""
function recover_inside(count_fn::Function, e::AbstractVector{<:Real}, shift::Real; kw...)
    ef = Float64.(e)
    for (σl, σr) in safe_pivots(ef, shift; kw...)
        nl = try
            Int(count_fn(σl))
        catch err
            is_fp32_inertia_failure(err) ? nothing : rethrow()
        end
        isnothing(nl) && continue
        nr = try
            Int(count_fn(σr))
        catch err
            is_fp32_inertia_failure(err) ? nothing : rethrow()
        end
        isnothing(nr) && continue
        if nr - nl == count(x -> σl <= x < σr, ef)
            return nl + count(x -> σl <= x < Float64(shift), ef)
        end
    end
    return nothing
end

"""
    count_with_recovery(count_fn, shift; e=nothing, outward=0, steps=(5e-4, 1.5e-3, 4e-3)) -> (n, info)

Count eigenvalues below `shift`; on an FP32 inertia failure try case 1 with the known eigenvalues
`e`, then (only if `outward = +1` (upper edge) or `-1` (lower edge)) case 2 with outward steps.
`info` records how the count was obtained. Rethrows when nothing safe is possible.
"""
function count_with_recovery(count_fn::Function, shift::Real; e=nothing, outward::Int=0,
                             steps=(5e-4, 1.5e-3, 4e-3))
    try
        return Int(count_fn(shift)), (; method="direct", shift=Float64(shift))
    catch err
        is_fp32_inertia_failure(err) || rethrow()
        if !isnothing(e) && !isempty(e)
            n = recover_inside(count_fn, e, shift)
            isnothing(n) || return n, (; method="known_eigs_pivots", shift=Float64(shift))
        end
        if outward != 0
            for d in steps
                s2 = Float64(shift) + outward * d
                n2 = try
                    Int(count_fn(s2))
                catch err2
                    is_fp32_inertia_failure(err2) ? nothing : rethrow()
                end
                isnothing(n2) || return n2, (; method="outward_conservative", shift=s2)
            end
        end
        rethrow()
    end
end

"""
    window_counter(inertia_fn, e, wlo, whi; log=true) -> (shift -> Int)

Counting function for `WindowBracket` at one k-point: FP32 failures are recovered from the solved
spectrum `e`; a count point beyond the solved range at a window edge may only move outward
(upper edge up, lower edge down). With an empty `e` the plain `inertia_fn` is returned.
"""
function window_counter(inertia_fn::Function, e, wlo, whi; log::Bool=true)
    isempty(e) && return inertia_fn
    return function (shift)
        out = (!isnothing(whi) && shift >= Float64(whi) && shift > last(e)) ? 1 :
              (!isnothing(wlo) && shift <= Float64(wlo) && shift < first(e)) ? -1 : 0
        n, info = count_with_recovery(inertia_fn, shift; e=e, outward=out)
        log && info.method != "direct" &&
            @info "Inertia recovered ($(info.method)) shift=$(round(shift; digits=5)) -> $(round(info.shift; digits=5)): n=$n"
        return n
    end
end

end # module InertiaRecover
