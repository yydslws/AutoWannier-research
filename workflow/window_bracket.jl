# Single source of truth for Sylvester inertia window-bracketing certification.
#
# Certifies that a partial sorted eigenvalue slice `e` captures EVERY eigenvalue of
# the `n_total`-dimensional generalized eigenproblem H(k) c = e S(k) c inside `[wlo, whi]`,
# including when `wlo` and/or `whi` sit inside an empty band gap so `first(e) >= wlo`
# or `last(e) <= whi` without missing any band.

module WindowBracket

export interior_inertia_pivot,
       lo_edge_bracketed,
       hi_edge_bracketed,
       brackets_window

const _EDGE_EPS = 1e-9
const _PIVOT_GAP_EPS = 1e-6
const _EXTERIOR_PIVOT_EPS = 1e-5

"""
    interior_inertia_pivot(e, ref_shift) -> Union{Float64, Nothing}

Choose a well-separated pivot strictly inside `(first(e), last(e))`.
Prefers `ref_shift` when it lies strictly inside `(first(e), last(e))` with margin
`> 1e-6 eV` from every eigenvalue in `e`; otherwise selects the midpoint of the
largest gap between adjacent eigenvalues in `e` (`> 2e-6 eV`). Returns `nothing`
when `length(e) < 2` or all eigenvalues are degenerate within `2e-6 eV`.
"""
function interior_inertia_pivot(e::AbstractVector{<:Real}, ref_shift::Real)
    isempty(e) && return nothing
    e_lo = Float64(first(e))
    e_hi = Float64(last(e))
    rs = Float64(ref_shift)
    if e_lo + _PIVOT_GAP_EPS < rs < e_hi - _PIVOT_GAP_EPS &&
       minimum(x -> abs(Float64(x) - rs), e) > _PIVOT_GAP_EPS
        return rs
    elseif length(e) >= 2
        best_j = 1
        best_gap = -1.0
        @inbounds for i in 1:(length(e) - 1)
            gap = Float64(e[i + 1]) - Float64(e[i])
            if gap > best_gap
                best_gap = gap
                best_j = i
            end
        end
        return (best_gap > 2 * _PIVOT_GAP_EPS) ?
               0.5 * (Float64(e[best_j]) + Float64(e[best_j + 1])) : nothing
    end
    return nothing
end

"""
    lo_edge_bracketed(e, wlo, ref_shift, inertia_fn) -> Bool

Certify that no eigenvalues were missed in `[wlo, first(e))`.
`inertia_fn(shift::Float64) -> Int` returns the exact number of eigenvalues `< shift`.
"""
function lo_edge_bracketed(
    e::AbstractVector{<:Real},
    wlo::Real,
    ref_shift::Real,
    inertia_fn::Function,
)::Bool
    isempty(e) && return false
    wlo_f = Float64(wlo)
    Float64(first(e)) < wlo_f && return true
    n_wlo = Int(inertia_fn(wlo_f - _EDGE_EPS))
    piv = interior_inertia_pivot(e, ref_shift)
    if !isnothing(piv)
        return Int(inertia_fn(piv)) - n_wlo == count(x -> Float64(x) < piv, e)
    end
    # Single-band or fully-degenerate cluster: certify via exterior upper pivot.
    piv_hi = Float64(last(e)) + _EXTERIOR_PIVOT_EPS
    return Int(inertia_fn(piv_hi)) - n_wlo == length(e)
end

"""
    hi_edge_bracketed(e, whi, ref_shift, inertia_fn) -> Bool

Certify that no eigenvalues were missed in `(last(e), whi]`.
`inertia_fn(shift::Float64) -> Int` returns the exact number of eigenvalues `< shift`.
"""
function hi_edge_bracketed(
    e::AbstractVector{<:Real},
    whi::Real,
    ref_shift::Real,
    inertia_fn::Function,
)::Bool
    isempty(e) && return false
    whi_f = Float64(whi)
    Float64(last(e)) > whi_f && return true
    n_whi = Int(inertia_fn(whi_f + _EDGE_EPS))
    piv = interior_inertia_pivot(e, ref_shift)
    if !isnothing(piv)
        return n_whi - Int(inertia_fn(piv)) == count(x -> Float64(x) >= piv, e)
    end
    # Single-band or fully-degenerate cluster: certify via exterior lower pivot.
    piv_lo = Float64(first(e)) - _EXTERIOR_PIVOT_EPS
    return n_whi - Int(inertia_fn(piv_lo)) == length(e)
end

"""
    brackets_window(e, wlo, whi, n_total, ref_shift, inertia_fn) -> Bool

Return `true` iff sorted eigenvalues `e` capture every eigenvalue of the `n_total`-dim
generalized eigenproblem in `[wlo, whi]`, certifying in-gap edges via Sylvester inertia.
Memoizes `inertia_fn` across `lo_edge_bracketed` and `hi_edge_bracketed` so a shared
interior pivot is evaluated at most once per k-point.
"""
function brackets_window(
    e::AbstractVector{<:Real},
    wlo::Real,
    whi::Real,
    n_total::Integer,
    ref_shift::Real,
    inertia_fn::Function,
)::Bool
    length(e) == Int(n_total) && return true
    memo = Dict{Float64,Int}()
    cached_inertia(shift::Float64) = get!(memo, shift) do
        Int(inertia_fn(shift))
    end
    if isempty(e)
        return cached_inertia(Float64(whi) + _EDGE_EPS) == cached_inertia(Float64(wlo) - _EDGE_EPS)
    end
    return lo_edge_bracketed(e, wlo, ref_shift, cached_inertia) &&
           hi_edge_bracketed(e, whi, ref_shift, cached_inertia)
end

end # module WindowBracket
