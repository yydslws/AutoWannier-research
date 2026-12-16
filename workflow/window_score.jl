# Single source of truth for strict in-window Wannier-vs-AO state matching in Julia.
#
# Prevents out-of-window Wannier eigenvalues from matching in-window AO target states
# (which previously masked missing bands as unmatched_targets == 0 whenever nw >= nt).

module WindowScore

export match_in_window

"""
    match_in_window(target, energies, win_global, limit, match_fn; sweep_thresholds=())

Match `target` AO energies against `energies` (Wannier eigenvalues) using `match_fn`.
When `win_global = (wlo, whi)` is provided, Wannier matching candidates are restricted
STRICTLY to `w_in = [e in energies : wlo <= e <= whi]` so escaped out-of-window Wannier
states can NEVER hide missing target bands.

Returns `(; a, b, i_m, j_m, diff_full, cand_idx, sweep_pairs)` where `b` and `j_m`
are 1-based indices into the full `energies` vector.
"""
function match_in_window(
    target::AbstractVector{<:Real},
    energies::AbstractVector{<:Real},
    win_global::Union{Nothing,NTuple{2,Float64}},
    limit::Union{Nothing,Float64},
    match_fn::Function;
    sweep_thresholds=(),
)
    nt = length(target)
    ne = length(energies)
    diff_full = Matrix{Float64}(undef, nt, ne)
    @inbounds for j in 1:ne, i in 1:nt
        diff_full[i, j] = Float64(target[i]) - Float64(energies[j])
    end

    cand_idx = if !isnothing(win_global)
        wlo, whi = win_global
        findall(e -> wlo <= Float64(e) <= whi, energies)
    else
        collect(1:ne)
    end

    nc = length(cand_idx)
    if nt == 0 || nc == 0
        empty_sweep = Dict{Any,Tuple{Vector{Int},Vector{Int}}}(
            thr => (Int[], Int[]) for thr in sweep_thresholds
        )
        return (; a=Int[], b=Int[], i_m=Int[], j_m=Int[], diff_full, cand_idx, sweep_pairs=empty_sweep)
    end

    diff_c = Matrix{Float64}(undef, nt, nc)
    @inbounds for jc in 1:nc
        j_orig = cand_idx[jc]
        for i in 1:nt
            diff_c[i, jc] = diff_full[i, j_orig]
        end
    end

    a_c, b_c = match_fn(diff_c, nothing)
    b = Int[cand_idx[jc] for jc in b_c]
    if isnothing(limit)
        i_m, j_m = a_c, b
    else
        i_c, j_c = match_fn(diff_c, limit)
        i_m = i_c
        j_m = Int[cand_idx[jc] for jc in j_c]
    end

    sweep_pairs = Dict{Any,Tuple{Vector{Int},Vector{Int}}}()
    for thr in sweep_thresholds
        x_c, y_c = match_fn(diff_c, Float64(thr))
        sweep_pairs[thr] = (x_c, Int[cand_idx[jc] for jc in y_c])
    end

    return (; a=a_c, b, i_m, j_m, diff_full, cand_idx, sweep_pairs)
end

end # module WindowScore
