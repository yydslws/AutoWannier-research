# Retry an FP32 shift-invert solve whose inner linear solver stalled mid-run (task 27).
#
# The FP32 health probe in `near_fermi_mixed_precision` only checks the factorization
# once, before Krylov-Schur starts. With the shift at the window centre of tMoS2 2.00°
# the probe passes, the FP64 iterative refinement later stalls (ir_res ~ 4e-3), the
# solver throws, and with the FP64 fallback disallowed by the memory budget the caller
# receives an EMPTY spectrum. The same k solved at E_F, window +0.05 or window -0.05
# returns every window state. This module decides when to retry and with which offset;
# the caller re-runs the solve with an explicit `shift_offset`, whose strict
# bracketing check (extra bands around sigma_eff, post-selection nearest to the
# requested shift) keeps the returned set identical in meaning.

module StallRetry

export is_inner_stall, retry_after_stall

"""
    is_inner_stall(reason) -> Bool

True when `reason` (an info["fallback_reason"] string) records an inner linear solver
stall or another exception thrown during the FP32 solve, i.e. a failure that moving the
shift can cure. Quality-gate and bracketing failures are left to the existing logic.
"""
is_inner_stall(reason::AbstractString) =
    startswith(reason, "fp32_solver_exception(") &&
    (occursin("stalled", reason) || occursin("SingularException", reason) || occursin("ZeroPivot", reason))

"""
    retry_after_stall(solve, reason, offsets) -> Union{Nothing, Tuple}

Call `solve(delta)` for each offset in `offsets` until one returns a result whose
info carries an empty `fallback_reason`; return that `(e, C, info)` with the retry
history recorded in `info`, or `nothing` when `reason` is not a stall or every offset
fails. `solve(delta)` must run the FP32 solve with `shift_offset = delta` and no FP64
fallback.
"""
function retry_after_stall(solve::Function, reason::AbstractString, offsets)
    is_inner_stall(reason) || return nothing
    tried = Dict{String,Any}[]
    for delta in offsets
        e, c, info = solve(Float64(delta))
        r = String(get(info, "fallback_reason", ""))
        push!(tried, Dict{String,Any}("delta" => Float64(delta), "fallback_reason" => r, "n" => length(e)))
        if isempty(r) && !isempty(e)
            info["stall_retry"] = Dict{String,Any}("first_reason" => String(reason), "tried" => tried)
            return e, c, info
        end
    end
    return nothing
end

end # module StallRetry
