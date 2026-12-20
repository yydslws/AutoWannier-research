# Task 28: replay recorded trial histories through the executing decision code
# (workflow/trial_compare.jl, the module DiagnosticRouter uses). Replaces the separate Python
# rule set (tools/capacity_decision.py) so the two cannot drift apart.
#
#   julia --project=. tools/replay_capacity.jl cases.json [out.json]
#
# cases.json: {"cases": [{"name": str, "tol_meV": num, "nf_max": int, "nfz_max": int,
#                         "history": [trial, ...]}, ...]}
# A trial holds setup keys (mode, nb, nw, kmesh, frozen, optimizer, dos_weight, ...) and
# internal metrics (rms, max, sp, ms, build_sp, build_ms); see workflow/trial_compare.jl.
# Every prefix of each history is replayed, so each step's decision is visible.

using JSON
include(joinpath(@__DIR__, "..", "workflow", "trial_compare.jl"))
using .TrialCompare

function main(args)
    cases = JSON.parsefile(args[1])["cases"]
    out = Any[]
    for c in cases
        h = c["history"]
        steps = Any[]
        for n in 1:length(h)
            d = next_action(h[1:n]; tol_meV=Float64(get(c, "tol_meV", 5.0)),
                            nf_max=Int(get(c, "nf_max", 0)), nfz_max=Int(get(c, "nfz_max", 0)))
            if n >= 2
                d["changed"] = changed_variables(h[n-1], h[n])
                d["nw_effect"] = String(nw_effect(h[n-1], h[n]; tol_meV=Float64(get(c, "tol_meV", 5.0))))
            end
            d["trial"] = get(h[n], "label", "#$n")
            push!(steps, d)
            println(rpad(c["name"], 14), rpad(string(d["trial"]), 22), rpad(d["action"], 20), rpad(d["rule"], 7),
                    n >= 2 ? "changed=$(join(d["changed"], ",")) verdict=$(get(d, "verdict", "-")) keep=$(get(d, "keep", "-"))" : "")
        end
        push!(out, Dict("name" => c["name"], "steps" => steps))
    end
    length(args) >= 2 && open(io -> JSON.print(io, Dict("replay" => out), 1), args[2], "w")
end

main(ARGS)
