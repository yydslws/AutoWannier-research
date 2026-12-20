using Test
include(joinpath(@__DIR__, "..", "workflow", "stall_retry.jl"))
using .StallRetry

const STALL = "fp32_solver_exception(fp32_ir_gmres_stalled(ir_res=0.0042, gmres_res=3.2e-8))"

@testset "StallRetry" begin
    @test is_inner_stall(STALL)
    @test !is_inner_stall("post_solve_quality_gate_failed(ok=false, res=1e-3, orth=0.0)")
    @test !is_inner_stall("shift_offset_not_strictly_bracketed(ef=8.4, sigma_eff=8.445, r_sel=0.1, range=[8.3, 8.5])")
    @test !is_inner_stall("")

    # not a stall: never calls the solver
    calls = Float64[]
    @test isnothing(retry_after_stall(d -> (push!(calls, d); ([1.0], zeros(1, 1), Dict("fallback_reason" => ""))),
                                      "post_solve_quality_gate_failed(x)", [0.045]))
    @test isempty(calls)

    # first offset stalls again, second is clean
    solve(d) = d == 0.045 ? (Float64[], zeros(1, 0), Dict{String,Any}("fallback_reason" => STALL)) :
                            ([8.1, 8.39], zeros(2, 2), Dict{String,Any}("fallback_reason" => ""))
    r = retry_after_stall(solve, STALL, [0.045, -0.045, 0.085])
    @test !isnothing(r)
    e, _, info = r
    @test e == [8.1, 8.39]
    @test length(info["stall_retry"]["tried"]) == 2
    @test info["stall_retry"]["tried"][1]["delta"] == 0.045

    # a clean reason with an empty spectrum is not accepted
    @test isnothing(retry_after_stall(d -> (Float64[], zeros(1, 0), Dict{String,Any}("fallback_reason" => "")), STALL, [0.045]))

    # every offset fails -> nothing (caller keeps the original empty result and reason)
    @test isnothing(retry_after_stall(d -> (Float64[], zeros(1, 0), Dict{String,Any}("fallback_reason" => STALL)), STALL, [0.045, -0.045]))
end
