# Contract of the few-band CLI outcome (regression guard for the 45f37f8 rollback):
# AW_CONFIG, required target specification, tolerance, three-state report, exit codes.
using Test, JSON, LinearAlgebra
include("../../workflow/fewband_lib.jl")
using .FewbandLib
const FL = FewbandLib

@testset "fewband configuration" begin
    mktempdir() do pre
        @test_throws ErrorException load_options(pre; env=Dict("AW_CONFIG"=>joinpath(pre,"absent.toml")))
        write(joinpath(pre,"other.toml"),"target_count = 4\n")
        opts, path, src = load_options(pre; env=Dict("AW_CONFIG"=>joinpath(pre,"other.toml")))
        @test opts["target_count"] == 4 && src == "AW_CONFIG"
        @test load_options(pre; env=Dict())[3] == "none"
        write(joinpath(pre,"wannier.toml"),"target_halfwidth_eV = 0.5\n")
        @test load_options(pre; env=Dict())[1]["target_halfwidth_eV"] == 0.5
    end
    @test_throws ErrorException target_spec(Dict())
    @test target_spec(Dict(); auto_target=true).auto
    @test target_spec(Dict("auto_target"=>true)).auto
    @test !target_spec(Dict("target_count"=>4); auto_target=true).auto
    @test_throws ErrorException target_spec(Dict("target_count"=>3))
    @test_throws ErrorException target_spec(Dict("target_count"=>2,"target_halfwidth_eV"=>0.1))
    @test_throws ErrorException target_spec(Dict("target_halfwidth_eV"=>-1))
    @test target_spec(Dict("target_window_eV"=>[-12.0, 0.0])).window == (-12.0, 0.0)
    @test !target_spec(Dict("target_window_eV"=>[-12.0, 0.0]); auto_target=true).auto
    @test_throws ErrorException target_spec(Dict("target_window_eV"=>[1.0, 0.0]))
    @test_throws ErrorException target_spec(Dict("target_window_eV"=>[-1.0, 1.0],"target_count"=>4))
    @test parse_cli(["a","b"]).auto_target == false
    @test parse_cli(["a","b","--auto-target"]).auto_target
    @test_throws ArgumentError parse_cli(["a","b","--bogus"])
end

@testset "fewband parameter controller" begin
    p, src, manual = resolve_parameters(Dict(), 1000)
    @test judge_quality(Dict("target_rms_meV"=>3.), p)[1] == "passed"
    @test judge_quality(Dict("target_rms_meV"=>3.), merge(p, Dict("tolerance_meV"=>1.)))[1] == "failed"
    @test p["tolerance_meV"] == 5.0 && src["tolerance_meV"] == "default"
    @test p["num_band"] == 32 && src["num_band"] == "controller" && isempty(manual)
    p, src, _ = resolve_parameters(Dict(), 1000; target_hint=12)
    @test p["num_band"] == 50
    @test resolve_parameters(Dict(), 10)[1]["num_band"] == 8
    p, src, manual = resolve_parameters(Dict("kmesh"=>[6,6,1],"tolerance_meV"=>5.0,"num_band"=>40), 1000)
    @test p["kmesh"] == [6,6,1] && manual == ["kmesh","num_band","tolerance_meV"]
    @test_throws ErrorException resolve_parameters(Dict("tolerance_meV"=>0), 100)
    @test_throws ErrorException resolve_parameters(Dict("tolerance_meV"=>Inf), 100)
    @test_throws ErrorException resolve_parameters(Dict("kmesh"=>[4,4]), 100)
    @test_throws ErrorException resolve_parameters(Dict("scdm_entanglement_kernel"=>"box"), 100)
    p, _, _ = resolve_parameters(Dict("num_wann_candidates"=>[4,6,40]), 1000)
    @test num_wann_candidates(Dict(), p, 4) == [4,6]
    @test num_wann_candidates(Dict("num_wann"=>5), p, 4) == [5]
    @test num_wann_candidates(Dict(), resolve_parameters(Dict(),1000)[1], 4) == [8]
    r = [Dict("num_wann"=>8,"target_rms_meV"=>1.0,"unmatched_targets"=>0,"unmatched_inside_target_span"=>2),
         Dict("num_wann"=>6,"target_rms_meV"=>3.0,"unmatched_targets"=>0,"unmatched_inside_target_span"=>0),
         Dict("num_wann"=>4,"target_rms_meV"=>nothing,"unmatched_targets"=>1)]
    @test choose_candidate(r)["num_wann"] == 6
end

@testset "fewband three-state outcome" begin
    params = resolve_parameters(Dict(), 100)[1]
    mktempdir() do dir
        report = Dict{String,Any}()
        @test FL.finalize!(report, dir, nothing; error="boom") == FL.EXIT_FAILED
        @test report["status"] == "failed" && report["process"]["status"] == "error"
        @test report["quality"]["status"] == "not_evaluated"
        @test JSON.parsefile(joinpath(dir,"report.json"))["exit_code"] == 1
        @test report["error_code"] == "ERR_RUNTIME"
        report = Dict{String,Any}("target_rms_meV"=>0.1,"unmatched_targets"=>0)
        @test FL.finalize!(report, dir, params) == FL.EXIT_FILES_INCOMPLETE
        @test report["process"]["status"] == "completed" && report["files"]["status"] == "incomplete"
        for f in FL.REQUIRED_FILES
            write(joinpath(dir,f),"x")
        end
        report = Dict{String,Any}("target_rms_meV"=>0.1,"unmatched_targets"=>0,"excess_window_states"=>0)
        @test FL.finalize!(report, dir, params) == FL.EXIT_PASSED
        @test report["status"] == "passed" && report["quality"]["status"] == "passed" && report["error_code"] == "OK"
        report = Dict{String,Any}("target_rms_meV"=>124.6,"unmatched_targets"=>0)
        @test FL.finalize!(report, dir, params) == FL.EXIT_QUALITY_FAILED
        @test report["status"] == "quality_failed" && report["files"]["status"] == "complete"
        report = Dict{String,Any}("target_rms_meV"=>0.1,"unmatched_targets"=>0,"unmatched_inside_target_span"=>3)
        @test FL.finalize!(report, dir, params) == FL.EXIT_QUALITY_FAILED
        report = Dict{String,Any}("target_rms_meV"=>nothing,"unmatched_targets"=>2)
        @test FL.finalize!(report, dir, params) == FL.EXIT_QUALITY_FAILED
    end
end

@testset "hold-out validation points" begin
    for mesh in ([8, 8, 8], [12, 12, 1], [16, 1, 1], [4, 4, 1], [10, 10, 10])
        hp = holdout_points(mesh)
        @test length(hp) == prod(mesh)
        @test all(k -> all(ax -> mesh[ax] > 1 || k[ax] == 0.0, 1:3), hp)
        @test all(k -> all(0.0 .<= k .< 1.0), hp)
        # Disjoint from the training mesh and every refined mesh the controller may use
        for m2 in (mesh, mesh .+ 2 .* (mesh .> 1), 2 .* mesh, [24, 24, 24], [6, 6, 6])
            @test points_disjoint_from_mesh(hp, m2)
        end
        # Disjoint from both selection sets: plain half-grid and the sqrt(2)/100 shifted half-grid
        sel = [(collect(I.I) .- 0.5) ./ mesh for I in CartesianIndices(Tuple(mesh))]
        for k in sel
            k[mesh .== 1] .= 0
        end
        sel_irr = [mod.(k .+ [mesh[ax] > 1 ? sqrt(2.0) / 100.0 : 0.0 for ax in 1:3], 1.0) for k in sel]
        dmin(a, b) = minimum(norm(mod.(x .- y .+ 0.5, 1.0) .- 0.5) for x in a, y in b)
        @test dmin(hp, sel) > 1e-4
        @test dmin(hp, sel_irr) > 1e-4
    end
end

@testset "hold-out mesh density" begin
    @test holdout_mesh_for([10, 10, 10], 18) == [16, 16, 16]
    @test holdout_mesh_for([12, 12, 12], 18) == [16, 16, 16]
    @test holdout_mesh_for([12, 12, 1], 30) == [64, 64, 1]
    @test holdout_mesh_for([20, 20, 20], 18) == [20, 20, 20]
    @test holdout_mesh_for([16, 1, 1], 8) == [4000, 1, 1]
    @test holdout_mesh_for([4, 4, 1], 14092) == [4, 4, 1]
    @test holdout_mesh_for([6, 6, 1], 145132) == [3, 3, 1]
    @test holdout_mesh_for([6, 6, 6], 100000) == [3, 3, 3]
    @test prod(holdout_mesh_for([8, 8, 10], 72)) >= 4000
end

@testset "tolerance-aware refine_kmesh caps" begin
    B3 = Matrix{Float64}(I, 3, 3)
    # Tiny 3D cells (n<=64) unlock 14^3 at 5 meV and 16^3 at <=1.5 meV
    @test refine_kmesh([12, 12, 12], [true, true, true], B3, 32, 16; tol_meV=5.0) == [14, 14, 14]
    @test refine_kmesh([14, 14, 14], [true, true, true], B3, 32, 16; tol_meV=5.0) === nothing
    @test refine_kmesh([14, 14, 14], [true, true, true], B3, 32, 16; tol_meV=1.0) == [16, 16, 16]
    @test refine_kmesh([16, 16, 16], [true, true, true], B3, 32, 16; tol_meV=1.0) === nothing
    # Larger 3D cells (n>64) stay capped at 12^3
    @test refine_kmesh([12, 12, 12], [true, true, true], B3, 84, 48; tol_meV=1.0) === nothing
    # 2D cells unlock up to 20x20 at <=1.5 meV
    @test refine_kmesh([16, 16, 1], [true, true, false], B3, 26, 12; tol_meV=5.0) === nothing
    @test refine_kmesh([16, 16, 1], [true, true, false], B3, 26, 12; tol_meV=1.0) == [20, 20, 1]
    @test refine_kmesh([20, 20, 1], [true, true, false], B3, 26, 12; tol_meV=1.0) === nothing
end

@testset "output retention policy and disk usage" begin
    # 1. CLI parsing (must not pollute cli.overrides or manual_parameters)
    c_def = parse_cli(["in_dir", "out_dir"])
    @test c_def.output_policy === nothing && c_def.keep_cache === nothing && c_def.keep_temp === nothing
    c_min = parse_cli(["in_dir", "-o", "out_dir", "--output-policy", "minimal", "--keep-cache", "--no-keep-temp"])
    @test c_min.output_policy == "minimal" && c_min.keep_cache === true && c_min.keep_temp === false
    @test isempty(c_min.overrides)
    c_dbg = parse_cli(["in_dir", "-o", "out_dir", "--output-policy", "debug", "--no-keep-cache", "--keep-temp"])
    @test c_dbg.output_policy == "debug" && c_dbg.keep_cache === false && c_dbg.keep_temp === true
    @test_throws ArgumentError parse_cli(["in_dir", "-o", "out_dir", "--output-policy", "invalid_mode"])

    # 2. Policy resolution & CLI > config > default precedence
    p_def = resolve_output_policy(Dict{String,Any}())
    @test p_def.policy == "research" && p_def.policy_source == "default"
    @test p_def.keep_winner_matrices && !p_def.keep_candidate_matrices && p_def.keep_candidate_metadata
    @test p_def.failed_diagnostics_level == "detailed" && !p_def.keep_cache && !p_def.keep_temp

    p_cfg = resolve_output_policy(Dict{String,Any}("output_policy" => "debug", "keep_temp" => true))
    @test p_cfg.policy == "debug" && p_cfg.policy_source == "config"
    @test p_cfg.keep_candidate_matrices && p_cfg.keep_cache && p_cfg.keep_temp
    @test p_cfg.failed_diagnostics_level == "full"

    p_cli = resolve_output_policy(Dict{String,Any}("output_policy" => "debug"); cli_policy="minimal", cli_keep_cache=true)
    @test p_cli.policy == "minimal" && p_cli.policy_source == "cli"
    @test !p_cli.keep_winner_matrices && !p_cli.keep_candidate_metadata && p_cli.keep_cache
    @test p_cli.failed_diagnostics_level == "summary"

    # Output policy TOML keys must not inflate manual parameter counts
    _, _, manual = resolve_parameters(Dict{String,Any}("output_policy" => "minimal", "keep_cache" => false, "keep_temp" => false), 100)
    @test isempty(manual)

    # 3. build_candidates_summary diagnostics levels
    params = resolve_parameters(Dict{String,Any}("tolerance_meV" => 5.0), 100)[1]
    res_list = [
        Dict{String,Any}("candidate_id" => "base-nw-4", "phase" => "base", "num_wann" => 4, "target_rms_meV" => 12.0, "target_max_meV" => 80.0, "unmatched_targets" => 0),
        Dict{String,Any}("candidate_id" => "base-nw-6", "phase" => "base", "num_wann" => 6, "target_rms_meV" => 1.5, "target_max_meV" => 3.2, "unmatched_targets" => 0),
    ]
    failed_list = [
        Dict{String,Any}("candidate_id" => "base-nw-2", "phase" => "base", "num_wann" => 2, "error_type" => "ErrorException",
                         "error_message" => "rank deficient", "backtrace" => "stacktrace line 1\nstacktrace line 2"),
    ]
    s_min = build_candidates_summary(res_list, failed_list, 2, params, resolve_output_policy(Dict{String,Any}(); cli_policy="minimal"))
    s_res = build_candidates_summary(res_list, failed_list, 2, params, resolve_output_policy(Dict{String,Any}(); cli_policy="research"))
    s_dbg = build_candidates_summary(res_list, failed_list, 2, params, resolve_output_policy(Dict{String,Any}(); cli_policy="debug"))
    @test s_res["chosen_candidate_id"] == "base-nw-6"
    @test occursin("base-nw-6", s_res["selection_rationale"])
    @test haskey(s_min["candidates"][1], "failure_summary") && !haskey(s_min["candidates"][1], "failure_diagnostics")
    @test haskey(s_res["candidates"][1], "failure_diagnostics")
    @test !haskey(s_res["failed_candidates"][1], "backtrace")
    @test haskey(s_dbg["failed_candidates"][1], "backtrace")

    # 4. apply_output_policy! & measure_disk_usage across minimal / research / debug + external cache protection
    function _make_fixture_tree(root_dir)
        mkpath(joinpath(root_dir, "candidates", "base-nw-4"))
        mkpath(joinpath(root_dir, "exact_pao"))
        mkpath(joinpath(root_dir, "temp"))
        mkpath(joinpath(root_dir, "wannier90"))
        for f in FL.REQUIRED_FILES
            write(joinpath(root_dir, f), "required:" * repeat("a", 200))
        end
        write(joinpath(root_dir, "candidates_summary.json"), "{\"chosen_candidate_id\":\"base-nw-6\"}")
        write(joinpath(root_dir, "W_AO.h5"), repeat("W", 8000))
        write(joinpath(root_dir, "H_k_wann.h5"), repeat("H", 4000))
        write(joinpath(root_dir, "U_optimized.h5"), repeat("U", 4000))
        write(joinpath(root_dir, "reference_selection.json"), repeat("R", 3000))
        write(joinpath(root_dir, "candidates", "base-nw-4", "metrics.json"), "{\"target_rms_meV\":12.0}")
        write(joinpath(root_dir, "candidates", "base-nw-4", "W_AO.h5"), repeat("C", 16000))
        write(joinpath(root_dir, "candidates", "base-nw-4", "wannier90_hr.dat"), repeat("D", 6000))
        write(joinpath(root_dir, "candidates", "base-nw-4", "reference.json"), repeat("F", 6000))
        write(joinpath(root_dir, "exact_pao", "overlaps.h5"), repeat("P", 5000))
        write(joinpath(root_dir, "temp", "dock.tmp"), repeat("T", 2000))
        write(joinpath(root_dir, "wannier90", "aw.mmn"), repeat("M", 5000))
    end

    mktempdir() do base
        ext_cache = joinpath(base, "shared_eigen_cache")
        mkpath(ext_cache)
        write(joinpath(ext_cache, "k0.jls"), repeat("E", 1024))

        d_min = joinpath(base, "run_min"); _make_fixture_tree(d_min)
        d_res = joinpath(base, "run_res"); _make_fixture_tree(d_res)
        d_dbg = joinpath(base, "run_dbg"); _make_fixture_tree(d_dbg)

        du_min = apply_output_policy!(d_min, resolve_output_policy(Dict{String,Any}(); cli_policy="minimal"), Dict{String,Any}(); external_cache_dir=ext_cache)
        du_res = apply_output_policy!(d_res, resolve_output_policy(Dict{String,Any}(); cli_policy="research"), Dict{String,Any}(); external_cache_dir=ext_cache)
        du_dbg = apply_output_policy!(d_dbg, resolve_output_policy(Dict{String,Any}(); cli_policy="debug"), Dict{String,Any}(); external_cache_dir=ext_cache)

        # Required deliverables survive in all 3 modes
        for d in (d_min, d_res, d_dbg)
            for f in FL.REQUIRED_FILES
                @test isfile(joinpath(d, f))
            end
            @test isfile(joinpath(d, "candidates_summary.json"))
        end
        # External shared cache is NEVER deleted and is reported read-only
        @test isfile(joinpath(ext_cache, "k0.jls"))
        @test du_min["external_cache_bytes"] == 1024

        # minimal prunes candidates/, winner .h5, exact_pao/, temp/, wannier90/
        @test !isdir(joinpath(d_min, "candidates"))
        @test !isfile(joinpath(d_min, "W_AO.h5"))
        @test !isdir(joinpath(d_min, "exact_pao"))
        @test !isdir(joinpath(d_min, "temp"))
        @test !isdir(joinpath(d_min, "wannier90"))
        @test du_min["reclaimed_bytes"] > 0

        # research keeps winner .h5 + candidate metrics.json + wannier90/, prunes candidate large matrices + exact_pao + temp
        @test isfile(joinpath(d_res, "W_AO.h5"))
        @test isfile(joinpath(d_res, "candidates", "base-nw-4", "metrics.json"))
        @test !isfile(joinpath(d_res, "candidates", "base-nw-4", "W_AO.h5"))
        @test !isfile(joinpath(d_res, "candidates", "base-nw-4", "wannier90_hr.dat"))
        @test !isfile(joinpath(d_res, "candidates", "base-nw-4", "reference.json"))
        @test !isdir(joinpath(d_res, "exact_pao"))
        @test !isdir(joinpath(d_res, "temp"))
        @test isdir(joinpath(d_res, "wannier90"))
        @test du_res["reclaimed_bytes"] > 0

        # debug keeps winner .h5 + candidate large matrices + exact_pao/, prunes temp/ by default
        @test isfile(joinpath(d_dbg, "candidates", "base-nw-4", "W_AO.h5"))
        @test isdir(joinpath(d_dbg, "exact_pao"))
        @test !isdir(joinpath(d_dbg, "temp"))

        # Strict size ordering: minimal < research < debug
        @test du_min["total_bytes"] < du_res["total_bytes"] < du_dbg["total_bytes"]
    end
end



