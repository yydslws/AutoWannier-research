# Contract of the few-band CLI outcome (regression guard for the 45f37f8 rollback):
# AW_CONFIG, required target specification, tolerance, three-state report, exit codes.
using Test, JSON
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
    @test p["tolerance_meV"] == 1.0 && src["tolerance_meV"] == "default"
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
