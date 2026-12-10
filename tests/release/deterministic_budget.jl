# Unit tests for deterministic iteration budgeting and calibration_fixed_iters switch.
using Test
if !isdefined(@__MODULE__, :FewbandLib)
    include(joinpath(@__DIR__, "..", "..", "workflow", "fewband_lib.jl"))
    using .FewbandLib
end

@testset "deterministic iteration budget" begin
    # 1. Clamp behavior (lower bound 10, upper bound iters_configured, interior value, edge cases)
    # Huge problem / tiny nominal seconds -> clamped to min_iters = 10
    st_lo = FewbandLib.compute_stage_iters_cap("damped_smv_scdm", 0.01, 500, 1000, 12, 80, 40)
    @test st_lo.iters_cap == 10
    @test st_lo.safety_seconds ≈ 0.04
    @test st_lo.model == "damped_smv_scdm"
    @test st_lo.work ≈ Float64(1000 * 12) * 80.0^3

    # Tiny problem / generous nominal seconds -> clamped to iters_configured
    st_hi = FewbandLib.compute_stage_iters_cap("mlwf_cg", 1000.0, 250, 64, 6, 12, 6)
    @test st_hi.iters_cap == 250
    @test st_hi.safety_seconds ≈ 4000.0
    @test st_hi.work ≈ Float64(64 * 6) * 6.0^3

    # Interior value (Cu4Sc2-scale joint problem: nk=384, bv=6, nb=48, nw=34, 35s, 350 iters)
    st_mid = FewbandLib.compute_stage_iters_cap("joint", 35.0, 350, 384, 6, 48, 34)
    expected_t_joint = FewbandLib.DETERMINISTIC_BUDGET_MODELS["joint"].c1 * 384 * 6 * 48 * 34
    @test st_mid.t_iter_model ≈ expected_t_joint
    @test st_mid.iters_cap == floor(Int, 35.0 / expected_t_joint)
    @test 10 < st_mid.iters_cap < 350
    @test st_mid.safety_seconds ≈ 140.0

    # Edge cases: iters_configured < 10 and == 0
    st_small_cfg = FewbandLib.compute_stage_iters_cap("mlwf_lbfgs", 0.001, 5, 512, 6, 30, 20)
    @test st_small_cfg.iters_cap == 5
    st_zero_cfg = FewbandLib.compute_stage_iters_cap("joint", 30.0, 0, 384, 6, 48, 34)
    @test st_zero_cfg.iters_cap == 0

    # All 5 submodels pass p90 <= ln(2) in constants table
    consts = FewbandLib.deterministic_budget_constants_dict()
    @test consts["load_factor"] == 1.0
    @test consts["safety_factor"] == 4.0
    @test consts["min_iters"] == 10
    for sm in ("damped_smv_pdwf", "damped_smv_scdm", "joint", "mlwf_cg", "mlwf_lbfgs")
        @test haskey(consts["models"], sm)
        @test consts["models"][sm]["p90"] <= log(2)
    end

    # Base cfg with all stages active (pre_joint_smv + pre_mlwf + split_joint_manifold + warmstart + post_mlwf)
    base_cfg = Dict{String,Any}(
        "init_method" => "pdwf_seed",
        "pre_joint_smv" => true,
        "use_MLWF" => true,
        "mlwf_optimizer" => "lbfgs",
        "mlwf_iterations" => 400,
        "mlwf_seconds" => 25.0,
        "subspace_opt_mode" => "split_joint_manifold",
        "spread_form" => "log",
        "subspace_opt_iters" => 350,
        "subspace_opt_seconds" => 35.0,
        "subspace_opt_post_mlwf" => true,
        "subspace_opt_post_mlwf_iters" => 250,
        "subspace_opt_post_mlwf_seconds" => 25.0,
    )

    # 2. Switch disabled (deterministic_budget = false) -> cfg unchanged even when n_ao <= 2048
    c_off = deepcopy(base_cfg)
    plan_off = FewbandLib.apply_deterministic_budget!(c_off, Dict{String,Any}("deterministic_budget" => false), 84, 384, 6, 48, 34)
    @test c_off == base_cfg
    @test plan_off["mode"] == "wall_clock"
    @test plan_off["enabled"] == false

    # 3. Large system (n_ao > 2048) -> default off, cfg unchanged
    c_big = deepcopy(base_cfg)
    plan_big = FewbandLib.apply_deterministic_budget!(c_big, Dict{String,Any}(), 2049, 64, 6, 48, 32)
    @test c_big == base_cfg
    @test plan_big["mode"] == "wall_clock"
    @test plan_big["enabled"] == false
    @test FewbandLib.resolve_deterministic_budget(Dict{String,Any}(), 2048) == true
    @test FewbandLib.resolve_deterministic_budget(Dict{String,Any}(), 2049) == false
    @test FewbandLib.resolve_deterministic_budget(Dict{String,Any}("deterministic_budget" => true), 4096) == true

    # 4. Deterministic repeatability: two independent calls yield identical cfg and iteration_budget
    c1 = deepcopy(base_cfg)
    c2 = deepcopy(base_cfg)
    plan1 = FewbandLib.apply_deterministic_budget!(c1, Dict{String,Any}(), 84, 384, 6, 48, 34)
    plan2 = FewbandLib.apply_deterministic_budget!(c2, Dict{String,Any}(), 84, 384, 6, 48, 34)
    @test c1 == c2
    @test plan1 == plan2
    @test plan1["mode"] == "deterministic"
    @test plan1["enabled"] == true
    @test c1["subspace_opt_seconds"] ≈ 35.0 * 4.0
    @test c1["pre_joint_smv_seconds"] ≈ 35.0 * 4.0
    @test c1["subspace_opt_warmstart_seconds"] ≈ min(35.0 * 0.25, 30.0) * 4.0
    @test c1["mlwf_seconds"] ≈ 25.0 * 4.0
    @test c1["subspace_opt_post_mlwf_seconds"] ≈ 25.0 * 4.0
    @test plan1["stages"]["pre_joint_smv"]["model"] == "damped_smv_scdm"
    @test plan1["stages"]["subspace_opt"]["model"] == "joint"
    @test plan1["stages"]["subspace_opt_warmstart"]["model"] == "joint"
    @test plan1["stages"]["pre_mlwf"]["model"] == "mlwf_lbfgs"
    @test plan1["stages"]["post_mlwf"]["model"] == "mlwf_lbfgs"

    # Submodel dispatch for damped_smv: pdwf vs scdm, and mlwf_cg vs mlwf_lbfgs
    c_pdwf = Dict{String,Any}(
        "init_method" => "pdwf",
        "subspace_opt_mode" => "damped_smv",
        "subspace_opt_iters" => 300,
        "subspace_opt_seconds" => 25.0,
        "use_MLWF" => true,
        "mlwf_optimizer" => "cg",
        "mlwf_iterations" => 400,
        "mlwf_seconds" => 25.0,
    )
    plan_pdwf = FewbandLib.apply_deterministic_budget!(c_pdwf, Dict{String,Any}(), 36, 512, 6, 28, 18)
    @test plan_pdwf["stages"]["subspace_opt"]["model"] == "damped_smv_pdwf"
    @test plan_pdwf["stages"]["pre_mlwf"]["model"] == "mlwf_cg"

    c_scdm_smv = deepcopy(c_pdwf)
    c_scdm_smv["init_method"] = "scdm"
    c_scdm_smv["subspace_opt_iters"] = 300
    c_scdm_smv["subspace_opt_seconds"] = 25.0
    plan_scdm = FewbandLib.apply_deterministic_budget!(c_scdm_smv, Dict{String,Any}(), 36, 512, 6, 28, 18)
    @test plan_scdm["stages"]["subspace_opt"]["model"] == "damped_smv_scdm"

    # Fallback detection & warning generation
    fake_stages = Dict{String,Any}(
        "pre_joint_smv" => Dict("stop_reason" => "iteration_limit"),
        "pre_mlwf" => Dict("stop_reason" => "time_limit"),
        "subspace_opt" => Dict("stop_reason" => "iteration_limit", "warmstart_stop_reason" => "time_limit"),
        "post_mlwf" => Dict("stop_reason" => "optimizer_criterion"),
    )
    warns = FewbandLib.finalize_iteration_budget!(plan1, fake_stages)
    @test plan1["any_fallback_hit"] == true
    @test plan1["stages"]["pre_mlwf"]["hit_fallback"] == true
    @test plan1["stages"]["subspace_opt_warmstart"]["hit_fallback"] == true
    @test plan1["stages"]["subspace_opt"]["hit_fallback"] == false
    @test plan1["stages"]["post_mlwf"]["hit_fallback"] == false
    @test length(warns) == 2

    # 5. calibration_fixed_iters switch
    c_cal = deepcopy(base_cfg)
    @test FewbandLib.apply_calibration_fixed_iters!(c_cal, Dict{String,Any}()) == false
    @test c_cal == base_cfg
    @test FewbandLib.apply_calibration_fixed_iters!(c_cal, Dict{String,Any}("calibration_fixed_iters" => 30)) == true
    @test c_cal["subspace_opt_iters"] == 30 && isinf(c_cal["subspace_opt_seconds"])
    @test c_cal["subspace_opt_warmstart_iters"] == 30 && isinf(c_cal["subspace_opt_warmstart_seconds"])
    @test c_cal["pre_joint_smv_iters"] == 30 && isinf(c_cal["pre_joint_smv_seconds"])
    @test c_cal["mlwf_iterations"] == 30 && isinf(c_cal["mlwf_seconds"])
    @test c_cal["subspace_opt_post_mlwf_iters"] == 30 && isinf(c_cal["subspace_opt_post_mlwf_seconds"])
    @test c_cal["calibration_disable_early_stop"] == true
    @test_throws ArgumentError FewbandLib.apply_calibration_fixed_iters!(deepcopy(base_cfg), Dict{String,Any}("calibration_fixed_iters" => 0))

    # 6. deterministic_budget counted in manual_solver_parameters when explicitly provided
    opts_def = Dict{String,Any}()
    _, _, sm_def = FewbandLib.resolve_parameters(opts_def, 100)
    @test !("deterministic_budget" in FewbandLib.audit_manual_parameters(opts_def, sm_def).solver)

    opts_db = Dict{String,Any}("deterministic_budget" => false)
    _, _, sm_db = FewbandLib.resolve_parameters(opts_db, 100)
    @test "deterministic_budget" in FewbandLib.audit_manual_parameters(opts_db, sm_db).solver
end
