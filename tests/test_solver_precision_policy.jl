using Test
include(joinpath(@__DIR__, "..", "workflow", "solver_precision_policy.jl"))
using .SolverPrecisionPolicy

@testset "SolverPrecisionPolicy (Task 54) and compression helpers (Task 57)" begin
    # Cu7 case: n_ao=19208, nb=568, lu_est=19.33 GB, job mem quota=88 GB -> MUST pick FP64!
    eff, info = decide_solver_precision("auto-ram-relief", "sparse_interior", 19.33, 88.0;
                                        quota_source="opts.ram_budget_gb", n_ao=19208, nb=568, nthreads=12)
    @test eff == :fp64
    @test info["single_fp64_fits"] == true
    @test info["fp64_max_concurrency"] >= 2
    @test info["reason"] in ("fp64_fits_comfortably", "fp64_fits_critical_lowered_concurrency")

    # Old 15% bug would have picked fp32_ir_gmres because 19.33 >= 0.15*75.83=11.37!
    # Verify explicit user flags are ALWAYS honored
    eff_f32, _ = decide_solver_precision("fp32-ir-gmres", "sparse_interior", 2.0, 88.0)
    @test eff_f32 == :fp32_ir_gmres
    eff_f64, _ = decide_solver_precision("fp64", "sparse_interior", 120.0, 88.0)
    @test eff_f64 == :fp64

    # Huge system that genuinely exceeds quota -> auto falls back to fp32_ir_gmres
    eff_big, info_big = decide_solver_precision("auto-ram-relief", "sparse_interior", 82.0, 88.0;
                                                n_ao=100_000, nb=600, nthreads=12)
    @test eff_big == :fp32_ir_gmres
    @test info_big["single_fp64_fits"] == false

    # Probe ETA comparison: FP64 (180s/k, 2 workers) vs FP32 (1800s/k, 4 workers) -> FP64!
    eff_p, info_p = decide_solver_precision("auto-ram-relief", "sparse_interior", 30.0, 88.0;
                                            probe_fp64_fits=true, probe_fp64_s=180.0, probe_fp32_s=1800.0, n_k_unique=36)
    @test eff_p == :fp64
    @test info_p["eta_fp64_s"] < info_p["eta_fp32_s"]

    # Quota parsing from PBS/SLURM env
    q_pbs, src_pbs = detect_ram_quota_gb(Dict{String,Any}(); env=Dict("PBS_RESOURCE_MEM" => "88gb"))
    @test q_pbs == 88.0 && src_pbs == "env.PBS_RESOURCE_MEM"
    q_sl, src_sl = detect_ram_quota_gb(Dict{String,Any}(); env=Dict("SLURM_MEM_PER_NODE" => "65536"))
    @test q_sl == 64.0 && src_sl == "env.SLURM_MEM_PER_NODE"

    # Task 57 breakeven & conservative metal first step
    @test isinf(compression_breakeven(300.0, 0.0))
    @test isinf(compression_breakeven(300.0, -0.01))
    @test compression_breakeven(300.0, 0.01) ≈ 30000.0
    @test metal_first_compress_nw(464, 144) == 432
end
