using Test
using LinearAlgebra
using SparseArrays
using JSON

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "workflow", "fewband_score.jl"))
include(joinpath(ROOT, "workflow", "fermi_level.jl"))
include(joinpath(ROOT, "workflow", "physical_predicates.jl"))
include(joinpath(ROOT, "workflow", "mdr_ws.jl"))

using .FewbandScore
using .FermiLevel
using .PhysicalPredicates
using .GatedMDR

@testset "Phase C Core Modular Infrastructure (arch_wave2)" begin

    # =========================================================================
    # 1. FewbandScore (In-Memory Julia Scorer)
    # =========================================================================
    @testset "FewbandScore: linear_sum_assignment & match_states" begin
        # Empty cases
        r0, c0 = linear_sum_assignment(zeros(0, 3))
        @test isempty(r0) && isempty(c0)
        r0b, c0b = linear_sum_assignment(zeros(3, 0))
        @test isempty(r0b) && isempty(c0b)

        # Classic 3x3 square assignment
        C = [4.0 1.0 3.0; 2.0 0.0 5.0; 3.0 2.0 2.0]
        ri, ci = linear_sum_assignment(C)
        @test ri == [1, 2, 3]
        @test sum(C[ri[k], ci[k]] for k in eachindex(ri)) == 5.0

        # Rectangular m < n and m > n (row indices always sorted ascending)
        C_wide = [10.0 1.0 5.0 9.0; 2.0 8.0 3.0 4.0]
        ri_w, ci_w = linear_sum_assignment(C_wide)
        @test ri_w == [1, 2]
        @test ci_w == [2, 1]

        C_tall = transpose(C_wide)
        ri_t, ci_t = linear_sum_assignment(C_tall)
        @test issorted(ri_t)
        @test ri_t == [1, 2]
        @test ci_t == [2, 1]

        # match_states with delta limit (in meV)
        delta = [0.001 0.500; 0.200 0.002]
        im1, jm1 = match_states(delta, nothing)
        @test im1 == [1, 2] && jm1 == [1, 2]
        im2, jm2 = match_states(delta, 10.0) # 10 meV = 0.010 eV
        @test im2 == [1, 2] && jm2 == [1, 2]
        im3, jm3 = match_states(delta, 1.5) # only 0.001 eV <= 0.0015 eV
        @test im3 == [1] && jm3 == [1]
        @test_throws ArgumentError match_states(delta, -1.0)
    end

    @testset "FewbandScore: in-memory HR scoring, ghosts, boundary crossings, weighting" begin
        # 1D 2-band tight-binding HR: diag(-1.5 + 0.5 cos 2pi kx, +1.5 - 0.5 cos 2pi kx)
        cells = Float64[0 0 0; 1 0 0; -1 0 0]
        weights = Float64[1.0, 1.0, 1.0]
        H_R = zeros(ComplexF64, 2, 2, 3)
        H_R[1, 1, 1] = -1.5; H_R[2, 2, 1] = 1.5
        H_R[1, 1, 2] = 0.25; H_R[1, 1, 3] = 0.25
        H_R[2, 2, 2] = -0.25; H_R[2, 2, 3] = -0.25

        pts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]
        exact_e = eval_hr_energies(cells, weights, H_R, pts)
        @test isapprox(exact_e[1], [-1.0, 1.0]; atol=1e-13)
        @test isapprox(exact_e[2], [-1.5, 1.5]; atol=1e-13)
        @test isapprox(exact_e[3], [-2.0, 2.0]; atol=1e-13)

        # Perturb ref slightly (+0.002 eV = +2 meV) and test uniform, gaussian, windows, gap, and ghosts
        ref_pert = [[e + 0.002 for e in ek] for ek in exact_e]
        data = Dict{String,Any}(
            "points" => pts,
            "ref" => ref_pert,
            "ref_full" => ref_pert,
            "ref_ef2" => ref_pert,
            "ef" => 0.0,
            "true_ef" => 0.0,
            "hw" => 2.5,
            "window" => [-2.5, 2.5],
            "evaluation_set" => "holdout",
            "evaluation" => Dict{String,Any}(
                "weighting" => "gaussian",
                "sigma_eV" => 1.0,
                "sensitivity_meV" => [1.0, 5.0],
            ),
        )
        m = score_hr(cells, weights, H_R, data)
        @test isapprox(m["target_rms_meV"], 2.0; atol=1e-12)
        @test isapprox(m["holdout_rmse"], 2.0; atol=1e-12)
        @test isapprox(m["weighted_rmse"], 2.0; atol=1e-12)
        @test isapprox(m["ef2_rms_meV"], 2.0; atol=1e-12)
        @test m["spurious_count"] == 0
        @test isapprox(m["ref_band_gap_eV"], 2.0; atol=1e-6)
        @test isapprox(m["wann_band_gap_eV"], 2.0; atol=1e-6)
        @test isapprox(m["band_gap_error_meV"], 0.0; atol=1e-4)
        @test m["match_sensitivity"]["1.0"]["matched_rms"] === nothing
        @test isapprox(m["match_sensitivity"]["5.0"]["matched_rms"], 2.0; atol=1e-12)

        # Test window-mode ghost vs boundary crossing
        # Add an extra band: one genuine interior ghost at 0.0 eV, one boundary crossing at 2.48 eV near DFT state at 2.51 eV
        wann_3 = [[-1.0, 0.0, 1.0, 2.48]]
        data_g = Dict{String,Any}(
            "points" => [[0.0, 0.0, 0.0]],
            "ref" => [[-1.0, 1.0]],
            "ref_full" => [[-1.0, 1.0, 2.51]],
            "ef" => 0.0,
            "true_ef" => 0.0,
            "hw" => nothing,
            "window" => [-2.5, 2.5],
        )
        mg = score_energies(wann_3, 4, data_g)
        @test mg["boundary_crossing_states"] == 1
        @test mg["excess_window_states"] == 1
        @test mg["spurious_count"] == 1
        @test length(mg["worst_ghost_states"]) == 1
        @test mg["worst_ghost_states"][1]["wann_eV"] == 0.0

        # Parity check against workflow/fewband_score.py via temp dir if python+scipy is present
        py_exe = "/home/public/dftcourse3/liwensheng/software/autowannier-research/python/bin/python"
        if isfile(py_exe)
            tmpd = mktempdir()
            try
                GatedMDR.write_hr_dat(joinpath(tmpd, "wannier90_hr.dat"), cells, weights, H_R)
                open(joinpath(tmpd, "reference.json"), "w") do io
                    JSON.print(io, data)
                end
                run(`$py_exe $(joinpath(ROOT, "workflow", "fewband_score.py")) $tmpd`)
                py_m = JSON.parsefile(joinpath(tmpd, "metrics.json"))
                jl_m = score_directory(tmpd)
                @test Set(keys(jl_m)) == Set(keys(py_m))
                for k in ("target_rms_meV", "target_max_meV", "raw_rmse", "weighted_rmse", "eta2_meV", "ef2_rms_meV", "band_gap_error_meV")
                    @test abs(Float64(jl_m[k]) - Float64(py_m[k])) <= 1e-12
                end
                @test jl_m["spurious_count"] == py_m["spurious_count"]
            finally
                rm(tmpd; recursive=true, force=true)
            end
        end
    end

    # =========================================================================
    # 2. FermiLevel (Physics-Validated Auto-Ef Determination)
    # =========================================================================
    @testset "FermiLevel: strict refusal on missing or inconsistent physics inputs" begin
        E_full = [[-2.0, 2.0], [-1.5, 2.5]]
        kw = [0.5, 0.5]

        # Missing electron_count
        r1 = determine_fermi_level_spectrum(E_full; n_ao=2, charge=0.0, spin_mode="non_spin", kweights=kw)
        @test r1.status === :missing_physics_inputs
        @test isnothing(r1.ef_eV)
        @test "electron_count" in r1.missing_fields

        # Missing charge (must NOT silently assume neutral!)
        r2 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, spin_mode="non_spin", kweights=kw)
        @test r2.status === :missing_physics_inputs
        @test isnothing(r2.ef_eV)
        @test "charge" in r2.missing_fields

        # Missing spin_mode
        r3 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0, kweights=kw)
        @test r3.status === :missing_physics_inputs
        @test isnothing(r3.ef_eV)
        @test "spin_mode" in r3.missing_fields

        # Missing kweights
        r4 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0, spin_mode="non_spin")
        @test r4.status === :missing_physics_inputs
        @test isnothing(r4.ef_eV)
        @test "kweights" in r4.missing_fields

        # Incomplete species valence map (missing N)
        r5 = determine_fermi_level_spectrum(E_full; n_ao=2, species=["B", "N"],
                                            valence_electrons_per_species=Dict("B" => 3.0),
                                            charge=0.0, spin_mode="non_spin", kweights=kw)
        @test r5.status === :missing_physics_inputs
        @test isnothing(r5.ef_eV)
        @test "valence_electrons_per_species:N" in r5.missing_fields

        # Unverified partial spectrum (length(E_k) = 2 < n_ao = 10 without n_below_window)
        r6 = determine_fermi_level_spectrum(E_full; n_ao=10, electron_count=2.0, charge=0.0,
                                            spin_mode="non_spin", kweights=kw)
        @test r6.status === :missing_physics_inputs
        @test isnothing(r6.ef_eV)
        @test "unverified_partial_spectrum" in r6.missing_fields

        # Single collinear channel without partner channel or channel_electron_count
        r7 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0,
                                            spin_mode="collinear", kweights=kw,
                                            has_both_collinear_channels=false)
        @test r7.status === :missing_physics_inputs
        @test isnothing(r7.ef_eV)
        @test "collinear_partner_channel_or_channel_electron_count" in r7.missing_fields

        # Inconsistent spin_mode vs spinful flag
        r8 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0,
                                            spin_mode="non_spin", spinful=true, kweights=kw)
        @test r8.status === :inconsistent_physics_inputs
        @test isnothing(r8.ef_eV)

        r9 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0,
                                            spin_mode="soc", spinful=false, kweights=kw)
        @test r9.status === :inconsistent_physics_inputs
        @test isnothing(r9.ef_eV)

        # Unnormalized kweights rejected unless normalize_kweights=true
        r10 = determine_fermi_level_spectrum(E_full; n_ao=2, electron_count=2.0, charge=0.0,
                                             spin_mode="non_spin", kweights=[1.0, 1.0])
        @test r10.status === :inconsistent_physics_inputs
        @test isnothing(r10.ef_eV)
    end

    @testset "FermiLevel: insulator, doped metal, collinear metal, and Sylvester inertia parity" begin
        # 1D 2-band insulator H(k) = diag(-1.5 + 0.5 cos(2pi kx), +1.5 - 0.5 cos(2pi kx)), S = I
        H_R = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0]  => spdiagm(0 => ComplexF64[-1.5, 1.5]),
            [1, 0, 0]  => spdiagm(0 => ComplexF64[0.25, -0.25]),
            [-1, 0, 0] => spdiagm(0 => ComplexF64[0.25, -0.25]),
        )
        S_R = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0] => spdiagm(0 => ComplexF64[1.0, 1.0]),
        )
        d_ins = (; n=2, spinful=false, H=H_R, S=S_R, counts=[2])
        nk = 8
        ks = hcat([[i / nk, 0.0, 0.0] for i in 0:(nk-1)]...)
        kw = fill(1.0 / nk, nk)

        # Neutral insulator: 2 electrons (non_spin g_s=2 -> 1 occupied band -> VBM=-1.0, CBM=+1.0, Ef=0.0)
        r_spec = determine_fermi_level(d_ins, ks; method=:spectrum, electron_count=2.0, charge=0.0,
                                       spin_mode="non_spin", kweights=kw)
        @test r_spec.status === :ok
        @test r_spec.phase === :insulator
        @test isapprox(r_spec.vbm_eV, -1.0; atol=1e-12)
        @test isapprox(r_spec.cbm_eV, 1.0; atol=1e-12)
        @test isapprox(r_spec.band_gap_eV, 2.0; atol=1e-12)
        @test isapprox(r_spec.ef_eV, 0.0; atol=1e-12)
        @test r_spec.dos_at_ef == 0.0

        # Exact Sylvester inertia parity on the same insulator
        r_in = determine_fermi_level(d_ins, ks; method=:inertia, electron_count=2.0, charge=0.0,
                                     spin_mode="non_spin", kweights=kw, tol_eV=1e-6)
        @test r_in.status === :ok
        @test r_in.phase === :insulator
        @test abs(r_in.ef_eV - r_spec.ef_eV) <= 2e-6
        @test abs(r_in.band_gap_eV - r_spec.band_gap_eV) <= 2e-6

        # Hole-doped insulator (charge = +1.0 -> nelec_eff = 1.0 -> half-filled valence band -> metal!)
        r_metal_s = determine_fermi_level(d_ins, ks; method=:spectrum, electron_count=2.0, charge=1.0,
                                          spin_mode="non_spin", kweights=kw, smearing_K=0.0)
        r_metal_i = determine_fermi_level(d_ins, ks; method=:inertia, electron_count=2.0, charge=1.0,
                                          spin_mode="non_spin", kweights=kw, tol_eV=1e-6)
        @test r_metal_s.status === :ok && r_metal_s.phase === :metal
        @test r_metal_i.status === :ok && r_metal_i.phase === :metal
        @test isapprox(r_metal_s.ef_eV, -1.5; atol=1e-12)
        @test abs(r_metal_i.ef_eV - r_metal_s.ef_eV) <= 2e-6
        @test r_metal_s.dos_at_ef > 0.0

        # Collinear ferromagnetic metal (spinful block diagonal, exchange split by 0.8 eV)
        H_fm = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0]  => spdiagm(0 => ComplexF64[-0.4, 0.4]),
            [1, 0, 0]  => spdiagm(0 => ComplexF64[-0.5, -0.5]),
            [-1, 0, 0] => spdiagm(0 => ComplexF64[-0.5, -0.5]),
        )
        S_fm = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0] => spdiagm(0 => ComplexF64[1.0, 1.0]),
        )
        d_fm = (; n=2, spinful=true, H=H_fm, S=S_fm, counts=[2])
        r_fm = determine_fermi_level(d_fm, ks; method=:spectrum, electron_count=1.0, charge=0.0,
                                     spin_mode="collinear", kweights=kw, smearing_K=300.0)
        @test r_fm.status === :ok && r_fm.phase === :metal
        @test isapprox(r_fm.ef_eV, 0.0; atol=1e-10)
        @test isapprox(r_fm.n_up + r_fm.n_dn, 1.0; atol=1e-8)
        @test r_fm.magnetic_moment_muB > 0.2
    end

    # =========================================================================
    # 3. PhysicalPredicates
    # =========================================================================
    @testset "PhysicalPredicates: 4 principled physical predicates" begin
        # 1. use_dense_eigensolver
        @test use_dense_eigensolver(64, 4096) == true
        @test use_dense_eigensolver(1000, 250_000) == true   # rho = 0.25 >= 0.15
        @test use_dense_eigensolver(1000, 20_000) == false   # rho = 0.02 < 0.15
        @test use_dense_eigensolver(4096, 4_000_000) == false # n > max_dense_n=2048
        @test use_dense_eigensolver(1500, 500_000; ram_budget_gb=0.1) == false # exceeds RAM budget

        # 2. estimate_lu_memory_gb & max_concurrent_k_workers
        lu_1d = estimate_lu_memory_gb(20_000, 200_000; is_real=false, dim=1)
        lu_2d = estimate_lu_memory_gb(20_000, 200_000; is_real=false, dim=2)
        lu_3d = estimate_lu_memory_gb(20_000, 200_000; is_real=false, dim=3)
        lu_2d_real = estimate_lu_memory_gb(20_000, 200_000; is_real=true, dim=2)
        @test 0.0 < lu_1d < lu_2d < lu_3d
        @test 0.0 < lu_2d_real < lu_2d
        @test max_concurrent_k_workers(0.01, 64.0, 16) == 16
        @test max_concurrent_k_workers(10.0, 64.0, 16) == 4  # (0.8*64 - 2)/10 = 4.92 -> 4
        @test max_concurrent_k_workers(100.0, 64.0, 16) == 1 # always >= 1
        plan_over = k_worker_concurrency_plan(100.0, 64.0, 16)
        @test plan_over.workers == 1 && plan_over.oversubscribed == true && plan_over.threads_per_worker == 16

        # 3. detect_periodic_axes (NEVER uses kmesh or lattice-length cutoffs!)
        # 1D chain with tiny vacuum (4 A) -> still strictly 1D!
        lat_1d_small_vac = diagm(0 => [3.0, 4.0, 4.0])
        @test detect_periodic_axes(lat_1d_small_vac, [[0,0,0], [1,0,0], [-1,0,0]];
                                   hopping_norms=[5.0, 1.0, 1.0]) == (true, false, false)
        # 3D huge supercell (60 A along all 3 axes) -> still strictly 3D!
        lat_3d_huge = diagm(0 => [60.0, 60.0, 60.0])
        @test detect_periodic_axes(lat_3d_huge, [[0,0,0], [1,0,0], [0,1,0], [0,0,1]];
                                   hopping_norms=[5.0, 0.2, 0.2, 0.2]) == (true, true, true)
        # Origin-invariant boundary-straddling 2D slab: intra-layer dimer straddles z=0/z=c (R=[0,0,+-1])
        # yet has ZERO Bloch dispersion along kz!
        H_straddle = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0]  => spdiagm(0 => ComplexF64[0.0, 0.0]),
            [1, 0, 0]  => spdiagm(0 => ComplexF64[-1.0, -1.0]),
            [-1, 0, 0] => spdiagm(0 => ComplexF64[-1.0, -1.0]),
            [0, 1, 0]  => spdiagm(0 => ComplexF64[-1.0, -1.0]),
            [0, -1, 0] => spdiagm(0 => ComplexF64[-1.0, -1.0]),
            [0, 0, 1]  => sparse([1], [2], ComplexF64[0.5], 2, 2),
            [0, 0, -1] => sparse([2], [1], ComplexF64[0.5], 2, 2),
        )
        S_straddle = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(
            [0, 0, 0] => spdiagm(0 => ComplexF64[1.0, 1.0]),
        )
        rep_strad = periodic_axes_report(diagm(0 => [3.0, 3.0, 12.0]), collect(keys(H_straddle));
                                         H_R=H_straddle, S_R=S_straddle, n=2)
        @test rep_strad.periodic_axes == (true, true, false)
        @test rep_strad.boundary_straddle_cleared == (false, false, true)

        # 4. select_position_operator_mode (no n <= 256 cutoff!)
        @test select_position_operator_mode(true, 5000, 100_000) === :exact_pao_r
        @test select_position_operator_mode(true, 100_000, 200_000_000; exact_pao_max_memory_gb=4.0) === :exact_pao_r_streaming
        @test select_position_operator_mode(false, 20, 400) === :berry_phase_mv
        @test select_position_operator_mode(false, 145_132, 90_000_000) === :berry_phase_mv
    end

    # =========================================================================
    # 4. GatedMDR (Strictly Gated Minimal-Distance Replica)
    # =========================================================================
    @testset "GatedMDR: exact tie-averaging, on-grid invariance, and fail-closed gates" begin
        # Construct a 1D 2-orbital dimer chain (a = 10 A, kmesh = [4, 1, 1]) where orbital 1 sits at
        # x = 0.0 A and orbital 2 sits at x = 9.0 A (distance 1.0 A across cell boundary R = -1!).
        # True hopping is between (0, orb1) and (R=-1, orb2) with t = -1.0 eV, plus weak R=+2 hopping.
        # On a coarse N=4 mesh, standard WS wraps R=-3/+1 symmetrically; place a hopping at R=+2 (half-mesh
        # boundary where standard WS splits equally between R=+2 and R=-2 with weight=2!).
        # For (m=1 at 0, n=2 at 9):
        #   d(R=-2) = -20 + 9 - 0 = -11 A
        #   d(R=+2) = +20 + 9 - 0 = +29 A -> optimal shift T = -4 gives R'=-2 (distance 11 A vs 29 A)!
        # So exact physics puts the weight on R'=-2 (and Hermitian conjugate R'=+2 for (2,1)),
        # while standard WS puts half on R=+2 and half on R=-2!
        A = diagm(0 => [10.0, 20.0, 20.0])
        kmesh = [4, 1, 1]
        centers = [0.0 9.0; 0.0 0.0; 0.0 0.0] # exact Berry centers in Angstrom
        spreads = [1.0, 1.0] # sqrt(1.0) = 1.0 A << 0.25 * 40 A = 10 A

        # True real-space TB Hamiltonian: H_12(R=-2) = -0.5, H_21(R=+2) = -0.5, diag = +-1.0
        H_true_R = Dict(
            [0, 0, 0]  => ComplexF64[-1.0 0.0; 0.0 1.0],
            [-1, 0, 0] => ComplexF64[0.0 -0.3; 0.0 0.0],
            [1, 0, 0]  => ComplexF64[0.0 0.0; -0.3 0.0],
            [-2, 0, 0] => ComplexF64[0.0 -0.5; 0.0 0.0],
            [2, 0, 0]  => ComplexF64[0.0 0.0; -0.5 0.0],
        )
        # Sample on 4-point kmesh and perform standard WS inverse FT (weight=2 at R=+-2)
        ks_mesh = [[i / 4.0, 0.0, 0.0] for i in 0:3]
        Hk_mesh = [sum(cis(2pi * dot(k, r)) * v for (r, v) in H_true_R) for k in ks_mesh]
        ws_cells = Float64[-2 0 0; -1 0 0; 0 0 0; 1 0 0; 2 0 0]
        ws_weights = Float64[2.0, 1.0, 1.0, 1.0, 2.0]
        H_ws = zeros(ComplexF64, 2, 2, 5)
        for (ri, r) in enumerate(eachrow(ws_cells))
            acc = zeros(ComplexF64, 2, 2)
            for (ik, k) in enumerate(ks_mesh)
                acc .+= cis(-2pi * dot(k, r)) .* Hk_mesh[ik]
            end
            H_ws[:, :, ri] = acc ./ 4.0
        end

        # Reference off-grid k-points (including k = 0.125, 0.375, 0.625, 0.875)
        off_pts = [[0.125, 0.0, 0.0], [0.375, 0.0, 0.0], [0.625, 0.0, 0.0], [0.875, 0.0, 0.0]]
        ref_e = [eigvals(Hermitian(sum(cis(2pi * dot(k, r)) * v for (r, v) in H_true_R))) for k in off_pts]
        ref_data = Dict{String,Any}(
            "points" => off_pts,
            "ref" => ref_e,
            "ef" => 0.0,
            "true_ef" => 0.0,
            "hw" => nothing,
            "window" => nothing,
        )

        # (a) Exact on-grid invariance & Hermiticity
        mdr_built = build_mdr_hamiltonian(ws_cells, ws_weights, H_ws, A, kmesh, centers)
        @test mdr_built.hermiticity_residual_eV < 1e-14
        e_ws_on = eval_hr_energies(ws_cells, ws_weights, H_ws, ks_mesh)
        e_mdr_on = eval_hr_energies(mdr_built.cells, mdr_built.weights, mdr_built.H_R, ks_mesh)
        @test maximum(maximum(abs.(a .- b)) for (a, b) in zip(e_ws_on, e_mdr_on)) < 1e-13

        # (b) Symmetric tie-averaging check: centers both at 0 -> R=+-2 are equidistant (|d|=20 A) -> tie_mult = 2!
        mdr_tied = build_mdr_hamiltonian(ws_cells, ws_weights, H_ws, A, kmesh, zeros(3, 2))
        @test mdr_tied.n_tied_triples > 0
        @test mdr_tied.max_tie_multiplicity == 2
        @test mdr_tied.hermiticity_residual_eV < 1e-14

        # (c) Positive acceptance with verified MV Berry centers + well-localized spreads
        res_ok = evaluate_gated_mdr(ws_cells, ws_weights, H_ws, A, kmesh, centers, spreads, ref_data;
                                    centres_method="marzari_vanderbilt_berry_phase", alpha=0.25)
        @test res_ok.accepted == true
        @test res_ok.selected_mode === :gated_mdr
        @test res_ok.ws_rms_meV > 50.0 # standard WS has huge splitting error on off-grid points
        @test res_ok.mdr_rms_meV < 1e-9 # MDR recovers exact tight-binding band!
        @test res_ok.selected_rms_meV == res_ok.mdr_rms_meV

        # (d) Gate 1 rejection: legacy Mulliken centers MUST fail closed to standard WS!
        res_g1 = evaluate_gated_mdr(ws_cells, ws_weights, H_ws, A, kmesh, centers, spreads, ref_data;
                                    centres_method="mulliken_legacy", alpha=0.25)
        @test res_g1.accepted == false
        @test res_g1.gate_berry_centers == false
        @test res_g1.selected_mode === :standard_ws
        @test res_g1.selected_rms_meV == res_g1.ws_rms_meV

        # (e) Gate 2 rejection: delocalized spreads (sqrt(Omega) = 15 A >= 0.25 * 40 A = 10 A) -> fail closed!
        res_g2 = evaluate_gated_mdr(ws_cells, ws_weights, H_ws, A, kmesh, centers, [225.0, 225.0], ref_data;
                                    centres_method="marzari_vanderbilt_berry_phase", alpha=0.25)
        @test res_g2.accepted == false
        @test res_g2.gate_localization == false
        @test res_g2.selected_mode === :standard_ws

        # (f) Gate 4 fail-closed rejection: intentionally wrong centers that degrade off-grid reference bands!
        wrong_centers = [9.0 0.0; 0.0 0.0; 0.0 0.0] # swapped -> picks R=+2 instead of R=-2 -> worse!
        res_g4 = evaluate_gated_mdr(ws_cells, ws_weights, H_ws, A, kmesh, wrong_centers, spreads, ref_data;
                                    centres_method="marzari_vanderbilt_berry_phase", alpha=0.25)
        @test res_g4.accepted == false
        @test res_g4.gate_reference_bands == false
        @test res_g4.selected_mode === :standard_ws
        @test res_g4.selected_rms_meV == res_g4.ws_rms_meV
        @test res_g4.mdr_rms_meV > res_g4.ws_rms_meV
    end

    # =========================================================================
    # 5. Wave 2B CLI Parsing (--spin both, --ef, --electron-count, --charge)
    # =========================================================================
    @testset "Wave 2B CLI: --spin both, --ef, --electron-count, --charge" begin
        include(joinpath(ROOT, "workflow", "fewband_lib.jl"))
        cli1 = FewbandLib.parse_cli(["/tmp/in", "-o", "/tmp/out", "--spin", "both", "--ef", "-5.6", "--electron-count", "32", "--charge", "0", "--no-gated-mdr"])
        @test cli1.overrides["spin_channel"] == "both"
        @test cli1.overrides["fermi_energy_eV"] == -5.6
        @test cli1.overrides["electron_count"] == 32.0
        @test cli1.overrides["charge"] == 0.0
        @test cli1.overrides["gated_mdr"] == false

        cli2 = FewbandLib.parse_cli(["/tmp/in", "-o", "/tmp/out", "--spin=down", "--fermi-energy=-3.8", "--gated-mdr"])
        @test cli2.overrides["spin_channel"] == "dn"
        @test cli2.overrides["fermi_energy_eV"] == -3.8
        @test cli2.overrides["gated_mdr"] == true

        @test_throws ArgumentError FewbandLib.parse_cli(["/tmp/in", "-o", "/tmp/out", "--spin", "invalid"])
        @test FewbandLib.classify_error_code("failed", "[ERR_MISSING_PHYSICS_INPUTS] missing nelec") == "ERR_MISSING_PHYSICS_INPUTS"
        @test FewbandLib.classify_error_code("failed", "[ERR_INCONSISTENT_PHYSICS_INPUTS] bad spin") == "ERR_INCONSISTENT_PHYSICS_INPUTS"
    end

end
