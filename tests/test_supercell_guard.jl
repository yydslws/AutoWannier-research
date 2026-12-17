using Test, LinearAlgebra, SparseArrays

module _SGTestHost
    include(joinpath(@__DIR__, "..", "workflow", "primitive_unfold.jl"))
    include(joinpath(@__DIR__, "..", "workflow", "supercell_guard.jl"))
end

const PU = _SGTestHost.PrimitiveUnfold
const SG = _SGTestHost.SupercellGuard

function _mock_sym_report(; is_pristine::Bool, status::Symbol, n_cells::Int,
                          n_atoms_pc::Int=2, n_ao_pc::Int=32,
                          max_pos::Float64=1e-14, max_H::Float64=1e-5,
                          rms_H::Float64=1e-6, max_S::Float64=1e-14,
                          tol_pos::Float64=1e-4, tol_H::Float64=1e-4, tol_S::Float64=1e-5)
    M = Matrix{Int}(I, 3, 3)
    A = Matrix{Float64}(I, 3, 3)
    return PU.SymmetryReport(
        is_pristine, status, "mock", n_cells, M, A, A, n_atoms_pc, n_ao_pc,
        Int[], zeros(Int, 3, 0), Int[],
        max_pos, max_H, rms_H, max_H, max_S, max_S, max_S,
        tol_pos, tol_H, tol_S, nothing, nothing,
    )
end

@testset "SupercellGuard unit tests" begin
    @testset "Pristine supercell folding trap (GaP 4x4x4 style)" begin
        sr = _mock_sym_report(is_pristine=true, status=:pristine_supercell, n_cells=64, max_H=2.67e-5)
        g_trap = SG.assess_supercell_folding_trap(sr, [16, 24, 32])
        @test g_trap.checked
        @test g_trap.is_pristine
        @test !g_trap.is_near_pristine
        @test g_trap.n_cells == 64
        @test g_trap.min_safe_nw == 64
        @test g_trap.folding_trap_any
        @test g_trap.folding_trap_all
        @test g_trap.recommended_mode == "primitive-unfold"
        @test !isnothing(g_trap.warning) && occursin("PRISTINE_SUPERCELL_FOLDING_TRAP", g_trap.warning)

        # Mixed candidates [32, 64]: trap_any=true, trap_all=false
        g_mix = SG.assess_supercell_folding_trap(sr, [32, 64])
        @test g_mix.folding_trap_any
        @test !g_mix.folding_trap_all

        # Safe NW >= 64: no folding trap, still recommends primitive-unfold
        g_safe = SG.assess_supercell_folding_trap(sr, [64, 128])
        @test !g_safe.folding_trap_any
        @test !g_safe.folding_trap_all
        @test g_safe.recommended_mode == "primitive-unfold"
        @test occursin("PRISTINE_SUPERCELL_DETECTED", g_safe.warning)

        # No explicit NW requested
        g_empty = SG.assess_supercell_folding_trap(sr, nothing)
        @test !g_empty.folding_trap_any
        @test !g_empty.folding_trap_all
        @test g_empty.recommended_mode == "primitive-unfold"
    end

    @testset "Near-pristine supercell with UMM-scale H noise (<= 2 meV)" begin
        sr = _mock_sym_report(is_pristine=false, status=:translational_symmetry_broken, n_cells=64, max_H=8e-4, max_S=1e-12)
        g = SG.assess_supercell_folding_trap(sr, [16])
        @test !g.is_pristine
        @test g.is_near_pristine
        @test g.folding_trap_any
        @test g.folding_trap_all
        @test g.recommended_mode == "wannier"
        @test occursin("near-pristine", g.warning)
        @test occursin("--unfold-tol-H", g.warning)
    end

    @testset "Defect / moire / already-primitive cells never trigger trap" begin
        sr_def = _mock_sym_report(is_pristine=false, status=:translational_symmetry_broken, n_cells=1, max_H=Inf, max_S=Inf)
        g_def = SG.assess_supercell_folding_trap(sr_def, [6])
        @test !g_def.is_pristine && !g_def.is_near_pristine
        @test !g_def.folding_trap_any && !g_def.folding_trap_all
        @test g_def.recommended_mode == "wannier"
        @test isnothing(g_def.warning)

        sr_prim = _mock_sym_report(is_pristine=true, status=:already_primitive, n_cells=1, max_H=0.0)
        g_prim = SG.assess_supercell_folding_trap(sr_prim, [4])
        @test !g_prim.is_pristine && !g_prim.folding_trap_any
        @test g_prim.recommended_mode == "wannier"

        sr_alloy = _mock_sym_report(is_pristine=false, status=:translational_symmetry_broken, n_cells=64, max_H=0.25, max_S=1e-12)
        g_alloy = SG.assess_supercell_folding_trap(sr_alloy, [24])
        @test !g_alloy.is_pristine && !g_alloy.is_near_pristine
        @test !g_alloy.folding_trap_any
        @test g_alloy.recommended_mode == "wannier"
    end

    @testset "extract_requested_nw helper" begin
        @test SG.extract_requested_nw(Dict("num_wann" => 16)) == [16]
        @test SG.extract_requested_nw(Dict("num_wann_candidates" => [32, 16, 16])) == [16, 32]
        @test SG.extract_requested_nw(Dict("num_wann" => 8, "num_wann_candidates" => [16])) == [8]
        @test isempty(SG.extract_requested_nw(Dict("kmesh" => [3, 3, 3])))
    end

    gap4_dir = "/home/public/dftcourse3/liwensheng/group-meeting-20261213/umm_large_supercells/inputs/dft/group/GaP_4x4x4"
    if isdir(gap4_dir)
        @testset "Real GaP_4x4x4 DeepH-UMM supercell detected" begin
            g = SG.inspect_supercell_guard(gap4_dir, [16])
            @test g.checked
            @test g.is_pristine
            @test g.n_cells == 64
            @test g.folding_trap_any
            @test g.folding_trap_all
            @test g.recommended_mode == "primitive-unfold"
            @test occursin("PRISTINE_SUPERCELL_FOLDING_TRAP", g.warning)
        end
    end

    si4_dir = "/home/public/dftcourse3/liwensheng/group-meeting-20261213/multi_system_campaign_20261215/inputs/dft/group/Si_4x4x4_VSi"
    if isdir(si4_dir)
        @testset "Real Si_4x4x4_VSi defect supercell NOT flagged" begin
            g = SG.inspect_supercell_guard(si4_dir, [6])
            @test g.checked
            @test !g.is_pristine
            @test !g.is_near_pristine
            @test !g.folding_trap_any
            @test g.recommended_mode == "wannier"
        end
    end

    tbg11k_dir = "/home/public/dftcourse3/liwensheng/autowannier-data/diagA-1207/stitch-v2/halo18"
    if isdir(tbg11k_dir)
        @testset "10k-atom TBG11164 fast-skipped by max_atoms limit" begin
            t0 = time()
            g = SG.inspect_supercell_guard(tbg11k_dir, [32])
            dt = time() - t0
            @test !g.checked
            @test startswith(g.skip_reason, "atoms_exceeds_guard_limit")
            @test dt < 1.0
        end
    end
end
