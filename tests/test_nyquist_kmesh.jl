using Test, LinearAlgebra, SparseArrays

include(joinpath(@__DIR__, "..", "workflow", "physical_predicates.jl"))
include(joinpath(@__DIR__, "..", "workflow", "fewband_lib.jl"))
using .PhysicalPredicates, .FewbandLib

@testset "Continuous Nyquist recommend_kmesh & localization radius xi" begin
    @testset "estimate_localization_radius tracks real-space H(R) decay" begin
        lat = Matrix{Float64}(Diagonal([5.0, 5.0, 5.0]))
        H_short = Dict{NTuple{3,Int},SparseMatrixCSC{ComplexF64,Int}}(
            (0, 0, 0) => sparse(ComplexF64[1.0 0.0; 0.0 1.0]),
            (1, 0, 0) => sparse(ComplexF64[0.05 0.0; 0.0 0.05]),
        )
        H_long = Dict{NTuple{3,Int},SparseMatrixCSC{ComplexF64,Int}}(
            (0, 0, 0) => sparse(ComplexF64[1.0 0.0; 0.0 1.0]),
            (1, 0, 0) => sparse(ComplexF64[0.4 0.0; 0.0 0.4]),
            (2, 0, 0) => sparse(ComplexF64[0.2 0.0; 0.0 0.2]),
            (3, 0, 0) => sparse(ComplexF64[0.08 0.0; 0.0 0.08]),
        )
        xi_s = PhysicalPredicates.estimate_localization_radius(H_short, lat)
        xi_l = PhysicalPredicates.estimate_localization_radius(H_long, lat)
        @test 0.5 <= xi_s < xi_l <= 25.0
    end

    @testset "recommend_kmesh obeys Nyquist scaling across 180 A defect, 14.5 A 3D metal, and 3.6 A primitive" begin
        # 1. 180 A 2D supercell (hBN_72x72): single Gamma point [1,1,1] (no wasted [6,6,1]!)
        lat_180 = Matrix{Float64}(Diagonal([180.0, 180.0, 20.0]))
        B_180 = 2π * inv(lat_180)'
        km_180 = FewbandLib.recommend_kmesh([true, true, false], B_180, 100_000; xi_angstrom=4.0, lattice=lat_180)
        @test km_180 == [1, 1, 1]

        # 2. 14.5 A 3D metal supercell (Cu_4x4x4): Nyquist gives >= [4,4,4] (no undersampled [2,2,2]!)
        lat_cu = Matrix{Float64}(Diagonal([14.5, 14.5, 14.5]))
        B_cu = 2π * inv(lat_cu)'
        km_cu = FewbandLib.recommend_kmesh([true, true, true], B_cu, 1500; xi_angstrom=5.0, lattice=lat_cu)
        @test all(>=(4), km_cu)

        # 3. 3.6 A primitive crystal: dense primitive k-mesh
        lat_prim = Matrix{Float64}(Diagonal([3.6, 3.6, 3.6]))
        B_prim = 2π * inv(lat_prim)'
        km_prim = FewbandLib.recommend_kmesh([true, true, true], B_prim, 26; xi_angstrom=4.0, lattice=lat_prim)
        @test all(>=(8), km_prim)

        # 4. Hexagonal 2D lattice (120 deg) with medium L=15 A aligns >= 3 to multiple of 3 (preserves K point)
        a = 15.0
        lat_hex = [a (-a/2) 0.0; 0.0 (a*sqrt(3)/2) 0.0; 0.0 0.0 20.0]
        B_hex = 2π * inv(lat_hex)'
        km_hex = FewbandLib.recommend_kmesh([true, true, false], B_hex, 500; xi_angstrom=6.0, lattice=lat_hex)
        @test km_hex[3] == 1
        @test km_hex[1] % 3 == 0 && km_hex[2] % 3 == 0
    end

    @testset "Emergent moire scale xi_emergent distinguishes moire superlattices from point defects" begin
        # 2D hexagonal 134 A moire supercell (TBG11164-like) with 256 atoms on a 16x16 grid
        L_m = 134.0
        lat_m = [L_m (-L_m / 2) 0.0; 0.0 (L_m * sqrt(3) / 2) 0.0; 0.0 0.0 20.0]
        B_m = 2π * inv(lat_m)'
        nx = 16; n_atoms = nx * nx
        pos = zeros(Float64, 3, n_atoms)
        idx = 0
        for i in 0:(nx - 1), j in 0:(nx - 1)
            idx += 1
            r = lat_m * [i / nx, j / nx, 0.0]
            pos[:, idx] .= r
        end
        counts = fill(1, n_atoms)
        S_id = sparse(Matrix{ComplexF64}(I, n_atoms, n_atoms))

        # Case 1: Point defect localized on 4 atoms (radius ~ 2-4 A) -> f_part << 0.15, stays compact
        C_def = zeros(ComplexF64, n_atoms, 2)
        C_def[1:4, 1] .= 0.5
        C_def[1:4, 2] .= [0.5, -0.5, 0.5, -0.5]
        em_def = PhysicalPredicates.estimate_emergent_state_scale(C_def, S_id, pos, counts, lat_m, (true, true, false))
        @test !em_def.is_extended
        @test em_def.participation_ratio < 0.05
        @test em_def.xi_max < 15.0
        km_def = FewbandLib.recommend_kmesh((true, true, false), B_m, n_atoms;
                                            xi_angstrom=[max(4.5, em_def.xi_by_axis[a]) for a in 1:3],
                                            lattice=lat_m)
        @test km_def == [1, 1, 1]

        # Case 2: Emergent moire orbital spread across AA region (~40% of supercell) -> f_part >= 0.15, xi_emergent ~ 0.28*L -> [6,6,1]!
        C_moi = zeros(ComplexF64, n_atoms, 4)
        for ia in 1:n_atoms
            u = ((ia - 1) ÷ nx) / nx; v = ((ia - 1) % nx) / nx
            du = min(u, 1.0 - u); dv = min(v, 1.0 - v)
            w = exp(-((du^2 + dv^2) / (2 * 0.24^2)))
            for b in 1:4
                C_moi[ia, b] = w * cis(0.3 * b * ia)
            end
        end
        for b in 1:4; C_moi[:, b] ./= norm(C_moi[:, b]); end
        em_moi = PhysicalPredicates.estimate_emergent_state_scale(C_moi, S_id, pos, counts, lat_m, (true, true, false))
        @test em_moi.is_extended
        @test em_moi.participation_ratio >= 0.15
        @test em_moi.xi_max >= 0.22 * L_m
        km_moi = FewbandLib.recommend_kmesh((true, true, false), B_m, n_atoms;
                                            xi_angstrom=[max(4.5, em_moi.xi_by_axis[a]) for a in 1:3],
                                            lattice=lat_m)
        @test km_moi == [6, 6, 1]
    end

    @testset "Spectral multiplet parity & gap snapping prevents odd NW (21, 97) and cramped moire NW=8" begin
        # Valley+sublattice paired spectrum (even 2-fold/4-fold multiplets, e.g. TBG)
        E_pair = [
            Float64[-0.12, -0.119, -0.08, -0.079, -0.04, -0.039, -0.005, -0.004, 0.004, 0.005,
                    0.04, 0.041, 0.08, 0.081, 0.12, 0.121, 0.16, 0.161, 0.20, 0.201,
                    0.24, 0.241, 0.28, 0.281, 0.32, 0.321, 0.36, 0.361, 0.40, 0.401,
                    0.44, 0.441, 0.48, 0.481, 0.52, 0.521],
        ]
        mstep = FewbandLib.detect_spectral_multiplet_step(E_pair; spinful=false, ef=0.0)
        @test mstep == 2
        # Snapping odd 21 must never remain odd (snaps to 22)
        w_snap = FewbandLib.snap_nw_to_spectral_gap(21, E_pair; min_nw=4, max_nw=36, mult_step=mstep)
        @test iseven(w_snap) && w_snap != 21

        # Extended moire flat bands (nf=4, n_ao=14092 like TBG1084): candidates start at [24, 32], NOT cramped 8!
        cands_moi = FewbandLib.num_wann_candidates(
            Dict{String,Any}(), Dict{String,Any}("num_band" => 48), 4;
            auto_escalate=true, spinful=false, n_ao=14_092,
            is_extended_moire=true, mult_step=2, E_list=E_pair, anchor_lo=7, anchor_hi=10,
        )
        @test all(iseven, cands_moi)
        @test minimum(cands_moi) >= 24
        @test 24 in cands_moi && 32 in cands_moi

        # Compression feasibility rejects spread blow-up (350 -> 770 A^2) even if RMS <= 4 meV
        ref_w = Dict("num_wann" => 24, "target_rms_meV" => 0.4, "spread_mean" => 350.0)
        bad_sp = Dict("num_wann" => 20, "target_rms_meV" => 0.6, "spread_mean" => 770.0, "unmatched_targets" => 0, "spurious_count" => 0)
        ok_sp  = Dict("num_wann" => 20, "target_rms_meV" => 0.5, "spread_mean" => 390.0, "unmatched_targets" => 0, "spurious_count" => 0)
        @test !FewbandLib.is_compression_feasible(bad_sp, 5.0; ref_winner=ref_w)
        @test FewbandLib.is_compression_feasible(ok_sp, 5.0; ref_winner=ref_w)
    end
end
