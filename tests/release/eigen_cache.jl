# Solve cache: memoised input fingerprint, legacy compatibility, canonical k,
# TRS folding, exact superset slicing, inertia cache, channel isolation,
# self-healing entries, neighbour overlaps, and real-symmetric inertia fast path.
using Test, HDF5, JSON, SHA, LinearAlgebra, SparseArrays
isdefined(Main, :kmesh) || (include("../../kmesh.jl"); using .kmesh)
include("../../jobs/eigen_cache.jl")
include("../../workflow/inertia.jl")

@testset "solve cache" begin
    mktempdir() do root
        reset_cache_stats!()
        # 1. Legacy v0 compatibility (no info.json -> exact 5d202d0 directory hash).
        input = mkpath(joinpath(root, "in"))
        for f in ("hamiltonians.h5", "overlaps.h5", "orbital_types.dat")
            write(joinpath(input, f), f)
        end
        cache = joinpath(root, "cache")
        d1 = eigen_cache_directory(cache, input)
        memo = JSON.parsefile(joinpath(cache, "fingerprints.json"))
        @test length(memo) == 3
        expected = bytes2hex(sha256(join([f * "=" * bytes2hex(sha256(f)) for f in ("hamiltonians.h5", "overlaps.h5", "orbital_types.dat")], "\n")))
        @test basename(d1) == expected
        @test eigen_cache_directory(cache, input) == d1

        # 2. Exact hit, canonical k (-0.0, periodic image -0.75 == 0.25), self-healing.
        calls = Ref(0)
        C0 = ComplexF64[1.0+0.2im 0.0; 0.0 1.0-0.3im; 0.1im -0.2im]
        solve() = (calls[] += 1; ([1.0, 2.0], copy(C0)))
        k = [0.25, 0.0, 0.0]
        cached_eigenpairs(solve, d1, k, 0.0, 2, false)
        e, c = cached_eigenpairs(solve, d1, k, 0.0, 2, false)
        @test calls[] == 1 && e == [1.0, 2.0] && c == C0
        # Equivalent fractional k (-0.75, -0.0, 1.0) must hit without recomputing.
        e_eq, c_eq = cached_eigenpairs(solve, d1, [-0.75, -0.0, 1.0], 0.0, 2, false)
        @test calls[] == 1 && e_eq == e && c_eq == c

        # 3. TRS folding: k <-> -k returns (E, conj.(C)) when trs=true, misses when trs=false.
        e_trs, c_trs = cached_eigenpairs(solve, d1, [0.75, 0.0, 0.0], 0.0, 2, false; trs=true)
        @test calls[] == 1 && e_trs == e && c_trs == conj.(C0)
        @test CACHE_STATS["eigen_trs_hits"] >= 1
        @test probe_eigenpair(d1, [0.75, 0.0, 0.0], 0.0, 2, false; trs=true) == :trs
        @test probe_eigenpair(d1, [0.75, 0.0, 0.0], 0.0, 2, false; trs=false) == :missing

        # Truncated entry (both tagged & legacy) is discarded and recomputed.
        tagged = _tagged_eigen_path(d1, _normalize_k(k), 0.0, 2, false)
        write(tagged, "garbage")
        cached_eigenpairs(solve, d1, k, 0.0, 2, false)
        @test calls[] == 2 && CACHE_STATS["discarded"] >= 1

        # Legacy 5d202d0 filename (no metadata) still hits for exact and TRS lookups.
        k_leg = [0.125, 0.375, 0.0]
        leg_path = _legacy_eigen_path(d1, k_leg, 1.23, 2, false)
        h5open(leg_path, "w") do f
            f["energy"] = [1.1, 1.3]
            f["vectors"] = C0
        end
        e_leg, c_leg = cached_eigenpairs(solve, d1, k_leg, 1.23, 2, false; trs=true)
        @test calls[] == 2 && e_leg == [1.1, 1.3] && c_leg == C0
        e_leg_neg, c_leg_neg = cached_eigenpairs(solve, d1, [0.875, 0.625, 0.0], 1.23, 2, false; trs=true)
        @test calls[] == 2 && e_leg_neg == [1.1, 1.3] && c_leg_neg == conj.(C0)

        # 4. Mathematically exact superset slicing (with strict interior certificate).
        sup_calls = Ref(0)
        E_sup = [-3.0, -2.0, -1.0, -0.2, 0.2, 1.0, 2.0, 3.0]
        C_sup = ComplexF64[i + 0.1im * j for i in 1:4, j in 1:8]
        k_sup = [0.2, 0.4, 0.0]
        cached_eigenpairs(() -> (sup_calls[] += 1; (E_sup, C_sup)), d1, k_sup, 0.0, 8, true)
        @test sup_calls[] == 1
        # Different ef (0.05) and smaller nb (4) strictly inside (-3, 3), sparse served by dense!
        e_sub, c_sub = cached_eigenpairs(() -> (sup_calls[] += 1; (zeros(4), zeros(ComplexF64, 4, 4))),
            d1, k_sup, 0.05, 4, false)
        @test sup_calls[] == 1 && e_sub == [-1.0, -0.2, 0.2, 1.0] && c_sub == C_sup[:, 3:6]
        @test CACHE_STATS["eigen_superset_hits"] >= 1
        # Superset + TRS combined at -k_sup.
        e_sub_t, c_sub_t = cached_eigenpairs(() -> (sup_calls[] += 1; (zeros(4), zeros(ComplexF64, 4, 4))),
            d1, [-0.2, -0.4, 0.0], 0.05, 4, false; trs=true)
        @test sup_calls[] == 1 && e_sub_t == [-1.0, -0.2, 0.2, 1.0] && c_sub_t == conj.(C_sup[:, 3:6])
        # Window bracketing superset hit.
        w_hit = find_bracketing_eigenpairs(d1, [-0.2, -0.4, 0.0], 0.0, 1.5, false; trs=true)
        @test !isnothing(w_hit) && w_hit[1] == E_sup && w_hit[2] == conj.(C_sup)
        # Boundary violation: ef=2.5, nb=4 requires radius beyond e[end]=3.0 -> MUST MISS.
        cached_eigenpairs(() -> (sup_calls[] += 1; ([1.5, 2.0, 2.5, 3.5], zeros(ComplexF64, 4, 4))),
            d1, k_sup, 2.5, 4, false)
        @test sup_calls[] == 2
        # Sparse cache must NOT serve a dense=true request.
        k_sp = [0.3, 0.1, 0.0]
        sp_calls = Ref(0)
        cached_eigenpairs(() -> (sp_calls[] += 1; (E_sup, C_sup)), d1, k_sp, 0.0, 8, false)
        cached_eigenpairs(() -> (sp_calls[] += 1; (E_sup[3:6], C_sup[:, 3:6])), d1, k_sp, 0.0, 4, true)
        @test sp_calls[] == 2

        # 5. Volatile info.json fields (fermi_level) do not bust v1 cache directory;
        #    collinear spin channels are strictly isolated.
        v1_in = mkpath(joinpath(root, "v1"))
        write(joinpath(v1_in, "POSCAR"), "poscar")
        write(joinpath(v1_in, "hamiltonian.h5"), "ham")
        write(joinpath(v1_in, "overlap.h5"), "ovlp")
        write(joinpath(v1_in, "info.json"), JSON.json(Dict("isspinful" => false, "fermi_level" => 1.0)))
        dv1_a = eigen_cache_directory(cache, v1_in)
        sleep(0.02)
        write(joinpath(v1_in, "info.json"), JSON.json(Dict("isspinful" => false, "fermi_level" => 1.0005)))
        dv1_b = eigen_cache_directory(cache, v1_in)
        @test dv1_a == dv1_b
        # Spin channel isolation.
        d_up = eigen_cache_directory(cache, v1_in; channel="up")
        d_dn = eigen_cache_directory(cache, v1_in; channel="dn")
        @test d_up != d_dn && d_up != dv1_a

        # Existing populated legacy directory is automatically preserved and reused.
        v1_leg = mkpath(joinpath(root, "v1_leg"))
        write(joinpath(v1_leg, "POSCAR"), "poscar2")
        write(joinpath(v1_leg, "hamiltonian.h5"), "ham2")
        write(joinpath(v1_leg, "info.json"), JSON.json(Dict("isspinful" => false, "fermi_level" => 2.5)))
        raw_hashes = [f * "=" * bytes2hex(sha256(read(joinpath(v1_leg, f)))) for f in ("hamiltonian.h5", "info.json", "POSCAR")]
        leg_dir = mkpath(joinpath(cache, bytes2hex(sha256(join(raw_hashes, "\n")))))
        write(joinpath(leg_dir, "dummy.h5"), "x")
        @test eigen_cache_directory(cache, v1_leg) == leg_dir

        # 6. Inertia cache (exact + TRS folding).
        in_calls = Ref(0)
        b1 = cached_inertia(() -> (in_calls[] += 1; 42), d1, [0.125, 0.375, 0.0], 0.5; trs=true)
        b2 = cached_inertia(() -> (in_calls[] += 1; 99), d1, [0.125, 0.375, 0.0], 0.5; trs=true)
        b3 = cached_inertia(() -> (in_calls[] += 1; 99), d1, [0.875, 0.625, 0.0], 0.5; trs=true)
        @test b1 == 42 && b2 == 42 && b3 == 42 && in_calls[] == 1
        @test probe_inertia(d1, [0.875, 0.625, 0.0], 0.5; trs=true) == :trs

        # 7. Neighbour overlaps: decoupled from ef/dense, sensitive to gauge across all rows.
        C_a = [zeros(ComplexF64, 20, 2), zeros(ComplexF64, 20, 2)]
        C_a[1][12, 1] = 1.0; C_a[1][18, 2] = 1.0
        C_a[2][12, 1] = 1.0; C_a[2][18, 2] = 1.0
        C_b = deepcopy(C_a); C_b[1][12, 1] = -1.0 # differs only in row 12 (first 4 rows are zero)
        K = [kmesh.KPoint(1, 1, [kmesh.Neighbor(2, [0.5, 0.0], 1.5, ComplexF64[1 2; 3 4])]),
             kmesh.KPoint(2, 1, [kmesh.Neighbor(1, [-0.5, 0.0], 1.5, ComplexF64[5 6; 7 8])])]
        builds = Ref(0)
        build() = (builds[] += 1; K)
        cached_neighbors(build, d1, [2, 1, 1], 0.0, 2, false, "midpoint", C_a)
        # Different ef and dense flag with identical C_a -> MUST HIT.
        K2 = cached_neighbors(build, d1, [2, 1, 1], 0.01, 2, true, "midpoint", C_a)
        @test builds[] == 1 && K2[2].neighbors[1].overlap == K[2].neighbors[1].overlap
        # Gauge change in row 12 (even though rows 1:4 are all zero) -> MUST MISS.
        cached_neighbors(build, d1, [2, 1, 1], 0.0, 2, false, "midpoint", C_b)
        @test builds[] == 2

        # 7b. Canonical TRS partner prevents gauge drift when duplicate partner file appears later.
        d_trs = eigen_cache_directory(joinpath(root, "cache_trs_canon"), input)
        k_lo = [0.25, 0.75, 0.0]
        k_hi = [0.75, 0.25, 0.0]
        C_lo = ComplexF64[1.0+0.2im 0.3-0.4im; -0.1+0.5im 0.8+0.1im]
        C_hi_other_gauge = -C_lo  # different global phase
        cached_eigenpairs(() -> ([0.1, 0.2], C_lo), d_trs, k_lo, 0.0, 2, false; trs=true)
        # Load k_hi via TRS from k_lo
        _, C_hi_1 = cached_eigenpairs(() -> error("should hit TRS"), d_trs, k_hi, 0.0, 2, false; trs=true)
        # Now manually dump a duplicate file for k_hi with opposite sign
        p_hi = _tagged_eigen_path(d_trs, _normalize_k(k_hi), 0.0, 2, false)
        _atomic_h5(d_trs, p_hi) do f
            f["energy"] = [0.1, 0.2]; f["vectors"] = C_hi_other_gauge
            f["k"] = k_hi; f["ef"] = 0.0; f["nb"] = 2; f["dense"] = false
        end
        # Reloading k_hi with trs=true MUST still return C_hi_1 (canonical min(k, -k) gauge)!
        _, C_hi_2 = cached_eigenpairs(() -> error("should hit canonical TRS"), d_trs, k_hi, 0.0, 2, false; trs=true)
        @test C_hi_2 == C_hi_1

        # 8. Real-symmetric fast path in occupied_below matches Hermitian generalised eigen.
        H_real = sparse(ComplexF64[2.0 0.5 0.0; 0.5 -1.0 0.3; 0.0 0.3 0.2])
        H_cplx = sparse(ComplexF64[2.0 0.5+0.2im 0.0; 0.5-0.2im -1.0 0.3; 0.0 0.3 0.2])
        S_sp = sparse(ComplexF64[1.0 0.1 0.0; 0.1 1.0 0.05; 0.0 0.05 1.0])
        ev_r = eigen(Hermitian(Matrix(H_real)), Hermitian(Matrix(S_sp))).values
        ev_c = eigen(Hermitian(Matrix(H_cplx)), Hermitian(Matrix(S_sp))).values
        for sh in (-1.5, 0.0, 0.5, 3.0)
            @test occupied_below(H_real, S_sp, sh) == count(<(sh), ev_r)
            @test occupied_below(H_cplx, S_sp, sh) == count(<(sh), ev_c)
        end
    end
end
