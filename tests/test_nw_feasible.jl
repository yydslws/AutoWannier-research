using Test, Random
include(joinpath(@__DIR__, "..", "workflow", "subspace_policy.jl"))
include(joinpath(@__DIR__, "..", "workflow", "nw_feasible.jl"))
using .NWFeasible

# Synthetic k set: global spectrum = 0.01*(1:N) + small k-dependent shift; each k solves `nb` states
# starting at global index off_k+1; frozen window [wlo, whi].
function synth(; nk=8, nb=60, seed=1)
    rng = MersenneTwister(seed)
    E = Vector{Vector{Float64}}(undef, nk)
    offs = Int[]
    for k in 1:nk
        off = 100 + rand(rng, 0:6)
        g = (off + 1):(off + nb)
        E[k] = [0.01 * i + 0.004 * sin(k + 0.3 * i) for i in g]
        push!(offs, off)
    end
    return E, offs
end

@testset "NWFeasible" begin
    @testset "range equals split-pool admissibility" begin
        for seed in 1:5
            E, offs = synth(seed=seed)
            wlo, whi = 1.30, 1.45
            frz = frozen_sets(E, wlo, whi)
            r = feasible_range(E, frz, offs)
            @test !isnothing(r)
            r.ok || continue
            for nw in (r.nw_lo - 2):(r.nw_hi + 2)
                nw <= 0 && continue
                plan = SubspacePolicy.compute_index_consistent_split_pools(E, frz, offs, nw)
                # nw == nw_lo can give an all-zero buffer (pool code returns nothing): only test > nw_lo
                if nw > r.nw_lo
                    @test isnothing(plan) == !admissible(r, nw)
                end
                if !isnothing(plan)
                    lo, hi = start_range(r, nw)
                    @test lo <= plan.B_min <= hi
                    @test (plan.B_lo, plan.B_hi) == (lo, hi)
                end
            end
        end
    end

    @testset "Cu6 NB281 numbers (from the stopped task-39 log)" begin
        # A=4606, D=4869, B=4720, C=4803 -> [84, 264]; NW=240 admissible, old headroom 0.85*281=238
        E = [collect(1.0:281.0), collect(1.0:264.0)]
        offs = [4605, 4605]           # a=4606
        E[1] = collect(1.0:281.0)     # d1 = 4605+281 = 4886
        E[2] = collect(1.0:264.0)     # d2 = 4869 -> D
        frz = [collect(115:198), collect(120:150)]   # b=4720.., c=4803 at k1
        r = feasible_range(E, frz, offs)
        @test (r.A, r.B, r.C, r.D) == (4606, 4720, 4803, 4869)
        @test (r.nw_lo, r.nw_hi) == (84, 264)
        @test admissible(r, 240)
        esc = metal_escalation([156, 224], r; nb=281)
        @test esc.candidates == [240, 264]
        @test !esc.needs_nb_expand
        @test metal_initial_candidates(78, 84, r) == [156, 234, 264]
    end

    @testset "NB needed" begin
        r = (; ok=true, A=1353, B=1404, C=1443, D=1461, nw_lo=40, nw_hi=109)   # Cu4 NB128
        @test nb_for_target(r, 128, 100) == 128
        @test nb_for_target(r, 128, 144) == 176          # 128 + 35 + 8 -> 171 -> 176
        rs = (; ok=false, A=1410, B=1404, C=1443, D=1461, nw_lo=40, nw_hi=52)  # lower side short by 6
        @test nb_for_target(rs, 128, 48) == 152          # 128 + max(12, 0) + 8 = 148 -> 152
        esc = metal_escalation([66, 99, 102], r; nb=128)
        @test esc.needs_nb_expand && esc.desired_nw == 112
        @test esc.candidates == [109]
        p = nb_from_probe([1420, 1428, 1432], [1405, 1410, 1414], [1430, 1440, 1445], 208)
        @test p.spread == 12 && p.w_need == 220
        @test p.nb == 232                            # 208 + 12 + 8 = 228 -> 232
        # task 45 numbers: Cu4 probes (spread 34, target 208) -> 256; Al5 (spread 27, target 264) -> 304
        @test nb_from_probe([1400, 1434, 1420], [1400, 1400, 1400], [1440, 1440, 1440], 208).nb == 256
        @test nb_from_probe([700, 727, 710], [700, 700, 700], [760, 760, 760], 264).nb == 304
    end

    @testset "mesh point cap" begin
        m = mesh_point_cap([5, 5, 5], 1600, 296, 0.4, 88.0; k_workers=8)
        @test m.fits && m.n_irr == 67 && m.workers >= 1
        @test !mesh_point_cap([8, 8, 8], 60000, 400, 20.0, 88.0).fits
    end
end

@testset "NWFeasible helpers" begin
    em(n, m) = Dict("near_ef_missing" => n, "near_ef_spurious" => 0, "true_missing" => m)
    R(nw, n, m; mesh=[4, 4, 4], nb=263) = Dict{String,Any}("num_wann" => nw, "kmesh" => mesh, "outer_nb" => nb, "edge_match" => em(n, m))
    # Al5-like: 210 -> 252 keeps 13 near-E_F defects, 40 -> 31 missing: weak
    @test nw_step_weak([R(210, 13, 40), R(252, 13, 31)], [4, 4, 4], 263)
    @test !nw_step_weak([R(210, 13, 40), R(252, 5, 31)], [4, 4, 4], 263)     # near-E_F improved
    @test !nw_step_weak([R(210, 2, 40), R(252, 2, 12)], [4, 4, 4], 263)      # window halved
    @test !nw_step_weak([R(210, 0, 4), R(252, 0, 2)], [4, 4, 4], 263)        # clean near E_F, <= 2 left
    @test !nw_step_weak([R(210, 13, 40), R(252, 13, 31; nb=384)], [4, 4, 4], 263)   # different NB
    memo = Dict{Tuple{UInt,Int},Any}()
    E, offs = synth(seed=3)
    data = (; E=E, ks=zeros(3, length(E)))
    calls = Ref(0)
    inert = (kv, piv, ik) -> (calls[] += 1; offs[ik] + count(<(piv), E[ik]))
    r1 = range_for_data(memo, data, (1.30, 1.45), 1.38; active=true, pivot_fn=(e, ef) -> ef, inertia_fn=inert)
    n1 = calls[]
    r2 = range_for_data(memo, data, (1.30, 1.45), 1.38; active=true, pivot_fn=(e, ef) -> ef, inertia_fn=inert)
    @test r1 == r2 && calls[] == n1 == length(E)
    @test r1 == feasible_range(E, frozen_sets(E, 1.30, 1.45), offs)
    # offsets already stored by a candidate build (other data object, same spectrum): no inertia at all
    E3, offs3 = synth(seed=11); store_offsets!(E3, 1.38, offs3)
    calls[] = 0
    r3 = range_for_data(memo, (; E=deepcopy(E3), ks=zeros(3, length(E3))), (1.30, 1.45), 1.38; active=true,
                        pivot_fn=(e, ef) -> ef, inertia_fn=(kv, piv, ik) -> (calls[] += 1; 0))
    @test calls[] == 0 && r3 == feasible_range(E3, frozen_sets(E3, 1.30, 1.45), offs3)
    est = probe_nb_estimate((kv, sh) -> round(Int, 1000 + 100 * sh + 3 * kv[1]), [[0.0, 0, 0], [0.5, 0, 0]], (8.0, 8.4), 8.2, 24, 34)
    @test est.nw_top == 192 && est.nw_target == 208 && est.nb >= est.nw_target
end

@testset "offset memo (task 44)" begin
    E, offs = synth(seed=7)
    @test isnothing(cached_offsets(E, 1.38))
    store_offsets!(E, 1.38, offs)
    @test cached_offsets(E, 1.38) == offs
    @test isnothing(cached_offsets(E, 1.39))                    # other centre, other key
    E2 = deepcopy(E); E2[3][5] += 1e-9
    @test isnothing(cached_offsets(E2, 1.38))                   # any change of the spectrum invalidates
end

@testset "offset from the solve-centre count (task 49)" begin
    full = sort(rand(MersenneTwister(5), 400) .* 4.0)          # complete spectrum of one k
    ek = full[101:180]                                            # bands nearest the solve centre
    c = 0.5 * (ek[40] + ek[41])
    n_c = count(<(c), full)
    @test offset_from_center(ek, c, n_c) == 100
    piv = 0.5 * (ek[60] + ek[61])                                 # a fresh count at another pivot agrees
    @test count(<(piv), full) - count(<(piv), ek) == offset_from_center(ek, c, n_c)
    @test isnothing(offset_from_center(ek, c, nothing))           # nothing stored
    @test isnothing(offset_from_center(ek, ek[1] - 0.01, 100))    # centre outside the solved span
    @test isnothing(offset_from_center(ek, ek[30] + 1e-9, 129))   # centre on a level: count ambiguous
    # mixed: centre stored at some k only, pivot path for the rest; same offsets, fewer fresh counts
    E, offs = synth(seed=21)
    ks = zeros(3, length(E)); calls = Ref(0)
    inert = (kv, piv, ik) -> (calls[] += 1; offs[ik] + count(<(piv), E[ik]))
    st = Dict{String,Int}()
    ctr = (kv, ik) -> isodd(ik) ? (1.38, offs[ik] + count(<(1.38), E[ik])) : nothing
    o = global_offsets(inert, E, ks, 1.38; pivot_fn=(e, ef) -> ef, center_fn=ctr, stats=st)
    @test o == offs
    @test calls[] == st["pivot"] == count(iseven, eachindex(E)) && st["center"] == count(isodd, eachindex(E))
end

@testset "NWFeasible Task 53 plan_refined_nb and allow_one_screen_descend" begin
    r_old = (; ok=true, A=630, B=720, C=793, D=911, nw_lo=74, nw_hi=282)
    # Al5 case: old_nb=304, nw_seed=280, s1_ref=296 -> raw need = 8*cld(296+22+8, 8) = 328 (no longer clamped to 304!)
    @test NWFeasible.plan_refined_nb(304, r_old, 280, 296, 6485; margin=8, q=8, max_grow=32) == 328
    # Prefers existing cached NB if it covers the need within max_grow
    @test NWFeasible.plan_refined_nb(304, r_old, 280, 296, 6485; margin=8, q=8, max_grow=32, existing_nbs=[312, 328, 336]) == 328
    # Crowded upper end (only 6 starts at NW280 with r_old) allows one downward probe
    em_ms = Dict("true_spurious" => 0, "true_missing" => 3, "near_ef_spurious" => 0, "near_ef_missing" => 0)
    @test NWFeasible.allow_one_screen_descend(em_ms, r_old, 280; min_starts=12) == true
    # Both spurious & missing allows one downward probe even with roomy starts
    em_both = Dict("true_spurious" => 2, "true_missing" => 3, "near_ef_spurious" => 0, "near_ef_missing" => 0)
    @test NWFeasible.allow_one_screen_descend(em_both, r_old, 240; min_starts=12) == true
    # Clean roomy missing-only does not trigger extra downward probe
    @test NWFeasible.allow_one_screen_descend(em_ms, r_old, 240; min_starts=12) == false
end

@testset "NWFeasible Task 69.2 real-spectrum cached NB reuse (Al5 5^3)" begin
    # Measured real-spectrum ranges on Al5 (win=[7.913, 8.313], E_F=8.112767)
    r444_304 = (; ok=true, A=630, B=720, C=793, D=911, nw_lo=74, nw_hi=282)
    r555 = Dict(
        296 => (; ok=true, A=633, B=728, C=790, D=907, nw_lo=63, nw_hi=275),
        304 => (; ok=true, A=627, B=728, C=790, D=911, nw_lo=63, nw_hi=285),
        312 => (; ok=true, A=621, B=728, C=790, D=919, nw_lo=63, nw_hi=299),
        320 => (; ok=true, A=618, B=728, C=790, D=921, nw_lo=63, nw_hi=304),
        328 => (; ok=true, A=612, B=728, C=790, D=922, nw_lo=63, nw_hi=311),
    )
    # Legal start counts match measured Al5 5^3 values
    @test start_count(r555[320], 264) == 41
    @test start_count(r555[320], 280) == 25
    @test start_count(r555[320], 296) == 9
    @test start_count(r555[328], 264) == 48
    @test start_count(r555[304], 280) == 6
    @test start_count(nothing, 264) == 0

    # Cached NB=320 is feasible for NW=264 (41 starts) and NW=280 (+step 296 admissible)
    @test cached_nb_feasible(r555[320], 264; s1_ref=280, min_starts=12)
    @test cached_nb_feasible(r555[320], 280; s1_ref=296, min_starts=12)
    # Cached NB=304 is NOT feasible for NW=280 (only 6 starts < 12, and 296 inadmissible)
    @test !cached_nb_feasible(r555[304], 280; s1_ref=296, min_starts=12)
    # Cached NB=296 is NOT feasible for NW=264 when requiring step 280 admissible
    @test !cached_nb_feasible(r555[296], 264; s1_ref=280, min_starts=12)
    @test cached_nb_feasible(r555[296], 264; s1_ref=280, min_starts=12, check_step_admissible=false)

    # Without range_fn, plan_refined_nb preserves Task 53 behavior (skips 320 -> 328)
    @test NWFeasible.plan_refined_nb(304, r444_304, 280, 296, 6485;
                                     existing_nbs=[304, 312, 320]) == 328
    # With real-spectrum range_fn, Al5 reuses cached 320 instead of solving 328
    @test NWFeasible.plan_refined_nb(304, r444_304, 280, 296, 6485;
                                     existing_nbs=[304, 312, 320],
                                     range_fn=nb -> get(r555, nb, nothing)) == 320
    # When only tight cached NB=304 exists, range_fn rejects it and falls back to 328
    @test NWFeasible.plan_refined_nb(304, r444_304, 280, 296, 6485;
                                     existing_nbs=[304],
                                     range_fn=nb -> get(r555, nb, nothing)) == 328
    # When cached NB >= nb_need already exists (e.g. 328), it is picked without falling back
    called = Ref(false)
    @test NWFeasible.plan_refined_nb(304, r444_304, 280, 296, 6485;
                                     existing_nbs=[320, 328],
                                     range_fn=nb -> (called[] = true; get(r555, nb, nothing))) == 328
    @test !called[]
    # Throwing or nothing range_fn degrades safely to nb_need
    @test NWFeasible.plan_refined_nb(304, r444_304, 280, 296, 6485;
                                     existing_nbs=[320],
                                     range_fn=nb -> error("cache unreadable")) == 328
end

include(joinpath(@__DIR__, "..", "workflow", "nb_cache_range.jl"))
using .NBCacheRange

@testset "NBCacheRange Task 71 lightweight cache-spectrum NB planner" begin
    # 1. Irreducible TRS k-point grouping: 5x5x5 (125) -> 63 independent points (Gamma + 62 pairs)
    ks5 = NBCacheRange._construct_mesh_kpts([5, 5, 5])
    @test size(ks5) == (3, 125)
    grps_trs = irreducible_k_groups(ks5; trs=true)
    grps_no = irreducible_k_groups(ks5; trs=false)
    @test length(grps_trs) == 63
    @test length(grps_no) == 125
    @test sum(length, grps_trs) == 125

    # 2. Synthetic 2x2x2 (8 pts -> 8 TRIM points) + 3x3x3 (27 pts -> 14 TRS groups) HDF5 energy-only tests
    using HDF5, JSON
    mktempdir() do tmp
        ks3 = NBCacheRange._construct_mesh_kpts([3, 3, 3])
        grps3 = irreducible_k_groups(ks3; trs=true)
        @test length(grps3) == 14
        ef = 8.112766613229775
        win = (7.913, 8.313)

        # Build synthetic Al5-like spectra matching NB=304 (A=627,D=911), NB=312 (A=621,D=919),
        # NB=320 (A=618,D=921), NB=328 (A=612,D=922), all with frozen B=728..C=790.
        function make_spec(nb, gidx)
            # Match endpoints (A,D) across k-groups while placing 63 bands inside [7.913, 8.313]
            a_map = Dict(304 => (627, 608), 312 => (621, 608), 320 => (618, 602), 328 => (612, 595))
            d_map = Dict(304 => (911, 930), 312 => (919, 932), 320 => (921, 937), 328 => (922, 939))
            a_lo = gidx == 1 ? a_map[nb][1] : a_map[nb][2]
            d_hi = gidx == 2 ? d_map[nb][1] : d_map[nb][2]
            # Adjust a_lo so exact band count = nb: [a0 .. a0+nb-1]
            off = gidx == 1 ? (a_map[nb][1] - 1) : (gidx == 2 ? (d_map[nb][1] - nb) : (a_map[nb][2] - 1))
            e = Float64[]
            for g in (off + 1):(off + nb)
                if g < 728
                    push!(e, 7.913 - 0.01 * (728 - g))
                elseif g <= 790
                    push!(e, 7.920 + 0.386 * (g - 728) / 62.0)
                else
                    push!(e, 8.313 + 0.01 * (g - 790))
                end
            end
            return e, off
        end

        function write_tier!(dir, nb; only_first_n_groups=length(grps3))
            for (gi, g) in enumerate(grps3)
                gi > only_first_n_groups && break
                kv = vec(ks3[:, first(g)])
                kn = NBCacheRange._normalize_k(kv)
                e, off = make_spec(nb, gi)
                p = NBCacheRange._tagged_eigen_path(dir, kn, ef, nb, false)
                h5open(p, "w") do f
                    # Intentionally write ONLY energy (no vectors dataset!) to prove zero vector I/O
                    f["energy"] = e
                    f["ef"] = ef
                    f["nb"] = nb
                    f["dense"] = false
                end
                ip = NBCacheRange._inertia_path(dir, kn, ef)
                if !isfile(ip)
                    below = off + count(<(ef), e)
                    open(io -> JSON.print(io, Dict("k" => kn, "ef" => ef, "below" => below)), ip, "w")
                end
            end
        end

        r_old = (; ok=true, A=630, B=720, C=793, D=911, nw_lo=74, nw_hi=282)

        # Case A: {304, 312, 320} fully cached -> picks 320 (25 starts at NW=280, NW=296 admissible)
        dA = mkpath(joinpath(tmp, "caseA"))
        for nb in (304, 312, 320); write_tier!(dA, nb); end
        pA = plan_refined_nb_from_cache(304, r_old, 280, 296, 6485, dA, [3, 3, 3], win, ef;
                                        trs=true, per_k_solve_s=25.0)
        @test pA.nb == 320
        @test pA.nb_need == 328
        @test pA.chosen_missing_irr == 0 && pA.nb_need_missing_irr == 14
        @test pA.avoided_solve_irr == 14 && pA.saved_solve_cost_s == 350.0
        @test !isnothing(pA.chosen_range) && start_count(pA.chosen_range, 280) == 25

        # Case B: partial 328 (first 8 points cached, remaining groups missing) + full 320
        # 8-point prescreen sees 328, but full independent-kpoint audit catches missing cost & picks 320!
        dB = mkpath(joinpath(tmp, "caseB"))
        for nb in (304, 312, 320); write_tier!(dB, nb); end
        write_tier!(dB, 328; only_first_n_groups=8)
        pB = plan_refined_nb_from_cache(304, r_old, 280, 296, 6485, dB, [3, 3, 3], win, ef;
                                        trs=true, n_prescreen=8, per_k_solve_s=25.0)
        @test 328 in pB.prescreened_nbs
        @test !(328 in pB.fully_cached_nbs)
        @test pB.nb == 320
        @test pB.chosen_missing_irr == 0 && pB.nb_need_missing_irr == 6
        @test pB.avoided_solve_irr == 6 && pB.saved_solve_cost_s == 150.0

        # Case C: without 320, {304, 312} fully cached -> picks 312 (20 starts at NW=280, NW=296 admissible)
        dC = mkpath(joinpath(tmp, "caseC"))
        for nb in (304, 312); write_tier!(dC, nb); end
        pC = plan_refined_nb_from_cache(304, r_old, 280, 296, 6485, dC, [3, 3, 3], win, ef; trs=true)
        @test pC.nb == 312 && pC.chosen_missing_irr == 0
        @test start_count(pC.chosen_range, 280) == 20

        # Case D: only 304 fully cached -> rejected (6 starts < 12, NW=296 inadmissible), returns 328
        dD = mkpath(joinpath(tmp, "caseD"))
        write_tier!(dD, 304)
        pD = plan_refined_nb_from_cache(304, r_old, 280, 296, 6485, dD, [3, 3, 3], win, ef; trs=true)
        @test pD.nb == 328 && pD.chosen_missing_irr == 14

        # Case E: 328 fully cached -> keeps 328 directly
        dE = mkpath(joinpath(tmp, "caseE"))
        for nb in (304, 312, 320, 328); write_tier!(dE, nb); end
        pE = plan_refined_nb_from_cache(304, r_old, 280, 296, 6485, dE, [3, 3, 3], win, ef; trs=true)
        @test pE.nb == 328 && pE.chosen_missing_irr == 0
    end
end
