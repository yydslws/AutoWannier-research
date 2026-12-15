using Test, LinearAlgebra, HDF5, JSON, SHA, Random

const REPO_ROOT = dirname(dirname(@__DIR__))
if !isdefined(Main, :FewbandLib)
    include(joinpath(REPO_ROOT, "workflow", "fewband_lib.jl"))
end
if !isdefined(Main, :FermiLevel)
    include(joinpath(REPO_ROOT, "workflow", "fermi_level.jl"))
end
if !isdefined(Main, :LargeOperators)
    include(joinpath(REPO_ROOT, "workflow", "large_operators.jl"))
end
if !isdefined(Main, :eigenvector_gauge_digest)
    include(joinpath(REPO_ROOT, "workflow", "reconstruct_w_ao.jl"))
end

@testset "Surgical Fixes: Odd-Electron Occupation, Strict Gauge Verification & 3D Metal Headroom" begin
    @testset "1. Odd-electron open-shell diagnostics (FermiLevel + Fewband)" begin
        # Spin-degenerate 5 electrons across 6 bands -> band 3 is half-occupied (0.5/spin)
        E_k = [Float64[-3.0, -2.0, 0.0, 2.0, 3.0, 4.0],
               Float64[-2.8, -1.9, 0.2, 2.1, 3.1, 4.1]]
        res_odd = Main.FermiLevel.determine_fermi_level_spectrum(
            E_k; n_ao=6, electron_count=5.0, charge=0.0, kweights=[0.5, 0.5], spin_mode="non_spin", spinful=false, smearing_K=300.0
        )
        @test res_odd.status == :ok
        @test res_odd.phase == :metal
        @test res_odd.diagnostics["open_shell_unpolarized"] == true
        @test res_odd.diagnostics["half_occupied_band_1based"] == 3
        @test !isnothing(res_odd.diagnostics["spin_polarization_warning"])
        @test occursin("spin-polarized", res_odd.diagnostics["spin_polarization_warning"])

        # Closed-shell even electron count (4 electrons) -> insulator gap, no open-shell warning
        res_even = Main.FermiLevel.determine_fermi_level_spectrum(
            E_k; n_ao=6, electron_count=4.0, charge=0.0, kweights=[0.5, 0.5], spin_mode="non_spin", spinful=false, smearing_K=0.0
        )
        @test res_even.status == :ok
        @test res_even.phase == :insulator
    end

    @testset "2. Strict cached eigenvector gauge verification in LargeOperators" begin
        Random.seed!(42)
        n_ao, nb, nw, nk = 32, 8, 4, 2
        ks = [0.0 0.5; 0.0 0.0; 0.0 0.0]
        C_list = [Matrix(qr(randn(ComplexF64, n_ao, nb)).Q) for _ in 1:nk]
        E_list = [sort(randn(nb)) for _ in 1:nk]
        U = zeros(ComplexF64, nb, nw, nk)
        for ik in 1:nk
            U[:, :, ik] = Matrix(qr(randn(ComplexF64, nb, nw)).Q)
        end

        mktempdir() do tmp
            model_dir = joinpath(tmp, "model")
            cache_dir = joinpath(tmp, "cache")
            mkpath(model_dir); mkpath(cache_dir)

            u_path = joinpath(model_dir, "U_optimized.h5")
            h5open(u_path, "w") do f
                f["U_optimized"] = U
            end
            u_sha = bytes2hex(open(sha256, u_path))

            per_k = Vector{Dict{String,Any}}(undef, nk)
            for ik in 1:nk
                kf = Float64.(ks[:, ik])
                a = round(Int64, mod(kf[1], 1.0) * 1_000_000_000)
                fname = "k_$(a)_0_0__test.h5"
                h5open(joinpath(cache_dir, fname), "w") do f
                    f["k"] = kf
                    f["values"] = E_list[ik]
                    f["vectors"] = C_list[ik]
                end
                c_sha, _, _ = Main.eigenvector_gauge_digest(C_list[ik])
                e_sha = bytes2hex(sha256(reinterpret(UInt8, Float64.(E_list[ik]))))
                per_k[ik] = Dict{String,Any}(
                    "k_index" => ik,
                    "k_frac" => kf,
                    "e_sha256" => e_sha,
                    "c_gauge_sha256" => c_sha,
                    "cache_file" => fname,
                    "trs_conjugate" => false,
                    "cache_band_ids" => collect(1:nb),
                )
            end

            manifest = Dict{String,Any}(
                "schema_version" => 1,
                "u_optimized_sha256" => u_sha,
                "n_ao" => n_ao,
                "per_k" => per_k,
            )
            mpath = joinpath(model_dir, "w_ao_manifest.json")
            open(io -> JSON.print(io, manifest, 2), mpath, "w")

            # (a) Valid cache + matching manifest -> passes with gauge_verified provenance
            W_ok, src_ok = Main.LargeOperators.load_w_bloch_frames(model_dir, ks, n_ao; cache_dir=cache_dir)
            @test src_ok == "streamed_cache_C_times_U_gauge_verified"
            for ik in 1:nk
                @test maximum(abs, W_ok[ik] .- C_list[ik] * U[:, :, ik]) < 1e-12
            end

            # (b) Random column phase drift on cached C(k=2) -> MUST throw hard error!
            C_bad = copy(C_list[2])
            C_bad[:, 3] .*= cis(0.73)
            h5open(joinpath(cache_dir, per_k[2]["cache_file"]), "w") do f
                f["k"] = Float64.(ks[:, 2])
                f["values"] = E_list[2]
                f["vectors"] = C_bad
            end
            @test_throws ErrorException Main.LargeOperators.load_w_bloch_frames(model_dir, ks, n_ao; cache_dir=cache_dir)

            # Restore valid C(k=2), tamper with U_optimized.h5 -> MUST throw SHA mismatch error!
            h5open(joinpath(cache_dir, per_k[2]["cache_file"]), "w") do f
                f["k"] = Float64.(ks[:, 2])
                f["values"] = E_list[2]
                f["vectors"] = C_list[2]
            end
            U_bad = copy(U); U_bad[1, 1, 1] += 1e-3
            h5open(u_path, "w") do f
                f["U_optimized"] = U_bad
            end
            @test_throws ErrorException Main.LargeOperators.load_w_bloch_frames(model_dir, ks, n_ao; cache_dir=cache_dir)

            # (c) Missing manifest -> refused by default, allowed ONLY with explicit opt-in
            rm(mpath)
            @test_throws ErrorException Main.LargeOperators.load_w_bloch_frames(model_dir, ks, n_ao; cache_dir=cache_dir)
            W_leg, src_leg = Main.LargeOperators.load_w_bloch_frames(
                model_dir, ks, n_ao; cache_dir=cache_dir, allow_unverified_legacy=true)
            @test src_leg == "streamed_cache_C_times_U_unverified_legacy"
            @test length(W_leg) == nk
        end
    end

    @testset "3. 3D entangled metallic supercell candidate headroom" begin
        opts = Dict{String,Any}()
        params = Dict{String,Any}("num_band" => 80)
        c_std = Main.FewbandLib.num_wann_candidates(opts, params, 12; auto_escalate=true, n_ao=3584, metal_3d=false)
        c_m3d = Main.FewbandLib.num_wann_candidates(opts, params, 12; auto_escalate=true, n_ao=3584, metal_3d=true)
        @test maximum(c_m3d) >= 64
        @test maximum(c_m3d) > maximum(c_std)
        # Non-3D / small-cell behavior remains unchanged
        @test c_std == [24, 36, 48]
    end

    @testset "4. reference_spectra window-centered shift & cache reuse" begin
        if !isdefined(Main, :_FewbandRefSpecTest)
            @eval Main module _FewbandRefSpecTest
                include(joinpath(dirname(dirname(@__DIR__)), "workflow", "fewband.jl"))
            end
        end
        FB = Main._FewbandRefSpecTest
        using SparseArrays
        Random.seed!(108)
        n = 48
        # Build a clean gapped Hermitian sparse H(R) and SPD S(R):
        # 24 valence states in [-0.45, +0.15] and 24 conduction states in [+1.55, +2.15]
        Q, _ = qr(randn(ComplexF64, n, n))
        U0 = Matrix(Q)
        evals0 = vcat(collect(range(-0.45, 0.15; length=24)), collect(range(1.55, 2.15; length=24)))
        H0_d = Hermitian(U0 * Diagonal(evals0) * U0')
        H0 = sparse(0.5 * (H0_d + H0_d'))
        H1 = sparse(0.03 * Diagonal(vcat(fill(-1.0, 24), fill(1.0, 24))))
        S0 = sparse(Matrix{ComplexF64}(I, n, n))
        H_R = Dict([0, 0, 0] => H0, [1, 0, 0] => H1, [-1, 0, 0] => sparse(H1'))
        S_R = Dict([0, 0, 0] => S0)
        d_mock = (
            n = n,
            H = H_R,
            S = S_R,
            B = Matrix{Float64}(I, 3, 3),
            pos = zeros(Float64, 3, n),
        )
        cfg = Dict{String,Any}("num_band" => 40)
        kpts = [[0.11, 0.0, 0.0], [0.23, 0.0, 0.0], [0.37, 0.0, 0.0]]
        win = (-0.25, 0.15)
        ef_offcenter = 0.90   # wide-gap mid-gap ef, 0.95 eV away from win_mid = -0.05!
        mktempdir() do cdir
            FB.job.reset_cache_stats!()
            ref_t, _, ref_f = FB.reference_spectra(
                d_mock, kpts, ef_offcenter, 0.20, cfg, cdir;
                trs=true, dense=false, win=win, true_ef=ef_offcenter,
            )
            @test length(ref_t) == 3
            for (idx, k) in enumerate(kpts)
                Hk = FB.job.bloch_sparse(H_R, k)
                Sk = FB.job.bloch_sparse(S_R, k)
                ed = sort(real.(eigvals(Hermitian(Matrix(Hk)), Hermitian(Matrix(Sk)))))
                ex_in = filter(x -> win[1] <= x <= win[2], ed)
                @test length(ref_t[idx]) == length(ex_in)
                @test maximum(abs, ref_t[idx] .- ex_in) < 1e-10
            end
            # Confirm cached interior spectra used window-centered shift (-0.05), NOT 0.90!
            h5s = filter(f -> endswith(f, ".h5"), readdir(cdir))
            @test length(h5s) == 3
            for fn in h5s
                ef_cached = h5open(joinpath(cdir, fn), "r") do f
                    Float64(read(f["ef"]))
                end
                @test abs(ef_cached - (-0.05)) < 1e-12
            end
            # Second call hits cache with zero new solves
            h_before = FB.job.CACHE_STATS["eigen_hits"]
            ref_t2, _, _ = FB.reference_spectra(
                d_mock, kpts, ef_offcenter, 0.20, cfg, cdir;
                trs=true, dense=false, win=win, true_ef=ef_offcenter,
            )
            @test FB.job.CACHE_STATS["eigen_hits"] >= h_before + 3
            @test all(i -> maximum(abs, ref_t2[i] .- ref_t[i]) < 1e-12, 1:3)
        end
    end

    @testset "5. reference_spectra gapped boundary Sylvester inertia certification" begin
        if !isdefined(Main, :_FewbandRefSpecTest)
            @eval Main module _FewbandRefSpecTest
                include(joinpath(dirname(dirname(@__DIR__)), "workflow", "fewband.jl"))
            end
        end
        FB = Main._FewbandRefSpecTest
        using SparseArrays
        Random.seed!(109)
        n = 24
        Q, _ = qr(randn(Float64, n, n))
        U0 = Matrix{ComplexF64}(Matrix(Q))
        evals0 = vcat(
            collect(range(7.50, 8.20; length=8)),
            [8.35, 8.36, 8.38, 8.39],
            [9.67, 9.69, 9.72, 9.76],
            collect(range(9.90, 10.50; length=8)),
        )
        H0_d = Hermitian(U0 * Diagonal(evals0) * U0')
        H0 = sparse(0.5 * (H0_d + H0_d'))
        H1 = sparse(0.002 * Diagonal(vcat(fill(-1.0, 12), fill(1.0, 12))))
        S0 = sparse(Matrix{ComplexF64}(I, n, n))
        H_R = Dict([0, 0, 0] => H0, [1, 0, 0] => H1, [-1, 0, 0] => sparse(H1'))
        S_R = Dict([0, 0, 0] => S0)
        d_gap = (
            n = n,
            H = H_R,
            S = S_R,
            B = Matrix{Float64}(I, 3, 3),
            pos = zeros(Float64, 3, n),
        )
        kpts = [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]]

        # Case 1: upper window edge inside band gap (last(e) ~ 8.39 < whi = 8.46)
        mktempdir() do cdir
            ref_t, _, _ = FB.reference_spectra(
                d_gap, kpts, 8.90, 0.06, Dict{String,Any}("num_band" => 8), cdir;
                trs=true, dense=false, win=(8.34, 8.46), true_ef=8.90,
            )
            @test length(ref_t) == 3
            for (idx, k) in enumerate(kpts)
                Hk = FB.job.bloch_sparse(H_R, k)
                Sk = FB.job.bloch_sparse(S_R, k)
                ed = sort(real.(eigvals(Hermitian(Matrix(Hk)), Hermitian(Matrix(Sk)))))
                ex_in = filter(x -> 8.34 <= x <= 8.46, ed)
                @test length(ex_in) == 4
                @test length(ref_t[idx]) == 4
                @test maximum(abs, ref_t[idx] .- ex_in) < 1e-10
            end
        end

        # Case 2: symmetric lower window edge inside band gap (first(e) ~ 9.67 > wlo = 9.50)
        mktempdir() do cdir
            ref_t, _, _ = FB.reference_spectra(
                d_gap, kpts, 8.90, 0.15, Dict{String,Any}("num_band" => 8), cdir;
                trs=true, dense=false, win=(9.50, 9.80), true_ef=8.90,
            )
            @test length(ref_t) == 3
            for (idx, k) in enumerate(kpts)
                Hk = FB.job.bloch_sparse(H_R, k)
                Sk = FB.job.bloch_sparse(S_R, k)
                ed = sort(real.(eigvals(Hermitian(Matrix(Hk)), Hermitian(Matrix(Sk)))))
                ex_in = filter(x -> 9.50 <= x <= 9.80, ed)
                @test length(ex_in) == 4
                @test length(ref_t[idx]) == 4
                @test maximum(abs, ref_t[idx] .- ex_in) < 1e-10
            end
        end

        # Case 3: genuinely under-bracketed (num_band=2 vs 4 states in [8.34, 8.46]) still errors
        mktempdir() do cdir
            err_hit = false
            try
                FB.reference_spectra(
                    d_gap, [kpts[1]], 8.90, 0.06, Dict{String,Any}("num_band" => 2), cdir;
                    trs=true, dense=false, win=(8.34, 8.46), true_ef=8.90,
                )
            catch ex
                err_hit = occursin("Validation spectrum does not bracket target", sprint(showerror, ex))
            end
            @test err_hit
        end
    end

    @testset "6. --auto-adapt candidate escalation & preflight end-to-end" begin
        using TOML
        # parse_cli recognizes --auto-adapt / --no-auto-adapt
        c1 = FewbandLib.parse_cli(["dummy_in", "-o", "dummy_out", "--auto-adapt"])
        @test get(c1.overrides, "auto_adapt", false) === true
        c2 = FewbandLib.parse_cli(["dummy_in", "-o", "dummy_out", "--no-auto-adapt"])
        @test get(c2.overrides, "auto_adapt", true) === false

        # auto_adapt_num_wann_candidates rescues Si 8x8x8 case (requested [16], nf=24, nb=48)
        ad1, flag1 = FewbandLib.auto_adapt_num_wann_candidates([16], 24, 48; spinful=false)
        @test flag1 === true
        @test !isempty(ad1)
        @test all(w -> 24 <= w <= 48, ad1)
        @test first(ad1) == 24

        # Existing valid candidate is preserved untouched
        ad2, flag2 = FewbandLib.auto_adapt_num_wann_candidates([16, 24], 24, 48; spinful=false)
        @test flag2 === false
        @test ad2 == [24]

        # Spinful odd nf rounds up to even candidates inside [nf, nb]
        ad3, flag3 = FewbandLib.auto_adapt_num_wann_candidates([8], 13, 32; spinful=true)
        @test flag3 === true
        @test all(w -> 14 <= w <= 32 && iseven(w), ad3)

        # Impossible case (nf > nb) stays empty (never fabricates bands)
        ad4, flag4 = FewbandLib.auto_adapt_num_wann_candidates([16], 52, 48; spinful=false)
        @test flag4 === false
        @test isempty(ad4)

        # End-to-end preflight CLI on real repo fixture tests/MoTe2/preprocessed
        fixture = joinpath(REPO_ROOT, "tests", "MoTe2", "preprocessed")
        @test isdir(fixture)
        mktempdir() do td
            jpath = joinpath(td, "preflight.json")
            tpath = joinpath(td, "safe.toml")
            cmd = addenv(`$(Base.julia_cmd()) --project=$(REPO_ROOT) $(joinpath(REPO_ROOT, "tools", "preflight.jl")) $(fixture) --rel-window -2.0,2.0 --write-toml $(tpath) --json $(jpath)`, "AW_ALLOW_LEGACY_E3" => "1")
            @test success(cmd)
            @test isfile(jpath)
            @test isfile(tpath)
            jdata = JSON.parsefile(jpath)
            @test jdata["n_ao"] > 0
            @test jdata["nf_probe"] >= 1
            rec = jdata["recommended"]
            @test all(w -> jdata["nf_probe"] <= w <= rec["num_band"], rec["num_wann_candidates"])
            @test rec["auto_adapt"] === true
            tdata = TOML.parsefile(tpath)
            @test tdata["num_band"] == rec["num_band"]
            @test tdata["num_wann_candidates"] == rec["num_wann_candidates"]
            @test tdata["auto_adapt"] === true
        end
    end
end
