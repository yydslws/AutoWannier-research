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
end
