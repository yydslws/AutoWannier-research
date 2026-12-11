# Finite-difference gradient and DFT-parity verification for L_tail (X2).
using LinearAlgebra, SparseArrays, Random, JSON, Test
import Optim

const ROOT = normpath(joinpath(@__DIR__, "../.."))
for f in ["scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl",
          "scdm_entanglement.jl", "subspace_opt.jl"]
    include(joinpath(ROOT, f))
end

using .kmesh
using .spread_functional
using .subspace_opt

function build_synthetic_system(mesh, B, nb, nw; seed=20261211)
    rng = MersenneTwister(seed)
    nk = prod(mesh)
    ks = kmesh.constructmeshkpts(mesh)
    S_R = Dict([0, 0, 0] => sparse(Matrix{ComplexF64}(I, nb, nb)))
    pos = zeros(3, nb)
    for m in 1:nb
        pos[1, m] = 0.13 * m
        pos[2, m] = 0.07 * m
        pos[3, m] = 0.05 * m
    end
    A0 = randn(rng, ComplexF64, nb, nb); A0 = A0 - A0'
    Ax = 0.20 * (randn(rng, ComplexF64, nb, nb)); Ax = Ax - Ax'
    Ay = 0.18 * (randn(rng, ComplexF64, nb, nb)); Ay = Ay - Ay'
    Az = 0.15 * (randn(rng, ComplexF64, nb, nb)); Az = Az - Az'
    C = [exp(A0 + sin(2π * ks[1, k]) * Ax + sin(2π * ks[2, k]) * Ay + sin(2π * ks[3, k]) * Az) for k in 1:nk]
    K = kmesh.get_kpoints(mesh, B, C, S_R, pos)
    energies = [sort(-5.0 .+ 1.4 .* collect(1:nb) .+ 0.3 .* cos(2π * ks[1, k]) .+ 0.2 .* sin(2π * ks[2, k]) .+ 0.15 .* randn(rng, nb)) for k in 1:nk]
    lat = 2π * inv(B)'
    return (; rng, mesh, B, lat, ks, K, energies, nb, nw, nk)
end

results = Dict{String, Any}()

@testset "X2 Tail Objective: WS DFT parity and FD gradient checks" begin
    # Oblique 3D lattice with mixed even/odd mesh dimensions
    mesh = [4, 4, 3]
    B = [1.4 0.25 0.10; 0.0 1.35 0.15; 0.0 0.0 1.25]
    sys = build_synthetic_system(mesh, B, 9, 5; seed=20261211)
    ws_tail = build_tail_workspace(sys.energies, sys.lat, sys.mesh, sys.ks, sys.nb, sys.nw)
    ws_spread = build_spread_workspace(sys.K, sys.nb, sys.nw)

    # Non-contiguous frozen bands with variable nf (including nf == nw at k=1 -> nr=0) and nontrivial outer_ids
    frozen_ids = Vector{Vector{Int}}(undef, sys.nk)
    outer_ids = Vector{Vector{Int}}(undef, sys.nk)
    for k in 1:sys.nk
        if k == 1
            frozen_ids[k] = [1, 2, 3, 5, 6]   # nf == nw == 5 (nr = 0)
            outer_ids[k] = [1, 2, 3, 4, 5, 6, 7, 8]
        elseif iseven(k)
            frozen_ids[k] = [1, 2, 5]         # non-contiguous frozen (band 3, 4 unfrozen inside)
            outer_ids[k] = [1, 2, 3, 4, 5, 6, 7, 8]
        else
            frozen_ids[k] = [1, 3]
            outer_ids[k] = [1, 2, 3, 4, 5, 6, 7, 9]
        end
    end

    # Build valid U_init respecting frozen_ids and outer_ids
    U_init = Matrix{ComplexF64}[]
    for k in 1:sys.nk
        frz = frozen_ids[k]
        unfrz = setdiff(outer_ids[k], frz)
        nr = sys.nw - length(frz)
        Qk = nr > 0 ? Matrix{ComplexF64}(svd(randn(sys.rng, ComplexF64, length(unfrz), nr)).U[:, 1:nr]) : zeros(ComplexF64, length(unfrz), 0)
        V = subspace_opt.build_V(sys.nb, sys.nw, frz, unfrz, Qk)
        fw = svd(randn(sys.rng, ComplexF64, sys.nw, sys.nw))
        push!(U_init, V * (fw.U * fw.Vt))
    end

    U_buf = Array{ComplexF64, 3}(undef, sys.nb, sys.nw, sys.nk)
    GU_buf = Array{ComplexF64, 3}(undef, sys.nb, sys.nw, sys.nk)
    for k in 1:sys.nk; U_buf[:, :, k] .= U_init[k]; end

    # 1. Exact parity between fast 3D DFT and direct WS sum
    val_fast = tail_and_grad!(ws_tail, 1.0, GU_buf, U_buf)
    val_direct = tail_value_direct(ws_tail, U_buf)
    dft_rel_err = abs(val_fast - val_direct) / max(abs(val_direct), eps())
    results["dft_vs_direct"] = Dict(
        "val_fast" => val_fast, "val_direct" => val_direct, "rel_err" => dft_rel_err,
        "R_max" => ws_tail.R_max, "R_c" => ws_tail.R_c,
        "n_ws_R" => size(ws_tail.R_ws, 2), "n_tail_R" => ws_tail.n_tail_R,
    )
    @test dft_rel_err < 1e-13

    # 2. Direct Euclidean gradient check dL_tail/dU(k) (optimal central-FD step h = 1e-5 ~ eps^(1/3))
    h_fd = 1e-5
    u_errs = Float64[]
    for trial in 1:5
        D = randn(sys.rng, ComplexF64, sys.nb, sys.nw, sys.nk)
        D ./= norm(D)
        fp = tail_and_grad!(ws_tail, 1.0, nothing, U_buf .+ h_fd .* D)
        fm = tail_and_grad!(ws_tail, 1.0, nothing, U_buf .- h_fd .* D)
        fd = (fp - fm) / (2 * h_fd)
        ana = real(dot(GU_buf, D))
        rel = abs(fd - ana) / max(abs(fd), abs(ana), 1e-12)
        push!(u_errs, rel)
        @test rel < 1e-6
    end
    results["direct_U_grad"] = Dict("max_rel_err" => maximum(u_errs), "all_rel_errs" => u_errs)

    # 3. FrozenJointManifold (Gr x U) tangent gradient check for pure L_tail and L_tail + lambda*Omega
    unfrz_ids, Q0, W0, perr = decompose_frozen_outer(U_init, frozen_ids; outer_ids=outer_ids)
    @test perr < 1e-12
    nu = length.(unfrz_ids); nr = [size(q, 2) for q in Q0]
    M_fj = subspace_opt.FrozenJointManifold(nu, nr, sys.nw; use_grassmann=true)
    x_fj = subspace_opt.pack_state(M_fj, Q0, W0)
    U_u_buf = [Matrix{ComplexF64}(undef, nu[k], sys.nw) for k in 1:sys.nk]
    GU_u_buf = [Matrix{ComplexF64}(undef, nu[k], sys.nw) for k in 1:sys.nk]

    fj_res = Dict{String, Any}()
    for (label, wt, wo) in [("tail_only", 1.0, 0.0), ("comb_0.1", 1.0, 0.1), ("comb_1.0", 1.0, 1.0), ("comb_10.0", 1.0, 10.0), ("omega_only", 0.0, 1.0)]
        g_ana = similar(x_fj)
        f0 = tail_joint_fg!(1.0, g_ana, x_fj, M_fj, ws_tail, ws_spread, U_buf, GU_buf, U_u_buf, GU_u_buf,
                            frozen_ids, unfrz_ids, wt, wo, "log")
        g_tan = copy(g_ana)
        Optim.project_tangent!(M_fj, g_tan, x_fj)
        errs = Float64[]
        for trial in 1:5
            d = randn(sys.rng, ComplexF64, length(x_fj))
            Optim.project_tangent!(M_fj, d, x_fj)
            d ./= norm(d)
            xp = copy(x_fj) .+ h_fd .* d; Optim.retract!(M_fj, xp)
            xm = copy(x_fj) .- h_fd .* d; Optim.retract!(M_fj, xm)
            fp = tail_joint_fg!(1.0, nothing, xp, M_fj, ws_tail, ws_spread, U_buf, GU_buf, U_u_buf, GU_u_buf,
                                frozen_ids, unfrz_ids, wt, wo, "log")
            fm = tail_joint_fg!(1.0, nothing, xm, M_fj, ws_tail, ws_spread, U_buf, GU_buf, U_u_buf, GU_u_buf,
                                frozen_ids, unfrz_ids, wt, wo, "log")
            fd = (fp - fm) / (2 * h_fd)
            ana = real(dot(g_tan, d))
            rel = abs(fd - ana) / max(abs(fd), abs(ana), 1e-12)
            push!(errs, rel)
            @test rel < 1e-6
        end
        fj_res[label] = Dict("f0" => f0, "max_rel_err" => maximum(errs), "all_rel_errs" => errs)
    end
    results["frozen_joint_manifold"] = fj_res

    # 4. SplitJointManifold (Gr_v x Gr_c x U) tangent gradient check
    frz_split = [[4, 5] for _ in 1:sys.nk]   # interior contiguous frozen bands -> v={1,2,3}, c={6,7,8,9}
    U_split = Matrix{ComplexF64}[]
    for k in 1:sys.nk
        vk = [1, 2, 3]; ck = [6, 7, 8, 9]
        Qv = Matrix{ComplexF64}(svd(randn(sys.rng, ComplexF64, 3, 1)).U[:, 1:1])
        Qc = Matrix{ComplexF64}(svd(randn(sys.rng, ComplexF64, 4, 2)).U[:, 1:2])
        V = zeros(ComplexF64, sys.nb, sys.nw)
        V[4, 1] = 1.0; V[5, 2] = 1.0
        V[vk, 3:3] .= Qv
        V[ck, 4:5] .= Qc
        fw = svd(randn(sys.rng, ComplexF64, sys.nw, sys.nw))
        push!(U_split, V * (fw.U * fw.Vt))
    end
    decomp = try_decompose_split_outer(U_split, frz_split, sys.energies)
    @test decomp !== nothing
    v_ids, c_ids, nrv, nrc, Qv0, Qc0, W0s, perr_s = decomp
    @test perr_s < 1e-12
    M_sp = subspace_opt.SplitJointManifold(length.(v_ids), nrv, length.(c_ids), nrc, sys.nw)
    x_sp = zeros(ComplexF64, M_sp.total_len)
    for k in 1:sys.nk
        subspace_opt._view_Qv(M_sp, x_sp, k) .= Qv0[k]
        subspace_opt._view_Qc(M_sp, x_sp, k) .= Qc0[k]
        subspace_opt._view_Ws(M_sp, x_sp, k) .= W0s[k]
    end

    sp_res = Dict{String, Any}()
    for (label, wt, wo) in [("tail_only", 1.0, 0.0), ("comb_1.0", 1.0, 1.0)]
        g_ana = similar(x_sp)
        f0 = tail_split_fg!(1.0, g_ana, x_sp, M_sp, ws_tail, ws_spread, U_buf, GU_buf,
                            frz_split, v_ids, c_ids, wt, wo, "log")
        g_tan = copy(g_ana)
        Optim.project_tangent!(M_sp, g_tan, x_sp)
        errs = Float64[]
        for trial in 1:5
            d = randn(sys.rng, ComplexF64, length(x_sp))
            Optim.project_tangent!(M_sp, d, x_sp)
            d ./= norm(d)
            xp = copy(x_sp) .+ h_fd .* d; Optim.retract!(M_sp, xp)
            xm = copy(x_sp) .- h_fd .* d; Optim.retract!(M_sp, xm)
            fp = tail_split_fg!(1.0, nothing, xp, M_sp, ws_tail, ws_spread, U_buf, GU_buf,
                                frz_split, v_ids, c_ids, wt, wo, "log")
            fm = tail_split_fg!(1.0, nothing, xm, M_sp, ws_tail, ws_spread, U_buf, GU_buf,
                                frz_split, v_ids, c_ids, wt, wo, "log")
            fd = (fp - fm) / (2 * h_fd)
            ana = real(dot(g_tan, d))
            rel = abs(fd - ana) / max(abs(fd), abs(ana), 1e-12)
            push!(errs, rel)
            @test rel < 1e-6
        end
        sp_res[label] = Dict("f0" => f0, "max_rel_err" => maximum(errs), "all_rel_errs" => errs)
    end
    results["split_joint_manifold"] = sp_res

    # 5. Short optimization smoke test on both manifolds
    U_opt_fj, aud_fj = optimize_tail_joint_manifold(
        sys.K, U_init, sys.energies, sys.lat, sys.mesh, sys.ks, frozen_ids;
        outer_ids=outer_ids, w_tail=1.0, w_omega=1.0, iters=30, optimizer="lbfgs")
    @test aud_fj["final_objective"] < aud_fj["initial_objective"]
    @test aud_fj["orthonormality_error"] < 1e-12
    @test aud_fj["frozen_projector_error"] < 1e-12
    @test aud_fj["manifold"] == "grassmann_x_unitary"

    U_opt_sp, aud_sp = optimize_tail_joint_manifold(
        sys.K, U_split, sys.energies, sys.lat, sys.mesh, sys.ks, frz_split;
        w_tail=1.0, w_omega=0.0, iters=30, optimizer="lbfgs")
    @test aud_sp["final_objective"] < aud_sp["initial_objective"]
    @test aud_sp["orthonormality_error"] < 1e-12
    @test aud_sp["frozen_projector_error"] < 1e-12
    @test aud_sp["manifold"] == "split_grassmann_v_x_c_x_unitary"

    results["smoke_opt"] = Dict(
        "frozen_joint" => Dict("init_obj" => aud_fj["initial_objective"], "final_obj" => aud_fj["final_objective"],
                               "orth_err" => aud_fj["orthonormality_error"], "frz_err" => aud_fj["frozen_projector_error"]),
        "split_joint" => Dict("init_obj" => aud_sp["initial_objective"], "final_obj" => aud_sp["final_objective"],
                              "orth_err" => aud_sp["orthonormality_error"], "frz_err" => aud_sp["frozen_projector_error"]),
    )
end

println("TAIL_GRAD_CHECK_JSON=" * JSON.json(results))
if length(ARGS) >= 1
    mkpath(dirname(ARGS[1]))
    open(io -> JSON.print(io, results, 2), ARGS[1], "w")
end
