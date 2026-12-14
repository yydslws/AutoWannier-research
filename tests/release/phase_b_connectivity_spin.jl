using Test, LinearAlgebra, SparseArrays, Random

const ROOT = dirname(dirname(@__DIR__))
include(joinpath(ROOT, "kmesh.jl"))
include(joinpath(ROOT, "spread_functional.jl"))
include(joinpath(ROOT, "subspace_opt.jl"))
using .kmesh, .spread_functional, .subspace_opt

@testset "Phase B: Band connectivity, k-selective smooth freezing & Omega-scaled joint_fg!" begin
    # Construct a 4-kpoint ring with 6 bands:
    # - Bands 2, 3: deeply isolated flat core bands (E ~ 0.0 +/- 0.01 eV, identity overlap across k)
    # - Band 1: lower boundary band that pinches at k=3 against exterior band 0->shifted (band 5/6)
    # - Let target_ids = [2, 3, 4] at every k; at k=3 band 4 pinches to exterior band 5 (gap = 2 meV, overlap mixing 0.5)
    nk = 4; nb = 6; nw = 4
    bvec = [0.5, 0.0, 0.0]
    energies = [
        [-1.0, -0.01, 0.01, 0.20, 0.45, 0.90],
        [-1.0, -0.01, 0.01, 0.22, 0.40, 0.90],
        [-1.0, -0.01, 0.01, 0.300, 0.302, 0.90], # k=3: band 4 pinches against exterior band 5 (2 meV gap!)
        [-1.0, -0.01, 0.01, 0.22, 0.40, 0.90],
    ]
    K = KPoints(undef, nk)
    for k in 1:nk
        kp = mod1(k + 1, nk); km = mod1(k - 1, nk)
        Mp = Matrix{ComplexF64}(I, nb, nb)
        Mm = Matrix{ComplexF64}(I, nb, nb)
        if k == 3
            # Strong overlap mixing between boundary band 4 and exterior band 5!
            c = cos(0.7); s = sin(0.7)
            Mp[4:5, 4:5] = [c -s; s c]
            Mm[4:5, 4:5] = [c  s; -s c]
        end
        K[k] = kmesh.KPoint(k, 2, [
            kmesh.Neighbor(kp,  bvec, 1.0, Mp),
            kmesh.Neighbor(km, -bvec, 1.0, Mm),
        ])
    end
    target_ids = [[2, 3, 4] for _ in 1:nk]
    frozen_ids = deepcopy(target_ids)

    aud = band_connectivity_pinch_audit(K, energies, frozen_ids; gap_pinch_eV=0.015, leak_thr=0.08)
    @test aud["has_pinch"] == true
    @test 4 in aud["pinched_per_k"][3]
    @test !(2 in aud["pinched_per_k"][3]) && !(3 in aud["pinched_per_k"][3])

    new_frz, sf_aud = select_k_selective_frozen_ids(K, energies, frozen_ids, target_ids;
                                                    gap_pinch_eV=0.015, leak_thr=0.08, protect_core_gap_eV=0.050)
    @test sf_aud["modified"] == true
    # Core flat bands 2 and 3 MUST remain strictly frozen at ALL k-points!
    for k in 1:nk
        @test 2 in new_frz[k]
        @test 3 in new_frz[k]
    end
    # Pinching boundary band 4 unfrozen locally at k=3, while target_ids is UNCHANGED!
    @test !(4 in new_frz[3])
    @test target_ids == [[2, 3, 4] for _ in 1:nk]

    # Test zero-alloc multithreaded joint_fg! finite-difference gradient with Omega-scaled scale_lam!
    rng = MersenneTwister(123)
    U_init = [begin
        M = zeros(ComplexF64, nb, nw)
        for (j, b) in enumerate(new_frz[k])
            M[b, j] = 1.0
        end
        unfrz = setdiff(1:nb, new_frz[k])
        nrk = nw - length(new_frz[k])
        if nrk > 0
            A = randn(rng, ComplexF64, length(unfrz), nrk)
            Q = Matrix(qr(A).Q)
            M[unfrz, length(new_frz[k])+1:nw] = Q
        end
        M
    end for k in 1:nk]

    unfrozen_ids, Q0, W0_g = decompose_frozen(U_init, new_frz)
    ut_local = [Int[findfirst(==(t), unfrozen_ids[k]) for t in target_ids[k] if t in unfrozen_ids[k]] for k in 1:nk]
    nu = length.(unfrozen_ids); nr = [size(q, 2) for q in Q0]
    M_man = subspace_opt.FrozenJointManifold(nu, nr, nw; use_grassmann=true)
    ws = build_spread_workspace(K, nb, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    x = subspace_opt.pack_state(M_man, Q0, W0_g)
    G = similar(x)
    W0 = sum(nb_j.weight for nb_j in K[1].neighbors)
    scale_lam = 17.5 * (W0 / nk)
    f0 = subspace_opt.joint_fg!(1.0, G, x, M_man, ws, U_buf, GU_buf, new_frz, unfrozen_ids, ut_local, Q0,
                                W0, 5.0, 0.3, "log"; scale_lam=scale_lam)
    dx = randn(rng, ComplexF64, length(x)); dx ./= norm(dx)
    eps_fd = 1e-6
    fp = subspace_opt.joint_fg!(1.0, nothing, x .+ eps_fd .* dx, M_man, ws, U_buf, GU_buf, new_frz, unfrozen_ids, ut_local, Q0,
                                W0, 5.0, 0.3, "log"; scale_lam=scale_lam)
    fm = subspace_opt.joint_fg!(1.0, nothing, x .- eps_fd .* dx, M_man, ws, U_buf, GU_buf, new_frz, unfrozen_ids, ut_local, Q0,
                                W0, 5.0, 0.3, "log"; scale_lam=scale_lam)
    fd_dir = (fp - fm) / (2 * eps_fd)
    ana_dir = real(dot(G, dx))
    @test abs(fd_dir - ana_dir) / max(abs(ana_dir), 1.0) < 1e-6
end
