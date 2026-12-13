"""Unit tests for Directions A (sparse DeepH reduction), B (DeepH-UMM calibration/decomposition),
and C (configuration-continuous gauge + exact covariant parameter derivatives with Pulay terms).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from aw_next.adapters.deeph import DeepHAdapter
from aw_next.continuous_gauge import (
    build_continuous_gauge_trajectory,
    compute_covariant_parameter_derivative,
    construct_smooth_subspace_and_gauge,
    lowdin_sqrt,
    spin_geodesic_matrix,
    spin_rotate_frame,
)
from aw_next.deeph_umm import (
    align_model_energy_zero,
    audit_deeph_prediction_vs_dft,
    decompose_umm_wannier_errors,
    recompute_fermi_energy_from_occupation,
)
from aw_next.interpolation import WannierInterpolator
from aw_next.ir import TightBindingIR
from aw_next.model import WannierModel
from aw_next.reduction import bloch_sparse, reduce_deeph_hamiltonian, sparse_s_orthonormalize


def _make_nonorthogonal_2d_ir(
    lam: float = 0.0,
    *,
    spinful: bool = False,
    energy_shift: float = 0.0,
    noise_eV: float = 0.0,
    seed: int = 7,
) -> TightBindingIR:
    """Create a genuinely non-orthogonal 2D sparse TightBindingIR (S != I) depending smoothly on lambda.

    Has 6 spatial AOs (or 12 spinful AOs) across 2 atoms with an isolated 2-band (or 4-band spinful)
    valence manifold separated from higher bands, so exact reduction and continuous-gauge derivatives
    can be tested against analytic identities.
    """
    a = 3.2 * (1.0 + 0.15 * lam)
    lat = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, 15.0]], dtype=np.float64)
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T

    n_spatial = 6
    n_ao = 2 * n_spatial if spinful else n_spatial
    counts = [6, 6] if spinful else [3, 3]
    site_pos = np.array([[0.0, 0.5 * a], [0.0, 0.5 * a], [0.0, 0.1 * lam]], dtype=np.float64)
    orb_pos = np.zeros((3, n_ao), dtype=np.float64)
    off = 0
    for i_at, c in enumerate(counts):
        orb_pos[:, off : off + c] = site_pos[:, i_at : i_at + 1]
        off += c

    # Spatial on-site and NN overlap & Hamiltonian matrices (strictly positive-definite S)
    s0_sp = np.eye(n_spatial, dtype=np.complex128)
    # Non-trivial inter-atom overlap depending smoothly on lambda
    ov_val = 0.14 * (1.0 - 0.6 * lam)
    for i in range(3):
        s0_sp[i, 3 + i] = ov_val
        s0_sp[3 + i, i] = ov_val
    s0_sp[0, 4] = 0.05 * (1.0 + 0.4 * lam)
    s0_sp[4, 0] = 0.05 * (1.0 + 0.4 * lam)

    sx_sp = np.zeros((n_spatial, n_spatial), dtype=np.complex128)
    sx_sp[0, 3] = 0.06 * (1.0 - 0.5 * lam)
    sx_sp[1, 4] = 0.04 * (1.0 - 0.5 * lam)
    sx_sp[2, 5] = 0.03 * (1.0 - 0.5 * lam)

    sy_sp = np.zeros((n_spatial, n_spatial), dtype=np.complex128)
    sy_sp[0, 3] = 0.05 * (1.0 - 0.5 * lam)
    sy_sp[1, 4] = 0.04 * (1.0 - 0.5 * lam)
    sy_sp[2, 5] = 0.03 * (1.0 - 0.5 * lam)

    # Spatial Hamiltonian: well-separated lower 2 bands around -2 eV, upper 4 bands around +2..+4 eV
    diag_e = np.array([-2.2 + 1.1 * lam, 2.1 - 0.7 * lam, 3.6 + 0.5 * lam,
                       -1.7 - 0.8 * lam, 2.5 + 0.6 * lam, 4.1 - 0.4 * lam], dtype=np.float64)
    h0_sp = np.diag(diag_e.astype(np.complex128))
    h0_sp[0, 3] = -0.45 * (1.0 - 0.8 * lam)
    h0_sp[3, 0] = h0_sp[0, 3]
    h0_sp[0, 4] = 0.22 * (1.0 + 0.5 * lam)
    h0_sp[4, 0] = h0_sp[0, 4]
    h0_sp[1, 3] = 0.18 * (1.0 - 0.3 * lam)
    h0_sp[3, 1] = h0_sp[1, 3]
    h0_sp[1, 4] = -0.35 * (1.0 + 0.2 * lam)
    h0_sp[4, 1] = h0_sp[1, 4]

    hx_sp = np.zeros((n_spatial, n_spatial), dtype=np.complex128)
    hx_sp[0, 3] = -0.28 * (1.0 - 0.7 * lam)
    hx_sp[0, 0] = -0.14 * (1.0 - 0.4 * lam)
    hx_sp[3, 3] = -0.11 * (1.0 + 0.3 * lam)
    hx_sp[1, 4] = -0.20
    hx_sp[2, 5] = -0.15

    hy_sp = np.zeros((n_spatial, n_spatial), dtype=np.complex128)
    hy_sp[0, 3] = -0.25 * (1.0 - 0.7 * lam)
    hy_sp[0, 0] = -0.12 * (1.0 + 0.3 * lam)
    hy_sp[3, 3] = -0.13 * (1.0 - 0.4 * lam)
    hy_sp[1, 4] = -0.18
    hy_sp[2, 5] = -0.14

    def _lift(M_sp: np.ndarray, *, soc_strength: float = 0.0) -> np.ndarray:
        if not spinful:
            return M_sp
        # DeepH per-atom [up, dn] ordering: atom0(0..2 up, 3..5 dn), atom1(6..8 up, 9..11 dn)
        M = np.zeros((12, 12), dtype=np.complex128)
        idx_u = [0, 1, 2, 6, 7, 8]
        idx_d = [3, 4, 5, 9, 10, 11]
        M[np.ix_(idx_u, idx_u)] = M_sp
        M[np.ix_(idx_d, idx_d)] = M_sp
        if soc_strength != 0.0:
            # Simple Hermitian Zeeman + Rashba-like spin mixing on low-energy subspace
            M[0, 0] += soc_strength
            M[3, 3] -= soc_strength
            M[6, 6] += 0.7 * soc_strength
            M[9, 9] -= 0.7 * soc_strength
            M[0, 9] += 0.15j * soc_strength
            M[9, 0] -= 0.15j * soc_strength
        return M

    S_R: dict[tuple[int, int, int], sp.csc_matrix] = {
        (0, 0, 0): sp.csc_matrix(_lift(s0_sp)),
        (1, 0, 0): sp.csc_matrix(_lift(sx_sp)),
        (-1, 0, 0): sp.csc_matrix(_lift(sx_sp).conj().T),
        (0, 1, 0): sp.csc_matrix(_lift(sy_sp)),
        (0, -1, 0): sp.csc_matrix(_lift(sy_sp).conj().T),
    }
    H_R: dict[tuple[int, int, int], sp.csc_matrix] = {
        (0, 0, 0): sp.csc_matrix(_lift(h0_sp, soc_strength=0.18 if spinful else 0.0)),
        (1, 0, 0): sp.csc_matrix(_lift(hx_sp)),
        (-1, 0, 0): sp.csc_matrix(_lift(hx_sp).conj().T),
        (0, 1, 0): sp.csc_matrix(_lift(hy_sp)),
        (0, -1, 0): sp.csc_matrix(_lift(hy_sp).conj().T),
    }

    if noise_eV > 0.0:
        rng = np.random.default_rng(seed)
        d0 = rng.normal(0.0, noise_eV, size=(n_ao, n_ao))
        d0 = 0.5 * (d0 + d0.T)
        H_R[(0, 0, 0)] = (H_R[(0, 0, 0)] + sp.csc_matrix(d0)).tocsc()
        dx = rng.normal(0.0, 0.3 * noise_eV, size=(n_ao, n_ao))
        H_R[(1, 0, 0)] = (H_R[(1, 0, 0)] + sp.csc_matrix(dx)).tocsc()
        H_R[(-1, 0, 0)] = (H_R[(-1, 0, 0)] + sp.csc_matrix(dx.T)).tocsc()

    if energy_shift != 0.0:
        for R in list(H_R.keys()):
            H_R[R] = (H_R[R] + energy_shift * S_R[R]).tocsc()

    return TightBindingIR(
        n_ao=n_ao,
        counts=counts,
        lattice=lat,
        rlat=rlat,
        orbital_positions=orb_pos,
        site_positions=site_pos,
        H_R=H_R,
        S_R=S_R,
        spinful=spinful,
        fermi_energy_eV=0.0 + energy_shift,
        source_format="synthetic_nonorthogonal_test",
    )


# ---------------------------------------------------------------------------
# Direction A tests: DeepH-native sparse S-metric low-energy reduction
# ---------------------------------------------------------------------------


def test_direction_a_sparse_reduction_nonorthogonal_spinless_and_spinful():
    ir = _make_nonorthogonal_2d_ir(lam=0.0, spinful=False)
    res = reduce_deeph_hamiltonian(
        ir,
        num_wann=2,
        kmesh=(4, 4, 1),
        target_window_eV=(-4.0, 0.0),
        num_band=6,
        optimize_mode="joint_manifold",
        opt_iters=60,
        validate_offgrid=True,
        n_offgrid_k=6,
    )
    assert res.audit["max_s_orthonormality_err"] < 1e-12
    assert res.audit["max_h_projection_consistency_eV"] < 1e-10
    assert res.audit["max_subspace_projector_leakage"] < 1e-10
    assert res.audit["offgrid_band_rms_meV"] is not None
    assert res.audit["offgrid_band_rms_meV"] < 5.0
    assert res.audit["dim_compression_ratio"] == pytest.approx(3.0)
    assert res.model.centres_cart is not None and res.model.centres_cart.shape == (3, 2)

    # Also test sparse S-metric reference projection path
    S_ref_k = [bloch_sparse(ir.S_R, kf, hermitian=True) for kf in res.k_fracs]
    res_ref = reduce_deeph_hamiltonian(
        ir,
        num_wann=2,
        kmesh=(4, 4, 1),
        target_window_eV=(-4.0, 0.0),
        num_band=6,
        optimize_mode="none",
        reference_W_k=res.W_k,
        reference_S_k=S_ref_k,
        validate_offgrid=True,
        n_offgrid_k=4,
    )
    assert res_ref.audit["init_method"] == "sparse_s_reference"
    assert res_ref.audit["max_s_orthonormality_err"] < 1e-12
    assert res_ref.audit["offgrid_band_rms_meV"] < 5.0

    # Spinful reduction must project Sx, Sy, Sz cleanly with exact shape (nr, 3, nw, nw)
    ir_soc = _make_nonorthogonal_2d_ir(lam=0.0, spinful=True)
    res_soc = reduce_deeph_hamiltonian(
        ir_soc,
        num_wann=4,
        kmesh=(4, 4, 1),
        target_window_eV=(-4.0, 0.0),
        num_band=12,
        optimize_mode="joint_manifold",
        opt_iters=50,
        validate_offgrid=True,
        n_offgrid_k=4,
    )
    assert res_soc.model.spin_R is not None
    assert res_soc.model.spin_R.shape == (len(res_soc.model.R), 3, 4, 4)
    assert res_soc.model.spin_operator_mode == "exact_ao_projected"
    assert res_soc.audit["offgrid_band_rms_meV"] < 5.0

    # Verify projected Sz expectation values at Gamma match direct AO Sz
    interp = WannierInterpolator(res_soc.model)
    k0 = np.array([[0.0, 0.0, 0.0]])
    e_w, v_w = interp.solve_k(k0, return_vectors=True)
    s_w = interp.bloch_spin(k0)[0]  # (3, 4, 4)
    sz_w = np.sort(np.real(np.diag(v_w[0].conj().T @ s_w[2] @ v_w[0])))
    # Exact Sz eigenvalues for 2 up + 2 down states should sum near 0 and have magnitude ~0.5
    assert abs(float(np.sum(sz_w))) < 1e-3
    assert np.max(np.abs(sz_w)) <= 0.5 + 1e-6


def test_direction_a_real_mote2_fixture():
    mote2_dir = Path(__file__).resolve().parents[2] / "tests" / "MoTe2" / "preprocessed"
    if not mote2_dir.is_dir():
        pytest.skip("Local MoTe2 fixture absent")
    ir = DeepHAdapter.load(mote2_dir)
    res = reduce_deeph_hamiltonian(
        ir,
        num_wann=11,
        kmesh=(6, 6, 1),
        target_halfwidth_eV=1.5,
        num_band=52,
        optimize_mode="joint_manifold",
        opt_iters=120,
        validate_offgrid=True,
        n_offgrid_k=8,
    )
    assert res.audit["max_s_orthonormality_err"] < 1e-12
    assert res.audit["max_h_projection_consistency_eV"] < 1e-10
    assert res.audit["max_subspace_projector_leakage"] < 1e-12
    assert res.audit["semicore_excluded_bands"] == 14
    assert res.audit["used_isolated_manifold"] is True
    assert res.audit["dim_compression_ratio"] > 4.5
    assert res.audit["offgrid_band_rms_meV"] is not None
    assert res.audit["offgrid_band_rms_meV"] < 20.0


# ---------------------------------------------------------------------------
# Direction C tests: Continuous gauge + exact covariant parameter derivative
# ---------------------------------------------------------------------------


def test_direction_c_covariant_derivative_gauge_covariance_hf_and_pulay():
    """Verify exact gauge covariance, Hellmann-Feynman theorem, and Pulay term on a
    strongly non-orthogonal lambda-dependent Hamiltonian H(lambda), S(lambda).
    """
    h = 1e-5
    k_pt = np.array([0.17, 0.29, 0.0])

    ir_m = _make_nonorthogonal_2d_ir(lam=-h)
    ir_0 = _make_nonorthogonal_2d_ir(lam=0.0)
    ir_p = _make_nonorthogonal_2d_ir(lam=+h)

    Hm = bloch_sparse(ir_m.H_R, k_pt, hermitian=True)
    H0 = bloch_sparse(ir_0.H_R, k_pt, hermitian=True)
    Hp = bloch_sparse(ir_p.H_R, k_pt, hermitian=True)
    Sm = bloch_sparse(ir_m.S_R, k_pt, hermitian=True)
    S0 = bloch_sparse(ir_0.S_R, k_pt, hermitian=True)
    Sp = bloch_sparse(ir_p.S_R, k_pt, hermitian=True)

    # Exact 2-band isolated valence manifold C(lambda), aligned smoothly to lambda=0
    e0, c0 = la.eigh(H0.toarray(), S0.toarray())
    em, cm = la.eigh(Hm.toarray(), Sm.toarray())
    ep, cp = la.eigh(Hp.toarray(), Sp.toarray())

    W0 = c0[:, :2]
    # Parallel-transport alignment for Wm, Wp so they span the exact isolated manifold smoothly
    _, Wm_list, _ = construct_smooth_subspace_and_gauge([em], [cm], [Sm], [W0], mode="ref_direct", metric="sparse_s", S_ref_k=[S0])
    _, Wp_list, _ = construct_smooth_subspace_and_gauge([ep], [cp], [Sp], [W0], mode="ref_direct", metric="sparse_s", S_ref_k=[S0])
    # Exact isolated subspace via lowest 2 eigenvectors aligned to W0
    Um_al, _, Vhm = la.svd(cm[:, :2].conj().T @ (0.5 * (Sm @ W0 + S0 @ W0)), full_matrices=False)
    Up_al, _, Vhp = la.svd(cp[:, :2].conj().T @ (0.5 * (Sp @ W0 + S0 @ W0)), full_matrices=False)
    Wm = cm[:, :2] @ (Um_al @ Vhm)
    Wp = cp[:, :2] @ (Up_al @ Vhp)

    res_smooth = compute_covariant_parameter_derivative(
        [Hm], [H0], [Hp], [Sm], [S0], [Sp], [Wm], [W0], [Wp], delta_lambda=h
    )

    # 1. Anti-Hermiticity, orthonormality derivative, AO-vs-covariant Pulay identity, and Hellmann-Feynman
    assert res_smooth.audit["max_anti_hermiticity_err"] < 1e-13
    assert res_smooth.audit["max_orthonormality_deriv_residual"] < 1e-7
    assert res_smooth.audit["max_ao_vs_cov_subspace_diff"] < 1e-6
    assert res_smooth.audit["max_hellmann_feynman_err"] < 1e-6
    # Verify Pulay term is genuinely non-trivial (S actually varies with lambda)
    assert float(np.max(np.abs(res_smooth.pulay_term))) > 0.05

    # 2. Apply a strong lambda-dependent unitary gauge rotation G(lambda) = exp(i * lambda * K)
    rng = np.random.default_rng(1234)
    A_rand = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K_gen = 5.0 * 0.5 * (A_rand + A_rand.conj().T)  # strong gauge drift rate (raw violation >> 1 eV)
    G0 = la.expm(1j * 0.7 * K_gen)  # nontrivial rotation even at lambda=0
    Gm = G0 @ la.expm(-1j * h * K_gen)
    Gp = G0 @ la.expm(+1j * h * K_gen)

    res_rot = compute_covariant_parameter_derivative(
        [Hm], [H0], [Hp], [Sm], [S0], [Sp], [Wm @ Gm], [W0 @ G0], [Wp @ Gp], delta_lambda=h
    )

    # Raw dH_W/dlambda MUST FAIL covariance due to the [H_W, A_lambda] gauge drift!
    raw_cov_violation = float(np.max(np.abs(res_rot.dH_W_raw[0] - G0.conj().T @ res_smooth.dH_W_raw[0] @ G0)))
    assert raw_cov_violation > 0.5

    # Exact covariant derivative g_cov MUST satisfy g_cov' == G0^dagger g_cov G0 to O(h^2)!
    cov_err = float(np.max(np.abs(res_rot.g_cov[0] - G0.conj().T @ res_smooth.g_cov[0] @ G0)))
    assert cov_err < 1e-7
    assert res_rot.audit["max_hellmann_feynman_err"] < 1e-6
    # Off-diagonal Bloch coupling magnitude |g_01^cov| is strictly gauge-invariant!
    assert abs(abs(res_rot.g_cov_bloch[0, 0, 1]) - abs(res_smooth.g_cov_bloch[0, 0, 1])) < 1e-7


def test_direction_c_continuous_trajectory_sparse_s_vs_lowdin_and_holonomy():
    # Closed-loop + linear parameter path to test smoothness and zero holonomy
    params_lin = [-0.04, -0.02, 0.0, 0.02, 0.04]
    irs_lin = [_make_nonorthogonal_2d_ir(lam=p) for p in params_lin]

    traj_s = build_continuous_gauge_trajectory(
        irs_lin,
        params_lin,
        num_wann=2,
        kmesh=(3, 3, 1),
        ref_index=2,
        target_window_eV=(-4.0, 0.0),
        metric="sparse_s",
        subspace_mode="ref_soft_weighted",
        compute_derivatives=True,
    )
    traj_l = build_continuous_gauge_trajectory(
        irs_lin,
        params_lin,
        num_wann=2,
        kmesh=(3, 3, 1),
        ref_index=2,
        target_window_eV=(-4.0, 0.0),
        metric="lowdin",
        subspace_mode="ref_soft_weighted",
        compute_derivatives=True,
    )
    assert traj_s.continuity["smoothness_rho"] < 0.25
    assert traj_l.continuity["smoothness_rho"] < 0.25
    # Interior covariant derivatives exist and satisfy tight Hellmann-Feynman check
    assert len(traj_s.derivatives) == 3
    for d in traj_s.derivatives:
        assert d["audit"]["max_hellmann_feynman_err"] < 1e-3
    # Deformation potential at lambda=0 matches closely between sparse_s and lowdin
    d_s0 = np.asarray(traj_s.derivatives[1]["dE_hf_per_band_gamma"])
    d_l0 = np.asarray(traj_l.derivatives[1]["dE_hf_per_band_gamma"])
    assert np.allclose(d_s0, d_l0, atol=1e-3)

    # Closed loop returning to exact start config -> holonomy must be ~0!
    loop_params = [0.0, 0.03, 0.0, -0.03, 0.0]
    irs_loop = [_make_nonorthogonal_2d_ir(lam=p) for p in loop_params]
    traj_loop = build_continuous_gauge_trajectory(
        irs_loop,
        loop_params,
        num_wann=2,
        kmesh=(3, 3, 1),
        ref_index=0,
        target_window_eV=(-4.0, 0.0),
        metric="sparse_s",
        compute_derivatives=False,
    )
    assert traj_loop.continuity["endpoint_diff_eV"] < 1e-10


def test_direction_c_spin_geodesic_and_frame_rotation():
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    for m0, m1 in [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),  # antipode
        ([1.0, 1.0, 1.0], [-1.0, 2.0, 0.5]),
    ]:
        v0 = np.asarray(m0) / np.linalg.norm(m0)
        v1 = np.asarray(m1) / np.linalg.norm(m1)
        D = spin_geodesic_matrix(v0, v1)
        assert np.allclose(D.conj().T @ D, np.eye(2), atol=1e-13)
        m0_sig = v0[0] * sx + v0[1] * sy + v0[2] * sz
        m1_sig = v1[0] * sx + v1[1] * sy + v1[2] * sz
        assert np.allclose(D @ m0_sig @ D.conj().T, m1_sig, atol=1e-13)

    W_fake = [np.eye(12, 4, dtype=np.complex128)]
    W_rot = spin_rotate_frame(W_fake, [3, 3], spin_geodesic_matrix([0, 0, 1], [1, 0, 0]))
    assert np.allclose(W_rot[0].conj().T @ W_rot[0], np.eye(4), atol=1e-13)


# ---------------------------------------------------------------------------
# Direction B tests: Real DeepH-UMM calibration & 4-channel error decomposition
# ---------------------------------------------------------------------------


def test_direction_b_umm_ef_recalibration_and_4channel_decomposition():
    ir_dft = _make_nonorthogonal_2d_ir(lam=0.0, energy_shift=0.0, noise_eV=0.0)
    # Simulate DeepH-UMM: +13.25 eV standardize_gauge energy-zero offset + 15 meV NN prediction noise
    ir_umm = _make_nonorthogonal_2d_ir(lam=0.0, energy_shift=13.25, noise_eV=0.015, seed=99)
    ir_umm.fermi_energy_eV = None

    # 1. Recompute E_F from electron occupation (4 electrons = 2 spinless occupied bands)
    ef_umm, ef_info = recompute_fermi_energy_from_occupation(ir_umm, occupation=4.0, kmesh=(4, 4, 1))
    ir_umm.fermi_energy_eV = ef_umm
    ef_dft, _ = recompute_fermi_energy_from_occupation(ir_dft, occupation=4.0, kmesh=(4, 4, 1))
    ir_dft.fermi_energy_eV = ef_dft
    assert abs((ef_umm - ef_dft) - 13.25) < 0.1
    assert ef_info["mesh_gap_eV"] > 2.0

    # 2. Audit UMM vs DFT: detects energy-zero shift and small aligned NN band RMS
    audit = audit_deeph_prediction_vs_dft(ir_umm, ir_dft, kmesh=(4, 4, 1), n_bands_around_ef=4)
    assert abs(audit["energy_zero_offset_eV"] - 13.25) < 0.1
    assert audit["umm_hermitian_residual_eV"] < 1e-12
    assert audit["umm_min_S_eigenvalue"] > 0.3
    assert audit["around_ef_bands"]["mean_shifted_rms_meV"] < 50.0

    # 3. Reduce both DFT and UMM to 2-band Wannier models & run 4-channel decomposition
    red_dft = reduce_deeph_hamiltonian(
        ir_dft, num_wann=2, kmesh=(4, 4, 1), target_window_eV=(ef_dft - 4.0, ef_dft), num_band=6, opt_iters=50, validate_offgrid=False
    )
    red_umm = reduce_deeph_hamiltonian(
        ir_umm, num_wann=2, kmesh=(4, 4, 1), target_window_eV=(ef_umm - 4.0, ef_umm), num_band=6, opt_iters=50, validate_offgrid=False
    )
    ao_dft = WannierModel.from_tight_binding_ir(ir_dft)
    ao_umm = WannierModel.from_tight_binding_ir(ir_umm)

    # Test align_model_energy_zero preserves exact eigenvalues shifted by Delta E
    shifted = align_model_energy_zero(ao_umm, ef_dft - ef_umm)
    e_raw = WannierInterpolator(ao_umm).solve_k(np.array([[0.1, 0.2, 0.0]]), return_vectors=False)[0]
    e_sh = WannierInterpolator(shifted).solve_k(np.array([[0.1, 0.2, 0.0]]), return_vectors=False)[0]
    assert np.allclose(e_sh - e_raw, ef_dft - ef_umm, atol=1e-11)

    decomp = decompose_umm_wannier_errors(
        ao_dft,
        ao_umm,
        red_dft.model,
        red_umm.model,
        properties=("bands", "dos"),
        kmesh=(4, 4, 1),
        window_rel_eV=(-4.0, 0.0),
    )
    s = decomp["summary_band_rms_meV"]
    assert s["reduction_on_dft"] < 5.0
    assert s["reduction_on_umm"] < 5.0
    assert s["nn_umm_vs_dft"] > 0.5  # genuine NN noise detected
    assert abs(s["umm_reduction_overhead_meV"]) < 5.0
