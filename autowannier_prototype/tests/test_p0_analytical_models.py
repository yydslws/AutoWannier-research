"""P0 Level 1 analytical model tests and gauge/symmetry/convergence/robustness suite."""
from __future__ import annotations

import math

import numpy as np
import pytest

from aw_next.analytical_models import (
    make_1d_chain,
    make_flat_band_toy,
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_nonorthogonal_toy,
    make_parabolic_anisotropic_model,
    make_qwz_2d,
    make_rashba_2d,
    make_ssh_chain,
)
from aw_next.constants import HBAR2_OVER_M0
from aw_next.interpolation import WannierInterpolator, generate_trims
from aw_next.ir import AWError, ERR_INPUT_INVALID, ERR_NON_HERMITIAN, SpinMode
from aw_next.model import WannierModel


def test_l1_1d_chain_bands_velocity_mass_and_dos():
    model, refs = make_1d_chain(a=3.0, t=-1.2, eps0=0.4)
    interp = WannierInterpolator(model)
    kfs = np.zeros((40, 3), dtype=np.float64)
    kfs[:, 0] = np.linspace(-0.5, 0.5, 40, endpoint=False)

    E, vel = interp.eval_E_vel_batch(kfs)
    e_ref = refs["energy_fn"](kfs)
    v_ref = refs["vel_fn"](kfs)
    assert np.sqrt(np.mean((E - e_ref) ** 2)) * 1000.0 <= 5.0
    assert np.max(np.abs(E - e_ref)) < 1e-12
    assert np.max(np.abs(vel - v_ref)) < 1e-12

    em0 = interp.effective_mass_tensor(np.zeros(3), 0, dims=(0,))
    assert em0["m_over_m0"][0] == pytest.approx(refs["mass_at_k0"](0.0), rel=0.05)
    em_edge = interp.effective_mass_tensor(np.array([0.5, 0.0, 0.0]), 0, dims=(0,))
    assert em_edge["m_over_m0"][0] == pytest.approx(refs["mass_at_k0"](0.5), rel=0.05)

    # DOS comparison inside [-1.6, 2.4] eV (away from van Hove singularities at +/- 2|t| + eps0)
    nk_dos = 1200
    kd = np.zeros((nk_dos, 3))
    kd[:, 0] = np.arange(nk_dos) / nk_dos
    Ed = interp.solve_k(kd, return_vectors=False)[:, 0]
    sigma = 0.03
    e_grid = np.linspace(-1.0, 1.8, 9)
    dos_num = np.array([
        np.mean(np.exp(-0.5 * ((Ed - e0) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi)))
        for e0 in e_grid
    ])
    dos_ref = refs["dos_fn"](e_grid)
    rel_err = np.max(np.abs(dos_num - dos_ref) / dos_ref)
    assert rel_err <= 0.05


def test_l1_ssh_chain_gap_and_zak_phase():
    for v, w in ((2.0, 1.0), (1.0, 2.0)):
        model, refs = make_ssh_chain(v=v, w=w)
        interp = WannierInterpolator(model)
        kfs = np.zeros((64, 3))
        kfs[:, 0] = np.arange(64) / 64.0
        E = interp.solve_k(kfs, return_vectors=False)
        assert np.max(np.abs(E - refs["energy_fn"](kfs))) < 1e-12
        gap = float(np.min(E[:, 1]) - np.max(E[:, 0]))
        assert abs(gap - refs["gap_eV"]) <= 0.010

        # Zak phase of lower band via periodic Wilson loop along axis 0
        _, V = interp.solve_k(kfs, return_vectors=True)
        u_occ = V[:, :, :1]
        prod = 1.0 + 0j
        for i in range(64):
            prod *= complex((u_occ[i].conj().T @ u_occ[(i + 1) % 64])[0, 0])
        zak = float(-np.angle(prod)) % (2.0 * math.pi)
        diff = min(abs(zak - refs["zak_phase_rad"]), abs(zak - refs["zak_phase_rad"] - 2.0 * math.pi))
        assert diff <= 1e-4


def test_l1_massive_dirac_berry_quantum_metric_and_qgt_bound():
    for delta in (0.5, -0.5):
        model, refs = make_massive_dirac_2d(v_F=3.0, delta=delta, a=1.0)
        interp = WannierInterpolator(model)
        k0 = np.zeros(3)
        E0, C0 = interp.solve_k(k0[None, :], return_vectors=True)
        assert float(E0[0, 1] - E0[0, 0]) == pytest.approx(refs["gap_gamma_eV"], abs=1e-10)

        bc = interp.berry_curvature(k0, 1)
        assert bc["omega_total"] == pytest.approx(refs["omega_z_gamma_A2"], rel=0.01)

        # Quantum metric g_{ab} = Re sum_{n in occ, m in unocc} D_{a,nm} D_{b,mn}^* = -Re sum D_{a,nm} D_{b,mn}
        dHx = interp.bloch_dH(k0[None, :], 0)[0]
        dHy = interp.bloch_dH(k0[None, :], 1)[0]
        Dx = interp.compute_D_tilde(E0[0], C0[0], dHx)
        Dy = interp.compute_D_tilde(E0[0], C0[0], dHy)
        # Note: A_a = i D_a -> g_{ab} = Re(A_{a,01} A_{b,10}) = Re((i D_{a,01})(i D_{b,10})) = -Re(D_{a,01} D_{b,10})
        # Since D_b^H = -D_b -> D_{b,10} = -conj(D_{b,01}), so -Re(D_{a,01} * (-conj(D_{b,01}))) = Re(D_{a,01} conj(D_{b,01}))
        g_xx = float(np.real(Dx[0, 1] * np.conj(Dx[0, 1])))
        g_yy = float(np.real(Dy[0, 1] * np.conj(Dy[0, 1])))
        g_xy = float(np.real(Dx[0, 1] * np.conj(Dy[0, 1])))
        assert g_xx == pytest.approx(refs["g_xx_gamma_A2"], rel=0.05)
        # QGT Cauchy-Schwarz / determinant bound: det(g) >= 0.25 * Omega_z^2
        assert g_xx * g_yy - g_xy ** 2 >= 0.25 * bc["omega_total"] ** 2 - 1e-12


def test_l1_haldane_chern_and_2d_ahc():
    for M, phi, exp_c in ((0.0, math.pi / 2.0, 1), (0.0, -math.pi / 2.0, -1), (2.0, math.pi / 2.0, 0)):
        model, refs = make_haldane_2d(t1=1.0, t2=0.2, phi=phi, M=M)
        assert refs["chern"] == exp_c
        interp = WannierInterpolator(model)
        fhs = interp.fhs_chern_2d(24, 1, check_convergence=True)
        assert fhs["chern_int"] == exp_c
        assert fhs["converged"] is True

        # 2D AHC in units of e^2/h: sigma_xy = -(2*pi / A) * <Omega_z> * (e^2/h) -> -C * (e^2/h)
        n = 30
        g = (np.arange(n) + 0.5) / n
        area = model.cell_measure
        om_avg = np.mean([interp.berry_curvature(np.array([kx, ky, 0.0]), 1)["omega_total"] for kx in g for ky in g])
        sigma_xy_e2h = -(2.0 * math.pi / area) * om_avg
        assert sigma_xy_e2h == pytest.approx(-float(exp_c), abs=0.05)


def test_l1_qwz_chern_and_berry_integral_parity():
    for M, exp_c in ((1.0, -1), (-1.0, 1), (3.0, 0)):
        model, refs = make_qwz_2d(M=M)
        assert refs["chern"] == exp_c
        interp = WannierInterpolator(model)
        fhs = interp.fhs_chern_2d(24, 1, check_convergence=True)
        assert fhs["chern_int"] == exp_c
        n = 32
        g = (np.arange(n) + 0.5) / n
        om_avg = np.mean([interp.berry_curvature(np.array([kx, ky, 0.0]), 1)["omega_total"] for kx in g for ky in g])
        chern_int = (2.0 * math.pi / model.cell_measure) * om_avg
        assert chern_int == pytest.approx(float(exp_c), abs=1e-3)


def test_l1_kane_mele_z2_and_kramers():
    for lam_v, exp_z2 in ((0.1, 1), (0.8, 0)):
        model, refs = make_kane_mele_2d(lam_so=0.1, lam_v=lam_v, lam_r=0.02)
        assert refs["z2"] == exp_z2
        interp = WannierInterpolator(model)
        wl = interp.wilson_loop_z2_2d(20, 21, 2, require_trs=True, check_convergence=True)
        assert wl["z2"] == exp_z2
        assert wl["converged"] is True
        trims = generate_trims(model.periodic_axes)
        Et = interp.solve_k(trims, return_vectors=False)
        kram_max = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])))
        assert kram_max <= 1e-6


def test_l1_rashba_spin_texture_splitting_and_mass():
    model, refs = make_rashba_2d(t=1.0, alpha_R=0.4, a=3.0)
    interp = WannierInterpolator(model)
    kfs = np.array([[0.05, 0.03, 0.0], [-0.07, 0.09, 0.0], [0.12, -0.04, 0.0]])
    E, C = interp.solve_k(kfs, return_vectors=True)
    Sk = interp.bloch_spin(kfs)

    # Spin splitting matches analytical formula
    splitting = E[:, 1] - E[:, 0]
    assert np.allclose(splitting, refs["exact_splitting"](kfs), atol=1e-10)

    # Upper-band spin expectation matches helical <S> perpendicular to sin(k)
    s_exp = np.real(np.einsum("ki,kaij,kj->ka", C[:, :, 1].conj(), Sk, C[:, :, 1]))
    assert np.allclose(s_exp, refs["exact_spin_upper"](kfs), atol=1e-4)

    # Without Rashba (alpha_R=0), effective mass at Gamma matches m* = hbar^2 / (t * a^2)
    m0, r0 = make_rashba_2d(t=1.0, alpha_R=0.0, a=3.0)
    em = WannierInterpolator(m0).effective_mass_tensor(np.zeros(3), 0, dims=(0, 1))
    assert em["m_over_m0"][0] == pytest.approx(r0["m_star_over_m0"], rel=0.01)


def test_l1_parabolic_anisotropic_and_flat_band():
    m_para, refs_p = make_parabolic_anisotropic_model(m_e=(0.3, 1.2), m_h=(-0.35, -1.4), theta_deg=25.0)
    interp_p = WannierInterpolator(m_para)
    me = interp_p.effective_mass_tensor(np.zeros(3), 1, dims=(0, 1))
    mh = interp_p.effective_mass_tensor(np.zeros(3), 0, dims=(0, 1))
    assert me["m_over_m0"][0] == pytest.approx(refs_p["m_e_principal"][0], rel=0.05)
    assert me["m_over_m0"][1] == pytest.approx(refs_p["m_e_principal"][1], rel=0.05)
    assert mh["m_over_m0"][0] == pytest.approx(refs_p["m_h_principal"][0], rel=0.05)
    assert mh["m_over_m0"][1] == pytest.approx(refs_p["m_h_principal"][1], rel=0.05)

    m_flat, refs_f = make_flat_band_toy(bandwidth_eV=0.0012)
    kfs = np.array([[kx, ky, 0.0] for kx in np.linspace(0, 1, 16, endpoint=False) for ky in np.linspace(0, 1, 16, endpoint=False)])
    Ef_b = WannierInterpolator(m_flat).solve_k(kfs, return_vectors=False)
    bw0 = float(np.max(Ef_b[:, 0]) - np.min(Ef_b[:, 0]))
    assert bw0 <= 0.002
    assert bw0 == pytest.approx(refs_f["bandwidth_eV"], abs=1e-5)


def test_l1_nonorthogonal_toy_bands_orthonormality_and_spin_moment():
    model, refs = make_nonorthogonal_toy(a=3.0, s_hop=0.15, h_hop=-0.3, exchange_split=1.6)
    interp = WannierInterpolator(model)
    kfs = np.zeros((40, 3))
    kfs[:, 0] = np.arange(40) / 40.0
    E, C = interp.solve_k(kfs, return_vectors=True)
    assert np.sqrt(np.mean((E - refs["energy_fn"](kfs)) ** 2)) * 1000.0 <= 1.0
    assert np.max(np.abs(E - refs["energy_fn"](kfs))) < 1e-12

    Sk = interp.bloch_S(kfs)
    for ik in range(len(kfs)):
        assert np.max(np.abs(C[ik].conj().T @ Sk[ik] @ C[ik] - np.eye(2))) < 1e-10

    # Spin moment over occupied band 0 (fully spin-up since exchange_split=1.6 > 4*|h_hop|=1.2 and Ef=0)
    Spk = interp.bloch_spin(kfs)
    mz = 2.0 * float(np.mean([np.real(C[ik, :, 0].conj() @ Spk[ik, 2] @ C[ik, :, 0]) for ik in range(len(kfs))]))
    assert abs(mz - 1.0) <= 0.05


def test_robustness_gauge_hermiticity_degeneracy_scaling_symmetry_and_convergence():
    # 1) Random U(nw) gauge invariance on QWZ
    m_qwz, _ = make_qwz_2d(M=1.0)
    rng = np.random.default_rng(1234)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    U_rand, _ = np.linalg.qr(A)
    m_rot = WannierModel.from_analytical(
        name="qwz_rot",
        lattice_cols=m_qwz.lattice,
        R=m_qwz.R,
        H_R=np.einsum("ia,rab,bj->rij", U_rand.conj().T, m_qwz.H_R, U_rand),
        r_R=np.einsum("ia,rcab,bj->rcij", U_rand.conj().T, m_qwz.r_R, U_rand),
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    k_pt = np.array([0.17, 0.29, 0.0])
    i_orig = WannierInterpolator(m_qwz)
    i_rot = WannierInterpolator(m_rot)
    assert np.allclose(i_orig.solve_k(k_pt[None, :], return_vectors=False), i_rot.solve_k(k_pt[None, :], return_vectors=False))
    assert i_orig.berry_curvature(k_pt, 1)["omega_total"] == pytest.approx(
        i_rot.berry_curvature(k_pt, 1)["omega_total"], abs=1e-10
    )
    assert i_rot.fhs_chern_2d(16, 1, check_convergence=False)["chern_int"] == -1

    # 2) Degenerate subspace protection: degenerate 2-band model has zero D_tilde inside cluster and finite Berry curvature
    m_km, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.0, lam_r=0.0)  # Kramers-degenerate everywhere!
    ikm = WannierInterpolator(m_km)
    Ek, Ck = ikm.solve_k(k_pt[None, :], return_vectors=True)
    D_km = ikm.compute_D_tilde(Ek[0], Ck[0], ikm.bloch_dH(k_pt[None, :], 0)[0], deg_tol=1e-5)
    assert abs(D_km[0, 1]) == 0.0
    assert abs(D_km[2, 3]) == 0.0
    bc_km = ikm.berry_curvature(k_pt, 2)
    assert np.isfinite(bc_km["omega_total"])

    # 3) Unit / lattice scaling: scaling lattice by lam=2.0 scales v -> 2*v, Omega -> 4*Omega, m* -> 0.25*m*
    m_dirac, _ = make_massive_dirac_2d(v_F=3.0, delta=0.5, a=1.0)
    m_scaled = WannierModel.from_analytical(
        name="dirac_2a",
        lattice_cols=2.0 * m_dirac.lattice,
        R=m_dirac.R,
        H_R=m_dirac.H_R,
        r_R=2.0 * m_dirac.r_R,
    )
    k_s = np.array([0.08, 0.05, 0.0])
    _, v1 = WannierInterpolator(m_dirac).eval_E_vel_batch(k_s[None, :])
    _, v2 = WannierInterpolator(m_scaled).eval_E_vel_batch(k_s[None, :])
    assert np.allclose(v2, 2.0 * v1, atol=1e-12)
    om1 = WannierInterpolator(m_dirac).berry_curvature(k_s, 1)["omega_total"]
    om2 = WannierInterpolator(m_scaled).berry_curvature(k_s, 1)["omega_total"]
    assert om2 == pytest.approx(4.0 * om1, rel=1e-10)
    me1 = WannierInterpolator(m_dirac).effective_mass_tensor(np.zeros(3), 1, dims=(0, 1), dk_cart=0.004)["m_over_m0"][0]
    me2 = WannierInterpolator(m_scaled).effective_mass_tensor(np.zeros(3), 1, dims=(0, 1), dk_cart=0.002)["m_over_m0"][0]
    assert me2 == pytest.approx(0.25 * me1, rel=1e-4)

    # 4) Crystal symmetry (C4 on QWZ) & TRS antisymmetry of Berry curvature on Kane-Mele with inversion breaking (lam_v != 0)
    k_a = np.array([0.13, 0.37, 0.0])
    k_c4 = np.array([-0.37, 0.13, 0.0])
    assert i_orig.berry_curvature(k_a, 1)["omega_total"] == pytest.approx(
        i_orig.berry_curvature(k_c4, 1)["omega_total"], abs=1e-10
    )
    m_km_inv, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.15, lam_r=0.05)
    ikm_i = WannierInterpolator(m_km_inv)
    assert ikm_i.berry_curvature(k_a, 2)["omega_total"] == pytest.approx(
        -ikm_i.berry_curvature(-k_a, 2)["omega_total"], abs=1e-10
    )

    # 5) Missing operator -> missing_operators
    m_nopos = WannierModel.from_analytical(
        name="nopos", lattice_cols=m_qwz.lattice, R=m_qwz.R, H_R=m_qwz.H_R, r_R=None
    )
    assert m_nopos.spin_R is None
    assert m_nopos.spin_operator_mode == "missing"
    assert WannierInterpolator(m_nopos).berry_curvature(k_pt, 1)["operator_quality"] == "missing_operators"

    # 6) Invalid input rejection
    with pytest.raises(AWError) as exc_sing:
        WannierModel(
            num_wann=1,
            lattice=np.zeros((3, 3)),
            rlat=np.eye(3),
            R=np.array([[0, 0, 0]]),
            deg=np.array([1.0]),
            H_R=np.zeros((1, 1, 1), dtype=np.complex128),
        )
    assert exc_sing.value.code == ERR_INPUT_INVALID

    with pytest.raises(AWError) as exc_deg:
        WannierModel(
            num_wann=1,
            lattice=np.eye(3),
            rlat=2.0 * np.pi * np.eye(3),
            R=np.array([[0, 0, 0]]),
            deg=np.array([0.0]),
            H_R=np.zeros((1, 1, 1), dtype=np.complex128),
        )
    assert exc_deg.value.code == ERR_INPUT_INVALID

    with pytest.raises(AWError) as exc_nh:
        m_nh = WannierModel(
            num_wann=2,
            lattice=np.eye(3),
            rlat=2.0 * np.pi * np.eye(3),
            R=np.array([[0, 0, 0]]),
            deg=np.array([1.0]),
            H_R=np.array([[[0.0, 1.0], [0.0, 0.0]]], dtype=np.complex128),
        )
        m_nh.validate()
    assert exc_nh.value.code == ERR_NON_HERMITIAN

    # 7) Mesh convergence & R-truncation exponential decay
    errs_mesh = []
    for n in (8, 16, 32):
        g = (np.arange(n) + 0.5) / n
        om_avg = np.mean([i_orig.berry_curvature(np.array([kx, ky, 0.0]), 1)["omega_total"] for kx in g for ky in g])
        c_est = (2.0 * math.pi / m_qwz.cell_measure) * om_avg
        errs_mesh.append(abs(c_est - (-1.0)))
    assert errs_mesh[2] < errs_mesh[1] < errs_mesh[0]
    assert errs_mesh[2] < 1e-4

    # Exponential R-truncation decay audit
    ratios = []
    for rmax in (2, 4, 8):
        rs_1d = np.array([[rx, 0, 0] for rx in range(-rmax, rmax + 1)], dtype=np.int64)
        hrs_1d = np.array([[[np.exp(-0.8 * abs(rx))]] for rx in range(-rmax, rmax + 1)], dtype=np.complex128)
        m_dec = WannierModel.from_analytical(
            name=f"decay_{rmax}", lattice_cols=np.diag([3.0, 10.0, 10.0]), R=rs_1d, H_R=hrs_1d
        )
        ratios.append(m_dec.audit_hr_decay()["edge_to_origin_ratio"])
    assert ratios[2] < ratios[1] < ratios[0]
    assert ratios[2] < 1e-2
