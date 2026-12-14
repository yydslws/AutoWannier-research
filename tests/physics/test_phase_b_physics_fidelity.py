"""Unit & analytical tests for Phase B: non-orthogonal AO Berry curvature, continuum Q_ab QGT,
Fortran-compatible formatted .spn I/O, and native spin_R.h5 loading."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from physics.backends.external import prepare_wannier90_inputs
from physics.interpolation import WannierInterpolator
from physics.ir import SpinMode
from physics.model import WannierModel
from physics.operators import read_spn, write_spn
from physics.properties.quantum_geometry import compute_quantum_metric_and_qgt
from physics.wannier_io import read_wannier_spn, write_wannier_spn


def _build_qwz_model(m_mass: float = 1.0) -> WannierModel:
    """2-band Qi-Wu-Zhang Chern insulator (C = -1 for 0 < m < 2) on square lattice a=1."""
    lat = np.diag([1.0, 1.0, 10.0])
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    R_list = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    H_list = [
        m_mass * sz,
        0.5 * sz - 0.5j * sx,
        0.5 * sz + 0.5j * sx,
        0.5 * sz - 0.5j * sy,
        0.5 * sz + 0.5j * sy,
    ]
    R = np.array(R_list, dtype=np.int64)
    deg = np.ones(len(R_list), dtype=np.float64)
    H_R = np.array(H_list, dtype=np.complex128)
    # Zero intra-cell position (atomic orbitals at origin)
    r_R = np.zeros((len(R_list), 3, 2, 2), dtype=np.complex128)
    return WannierModel(
        num_wann=2, lattice=lat, rlat=rlat, R=R, deg=deg, H_R=H_R, r_R=r_R,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        dimension=2, periodic_axes=(True, True, False),
    )


def test_nonorthogonal_ao_berry_curvature_exact_invariance() -> None:
    """Transforming an orthogonal QWZ model by a k-dependent non-unitary basis B(k) = I + eps*cos(kx)*sx
    produces S(k) = B^H B != I and non-Hermitian r_a(k) satisfying r_a - r_a^H = -i dS/dk_a.
    The exact non-orthogonal Berry curvature MUST match the orthogonal QWZ curvature to < 1e-10!"""
    m_orth = _build_qwz_model(m_mass=1.0)
    i_orth = WannierInterpolator(m_orth)

    # B(k) = I + eps/2 * (e^{ikx} + e^{-ikx}) * sx + i*eps2/2 * (e^{iky} - e^{-iky}) * sz
    # Choose B_R = { (0,0,0): I, (1,0,0): a*sx, (-1,0,0): a*sx, (0,1,0): b*sz, (0,-1,0): b*sz }
    # Exact basis-transformed operators:
    #   H'(k) = B(k)^H H(k) B(k)
    #   S'(k) = B(k)^H B(k)
    #   r'_a(k) = B(k)^H (r_a(k) B(k) + i d_a B(k))  -> check: r' - r'^H = i (B^H dB + dB^H B) = +i dS?
    # Wait: check convention! In DeepH/HopTB, r - r^H = -i dS => r'_a(k) = B^H r_a B - i (d_a B^H) B !
    # Let us verify r'_a - r'_a^H = -i (dB^H B + B^H dB) = -i dS!
    # Check connection: A'_a = C'^H r'_a C' + i C'^H S' dC' with C' = B^{-1} C:
    #   C'^H (-i dB^H B) C' + i C'^H (B^H B) d(B^{-1} C)
    # = -i C^H (B^{-H} dB^H) C + i C^H B d(B^{-1}) C + i C^H dC
    # Since d(B B^{-1}) = 0 => B d(B^{-1}) = -(dB) B^{-1}, wait:
    # We need |u'_n> = |u_n> => sum_mu |phi'_mu> C'_{mu,n} = sum_mu |phi_mu> C_{mu,n},
    # where |phi'_nu> = sum_mu |phi_mu> B_{mu,nu}(k) => C' = B^{-1} C,
    # and <phi'_mu| i d_a |phi'_nu> = (B^H i d_a B)_{mu,nu} = +i B^H d_a B !
    # Wait: for DeepH convention r(R) = <0|r|R>, <u_m|i d_a|u_n> = C^H r^H C + i C^H S dC,
    # where r^H = r + i dS, so r = B^H r_0 B - i (dB^H) B has r^H = B^H r_0^H B + i B^H dB!
    # CHECK: C'^H (i B^H dB) C' + i C'^H B^H B d(B^{-1} C) = i C^H (dB B^{-1} + B dB^{-1}) C + i C^H dC = i C^H dC! EXACT!
    eps = 0.22
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    B_dict = {
        (0, 0, 0): np.eye(2, dtype=np.complex128),
        (1, 0, 0): (0.5 * eps) * sx,
        (-1, 0, 0): (0.5 * eps) * sx,
        (0, 1, 0): (0.4 * eps) * sy,
        (0, -1, 0): (0.4 * eps) * sy,
    }
    # Sample on 9x9 k-grid and exact FFT to R-space (exact since max |R| <= 3 < 4!)
    n_grid = 9
    ks = np.array([[i / n_grid, j / n_grid, 0.0] for i in range(n_grid) for j in range(n_grid)])
    H_k = i_orth.bloch_H(ks)
    Hp_k = np.zeros_like(H_k)
    Sp_k = np.zeros_like(H_k)
    rp_k = np.zeros((len(ks), 3, 2, 2), dtype=np.complex128)
    for ik, kf in enumerate(ks):
        Bk = np.zeros((2, 2), dtype=np.complex128)
        dBx = np.zeros((2, 2), dtype=np.complex128)
        dBy = np.zeros((2, 2), dtype=np.complex128)
        for rv, mat in B_dict.items():
            ph = np.exp(2j * np.pi * (kf[0] * rv[0] + kf[1] * rv[1]))
            Bk += ph * mat
            dBx += (1j * rv[0]) * ph * mat
            dBy += (1j * rv[1]) * ph * mat
        Hp_k[ik] = Bk.conj().T @ H_k[ik] @ Bk
        Sp_k[ik] = Bk.conj().T @ Bk
        # r'_a = -i dB^H B (since r_0 = 0), satisfying r' - r'^H = -i dS!
        rp_k[ik, 0] = -1j * (dBx.conj().T @ Bk)
        rp_k[ik, 1] = -1j * (dBy.conj().T @ Bk)

    # Exact 2D discrete FT to centered R in [-4..4]^2
    R_cells = np.array([[rx, ry, 0] for rx in range(-4, 5) for ry in range(-4, 5)], dtype=np.int64)
    ph_inv = np.exp(-2j * np.pi * (R_cells @ ks.T)) / len(ks)
    H_R = np.tensordot(ph_inv, Hp_k, axes=([1], [0]))
    S_R = np.tensordot(ph_inv, Sp_k, axes=([1], [0]))
    r_R = np.tensordot(ph_inv, rp_k, axes=([1], [0]))
    deg = np.ones(len(R_cells), dtype=np.float64)
    m_nonorth = WannierModel(
        num_wann=2, lattice=m_orth.lattice, rlat=m_orth.rlat, R=R_cells, deg=deg,
        H_R=H_R, S_R=S_R, r_R=r_R, position_operator_mode="exact_continuum_ao",
        dimension=2, periodic_axes=(True, True, False),
    )
    i_nonorth = WannierInterpolator(m_nonorth)

    # Verify (r - r^H) + i dS == 0 and exact Berry curvature parity across random k-points!
    test_ks = np.array([[0.13, 0.27, 0.0], [0.41, 0.19, 0.0], [0.5, 0.25, 0.0], [0.07, 0.63, 0.0]])
    for kf in test_ks:
        rx = i_nonorth.bloch_r_raw(kf[None, :], 0)[0]
        dSx = i_nonorth.bloch_dS(kf[None, :], 0)[0]
        assert np.max(np.abs((rx - rx.conj().T) + 1j * dSx)) < 1e-12
        om_o = i_orth.berry_curvature(kf, 1)["omega_total"]
        om_n = i_nonorth.berry_curvature(kf, 1)["omega_total"]
        assert abs(om_n - om_o) < 1e-10, f"Non-orth Berry mismatch at {kf}: {om_n} vs {om_o}"
        qgt_n = compute_quantum_metric_and_qgt(m_nonorth, k_fracs=[kf], n_occ=1, check_convergence=False)
        om_qgt = qgt_n["data"]["omega_tensor_wysv06_A2"][0][0][1]
        assert abs(om_qgt - om_o) < 1e-10


def test_continuum_quadrupole_quantum_metric_gaussian_and_gauge_invariance() -> None:
    """For a continuum atomic Gaussian orbital of width sigma, projected g_proj = 0 while exact
    continuum quantum metric g_xx = <x^2> - <x>^2 = sigma^2. Also verify gauge invariance & PSD!"""
    lat = np.diag([4.0, 4.0, 10.0])
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    R = np.array([[0, 0, 0]], dtype=np.int64)
    deg = np.array([1.0], dtype=np.float64)
    # 2 degenerate atomic Gaussian orbitals at x1=0.5, x2=2.0 with widths sig1=0.6, sig2=0.8
    x1, x2 = 0.5, 2.0
    y1, y2 = 0.3, 1.7
    s1, s2 = 0.6, 0.8
    H_R = np.array([np.diag([-1.0, -1.0])], dtype=np.complex128)
    r_R = np.zeros((1, 3, 2, 2), dtype=np.complex128)
    r_R[0, 0] = np.diag([x1, x2])
    r_R[0, 1] = np.diag([y1, y2])
    # <r_a r_b> = x_i^2 + sigma_i^2 for diagonal a==b, x_i y_i for a!=b
    Q_R = np.zeros((1, 6, 2, 2), dtype=np.complex128)
    Q_R[0, 0] = np.diag([x1**2 + s1**2, x2**2 + s2**2])  # xx
    Q_R[0, 1] = np.diag([x1 * y1, x2 * y2])              # xy
    Q_R[0, 3] = np.diag([y1**2 + s1**2, y2**2 + s2**2])  # yy
    m = WannierModel(
        num_wann=2, lattice=lat, rlat=rlat, R=R, deg=deg, H_R=H_R, r_R=r_R, quadrupole_R=Q_R,
        position_operator_mode="exact_continuum_ao", dimension=2, periodic_axes=(True, True, False),
    )
    res = compute_quantum_metric_and_qgt(m, k_fracs=[[0.1, 0.2, 0.0]], band_indices=[0, 1], check_convergence=False)
    d = res["data"]
    assert d["continuum_quadrupole_included"] is True
    assert abs(d["g_proj_mean_A2"][0][0]) < 1e-12
    assert abs(d["g_mean_A2"][0][0] - (s1**2 + s2**2)) < 1e-12
    assert abs(d["g_mean_A2"][1][1] - (s1**2 + s2**2)) < 1e-12
    assert abs(d["g_mean_A2"][0][1]) < 1e-12
    assert d["qgt_psd_ok"] and d["cauchy_schwarz_ok"] and d["trace_inequality_ok"]

    # Rotate basis by an arbitrary 2x2 unitary U (gauge invariance check!)
    U = np.array([[np.cos(0.7), -np.sin(0.7) * np.exp(0.4j)], [np.sin(0.7) * np.exp(-0.4j), np.cos(0.7)]])
    r_R_rot = np.einsum("ij,rajk,kl->rail", U.conj().T, r_R, U)
    Q_R_rot = np.einsum("ij,rqjk,kl->rqil", U.conj().T, Q_R, U)
    m_rot = WannierModel(
        num_wann=2, lattice=lat, rlat=rlat, R=R, deg=deg, H_R=H_R, r_R=r_R_rot, quadrupole_R=Q_R_rot,
        position_operator_mode="exact_continuum_ao", dimension=2, periodic_axes=(True, True, False),
    )
    res_rot = compute_quantum_metric_and_qgt(m_rot, k_fracs=[[0.1, 0.2, 0.0]], band_indices=[0, 1], check_convergence=False)
    assert np.allclose(res_rot["data"]["g_mean_A2"], d["g_mean_A2"], atol=1e-12)


def test_formatted_spn_fortran_3line_layout_and_spin_R_h5(tmp_path) -> None:
    """Verify write_spn & write_wannier_spn write exact 3 lines per (m<=n) pair for Fortran postw90.x,
    prepare_wannier90_inputs emits spn_formatted=.true., and WannierModel loads native spin_R.h5."""
    rng = np.random.default_rng(42)
    nb, nk = 4, 3
    S_k = []
    for _ in range(nk):
        mats = []
        for _ax in range(3):
            a = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
            mats.append(0.25 * (a + a.conj().T))
        S_k.append(np.array(mats))
    p1 = write_spn(tmp_path / "op.spn", S_k, input_is_spin_half=True)
    p2 = write_wannier_spn(tmp_path / "wio.spn", S_k, input_is_spin_half=True)
    expected_lines = 2 + nk * (nb * (nb + 1) // 2) * 3
    assert len(p1.read_text().splitlines()) == expected_lines
    assert len(p2.read_text().splitlines()) == expected_lines
    _, nb_r, nk_r, S_rd1 = read_spn(p1, return_spin_half=True)
    _, _, _, S_rd2 = read_wannier_spn(p2, return_spin_half=True)
    assert nb_r == nb and nk_r == nk
    assert np.allclose(S_rd1, np.array(S_k), atol=1e-11)
    assert np.allclose(S_rd2, np.array(S_k), atol=1e-11)

    # Test WannierModel.from_wannier_dir loading native spin_R.h5 + prepare_wannier90_inputs spn_formatted
    m = _build_qwz_model(m_mass=1.0)
    spin_R = np.zeros((len(m.R), 3, 2, 2), dtype=np.complex128)
    spin_R[0, 2] = np.diag([0.5, -0.5])
    # Write minimal wannier90_hr.dat + spin_R.h5
    wdir = tmp_path / "wdir"
    wdir.mkdir()
    lines = ["test hr", "2", str(len(m.R)), " ".join(["1"] * len(m.R))]
    for ir, rv in enumerate(m.R):
        for n in range(2):
            for mm in range(2):
                v = m.H_R[ir, mm, n]
                lines.append(f"{rv[0]} {rv[1]} {rv[2]} {mm+1} {n+1} {v.real:.12f} {v.imag:.12f}")
    (wdir / "wannier90_hr.dat").write_text("\n".join(lines) + "\n")
    with h5py.File(wdir / "spin_R.h5", "w") as hf:
        hf["R"] = m.R
        hf["deg"] = m.deg
        hf["S_re"] = spin_R.real
        hf["S_im"] = spin_R.imag
        hf.attrs["spin_operator_mode"] = "exact_ao_projected"
        hf.attrs["layout"] = "row_major_nr_3_nw_nw"
        hf.attrs["julia_column_major"] = False
    loaded = WannierModel.from_wannier_dir(wdir, lattice=m.lattice, fermi_energy_eV=0.0)
    assert loaded.spin_R is not None
    assert loaded.spin_operator_mode == "exact_ao_projected"
    assert np.allclose(loaded.spin_R, spin_R, atol=1e-12)

    loaded.spin_mode = SpinMode.NONCOLLINEAR
    man = prepare_wannier90_inputs(loaded, tmp_path / "w90_out", kmesh=(2, 2, 1), property_blocks=("shc",))
    win_txt = Path(man["files"]["win"]).read_text()
    assert "spn_formatted = .true." in win_txt
