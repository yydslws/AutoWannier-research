"""Wave 3 Priority S2 & S3 tests: SO(3) bond-frame PAO scaling, streamed operator attachment, and QGT gauge invariance."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from physics.model import WannierModel
from physics.operators import attach_streamed_operators_to_model, load_streamed_operators
from physics.properties.quantum_geometry import compute_quantum_metric_and_qgt, verify_qgt_gauge_invariance
from tools import exact_overlaps as eo


def _build_qwz_model_with_quadrupole(m_mass: float = 1.0) -> WannierModel:
    """2D Qi-Wu-Zhang Chern insulator (C = -1 for 0 < m < 2) with exact diagonal site position & continuum quadrupole."""
    a = 4.0
    lat = np.diag([a, a, 15.0])
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    deg = np.ones(len(R), dtype=np.float64)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    H_R = np.zeros((len(R), 2, 2), dtype=np.complex128)
    H_R[0] = m_mass * sz
    H_R[1] = 0.5 * sz - 0.5j * sx
    H_R[2] = 0.5 * sz + 0.5j * sx
    H_R[3] = 0.5 * sz - 0.5j * sy
    H_R[4] = 0.5 * sz + 0.5j * sy

    r_R = np.zeros((len(R), 3, 2, 2), dtype=np.complex128)
    # Non-trivial intra-cell orbital positions r_0 = (0,0), r_1 = (0.4, -0.25) A
    r_R[0, 0] = np.diag([0.0, 0.4])
    r_R[0, 1] = np.diag([0.0, -0.25])

    # Positive-definite continuum quadrupole Q_aa(0) = r_a^2 + sigma_a^2 (atomic orbital spread variance sigma^2 > 0)
    Q_R = np.zeros((len(R), 6, 2, 2), dtype=np.complex128)
    Q_R[0, 0] = np.diag([0.35, 0.4**2 + 0.45])   # xx
    Q_R[0, 1] = np.diag([0.0, 0.4 * (-0.25)])    # xy
    Q_R[0, 3] = np.diag([0.35, 0.25**2 + 0.45])  # yy
    Q_R[0, 5] = np.diag([0.20, 0.25])            # zz

    return WannierModel(
        num_wann=2,
        lattice=lat,
        rlat=rlat,
        R=R,
        deg=deg,
        H_R=H_R,
        r_R=r_R,
        quadrupole_R=Q_R,
        position_operator_mode="exact_continuum_ao",
        dimension=2,
        periodic_axes=(True, True, False),
    )


def test_so3_real_spherical_harmonic_rotation_exact() -> None:
    """Verify exact orthogonality and SO(3) equivariance of batch_rot_D_shell for all 0 <= l <= 4."""
    rng = np.random.default_rng(12345)
    d_vecs = rng.standard_normal((16, 3))
    d_vecs[0] = [0.0, 0.0, 2.5]
    d_vecs[1] = [2.5, 0.0, 0.0]
    d_vecs[2] = [0.0, -3.1, 0.0]
    R_batch, dists = eo.batch_bond_frame_R(d_vecs)
    assert R_batch.shape == (16, 3, 3)
    for b in range(16):
        assert np.max(np.abs(R_batch[b].T @ R_batch[b] - np.eye(3))) < 1e-14
        assert abs(np.linalg.det(R_batch[b]) - 1.0) < 1e-14
        assert np.max(np.abs(R_batch[b][:, 2] - d_vecs[b] / dists[b])) < 1e-14

    u_pts = rng.standard_normal((24, 3))
    u_pts /= np.linalg.norm(u_pts, axis=1, keepdims=True)
    for l in range(5):
        D_batch = eo.batch_rot_D_shell(l, R_batch)
        assert D_batch.shape == (16, 2 * l + 1, 2 * l + 1)
        for b in range(4):
            D = D_batch[b]
            assert np.max(np.abs(D.T @ D - np.eye(2 * l + 1))) < 1e-13
            y_lhs = eo.angular(l, *(u_pts @ R_batch[b].T).T)
            y_rhs = eo.angular(l, *u_pts.T) @ D.T
            assert np.max(np.abs(y_lhs - y_rhs)) < 1e-13


def test_bond_deduplication_collapses_periodic_supercell() -> None:
    """Verify _group_unique_bonds collapses identical supercell bonds cleanly."""
    # 4x4 simple square lattice in Bohr
    lat = np.diag([16.0, 16.0, 20.0])
    pos = np.array([[4.0 * ix, 4.0 * iy, 0.0] for ix in range(4) for iy in range(4)], dtype=float)
    cut = np.full(len(pos), 3.0)
    keys = eo.enumerate_geometry_pairs(lat, pos, cut)
    keys_arr = np.array(keys, dtype=np.int64)
    sp_id = np.zeros(len(pos), dtype=np.int64)
    _, _, inv_idx, tasks, n_uniq = eo._group_unique_bonds(keys_arr, sp_id, pos, lat, cut, bond_tol_ang=1e-4)
    # 16 identical atoms with on-site + 4 nearest neighbors + 4 next-nearest (dist=5.66 < 6.0) = 9 unique vectors!
    assert len(keys) == 16 * 9
    assert n_uniq == 9
    assert np.all(inv_idx >= 0)


def test_qgt_exact_gauge_invariance_and_topological_bound() -> None:
    """Verify exact (<1e-11) global & k-dependent gauge invariance of continuum QGT and Chern trace bound."""
    model = _build_qwz_model_with_quadrupole(m_mass=1.0)
    ks = np.array([[0.0, 0.0, 0.0], [0.17, 0.29, 0.0], [0.33, 0.41, 0.0], [0.5, 0.25, 0.0]])
    gi = verify_qgt_gauge_invariance(model, ks, band_indices=[0], tol=1e-11)
    assert gi["passed"] is True
    assert gi["continuum_quadrupole_included"] is True
    assert gi["max_g_diff_global_A2"] < 1e-12
    assert gi["max_omega_diff_global_A2"] < 1e-12
    assert gi["max_g_diff_kdep_A2"] < 1e-11
    assert gi["max_omega_diff_kdep_A2"] < 1e-11

    # Verify full BZ continuum QGT satisfies PSD, trace inequality, and (1/2pi) int Tr(g) d^2k >= |C| = 1
    qgt = compute_quantum_metric_and_qgt(model, kmesh=(16, 16, 1), band_indices=[0], check_convergence=False)
    d = qgt["data"]
    assert d["qgt_psd_ok"] is True
    assert d["cauchy_schwarz_ok"] is True
    assert d["trace_inequality_ok"] is True
    assert d["continuum_quadrupole_included"] is True
    assert float(np.mean(np.diag(d["g_continuum_correction_mean_A2"])[:2])) > 0.30
    assert float(d["bz_integrated_tr_g_over_2pi"]) >= 1.0


def test_streamed_operators_hdf5_roundtrip_and_attachment(tmp_path: Path) -> None:
    """Verify load_streamed_operators & attach_streamed_operators_to_model HDF5 schema and R-alignment."""
    model = _build_qwz_model_with_quadrupole(m_mass=1.0)
    # Strip r_R and quadrupole_R, write them into a streamed HDF5 in reversed R order, and re-attach!
    ops_h5 = tmp_path / "streamed_ops.h5"
    R_rev = model.R[::-1].copy()
    r_rev = model.r_R[::-1].copy()
    q_rev = model.quadrupole_R[::-1].copy()
    s_rev = np.zeros_like(r_rev)
    s_rev[-1, 2] = np.diag([0.5, -0.5])  # R = (0,0,0) is at index -1 in reversed R
    with h5py.File(ops_h5, "w") as f:
        f["R"] = R_rev
        f["deg"] = model.deg[::-1]
        f["r_W_R_re"] = r_rev.real
        f["r_W_R_im"] = r_rev.imag
        f["Q_W_R_re"] = q_rev.real
        f["Q_W_R_im"] = q_rev.imag
        f["S_W_R_re"] = s_rev.real
        f["S_W_R_im"] = s_rev.imag
        f["diagnostics_json"] = json.dumps({"n_ao": 2, "max_S_orth_err": 1e-15})

    bundle = load_streamed_operators(ops_h5)
    assert bundle["r_R"].shape == model.r_R.shape
    assert bundle["quadrupole_R"].shape == model.quadrupole_R.shape
    assert bundle["spin_R"].shape == model.r_R.shape

    bare = WannierModel(
        num_wann=model.num_wann, lattice=model.lattice, rlat=model.rlat,
        R=model.R, deg=model.deg, H_R=model.H_R,
        dimension=2, periodic_axes=(True, True, False),
    )
    attached, diag = attach_streamed_operators_to_model(bare, ops_h5)
    assert attached.position_operator_mode == "exact_continuum_ao"
    assert attached.spin_operator_mode == "exact_ao_projected"
    assert np.allclose(attached.r_R, model.r_R, atol=1e-14)
    assert np.allclose(attached.quadrupole_R, model.quadrupole_R, atol=1e-14)
    assert np.allclose(attached.spin_R[0, 2], np.diag([0.5, -0.5]), atol=1e-14)
    assert diag["n_ao"] == 2
