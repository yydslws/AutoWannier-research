"""P0 tests for WannierModel, S-metric eigensolver/D_tilde, AO->Wannier projection, spin/subspace operators, .spn, exact_overlaps hook, and w90_bridge.jl parity."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from physics.adapters.deeph import DeepHAdapter, spin_indices
from physics.analytical_models import make_kane_mele_2d, make_nonorthogonal_toy
from physics.interpolation import WannierInterpolator
from physics.ir import AWError, ERR_NON_HERMITIAN, ERR_S_NOT_PD, SpinMode, TightBindingIR
from physics.model import WannierModel, check_realspace_hermiticity
from physics.operators import (
    build_ao_spin_operators,
    build_atom_operators,
    build_covariant_position_operator,
    build_energy_weighted_operator,
    build_layer_operators,
    build_orbital_moment_operators,
    build_orbital_operators,
    build_sublattice_operators,
    build_symmetry_operator,
    compute_lowdin_spin_k,
    project_ao_operator_to_wannier,
    read_spn,
    write_spn,
)
from physics.property_runner import construct_kmesh
from physics.wannier_io import (
    eval_hr_bloch,
    read_wannier_hr,
    read_wannier_spn,
    read_wannier_tb,
    write_wannier_hr,
    write_wannier_spn,
)
from tests.physics.fixtures import write_deeph_v0, write_deeph_v1


def test_wannier_model_no_zero_filling_and_hermiticity_s_pd_checks():
    lat = np.diag([3.0, 3.0, 10.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.diag([-1.0, 1.0])
    H_R[1] = np.array([[0.1, 0.2], [0.0, -0.1]])
    H_R[2] = H_R[1].conj().T

    m = WannierModel(num_wann=2, lattice=lat, rlat=2.0 * np.pi * np.linalg.inv(lat).T, R=R, deg=np.ones(3), H_R=H_R)
    assert m.r_R is None
    assert m.spin_R is None
    assert m.S_R is None
    assert m.orbital_moment_R is None
    assert m.fermi_energy_eV is None
    val = m.validate()
    assert val["hermitian_residual_eV"] == pytest.approx(0.0, abs=1e-12)

    # Non-Hermitian H(R) rejected
    H_bad = H_R.copy()
    H_bad[1, 0, 1] = 5.0
    with pytest.raises(AWError) as exc_h:
        check_realspace_hermiticity(R, H_bad)
    assert exc_h.value.code == ERR_NON_HERMITIAN

    # Indefinite S(Gamma) rejected
    S_bad = np.zeros((3, 2, 2), dtype=np.complex128)
    S_bad[0] = np.diag([1.0, -0.2])
    m_sbad = WannierModel(
        num_wann=2, lattice=lat, rlat=2.0 * np.pi * np.linalg.inv(lat).T, R=R, deg=np.ones(3), H_R=H_R, S_R=S_bad
    )
    with pytest.raises(AWError) as exc_s:
        m_sbad.validate()
    assert exc_s.value.code == ERR_S_NOT_PD


def test_nonorthogonal_s_metric_eigensolver_and_anti_hermitian_D_tilde():
    # Construct a genuinely non-orthogonal 3-band model with k-dependent S(k) != I
    lat = np.diag([3.2, 3.5, 15.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    rng = np.random.default_rng(77)

    def _herm_pair():
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        return a

    S_R = np.zeros((5, 3, 3), dtype=np.complex128)
    S_R[0] = np.eye(3) + 0.05 * (lambda x: x + x.conj().T)(_herm_pair())
    S_R[1] = 0.08 * _herm_pair()
    S_R[2] = S_R[1].conj().T
    S_R[3] = 0.06 * _herm_pair()
    S_R[4] = S_R[3].conj().T

    H_R = np.zeros((5, 3, 3), dtype=np.complex128)
    H_R[0] = np.diag([-2.0, -2.0 + 1e-8, 1.5])  # near-degenerate pair (0, 1) to test cluster protection
    H_R[1] = 0.25 * _herm_pair()
    H_R[2] = H_R[1].conj().T
    H_R[3] = 0.2 * _herm_pair()
    H_R[4] = H_R[3].conj().T

    m = WannierModel.from_analytical(name="nonorth_3band", lattice_cols=lat, R=R, H_R=H_R, S_R=S_R)
    interp = WannierInterpolator(m)

    kfs = np.array([[0.12, 0.28, 0.0], [0.0, 0.0, 0.0], [0.37, 0.19, 0.0]])
    E, C = interp.solve_k(kfs, return_vectors=True)
    Hk = interp.bloch_H(kfs)
    Sk = interp.bloch_S(kfs)

    for ik in range(len(kfs)):
        # Check H C = S C E and C^H S C = I to < 1e-10
        res_eig = np.max(np.abs(Hk[ik] @ C[ik] - Sk[ik] @ C[ik] @ np.diag(E[ik])))
        res_orth = np.max(np.abs(C[ik].conj().T @ Sk[ik] @ C[ik] - np.eye(3)))
        assert res_eig < 1e-10
        assert res_orth < 1e-10

        # Check anti-Hermiticity of D_tilde and cluster zeroing
        for ax in (0, 1):
            dH = interp.bloch_dH(kfs[ik : ik + 1], ax)[0]
            dS = interp.bloch_dS(kfs[ik : ik + 1], ax)[0]
            D_t = interp.compute_D_tilde(E[ik], C[ik], dH, dS, deg_tol=1e-5)
            assert np.max(np.abs(D_t + D_t.conj().T)) < 1e-12
            if abs(E[ik, 1] - E[ik, 0]) <= 1e-5:
                assert abs(D_t[0, 1]) < 1e-14

    # Verify D_tilde at non-degenerate k matches finite difference C^H S dC + 0.5 C^H dS C!
    k0 = np.array([0.23, 0.31, 0.0])
    E0, C0 = interp.solve_k(k0[None, :], return_vectors=True)
    S0 = interp.bloch_S(k0[None, :])[0]
    dH0 = interp.bloch_dH(k0[None, :], 0)[0]
    dS0 = interp.bloch_dS(k0[None, :], 0)[0]
    D_t0 = interp.compute_D_tilde(E0[0], C0[0], dH0, dS0, deg_tol=1e-8)

    h = 1e-6
    B_inv = np.linalg.inv(m.rlat_rows)
    dk = np.array([h, 0.0, 0.0]) @ B_inv
    _, Cp = interp.solve_k((k0 + dk)[None, :], return_vectors=True)
    _, Cm = interp.solve_k((k0 - dk)[None, :], return_vectors=True)
    # Align phases of Cp, Cm to C0 via C0^H S0 C_pm diagonal phases
    for C_pm in (Cp[0], Cm[0]):
        ov = np.diag(C0[0].conj().T @ S0 @ C_pm)
        C_pm *= np.conj(ov / np.abs(ov))[None, :]
    dC = (Cp[0] - Cm[0]) / (2.0 * h)
    D_fd = C0[0].conj().T @ S0 @ dC + 0.5 * (C0[0].conj().T @ dS0 @ C0[0])
    np.fill_diagonal(D_fd, 0.0)
    D_t0_off = D_t0.copy()
    np.fill_diagonal(D_t0_off, 0.0)
    assert np.max(np.abs(D_t0_off - D_fd)) < 1e-6


def test_ao_to_wannier_projection_dual_grid_and_truncation(tmp_path: Path):
    # Use a smooth gapped DeepH v1 dir (isolated 4-band valence manifold in n_ao=8)
    d = write_deeph_v1(tmp_path / "v1", spinful=False)
    ir = DeepHAdapter.load(d)
    mesh = [4, 4, 1]
    ks_train = construct_kmesh(mesh)

    # Exact subspace W(k) = C(k)[:, :4] (all valence states, or full n_ao=8 unitary Wannier gauge)
    # Using full n_ao=8 unitary Bloch gauge (all bands) gives exact Wannier representation to <= 1e-10 on BOTH training & off-grid k!
    W_train = []
    for kf in ks_train:
        Hk = ir.bloch_H(kf, dense=True)
        Sk = ir.bloch_S(kf, dense=True)
        _, Ck = la.eigh(Hk, Sk)
        W_train.append(Ck)

    # Off-grid k-points NOT on the 4x4x1 mesh
    ks_off = np.array([[0.13, 0.37, 0.0], [0.41, 0.17, 0.0], [0.29, 0.43, 0.0]])
    W_off = []
    for kf in ks_off:
        Hk = ir.bloch_H(kf, dense=True)
        Sk = ir.bloch_S(kf, dense=True)
        _, Ck = la.eigh(Hk, Sk)
        W_off.append(Ck)

    # Note: W(k) from raw eigh has random k-dependent phase -> gauge-invariant on-site S_R or atom operator projection
    # Wait: arbitrary k-dependent phases in Ck break smoothness of W(k) across k!
    # Smooth Wannier gauge: W(k) = S(k)^{-1/2} (Lowdin symmetric orthonormalization of AO basis, smooth & periodic in k!)
    def _lowdin_W(kf: np.ndarray) -> np.ndarray:
        Sk = ir.bloch_S(kf, dense=True)
        ev, vec = np.linalg.eigh(0.5 * (Sk + Sk.conj().T))
        return vec @ np.diag(ev ** -0.5) @ vec.conj().T

    # 1) Exact finite-R orthogonal subspace on 4x4x1 -> training & off-grid errors <= 1e-12
    atom_ops = build_atom_operators(ir)
    first_name, first_blocks = next(iter(atom_ops.items()))
    U_const = np.eye(ir.n_ao, dtype=np.complex128)
    rec_exact = project_ao_operator_to_wannier(
        first_name,
        "atom",
        first_blocks,
        ks_train=ks_train,
        W_train=[U_const for _ in range(len(ks_train))],
        mesh=mesh,
        lattice_cols=ir.lattice,
        ks_offgrid=ks_off,
        W_offgrid=[U_const for _ in range(len(ks_off))],
    )
    assert rec_exact.operator_quality == "computed"
    assert rec_exact.projection_train_err is not None and rec_exact.projection_train_err <= 1e-10
    assert rec_exact.projection_offgrid_err is not None and rec_exact.projection_offgrid_err <= 1e-10

    # 2) Non-orthogonal Lowdin W(k) = S(k)^{-1/2}: verify off-grid error converges monotonically 4x4 -> 12x12 (< 1e-8)
    errs = []
    for m_n in (4, 12):
        mesh_f = [m_n, m_n, 1]
        ks_f = construct_kmesh(mesh_f)
        rec = project_ao_operator_to_wannier(
            first_name,
            "atom",
            first_blocks,
            ks_train=ks_f,
            W_train=[_lowdin_W(kf) for kf in ks_f],
            mesh=mesh_f,
            lattice_cols=ir.lattice,
            ks_offgrid=ks_off,
            W_offgrid=[_lowdin_W(kf) for kf in ks_off],
        )
        assert rec.operator_quality == "computed"
        assert rec.projection_train_err is not None and rec.projection_train_err < 1e-10
        assert rec.projection_offgrid_err is not None
        assert rec.r_truncation_edge_ratio is not None
        assert rec.provenance["dual_grid_verified"] is True
        errs.append(rec.projection_offgrid_err)
    assert errs[1] < errs[0] * 1e-4
    assert errs[1] < 1e-8


def test_spin_operators_all_modes_and_spn_roundtrip(tmp_path: Path):
    # 1) Spinless -> None / missing
    d_sl = write_deeph_v0(tmp_path / "sl", noncollinear_soc=False, collinear=False)
    ir_sl = DeepHAdapter.load(d_sl)
    ops_sl, mode_sl, _ = build_ao_spin_operators(ir_sl)
    assert ops_sl is None
    assert mode_sl == "missing"

    # 2) Collinear single-channel -> collinear_diagonal
    d_col = write_deeph_v0(tmp_path / "col", collinear=True)
    ir_col = DeepHAdapter.load(d_col)
    from physics.adapters.deeph import channel_inputs

    ir_up = channel_inputs(ir_col, "up")
    ops_up, mode_up, _ = build_ao_spin_operators(ir_up, spin_mode=SpinMode.COLLINEAR, collinear_channel="up")
    assert mode_up == "collinear_diagonal"
    assert ops_up is not None
    assert np.allclose(ops_up[2][(0, 0, 0)].toarray(), 0.5 * ir_up.S_R[(0, 0, 0)].toarray())
    assert np.max(np.abs(ops_up[0][(0, 0, 0)].toarray())) == 0.0

    # 3) Noncollinear SOC with spatial S(R) -> exact_ao_projected in DeepH [orb_up; orb_dn] ordering
    d_soc = write_deeph_v0(tmp_path / "soc", noncollinear_soc=True)
    ir_soc = DeepHAdapter.load(d_soc)
    ops_soc, mode_soc, meta_soc = build_ao_spin_operators(ir_soc)
    assert mode_soc == "exact_ao_projected"
    assert meta_soc["spin_independent_overlap"] is True
    assert ops_soc is not None
    up, dn = spin_indices(ir_soc.counts)
    sz0 = ops_soc[2][(0, 0, 0)].toarray()
    assert np.allclose(np.diag(sz0)[up], 0.5)
    assert np.allclose(np.diag(sz0)[dn], -0.5)

    # 4) Spin-dependent S(R) -> approx_spin_channel + compute_lowdin_spin_k check
    S_spdep = {r: m.copy() for r, m in ir_soc.S_R.items()}
    s0_mod = S_spdep[(0, 0, 0)].toarray()
    s0_mod[up[0], dn[0]] = 0.03
    s0_mod[dn[0], up[0]] = 0.03
    S_spdep[(0, 0, 0)] = sp.csc_matrix(s0_mod)
    ir_spdep = TightBindingIR(
        n_ao=ir_soc.n_ao,
        counts=ir_soc.counts,
        lattice=ir_soc.lattice,
        rlat=ir_soc.rlat,
        orbital_positions=ir_soc.orbital_positions,
        site_positions=ir_soc.site_positions,
        H_R=ir_soc.H_R,
        S_R=S_spdep,
        spinful=True,
        shells=ir_soc.shells,
    )
    ops_dep, mode_dep, _ = build_ao_spin_operators(ir_spdep, spin_mode=SpinMode.NONCOLLINEAR)
    assert mode_dep == "approx_spin_channel"
    assert ops_dep is not None
    lx, ly, lz = compute_lowdin_spin_k(ir_spdep.bloch_S(np.zeros(3)), ir_spdep.counts)
    assert np.allclose(lz, lz.conj().T)

    # 5) .spn export & read round-trip (both physics.operators and physics.wannier_io)
    rng = np.random.default_rng(11)
    nk, nb = 3, 4
    s_k_list = []
    for _ in range(nk):
        mats = []
        for _ax in range(3):
            a = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
            mats.append(0.5 * (a + a.conj().T))
        s_k_list.append(np.stack(mats, axis=0))

    spn_p1 = tmp_path / "test1.spn"
    write_spn(spn_p1, s_k_list, input_is_spin_half=True)
    _, nb_r, nk_r, s_rt = read_spn(spn_p1, return_spin_half=True)
    assert (nb_r, nk_r) == (nb, nk)
    assert np.allclose(s_rt, np.stack(s_k_list, axis=0), atol=1e-11)

    # Also verify Pauli factor-of-2 convention in wannier.export
    _, _, _, pauli_rt = read_wannier_spn(spn_p1, return_spin_half=False)
    assert np.allclose(pauli_rt, 2.0 * np.stack(s_k_list, axis=0), atol=1e-11)

    spn_p2 = tmp_path / "test2.spn"
    write_wannier_spn(spn_p2, s_k_list, input_is_spin_half=True)
    _, _, _, s_rt2 = read_wannier_spn(spn_p2, return_spin_half=True)
    assert np.allclose(s_rt2, np.stack(s_k_list, axis=0), atol=1e-11)


def test_subspace_and_moment_operators_with_provenance(tmp_path: Path):
    d = write_deeph_v1(tmp_path / "v1_ops", spinful=False)
    ir = DeepHAdapter.load(d)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)

    def _lowdin_W(kf: np.ndarray) -> np.ndarray:
        Sk = ir.bloch_S(kf, dense=True)
        ev, vec = np.linalg.eigh(0.5 * (Sk + Sk.conj().T))
        return vec @ np.diag(ev ** -0.5) @ vec.conj().T

    W_train = [_lowdin_W(k) for k in ks]

    # Atom operators partition-of-unity sum == S(R)
    atom_ops = build_atom_operators(ir)
    assert len(atom_ops) == 2
    sum_atom = sum((op[(0, 0, 0)] for op in atom_ops.values()), sp.csc_matrix((ir.n_ao, ir.n_ao), dtype=np.complex128))
    assert np.allclose(sum_atom.toarray(), ir.S_R[(0, 0, 0)].toarray(), atol=1e-12)

    # Orbital operators (s + p) partition-of-unity sum == S(R)
    orb_ops = build_orbital_operators(ir)
    assert set(orb_ops.keys()) == {"orbital:s", "orbital:p"}
    sum_orb = sum((op[(0, 0, 0)] for op in orb_ops.values()), sp.csc_matrix((ir.n_ao, ir.n_ao), dtype=np.complex128))
    assert np.allclose(sum_orb.toarray(), ir.S_R[(0, 0, 0)].toarray(), atol=1e-12)

    # Layer operators (along x since z is identical=7.0; split along axis=0 at 0.75)
    lay_ops = build_layer_operators(ir, axis=0, z_split=0.75, labels=("left", "right"))
    assert set(lay_ops.keys()) == {"layer:left", "layer:right"}

    # Sublattice operators
    sub_ops = build_sublattice_operators(ir, {"A": [0], "B": [1]})
    assert set(sub_ops.keys()) == {"sublattice:A", "sublattice:B"}

    # Symmetry operator (atom swap)
    U_swap = np.block([[np.zeros((4, 4)), np.eye(4)], [np.eye(4), np.zeros((4, 4))]])
    sym_op = build_symmetry_operator(ir, U_swap)
    rec_sym = project_ao_operator_to_wannier(
        "symmetry:swap", "symmetry", sym_op, ks_train=ks, W_train=W_train, mesh=mesh, lattice_cols=ir.lattice
    )
    assert rec_sym.kind == "symmetry"
    assert rec_sym.projection_train_err < 1e-10

    # Energy-weighted operator via ao_k_eval_fn
    ew_fn = build_energy_weighted_operator(ir, atom_ops[next(iter(atom_ops))])
    rec_ew = project_ao_operator_to_wannier(
        "energy_weighted:atom1",
        "energy_weighted",
        atom_ops[next(iter(atom_ops))],
        ks_train=ks,
        W_train=W_train,
        mesh=mesh,
        lattice_cols=ir.lattice,
        ao_k_eval_fn=ew_fn,
    )
    assert rec_ew.kind == "energy_weighted"
    assert rec_ew.projection_train_err < 1e-10

    # Orbital angular momentum operators: [Lx, Ly] = i Lz on p-shell at S=I
    L_ops, L_qual = build_orbital_moment_operators(ir)
    assert L_qual == "approximate"
    Lx0 = L_ops[0][(0, 0, 0)].toarray()
    Ly0 = L_ops[1][(0, 0, 0)].toarray()
    Lz0 = L_ops[2][(0, 0, 0)].toarray()
    # On atom 1 p-shell (indices 1:4) where S_R(0) == I, commutator [Lx, Ly] == i Lz!
    comm = Lx0[1:4, 1:4] @ Ly0[1:4, 1:4] - Ly0[1:4, 1:4] @ Lx0[1:4, 1:4]
    assert np.allclose(comm, 1j * Lz0[1:4, 1:4], atol=1e-12)

    # Covariant position operator
    m_km, _ = make_kane_mele_2d()
    cov_rec = build_covariant_position_operator(m_km)
    assert cov_rec is not None
    assert cov_rec.kind == "covariant"
    assert cov_rec.operator_quality == "computed"


def test_w90_bridge_jl_format_and_convention_parity(tmp_path: Path):
    """Verify Python hr/tb/spn I/O matches workflow/w90_bridge.jl exact format & Fourier conventions."""
    m, _ = make_kane_mele_2d(lam_so=0.12, lam_v=0.1, lam_r=0.04)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)
    interp = WannierInterpolator(m)
    H_k_list = [interp.bloch_H(kf[None, :])[0] for kf in ks]

    hr_path = tmp_path / "wannier90_hr.dat"
    cells, degs, H_R_w = write_wannier_hr(hr_path, H_k_list, ks, mesh, lattice_cols=m.lattice)

    # Replicate exact workflow/w90_bridge.jl:_eval_hr_eigs (L64-92) parser & summation
    lines = hr_path.read_text(encoding="utf-8").splitlines()
    nw_jl = int(lines[1].strip())
    nr_jl = int(lines[2].strip())
    deg_jl: list[int] = []
    idx = 3
    while len(deg_jl) < nr_jl:
        deg_jl.extend(int(x) for x in lines[idx].split())
        idx += 1
    assert nw_jl == m.num_wann
    assert nr_jl == len(cells)
    R_jl = np.zeros((nr_jl, 3), dtype=int)
    H_jl = np.zeros((nw_jl, nw_jl, nr_jl), dtype=np.complex128)
    for r in range(nr_jl):
        for _ in range(nw_jl * nw_jl):
            p = lines[idx].split()
            idx += 1
            R_jl[r] = [int(p[0]), int(p[1]), int(p[2])]
            m_i, n_i = int(p[3]) - 1, int(p[4]) - 1
            H_jl[m_i, n_i, r] = complex(float(p[5]), float(p[6])) / deg_jl[r]

    # Compare Python read_wannier_hr + eval_hr_bloch against Julia convention on off-grid points
    nw_py, R_py, deg_py, H_py = read_wannier_hr(hr_path)
    test_pts = np.array([[0.17, 0.29, 0.0], [0.33, 0.41, 0.0], [0.5, 0.0, 0.0]])
    eigs_py = eval_hr_bloch(R_py, deg_py, H_py, test_pts)
    for ik, kf in enumerate(test_pts):
        Hk_jl = np.zeros((nw_jl, nw_jl), dtype=np.complex128)
        for r in range(nr_jl):
            ph = np.exp(2j * np.pi * np.dot(R_jl[r], kf))
            Hk_jl += ph * H_jl[:, :, r]
        ev_jl = np.linalg.eigvalsh(0.5 * (Hk_jl + Hk_jl.conj().T))
        assert np.max(np.abs(eigs_py[ik] - ev_jl)) < 1e-12

    # Check tb.dat lattice row convention (w90_bridge.jl / WannierIO.read_w90_tbdat)
    tb_path = tmp_path / "wannier90_tb.dat"
    # Build minimal tb via WannierModel dump format
    A_rows = m.lattice_rows
    tb_lines = ["w90_bridge parity"]
    for i in range(3):
        tb_lines.append(f"{A_rows[i,0]:.15e} {A_rows[i,1]:.15e} {A_rows[i,2]:.15e}")
    tb_lines.extend([str(nw_py), str(len(R_py)), " ".join(str(int(d)) for d in deg_py)])
    for ir, rv in enumerate(R_py):
        tb_lines.extend(["", f"{rv[0]} {rv[1]} {rv[2]}"])
        for n_i in range(nw_py):
            for m_i in range(nw_py):
                v = H_py[ir, m_i, n_i]
                tb_lines.append(f"{m_i+1} {n_i+1} {v.real:.15e} {v.imag:.15e}")
    tb_path.write_text("\n".join(tb_lines) + "\n", encoding="utf-8")
    A_tb, _, _, nw_tb, R_tb, deg_tb, H_tb, _ = read_wannier_tb(tb_path)
    assert np.allclose(A_tb, m.lattice.T, atol=1e-12)
    eigs_tb = eval_hr_bloch(R_tb, deg_tb, H_tb, test_pts)
    assert np.max(np.abs(eigs_tb - eigs_py)) < 1e-12


def test_exact_overlaps_h5_dense_and_csr_loader_parity(tmp_path: Path):
    """Verify load_exact_overlaps_h5 loads both dense and CSR exact_overlaps.h5 cleanly with identical I_R and R_pos."""
    from physics.adapters.deeph import load_exact_overlaps_h5

    v1_dir = write_deeph_v1(tmp_path / "v1_in", spinful=False, include_position_matrix=False)
    ir = DeepHAdapter.load(v1_dir)
    assert ir.R_pos is None

    b_arr = np.asarray([0.25 * ir.rlat[:, 0], 0.25 * ir.rlat[:, 1]], dtype=np.float64)
    rs = sorted(ir.S_R.keys())
    nb, nr, n_ao = len(b_arr), len(rs), ir.n_ao

    I_re = np.zeros((nb, nr, n_ao, n_ao), dtype=np.float64)
    I_im = np.zeros((nb, nr, n_ao, n_ao), dtype=np.float64)
    X_arr = np.zeros((3, nr, n_ao, n_ao), dtype=np.float64)
    for ir_idx, r in enumerate(rs):
        s_blk = ir.S_R[r].toarray().real
        r_cart = ir.lattice @ np.asarray(r, dtype=np.float64)
        mid = 0.5 * (ir.orbital_positions.T[:, None, :] + (ir.orbital_positions.T + r_cart[None, :])[None, :, :])
        for ib, bv in enumerate(b_arr):
            mat = np.exp(-1j * (mid @ bv)) * s_blk
            I_re[ib, ir_idx] = mat.real
            I_im[ib, ir_idx] = mat.imag
        if r == (0, 0, 0):
            for ax in range(3):
                X_arr[ax, ir_idx] = np.diag(ir.orbital_positions[ax])

    ex_dense = tmp_path / "exact_dense.h5"
    with h5py.File(ex_dense, "w") as f:
        f["R"] = np.asarray(rs, dtype=np.int64)
        f["b"] = b_arr
        f["I_re"] = I_re
        f["I_im"] = I_im
        f["X"] = X_arr
        f["report_json"] = json.dumps({"counts": ir.counts, "format": "dense"})

    d_dense = load_exact_overlaps_h5(ex_dense, counts=ir.counts, spinful=False)
    assert np.allclose(d_dense["b_vectors"], b_arr)
    assert d_dense["R_pos"] is not None

    ex_csr = tmp_path / "exact_csr.h5"
    pairs, bounds, shapes = [], [0], []
    ire_chunks, iim_chunks, x_chunks = [], [], []
    starts = np.cumsum([0] + ir.counts)
    for ir_idx, r in enumerate(rs):
        for i, ci in enumerate(ir.counts):
            for j, cj in enumerate(ir.counts):
                pairs.append([r[0], r[1], r[2], i, j])
                shapes.append([ci, cj])
                bounds.append(bounds[-1] + ci * cj)
                sl_i = slice(int(starts[i]), int(starts[i + 1]))
                sl_j = slice(int(starts[j]), int(starts[j + 1]))
                ire_chunks.append(I_re[:, ir_idx, sl_i, sl_j].reshape(nb, ci * cj))
                iim_chunks.append(I_im[:, ir_idx, sl_i, sl_j].reshape(nb, ci * cj))
                x_chunks.append(X_arr[:, ir_idx, sl_i, sl_j].reshape(3, ci * cj))
    with h5py.File(ex_csr, "w") as f:
        f["b"] = b_arr
        f["atom_pairs"] = np.asarray(pairs, dtype=np.int64)
        f["chunk_boundaries"] = np.asarray(bounds, dtype=np.int64)
        f["chunk_shapes"] = np.asarray(shapes, dtype=np.int64)
        f["I_entries_re"] = np.concatenate(ire_chunks, axis=1)
        f["I_entries_im"] = np.concatenate(iim_chunks, axis=1)
        f["X_entries"] = np.concatenate(x_chunks, axis=1)
        f["report_json"] = json.dumps({"counts": ir.counts, "format": "csr"})

    d_csr = load_exact_overlaps_h5(ex_csr, counts=ir.counts, spinful=False)
    assert np.allclose(d_csr["b_vectors"], b_arr)
    for ax in range(3):
        for r in rs:
            assert np.allclose(d_dense["R_pos"][ax][r].toarray(), d_csr["R_pos"][ax][r].toarray(), atol=1e-12)
    for ib in range(nb):
        for r in rs:
            assert np.allclose(d_dense["I_R"][ib][r].toarray(), d_csr["I_R"][ib][r].toarray(), atol=1e-12)


def test_from_tight_binding_ir_guards_large_dense_ao_oom(tmp_path: Path):
    """Verify WannierModel.from_tight_binding_ir refuses dense allocation on large AO supercells."""
    from scipy.sparse import csr_matrix
    from physics.ir import AWError, TightBindingIR

    n_big = 145132
    zero_sp = csr_matrix((n_big, n_big), dtype=np.complex128).tocsc()
    ir_big = TightBindingIR(
        n_ao=n_big,
        counts=[n_big],
        lattice=np.eye(3) * 100.0,
        rlat=np.eye(3) * (2 * np.pi / 100.0),
        orbital_positions=np.zeros((3, n_big), dtype=np.float64),
        site_positions=np.zeros((3, 1), dtype=np.float64),
        H_R={(0, 0, 0): zero_sp},
        S_R={(0, 0, 0): zero_sp},
        spinful=False,
        orthogonal_basis=False,
        fermi_energy_eV=0.0,
        source_format="deeph_pack",
    )
    with pytest.raises(AWError) as exc_info:
        WannierModel.from_tight_binding_ir(ir_big)
    msg = str(exc_info.value)
    assert "Refusing dense AO conversion" in msg
    assert "verify_large_ao_kpath.jl" in msg
