"""Numerical & physical fidelity tests for Wannier core and multi-dimensional Evaluator."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la

from aw_next.adapters.deeph import DeepHAdapter
from aw_next.backends.eigensolver import DenseScipyBackend
from aw_next.ir import EvaluationConfig
from aw_next.metrics import Evaluator, compute_orbital_character_overlap_error, match_states
from aw_next.wannier.export import (
    compute_ws_cells,
    eval_hr_bloch,
    read_wannier_hr,
    verify_hr_roundtrip,
    write_centres_xyz,
    write_wannier_hr,
    write_wannier_tb,
)
from aw_next.wannier.init import pdwf_init, scdm_init, select_pdwf_projector_sets
from aw_next.wannier.kmesh import build_kpoints, clamp_overlaps, compute_b_stencil, construct_kmesh
from aw_next.wannier.optimize import optimize_damped_smv, optimize_joint_manifold, optimize_mlwf
from aw_next.wannier.spread import (
    compute_spread_and_grad,
    per_orbital_spreads,
    project_stiefel_tangent,
    retract_stiefel,
)
from tests.fixtures import write_deeph_v0, write_deeph_v1


def test_b_stencils_1d_2d_3d_completeness() -> None:
    # 1D
    rlat_1d = np.diag([2 * np.pi / 4.0, 2 * np.pi / 20.0, 2 * np.pi / 20.0])
    b1, w1 = compute_b_stencil([6, 1, 1], rlat_1d)
    chk1 = sum(w * np.outer(b, b) for b, w in zip(b1, w1))
    assert np.allclose(chk1, np.diag([1.0, 0.0, 0.0]), atol=1e-10)

    # 2D non-orthogonal (hexagonal)
    a = 3.2
    lat_hex = np.array([[a, 0.5 * a, 0.0], [0.0, np.sqrt(3) * 0.5 * a, 0.0], [0.0, 0.0, 20.0]])
    rlat_hex = 2 * np.pi * np.linalg.inv(lat_hex).T
    b2, w2 = compute_b_stencil([4, 4, 1], rlat_hex)
    assert np.all(w2 >= -1e-12)
    chk2 = sum(w * np.outer(b, b) for b, w in zip(b2, w2))
    assert np.allclose(chk2[:2, :2], np.eye(2), atol=1e-10)

    # 3D skewed FCC-like
    lat_fcc = 2.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    rlat_fcc = 2 * np.pi * np.linalg.inv(lat_fcc).T
    b3, w3 = compute_b_stencil([4, 4, 4], rlat_fcc)
    assert np.all(w3 >= 0.0)
    chk3 = sum(w * np.outer(b, b) for b, w in zip(b3, w3))
    assert np.allclose(chk3, np.eye(3), atol=1e-8)


@pytest.mark.parametrize("spread_form", ["standard", "log"])
def test_spread_analytical_gradient_fd_parity(tmp_path: Path, spread_form: str) -> None:
    d = write_deeph_v0(tmp_path / f"v0_{spread_form}")
    ir = DeepHAdapter.load(d)
    mesh = [3, 3, 1]
    ks = construct_kmesh(mesh)
    backend = DenseScipyBackend()
    C_list = []
    for k in ks:
        res = backend.solve_k(ir.bloch_H(k), ir.bloch_S(k), ir.fermi_energy_eV, 6)
        C_list.append(res.vectors)
    kpts = build_kpoints(mesh, ir.rlat, C_list, ir.S_R, ir.orbital_positions)
    kpts, _, _ = clamp_overlaps(kpts, apply=True)

    rng = np.random.default_rng(123)
    nb, nw, nk = 6, 4, len(ks)
    U0 = retract_stiefel(rng.normal(size=(nb, nw, nk)) + 1j * rng.normal(size=(nb, nw, nk)))
    val, grad = compute_spread_and_grad(kpts, U0, spread_form=spread_form, need_grad=True)
    assert grad is not None
    grad_tan = project_stiefel_tangent(grad, U0)

    # Test along random tangent direction on Stiefel manifold
    dU_raw = rng.normal(size=(nb, nw, nk)) + 1j * rng.normal(size=(nb, nw, nk))
    dU = project_stiefel_tangent(dU_raw, U0)
    dU /= np.linalg.norm(dU)

    eps = 1e-6
    U_plus = retract_stiefel(U0 + eps * dU)
    U_minus = retract_stiefel(U0 - eps * dU)
    f_plus, _ = compute_spread_and_grad(kpts, U_plus, spread_form=spread_form, need_grad=False)
    f_minus, _ = compute_spread_and_grad(kpts, U_minus, spread_form=spread_form, need_grad=False)
    fd_deriv = (f_plus - f_minus) / (2.0 * eps)
    ana_deriv = float(np.sum(np.real(np.conj(grad_tan) * dU)))
    assert abs(fd_deriv - ana_deriv) < 1e-5


def test_frozen_exactness_entangled_disentanglement_and_hr_roundtrip(tmp_path: Path) -> None:
    d = write_deeph_v0(tmp_path / "entangled", entangled=True)
    ir = DeepHAdapter.load(d)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)
    backend = DenseScipyBackend()
    E_list, C_list, S_list = [], [], []
    for k in ks:
        Sk = ir.bloch_S(k)
        res = backend.solve_k(ir.bloch_H(k), Sk, 0.0, ir.n_ao)
        E_list.append(res.energies)
        C_list.append(res.vectors)
        S_list.append(Sk)

    kpts = build_kpoints(mesh, ir.rlat, C_list, ir.S_R, ir.orbital_positions)
    kpts, _, _ = clamp_overlaps(kpts, apply=True)

    # Freeze bands inside [-1.0, 1.0] around Ef=0.0, nw=5 < nb=8
    nw = 5
    frozen_ids = [[int(i) for i in np.where((e >= -1.0) & (e <= 1.0))[0]] for e in E_list]
    frozen_ids = [f[:nw] if len(f) > nw else f for f in frozen_ids]
    target_ids = [list(f) for f in frozen_ids]

    U_init, _ = scdm_init(E_list, C_list, S_list, nw, kernel="gaussian", mu=0.0, sigma=2.5, basis="lowdin", frozen_ids=frozen_ids, fermi=0.0)
    for k in range(len(ks)):
        Uk = U_init[k]
        assert la.norm(Uk.conj().T @ Uk - np.eye(nw)) <= 1e-8
        if frozen_ids[k]:
            Fk = np.eye(ir.n_ao, dtype=np.complex128)[:, frozen_ids[k]]
            assert la.norm((np.eye(ir.n_ao) - Uk @ Uk.conj().T) @ Fk) <= 1e-8

    om_init, _, _, _, _ = per_orbital_spreads(kpts, np.stack(U_init, axis=2), spread_form="standard")

    # Joint manifold disentanglement + spread minimization
    U_joint, stats_j = optimize_joint_manifold(
        kpts, U_init, frozen_ids, target_ids, energies=E_list, spread_form="log", iterations=120, optimizer="cg"
    )
    om_joint, _, _, _, _ = per_orbital_spreads(kpts, np.stack(U_joint, axis=2), spread_form="standard")
    assert om_joint < om_init
    for k in range(len(ks)):
        Uk = U_joint[k]
        assert la.norm(Uk.conj().T @ Uk - np.eye(nw)) <= 1e-8
        if frozen_ids[k]:
            Fk = np.eye(ir.n_ao, dtype=np.complex128)[:, frozen_ids[k]]
            assert la.norm((np.eye(ir.n_ao) - Uk @ Uk.conj().T) @ Fk) <= 1e-8

    # Damped SMV + L-BFGS MLWF also succeed
    U_smv, _ = optimize_damped_smv(kpts, U_init, frozen_ids, target_ids, energies=E_list, iterations=20)
    U_lbfgs, _ = optimize_mlwf(kpts, U_smv, optimizer="lbfgs", iterations=40)
    assert len(U_lbfgs) == len(ks)

    # Export hr.dat & verify Hermiticity and roundtrip eigenvalue parity < 1e-8 eV
    H_k_list = [0.5 * (u.conj().T @ np.diag(e) @ u + (u.conj().T @ np.diag(e) @ u).conj().T) for u, e in zip(U_joint, E_list)]
    hr_path = tmp_path / "wannier90_hr.dat"
    cells, degs, H_R = write_wannier_hr(hr_path, H_k_list, ks, mesh, lattice_cols=ir.lattice)
    assert abs(sum(1.0 / d_val for d_val in degs) - len(ks)) < 1e-9
    rt_diff = verify_hr_roundtrip(hr_path, H_k_list, ks)
    assert rt_diff < 1e-8

    _, R_rd, _, H_rd = read_wannier_hr(hr_path)
    idx_map = {tuple(r): i for i, r in enumerate(R_rd)}
    for r, idx in idx_map.items():
        nr = (-r[0], -r[1], -r[2])
        assert np.allclose(H_rd[idx], H_rd[idx_map[nr]].conj().T, atol=1e-10)


def test_pdwf_shells_tb_position_and_evaluator(tmp_path: Path) -> None:
    d_v1 = write_deeph_v1(tmp_path / "v1", include_position_matrix=True)
    ir = DeepHAdapter.load(d_v1)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)
    backend = DenseScipyBackend()
    E_list, C_list, S_list = [], [], []
    for k in ks:
        Sk = ir.bloch_S(k)
        res = backend.solve_k(ir.bloch_H(k), Sk, ir.fermi_energy_eV, ir.n_ao)
        E_list.append(res.energies)
        C_list.append(res.vectors)
        S_list.append(Sk)

    target_ids = [[0, 1, 2, 3] for _ in ks]
    psets = select_pdwf_projector_sets(ir.shells, E_list, C_list, S_list, target_ids, min_nw=4, max_nw=8)
    assert psets and len(psets[0]) >= 4
    U_pdwf, frz_p, _, aud_p = pdwf_init(E_list, C_list, S_list, psets[0], mandatory_frozen_ids=target_ids)
    assert aud_p["method"] == "pdwf"
    assert len(U_pdwf) == len(ks)

    kpts = build_kpoints(mesh, ir.rlat, C_list, ir.S_R, ir.orbital_positions)
    H_k_list = [u.conj().T @ np.diag(e) @ u for u, e in zip(U_pdwf, E_list)]
    hr_path = tmp_path / "wannier90_hr.dat"
    cells, degs, H_R = write_wannier_hr(hr_path, H_k_list, ks, mesh, lattice_cols=ir.lattice)
    pos_q = write_wannier_tb(
        tmp_path / "wannier90_tb.dat",
        ir.lattice,
        cells,
        degs,
        H_R,
        ks,
        C_list,
        U_pdwf,
        S_list,
        kpts,
        R_pos=ir.R_pos,
    )
    assert pos_q == "exact"

    pos_q_fd = write_wannier_tb(
        tmp_path / "wannier90_tb_fd.dat",
        ir.lattice,
        cells,
        degs,
        H_R,
        ks,
        C_list,
        U_pdwf,
        S_list,
        kpts,
        R_pos=None,
    )
    assert pos_q_fd == "finite_diff_fallback"
    write_centres_xyz(tmp_path / "wannier90_centres.xyz", C_list, U_pdwf, S_list, ir.orbital_positions)

    # Evaluator constrained matching & multi-dimensional metrics
    delta = np.array([[0.01, 0.50], [0.02, 0.03]])
    ii_unc, jj_unc = match_states(delta, None)
    ii_con, jj_con = match_states(delta, 50.0)
    assert len(ii_unc) == 2 and len(ii_con) == 2

    delta2 = np.array([[0.01, 2.0], [2.0, 2.0]])
    ii_c2, jj_c2 = match_states(delta2, 50.0)
    assert len(ii_c2) == 1 and ii_c2[0] == 0 and jj_c2[0] == 0

    ev_cfg = EvaluationConfig(weighting="gaussian", sigma_eV=1.0, max_match_delta_meV=200.0)
    ev = Evaluator(ev_cfg)
    C_dft_t = [C_list[k][:, target_ids[k]] for k in range(len(ks))]
    W_wann = [C_list[k] @ U_pdwf[k] for k in range(len(ks))]
    orb_err = compute_orbital_character_overlap_error(C_dft_t, W_wann, S_list)
    assert orb_err is not None and orb_err < 1e-10

    ref_targets = [[float(e[i]) for i in range(4)] for e in E_list]
    m = ev.evaluate(
        points=ks,
        ref_targets=ref_targets,
        hr_path=hr_path,
        lattice_rows=ir.lattice_rows,
        true_ef=ir.fermi_energy_eV,
        ref_full=[e.tolist() for e in E_list],
        evaluation_set="holdout",
        spread_stats={"spread_mean": 0.5, "spread_max": 0.8, "omega_total": 2.0, "omega_i": 1.2, "omega_tilde": 0.8},
        orbital_char_err=orb_err,
        hr_roundtrip_max_diff_eV=1e-12,
        position_operator_quality=pos_q,
    )
    assert m["target_rms_meV"] < 1e-8
    assert m["eta2_meV"] < 1e-8
    assert m["ghosts_total"] == 0
    assert m["edge_to_origin_ratio"] >= 0.0
    assert m["position_operator_quality"] == "exact"


def test_squared_cost_breaks_absolute_tie_and_max_cardinality() -> None:
    # From feat/six-metrics-1212: target=[0, 10 meV], wann=[20, 30 meV].
    # Both (0->0, 1->1) and (0->1, 1->0) have equal L1 sum 40 meV,
    # but squared cost strictly selects (0->0, 1->1) with max error 20 meV.
    delta = np.subtract.outer(np.array([0.0, 0.01]), np.array([0.02, 0.03]))
    for limit in (None, 100.0):
        ii, jj = match_states(delta, limit)
        assert list(ii) == [0, 1] and list(jj) == [0, 1]
        assert np.isclose(np.max(np.abs(delta[ii, jj])) * 1000.0, 20.0)

    # Maximum valid cardinality under tight cutoff 5 meV
    delta_card = np.subtract.outer(np.array([0.0, 0.005]), np.array([0.004, 0.009]))
    ii_c, jj_c = match_states(delta_card, 5.0)
    assert len(ii_c) == 2


def test_pdwf_gauge_alignment_invariance_and_semicore_exclusion(tmp_path: Path) -> None:
    from aw_next.wannier.init import detect_semicore_exclusion
    from aw_next.wannier.spread import per_orbital_spreads

    d_v1 = write_deeph_v1(tmp_path / "v1_pdwf")
    ir = DeepHAdapter.load(d_v1)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)
    backend = DenseScipyBackend()
    E_list, C_list, S_list = [], [], []
    for k in ks:
        Sk = ir.bloch_S(k)
        res = backend.solve_k(ir.bloch_H(k), Sk, ir.fermi_energy_eV, ir.n_ao)
        E_list.append(res.energies)
        C_list.append(res.vectors)
        S_list.append(Sk)

    target_ids = [[0, 1, 2, 3] for _ in ks]
    psets = select_pdwf_projector_sets(ir.shells, E_list, C_list, S_list, target_ids, min_nw=4, max_nw=8)
    assert psets

    # Apply independent random U(1) gauge phases to every Bloch eigenstate at every k-point
    rng = np.random.default_rng(20261212)
    C_rand = [C * np.exp(1j * rng.uniform(-np.pi, np.pi, size=C.shape[1]))[None, :] for C in C_list]

    U_orig, _, _, _ = pdwf_init(E_list, C_list, S_list, psets[0], mandatory_frozen_ids=target_ids)
    U_rand, _, _, _ = pdwf_init(E_list, C_rand, S_list, psets[0], mandatory_frozen_ids=target_ids)

    kpts_orig = build_kpoints(mesh, ir.rlat, C_list, ir.S_R, ir.orbital_positions)
    kpts_rand = build_kpoints(mesh, ir.rlat, C_rand, ir.S_R, ir.orbital_positions)
    om_orig, _, _, _, sp_orig = per_orbital_spreads(kpts_orig, np.stack(U_orig, axis=2), spread_form="standard")
    om_rand, _, _, _, sp_rand = per_orbital_spreads(kpts_rand, np.stack(U_rand, axis=2), spread_form="standard")

    # Smooth Lowdin gauge alignment must make initial spread completely invariant to Bloch phases
    assert abs(om_orig - om_rand) < 1e-10
    assert float(np.mean(sp_rand)) < 5.0

    # Deep semicore exclusion: 2 semicore bands at -40 eV separated by > 6 eV gap from target bands
    E_semi = [np.array([-42.0, -40.0, -4.0, -2.0, -1.0, 1.0, 2.0, 3.0]) for _ in range(4)]
    t_semi = [[3, 4, 5] for _ in range(4)]
    act, cutoff, n_excl = detect_semicore_exclusion(E_semi, t_semi, gap_threshold_eV=6.0)
    assert n_excl == 2
    assert cutoff is not None and -40.0 < cutoff < -4.0
    assert all(a == [2, 3, 4, 5, 6, 7] for a in act)


def test_candidate_rank_key_rejects_stalled_exploded_models() -> None:
    from aw_next.search import CandidateResult, CandidateSpec

    def _mk(cid: str, nw: int, rms: float, ghosts: int, spread: float, stop: str, iters: int) -> CandidateResult:
        return CandidateResult(
            spec=CandidateSpec(candidate_id=cid, init_method="scdm", num_wann=nw),
            rung=0,
            budget_iters=30,
            frames=[],
            H_k_list=[],
            selection_rms_meV=rms,
            selection_unmatched=0,
            selection_ghosts=ghosts,
            spread_mean=spread,
            spread_max=spread * 1.2,
            omega_total=spread * nw,
            omega_i=spread * nw * 0.5,
            omega_tilde=spread * nw * 0.5,
            orbital_char_err=0.0,
            opt_stats={"stop_reason": stop, "iterations": iters},
        )

    exploded = _mk("bad_pdwf", 18, 774.0, 4, 112.0, "linesearch_stalled", 1)
    healthy = _mk("good_scdm", 8, 21.0, 10, 5.2, "iteration_limit", 30)
    passing = _mk("pass_model", 11, 3.5, 0, 2.1, "g_tol", 80)

    assert passing.rank_key(5.0, 0) < healthy.rank_key(5.0, 0) < exploded.rank_key(5.0, 0)


def test_hamiltonian_smoothness_gradient_fd_parity(tmp_path: Path) -> None:
    from aw_next.wannier.spread import compute_hamiltonian_smoothness_and_grad, retract_stiefel

    d_v0 = write_deeph_v0(tmp_path / "v0_jh", entangled=True)
    ir = DeepHAdapter.load(d_v0)
    mesh = [4, 4, 1]
    ks = construct_kmesh(mesh)
    be = DenseScipyBackend()
    E_list, C_list = [], []
    for k in ks:
        Sk = ir.bloch_S(k)
        res = be.solve_k(ir.bloch_H(k), Sk, ir.fermi_energy_eV, ir.n_ao)
        E_list.append(res.energies)
        C_list.append(res.vectors)
    kpts = build_kpoints(mesh, ir.rlat, C_list, ir.S_R, ir.orbital_positions)

    rng = np.random.default_rng(20261213)
    nb, nw, nk = ir.n_ao, 4, len(ks)
    X0 = retract_stiefel(rng.normal(size=(nb, nw, nk)) + 1j * rng.normal(size=(nb, nw, nk)))
    val, G = compute_hamiltonian_smoothness_and_grad(kpts, X0, E_list, scale_eV=4.0, need_grad=True)
    assert G is not None and val > 0.0

    # Central finite-difference directional derivative check along random complex perturbation
    dX = rng.normal(size=(nb, nw, nk)) + 1j * rng.normal(size=(nb, nw, nk))
    dX /= np.linalg.norm(dX)
    eps = 1e-6
    vp, _ = compute_hamiltonian_smoothness_and_grad(kpts, X0 + eps * dX, E_list, scale_eV=4.0, need_grad=False)
    vm, _ = compute_hamiltonian_smoothness_and_grad(kpts, X0 - eps * dX, E_list, scale_eV=4.0, need_grad=False)
    fd_dir = (vp - vm) / (2.0 * eps)
    ana_dir = float(np.sum(np.real(np.conj(G) * dX)))
    assert abs(fd_dir - ana_dir) / max(1.0, abs(ana_dir)) < 1e-6


def test_trs_kramers_gate_and_early_stop(tmp_path: Path) -> None:
    from aw_next.pipeline import build_command
    from aw_next.search import CandidateResult, CandidateSpec

    def _mk_soc(cid: str, rms: float, kramers_meV: float) -> CandidateResult:
        return CandidateResult(
            spec=CandidateSpec(candidate_id=cid, init_method="scdm", num_wann=14),
            rung=1,
            budget_iters=200,
            frames=[],
            H_k_list=[],
            selection_rms_meV=rms,
            selection_unmatched=0,
            selection_ghosts=0,
            spread_mean=1.0,
            spread_max=1.5,
            omega_total=14.0,
            omega_i=10.0,
            omega_tilde=4.0,
            orbital_char_err=0.0,
            opt_stats={"stop_reason": "g_tol", "iterations": 50},
            selection_kramers_meV=kramers_meV,
        )

    broken_trs = _mk_soc("broken_trs", rms=1.5, kramers_meV=82.0)
    exact_trs = _mk_soc("exact_trs", rms=3.0, kramers_meV=1e-6)
    # Without TRS enforcement lower RMS wins; with TRS enforcement Kramers-exact Tier 0 strictly wins
    assert broken_trs.rank_key(5.0, 0, trs_enforce=False) < exact_trs.rank_key(5.0, 0, trs_enforce=False)
    assert exact_trs.rank_key(5.0, 0, trs_enforce=True, kramers_tol_meV=2.0) < broken_trs.rank_key(
        5.0, 0, trs_enforce=True, kramers_tol_meV=2.0
    )

    # Isolated fast-path early stop evaluates fewer candidates than full search with equal passing accuracy
    d_v0 = write_deeph_v0(tmp_path / "v0_fast")
    rc_fast, rep_fast = build_command(
        d_v0,
        tmp_path / "out_fast",
        auto_target=True,
        cli_overrides={"auto_target": True, "auto_target_mode": "valence", "kmesh": [6, 6, 1], "tolerance_meV": 5.0, "search_early_stop": True},
    )
    rc_full, rep_full = build_command(
        d_v0,
        tmp_path / "out_full",
        auto_target=True,
        cli_overrides={"auto_target": True, "auto_target_mode": "valence", "kmesh": [6, 6, 1], "tolerance_meV": 5.0, "search_early_stop": False},
    )
    assert rc_fast == 0 and rc_full == 0
    assert rep_fast["search_candidates_evaluated"] < rep_full["search_candidates_evaluated"]
    assert rep_fast["target_rms_meV"] < 1.0
