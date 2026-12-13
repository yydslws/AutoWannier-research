"""P0 regression tests covering every R1 defect in tools/physics_check.py and aw_next.metrics."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from aw_next.analytical_models import (
    make_flat_band_toy,
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_nonorthogonal_toy,
    make_parabolic_anisotropic_model,
    make_qwz_2d,
)
from aw_next.constants import CONVENTIONS, HBAR2_OVER_M0
from aw_next.interpolation import WannierInterpolator, generate_high_symmetry_kpath, generate_trims
from aw_next.ir import AWError, SpinMode
from aw_next.metrics import fhs_chern_2d, kubo_berry_z, run_physics_check, wilson_loop_z2_2d
from aw_next.model import WannierModel
from aw_next.status import STATUS_VALUES, PropertyStatus, aggregate_status


def _write_tb_from_model(
    out_dir: Path,
    model: WannierModel,
    *,
    write_pos: bool = True,
    zero_pos: bool = False,
    truncate_pos: bool = False,
    write_report: bool = True,
    report_extra: dict | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    A_rows = model.lattice_rows
    lines = ["synthetic tb model"]
    for i in range(3):
        lines.append(f" {A_rows[i, 0]:.10f} {A_rows[i, 1]:.10f} {A_rows[i, 2]:.10f}")
    lines.append(str(model.num_wann))
    lines.append(str(len(model.R)))
    lines.append(" ".join(str(int(d)) for d in model.deg))
    for ir, r in enumerate(model.R):
        lines.append("")
        lines.append(f" {int(r[0])} {int(r[1])} {int(r[2])}")
        for m in range(model.num_wann):
            for n in range(model.num_wann):
                v = model.H_R[ir, m, n]
                lines.append(f" {m + 1} {n + 1} {v.real:.12e} {v.imag:.12e}")
    if write_pos:
        n_pos_r = max(1, len(model.R) - 1) if truncate_pos else len(model.R)
        for ir in range(n_pos_r):
            r = model.R[ir]
            lines.append("")
            lines.append(f" {int(r[0])} {int(r[1])} {int(r[2])}")
            for m in range(model.num_wann):
                for n in range(model.num_wann):
                    if zero_pos or model.r_R is None:
                        rx = ry = rz = 0j
                    else:
                        rx, ry, rz = model.r_R[ir, 0, m, n], model.r_R[ir, 1, m, n], model.r_R[ir, 2, m, n]
                    lines.append(
                        f" {m + 1} {n + 1} {rx.real:.12e} {rx.imag:.12e} "
                        f"{ry.real:.12e} {ry.imag:.12e} {rz.real:.12e} {rz.imag:.12e}"
                    )
    (out_dir / "wannier90_tb.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if write_report:
        rep: dict = {"spin_mode": model.spin_mode.value}
        if model.fermi_energy_eV is not None:
            rep["fermi_energy_eV"] = model.fermi_energy_eV
        if model.position_operator_mode != "missing" and not zero_pos:
            rep["position_operator_mode"] = model.position_operator_mode
        if report_extra:
            rep.update(report_extra)
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return out_dir


def test_incomplete_and_zero_pos_never_computed(tmp_path: Path):
    m, _ = make_haldane_2d(M=1.0, t2=0.2)

    # 1) Truncated position block -> explicit parse failure
    d_trunc = tmp_path / "trunc"
    _write_tb_from_model(d_trunc, m, write_pos=True, truncate_pos=True)
    with pytest.raises(AWError):
        WannierModel.from_tb_dat(d_trunc / "wannier90_tb.dat")

    # 2) Omitted position block -> r_R is None, operator_quality == missing_operators
    d_no_pos = tmp_path / "no_pos"
    _write_tb_from_model(d_no_pos, m, write_pos=False)
    m_loaded = WannierModel.from_tb_dat(d_no_pos / "wannier90_tb.dat")
    assert m_loaded.r_R is None
    assert m_loaded.position_operator_mode == "missing"

    # 3) All-zero position block -> r_R is None, never treated as computed
    d_zero = tmp_path / "zero_pos"
    _write_tb_from_model(d_zero, m, write_pos=True, zero_pos=True)
    m_zero = WannierModel.from_tb_dat(d_zero / "wannier90_tb.dat")
    assert m_zero.r_R is None
    assert m_zero.position_operator_mode == "missing"

    res = run_physics_check(d_zero, kgrid=18)
    assert res["position_operator_mode"] == "missing"
    assert res["berry_2d"]["status"]["operator_quality"] == "missing_operators"
    assert res["berry_2d"]["Omega_z_K_full_TB_A2"] is None
    assert res["summary_status"]["operator_quality"] == "missing_operators"

    # Legacy kubo_berry_z also refuses all-zero pos without explicit TB diagonal flag
    om_tot, om_dd = kubo_berry_z(
        np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]),
        1,
        m.lattice_rows,
        m.R,
        m.deg,
        m.H_R,
        np.zeros((len(m.R), 3, 2, 2), dtype=np.complex128),
    )
    assert om_tot is None
    assert np.isfinite(om_dd)


def test_missing_fermi_energy_never_defaults_to_zero(tmp_path: Path):
    m, _ = make_haldane_2d(M=1.0, t2=0.2)
    # Shift onsite energy by -4.14 eV so 0.0 eV would be completely wrong
    m_shifted = WannierModel.from_analytical(
        name="shifted_haldane",
        lattice_cols=m.lattice,
        R=m.R,
        H_R=m.H_R - 4.14 * np.eye(2)[None, :, :] * (np.all(m.R == 0, axis=1)[:, None, None]),
        r_R=m.r_R,
        fermi_energy_eV=None,
        spin_mode=SpinMode.SPINLESS,
    )
    d = tmp_path / "no_ef"
    _write_tb_from_model(d, m_shifted, write_report=False)
    loaded = WannierModel.from_wannier_dir(d)
    assert loaded.fermi_energy_eV is None

    with pytest.raises(AWError, match="fermi_energy_eV"):
        run_physics_check(d, kgrid=18)

    res = run_physics_check(d, kgrid=18, fermi_energy_eV=-4.14)
    assert res["fermi_energy_eV"] == pytest.approx(-4.14)
    assert res["electronic_phase"] == "insulator_or_semiconductor"


def test_dimension_detection_ignores_kmesh_111_and_avoids_nan(tmp_path: Path):
    # 0D molecule (only R=(0,0,0)) with report kmesh=[1,1,1]
    lat0 = np.diag([15.0, 15.0, 15.0])
    R0 = np.array([[0, 0, 0]], dtype=np.int64)
    H0 = np.array([[[-1.0, 0.2], [0.2, 1.0]]], dtype=np.complex128)
    m0 = WannierModel.from_analytical(name="mol0d", lattice_cols=lat0, R=R0, H_R=H0, fermi_energy_eV=0.0)
    assert m0.dimension == 0
    d0 = tmp_path / "d0"
    _write_tb_from_model(d0, m0, report_extra={"kmesh": [1, 1, 1]})
    res0 = run_physics_check(d0)
    assert res0["dimension"] == 0
    assert res0["electronic_phase"] == "zero_dimensional_or_gamma_only"
    assert res0["zero_dim"]["homo_lumo_gap_eV"] == pytest.approx(2.0 * math.sqrt(1.0 + 0.04), abs=1e-4)

    # 1D chain along y-axis with report kmesh=[1,1,1]
    lat1 = np.diag([20.0, 3.0, 20.0])
    R1 = np.array([[0, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    H1 = np.array([[[0.0]], [[-1.0]], [[-1.0]]], dtype=np.complex128)
    m1 = WannierModel.from_analytical(name="chain1d_y", lattice_cols=lat1, R=R1, H_R=H1, fermi_energy_eV=0.0)
    assert m1.dimension == 1
    assert m1.periodic_axes == (False, True, False)
    d1 = tmp_path / "d1"
    _write_tb_from_model(d1, m1, report_extra={"kmesh": [1, 1, 1]})
    res1 = run_physics_check(d1, kgrid=200)
    assert res1["dimension"] == 1
    assert res1["periodic_axes"] == [1]
    assert np.isfinite(res1["metal"]["hbar_omega_p_eV"])

    # 3D cubic metal with report kmesh=[1,1,1] -> MUST detect dimension=3
    lat3 = np.diag([3.0, 3.0, 3.0])
    R3 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    H3 = np.zeros((7, 1, 1), dtype=np.complex128)
    H3[1:] = -0.8
    m3 = WannierModel.from_analytical(name="cubic3d", lattice_cols=lat3, R=R3, H_R=H3, fermi_energy_eV=0.0)
    assert m3.dimension == 3
    d3 = tmp_path / "d3"
    _write_tb_from_model(d3, m3, report_extra={"kmesh": [1, 1, 1]})
    res3 = run_physics_check(d3, kgrid=10)
    assert res3["dimension"] == 3
    assert res3["metal"]["normalization_measure"] == "A3"
    assert res3["metal"]["sheet_drude_coeff_eV2_A"] is None


def test_2d_sheet_vs_3d_bulk_normalization_invariant_to_vacuum(tmp_path: Path):
    def _run_2d_metal(lz: float, tag: str) -> dict:
        lat = np.diag([3.0, 3.0, lz])
        R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
        H_R = np.zeros((5, 1, 1), dtype=np.complex128)
        H_R[1:] = -1.0
        m = WannierModel.from_analytical(name=tag, lattice_cols=lat, R=R, H_R=H_R, fermi_energy_eV=0.0)
        d = tmp_path / tag
        _write_tb_from_model(d, m)
        return run_physics_check(d, kgrid=20)

    r15 = _run_2d_metal(15.0, "vac15")
    r35 = _run_2d_metal(35.0, "vac35")
    assert r15["metal"]["normalization_measure"] == "A2"
    assert r15["metal"]["N_Ef_normalized"] == pytest.approx(r35["metal"]["N_Ef_normalized"], rel=1e-6)
    assert r15["metal"]["sheet_drude_coeff_eV2_A"] == pytest.approx(r35["metal"]["sheet_drude_coeff_eV2_A"], rel=1e-6)
    assert np.allclose(r15["metal"]["drude_tensor"], r35["metal"]["drude_tensor"], rtol=1e-6)
    # Bulk-scaled plasma frequency shrinks as Lz^(-1/2)
    assert r15["metal"]["hbar_omega_p_eV"] / r35["metal"]["hbar_omega_p_eV"] == pytest.approx(math.sqrt(35.0 / 15.0), rel=1e-3)


def test_berry_curvature_4_terms_signs_and_gauge_invariance():
    # 1) Massive Dirac: om_dd sign matches sgn(Delta) and exact analytical magnitude
    for delta in (0.6, -0.6):
        m_dirac, refs = make_massive_dirac_2d(v_F=3.0, delta=delta)
        bc = WannierInterpolator(m_dirac).berry_curvature(np.zeros(3), 1)
        assert bc["omega_dd"] == pytest.approx(refs["omega_z_gamma_A2"], rel=1e-6)
        assert bc["omega_total"] == pytest.approx(refs["omega_z_gamma_A2"], rel=1e-6)

    # 2) Explicit omega_aa sign check: degenerate flat H=0, off-diagonal r_x, r_y -> omega_aa = -2 Im(A_x01 A_y10)
    lat = np.diag([3.0, 3.0, 20.0])
    R = np.array([[0, 0, 0]], dtype=np.int64)
    H_R = np.zeros((1, 2, 2), dtype=np.complex128)
    H_R[0] = np.diag([-1.0, 1.0])
    r_R = np.zeros((1, 3, 2, 2), dtype=np.complex128)
    # A_x01 = 0.4, A_y01 = 0.3j -> A_y10 = -0.3j -> A_x01 * A_y10 = -0.12j -> -2 Im(-0.12j) = +0.24
    r_R[0, 0] = np.array([[0.0, 0.4], [0.4, 0.0]], dtype=np.complex128)
    r_R[0, 1] = np.array([[0.0, 0.3j], [-0.3j, 0.0]], dtype=np.complex128)
    m_aa_tb = WannierModel.from_analytical(
        name="aa_sign_tb",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    bc_aa = WannierInterpolator(m_aa_tb).berry_curvature(np.zeros(3), 1)
    assert bc_aa["omega_dd"] == pytest.approx(0.0, abs=1e-12)
    assert bc_aa["omega_aa"] == pytest.approx(0.24, abs=1e-12)
    assert bc_aa["omega_total"] == pytest.approx(0.24, abs=1e-12)

    # In exact_continuum_ao mode, total excludes omega_aa (3-term WYSV06 Eq. 27) while still reporting omega_aa
    m_aa_ao = WannierModel.from_analytical(
        name="aa_sign_ao",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        position_operator_mode="exact_continuum_ao",
    )
    bc_ao = WannierInterpolator(m_aa_ao).berry_curvature(np.zeros(3), 1)
    assert bc_ao["omega_aa"] == pytest.approx(0.24, abs=1e-12)
    assert bc_ao["omega_total"] == pytest.approx(bc_ao["omega_bar"] + bc_ao["omega_da_ad"] + bc_ao["omega_dd"], abs=1e-12)

    # 3) Gauge invariance of TB 4-term curvature under integer-cell Wannier-center gauge shift
    #    Shifting orbital 1 by S_1 = (1, 0, 0) transforms:
    #      H_new(R)_mn = H(R + S_n - S_m)_mn
    #      r_new(R)_mn = r(R + S_n - S_m)_mn + S_m * delta_mn * delta_{R + S_n - S_m, 0}
    #    Wait: for Wannier Bloch sum sum_R e^{i 2pi k.R} O(R), shifting |w_{1,R}> -> |w_{1,R+S1}> gives:
    #      <w_{m,0}|r|w_{n,R}>_new = <w_{m,S_m}|r|w_{n,R+S_n}> = <w_{m,0}|r + S_m|w_{n,R+S_n-S_m}>
    m_hal1, _ = make_haldane_2d(M=0.3, t2=0.2, sublattice_pos=True)
    S_shift = [np.array([0, 0, 0], dtype=np.int64), np.array([1, 0, 0], dtype=np.int64)]
    old_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(m_hal1.R)}
    new_R_set = set(old_map.keys())
    for rv in old_map:
        for sm in S_shift:
            for sn in S_shift:
                new_R_set.add((rv[0] - int(sn[0]) + int(sm[0]), rv[1] - int(sn[1]) + int(sm[1]), rv[2] - int(sn[2]) + int(sm[2])))
    new_R = np.asarray(sorted(new_R_set), dtype=np.int64)
    new_map = {tuple(int(x) for x in rv): i for i, rv in enumerate(new_R)}
    H_shift = np.zeros((len(new_R), 2, 2), dtype=np.complex128)
    r_shift = np.zeros((len(new_R), 3, 2, 2), dtype=np.complex128)
    for m_i in range(2):
        for n_i in range(2):
            ds = S_shift[n_i] - S_shift[m_i]
            s_m_cart = m_hal1.lattice @ S_shift[m_i].astype(float)
            for rv_t, ir_new in new_map.items():
                key_old = (rv_t[0] + int(ds[0]), rv_t[1] + int(ds[1]), rv_t[2] + int(ds[2]))
                if key_old in old_map:
                    ir_old = old_map[key_old]
                    H_shift[ir_new, m_i, n_i] = m_hal1.H_R[ir_old, m_i, n_i]
                    r_shift[ir_new, :, m_i, n_i] = m_hal1.r_R[ir_old, :, m_i, n_i]
                if m_i == n_i and key_old == (0, 0, 0):
                    r_shift[ir_new, :, m_i, n_i] += s_m_cart
    m_hal1_shift = WannierModel.from_analytical(
        name="haldane_cell_shift",
        lattice_cols=m_hal1.lattice,
        R=new_R,
        H_R=H_shift,
        r_R=r_shift,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    # Apply a constant unitary rotation U on top of shifted TB gauge to also excite off-diagonal Abar -> omega_aa != 0
    U = np.array([[1.0, 1j], [1j, 1.0]], dtype=np.complex128) / np.sqrt(2.0)
    m_hal1_rot = WannierModel.from_analytical(
        name="haldane_rot",
        lattice_cols=m_hal1.lattice,
        R=new_R,
        H_R=np.einsum("ia,rab,bj->rij", U.conj().T, H_shift, U),
        r_R=np.einsum("ia,rcab,bj->rcij", U.conj().T, r_shift, U),
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    k_pt = np.array([0.31, 0.27, 0.0])
    bc_rot = WannierInterpolator(m_hal1_rot).berry_curvature(k_pt, 1)
    bc_orig = WannierInterpolator(m_hal1).berry_curvature(k_pt, 1)
    # Rotating + shifting changes DD/DA+AD/AA individually, yet 4-term omega_total is strictly invariant!
    assert abs(bc_rot["omega_dd"] - bc_orig["omega_dd"]) > 1e-2
    assert bc_rot["omega_total"] == pytest.approx(bc_orig["omega_total"], abs=1e-10)

    # 4) finite_diff_fallback -> operator_quality == "approximate"
    m_fd = WannierModel.from_analytical(
        name="fd_test",
        lattice_cols=m_hal1.lattice,
        R=m_hal1.R,
        H_R=m_hal1.H_R,
        r_R=m_hal1.r_R,
        position_operator_mode="finite_diff_fallback",
    )
    assert WannierInterpolator(m_fd).berry_curvature(k_pt, 1)["operator_quality"] == "approximate"


def test_fhs_chern_sign_matches_berry_integral_and_checks_gap():
    for M, exp_c in ((1.0, -1), (-1.0, 1), (3.0, 0)):
        m, refs = make_qwz_2d(M=M)
        assert refs["chern"] == exp_c
        interp = WannierInterpolator(m)
        fhs = interp.fhs_chern_2d(24, 1, check_convergence=True)
        assert fhs["chern_int"] == exp_c
        assert fhs["converged"] is True
        # Compare sign & value with (1 / 2pi) * int_BZ Omega_z d^2k_cart = (2pi / A_cell) * <Omega_z>
        n = 36
        g = (np.arange(n) + 0.5) / n
        area = m.cell_measure
        om_sum = sum(
            interp.berry_curvature(np.array([kx, ky, 0.0]), 1)["omega_total"]
            for kx in g
            for ky in g
        )
        chern_int = (2.0 * np.pi / area) * (om_sum / (n * n))
        assert chern_int == pytest.approx(float(exp_c), abs=1e-3)
        # Legacy wrapper matches too
        assert fhs_chern_2d(24, 1, m.R, m.deg, m.H_R) == pytest.approx(float(exp_c), abs=1e-3)

    # Haldane both signs (+1 and -1)
    for phi, exp_c in ((math.pi / 2.0, 1), (-math.pi / 2.0, -1)):
        mh, refs = make_haldane_2d(M=0.0, t2=0.2, phi=phi)
        assert refs["chern"] == exp_c
        fhs_h = WannierInterpolator(mh).fhs_chern_2d(24, 1, check_convergence=True)
        assert fhs_h["chern_int"] == exp_c
        assert fhs_h["converged"] is True

    # Gapless critical point M = 2.0 -> converged == False
    m_gapless, _ = make_qwz_2d(M=2.0)
    fhs_gapless = WannierInterpolator(m_gapless).fhs_chern_2d(16, 1, check_convergence=True)
    assert fhs_gapless["min_direct_gap_eV"] < 1e-4
    assert fhs_gapless["converged"] is False


def test_effective_mass_signed_principal_values_and_rotated_axes(tmp_path: Path):
    m, refs = make_parabolic_anisotropic_model(m_e=(0.25, 1.0), m_h=(-0.4, -1.6), theta_deg=35.0)
    d = tmp_path / "para"
    _write_tb_from_model(d, m)
    res = run_physics_check(d, kgrid=24)
    semi = res["semiconductor"]

    # Backward-compatible lists are now signed!
    me_list = semi["m_e_over_m0"]
    mh_list = semi["m_h_over_m0"]
    assert me_list[0] == pytest.approx(0.25, rel=0.02)
    assert me_list[1] == pytest.approx(1.0, rel=0.02)
    assert mh_list[0] == pytest.approx(-0.4, rel=0.02)
    assert mh_list[1] == pytest.approx(-1.6, rel=0.02)

    # Principal eigenvectors match rotated Q columns up to sign
    Q = refs["rotation_matrix"]
    axes_e = np.asarray(semi["effective_mass_tensor_e"]["principal_axes_cart"], dtype=float)
    assert abs(np.dot(axes_e[0], Q[:, 0])) == pytest.approx(1.0, abs=1e-3)
    assert abs(np.dot(axes_e[1], Q[:, 1])) == pytest.approx(1.0, abs=1e-3)
    assert semi["effective_mass_tensor_e"]["converged"] is True


def test_wilson_loop_z2_trs_planes_and_3d():
    # 1) TRS violation (M != 0 breaks inversion so E(k) != E(-k)) rejected by wilson_loop_z2_2d
    m_hal, _ = make_haldane_2d(M=0.3, t2=0.2, phi=math.pi / 2.0)
    res_notrs = WannierInterpolator(m_hal).wilson_loop_z2_2d(20, 21, 1, require_trs=True)
    assert res_notrs["trs_ok"] is False
    assert res_notrs["z2"] is None
    assert res_notrs["converged"] is False

    # 2) Kane-Mele rotated onto xz (0, 2) and yz (1, 2) planes
    m_km, refs = make_kane_mele_2d(lam_so=0.1, lam_v=0.1, lam_r=0.02)
    assert refs["z2"] == 1
    for perm, plane in (([0, 2, 1], (0, 2)), ([2, 0, 1], (1, 2))):
        lat_rot = m_km.lattice[:, perm]
        R_rot = m_km.R[:, perm]
        # Re-order R columns to place periodic axes on plane
        R_new = np.zeros_like(m_km.R)
        R_new[:, plane[0]] = m_km.R[:, 0]
        R_new[:, plane[1]] = m_km.R[:, 1]
        lat_new = np.zeros((3, 3), dtype=float)
        lat_new[:, plane[0]] = m_km.lattice[:, 0]
        lat_new[:, plane[1]] = m_km.lattice[:, 1]
        other = ({0, 1, 2} - set(plane)).pop()
        lat_new[:, other] = m_km.lattice[:, 2]
        m_plane = WannierModel.from_analytical(
            name=f"km_{plane}",
            lattice_cols=lat_new,
            R=R_new,
            H_R=m_km.H_R,
            fermi_energy_eV=0.0,
            spin_mode=SpinMode.NONCOLLINEAR,
        )
        wl = WannierInterpolator(m_plane).wilson_loop_z2_2d(20, 21, 2, plane_axes=plane, require_trs=True)
        assert wl["z2"] == 1
        assert wl["converged"] is True
        assert wl["wcc_min_gap"] > 0.05

    # 3) 3D Z2 invariants: stacked Kane-Mele weak TI -> (0; 0, 0, 1) vs trivial (0; 0, 0, 0)
    for lam_v, exp_nu in ((0.1, [0, 0, 0, 1]), (0.8, [0, 0, 0, 0])):
        mk, _ = make_kane_mele_2d(lam_so=0.1, lam_v=lam_v, lam_r=0.0)
        lat3 = mk.lattice.copy()
        lat3[:, 2] = [0.0, 0.0, 4.0]
        R3 = np.vstack([mk.R, [[0, 0, 1], [0, 0, -1]]])
        H3 = np.zeros((len(R3), 4, 4), dtype=np.complex128)
        H3[: len(mk.R)] = mk.H_R
        # Weak inter-layer spin-preserving hopping that does not invert kz=0.5 relative to kz=0
        H3[len(mk.R)] = -0.05 * np.eye(4, dtype=np.complex128)
        H3[len(mk.R) + 1] = -0.05 * np.eye(4, dtype=np.complex128)
        m3 = WannierModel.from_analytical(
            name=f"km_3d_{lam_v}",
            lattice_cols=lat3,
            R=R3,
            H_R=H3,
            fermi_energy_eV=0.0,
            spin_mode=SpinMode.NONCOLLINEAR,
        )
        z2_3d = WannierInterpolator(m3).z2_3d_invariants(16, 17, 2)
        assert z2_3d["nu"] == exp_nu
        assert z2_3d["converged"] is True


def test_lattice_agnostic_trims_kpath_and_non_moire_large_cell(tmp_path: Path):
    assert generate_trims((True, False, False)).shape == (2, 3)
    assert generate_trims((True, False, True)).shape == (4, 3)
    assert generate_trims((True, True, True)).shape == (8, 3)

    # Rectangular 2D insulator: non-hexagonal kpath & physics_check
    m_rect, _ = make_parabolic_anisotropic_model(gap_eV=1.2, theta_deg=15.0, a=3.0)
    lat_rect = np.diag([3.0, 5.0, 20.0])
    m_rect2 = WannierModel.from_analytical(
        name="rect_2d",
        lattice_cols=lat_rect,
        R=m_rect.R,
        H_R=m_rect.H_R,
        r_R=m_rect.r_R,
        fermi_energy_eV=0.0,
    )
    kp = generate_high_symmetry_kpath(m_rect2, points_per_segment=10)
    assert kp["labels"] == ["G", "X", "M", "Y", "G"]

    # Large 2D non-moire supercell (a=25 A) with wide dispersive metallic bands -> MUST NOT trigger moire_flat_band
    lat_big = np.diag([25.0, 25.0, 20.0])
    R_big = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    H_big = np.zeros((5, 2, 2), dtype=np.complex128)
    H_big[0] = np.diag([-0.3, 0.3])
    H_big[1:] = -1.0 * np.eye(2)  # bandwidth 8.0 eV >> 0.25 eV!
    m_big = WannierModel.from_analytical(
        name="big_metal_2d", lattice_cols=lat_big, R=R_big, H_R=H_big, fermi_energy_eV=0.0
    )
    d_big = tmp_path / "big_metal"
    _write_tb_from_model(d_big, m_big)
    res_big = run_physics_check(d_big, kgrid=20)
    assert res_big["electronic_phase"] == "metal"

    # Genuine narrow moire flat-band model (isolated 2-band flat manifold inside 4-band model crossing Ef=0) -> moire_flat_band
    lat_mo = np.diag([25.0, 25.0, 20.0])
    R_mo = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    H_mo = np.zeros((5, 4, 4), dtype=np.complex128)
    H_mo[0] = np.diag([-1.5, 0.0, 0.0002, 1.5])
    for ir in (1, 2, 3, 4):
        H_mo[ir] = np.diag([0.05, 0.0002, -0.0002, -0.05])
    m_flat_m = WannierModel.from_analytical(
        name="flat_metal",
        lattice_cols=lat_mo,
        R=R_mo,
        H_R=H_mo,
        fermi_energy_eV=0.0,
    )
    d_flat = tmp_path / "flat"
    _write_tb_from_model(d_flat, m_flat_m)
    res_flat = run_physics_check(d_flat, kgrid=16)
    assert res_flat["electronic_phase"] == "moire_flat_band"
    assert res_flat["moire"]["flat_band_width_meV"] <= 2.0


def test_collinear_spin_down_validation_and_nc_moment_from_spin_r(tmp_path: Path):
    lat = np.diag([3.0, 3.0, 3.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    H_up = np.zeros((7, 1, 1), dtype=np.complex128)
    H_up[0] = -1.0
    H_up[1:] = -0.3
    H_dn = np.zeros((7, 1, 1), dtype=np.complex128)
    H_dn[0] = +1.0
    H_dn[1:] = -0.3

    m_up = WannierModel.from_analytical(name="up", lattice_cols=lat, R=R, H_R=H_up, fermi_energy_eV=0.0, spin_mode=SpinMode.COLLINEAR)
    m_dn = WannierModel.from_analytical(name="dn", lattice_cols=lat, R=R, H_R=H_dn, fermi_energy_eV=0.0, spin_mode=SpinMode.COLLINEAR)

    d_up = tmp_path / "up"
    d_dn = tmp_path / "dn"
    _write_tb_from_model(d_up, m_up, report_extra={"semicore_excluded_bands": 2})
    _write_tb_from_model(d_dn, m_dn, report_extra={"semicore_excluded_bands": 1})

    res_fm = run_physics_check(d_up, spin_down_dir=d_dn, kgrid=10)
    # spin-up is partially occupied (~1.0 since E_up <= -1.0 + 1.8? Wait: -1.0 + 6*0.3 = +0.8, so mostly occ;
    # E_dn = +1.0 +/- 1.8 -> partly occ, plus semicore diff = 2 - 1 = 1)
    assert "unequal_semicore_excluded_bands_up=2_dn=1" in res_fm["ferromagnet"]["status"]["notes"]
    assert res_fm["ferromagnet"]["magnetic_moment_muB_per_cell"] == pytest.approx(
        res_fm["ferromagnet"]["model_only_moment_muB"] + 1.0, abs=1e-3
    )

    # Mismatched lattice -> AWError
    m_dn_badlat = WannierModel.from_analytical(
        name="dn_bad", lattice_cols=np.diag([3.5, 3.0, 3.0]), R=R, H_R=H_dn, fermi_energy_eV=0.0, spin_mode=SpinMode.COLLINEAR
    )
    d_dn_bad = tmp_path / "dn_bad"
    _write_tb_from_model(d_dn_bad, m_dn_badlat)
    with pytest.raises(AWError, match="lattices do not match"):
        run_physics_check(d_up, spin_down_dir=d_dn_bad, kgrid=8)

    # Mismatched Ef -> AWError
    m_dn_badef = WannierModel.from_analytical(
        name="dn_badef", lattice_cols=lat, R=R, H_R=H_dn, fermi_energy_eV=0.5, spin_mode=SpinMode.COLLINEAR
    )
    d_dn_badef = tmp_path / "dn_badef"
    _write_tb_from_model(d_dn_badef, m_dn_badef)
    with pytest.raises(AWError, match="mismatch"):
        run_physics_check(d_up, spin_down_dir=d_dn_badef, kgrid=8)

    # Noncollinear magnetic moment computed from spin_R (NOT cached report_json!)
    m_nc, _ = make_nonorthogonal_toy(exchange_split=4.0, h_hop=-0.2)
    # Orthogonalize copy into TB dir + spin_R.npz with intentionally wrong cached report value
    lat_nc = m_nc.lattice
    d_nc = tmp_path / "nc_mag"
    # Use orthonormal spinful model with mz = +1.0 muB (occupied spin-up band only)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    spin_nc = np.zeros((len(m_nc.R), 3, 2, 2), dtype=np.complex128)
    spin_nc[0, 0] = 0.5 * sx
    spin_nc[0, 1] = 0.5 * sy
    spin_nc[0, 2] = 0.5 * sz
    m_nc_orth = WannierModel.from_analytical(
        name="nc_orth",
        lattice_cols=lat_nc,
        R=m_nc.R,
        H_R=m_nc.H_R,
        spin_R=spin_nc,
        fermi_energy_eV=0.0,
        spin_mode=SpinMode.NONCOLLINEAR_MAGNETIC,
        spin_operator_mode="exact_ao_projected",
    )
    _write_tb_from_model(
        d_nc,
        m_nc_orth,
        report_extra={"spin_moment_vector_muB": {"mx": 99.0, "my": 99.0, "mz": -99.0}},
    )
    np.savez(d_nc / "wannier90_spin.npz", spin_R=m_nc_orth.spin_R, spin_operator_mode="exact_ao_projected")
    res_nc = run_physics_check(d_nc, kgrid=20)
    assert res_nc["noncollinear_magnet"]["mz_muB"] == pytest.approx(1.0, abs=1e-4)
    assert res_nc["noncollinear_magnet"]["mx_muB"] == pytest.approx(0.0, abs=1e-4)
    assert res_nc["noncollinear_magnet"]["status"]["operator_quality"] == "computed"


def test_oblique_fractional_cartesian_derivatives_and_deg_normalization():
    # Non-orthogonal oblique 3D lattice + nontrivial deg(R)
    lat = np.array([[3.2, 1.1, 0.3], [0.0, 3.8, 0.5], [0.0, 0.0, 4.5]], dtype=np.float64)
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [-1, -1, 0]], dtype=np.int64)
    deg = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float64)
    H_R = np.zeros((len(R), 2, 2), dtype=np.complex128)
    H_R[0] = np.array([[-0.5, 0.2], [0.2, 0.5]])
    H_R[1] = np.array([[-0.4, 0.1j], [0.05, -0.3]])
    H_R[2] = H_R[1].conj().T
    H_R[3] = np.array([[-0.25, 0.0], [0.1, -0.2]])
    H_R[4] = H_R[3].conj().T
    H_R[5] = np.array([[0.15, 0.03], [0.02, -0.1]])
    H_R[6] = H_R[5].conj().T

    m = WannierModel.from_analytical(name="oblique_deg", lattice_cols=lat, R=R, H_R=H_R, deg=deg, fermi_energy_eV=0.0)
    interp = WannierInterpolator(m)
    k0 = np.array([0.21, 0.37, 0.13])
    E0, vel0 = interp.eval_E_vel_batch(k0[None, :])

    # Compare Cartesian velocity against finite differences in Cartesian k
    h = 1e-5
    B_inv = np.linalg.inv(m.rlat_rows)
    for ax in range(3):
        dk = np.zeros(3)
        dk[ax] = h
        ep = interp.solve_k((k0 + dk @ B_inv)[None, :], return_vectors=False)[0]
        em = interp.solve_k((k0 - dk @ B_inv)[None, :], return_vectors=False)[0]
        v_fd = (ep - em) / (2.0 * h)
        assert np.allclose(vel0[0, :, ax], v_fd, atol=1e-7)

    # Compare bloch_d2H against finite differences of bloch_dH
    for a in range(3):
        for b in range(3):
            db = np.zeros(3)
            db[b] = h
            dh_p = interp.bloch_dH((k0 + db @ B_inv)[None, :], a)[0]
            dh_m = interp.bloch_dH((k0 - db @ B_inv)[None, :], a)[0]
            d2_fd = (dh_p - dh_m) / (2.0 * h)
            assert np.allclose(interp.bloch_d2H(k0[None, :], a, b)[0], d2_fd, atol=1e-7)


def test_multi_axis_8_value_status_taxonomy():
    assert len(STATUS_VALUES) == 8
    assert set(STATUS_VALUES) == {
        "unsupported",
        "missing_operators",
        "approximate",
        "computed",
        "not_converged",
        "converged",
        "reference_validated",
        "failed",
    }
    with pytest.raises(ValueError):
        PropertyStatus(execution="bogus")
    with pytest.raises(ValueError):
        PropertyStatus(operator_quality="converged")

    s_ok = PropertyStatus(execution="computed", integration="converged", operator_quality="computed", reference_validation="reference_validated")
    s_miss = PropertyStatus(execution="computed", integration="converged", operator_quality="missing_operators", reference_validation="unsupported")
    s_nonc = PropertyStatus(execution="computed", integration="not_converged", operator_quality="computed", reference_validation="unsupported")
    assert s_ok.is_strict_ok is True
    assert s_miss.is_strict_ok is False
    assert s_nonc.is_strict_ok is False

    agg = aggregate_status([s_ok, s_miss, s_nonc])
    assert agg.execution == "computed"
    assert agg.integration == "not_converged"
    assert agg.operator_quality == "missing_operators"
    assert agg.reference_validation == "reference_validated"
    assert "bloch_fourier_sign" in CONVENTIONS
