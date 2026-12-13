"""Tests for DeepH v0/v1/NPZ adapters, validation, and DeepH-dock protocol."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import physics.adapters.deeph as deeph_mod
from physics.adapters.deeph import (
    DeepHAdapter,
    channel_inputs,
    detect_spin_mode,
    dock_convert_to_deeph,
    load_ir_npz,
    save_ir_npz,
    validate_ir,
)
from physics.ir import (
    AWError,
    ERR_DOCK_UNAVAILABLE,
    ERR_INPUT_FORMAT,
    ERR_NON_HERMITIAN,
    ERR_S_NOT_PD,
    ERR_USAGE,
    SpinMode,
)
from tests.physics.fixtures import write_deeph_v0, write_deeph_v1


def test_deeph_v0_hdf5_and_compound_complex(tmp_path: Path) -> None:
    d_plain = write_deeph_v0(tmp_path / "v0_plain", compound_complex=False)
    d_comp = write_deeph_v0(tmp_path / "v0_comp", compound_complex=True)

    ir_plain = DeepHAdapter.load(d_plain)
    ir_comp = DeepHAdapter.load(d_comp)

    assert ir_plain.source_format == "deeph_v0"
    assert ir_comp.source_format == "deeph_v0"
    assert ir_plain.n_ao == 8
    assert len(ir_plain.shells) == 4
    for r in ir_plain.H_R:
        assert np.allclose(ir_plain.H_R[r].toarray(), ir_comp.H_R[r].toarray(), atol=1e-12)
        assert np.allclose(ir_plain.S_R[r].toarray(), ir_comp.S_R[r].toarray(), atol=1e-12)

    val = validate_ir(ir_comp)
    assert val["dimension"] == 2
    assert val["periodic_axes"] == [True, True, False]
    assert val["S_gamma_pd_ok"] is True


def test_deeph_v1_csr_position_matrix_and_spinful_overlaps(tmp_path: Path) -> None:
    d_undoubled = write_deeph_v1(
        tmp_path / "v1_undoubled",
        spinful=True,
        pre_doubled_overlap=False,
        include_position_matrix=True,
    )
    d_doubled = write_deeph_v1(
        tmp_path / "v1_doubled",
        spinful=True,
        pre_doubled_overlap=True,
        include_position_matrix=True,
    )
    ir_u = DeepHAdapter.load(d_undoubled)
    ir_d = DeepHAdapter.load(d_doubled)

    assert ir_u.source_format == "deeph_v1"
    assert ir_u.n_ao == 16
    assert ir_u.R_pos is not None and len(ir_u.R_pos) == 3
    for r in ir_u.S_R:
        assert np.allclose(ir_u.S_R[r].toarray(), ir_d.S_R[r].toarray(), atol=1e-12)
    assert np.allclose(ir_u.R_pos[0][(0, 0, 0)].diagonal()[:4], 0.0)
    assert np.allclose(ir_u.R_pos[0][(0, 0, 0)].diagonal()[8:12], 1.5)


def test_split_hkb_shard_detection_raises_structured_error(tmp_path: Path) -> None:
    d = write_deeph_v1(tmp_path / "sharded", include_position_matrix=False)
    with h5py.File(d / "hamiltonian_part0.h5", "w") as f:
        f.create_dataset("dummy", data=np.array([1.0]))
    with pytest.raises(AWError) as exc_info:
        DeepHAdapter.load(d)
    assert exc_info.value.code == ERR_INPUT_FORMAT
    assert "split_hkb" in str(exc_info.value)


def test_npz_fallback_works_without_h5py(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d_v0 = write_deeph_v0(tmp_path / "v0")
    ir_orig = DeepHAdapter.load(d_v0)
    npz_dir = tmp_path / "npz_bundle"
    save_ir_npz(ir_orig, npz_dir)

    monkeypatch.setattr(deeph_mod, "HAS_H5PY", False)
    monkeypatch.setattr(deeph_mod, "h5py", None)

    ir_loaded = DeepHAdapter.load(npz_dir)
    assert ir_loaded.n_ao == ir_orig.n_ao
    for r in ir_orig.H_R:
        assert np.allclose(ir_loaded.H_R[r].toarray(), ir_orig.H_R[r].toarray())
    # Verify HDF5 loading fails gracefully with ERR_INPUT_FORMAT when h5py is absent
    with pytest.raises(AWError) as exc_info:
        DeepHAdapter.load(d_v0)
    assert exc_info.value.code == ERR_INPUT_FORMAT


def test_validation_catches_non_hermitian_and_non_pd_and_spin_modes(tmp_path: Path) -> None:
    d = write_deeph_v0(tmp_path / "v0")
    ir = DeepHAdapter.load(d)

    # Non-Hermitian check
    ir_bad_h = DeepHAdapter.load(d)
    ir_bad_h.H_R[(1, 0, 0)] = ir_bad_h.H_R[(1, 0, 0)] + 0.5 * sp.eye(ir.n_ao, format="csc")
    with pytest.raises(AWError) as exc_h:
        validate_ir(ir_bad_h)
    assert exc_h.value.code == ERR_NON_HERMITIAN

    # Non-PD S(Gamma) check
    ir_bad_s = DeepHAdapter.load(d)
    ir_bad_s.S_R[(0, 0, 0)] = -0.1 * sp.eye(ir.n_ao, dtype=np.complex128, format="csc")
    with pytest.raises(AWError) as exc_s:
        validate_ir(ir_bad_s)
    assert exc_s.value.code == ERR_S_NOT_PD

    # Spin modes: collinear and noncollinear SOC
    ir_col = DeepHAdapter.load(write_deeph_v0(tmp_path / "col", collinear=True))
    mode_c, coup_c, _ = detect_spin_mode(ir_col)
    assert mode_c == SpinMode.COLLINEAR
    assert coup_c <= 1e-8
    ir_dn = channel_inputs(ir_col, "dn")
    assert ir_dn.spinful is False and ir_dn.n_ao == 8

    ir_soc = DeepHAdapter.load(write_deeph_v0(tmp_path / "soc", noncollinear_soc=True))
    mode_s, coup_s, trs_s = detect_spin_mode(ir_soc)
    assert mode_s == SpinMode.NONCOLLINEAR
    assert coup_s > 1e-4
    assert trs_s <= 1e-6


def test_dock_bridge_protocol_mock_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "v0_pred"
    src.mkdir()
    with h5py.File(src / "hamiltonians_pred.h5", "w") as f:
        f.create_dataset("x", data=np.array([1.0]))
    dst = tmp_path / "out_v1"

    recorded_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> None:
        recorded_cmds.append(list(cmd))
        # Verify staged hamiltonians.h5 symlink exists during upgrade
        if "upgrade" in cmd:
            staged_dir = Path(cmd[-2])
            assert (staged_dir / "hamiltonians.h5").exists()

    res = dock_convert_to_deeph(src, dst, "deeph-v0", dock_exe="/usr/bin/mock-dock", runner=fake_runner)
    assert res == dst.resolve()
    assert recorded_cmds[0][:5] == ["/usr/bin/mock-dock", "convert", "deeph", "upgrade", "-t"]

    recorded_cmds.clear()
    dock_convert_to_deeph(src, dst, "openmx", export_r=True, dock_exe="/usr/bin/mock-dock", runner=fake_runner)
    assert recorded_cmds[0][-1] == "--export-r"
    assert recorded_cmds[0][1:4] == ["convert", "openmx", "to-deeph"]

    monkeypatch.delenv("AW_DOCK", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(AWError) as exc_unavail:
        dock_convert_to_deeph(src, dst, "openmx", dock_exe="")
    assert exc_unavail.value.code == ERR_DOCK_UNAVAILABLE

    with pytest.raises(AWError) as exc_fmt:
        dock_convert_to_deeph(src, dst, "unknown_dft", dock_exe="/usr/bin/mock-dock", runner=fake_runner)
    assert exc_fmt.value.code == ERR_USAGE


def test_large_n_ao_overlap_pd_check_catches_indefinite_1030(tmp_path: Path) -> None:
    from physics.ir import TightBindingIR

    n = 1030
    lat = np.diag([3.0, 3.0, 20.0])
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    H_R = {(0, 0, 0): sp.eye(n, dtype=np.complex128, format="csc")}
    S_pd = (sp.eye(n, dtype=np.complex128, format="csc") + 0.1 * (sp.eye(n, k=1, format="csc") + sp.eye(n, k=-1, format="csc"))).tocsc()

    ir_ok = TightBindingIR(
        n_ao=n,
        counts=[n],
        lattice=lat,
        rlat=rlat,
        orbital_positions=np.zeros((3, n)),
        site_positions=np.zeros((3, 1)),
        H_R=H_R,
        S_R={(0, 0, 0): S_pd},
    )
    val_ok = validate_ir(ir_ok)
    assert val_ok["S_gamma_pd_ok"] is True
    assert val_ok["S_gamma_pd_method"] == "sparse_eigsh_sa"

    S_indef = S_pd.tolil()
    S_indef[10, 11] = S_indef[11, 10] = 2.0  # diag=1.0, off-diag=2.0 -> indefinite
    ir_bad = TightBindingIR(
        n_ao=n,
        counts=[n],
        lattice=lat,
        rlat=rlat,
        orbital_positions=np.zeros((3, n)),
        site_positions=np.zeros((3, 1)),
        H_R=H_R,
        S_R={(0, 0, 0): S_indef.tocsc()},
    )
    with pytest.raises(AWError) as exc_s:
        validate_ir(ir_bad)
    assert exc_s.value.code == ERR_S_NOT_PD

