"""AO-to-Wannier S-metric operator projection, spin operators, subspace/moment builders, and Wannier90 .spn I/O."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from .ir import AWError, ERR_INPUT_FORMAT, ERR_INPUT_INVALID, OrbitalShell, SpinMode, TightBindingIR
from .model import ProjectedOperatorRecord, WannierModel
from .wannier_io import compute_ws_cells


def _blocks_to_dict_list(
    blocks: Any,
    n_ao: int,
) -> tuple[list[dict[tuple[int, int, int], sp.csc_matrix]], tuple[int, ...]]:
    """Normalize dict[R, mat] or tuple of dicts or array into list of sparse dicts + leading shape."""
    if isinstance(blocks, dict):
        return [{tuple(int(x) for x in r): sp.csc_matrix(m, dtype=np.complex128) for r, m in blocks.items()}], ()
    if isinstance(blocks, (tuple, list)) and blocks and isinstance(blocks[0], dict):
        return [
            {tuple(int(x) for x in r): sp.csc_matrix(m, dtype=np.complex128) for r, m in b.items()}
            for b in blocks
        ], (len(blocks),)
    raise AWError(ERR_INPUT_INVALID, f"Unsupported AO operator blocks container type: {type(blocks)}")


def _eval_ao_k(blocks: dict[tuple[int, int, int], sp.csc_matrix], k_frac: np.ndarray, n_ao: int) -> np.ndarray:
    acc = sp.csc_matrix((n_ao, n_ao), dtype=np.complex128)
    for r, mat in blocks.items():
        ph = np.exp(2j * np.pi * (k_frac[0] * r[0] + k_frac[1] * r[1] + k_frac[2] * r[2]))
        acc = acc + ph * mat
    return acc.toarray()


def _r_truncation_ratio(R_arr: np.ndarray, blocks_R: np.ndarray, lattice_rows: np.ndarray) -> float:
    if len(R_arr) == 0:
        return 0.0
    r_cart = R_arr @ lattice_rows
    r_norms = np.linalg.norm(r_cart, axis=1)
    norms = np.max(np.abs(blocks_R), axis=tuple(range(1, blocks_R.ndim)))
    idx0 = np.where((R_arr[:, 0] == 0) & (R_arr[:, 1] == 0) & (R_arr[:, 2] == 0))[0]
    o0 = float(norms[idx0[0]]) if len(idx0) else float(np.max(norms))
    max_r = float(np.max(r_norms))
    edge = norms[(r_norms >= 0.75 * max_r) & (r_norms > 1e-6)]
    o_edge = float(np.max(edge)) if len(edge) else 0.0
    return float(o_edge / max(o0, 1e-12))


def project_ao_operator_to_wannier(
    name: str,
    kind: str,
    ao_blocks: dict[tuple[int, int, int], sp.csc_matrix] | Sequence[dict[tuple[int, int, int], sp.csc_matrix]],
    *,
    ks_train: np.ndarray,
    W_train: Sequence[np.ndarray],
    mesh: Sequence[int],
    lattice_cols: np.ndarray,
    hermitian: bool = True,
    operator_quality: str = "computed",
    cells: Optional[list[tuple[int, int, int]]] = None,
    degs: Optional[list[int]] = None,
    ks_offgrid: Optional[np.ndarray] = None,
    W_offgrid: Optional[Sequence[np.ndarray]] = None,
    ao_k_eval_fn: Optional[Callable[[np.ndarray], list[np.ndarray]]] = None,
    provenance: Optional[dict[str, Any]] = None,
) -> ProjectedOperatorRecord:
    """Project AO operator O_AO(k) into Wannier space O_W(k) = W_k^H O_AO(k) W_k and FT to O_W(R).

    Verifies Bloch reconstruction O_W_interp(k) against direct W_k^H O_AO(k) W_k on both
    training k-points and (when supplied) independent off-grid k-points.
    """
    ks_tr = np.atleast_2d(np.asarray(ks_train, dtype=np.float64))
    nk = len(ks_tr)
    if len(W_train) != nk or nk == 0:
        raise AWError(ERR_INPUT_INVALID, f"W_train length {len(W_train)} != len(ks_train) {nk}")

    n_ao, nw = W_train[0].shape
    comp_dicts, lead_shape = _blocks_to_dict_list(ao_blocks, n_ao)
    n_comp = len(comp_dicts)

    if cells is None or degs is None:
        cells_use, degs_use, _ = compute_ws_cells(lattice_cols, tuple(int(x) for x in mesh))
    else:
        cells_use = list(cells)
        degs_use = list(degs)

    R_arr = np.asarray(cells_use, dtype=np.int64)
    deg_arr = np.asarray(degs_use, dtype=np.float64)
    nr = len(cells_use)

    # Evaluate O_W(k) = W_k^H O_AO(k) W_k on training mesh
    O_W_train = np.zeros((n_comp, nk, nw, nw), dtype=np.complex128)
    for ik in range(nk):
        Wk = W_train[ik]
        kf = ks_tr[ik]
        if ao_k_eval_fn is not None:
            o_k_list = ao_k_eval_fn(kf)
        else:
            o_k_list = [_eval_ao_k(cd, kf, n_ao) for cd in comp_dicts]
        for ic in range(n_comp):
            ok = Wk.conj().T @ o_k_list[ic] @ Wk
            if hermitian:
                ok = 0.5 * (ok + ok.conj().T)
            O_W_train[ic, ik] = ok

    # Inverse FT to Wigner-Seitz real space: O_W(R) = (1/nk) sum_k exp(-2pi i k.R) O_W(k)
    phases_inv = np.exp(-2j * np.pi * (R_arr @ ks_tr.T)) / float(nk)  # (nr, nk)
    O_W_R = np.einsum("rk,ckij->rcij", phases_inv, O_W_train)  # (nr, n_comp, nw, nw)

    if hermitian:
        idx_map = {tuple(int(x) for x in r): i for i, r in enumerate(R_arr)}
        O_herm = O_W_R.copy()
        for i, r in enumerate(R_arr):
            nr_key = (-int(r[0]), -int(r[1]), -int(r[2]))
            if nr_key in idx_map:
                j = idx_map[nr_key]
                O_herm[i] = 0.5 * (O_W_R[i] + np.swapaxes(O_W_R[j].conj(), -1, -2))
        O_W_R = O_herm

    # Reconstruction helper: O_W_interp(k) = sum_R exp(+2pi i k.R) / deg(R) O_W(R)
    def _reconstruct(k_pts: np.ndarray) -> np.ndarray:
        ph = np.exp(2j * np.pi * (k_pts @ R_arr.T)) / deg_arr[None, :]  # (nk_p, nr)
        rec = np.einsum("kr,rcij->ckij", ph, O_W_R)
        if hermitian:
            rec = 0.5 * (rec + np.swapaxes(rec.conj(), -1, -2))
        return rec

    rec_train = _reconstruct(ks_tr)
    train_errs = [
        float(np.linalg.norm(rec_train[ic, ik] - O_W_train[ic, ik]))
        for ic in range(n_comp)
        for ik in range(nk)
    ]
    train_err = float(max(train_errs)) if train_errs else 0.0

    offgrid_err: Optional[float] = None
    if ks_offgrid is not None and W_offgrid is not None and len(ks_offgrid) > 0:
        ks_off = np.atleast_2d(np.asarray(ks_offgrid, dtype=np.float64))
        if len(W_offgrid) != len(ks_off):
            raise AWError(ERR_INPUT_INVALID, "W_offgrid length must match ks_offgrid")
        O_W_off_direct = np.zeros((n_comp, len(ks_off), nw, nw), dtype=np.complex128)
        for ik in range(len(ks_off)):
            Wk = W_offgrid[ik]
            kf = ks_off[ik]
            if ao_k_eval_fn is not None:
                o_k_list = ao_k_eval_fn(kf)
            else:
                o_k_list = [_eval_ao_k(cd, kf, n_ao) for cd in comp_dicts]
            for ic in range(n_comp):
                ok = Wk.conj().T @ o_k_list[ic] @ Wk
                if hermitian:
                    ok = 0.5 * (ok + ok.conj().T)
                O_W_off_direct[ic, ik] = ok
        rec_off = _reconstruct(ks_off)
        off_errs = [
            float(np.linalg.norm(rec_off[ic, ik] - O_W_off_direct[ic, ik]))
            for ic in range(n_comp)
            for ik in range(len(ks_off))
        ]
        offgrid_err = float(max(off_errs)) if off_errs else 0.0

    blocks_out = O_W_R[:, 0, :, :] if not lead_shape else O_W_R
    lat_rows = np.asarray(lattice_cols, dtype=np.float64).reshape(3, 3).T
    trunc_ratio = _r_truncation_ratio(R_arr, blocks_out, lat_rows)

    prov = {
        "n_k_train": int(nk),
        "n_k_offgrid": int(len(ks_offgrid)) if ks_offgrid is not None else 0,
        "hermitian_enforced": bool(hermitian),
        "dual_grid_verified": offgrid_err is not None,
    }
    if provenance:
        prov.update(provenance)

    return ProjectedOperatorRecord(
        name=name,
        kind=kind,
        R=R_arr,
        deg=deg_arr,
        blocks_R=blocks_out,
        operator_quality=operator_quality,
        r_truncation_edge_ratio=trunc_ratio,
        projection_train_err=train_err,
        projection_offgrid_err=offgrid_err,
        provenance=prov,
    )


def _spinor_pauli_matrices_ao(counts: list[int]) -> tuple[sp.csc_matrix, sp.csc_matrix, sp.csc_matrix]:
    """Build Sigma_x, Sigma_y, Sigma_z in DeepH atom-local [orb_up; orb_dn] basis."""
    n_ao = sum(counts)
    rows_x, cols_x, vals_x = [], [], []
    rows_y, cols_y, vals_y = [], [], []
    rows_z, cols_z, vals_z = [], [], []
    start = 0
    for c in counts:
        if c % 2 != 0:
            raise AWError(ERR_INPUT_INVALID, f"Spinful atom orbital count must be even, got {c}")
        h = c // 2
        idx_u = np.arange(start, start + h, dtype=np.int64)
        idx_d = np.arange(start + h, start + c, dtype=np.int64)
        ones = np.ones(h, dtype=np.complex128)
        # sigma_x
        rows_x.extend([idx_u, idx_d])
        cols_x.extend([idx_d, idx_u])
        vals_x.extend([ones, ones])
        # sigma_y
        rows_y.extend([idx_u, idx_d])
        cols_y.extend([idx_d, idx_u])
        vals_y.extend([-1j * ones, 1j * ones])
        # sigma_z
        rows_z.extend([idx_u, idx_d])
        cols_z.extend([idx_u, idx_d])
        vals_z.extend([ones, -ones])
        start += c

    def _mk(rs, cs, vs) -> sp.csc_matrix:
        m = sp.csc_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(n_ao, n_ao), dtype=np.complex128)
        return m

    return _mk(rows_x, cols_x, vals_x), _mk(rows_y, cols_y, vals_y), _mk(rows_z, cols_z, vals_z)


def build_ao_spin_operators(
    ir: TightBindingIR,
    *,
    spin_mode: Optional[SpinMode] = None,
    collinear_channel: Optional[str] = None,
) -> tuple[Optional[tuple[dict[tuple[int, int, int], sp.csc_matrix], ...]], str, dict[str, Any]]:
    """Build AO spin operators (Sx, Sy, Sz) in hbar/2 units with explicit spin_operator_mode.

    Handles spinless (returns None), collinear (split or full), noncollinear SOC, and
    noncollinear magnetic models, with spatial vs spin-dependent S(R) detection.
    """
    from .adapters.deeph import detect_spin_mode, spin_indices

    mode = spin_mode if spin_mode is not None else detect_spin_mode(ir)[0]
    if mode == SpinMode.SPINLESS:
        return None, "missing", {"reason": "spinless model has no spin operator"}

    if not ir.spinful:
        # Collinear single-channel extracted IR: S_z = +/- 0.5 * S(R), S_x/S_y absent or 0
        if mode == SpinMode.COLLINEAR and collinear_channel in ("up", "dn"):
            sgn = 0.5 if collinear_channel == "up" else -0.5
            sz = {r: (sgn * mat).tocsc() for r, mat in ir.S_R.items()}
            z_zero = {r: sp.csc_matrix((ir.n_ao, ir.n_ao), dtype=np.complex128) for r in ir.S_R}
            return (z_zero, z_zero, sz), "collinear_diagonal", {
                "channel": collinear_channel,
                "note": "single collinear spin channel; S_z = +/- 0.5 * S(R), transverse Sx/Sy zero",
            }
        return None, "missing", {"reason": f"non-spinful IR with spin_mode={mode.value} cannot construct spin operators"}

    up, dn = spin_indices(ir.counts)
    # Check if S(R) is spin-independent spatial overlap (Suu == Sdd and Sud == 0)
    max_s_diff = 0.0
    max_s_coup = 0.0
    for mat in ir.S_R.values():
        suu = mat[up, :][:, up]
        sdd = mat[dn, :][:, dn]
        sud = mat[up, :][:, dn]
        sdu = mat[dn, :][:, up]
        d = suu - sdd
        if d.nnz > 0:
            max_s_diff = max(max_s_diff, float(np.max(np.abs(d.data))))
        if sud.nnz > 0:
            max_s_coup = max(max_s_coup, float(np.max(np.abs(sud.data))))
        if sdu.nnz > 0:
            max_s_coup = max(max_s_coup, float(np.max(np.abs(sdu.data))))

    sig_x, sig_y, sig_z = _spinor_pauli_matrices_ao(ir.counts)
    spatial_s = (max_s_diff <= 1e-10) and (max_s_coup <= 1e-10)

    sx_R: dict[tuple[int, int, int], sp.csc_matrix] = {}
    sy_R: dict[tuple[int, int, int], sp.csc_matrix] = {}
    sz_R: dict[tuple[int, int, int], sp.csc_matrix] = {}

    if spatial_s:
        # Exact S_alpha(R) = 0.5 * Sigma_alpha * S(R) (commutes with spatial S(R))
        for r, s_mat in ir.S_R.items():
            sx_R[r] = (0.5 * (sig_x @ s_mat)).tocsc()
            sy_R[r] = (0.5 * (sig_y @ s_mat)).tocsc()
            sz_R[r] = (0.5 * (sig_z @ s_mat)).tocsc()
        return (sx_R, sy_R, sz_R), "exact_ao_projected", {
            "spin_independent_overlap": True,
            "max_suu_sdd_diff": max_s_diff,
            "max_sud_coupling": max_s_coup,
        }

    # Spin-dependent S(R): Hermitian symmetrized 0.25 * (Sigma_alpha S(R) + S(R) Sigma_alpha)
    for r, s_mat in ir.S_R.items():
        sx_R[r] = (0.25 * (sig_x @ s_mat + s_mat @ sig_x)).tocsc()
        sy_R[r] = (0.25 * (sig_y @ s_mat + s_mat @ sig_y)).tocsc()
        sz_R[r] = (0.25 * (sig_z @ s_mat + s_mat @ sig_z)).tocsc()
    return (sx_R, sy_R, sz_R), "approx_spin_channel", {
        "spin_independent_overlap": False,
        "max_suu_sdd_diff": max_s_diff,
        "max_sud_coupling": max_s_coup,
        "note": "spin-dependent S(R): used Hermitian overlap-symmetrized 0.25*(Sigma*S + S*Sigma)",
    }


def compute_lowdin_spin_k(S_k: np.ndarray, counts: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Lowdin k-space spin matrix S^{1/2} (0.5 Sigma_alpha) S^{1/2} for spin-dependent S(k)."""
    S_h = 0.5 * (S_k + S_k.conj().T)
    evals, evecs = np.linalg.eigh(S_h)
    evals = np.maximum(evals, 1e-14)
    s_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.conj().T
    sx, sy, sz = _spinor_pauli_matrices_ao(counts)
    return (
        0.5 * (s_half @ sx.toarray() @ s_half),
        0.5 * (s_half @ sy.toarray() @ s_half),
        0.5 * (s_half @ sz.toarray() @ s_half),
    )


def build_ao_subset_operator(
    ir: TightBindingIR,
    indices: Sequence[int],
) -> dict[tuple[int, int, int], sp.csc_matrix]:
    """Build Hermitian S-metric subset operator 0.5*(D_I S(R) + S(R) D_I) summing to S(R) across partitions."""
    mask = np.zeros(ir.n_ao, dtype=np.float64)
    for idx in indices:
        if not (0 <= int(idx) < ir.n_ao):
            raise AWError(ERR_INPUT_INVALID, f"AO index {idx} out of range 0..{ir.n_ao - 1}")
        mask[int(idx)] = 1.0
    D_I = sp.diags([mask], [0], format="csc", dtype=np.complex128)
    return {r: (0.5 * (D_I @ s_mat + s_mat @ D_I)).tocsc() for r, s_mat in ir.S_R.items()}


def build_atom_operators(
    ir: TightBindingIR,
    *,
    species_filter: Optional[str] = None,
) -> dict[str, dict[tuple[int, int, int], sp.csc_matrix]]:
    """Build per-atom or per-species AO operators."""
    starts = np.cumsum([0] + ir.counts)
    out: dict[str, dict[tuple[int, int, int], sp.csc_matrix]] = {}
    if ir.shells:
        by_atom: dict[int, tuple[str, list[int]]] = {}
        for sh in ir.shells:
            sp_name, idxs = by_atom.setdefault(sh.atom, (sh.species, []))
            idxs.extend(range(sh.start, sh.stop))
        for a in sorted(by_atom):
            sp_name, idxs = by_atom[a]
            if species_filter is not None and sp_name != species_filter:
                continue
            out[f"atom:{a}:{sp_name}"] = build_ao_subset_operator(ir, sorted(set(idxs)))
    else:
        for a, c in enumerate(ir.counts):
            out[f"atom:{a + 1}"] = build_ao_subset_operator(ir, range(int(starts[a]), int(starts[a + 1])))
    return out


def build_orbital_operators(ir: TightBindingIR) -> dict[str, dict[tuple[int, int, int], sp.csc_matrix]]:
    """Build angular-momentum-resolved (s/p/d/f) AO operators from orbital shells."""
    l_names = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}
    by_l: dict[int, list[int]] = {}
    for sh in ir.shells:
        by_l.setdefault(sh.l, []).extend(range(sh.start, sh.stop))
    return {
        f"orbital:{l_names.get(l_val, f'l{l_val}')}": build_ao_subset_operator(ir, sorted(set(idxs)))
        for l_val, idxs in sorted(by_l.items())
    }


def build_layer_operators(
    ir: TightBindingIR,
    *,
    axis: int = 2,
    z_split: Optional[float] = None,
    labels: Optional[Sequence[str]] = None,
) -> dict[str, dict[tuple[int, int, int], sp.csc_matrix]]:
    """Build layer-resolved AO operators along a Cartesian coordinate (default z)."""
    coords = ir.orbital_positions[axis]
    if z_split is None:
        z_split = float(0.5 * (np.min(coords) + np.max(coords)))
    bot = np.where(coords <= z_split)[0].tolist()
    top = np.where(coords > z_split)[0].tolist()
    lbl_bot, lbl_top = (labels[0], labels[1]) if (labels is not None and len(labels) >= 2) else ("bottom", "top")
    out: dict[str, dict[tuple[int, int, int], sp.csc_matrix]] = {}
    if bot:
        out[f"layer:{lbl_bot}"] = build_ao_subset_operator(ir, bot)
    if top:
        out[f"layer:{lbl_top}"] = build_ao_subset_operator(ir, top)
    return out


def build_sublattice_operators(
    ir: TightBindingIR,
    sublattice_map: Mapping[str, Sequence[int]],
) -> dict[str, dict[tuple[int, int, int], sp.csc_matrix]]:
    """Build sublattice-resolved AO operators given {sublattice_name: atom_indices_0based}."""
    starts = np.cumsum([0] + ir.counts)
    out: dict[str, dict[tuple[int, int, int], sp.csc_matrix]] = {}
    for name, atom_ids in sublattice_map.items():
        orb_ids: list[int] = []
        for a in atom_ids:
            if not (0 <= int(a) < len(ir.counts)):
                raise AWError(ERR_INPUT_INVALID, f"Atom index {a} out of range 0..{len(ir.counts) - 1}")
            orb_ids.extend(range(int(starts[a]), int(starts[a + 1])))
        out[f"sublattice:{name}"] = build_ao_subset_operator(ir, orb_ids)
    return out


def build_symmetry_operator(
    ir: TightBindingIR,
    U_sym_ao: np.ndarray,
) -> dict[tuple[int, int, int], sp.csc_matrix]:
    """Build Hermitian S-dressed AO symmetry operator 0.5*(U_sym^H S(R) + S(R) U_sym) or 0.5*(S U + U S)."""
    U = np.asarray(U_sym_ao, dtype=np.complex128)
    if U.shape != (ir.n_ao, ir.n_ao):
        raise AWError(ERR_INPUT_INVALID, f"U_sym_ao shape {U.shape} != {(ir.n_ao, ir.n_ao)}")
    U_sp = sp.csc_matrix(U)
    # Use Hermitian part if U_sym is Hermitian (mirror/inversion/C2) or S*U for general check
    U_h = 0.5 * (U_sp + U_sp.getH())
    return {r: (0.5 * (U_h @ s_mat + s_mat @ U_h)).tocsc() for r, s_mat in ir.S_R.items()}


def build_energy_weighted_operator(
    ir: TightBindingIR,
    ao_subset_blocks: Optional[dict[tuple[int, int, int], sp.csc_matrix]] = None,
) -> Callable[[np.ndarray], list[np.ndarray]]:
    """Return k-evaluator for Hermitian energy-weighted operator 0.5*(H(k) S(k)^-1 P(k) + P(k) S(k)^-1 H(k))."""
    def _eval(k_frac: np.ndarray) -> list[np.ndarray]:
        Hk = ir.bloch_H(k_frac, dense=True)
        Sk = ir.bloch_S(k_frac, dense=True)
        if ao_subset_blocks is None:
            return [Hk]
        Pk = _eval_ao_k(ao_subset_blocks, k_frac, ir.n_ao)
        Pk = 0.5 * (Pk + Pk.conj().T)
        S_inv_P = la.solve(Sk, Pk, assume_a="pos")
        op = 0.5 * (Hk @ S_inv_P + S_inv_P.conj().T @ Hk)
        return [0.5 * (op + op.conj().T)]

    return _eval


def _real_harmonic_L_block(l_val: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Lx, Ly, Lz) in the real spherical harmonic basis (OpenMX/DeepH-v0 convention) for l <= 3."""
    dim = 2 * l_val + 1
    if l_val == 0:
        z = np.zeros((1, 1), dtype=np.complex128)
        return z, z, z
    if l_val == 1:
        # OpenMX order: px, py, pz -> L_i |p_j> = i eps_{ijk} |p_k> => (L_a)_{bc} = -i eps_{abc}
        Lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
        Ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]], dtype=np.complex128)
        Lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128)
        return Lx, Ly, Lz

    # For l=2, 3 construct via standard |l, m> ladder operators and transform to OpenMX real harmonics
    ms = np.arange(l_val, -l_val - 1, -1, dtype=np.float64)
    Lp = np.zeros((dim, dim), dtype=np.complex128)
    Lm = np.zeros((dim, dim), dtype=np.complex128)
    Lz_c = np.diag(ms.astype(np.complex128))
    for i in range(dim - 1):
        m = ms[i + 1]
        val = np.sqrt(l_val * (l_val + 1) - m * (m + 1))
        Lp[i, i + 1] = val
        Lm[i + 1, i] = val
    Lx_c = 0.5 * (Lp + Lm)
    Ly_c = -0.5j * (Lp - Lm)

    # Unitary C -> real harmonic basis (columns = real harmonics in |l, +l>, ..., |l, -l> basis)
    idx_m = {int(m): i for i, m in enumerate(ms)}
    U = np.zeros((dim, dim), dtype=np.complex128)
    inv_rt2 = 1.0 / np.sqrt(2.0)
    if l_val == 2:
        # OpenMX d order: dz2, dx2-y2, dxy, dxz, dyz
        U[idx_m[0], 0] = 1.0
        U[idx_m[2], 1] = inv_rt2; U[idx_m[-2], 1] = inv_rt2
        U[idx_m[2], 2] = -1j * inv_rt2; U[idx_m[-2], 2] = 1j * inv_rt2
        U[idx_m[1], 3] = -inv_rt2; U[idx_m[-1], 3] = inv_rt2
        U[idx_m[1], 4] = 1j * inv_rt2; U[idx_m[-1], 4] = 1j * inv_rt2
    elif l_val == 3:
        # OpenMX f order: z(5z2-3r2), x(5z2-r2), y(5z2-r2), z(x2-y2), xyz, x(x2-3y2), y(3x2-y2)
        U[idx_m[0], 0] = 1.0
        U[idx_m[1], 1] = -inv_rt2; U[idx_m[-1], 1] = inv_rt2
        U[idx_m[1], 2] = 1j * inv_rt2; U[idx_m[-1], 2] = 1j * inv_rt2
        U[idx_m[2], 3] = inv_rt2; U[idx_m[-2], 3] = inv_rt2
        U[idx_m[2], 4] = -1j * inv_rt2; U[idx_m[-2], 4] = 1j * inv_rt2
        U[idx_m[3], 5] = -inv_rt2; U[idx_m[-3], 5] = inv_rt2
        U[idx_m[3], 6] = 1j * inv_rt2; U[idx_m[-3], 6] = 1j * inv_rt2
    else:
        z = np.zeros((dim, dim), dtype=np.complex128)
        return z, z, z

    return (
        U.conj().T @ Lx_c @ U,
        U.conj().T @ Ly_c @ U,
        U.conj().T @ Lz_c @ U,
    )


def build_orbital_moment_operators(
    ir: TightBindingIR,
) -> tuple[tuple[dict[tuple[int, int, int], sp.csc_matrix], ...], str]:
    """Build intra-atomic AO orbital angular momentum operators (Lx, Ly, Lz) dressed by S(R).

    Returns ((Lx_R, Ly_R, Lz_R), operator_quality='approximate').
    Marked 'approximate' because intra-atomic L omits itinerant inter-site Berry orbital moment.
    """
    Lx0 = np.zeros((ir.n_ao, ir.n_ao), dtype=np.complex128)
    Ly0 = np.zeros((ir.n_ao, ir.n_ao), dtype=np.complex128)
    Lz0 = np.zeros((ir.n_ao, ir.n_ao), dtype=np.complex128)
    for sh in ir.shells:
        if 0 <= sh.l <= 3 and sh.dim == (2 * sh.l + 1):
            bx, by, bz = _real_harmonic_L_block(sh.l)
            sl = slice(sh.start, sh.stop)
            Lx0[sl, sl] = bx
            Ly0[sl, sl] = by
            Lz0[sl, sl] = bz
    Lx_sp, Ly_sp, Lz_sp = sp.csc_matrix(Lx0), sp.csc_matrix(Ly0), sp.csc_matrix(Lz0)
    out = tuple(
        {r: (0.5 * (L_sp @ s_mat + s_mat @ L_sp)).tocsc() for r, s_mat in ir.S_R.items()}
        for L_sp in (Lx_sp, Ly_sp, Lz_sp)
    )
    return out, "approximate"


def build_covariant_position_operator(
    model: WannierModel,
) -> Optional[ProjectedOperatorRecord]:
    """Build real-space covariant position operator r_cov(R) (zeroing off-diagonal inter-band gauge artefacts at R=0)."""
    if model.r_R is None:
        return None
    idx0 = np.where((model.R[:, 0] == 0) & (model.R[:, 1] == 0) & (model.R[:, 2] == 0))[0]
    blocks = model.r_R.copy()
    if len(idx0):
        # Extract diagonal center part at R=0 as Wannier-center covariant reference
        i0 = int(idx0[0])
        for ax in range(3):
            blocks[i0, ax] = np.diag(np.diag(blocks[i0, ax]))
    return ProjectedOperatorRecord(
        name="covariant_r",
        kind="covariant",
        R=model.R.copy(),
        deg=model.deg.copy(),
        blocks_R=blocks,
        operator_quality="computed" if model.position_operator_mode in ("exact_continuum_ao", "tight_binding_diagonal_or_tb_only") else "approximate",
        r_truncation_edge_ratio=_r_truncation_ratio(model.R, blocks, model.lattice_rows),
        provenance={"position_operator_mode": model.position_operator_mode},
    )


def write_spn(
    path: str | Path,
    spin_k_list: Sequence[np.ndarray],
    *,
    header: str = "AutoWannier spin matrices (Pauli sigma_alpha)",
    input_is_spin_half: bool = True,
) -> Path:
    """Write Wannier90 formatted `.spn` storing upper-triangular packed Pauli sigma_alpha(k) (m <= n).

    Args:
        spin_k_list: list of nk arrays of shape (3, nb, nb) representing S_alpha(k) (or sigma_alpha if input_is_spin_half=False).
        input_is_spin_half: if True, multiply by 2.0 so .spn contains standard Wannier90 Pauli <u_m|sigma|u_n>.
    """
    nk = len(spin_k_list)
    if nk == 0:
        raise AWError(ERR_INPUT_INVALID, "Cannot write empty .spn file")
    first = np.asarray(spin_k_list[0], dtype=np.complex128)
    if first.ndim != 3 or first.shape[0] != 3 or first.shape[1] != first.shape[2]:
        raise AWError(ERR_INPUT_INVALID, f"Expected spin_k shape (3, nb, nb), got {first.shape}")
    nb = first.shape[1]
    scale = 2.0 if input_is_spin_half else 1.0

    lines: list[str] = [header[:60], f"{nb} {nk}"]
    for ik in range(nk):
        sk = np.asarray(spin_k_list[ik], dtype=np.complex128) * scale
        if sk.shape != (3, nb, nb):
            raise AWError(ERR_INPUT_INVALID, f"Inconsistent spin_k shape at k={ik}: {sk.shape}")
        for n in range(nb):
            for m in range(n + 1):
                sx = sk[0, m, n]
                sy = sk[1, m, n]
                sz = sk[2, m, n]
                lines.append(f"{sx.real:26.16e} {sx.imag:26.16e}")
                lines.append(f"{sy.real:26.16e} {sy.imag:26.16e}")
                lines.append(f"{sz.real:26.16e} {sz.imag:26.16e}")
    out = Path(path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def read_spn(
    path: str | Path,
    *,
    return_spin_half: bool = True,
) -> tuple[str, int, int, np.ndarray]:
    """Read Wannier90 formatted `.spn` -> (header, nb, nk, S_k of shape (nk, 3, nb, nb))."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing .spn file: {p}")
    raw_lines = p.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 3:
        raise AWError(ERR_INPUT_FORMAT, f"Truncated .spn file: {p}")
    header = raw_lines[0].strip()
    tokens: list[str] = []
    for ln in raw_lines[1:]:
        s = ln.strip()
        if s:
            tokens.extend(s.split())
    if len(tokens) < 2:
        raise AWError(ERR_INPUT_FORMAT, f"Missing nb/nk in .spn file: {p}")
    nb = int(tokens[0])
    nk = int(tokens[1])
    n_pairs = (nb * (nb + 1)) // 2
    expected_floats = nk * n_pairs * 6
    vals = [float(x) for x in tokens[2:]]
    if len(vals) < expected_floats:
        raise AWError(ERR_INPUT_FORMAT, f"Truncated .spn data in {p}: expected {expected_floats} floats, got {len(vals)}")

    scale = 0.5 if return_spin_half else 1.0
    out = np.zeros((nk, 3, nb, nb), dtype=np.complex128)
    pos = 0
    for ik in range(nk):
        for n in range(nb):
            for m in range(n + 1):
                sx = complex(vals[pos], vals[pos + 1]) * scale
                sy = complex(vals[pos + 2], vals[pos + 3]) * scale
                sz = complex(vals[pos + 4], vals[pos + 5]) * scale
                pos += 6
                out[ik, 0, m, n] = sx
                out[ik, 1, m, n] = sy
                out[ik, 2, m, n] = sz
                if m != n:
                    out[ik, 0, n, m] = np.conj(sx)
                    out[ik, 1, n, m] = np.conj(sy)
                    out[ik, 2, n, m] = np.conj(sz)
    return header, nb, nk, out


def load_streamed_operators(ops_h5: str | Path) -> dict[str, Any]:
    """Load exact streamed Wannier operators (r_W_R, optional Q_W_R and S_W_R) from workflow/large_operators.jl HDF5."""
    import json
    import h5py

    p = Path(ops_h5)
    if not p.is_file():
        raise FileNotFoundError(f"Missing streamed operators HDF5: {p}")
    with h5py.File(p, "r") as f:
        R = np.asarray(f["R"][:], dtype=np.int64)
        if R.ndim == 2 and R.shape[0] == 3 and R.shape[1] != 3:
            R = R.T.copy()
        deg = np.asarray(f["deg"][:], dtype=np.float64).ravel()
        r_R = np.asarray(f["r_W_R_re"][:], dtype=np.float64) + 1j * np.asarray(f["r_W_R_im"][:], dtype=np.float64)
        Q_R = None
        if "Q_W_R_re" in f and "Q_W_R_im" in f:
            Q_R = np.asarray(f["Q_W_R_re"][:], dtype=np.float64) + 1j * np.asarray(f["Q_W_R_im"][:], dtype=np.float64)
        S_R = None
        if "S_W_R_re" in f and "S_W_R_im" in f:
            S_R = np.asarray(f["S_W_R_re"][:], dtype=np.float64) + 1j * np.asarray(f["S_W_R_im"][:], dtype=np.float64)
        raw_diag = f["diagnostics_json"][()] if "diagnostics_json" in f else "{}"
        diag_str = raw_diag.decode("utf-8") if isinstance(raw_diag, (bytes, np.bytes_)) else str(raw_diag)
        diagnostics = json.loads(diag_str)
    return {
        "R": R,
        "deg": deg,
        "r_R": r_R,
        "quadrupole_R": Q_R,
        "spin_R": S_R,
        "diagnostics": diagnostics,
    }


def attach_streamed_operators_to_model(
    model: WannierModel,
    ops_h5: str | Path,
) -> tuple[WannierModel, dict[str, Any]]:
    """Attach streamed exact Wannier r_R, quadrupole_R, and optional spin_R from large_operators.jl onto a WannierModel."""
    from dataclasses import replace

    bundle = load_streamed_operators(ops_h5)
    R_in = bundle["R"]
    r_in = bundle["r_R"]
    q_in = bundle["quadrupole_R"]
    s_in = bundle["spin_R"]
    nw = model.num_wann
    nr = len(model.R)
    if r_in.shape[-2:] != (nw, nw):
        raise AWError(ERR_INPUT_INVALID, f"Streamed operators nw={r_in.shape[-1]} != model num_wann={nw}")

    src_map = {(int(rv[0]), int(rv[1]), int(rv[2])): idx for idx, rv in enumerate(R_in)}
    r_aligned = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
    q_aligned = np.zeros((nr, 6, nw, nw), dtype=np.complex128) if q_in is not None else None
    s_aligned = np.zeros((nr, 3, nw, nw), dtype=np.complex128) if s_in is not None else None
    matched = 0
    for idx_dst, rv in enumerate(model.R):
        idx_src = src_map.get((int(rv[0]), int(rv[1]), int(rv[2])))
        if idx_src is not None:
            matched += 1
            r_aligned[idx_dst] = r_in[idx_src]
            if q_aligned is not None:
                q_aligned[idx_dst] = q_in[idx_src]
            if s_aligned is not None:
                s_aligned[idx_dst] = s_in[idx_src]
    if matched == 0:
        raise AWError(ERR_INPUT_INVALID, "No overlapping Wigner-Seitz R vectors between model and streamed operators HDF5")

    prov = dict(model.provenance)
    prov["streamed_large_operators"] = dict(bundle["diagnostics"], matched_R_vectors=int(matched), total_R_vectors=int(nr))
    new_model = replace(
        model,
        r_R=r_aligned,
        quadrupole_R=q_aligned if q_aligned is not None else model.quadrupole_R,
        spin_R=s_aligned if s_aligned is not None else model.spin_R,
        position_operator_mode="exact_continuum_ao",
        spin_operator_mode="exact_ao_projected" if s_aligned is not None else model.spin_operator_mode,
        provenance=prov,
    )
    return new_model, bundle["diagnostics"]
