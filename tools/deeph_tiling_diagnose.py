#!/usr/bin/env python3
"""Generalized 2D/3D Multi-Species Periodic Spatial Tiling & Seam-Artifact Diagnostic Tool for DeepH-pack.

Supports:
  1. `plan`: Partition any 2D or 3D multi-species POSCAR + overlap.h5 into (tx, ty, tz) periodic tiles
     with configurable halo radius `halo_A` and fractional grid origin shift `shift` (to control exact
     seam distance from localized defects or moiré centers).
  2. `run-tiles`: Execute HPRO overlap + real DeepH-UMM `deeph-infer` on a subset of tiles (parallelizable
     across cluster nodes/accounts) and extract core-atom Hamiltonian blocks indexed by global atom pairs.
  3. `assemble`: Stitch completed tiles into global `hamiltonian_pred.h5` (handling arbitrary multi-species
     chunk_shapes directly from global `overlap.h5`), compute exact cross-tile stitch discrepancy &
     Hermiticity diagnostics before symmetrization, and write `seam_diagnostic.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
import h5py
import numpy as np

DOCK_EXE = "/home/public1/zhaobh/.uvenv/deeph-1.0.6/bin/dock"
DEEPH_INFER = "/home/public1/zhaobh/.uvenv/deeph-1.0.6/bin/deeph-infer"
DEFAULT_MODEL = "/home/zhaobh/dftcourse/example/DeepH-UMM.D20k-OpenMX.P48M-Eagle/model"
DEFAULT_BASIS = "/home/zhaobh/dftcourse/example/DeepH-UMM.D20k-OpenMX.P48M-Eagle/model/species/basis"


def read_poscar(path: Path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    scale = float(lines[1])
    cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]) * scale
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    mode = lines[7].lower()
    n_tot = sum(counts)
    coords = np.array([[float(x) for x in lines[8 + i].split()[:3]] for i in range(n_tot)])
    frac = coords @ np.linalg.inv(cell) if (mode.startswith("c") or mode.startswith("k")) else coords
    elems = []
    for sp, cnt in zip(species, counts):
        elems.extend([sp] * cnt)
    return cell, elems, frac


def write_poscar_ordered(path: Path, title: str, cell: np.ndarray, elems: list[str], frac: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    order = []
    for e in elems:
        if e not in order:
            order.append(e)
    sp_out, cnt_out, idx_all = [], [], []
    for sp in order:
        idx = [i for i, e in enumerate(elems) if e == sp]
        sp_out.append(sp)
        cnt_out.append(len(idx))
        idx_all.extend(idx)
    idx_all = np.array(idx_all, dtype=np.int64)
    all_f = frac[idx_all]
    with path.open("w") as f:
        print(title, file=f)
        print("1.0", file=f)
        for row in cell:
            print(f"{row[0]:20.14f} {row[1]:20.14f} {row[2]:20.14f}", file=f)
        print(" ".join(sp_out), file=f)
        print(" ".join(str(c) for c in cnt_out), file=f)
        print("Direct", file=f)
        for row in all_f:
            print(f"{row[0]:20.14f} {row[1]:20.14f} {row[2]:20.14f}", file=f)
    return idx_all


def cmd_plan(args):
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    poscar = Path(args.poscar)
    cell, elems, frac = read_poscar(poscar)
    n_atoms = len(elems)
    tx, ty, tz = args.tiles
    sx, sy, sz = args.shift
    halo = float(args.halo)
    pad_vac = float(args.tile_vacuum)

    vol = abs(float(np.linalg.det(cell)))
    h_perp = np.array([
        vol / np.linalg.norm(np.cross(cell[1], cell[2])),
        vol / np.linalg.norm(np.cross(cell[2], cell[0])),
        vol / np.linalg.norm(np.cross(cell[0], cell[1])),
    ])

    frac_mod = np.mod(frac, 1.0)
    f_sh = np.mod(frac_mod - np.array([sx, sy, sz]), 1.0)

    f_halo = np.array([
        halo / h_perp[0] if tx > 1 else 0.0,
        halo / h_perp[1] if ty > 1 else 0.0,
        halo / h_perp[2] if tz > 1 else 0.0,
    ])

    # Determine how many periodic images are needed along each tiled axis
    n_img = [
        max(1, int(math.ceil(f_halo[0] + 1.0 / tx))) if tx > 1 else 0,
        max(1, int(math.ceil(f_halo[1] + 1.0 / ty))) if ty > 1 else 0,
        max(1, int(math.ceil(f_halo[2] + 1.0 / tz))) if tz > 1 else 0,
    ]
    img_ranges = [range(-k, k + 1) if k > 0 else [0] for k in n_img]

    img_fsh = []
    img_meta = []
    for rx in img_ranges[0]:
        for ry in img_ranges[1]:
            for rz in img_ranges[2]:
                shift_r = np.array([rx, ry, rz], dtype=np.float64)
                img_fsh.append(f_sh + shift_r)
                m = np.empty((n_atoms, 4), dtype=np.int32)
                m[:, 0] = rx; m[:, 1] = ry; m[:, 2] = rz; m[:, 3] = np.arange(n_atoms, dtype=np.int32)
                img_meta.append(m)
    all_fsh = np.vstack(img_fsh)
    all_meta = np.vstack(img_meta)

    tiles_info = []
    tid = 0
    for ix in range(tx):
        for iy in range(ty):
            for iz in range(tz):
                lo = np.array([ix / tx, iy / ty, iz / tz])
                hi = np.array([(ix + 1) / tx, (iy + 1) / ty, (iz + 1) / tz])
                in_core_mask = (
                    (all_meta[:, 0] == 0) & (all_meta[:, 1] == 0) & (all_meta[:, 2] == 0)
                    & (all_fsh[:, 0] >= lo[0] - 1e-12) & (all_fsh[:, 0] < hi[0] - 1e-12 if ix < tx - 1 else all_fsh[:, 0] <= 1.0 + 1e-12)
                    & (all_fsh[:, 1] >= lo[1] - 1e-12) & (all_fsh[:, 1] < hi[1] - 1e-12 if iy < ty - 1 else all_fsh[:, 1] <= 1.0 + 1e-12)
                    & (all_fsh[:, 2] >= lo[2] - 1e-12) & (all_fsh[:, 2] < hi[2] - 1e-12 if iz < tz - 1 else all_fsh[:, 2] <= 1.0 + 1e-12)
                )
                lo_h = np.where(np.array([tx, ty, tz]) > 1, lo - f_halo, -1e-9)
                hi_h = np.where(np.array([tx, ty, tz]) > 1, hi + f_halo, 1.0 + 1e-9)
                in_box = (
                    (all_fsh[:, 0] >= lo_h[0]) & (all_fsh[:, 0] <= hi_h[0])
                    & (all_fsh[:, 1] >= lo_h[1]) & (all_fsh[:, 1] <= hi_h[1])
                    & (all_fsh[:, 2] >= lo_h[2]) & (all_fsh[:, 2] <= hi_h[2])
                )
                sel = np.where(in_box)[0]
                is_core_sel = in_core_mask[sel]
                meta_sel = all_meta[sel]

                span_frac = np.array([
                    (hi_h[0] - lo_h[0]) if tx > 1 else 1.0,
                    (hi_h[1] - lo_h[1]) if ty > 1 else 1.0,
                    (hi_h[2] - lo_h[2]) if tz > 1 else 1.0,
                ])
                tile_cell = cell.copy()
                f_local = all_fsh[sel].copy()
                for a, ta in enumerate((tx, ty, tz)):
                    if ta > 1:
                        phys_len = span_frac[a] * np.linalg.norm(cell[a])
                        box_len = phys_len + pad_vac
                        scale_a = box_len / np.linalg.norm(cell[a])
                        tile_cell[a] = cell[a] * scale_a
                        f_local[:, a] = ((f_local[:, a] - lo_h[a]) * np.linalg.norm(cell[a]) + 0.5 * pad_vac) / box_len
                    else:
                        f_local[:, a] = frac_mod[meta_sel[:, 3], a]

                # Exact global image vector R_exact so (f_local @ tile_cell) differs from
                # ((frac_mod[orig] + R_exact) @ cell) ONLY by a constant translation vector!
                r_exact = np.rint(all_fsh[sel] + np.array([sx, sy, sz]) - frac_mod[meta_sel[:, 3]]).astype(np.int32)
                for a, ta in enumerate((tx, ty, tz)):
                    if ta == 1:
                        r_exact[:, a] = 0
                meta_global = np.column_stack([r_exact, meta_sel[:, 3]]).astype(np.int32)

                tname = f"t{tid:02d}_x{ix}_y{iy}_z{iz}"
                tdir = work / "tiles" / tname
                in_dir = tdir / "inputs" / "dft" / "group" / tname
                elems_sel = [elems[int(i)] for i in meta_sel[:, 3]]
                perm = write_poscar_ordered(in_dir / "POSCAR", f"{tname} core={int(is_core_sel.sum())} tot={len(sel)}", tile_cell, elems_sel, f_local)
                meta_ordered = meta_global[perm]
                is_core_ordered = is_core_sel[perm]
                np.savez_compressed(tdir / "tile_meta.npz", meta=meta_ordered, is_core=is_core_ordered)

                toml = f"""[system]
note = "{tname} tiled DeepH-UMM inference"
device = "cpu"
float_type = "fp32"
random_seed = 137
log_level = "info"
jax_memory_preallocate = true

[data]
inputs_dir = "{(tdir / 'inputs').resolve()}"
outputs_dir = "{(tdir / 'outputs').resolve()}"

[data.dft]
data_dir_depth = 1
validation_check = true

[data.graph]
dataset_name = "{tname}"
graph_type = "S"
storage_type = "memory"
parallel_num = 1
only_save_graph = false

[model]
model_dir = "{args.model_dir}"
load_model_type = "best"
load_model_epoch = -1

[process.infer]
output_type = "h5"
output_into = "to_input"
target_symmetrize = true
multi_way_jit_num = 1

[process.infer.dataloader]
batch_size = 1
"""
                (tdir / "infer.toml").write_text(toml)
                tiles_info.append({
                    "tid": tid, "name": tname, "ix": ix, "iy": iy, "iz": iz,
                    "n_core": int(is_core_ordered.sum()), "n_total": int(len(sel)),
                })
                tid += 1

    tot_core = sum(t["n_core"] for t in tiles_info)
    assert tot_core == n_atoms, f"Core atom sum {tot_core} != n_atoms {n_atoms}!"
    plan = {
        "poscar": str(poscar.resolve()),
        "overlap_h5": str(Path(args.overlap_h5).resolve()),
        "n_atoms": n_atoms,
        "tiles_grid": [tx, ty, tz],
        "shift": [sx, sy, sz],
        "halo_A": halo,
        "tile_vacuum_A": pad_vac,
        "h_perp_A": h_perp.tolist(),
        "tiles": tiles_info,
    }
    (work / "tile_plan.json").write_text(json.dumps(plan, indent=2))
    print(f"Planned {len(tiles_info)} tiles ({tx}x{ty}x{tz}, halo={halo} A, shift={args.shift}): "
          f"core={tot_core}/{n_atoms}, tile sizes={min(t['n_total'] for t in tiles_info)}..{max(t['n_total'] for t in tiles_info)} atoms")


def run_one_tile(work: Path, tname: str, threads: int = 24, basis: str = DEFAULT_BASIS):
    tdir = work / "tiles" / tname
    out_npz = tdir / f"{tname}_core.npz"
    out_met = tdir / f"{tname}_metrics.json"
    if out_npz.is_file() and out_met.is_file():
        print(f"[{tname}] Already completed, skipping.", flush=True)
        return

    in_struct = tdir / "inputs" / "dft" / "group" / tname
    poscar = in_struct / "POSCAR"
    t0 = time.time()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    subprocess.run(
        [DOCK_EXE, "compute", "overlap", str(poscar), basis, "openmx", "--ecut", "3600.0", "--kdense", "30.0", "--force"],
        check=True, env=env,
    )
    t_ov = time.time() - t0

    t1 = time.time()
    subprocess.run([DEEPH_INFER, str(tdir / "infer.toml")], check=True, env=env)
    t_inf = time.time() - t1

    tm = np.load(tdir / "tile_meta.npz")
    meta = tm["meta"]
    is_core = tm["is_core"]

    hpred = in_struct / "hamiltonian_pred.h5"
    assert hpred.is_file(), f"Missing {hpred}"
    with h5py.File(hpred, "r") as f:
        pairs = f["atom_pairs"][:]
        boundaries = f["chunk_boundaries"][:]
        shapes = f["chunk_shapes"][:]
        entries = f["entries"][:]

    core_keys = []
    core_blocks = []
    core_shapes = []
    for idx in range(len(pairs)):
        rx_t, ry_t, rz_t, i_t, j_t = (int(x) for x in pairs[idx])
        if not is_core[i_t]:
            continue
        mi = meta[i_t]
        mj = meta[j_t]
        gx = rx_t + int(mj[0] - mi[0])
        gy = ry_t + int(mj[1] - mi[1])
        gz = rz_t + int(mj[2] - mi[2])
        gi = int(mi[3])
        gj = int(mj[3])
        s0, s1 = int(boundaries[idx]), int(boundaries[idx + 1])
        core_keys.append((gx, gy, gz, gi, gj))
        core_shapes.append((int(shapes[idx, 0]), int(shapes[idx, 1])))
        core_blocks.append(entries[s0:s1].astype(np.float64))

    flat_entries = np.concatenate(core_blocks) if core_blocks else np.zeros(0, dtype=np.float64)
    lens = np.array([len(b) for b in core_blocks], dtype=np.int64)
    bounds_out = np.zeros(len(core_blocks) + 1, dtype=np.int64)
    bounds_out[1:] = np.cumsum(lens)

    np.savez_compressed(
        out_npz,
        keys=np.array(core_keys, dtype=np.int32),
        shapes=np.array(core_shapes, dtype=np.int32),
        boundaries=bounds_out,
        entries=flat_entries,
    )
    met = {
        "tile": tname, "n_pairs_core": len(core_keys),
        "overlap_s": round(t_ov, 2), "infer_s": round(t_inf, 2), "total_s": round(time.time() - t0, 2),
    }
    out_met.write_text(json.dumps(met, indent=2))
    print(f"[{tname}] DONE: {len(core_keys)} core pairs (ov={t_ov:.1f}s, inf={t_inf:.1f}s)", flush=True)


def cmd_run_tiles(args):
    work = Path(args.work_dir)
    plan = json.loads((work / "tile_plan.json").read_text())
    tiles = plan["tiles"]
    if args.tile_ids:
        wanted = set(args.tile_ids)
        tiles = [t for t in tiles if t["tid"] in wanted]
    for t in tiles:
        run_one_tile(work, t["name"], threads=args.threads, basis=args.basis)


def cmd_assemble(args):
    t0 = time.time()
    work = Path(args.work_dir)
    plan = json.loads((work / "tile_plan.json").read_text())
    tiles = plan["tiles"]
    ov_path = Path(args.overlap_h5) if args.overlap_h5 else Path(plan["overlap_h5"])
    out_dir = Path(args.out_dir) if args.out_dir else (work / "assembled")
    out_dir.mkdir(parents=True, exist_ok=True)

    atom_owner = np.full(plan["n_atoms"], -1, dtype=np.int32)
    for t in tiles:
        tdir = work / "tiles" / t["name"]
        tm = np.load(tdir / "tile_meta.npz")
        core_orig = tm["meta"][tm["is_core"], 3]
        atom_owner[core_orig] = t["tid"]
    assert np.all(atom_owner >= 0), "Unowned atom detected!"

    with h5py.File(ov_path, "r") as ref:
        pairs = ref["atom_pairs"][:]
        bounds = ref["chunk_boundaries"][:]
        shapes = ref["chunk_shapes"][:]
        n_pairs = len(pairs)
        tot_len = int(bounds[-1])
        lookup = {tuple(int(x) for x in p): idx for idx, p in enumerate(pairs)}
        reverse = np.array(
            [lookup[(-int(p[0]), -int(p[1]), -int(p[2]), int(p[4]), int(p[3]))] for p in pairs],
            dtype=np.int64,
        )

    seen = np.zeros(n_pairs, dtype=np.int32)
    raw_entries = np.zeros(tot_len, dtype=np.float64)

    for t in tiles:
        tdir = work / "tiles" / t["name"]
        part = np.load(tdir / f"{t['name']}_core.npz")
        keys = part["keys"]
        p_bounds = part["boundaries"]
        p_entries = part["entries"]
        for k_i in range(len(keys)):
            key = tuple(int(x) for x in keys[k_i])
            gid = lookup.get(key, -1)
            if gid < 0:
                continue
            g0, g1 = int(bounds[gid]), int(bounds[gid + 1])
            p0, p1 = int(p_bounds[k_i]), int(p_bounds[k_i + 1])
            assert (g1 - g0) == (p1 - p0), f"Block length mismatch at {key}: {g1-g0} vs {p1-p0}"
            raw_entries[g0:g1] = p_entries[p0:p1]
            seen[gid] += 1

    missing = int(np.sum(seen == 0))
    dup = int(np.sum(seen > 1))
    print(f"Coverage: matched={n_pairs - missing}/{n_pairs}, missing={missing}, duplicates={dup}", flush=True)
    assert missing == 0 and dup == 0, f"Coverage mismatch: missing={missing}, dup={dup}"

    intra_sq, intra_n, intra_max = 0.0, 0, 0.0
    cross_sq, cross_n, cross_max = 0.0, 0, 0.0
    sym_entries = np.empty_like(raw_entries)
    for gid in range(n_pairs):
        rid = int(reverse[gid])
        nr, nc = int(shapes[gid, 0]), int(shapes[gid, 1])
        g0, g1 = int(bounds[gid]), int(bounds[gid + 1])
        r0, r1 = int(bounds[rid]), int(bounds[rid + 1])
        M = raw_entries[g0:g1].reshape(nr, nc)
        M_rev = raw_entries[r0:r1].reshape(nc, nr).T
        diff = M - M_rev
        dmax = float(np.max(np.abs(diff)))
        dsq = float(np.sum(diff * diff))
        is_cross = (atom_owner[int(pairs[gid, 3])] != atom_owner[int(pairs[gid, 4])])
        if is_cross:
            cross_sq += dsq; cross_n += nr * nc; cross_max = max(cross_max, dmax)
        else:
            intra_sq += dsq; intra_n += nr * nc; intra_max = max(intra_max, dmax)
        sym_entries[g0:g1] = (0.5 * (M + M_rev)).reshape(-1)

    intra_rms_meV = math.sqrt(intra_sq / max(1, intra_n)) * 1000.0
    cross_rms_meV = math.sqrt(cross_sq / max(1, cross_n)) * 1000.0
    intra_max_meV = intra_max * 1000.0
    cross_max_meV = cross_max * 1000.0

    # Optional comparison against exact untiled reference hamiltonian_pred.h5 if provided!
    ref_cmp = {}
    if args.ref_h5 and Path(args.ref_h5).is_file():
        with h5py.File(args.ref_h5, "r") as rf:
            r_pairs = rf["atom_pairs"][:]
            r_bounds = rf["chunk_boundaries"][:]
            r_entries = rf["entries"][:]
            r_lookup = {tuple(int(x) for x in p): idx for idx, p in enumerate(r_pairs)}
            diff_all_sq, diff_all_n, diff_all_max = 0.0, 0, 0.0
            for gid in range(n_pairs):
                key = tuple(int(x) for x in pairs[gid])
                rid_ref = r_lookup[key]
                g0, g1 = int(bounds[gid]), int(bounds[gid + 1])
                e0, e1 = int(r_bounds[rid_ref]), int(r_bounds[rid_ref + 1])
                d = sym_entries[g0:g1] - r_entries[e0:e1]
                diff_all_sq += float(np.sum(d * d))
                diff_all_n += len(d)
                diff_all_max = max(diff_all_max, float(np.max(np.abs(d))))
            ref_cmp = {
                "vs_untiled_rms_meV": round(math.sqrt(diff_all_sq / max(1, diff_all_n)) * 1000.0, 6),
                "vs_untiled_max_meV": round(diff_all_max * 1000.0, 6),
            }

    out_h5 = out_dir / "hamiltonian_pred.h5"
    with h5py.File(ov_path, "r") as ref, h5py.File(out_h5, "w") as out:
        for k in ("atom_pairs", "chunk_boundaries", "chunk_shapes"):
            out.create_dataset(k, data=ref[k][:])
        out.create_dataset("entries", data=sym_entries)
        for ak, av in ref.attrs.items():
            out.attrs[ak] = av

    diag = {
        "n_atoms": plan["n_atoms"],
        "tiles_grid": plan["tiles_grid"],
        "shift": plan["shift"],
        "halo_A": plan["halo_A"],
        "n_pairs": int(n_pairs),
        "intra_tile_herm_rms_meV": round(intra_rms_meV, 6),
        "intra_tile_herm_max_meV": round(intra_max_meV, 6),
        "cross_tile_stitch_rms_meV": round(cross_rms_meV, 6),
        "cross_tile_stitch_max_meV": round(cross_max_meV, 6),
        "stitch_to_intra_ratio": round(cross_rms_meV / max(1e-9, intra_rms_meV), 3),
        "assemble_seconds": round(time.time() - t0, 2),
        "out_h5": str(out_h5),
        **ref_cmp,
    }
    (out_dir / "seam_diagnostic.json").write_text(json.dumps(diag, indent=2))
    print(f"SEAM DIAGNOSTIC: intra_rms={intra_rms_meV:.4f} meV, cross_stitch_rms={cross_rms_meV:.4f} meV "
          f"(max {cross_max_meV:.4f}), ratio={diag['stitch_to_intra_ratio']:.2f}x"
          + (f", vs_untiled_rms={ref_cmp['vs_untiled_rms_meV']:.4f} meV (max {ref_cmp['vs_untiled_max_meV']:.4f})" if ref_cmp else "")
          + f" -> {out_h5}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generalized 2D/3D DeepH Spatial Tiling & Seam Diagnostics")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--poscar", required=True)
    p_plan.add_argument("--overlap-h5", required=True)
    p_plan.add_argument("--work-dir", required=True)
    p_plan.add_argument("--tiles", nargs=3, type=int, required=True)
    p_plan.add_argument("--shift", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    p_plan.add_argument("--halo", type=float, default=18.0)
    p_plan.add_argument("--tile-vacuum", type=float, default=18.0)
    p_plan.add_argument("--model-dir", default=DEFAULT_MODEL)

    p_run = sub.add_parser("run-tiles")
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--tile-ids", nargs="*", type=int, default=None)
    p_run.add_argument("--threads", type=int, default=24)
    p_run.add_argument("--basis", default=DEFAULT_BASIS)

    p_asm = sub.add_parser("assemble")
    p_asm.add_argument("--work-dir", required=True)
    p_asm.add_argument("--overlap-h5", default=None)
    p_asm.add_argument("--out-dir", default=None)
    p_asm.add_argument("--ref-h5", default=None)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "run-tiles":
        cmd_run_tiles(args)
    elif args.cmd == "assemble":
        cmd_assemble(args)


if __name__ == "__main__":
    main()
