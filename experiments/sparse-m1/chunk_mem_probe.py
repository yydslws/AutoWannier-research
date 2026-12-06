"""Measure DeepH-pack v1.0.6 memory scaling, bf16 savings, and spatial-chunking accuracy on TBG1084."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structure import bilayer


def parse_poscar(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    scale = float(lines[1])
    cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]) * scale
    # Line 5 = species, line 6 = counts, line 7 = Direct/Cartesian
    counts = [int(x) for x in lines[6].split()]
    n_atoms = sum(counts)
    mode = lines[7].lower()
    coords = np.array([[float(x) for x in lines[8 + i].split()[:3]] for i in range(n_atoms)])
    if mode.startswith("c") or mode.startswith("k"):
        frac = coords @ np.linalg.inv(cell)
    else:
        frac = coords
    return cell, frac


def write_poscar(path: Path, title: str, cell: np.ndarray, frac: np.ndarray) -> None:
    with path.open("w") as out:
        print(f"{title}\n1.0", file=out)
        for row in cell:
            print(f"{row[0]:.14f} {row[1]:.14f} {row[2]:.14f}", file=out)
        print("C", file=out)
        print(len(frac), file=out)
        print("Direct", file=out)
        np.savetxt(out, frac, fmt="%.14f")


def parse_time_v(path: Path) -> dict:
    txt = path.read_text()
    rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    elap = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", txt)
    cpu = re.search(r"Percent of CPU this job got:\s*(\d+)%", txt)
    wall_s = None
    if elap:
        parts = [float(x) for x in elap.group(1).split(":")]
        if len(parts) == 2:
            wall_s = parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            wall_s = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return {
        "max_rss_kb": int(rss.group(1)) if rss else None,
        "max_rss_gb": round(int(rss.group(1)) / (1024 * 1024), 3) if rss else None,
        "wall_seconds": round(wall_s, 2) if wall_s is not None else None,
        "cpu_percent": int(cpu.group(1)) if cpu else None,
    }


def load_h5_map(path: Path) -> dict[tuple[int, int, int, int, int], np.ndarray]:
    out = {}
    with h5py.File(path, "r") as f:
        pairs = f["atom_pairs"][:]
        bounds = f["chunk_boundaries"][:]
        entries = f["entries"][:]
    for idx, p in enumerate(pairs):
        key = (int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]))
        out[key] = entries[bounds[idx] : bounds[idx + 1]].astype(np.float64)
    return out


def build_chunk(
    cell: np.ndarray,
    frac: np.ndarray,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    r_buf: float,
    vacuum: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]], np.ndarray, np.ndarray]:
    """Build an open-boundary 2D chunk with buffer radius r_buf around a fractional tile."""
    n = len(frac)
    core_mask = (
        (frac[:, 0] >= u_range[0])
        & (frac[:, 0] < u_range[1])
        & (frac[:, 1] >= v_range[0])
        & (frac[:, 1] < v_range[1])
    )
    core_ids = np.where(core_mask)[0]
    core_cart = frac[core_ids] @ cell

    # Gather all periodic images in [-1, 0, 1]^2
    all_meta = []
    all_cart = []
    for rx in (-1, 0, 1):
        for ry in (-1, 0, 1):
            shifted = (frac + np.array([rx, ry, 0.0])) @ cell
            for i in range(n):
                all_meta.append((i, rx, ry))
            all_cart.append(shifted)
    all_cart = np.vstack(all_cart)

    # Distance from each periodic image to nearest core atom in xy
    diff_xy = all_cart[:, None, :2] - core_cart[None, :, :2]
    d_to_core = np.sqrt(np.min(np.sum(diff_xy**2, axis=2), axis=1))

    in_chunk = d_to_core <= r_buf + 1e-9
    out_cart = all_cart[~in_chunk]
    chunk_indices = np.where(in_chunk)[0]

    # Put core atoms first, then buffer atoms
    is_core_flag = np.array(
        [all_meta[idx][1] == 0 and all_meta[idx][2] == 0 and core_mask[all_meta[idx][0]] for idx in chunk_indices]
    )
    order = np.concatenate([chunk_indices[is_core_flag], chunk_indices[~is_core_flag]])
    meta = [all_meta[idx] for idx in order]
    cart = all_cart[order]
    is_core = np.array([m[1] == 0 and m[2] == 0 and core_mask[m[0]] for m in meta])

    # Exact distance of every chunk atom to nearest excluded periodic atom (boundary distance)
    d_to_missing = np.sqrt(
        np.min(np.sum((cart[:, None, :2] - out_cart[None, :, :2]) ** 2, axis=2), axis=1)
    )

    xy_min = cart[:, :2].min(axis=0)
    xy_max = cart[:, :2].max(axis=0)
    lx = float((xy_max[0] - xy_min[0]) + 2.0 * vacuum)
    ly = float((xy_max[1] - xy_min[1]) + 2.0 * vacuum)
    lz = float(cell[2, 2])
    chunk_cell = np.array([[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]])
    shifted_cart = cart.copy()
    shifted_cart[:, 0] -= xy_min[0] - vacuum
    shifted_cart[:, 1] -= xy_min[1] - vacuum
    chunk_frac = shifted_cart @ np.linalg.inv(chunk_cell)
    return chunk_cell, chunk_frac, meta, is_core, d_to_missing


def run_case(
    name: str,
    workdir: Path,
    basis_dir: Path,
    poscar_path: Path,
    float_type: str = "fp32",
    reuse_dft_dir: Path | None = None,
) -> tuple[dict, Path]:
    case_dir = workdir / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    dft_dir = case_dir / "inputs" / "dft" / name
    dft_dir.mkdir(parents=True)
    out_dir = case_dir / "outputs"
    out_dir.mkdir(parents=True)

    if reuse_dft_dir is not None:
        for fn in ("POSCAR", "info.json", "overlap.h5"):
            os.symlink((reuse_dft_dir / fn).resolve(), dft_dir / fn)
        overlap_stats = {"reused": True}
    else:
        shutil.copy2(poscar_path, case_dir / "POSCAR")
        t_ov = case_dir / "overlap.time"
        with (case_dir / "overlap.log").open("w") as logf:
            subprocess.run(
                [
                    "/usr/bin/time",
                    "-v",
                    "-o",
                    str(t_ov),
                    "dock",
                    "compute",
                    "overlap",
                    str(case_dir / "POSCAR"),
                    str(basis_dir),
                    "openmx",
                    "-o",
                    str(dft_dir),
                ],
                stdout=logf,
                stderr=subprocess.STDOUT,
                check=True,
            )
        overlap_stats = parse_time_v(t_ov)

    with h5py.File(dft_dir / "overlap.h5", "r") as f:
        n_pairs = int(f["atom_pairs"].shape[0])
    info = json.loads((dft_dir / "info.json").read_text())
    n_atoms = int(info["atoms_quantity"])

    toml = f"""[system]
note = "mem probe {name}"
device = "cpu"
float_type = "{float_type}"
random_seed = 137
log_level = "info"

[data]
inputs_dir = "{case_dir / 'inputs'}"
outputs_dir = "{out_dir}"

[data.dft]
data_dir_depth = 0
validation_check = true

[data.graph]
dataset_name = "{name}"
graph_type = "S"
storage_type = "memory"
parallel_num = 1
only_save_graph = false

[model]
model_dir = "/home/dftcourse/from_suzhou/models/DeepH-UMM.D20k-P48M/model"
load_model_type = "best"
load_model_epoch = -1

[process.infer]
output_type = "h5"
output_into = "to_output"
target_symmetrize = true
multi_way_jit_num = 1

[process.infer.dataloader]
batch_size = 1
"""
    toml_path = case_dir / "infer.toml"
    toml_path.write_text(toml)
    t_inf = case_dir / "infer.time"
    t0 = time.monotonic()
    with (case_dir / "infer.log").open("w") as logf:
        subprocess.run(
            ["/usr/bin/time", "-v", "-o", str(t_inf), "deeph-infer", str(toml_path)],
            stdout=logf,
            stderr=subprocess.STDOUT,
            check=True,
        )
    wall = time.monotonic() - t0
    h5_list = list(out_dir.rglob("hamiltonian_pred.h5"))
    if not h5_list:
        raise RuntimeError(f"No hamiltonian_pred.h5 produced for {name}")
    inf_stats = parse_time_v(t_inf)
    inf_stats["python_wall_seconds"] = round(wall, 2)
    return {
        "name": name,
        "float_type": float_type,
        "n_atoms": n_atoms,
        "n_pairs": n_pairs,
        "overlap": overlap_stats,
        "infer": inf_stats,
    }, h5_list[0]


def compare_chunk_to_full(
    chunk_h5: Path,
    full_map: dict[tuple[int, int, int, int, int], np.ndarray],
    meta: list[tuple[int, int, int]],
    is_core: np.ndarray,
    d_to_missing: np.ndarray,
) -> dict:
    core_orig = {m[0] for m, flag in zip(meta, is_core) if flag}
    expected_core_keys = {k for k in full_map if k[3] in core_orig}

    core_diffs = []
    seen_core_keys = set()
    bins = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 100)]
    bin_diffs: dict[str, list[np.ndarray]] = {f"{a}-{b}A": [] for a, b in bins}
    core_onsite_diffs = []

    with h5py.File(chunk_h5, "r") as f:
        pairs = f["atom_pairs"][:]
        bounds = f["chunk_boundaries"][:]
        entries = f["entries"][:]

    for idx, p in enumerate(pairs):
        rx, ry, rz, ci, cj = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4])
        if rx != 0 or ry != 0 or rz != 0:
            raise RuntimeError(f"Unexpected periodic wrap in chunk: {(rx, ry, rz)}")
        oi, rix, riy = meta[ci]
        oj, rjx, rjy = meta[cj]
        key = (rjx - rix, rjy - riy, 0, oi, oj)
        if key not in full_map:
            continue
        blk = entries[bounds[idx] : bounds[idx + 1]].astype(np.float64)
        diff = np.abs(blk - full_map[key]) * 1000.0  # meV
        d_min = float(min(d_to_missing[ci], d_to_missing[cj]))
        for a, b in bins:
            if a <= d_min < b:
                bin_diffs[f"{a}-{b}A"].append(diff)
                break
        if is_core[ci]:
            seen_core_keys.add(key)
            core_diffs.append(diff)
            if oi == oj and rjx == rix and rjy == riy:
                core_onsite_diffs.append(diff)

    def summarize(arr_list: list[np.ndarray]) -> dict | None:
        if not arr_list:
            return None
        v = np.concatenate(arr_list)
        return {
            "n_blocks": len(arr_list),
            "mae_meV": round(float(np.mean(v)), 5),
            "rms_meV": round(float(np.sqrt(np.mean(v**2))), 5),
            "p99_meV": round(float(np.percentile(v, 99)), 5),
            "max_meV": round(float(np.max(v)), 5),
        }

    return {
        "n_core_atoms": int(is_core.sum()),
        "core_min_boundary_dist_A": round(float(d_to_missing[is_core].min()), 3),
        "core_pairs_covered": len(seen_core_keys),
        "core_pairs_expected": len(expected_core_keys),
        "core_all_pairs": summarize(core_diffs),
        "core_onsite_pairs": summarize(core_onsite_diffs),
        "by_boundary_distance": {k: summarize(v) for k, v in bin_diffs.items() if v},
    }


def compare_full_h5(pred_h5: Path, full_map: dict[tuple[int, int, int, int, int], np.ndarray]) -> dict:
    diffs = []
    with h5py.File(pred_h5, "r") as f:
        pairs = f["atom_pairs"][:]
        bounds = f["chunk_boundaries"][:]
        entries = f["entries"][:]
    for idx, p in enumerate(pairs):
        key = (int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]))
        blk = entries[bounds[idx] : bounds[idx + 1]].astype(np.float64)
        diffs.append(np.abs(blk - full_map[key]) * 1000.0)
    v = np.concatenate(diffs)
    return {
        "n_blocks": len(diffs),
        "mae_meV": round(float(np.mean(v)), 5),
        "rms_meV": round(float(np.sqrt(np.mean(v**2))), 5),
        "p99_meV": round(float(np.percentile(v, 99)), 5),
        "max_meV": round(float(np.max(v)), 5),
    }


def main() -> None:
    workdir = Path.cwd()
    ref_dir = Path(os.environ["DEEPH_REF_1084"])
    basis_dir = workdir / "basis"
    basis_dir.mkdir(exist_ok=True)
    pao_dst = basis_dir / "C6.0.pao"
    if not pao_dst.exists():
        os.symlink("/home/dftcourse/from_suzhou/software/openmx3.9/DFT_DATA19/PAO/C6.0.pao", pao_dst)
    (basis_dir / "basis_info.json").write_text('{"C":"C6.0-s2p2d1"}\n')

    cell_1084, frac_1084 = parse_poscar(ref_dir / "POSCAR")
    full_map = load_h5_map(ref_dir / "hamiltonian_pred.h5")

    results: dict = {
        "reference_1084_fp32": {
            "n_atoms": 1084,
            "n_pairs": len(full_map),
            "max_rss_gb": 53.568,  # 56170324 kB / 1024^2 GiB (56.17e6 kB decimal GB)
            "max_rss_kb": 56170324,
            "wall_seconds": 200.14,
        },
        "cases": [],
    }

    # Case 1: TBG148 (small-N scaling anchor)
    c148, a148 = bilayer(4, 3)
    cell148 = np.array([[c148[0, 0], c148[0, 1], 0.0], [c148[1, 0], c148[1, 1], 0.0], [0.0, 0.0, 24.0]])
    p148 = workdir / "POSCAR_148"
    write_poscar(p148, "Rigid TBG(4,3)", cell148, np.array(a148))
    rec, _ = run_case("tbg148_fp32", workdir, basis_dir, p148, float_type="fp32")
    results["cases"].append(rec)

    # Case 2 & 3: TBG1084 central 1/9 tile with r_buf = 7.5 A and 13.0 A
    for label, r_buf in (("chunk_r7p5_fp32", 7.5), ("chunk_r13_fp32", 13.0)):
        c_cell, c_frac, meta, is_core, d_miss = build_chunk(
            cell_1084, frac_1084, (1.0 / 3.0, 2.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), r_buf=r_buf
        )
        pos_p = workdir / f"POSCAR_{label}"
        write_poscar(pos_p, f"TBG1084 {label}", c_cell, c_frac)
        rec, h5_p = run_case(label, workdir, basis_dir, pos_p, float_type="fp32")
        rec["r_buf_A"] = r_buf
        rec["accuracy_vs_full1084"] = compare_chunk_to_full(h5_p, full_map, meta, is_core, d_miss)
        results["cases"].append(rec)

    # Case 4: Full TBG1084 with bf16 (guarded in case CPU bf16 is unsupported)
    try:
        rec, h5_bf16 = run_case(
            "full_1084_bf16",
            workdir,
            basis_dir,
            ref_dir / "POSCAR",
            float_type="bf16",
            reuse_dft_dir=ref_dir,
        )
        rec["accuracy_vs_full1084"] = compare_full_h5(h5_bf16, full_map)
        results["cases"].append(rec)
    except Exception as exc:
        results["bf16_error"] = str(exc)

    # Linear fit of fp32 Peak RSS (GiB) vs n_atoms and n_pairs -> extrapolate to 3676 and 11164
    xs_atoms = [c["n_atoms"] for c in results["cases"] if c["float_type"] == "fp32"] + [1084]
    xs_pairs = [c["n_pairs"] for c in results["cases"] if c["float_type"] == "fp32"] + [len(full_map)]
    ys_gib = [c["infer"]["max_rss_gb"] for c in results["cases"] if c["float_type"] == "fp32"] + [
        56170324 / (1024 * 1024)
    ]
    slope_a, intercept_a = np.polyfit(xs_atoms, ys_gib, 1)
    slope_p, intercept_p = np.polyfit(xs_pairs, ys_gib, 1)
    pairs_per_atom = len(full_map) / 1084.0
    results["fp32_rss_scaling"] = {
        "samples_atoms": xs_atoms,
        "samples_pairs": xs_pairs,
        "samples_rss_gib": [round(y, 3) for y in ys_gib],
        "fit_by_atoms_gib": {"intercept": round(float(intercept_a), 3), "slope_per_atom": round(float(slope_a), 5)},
        "fit_by_pairs_gib": {"intercept": round(float(intercept_p), 3), "slope_per_1k_pairs": round(float(slope_p * 1000), 4)},
        "extrapolate_3676_atoms_gib": round(float(intercept_a + slope_a * 3676), 1),
        "extrapolate_3676_by_pairs_gib": round(float(intercept_p + slope_p * 3676 * pairs_per_atom), 1),
        "extrapolate_11164_atoms_gib": round(float(intercept_a + slope_a * 11164), 1),
        "extrapolate_11164_by_pairs_gib": round(float(intercept_p + slope_p * 11164 * pairs_per_atom), 1),
    }

    (workdir / "probe-result.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["fp32_rss_scaling"], indent=2))


if __name__ == "__main__":
    main()
