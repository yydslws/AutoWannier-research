#!/usr/bin/env python3
"""Unified AO vs Wannier band-overlay plotter driven by docs/data/results.csv."""
from __future__ import annotations

import argparse, csv, datetime as dt, json, math, sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics.wannier_io import eval_hr_bloch, read_wannier_hr  # noqa: E402

DEFAULT_CSV = REPO_ROOT / "docs/data/results.csv"
DEFAULT_OUT = Path("/home/public/dftcourse3/liwensheng/group-meeting-20261213/band_overlays_20261216")
DEFAULT_ROOTS = [REPO_ROOT / "docs/data", Path("/home/public/dftcourse3/liwensheng/group-meeting-20261213")]
C_W, C_KP, C_OG, C_WF, C_WE, C_EF, C_TK = "#1f5a99", "#c0392b", "#d95f02", "#f5c76b", "#c49022", "#444444", "#999999"


def format_tick_label(label: str) -> str:
    s = str(label).strip()
    return r"$\Gamma$" if s in ("G", "Gamma", "GAMMA", "Γ") else s


def format_mev(val: Any) -> str:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(x):
        return "N/A"
    if abs(x) < 1e-4:
        return "0.0000"
    return f"{x:.4f}" if abs(x) < 1.0 else (f"{x:.2f}" if abs(x) < 10.0 else f"{x:.1f}")


def load_csv_rows(csv_path: Path, systems: list[str] | None = None) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not systems:
        return rows
    wanted = {s.strip() for item in systems for s in item.split(",") if s.strip()}
    sel = [r for r in rows if r.get("system", "").strip() in wanted]
    missing = sorted(wanted - {r["system"].strip() for r in sel})
    if missing:
        raise ValueError(f"Systems not found in {csv_path}: {missing}")
    return sel


def index_eval_jsons(roots: list[Path]) -> dict[str, list[tuple[Path, dict]]]:
    idx: dict[str, list[tuple[Path, dict]]] = {}
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.eval_offgrid.json")):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                doc = json.loads(p.read_text("utf-8"))
            except Exception:
                continue
            meta = doc.get("metadata", {})
            for key in (str(meta.get("system", "")).strip(), f"dd:{str(meta.get('data_dir', '')).strip()}"):
                if key and key != "dd:":
                    idx.setdefault(key, []).append((p, doc))
    return idx


def match_eval_json(row: dict[str, str], eval_idx: dict[str, list[tuple[Path, dict]]]) -> tuple[Path | None, dict | None]:
    name, dd = row["system"].strip(), row.get("data_dir", "").strip()
    by_dd = eval_idx.get(f"dd:{dd}", []) if dd else []
    pool = by_dd or eval_idx.get(name, [])
    if not pool:
        loc = Path(dd) / "eval_offgrid.json"
        return (loc, json.loads(loc.read_text("utf-8"))) if dd and loc.is_file() else (None, None)
    try:
        t_rms = float(row.get("rms_mev", "nan"))
    except ValueError:
        t_rms = float("nan")
    if math.isfinite(t_rms):
        return min(pool, key=lambda it: (abs(float(it[1].get("metrics", {}).get("rms_mev", 1e9)) - t_rms), -it[0].stat().st_mtime))
    return max(pool, key=lambda it: it[0].stat().st_mtime)


def resolve_ao_ref_path(ev_p: Path | None, ev_d: dict | None, name: str) -> Path | None:
    if ev_d:
        src = str(ev_d.get("ao_reference", {}).get("source", "")).strip()
        if src.startswith("/") and Path(src).is_file():
            return Path(src)
    if ev_p:
        stem = ev_p.name.replace(".eval_offgrid.json", "")
        for c in (ev_p.parent / f"{stem}.ao_ref.json", ev_p.parent / f"{name}.ao_ref.json",
                  ev_p.parent.parent / "ao_ref" / f"{name}.ao_ref.json", ev_p.parent.parent / "ao_ref" / f"{stem}.ao_ref.json"):
            if c.is_file():
                return c
    return None


def interpolate_piecewise_kpath(pts: np.ndarray, s_dist: np.ndarray, n_interp: int = 200) -> tuple[np.ndarray, np.ndarray]:
    pts, sd = np.asarray(pts, float), np.asarray(s_dist, float)
    if len(pts) < 2 or sd[-1] <= sd[0]:
        return pts.copy(), sd.copy()
    sa = np.unique(np.concatenate([np.linspace(float(sd[0]), float(sd[-1]), max(int(n_interp), len(pts))), sd]))
    return np.column_stack([np.interp(sa, sd, pts[:, ax]) for ax in range(3)]), sa


def load_kpath_from_reference(data_dir: Path) -> dict | None:
    rp = data_dir / "reference.json"
    if not rp.is_file():
        return None
    ref = json.loads(rp.read_text("utf-8"))
    if not all(ref.get(k) for k in ("path_name", "s_dist", "tick_positions", "tick_labels")):
        return None
    pts, sd = np.asarray(ref["points"], float), np.asarray(ref["s_dist"], float)
    ao = [np.asarray(b, float) for b in (ref.get("ref_full") or ref.get("ref") or [])]
    if len(pts) != len(sd) or len(pts) != len(ao):
        return None
    return {"source": str(rp), "path_name": str(ref["path_name"]), "points": pts, "s_dist": sd,
            "tick_positions": [float(x) for x in ref["tick_positions"]], "tick_labels": [str(x) for x in ref["tick_labels"]],
            "ao_bands": ao, "on_mesh": None, "ef_ref": float(ref.get("true_ef", ref.get("ef", 0.0)))}


def load_kpath_from_csv(csv_path: Path) -> dict | None:
    if not csv_path.is_file() or csv_path.suffix.lower() != ".csv":
        return None
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "s_dist" not in rows[0]:
        return None
    cols = sorted([c for c in rows[0] if c.startswith("ao_b")], key=lambda c: int(c.split("ao_b", 1)[1]))
    if not cols:
        return None
    pts, sd, ao, om, tp, tl = [], [], [], [], [], []
    ok = next((k for k in ("on_6x6_mesh", "on_train_mesh") if k in rows[0]), None)
    for r in rows:
        s = float(r["s_dist"])
        pts.append([float(r["kx"]), float(r["ky"]), float(r.get("kz", 0.0))])
        sd.append(s)
        ao.append(np.asarray([float(r[c]) for c in cols if r.get(c, "") != ""], float))
        om.append(bool(int(float(r[ok]))) if ok else False)
        tag = str(r.get("tag", "")).strip()
        if tag in ("G_start", "M", "K", "G_end", "G"):
            tp.append(s)
            tl.append("G" if tag.startswith("G") else tag)
    if len(tp) < 2:
        tp, tl = [sd[0], sd[-1]], ["Start", "End"]
    return {"source": str(csv_path), "path_name": "2D_hex_G-M-K-G (dense AO CSV)",
            "points": np.asarray(pts, float), "s_dist": np.asarray(sd, float),
            "tick_positions": tp, "tick_labels": tl, "ao_bands": ao, "on_mesh": np.asarray(om, bool), "ef_ref": None}


def load_offgrid_ao_json(ao_path: Path | None) -> dict | None:
    if not ao_path or not ao_path.is_file() or ao_path.suffix.lower() != ".json":
        return None
    doc = json.loads(ao_path.read_text("utf-8"))
    kpts = np.asarray(doc.get("kpoints", []), float)
    bands = [np.asarray(b, float) for b in (doc.get("ao_full_eV") or doc.get("ao_target_eV") or [])]
    if kpts.ndim != 2 or len(kpts) == 0 or len(bands) != len(kpts):
        return None
    return {"source": str(ao_path), "kpoints": kpts, "ao_bands": bands,
            "ef_eV": float(doc["ef_eV"]) if doc.get("ef_eV") is not None else None}


def default_2d_hex_path(n_interp: int = 200) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
    anc = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1 / 3, 1 / 3, 0.0], [0.0, 0.0, 0.0]])
    s_a = np.array([0.0, 0.5, 0.5 + 1 / math.sqrt(12), 0.5 + 1 / math.sqrt(12) + 1 / math.sqrt(3)])
    k_d, s_d = interpolate_piecewise_kpath(anc, s_a, n_interp=n_interp)
    return k_d, s_d, s_a.tolist(), ["G", "M", "K", "G"]


def resolve_ef_and_window(row: dict[str, str], ev: dict | None, kp: dict | None, og: dict | None) -> tuple[float, tuple[float, float]]:
    m = ev.get("metrics", {}) if ev else {}
    ef = next((float(v) for v in (m.get("ef_eV"), og and og.get("ef_eV"), kp and kp.get("ef_ref")) if v is not None), 0.0)
    w = m.get("target_window_rel_ef_eV")
    if isinstance(w, list) and len(w) == 2 and None not in w:
        return ef, (float(w[0]), float(w[1]))
    e0, e1 = m.get("target_emin_rel_ef_eV"), m.get("target_emax_rel_ef_eV")
    if e0 is not None and e1 is not None:
        return ef, (float(e0), float(e1))
    bw = float(row.get("target_bandwidth_ev") or 0.4)
    return ef, (-0.5 * bw, 0.5 * bw)


def compute_ylim(win_rel: tuple[float, float]) -> tuple[float, float]:
    lo, hi = float(win_rel[0]), float(win_rel[1])
    span = max(hi - lo, 0.04)
    pad = max(0.38 * span, 0.03)
    y0, y1 = lo - pad, hi + pad
    if 0.0 < y0 < 0.15 * span:
        y0 = -0.05 * span
    elif -0.15 * span < y1 < 0.0:
        y1 = 0.05 * span
    return (y0, y1)


def _shade_win(ax: plt.Axes, win_rel: tuple[float, float], yl: tuple[float, float]) -> None:
    lo, hi = win_rel
    if hi - lo < 0.004 * (yl[1] - yl[0]):
        mid, h = 0.5 * (lo + hi), 0.015 * (yl[1] - yl[0])
        lo, hi = mid - h, mid + h
    ax.axhspan(lo, hi, color=C_WF, alpha=0.22, zorder=0, label="Target window")
    for yv in (lo, hi):
        ax.axhline(yv, color=C_WE, ls=":", lw=0.8, alpha=0.75, zorder=1)
    if yl[0] <= 0.0 <= yl[1]:
        ax.axhline(0.0, color=C_EF, ls="--", lw=0.9, alpha=0.7, zorder=1, label=r"$E_F = 0$")


def _scatter(ax: plt.Axes, xs: np.ndarray, bands: list[np.ndarray], ef: float, yl: tuple[float, float], **kw: Any) -> None:
    px, py = [], []
    for x, e in zip(xs, bands):
        rel = np.asarray(e, float) - ef
        vals = rel[(rel >= yl[0] - 0.05) & (rel <= yl[1] + 0.05)]
        if len(vals):
            px.extend([float(x)] * len(vals))
            py.extend(vals.tolist())
    if px:
        ax.scatter(px, py, **kw)


def _draw_offgrid(ax: plt.Axes, R: np.ndarray, deg: np.ndarray, H_R: np.ndarray, og: dict,
                  ef: float, win_rel: tuple[float, float], yl: tuple[float, float], lw: float, standalone: bool) -> None:
    order = np.argsort(np.linalg.norm(og["kpoints"], axis=1))
    xs = np.arange(1, len(order) + 1, dtype=float)
    e_w = eval_hr_bloch(R, deg, H_R, og["kpoints"][order]) - ef
    _shade_win(ax, win_rel, yl)
    for b in range(H_R.shape[1]):
        if standalone:
            ax.plot(xs, e_w[:, b], color=C_W, lw=lw, alpha=0.55, zorder=2)
        ax.scatter(xs, e_w[:, b], color=C_W, marker="_", s=(95 if standalone else 55),
                   linewidths=(2.0 if standalone else 1.5), zorder=4, label="Wannier (off-grid)" if b == 0 else None)
    _scatter(ax, xs, [og["ao_bands"][i] for i in order], ef, yl, facecolors="none", edgecolors=C_OG,
             s=(36 if standalone else 24), linewidths=(1.35 if standalone else 1.1), zorder=5, label="Exact AO (off-grid)")
    if standalone:
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(x)) for x in xs], fontsize=8.5)
        ax.set_xlim(0.4, len(order) + 0.6)
        ax.set_xlabel(f"Strictly off-grid k-point index (sorted by |k|, N={len(order)})", fontsize=9)
    else:
        ax.set_xticks([1, max(1, len(order) // 2), len(order)])
        ax.set_xlim(0.3, len(order) + 0.7)
        ax.set_xlabel(f"Off-grid k (1..{len(order)})", fontsize=8.8)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
        ax.tick_params(axis="y", left=False)


def plot_system_overlay(row: dict[str, str], ev_p: Path | None, ev_d: dict | None,
                        ao_p: Path | None, out_png: Path, *, n_interp: int = 200, dpi: int = 200) -> dict:
    name, cat, dd = row["system"].strip(), row["category"].strip(), Path(row["data_dir"].strip())
    hr = dd / "wannier90_hr.dat"
    if not hr.is_file():
        raise FileNotFoundError(f"Missing wannier90_hr.dat for {name}: {hr}")
    nw, R, deg, H_R = read_wannier_hr(hr)
    kp = load_kpath_from_reference(dd) or (load_kpath_from_csv(ao_p) if ao_p else None)
    og = load_offgrid_ao_json(ao_p)
    ef, win_rel = resolve_ef_and_window(row, ev_d, kp, og)
    yl = compute_ylim(win_rel)
    lw = 1.25 if nw <= 32 else (0.95 if nw <= 64 else 0.70)
    two = (kp is not None and og is not None) or (kp is None and og is not None and cat == "2D_moire")
    if two:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(8.8, 4.4), sharey=True, gridspec_kw={"width_ratios": [2.7, 1.15], "wspace": 0.06})
    else:
        fig, ax_l = plt.subplots(1, 1, figsize=(7.6, 4.4))
        ax_r = None

    if kp is not None or (two and og is not None):
        if kp is not None:
            mode = "kpath_plus_offgrid" if og is not None else "kpath_csv_offgrid"
            k_d, s_d = interpolate_piecewise_kpath(kp["points"], kp["s_dist"], n_interp)
            tp, tl, xl = kp["tick_positions"], kp["tick_labels"], f"High-symmetry k-path ({kp['path_name']})"
        else:
            mode = "wannier_kpath_plus_offgrid"
            k_d, s_d, tp, tl = default_2d_hex_path(n_interp)
            xl = "High-symmetry k-path (2D_hex_G-M-K-G, Wannier)"
        e_w = eval_hr_bloch(R, deg, H_R, k_d) - ef
        for b in range(nw):
            ax_l.plot(s_d, e_w[:, b], color=C_W, lw=lw, alpha=0.88, zorder=2, label="Wannier (k-path)" if b == 0 else None)
        _shade_win(ax_l, win_rel, yl)
        if kp is not None:
            if kp["on_mesh"] is not None:
                om = kp["on_mesh"]
                _scatter(ax_l, kp["s_dist"][om], [kp["ao_bands"][i] for i in np.where(om)[0]], ef, yl,
                         facecolors="none", edgecolors=C_KP, s=26, linewidths=1.1, zorder=4, label="Exact AO (on-mesh)")
                _scatter(ax_l, kp["s_dist"][~om], [kp["ao_bands"][i] for i in np.where(~om)[0]], ef, yl,
                         color=C_OG, marker="o", s=18, alpha=0.92, zorder=5, label="Exact AO (off-grid)")
            else:
                _scatter(ax_l, kp["s_dist"], kp["ao_bands"], ef, yl, facecolors="none", edgecolors=C_KP,
                         s=22, linewidths=1.05, zorder=4, label="Exact AO (k-path)")
        for x in tp:
            ax_l.axvline(x, color=C_TK, ls="--", lw=0.65, alpha=0.6, zorder=1)
        ax_l.set_xticks(tp)
        ax_l.set_xticklabels([format_tick_label(t) for t in tl], fontsize=9.5)
        ax_l.set_xlim(float(s_d[0]), float(s_d[-1]))
        ax_l.set_xlabel(xl, fontsize=9)
    else:
        mode = "offgrid_sorted"
        if og is None:
            raise ValueError(f"Neither k-path nor off-grid AO found for {name}")
        _draw_offgrid(ax_l, R, deg, H_R, og, ef, win_rel, yl, lw, True)

    if ax_r is not None and og is not None:
        _draw_offgrid(ax_r, R, deg, H_R, og, ef, win_rel, yl, lw, False)

    ax_l.set_ylim(yl)
    ax_l.set_ylabel(r"$E - E_F$ (eV)", fontsize=9.5)
    handles, labels = [], []
    for ax in ([ax_l, ax_r] if ax_r is not None else [ax_l]):
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.4)
        for hi, li in zip(*ax.get_legend_handles_labels()):
            if li and li not in labels:
                handles.append(hi)
                labels.append(li)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 0.005))

    n_at, ao_dim, comp = int(float(row["n_atoms"])), int(float(row["ao_dim"])), float(row["compression_ratio"])
    nk, sp, ms = int(float(row["n_offgrid_k"])), int(float(row["spurious_bands"])), int(float(row["missing_bands"]))
    fig.suptitle(f"{name}  [{cat}]", fontsize=11.5, fontweight="bold", y=0.985)
    sub = (f"N_at={n_at:,} | AO {ao_dim:,} -> {nw} W ({comp:,.1f}x) | "
           f"Off-grid ({nk}k): RMS={format_mev(row['rms_mev'])} meV, Max={format_mev(row['max_mev'])} meV, sp={sp}, miss={ms}")
    fig.text(0.5, 0.915, sub, ha="center", va="top", fontsize=8.4,
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f4f6f9", "edgecolor": "#cbd5e1", "lw": 0.7})
    fig.subplots_adjust(left=0.10, right=0.98, top=0.85, bottom=0.19)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    return {
        "system": name, "category": cat, "png_path": str(out_png), "plot_mode": mode,
        "n_atoms": n_at, "ao_dim": ao_dim, "wannier_dim": nw, "compression_ratio": comp,
        "hr_dat": str(hr), "eval_offgrid_json": str(ev_p) if ev_p else None, "ao_ref_path": str(ao_p) if ao_p else None,
        "kpath_source": kp["source"] if kp else None, "n_kpath_ao": len(kp["points"]) if kp else 0, "n_offgrid_k": nk,
        "ef_eV": ef, "target_window_rel_ef_eV": [round(win_rel[0], 6), round(win_rel[1], 6)],
        "y_lim_rel_ef_eV": [round(yl[0], 6), round(yl[1], 6)],
        "metrics": {k: float(row[k]) for k in ("rms_mev", "p95_mev", "max_mev")} | {"spurious_bands": sp, "missing_bands": ms},
    }


def build_summary_grids(entries: list[dict], out_dir: Path, dpi: int = 160) -> dict[str, str]:
    groups: dict[str, list[dict]] = {}
    for e in entries:
        c = e["category"]
        g = ("3D_semiconductor_defect" if c in ("3D_semiconductor", "3D_defect")
             else ("diversity_extensions" if c in ("2D_heterobilayer", "2D_grain_boundary", "3D_amorphous", "3D_alloy") else c))
        groups.setdefault(g, []).append(e)
    grids: dict[str, str] = {}
    for gname, items in sorted(groups.items()):
        n = len(items)
        ncols = 3 if n >= 9 else (2 if n >= 2 else 1)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 2.8))
        flat = np.atleast_1d(axes).ravel()
        for ax, item in zip(flat, items):
            ax.imshow(plt.imread(item["png_path"]))
            ax.axis("off")
        for ax in flat[n:]:
            ax.axis("off")
        fig.suptitle(f"AutoWannier Band Overlays — {gname} ({n} systems)", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975], pad=0.3)
        gp = out_dir / f"grid_{gname}.png"
        fig.savefig(gp, dpi=dpi)
        plt.close(fig)
        grids[gname] = str(gp)
    return grids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate unified AO vs Wannier band-overlay PNGs from results.csv.")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--system", action="append", default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--eval-search-root", type=Path, action="append", default=None)
    ap.add_argument("--n-interp", type=int, default=200)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-grids", action="store_true")
    args = ap.parse_args(argv)

    rows = load_csv_rows(args.csv, args.system)
    eval_idx = index_eval_jsons(list(args.eval_search_root or DEFAULT_ROOTS))
    png_dir = args.out_dir / "systems"
    png_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in rows:
        name = row["system"].strip()
        ev_p, ev_d = match_eval_json(row, eval_idx)
        ao_p = resolve_ao_ref_path(ev_p, ev_d, name)
        ent = plot_system_overlay(row, ev_p, ev_d, ao_p, png_dir / f"{name}.png", n_interp=args.n_interp, dpi=args.dpi)
        entries.append(ent)
        print(f"[plot_band_overlays] {name:20s} | {ent['plot_mode']:25s} | {name}.png")
    grids = {} if args.no_grids else build_summary_grids(entries, args.out_dir)
    mp = args.out_dir / "manifest.json"
    mp.write_text(json.dumps({"schema_version": "band_overlays_v1",
                              "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                              "csv_path": str(args.csv), "n_systems": len(entries), "systems": entries,
                              "summary_grids": grids}, indent=2) + "\n", encoding="utf-8")
    print(f"[plot_band_overlays] Wrote {len(entries)} PNGs, {len(grids)} grids, and {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
