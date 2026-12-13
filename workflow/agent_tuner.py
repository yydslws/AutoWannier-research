#!/usr/bin/env python3
"""Diagnostic-driven closed-loop auto-tuning agent for AutoWannier.

Wraps the core `./autowannier` CLI without polluting the MIT solver core:
  1. Runs the default zero-tuning baseline (`trial_00`) and pins its exact
     independent validation k-points (`reference.json`) for all subsequent trials.
  2. Extracts structured physical diagnostics (RMS/Max/percentiles, worst k/band
     states, AO shell character, overlap max singular value, convergence stages).
  3. Proposes a bounded solver-config hypothesis via either:
       - `--backend rules`  : deterministic offline diagnostic state machine
       - `--backend openai` : OpenAI-compatible LLM closed-loop agent (OPENAI_API_KEY)
       - `--backend gemini` : Gemini API LLM closed-loop agent (GEMINI_API_KEY)
  4. Executes `./autowannier` in a sandboxed trial directory sharing `AW_EIGEN_CACHE`,
     scores strictly on the SAME fixed validation points, and only accepts a trial
     that strictly improves `(ghosts_total, target_rms_meV)`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUTOWANNIER_BIN = ROOT / "autowannier"

# Strict allowlist: the tuning agent may ONLY adjust solver/disentanglement/kmesh knobs,
# NEVER the user's physical target window or acceptance tolerance.
ALLOWED_PATCH_KEYS = {
    "kmesh",
    "num_band",
    "num_wann",
    "num_wann_candidates",
    "virtual_norm2_threshold",
    "contract_overlaps",
    "scdm_entanglement_kernel",
    "scdm_sigma",
    "scdm_basis",
    "subspace_opt_mode",
    "subspace_opt_optimizer",
    "subspace_opt_iters",
    "subspace_opt_seconds",
    "mlwf_iterations",
    "mlwf_seconds",
}


def format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(float(val))
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, dict):
        return "{ " + ", ".join(f"{k} = {format_toml_value(v)}" for k, v in val.items()) + " }"
    if isinstance(val, list):
        return "[" + ", ".join(format_toml_value(x) for x in val) + "]"
    raise ValueError(f"Unsupported TOML value: {val!r}")


def write_toml(path: Path, data: dict[str, Any]) -> None:
    lines = [f"{k} = {format_toml_value(v)}" for k, v in sorted(data.items())]
    path.write_text("\n".join(lines) + "\n")


def sanitize_patch(patch: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in patch.items():
        if k not in ALLOWED_PATCH_KEYS or v is None:
            continue
        if k == "kmesh":
            if isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) and 1 <= x <= 24 for x in v):
                clean[k] = v
        elif k in ("num_band", "num_wann", "subspace_opt_iters", "mlwf_iterations"):
            if isinstance(v, int) and v > 0:
                clean[k] = v
        elif k == "num_wann_candidates":
            if isinstance(v, list) and v and all(isinstance(x, int) and x > 0 for x in v):
                clean[k] = v[:4]
        elif k in ("virtual_norm2_threshold", "scdm_sigma", "subspace_opt_seconds", "mlwf_seconds"):
            if isinstance(v, (int, float)) and v > 0:
                clean[k] = float(v)
        elif k == "contract_overlaps":
            if isinstance(v, bool):
                clean[k] = v
        elif k == "scdm_entanglement_kernel" and v in ("gaussian", "erfc"):
            clean[k] = v
        elif k == "scdm_basis" and v in ("lowdin", "mulliken", "pao"):
            clean[k] = v
        elif k == "subspace_opt_mode" and v in ("none", "damped_smv", "joint_manifold", "split_joint_manifold"):
            clean[k] = v
        elif k == "subspace_opt_optimizer" and v in ("cg", "lbfgs"):
            clean[k] = v
    return clean


def candidate_rank(diag: dict[str, Any]) -> tuple[int, float, int]:
    rms = diag.get("target_rms_meV")
    if rms is None:
        return (999999, float("inf"), 999999)
    gh = int(diag.get("ghosts_total") or 0) + int(diag.get("unmatched_targets") or 0)
    nw = int(diag.get("num_wann") or 999999)
    return (gh, float(rms), nw)


def extract_diagnostics(report: dict[str, Any], metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Diagnostics the tuner acts on. Accuracy fields come from the selection set
    (report["selection_metrics"]) so the loop never tunes or stops on the hold-out set;
    the hold-out score is carried along only for the final summary."""
    m = metrics or {}
    params = report.get("parameters") or {}
    qual = report.get("quality") or {}
    sel = report.get("selection_metrics")
    holdout = {
        "holdout_status": report.get("status"),
        "holdout_target_rms_meV": report.get("target_rms_meV"),
        "holdout_ghosts_total": report.get("ghosts_total"),
        "holdout_max_meV": report.get("target_max_meV"),
    }
    if sel:
        # Never substitute a held-out error or diagnosis for a missing selection field.
        report = {k: report.get(k) for k in (
            "tolerance_meV", "target_source", "material_class", "input_dimension",
            "num_wann", "max_target_count", "kmesh", "phase", "semicore_excluded_bands",
            "ill_conditioned_virtual_excluded_bands", "overlap_max_sv",
            "overlap_blocks_contracted", "convergence_stages")}
        report.update(sel)
        m = {}
        tol = report.get("tolerance_meV") or qual.get("tolerance_meV")
        max_g = qual.get("max_ghost_states", 0) or 0
        rms = sel.get("target_rms_meV")
        gh = int(sel.get("ghosts_total") or 0)
        passed = (rms is not None and tol is not None and rms <= tol
                  and not sel.get("unmatched_targets") and gh <= max_g)
        sel_status = "passed" if passed else "failed"
        report["status"] = sel_status
        qual = {}
    else:
        sel_status = report.get("status")
    return {
        **holdout,
        "selection_status": sel_status,
        "status": report.get("status"),
        "error_code": report.get("error_code"),
        "target_source": report.get("target_source"),
        "material_class": report.get("material_class"),
        "target_rms_meV": report.get("target_rms_meV", m.get("target_rms_meV")),
        "target_max_meV": report.get("target_max_meV", m.get("target_max_meV")),
        "error_percentiles_meV": report.get("error_percentiles_meV", m.get("error_percentiles_meV")),
        "worst_target_states": report.get("worst_target_states", m.get("worst_target_states")),
        "worst_band_ao_character": report.get("worst_band_ao_character"),
        "ghosts_total": report.get("ghosts_total", m.get("ghosts_total")),
        "boundary_crossing_states": report.get("boundary_crossing_states", m.get("boundary_crossing_states")),
        "unmatched_targets": report.get("unmatched_targets", m.get("unmatched_targets", 0)),
        "input_dimension": report.get("input_dimension"),
        "num_band": params.get("num_band"),
        "num_wann": report.get("num_wann"),
        "max_target_count": report.get("max_target_count"),
        "kmesh": report.get("kmesh"),
        "phase": report.get("phase"),
        "semicore_excluded_bands": report.get("semicore_excluded_bands"),
        "ill_conditioned_virtual_excluded_bands": report.get("ill_conditioned_virtual_excluded_bands"),
        "overlap_max_sv": report.get("overlap_max_sv"),
        "overlap_blocks_contracted": report.get("overlap_blocks_contracted"),
        "convergence_stages": report.get("convergence_stages"),
        "diagnosis": qual.get("diagnosis"),
        "recommendations": qual.get("recommendations"),
    }


def _patch_signature(patch: dict[str, Any]) -> str:
    return json.dumps(patch, sort_keys=True)


def propose_rules_action(
    best_diag: dict[str, Any],
    best_patch: dict[str, Any],
    tried_sigs: set[str],
    tolerance_meV: float,
) -> tuple[str, dict[str, Any]] | None:
    """Deterministic diagnostic state machine (zero API calls, 100% reproducible)."""
    candidates: list[tuple[str, dict[str, Any]]] = []
    nb = best_diag.get("num_band") or 0
    nw = best_diag.get("num_wann") or 0
    nf = best_diag.get("max_target_count") or 1
    virt_drop = best_diag.get("ill_conditioned_virtual_excluded_bands") or 0
    max_sv = best_diag.get("overlap_max_sv") or 1.0
    rms = best_diag.get("target_rms_meV")
    mx = best_diag.get("target_max_meV")
    gh = int(best_diag.get("ghosts_total") or 0)
    kmesh = list(best_diag.get("kmesh") or [8, 8, 8])
    stages = best_diag.get("convergence_stages") or {}
    unconverged = any(
        isinstance(stages.get(s), dict)
        and stages[s].get("performed") is True
        and stages[s].get("converged") is False
        for s in ("subspace_opt", "pre_mlwf", "post_mlwf")
    )

    # 1. Non-unitary overlaps or toxic virtual bands -> enforce contraction + tighter outer cut
    if max_sv > 1.02 or virt_drop == 0:
        p = dict(best_patch, contract_overlaps=True, virtual_norm2_threshold=18.0)
        candidates.append((
            f"Overlap max_sv={max_sv:.3f} > 1.0; enforce Cauchy-Schwarz contraction (sigma<=1) with tighter virtual cutoff norm2_thr=18.",
            p,
        ))

    # 2. Starved outer space (like InPd where norm2_thr=30 cut nb too close to nw) -> relax cutoff with sigma<=1 protection
    if virt_drop > 0 or (nb > 0 and nw > 0 and nb - nw <= 5):
        p = dict(best_patch, contract_overlaps=True, virtual_norm2_threshold=80.0)
        candidates.append((
            f"Outer subspace tight (nb={nb}, nw={nw}, virt_drop={virt_drop}); relax virtual cutoff to norm2_thr=80 under sigma<=1 contraction.",
            p,
        ))
        p2 = dict(best_patch, contract_overlaps=True, virtual_norm2_threshold=200.0)
        candidates.append((
            f"Expand outer disentanglement space further (norm2_thr=200) under sigma<=1 contraction.",
            p2,
        ))

    # 3. Optimizer hit iteration/time limit -> switch to lbfgs + higher budget
    if unconverged:
        p = dict(
            best_patch,
            contract_overlaps=True,
            subspace_opt_optimizer="lbfgs",
            subspace_opt_iters=2500,
            subspace_opt_seconds=300.0,
            mlwf_iterations=2500,
            mlwf_seconds=240.0,
        )
        candidates.append((
            "Optimization did not converge; switch to L-BFGS with expanded subspace/MLWF iteration and time budgets.",
            p,
        ))

    # 4. Localized high Max/RMS or ghosts -> scan alternative nw + erfc/lbfgs under contraction
    if rms is not None and mx is not None and (gh > 0 or (rms > 0 and mx / rms >= 5.0)):
        nw_alts = sorted({w for w in (max(nf, nw - 2), nw + 2, nw + 4) if nf <= w < max(nb, nw + 5)})
        if nw_alts:
            p = dict(
                best_patch,
                contract_overlaps=True,
                num_wann_candidates=nw_alts,
                scdm_entanglement_kernel="erfc",
                subspace_opt_mode="damped_smv",
                subspace_opt_iters=1200,
                mlwf_iterations=2000,
            )
            candidates.append((
                f"Localized error (Max/RMS={mx/max(rms,1e-6):.1f}x, ghosts={gh}); explore neighboring nw={nw_alts} with contracted damped_smv.",
                p,
            ))

    # 5. Clean 0-ghost error that still exceeds tolerance -> refine k-mesh by +2 on active axes
    if gh == 0 and rms is not None and rms > tolerance_meV:
        ndim = sum(1 for m in kmesh if m > 1)
        cap = 24 if ndim == 1 else (16 if ndim == 2 else 12)
        next_mesh = [min(cap, m + 2) if m > 1 else 1 for m in kmesh]
        if next_mesh != kmesh:
            p = dict(best_patch, kmesh=next_mesh)
            candidates.append((
                f"0 ghosts with RMS={rms:.2f} meV > {tolerance_meV} meV; refine k-mesh {kmesh} -> {next_mesh}.",
                p,
            ))

    for hyp, patch in candidates:
        clean = sanitize_patch(patch)
        sig = _patch_signature(clean)
        if sig not in tried_sigs:
            return hyp, clean
    return None


def propose_llm_action(
    backend: str,
    model: str,
    best_diag: dict[str, Any],
    history: list[dict[str, Any]],
    tolerance_meV: float,
) -> tuple[str, dict[str, Any]] | None:
    """Query an OpenAI-compatible or Gemini LLM to propose the next physically motivated config patch."""
    system_prompt = (
        "You are an expert computational condensed-matter physicist tuning AutoWannier (DeepH -> MLWF/PDWF/SCDM). "
        "Analyze the structured diagnostics and trial history, then output ONLY a JSON object with keys: "
        '{"hypothesis": "<1-2 sentence physical reasoning>", "config_patch": {<subset of allowed keys>}}. '
        f"Allowed config_patch keys: {sorted(ALLOWED_PATCH_KEYS)}. "
        "Never repeat a previously tried config_patch. Goal: ghosts_total == 0 and target_rms_meV <= tolerance_meV."
    )
    user_payload = json.dumps(
        {
            "tolerance_meV": tolerance_meV,
            "best_diagnostics": {k: v for k, v in best_diag.items() if not k.startswith("holdout_")},
            "trial_history": [
                {
                    "trial": h["trial"],
                    "patch": h["patch"],
                    "rms_meV": h["diagnostics"].get("target_rms_meV"),
                    "max_meV": h["diagnostics"].get("target_max_meV"),
                    "ghosts": h["diagnostics"].get("ghosts_total"),
                    "diagnosis": h["diagnostics"].get("diagnosis"),
                }
                for h in history
            ],
        },
        indent=2,
    )

    text = None
    if backend == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            return None
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps({
                "model": model or "gpt-4o-mini",
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
            }).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
    elif backend == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            return None
        mdl = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps({
                "contents": [{"parts": [{"text": system_prompt + "\n\n" + user_payload}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]

    if not text:
        return None
    obj = json.loads(text)
    patch = sanitize_patch(obj.get("config_patch") or {})
    if not patch:
        return None
    return str(obj.get("hypothesis") or "LLM proposed configuration patch"), patch


def run_trial(
    deeph_dir: Path,
    trial_dir: Path,
    base_flags: list[str],
    patch: dict[str, Any],
    val_points_rel: str | None,
    env: dict[str, str],
) -> tuple[int, dict[str, Any], dict[str, Any], float]:
    cfg_data = dict(patch)
    if val_points_rel is not None:
        cfg_data["validation_points_file"] = val_points_rel
    cmd = [str(AUTOWANNIER_BIN), str(deeph_dir), "-o", str(trial_dir), *base_flags]
    if cfg_data:
        cfg_path = trial_dir.parent / f"{trial_dir.name}.toml"
        write_toml(cfg_path, cfg_data)
        cmd.extend(["--config", str(cfg_path)])
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = round(time.time() - t0, 2)
    rep_p = trial_dir / "report.json"
    # Decisions use the selection-set metrics; metrics.json holds the hold-out score of the chosen model.
    met_p = trial_dir / "metrics_selection.json"
    if not met_p.exists():
        met_p = trial_dir / "metrics.json"
    report = json.loads(rep_p.read_text()) if rep_p.exists() else {"status": "failed", "stderr_tail": proc.stderr[-500:]}
    metrics = json.loads(met_p.read_text()) if met_p.exists() else {}
    return proc.returncode, report, metrics, dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Diagnostic-driven closed-loop auto-tuning agent for AutoWannier")
    ap.add_argument("deeph_dir", help="Input DeepH directory")
    ap.add_argument("-o", "--output", required=True, help="Output directory for agent run and best model")
    ap.add_argument("--target", default=None, help="Target spec forwarded to autowannier (default: auto)")
    ap.add_argument("--tolerance-meV", type=float, default=None, help="Target RMS acceptance threshold in meV")
    ap.add_argument("--spin-channel", default=None, help="Collinear spin channel (up/dn)")
    ap.add_argument("--max-trials", type=int, default=5, help="Maximum closed-loop tuning trials (including baseline)")
    ap.add_argument("--backend", choices=("rules", "openai", "gemini"), default="rules", help="Decision backend")
    ap.add_argument("--model", default="", help="LLM model name when --backend is openai or gemini")
    ap.add_argument("--cache-dir", default=None, help="Shared AW_EIGEN_CACHE directory")
    args = ap.parse_args(argv)

    deeph_dir = Path(args.deeph_dir).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_root = out_dir / "trials"
    trials_root.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    if args.cache_dir:
        env["AW_EIGEN_CACHE"] = str(Path(args.cache_dir).resolve())
    elif "AW_EIGEN_CACHE" not in env:
        env["AW_EIGEN_CACHE"] = str(out_dir / "cache")

    config = Path(env.get("AW_CONFIG", deeph_dir / "wannier.toml"))
    base = {}
    if "AW_CONFIG" in env or config.exists():
        import tomllib
        base = tomllib.loads(config.read_text())
    base_flags = []
    target_keys = {"target_count", "target_halfwidth_eV", "target_window_eV",
                   "target_window_relative_eV", "auto_target", "auto_target_mode"}
    if args.target is None and not target_keys.intersection(base):
        args.target = "auto"
    if args.target is not None:
        base_flags.extend(["--target", args.target])
    if args.tolerance_meV is not None:
        base_flags.extend(["--tolerance-meV", str(args.tolerance_meV)])
    if args.spin_channel:
        base_flags.extend(["--spin-channel", args.spin_channel])

    history: list[dict[str, Any]] = []
    tried_sigs: set[str] = set()
    pinned_val_path: str | None = None
    baseline_scope = None

    best_idx = -1
    best_rank = (999999, float("inf"), 999999)
    best_patch: dict[str, Any] = {}

    for step in range(args.max_trials):
        if step == 0:
            hypothesis = "Baseline run with target " + (args.target or "from TOML")
            patch: dict[str, Any] = {}
        else:
            best_diag = history[best_idx]["diagnostics"]
            proposal = None
            if args.backend in ("openai", "gemini"):
                try:
                    proposal = propose_llm_action(args.backend, args.model, best_diag, history, args.tolerance_meV)
                except (urllib.error.URLError, ValueError, KeyError) as exc:
                    print(f"[agent_tuner] LLM backend failed ({exc}); falling back to deterministic rules.", file=sys.stderr)
            if proposal is None or _patch_signature(proposal[1]) in tried_sigs:
                proposal = propose_rules_action(best_diag, best_patch, tried_sigs, args.tolerance_meV)
            if proposal is None:
                print("[agent_tuner] No untried physical actions remaining; stopping.", flush=True)
                break
            hypothesis, patch = proposal

        tried_sigs.add(_patch_signature(patch))
        tdir = trials_root / f"trial_{step:02d}"
        rc, report, metrics, dt = run_trial(deeph_dir, tdir, base_flags, {**base, **patch}, pinned_val_path, env)
        if step == 0 and args.tolerance_meV is None:
            args.tolerance_meV = report.get("tolerance_meV")
            if args.tolerance_meV is None:
                raise ValueError("Missing effective tolerance in baseline report")
        diag = extract_diagnostics(report, metrics)
        # Pin trial_00's selection points for all subsequent trials (strict apples-to-apples). The hold-out
        # set (reference.json when reference_selection.json exists) is never fed back into the loop.
        sel_ref = tdir / "reference_selection.json"
        if not sel_ref.exists() and not report.get("holdout_validation", {}).get("enabled"):
            sel_ref = tdir / "reference.json"
        if sel_ref.exists():
            ref_obj = json.loads(sel_ref.read_text())
            scope = {k: ref_obj.get(k) for k in
                     ("points", "window", "ef", "true_ef", "hw", "evaluation")}
            scope["target_counts"] = [len(row) for row in ref_obj.get("ref", [])]
            if step == 0:
                baseline_scope = scope
            elif scope != baseline_scope:
                raise ValueError("Trial changed the selection grid, target scope or evaluation policy")
        elif diag.get("target_rms_meV") is not None:
            raise ValueError("Cannot rank trial without selection reference")
        if step == 0 and sel_ref.exists():
            if ref_obj.get("points"):
                pts_file = out_dir / "pinned_validation_points.json"
                pts_file.write_text(json.dumps(ref_obj["points"]))
                pinned_val_path = str(pts_file)

        rk = candidate_rank(diag)
        improved = rk < best_rank
        if improved:
            best_rank = rk
            best_idx = step
            best_patch = dict(patch)

        rec = {
            "trial": step,
            "backend": "baseline" if step == 0 else args.backend,
            "hypothesis": hypothesis,
            "patch": patch,
            "rc": rc,
            "elapsed_s": dt,
            "improved": improved,
            "diagnostics": diag,
        }
        history.append(rec)
        (out_dir / "agent_trace.json").write_text(json.dumps(history, indent=2))
        print(
            f"[trial_{step:02d}] rc={rc} selection={diag.get('selection_status')} rms={diag.get('target_rms_meV')} "
            f"max={diag.get('target_max_meV')} gh={diag.get('ghosts_total')} improved={improved} | {hypothesis}",
            flush=True,
        )
        if diag.get("selection_status") == "passed":
            break

    # Promote winning trial into <out_dir>/best
    best_src = trials_root / f"trial_{best_idx:02d}"
    best_dst = out_dir / "best"
    if best_idx >= 0 and best_src.exists():
        if best_dst.exists():
            shutil.rmtree(best_dst)
        shutil.copytree(best_src, best_dst)

    summary = {
        "input": str(deeph_dir),
        "backend": args.backend,
        "tolerance_meV": args.tolerance_meV,
        "trials_run": len(history),
        "best_trial": best_idx,
        "best_status": history[best_idx]["diagnostics"].get("holdout_status") if best_idx >= 0 else "failed",
        "best_rms_meV": history[best_idx]["diagnostics"].get("holdout_target_rms_meV") if best_idx >= 0 else None,
        "best_selection_rms_meV": history[best_idx]["diagnostics"].get("target_rms_meV") if best_idx >= 0 else None,
        "best_max_meV": history[best_idx]["diagnostics"].get("holdout_max_meV") if best_idx >= 0 else None,
        "best_ghosts": history[best_idx]["diagnostics"].get("holdout_ghosts_total") if best_idx >= 0 else None,
        "best_patch": best_patch,
        "pinned_validation_points": pinned_val_path,
    }
    (out_dir / "agent_report.json").write_text(json.dumps(summary, indent=2))
    return 0 if summary["best_status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
