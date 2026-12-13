"""Configuration loading, target specification parsing, and parameter auditing."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Mapping, Optional

from .ir import (
    AWError,
    BuildConfig,
    ERR_CONFIG_INVALID,
    ERR_CONFIG_MISSING,
    ERR_USAGE,
    EvaluationConfig,
    TargetSpec,
)

DEFAULTS: dict[str, Any] = {
    "kmesh": [4, 4, 1],
    "scdm_entanglement_kernel": "gaussian",
    "scdm_sigma": 2.0,
    "scdm_basis": "lowdin",
    "tolerance_meV": 5.0,
    "max_ghost_states": 0,
    "holdout_validation": True,
    "eigensolver_backend": "auto",
    "subspace_opt_mode": "joint_manifold",
    "subspace_opt_optimizer": "lbfgs",
    "subspace_opt_prox": 0.0,
    "subspace_opt_hamiltonian_weight": 0.05,
    "subspace_opt_iters": 400,
    "subspace_opt_seconds": 60.0,
    "search_early_stop": True,
    "trs_kramers_tol_meV": 2.0,
    "mlwf_iterations": 300,
    "mlwf_optimizer": "lbfgs",
    "exact_overlaps_path": None,
}

TARGET_MANUAL_KEYS = (
    "target_window_relative_eV",
    "target_window_eV",
    "target_halfwidth_eV",
    "target_count",
)

EXTRA_SOLVER_MANUAL_KEYS = (
    "num_wann",
    "num_wann_candidates",
    "scdm_basis",
    "scdm_mu",
    "scdm_allow_rank_deficient_init",
    "mlwf_iterations",
    "mlwf_seconds",
    "mlwf_g_tol",
    "mlwf_optimizer",
    "soc_degeneracy_tol_eV",
    "eigensolver_backend",
    "contract_overlaps",
    "subspace_opt_hamiltonian_weight",
    "search_early_stop",
    "trs_kramers_tol_meV",
    "holdout_validation",
    "max_ghost_states",
    "exact_overlaps_path",
)

INPUT_OVERRIDE_KEYS = (
    "fermi_energy_eV",
    "n_valence",
    "spin_channel",
)


def parse_target_flag(spec: str) -> dict[str, Any]:
    """Parse --target CLI value into config override dictionary."""
    s = spec.strip()
    if s == "auto":
        return {"auto_target": True, "auto_target_mode": "smart"}
    if s == "auto:fermi":
        return {"auto_target": True, "auto_target_mode": "fermi"}
    if s == "auto:valence":
        return {"auto_target": True, "auto_target_mode": "valence"}
    if s.startswith("window:"):
        parts = s[7:].split(",")
        if len(parts) != 2:
            raise AWError(ERR_USAGE, "--target window:a,b expects two numbers")
        try:
            lo, hi = float(parts[0].strip()), float(parts[1].strip())
        except ValueError as exc:
            raise AWError(ERR_USAGE, f"Invalid numbers in --target {spec!r}") from exc
        if not (lo < hi):
            raise AWError(ERR_USAGE, "--target window:a,b requires a < b")
        return {"target_window_relative_eV": [lo, hi]}
    if s.startswith("abs-window:"):
        parts = s[11:].split(",")
        if len(parts) != 2:
            raise AWError(ERR_USAGE, "--target abs-window:a,b expects two numbers")
        try:
            lo, hi = float(parts[0].strip()), float(parts[1].strip())
        except ValueError as exc:
            raise AWError(ERR_USAGE, f"Invalid numbers in --target {spec!r}") from exc
        if not (lo < hi):
            raise AWError(ERR_USAGE, "--target abs-window:a,b requires a < b")
        return {"target_window_eV": [lo, hi]}
    if s.startswith("halfwidth:"):
        try:
            hw = float(s[10:].strip())
        except ValueError as exc:
            raise AWError(ERR_USAGE, f"Invalid number in --target {spec!r}") from exc
        if hw <= 0:
            raise AWError(ERR_USAGE, "--target halfwidth:x requires x > 0")
        return {"target_halfwidth_eV": hw}
    if s.startswith("count:"):
        try:
            cnt = int(s[6:].strip())
        except ValueError as exc:
            raise AWError(ERR_USAGE, f"Invalid integer in --target {spec!r}") from exc
        if cnt <= 0 or cnt % 2 != 0:
            raise AWError(ERR_USAGE, "--target count:N requires a positive even integer")
        return {"target_count": cnt}
    raise AWError(
        ERR_USAGE,
        f"Invalid --target '{spec}'; expected window:a,b, abs-window:a,b, halfwidth:x, count:N, auto, auto:fermi, or auto:valence",
    )


def load_options(
    input_dir: str | Path,
    *,
    env: Optional[Mapping[str, str]] = None,
    config_path: Optional[str | Path] = None,
) -> tuple[dict[str, Any], Optional[str], str]:
    """Load TOML options from --config, AW_CONFIG, or <input_dir>/wannier.toml."""
    env_map = os.environ if env is None else env
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            raise AWError(ERR_CONFIG_MISSING, f"Missing configuration: {p}")
        try:
            return tomllib.loads(p.read_text(encoding="utf-8")), str(p.resolve()), "cli:--config"
        except Exception as exc:
            raise AWError(ERR_CONFIG_INVALID, f"Invalid TOML in {p}: {exc}") from exc

    if "AW_CONFIG" in env_map and env_map["AW_CONFIG"].strip():
        p = Path(env_map["AW_CONFIG"])
        if not p.is_file():
            raise AWError(ERR_CONFIG_MISSING, f"Missing configuration: {p}")
        try:
            return tomllib.loads(p.read_text(encoding="utf-8")), str(p.resolve()), "AW_CONFIG"
        except Exception as exc:
            raise AWError(ERR_CONFIG_INVALID, f"Invalid TOML in {p}: {exc}") from exc

    p = Path(input_dir) / "wannier.toml"
    if p.is_file():
        try:
            return tomllib.loads(p.read_text(encoding="utf-8")), str(p.resolve()), "wannier.toml"
        except Exception as exc:
            raise AWError(ERR_CONFIG_INVALID, f"Invalid TOML in {p}: {exc}") from exc

    return {}, None, "none"


def parse_target_spec(
    opts: Mapping[str, Any],
    *,
    auto_target: bool = False,
    target_property: Optional[str] = None,
) -> TargetSpec:
    auto = bool(auto_target or opts.get("auto_target", False) is True)
    tp_raw = target_property if target_property is not None else opts.get("target_property")
    has_tp = tp_raw is not None and str(tp_raw).strip() != ""
    canon_tp: Optional[str] = None
    if has_tp:
        from .refine import canonicalize_target_property

        canon_tp = canonicalize_target_property(str(tp_raw))
    has_auto_refine = bool(opts.get("auto_refine", False) is True)

    hw = opts.get("target_halfwidth_eV")
    raw_win = opts.get("target_window_eV")
    raw_rwin = opts.get("target_window_relative_eV")
    has_cnt = "target_count" in opts and opts["target_count"] is not None

    n_modes = int(hw is not None) + int(raw_win is not None) + int(raw_rwin is not None) + int(has_cnt)
    if n_modes > 1:
        raise AWError(
            ERR_CONFIG_INVALID,
            "Choose only one of target_count, target_halfwidth_eV, target_window_eV, or target_window_relative_eV",
        )
    if n_modes == 0 and not auto and not has_tp and not has_auto_refine:
        raise AWError(
            ERR_USAGE,
            "Specify target_count or target_halfwidth_eV (or target_window_eV / --target window:a,b) (or pass --auto-target or --target-property)",
        )

    win: Optional[tuple[float, float]] = None
    if raw_win is not None:
        if not (isinstance(raw_win, (list, tuple)) and len(raw_win) == 2):
            raise AWError(ERR_CONFIG_INVALID, "target_window_eV must be a 2-element numeric array [emin, emax]")
        win = (float(raw_win[0]), float(raw_win[1]))

    rel_win: Optional[tuple[float, float]] = None
    if raw_rwin is not None:
        if not (isinstance(raw_rwin, (list, tuple)) and len(raw_rwin) == 2):
            raise AWError(ERR_CONFIG_INVALID, "target_window_relative_eV must be a 2-element numeric array [emin_rel, emax_rel]")
        rel_win = (float(raw_rwin[0]), float(raw_rwin[1]))

    cnt: Optional[int] = None
    if has_cnt:
        raw_cnt = opts["target_count"]
        if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int):
            raise AWError(ERR_CONFIG_INVALID, "target_count must be a positive even integer")
        cnt = int(raw_cnt)

    auto_mode = str(opts.get("auto_target_mode", "smart"))
    if n_modes == 0:
        mode = "auto"
        if canon_tp is not None and not auto:
            raw_spec = f"property:{canon_tp}"
        elif has_auto_refine and not auto:
            raw_spec = "property:general"
        else:
            raw_spec = f"auto:{auto_mode}" if auto_mode != "smart" else "auto"
    elif rel_win is not None:
        mode = "window"
        raw_spec = f"window:{rel_win[0]},{rel_win[1]}"
    elif win is not None:
        mode = "abs_window"
        raw_spec = f"abs-window:{win[0]},{win[1]}"
    elif hw is not None:
        mode = "halfwidth"
        raw_spec = f"halfwidth:{float(hw)}"
    else:
        mode = "count"
        raw_spec = f"count:{cnt}"

    spec = TargetSpec(
        mode=mode,
        auto_mode=auto_mode,
        window=win,
        rel_window=rel_win,
        halfwidth=float(hw) if hw is not None else None,
        count=cnt,
        raw_spec=raw_spec,
    )
    spec.validate()
    return spec


def parse_evaluation_config(opts: Mapping[str, Any]) -> EvaluationConfig:
    ev_tbl = opts.get("evaluation", {})
    if ev_tbl is None:
        ev_tbl = {}
    if not isinstance(ev_tbl, Mapping):
        raise AWError(ERR_CONFIG_INVALID, "[evaluation] section must be a TOML table")

    top_delta = opts.get("max_match_delta_meV")
    tbl_delta = ev_tbl.get("max_match_delta_meV")
    if top_delta is not None and tbl_delta is not None:
        raise AWError(ERR_CONFIG_INVALID, "Specify max_match_delta_meV either at top level or in [evaluation], not both")
    max_delta = top_delta if top_delta is not None else tbl_delta

    cfg = EvaluationConfig(
        weighting=str(ev_tbl.get("weighting", "uniform")),
        energy_weights=[[float(x) for x in row] for row in ev_tbl.get("energy_weights", [])],
        sigma_eV=float(ev_tbl.get("sigma_eV", 1.0)),
        nu_eV=float(ev_tbl.get("nu_eV", 2.0)),
        tau_eV=float(ev_tbl.get("tau_eV", 0.1)),
        eta_reference=str(ev_tbl.get("eta_reference", "fermi")),
        cbm_eV=float(ev_tbl["cbm_eV"]) if ev_tbl.get("cbm_eV") is not None else None,
        max_match_delta_meV=float(max_delta) if max_delta is not None else None,
        sensitivity_meV=[float(x) for x in ev_tbl.get("sensitivity_meV", [50.0, 100.0, 200.0])],
    )
    cfg.validate()
    return cfg


def resolve_build_config(
    opts: dict[str, Any],
    n_ao: int,
    *,
    auto_target: bool = False,
    spinful: bool = False,
    cli_overrides: Optional[Mapping[str, Any]] = None,
    config_path: Optional[str] = None,
    config_source: str = "none",
    target_property: Optional[str] = None,
    auto_refine: bool = False,
) -> BuildConfig:
    merged = dict(opts)
    overrides = dict(cli_overrides or {})
    if target_property is not None:
        overrides["target_property"] = target_property
    if auto_refine:
        overrides["auto_refine"] = True
    if overrides:
        target_keys = (
            "target_count",
            "target_halfwidth_eV",
            "target_window_eV",
            "target_window_relative_eV",
            "auto_target",
            "auto_target_mode",
            "target_property",
        )
        if any(k in overrides for k in target_keys):
            for k in target_keys:
                merged.pop(k, None)
        merged.update(overrides)

    target = parse_target_spec(
        merged,
        auto_target=auto_target,
        target_property=merged.get("target_property"),
    )
    evaluation = parse_evaluation_config(merged)

    params: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for k, default_val in DEFAULTS.items():
        if k in merged:
            params[k] = merged[k]
            sources[k] = "cli" if k in overrides else "config"
        else:
            params[k] = list(default_val) if isinstance(default_val, list) else default_val
            sources[k] = "default"

    if params.get("exact_overlaps_path") is not None:
        _ex_p = str(params["exact_overlaps_path"]).strip()
        params["exact_overlaps_path"] = _ex_p if _ex_p else None

    tol = float(params["tolerance_meV"])

    if not (tol > 0):
        raise AWError(ERR_CONFIG_INVALID, "Expected positive tolerance_meV")
    params["tolerance_meV"] = tol

    mesh = params["kmesh"]
    if not (isinstance(mesh, (list, tuple)) and len(mesh) == 3 and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in mesh)):
        raise AWError(ERR_CONFIG_INVALID, "kmesh must be three positive integers")
    params["kmesh"] = [int(x) for x in mesh]

    if params["scdm_entanglement_kernel"] not in ("gaussian", "erfc", "isolated", "mixture"):
        raise AWError(ERR_CONFIG_INVALID, f"Unsupported scdm_entanglement_kernel: {params['scdm_entanglement_kernel']}")
    if float(params["scdm_sigma"]) <= 0:
        raise AWError(ERR_CONFIG_INVALID, "scdm_sigma must be positive")
    params["scdm_sigma"] = float(params["scdm_sigma"])
    if params["scdm_basis"] not in ("pao", "lowdin", "mulliken", "dual"):
        raise AWError(ERR_CONFIG_INVALID, f"Unsupported scdm_basis: {params['scdm_basis']}")

    target_hint = target.count
    if "num_band" in merged and merged["num_band"] is not None:
        nb = int(merged["num_band"])
        sources["num_band"] = "cli" if "num_band" in overrides else "config"
    else:
        base_nb = 48 if spinful else 24
        need = base_nb if target_hint is None else max(16, 4 * target_hint + 2)
        nb = max(need, base_nb)
        if n_ao <= 256:
            nb = n_ao
        else:
            nb = min(n_ao - 2, nb)
        sources["num_band"] = "controller"
    nb = min(n_ao, max(2, nb))
    if nb < 2:
        raise AWError(ERR_CONFIG_INVALID, f"Input dimension {n_ao} is too small")
    params["num_band"] = nb

    if "num_wann" in merged and merged["num_wann"] is not None:
        nw = int(merged["num_wann"])
        if nw <= 0 or nw > nb:
            raise AWError(ERR_CONFIG_INVALID, f"num_wann={nw} must satisfy 1 <= num_wann <= num_band ({nb})")
        params["num_wann"] = nw
        sources["num_wann"] = "cli" if "num_wann" in overrides else "config"

    if "num_wann_candidates" in merged and merged["num_wann_candidates"] is not None:
        cands = merged["num_wann_candidates"]
        if not (isinstance(cands, (list, tuple)) and cands and all(isinstance(x, int) and x > 0 for x in cands)):
            raise AWError(ERR_CONFIG_INVALID, "num_wann_candidates must be a nonempty list of positive integers")
        params["num_wann_candidates"] = [int(x) for x in cands]
        sources["num_wann_candidates"] = "config"

    for k in ("fermi_energy_eV", "n_valence", "spin_channel", "scdm_mu", "max_match_delta_meV"):
        if k in merged and merged[k] is not None:
            params[k] = merged[k]
            sources[k] = "cli" if k in overrides else "config"

    if merged.get("target_property") is not None and str(merged["target_property"]).strip():
        from .refine import canonicalize_target_property

        params["target_property"] = canonicalize_target_property(str(merged["target_property"]))
        sources["target_property"] = "cli" if "target_property" in overrides else "config"

    if "auto_refine" in merged and merged["auto_refine"] is not None:
        ar = merged["auto_refine"]
        if not isinstance(ar, bool):
            raise AWError(ERR_CONFIG_INVALID, "auto_refine must be a boolean")
        params["auto_refine"] = ar
        sources["auto_refine"] = "cli" if "auto_refine" in overrides else "config"

    manual_target = sorted(k for k in TARGET_MANUAL_KEYS if k in merged and merged[k] is not None)
    manual_solver = sorted(
        {
            *[k for k, s in sources.items() if s in ("config", "cli") and k not in TARGET_MANUAL_KEYS and k not in INPUT_OVERRIDE_KEYS],
            *[k for k in EXTRA_SOLVER_MANUAL_KEYS if k in merged and merged[k] is not None],
        }
    )
    manual_input = sorted(k for k in INPUT_OVERRIDE_KEYS if k in merged and merged[k] is not None)
    manual_all = sorted(set(manual_target) | set(manual_solver) | set(manual_input))

    return BuildConfig(
        params=params,
        sources=sources,
        target_spec=target,
        evaluation=evaluation,
        manual_parameters=manual_all,
        manual_target_parameters=manual_target,
        manual_solver_parameters=manual_solver,
        manual_input_overrides=manual_input,
        config_path=config_path,
        config_source=config_source,
    )
