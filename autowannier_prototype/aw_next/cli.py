"""Pinned CLI entrypoint for `python3 -m aw_next` and `aw-next`."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from .config import parse_target_flag
from .ir import AWError, EXIT_USAGE
from .pipeline import build_command, check_command, validate_command


class _UsageArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        sys.stderr.write(f"usage error: {message}\n")
        raise SystemExit(EXIT_USAGE)


def _parse_kmesh(val: str) -> list[int]:
    parts = val.split(",")
    if len(parts) != 3:
        raise AWError("ERR_USAGE", "--kmesh expects nx,ny,nz")
    try:
        mesh = [int(p.strip()) for p in parts]
    except ValueError as exc:
        raise AWError("ERR_USAGE", f"Invalid integers in --kmesh {val!r}") from exc
    if any(m < 1 for m in mesh):
        raise AWError("ERR_USAGE", "--kmesh entries must be >= 1")
    return mesh


def build_parser() -> argparse.ArgumentParser:
    parser = _UsageArgumentParser(prog="aw_next", description="AutoWannier next-generation CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_val = sub.add_parser("validate", help="Validate DeepH inputs and optional config")
    p_val.add_argument("deeph_dir", help="Input DeepH directory")
    p_val.add_argument("--config", default=None, help="Optional wannier.toml config path")
    p_val.add_argument("--out", default=None, help="Optional JSON output path")

    p_build = sub.add_parser("build", help="Build Wannier tight-binding model")
    p_build.add_argument("deeph_dir", help="Input DeepH or DFT directory")
    p_build.add_argument("-o", "--output", dest="out_dir", required=True, help="Output directory")
    p_build.add_argument("--target", default=None, help="Target specification (window:a,b, abs-window:a,b, halfwidth:x, count:N, auto, auto:fermi, auto:valence)")
    p_build.add_argument("--tolerance-meV", dest="tolerance_meV", type=float, default=None, help="Acceptance tolerance in meV")
    p_build.add_argument("--kmesh", default=None, help="k-mesh nx,ny,nz")
    p_build.add_argument("--spin-channel", dest="spin_channel", choices=["up", "dn"], default=None, help="Spin channel for collinear magnets")
    p_build.add_argument("--config", default=None, help="Path to wannier.toml")
    p_build.add_argument(
        "--backend",
        choices=["auto", "dense_scipy", "sparse_shift_invert", "external_subprocess"],
        default=None,
        help="Eigensolver backend",
    )
    p_build.add_argument("--from-dft", dest="from_dft", default=None, help="Convert raw DFT/v0 input via DeepH-dock")

    p_chk = sub.add_parser("check", help="Compute downstream physical observables from Wannier outputs")
    p_chk.add_argument("out_dir", help="Output directory containing wannier90_tb.dat and report.json")
    p_chk.add_argument("--spin-down", dest="spin_down", default=None, help="Optional spin-down output directory")
    p_chk.add_argument("--kgrid", type=int, default=None, help="Uniform BZ sampling density per axis")
    p_chk.add_argument("--out", default=None, help="Write JSON output path")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else EXIT_USAGE

    if args.subcommand == "validate":
        rc, payload = validate_command(args.deeph_dir, config_path=args.config, out_json=args.out)
        print(json.dumps(payload, indent=2))
        return rc

    if args.subcommand == "build":
        overrides: dict[str, Any] = {}
        auto_target = False
        try:
            if args.target is not None:
                t_ov = parse_target_flag(args.target)
                auto_target = bool(t_ov.get("auto_target", False))
                overrides.update(t_ov)
            if args.tolerance_meV is not None:
                if args.tolerance_meV <= 0:
                    raise AWError("ERR_USAGE", "--tolerance-meV must be positive")
                overrides["tolerance_meV"] = args.tolerance_meV
            if args.kmesh is not None:
                overrides["kmesh"] = _parse_kmesh(args.kmesh)
            if args.spin_channel is not None:
                overrides["spin_channel"] = args.spin_channel
            if args.backend is not None:
                overrides["eigensolver_backend"] = args.backend
        except AWError as exc:
            sys.stderr.write(f"{exc}\n")
            return EXIT_USAGE

        rc, report = build_command(
            args.deeph_dir,
            args.out_dir,
            cli_overrides=overrides,
            auto_target=auto_target,
            config_path=args.config,
            from_dft=args.from_dft,
        )
        print(
            json.dumps(
                {
                    "status": report.get("status"),
                    "exit_code": rc,
                    "error_code": report.get("error_code"),
                    "target_rms_meV": report.get("target_rms_meV"),
                    "output_dir": report.get("output_dir"),
                },
                indent=2,
            )
        )
        return rc

    if args.subcommand == "check":
        rc, payload = check_command(
            args.out_dir,
            spin_down=args.spin_down,
            kgrid=args.kgrid,
            out_json=args.out,
        )
        print(json.dumps(payload, indent=2))
        return rc

    return EXIT_USAGE
