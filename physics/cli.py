"""CLI entrypoint for AutoWannier's downstream `physics` engine (`property`, `check`, `validate`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .ir import AWError, EXIT_USAGE
from .property_runner import check_command, property_command, validate_command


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
    parser = _UsageArgumentParser(
        prog="autowannier",
        description="AutoWannier downstream physics post-processing CLI (check / property / validate)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_val = sub.add_parser("validate", help="Validate DeepH AO inputs")
    p_val.add_argument("deeph_dir", help="Input DeepH directory")
    p_val.add_argument("--out", default=None, help="Optional JSON output path")

    p_chk = sub.add_parser("check", help="Compute quick downstream physical diagnostics from Wannier outputs")
    p_chk.add_argument("out_dir", help="Output directory containing wannier90_tb.dat and report.json")
    p_chk.add_argument("--spin-down", dest="spin_down", default=None, help="Optional spin-down output directory")
    p_chk.add_argument("--kgrid", type=int, default=None, help="Uniform BZ sampling density per axis")
    p_chk.add_argument("--fermi-energy", dest="fermi_energy", type=float, default=None, help="Explicit Fermi energy (eV) override")
    p_chk.add_argument("--strict", action="store_true", help="Exit 3 if any evaluated property has missing operators, non-convergence, or validation failure")
    p_chk.add_argument("--out", default=None, help="Write JSON output path")

    p_prop = sub.add_parser("property", help="Compute physical properties and export structured reports/datasets")
    p_prop.add_argument("model_dir", help="Wannier90 output directory or DeepH input directory")
    p_prop.add_argument(
        "--properties",
        default="electronic",
        help="Category (electronic, transport, topology, magnetism, optics, quantum_geometry), 'all', or comma-separated property names",
    )
    p_prop.add_argument("--fermi-energy", dest="fermi_energy", type=float, default=None, help="Explicit Fermi energy (eV) override")
    p_prop.add_argument("--kmesh", default=None, help="Uniform k-mesh nx,ny,nz")
    p_prop.add_argument("--tau-s", dest="tau_s", type=float, default=None, help="Relaxation time tau in seconds (optional for absolute CRTA conductivity)")
    p_prop.add_argument("--spin-down", dest="spin_down", default=None, help="Optional spin-down directory for collinear models")
    p_prop.add_argument("--ao", dest="ao_dir", default=None, help="Load TightBindingIR directly from DeepH AO directory")
    p_prop.add_argument("--compare-ao", dest="compare_ao", default=None, help="Cross-validate Wannier model against DeepH AO directory")
    p_prop.add_argument("--out-dir", dest="out_dir", default=None, help="Export structured JSON/CSV/HDF5/plot_data/repro_config into directory")
    p_prop.add_argument("--out", dest="out_json", default=None, help="Write JSON report path")
    p_prop.add_argument("--formats", default="json,csv,hdf5", help="Comma-separated export formats: json,csv,hdf5")
    p_prop.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "external", "wannierberri", "postw90", "wanniertools", "hoptb", "z2pack", "native"],
        help="Property backend: per-property external-first dispatch (auto) or explicit backend",
    )
    p_prop.add_argument(
        "--cross-check-native",
        dest="cross_check_native",
        action="store_true",
        default=False,
        help="Also execute built-in native calculators alongside external backends for parity comparison",
    )
    p_prop.add_argument("--strict", action="store_true", help="Exit 3 if any property has missing_operators, not_converged, failed, or validation failure")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else EXIT_USAGE

    if args.subcommand == "validate":
        rc, payload = validate_command(args.deeph_dir, out_json=args.out)
        print(json.dumps(payload, indent=2))
        return rc

    if args.subcommand == "check":
        rc, payload = check_command(
            args.out_dir,
            spin_down=args.spin_down,
            kgrid=args.kgrid,
            out_json=args.out,
            fermi_energy=args.fermi_energy,
            strict=args.strict,
        )
        print(json.dumps(payload, indent=2))
        return rc

    if args.subcommand == "property":
        try:
            kmesh = _parse_kmesh(args.kmesh) if args.kmesh is not None else None
            if args.tau_s is not None and args.tau_s <= 0:
                raise AWError("ERR_USAGE", "--tau-s must be positive")
            formats = [f.strip().lower() for f in str(args.formats).split(",") if f.strip()]
            if not formats or any(f not in ("json", "csv", "hdf5") for f in formats):
                raise AWError("ERR_USAGE", f"Invalid --formats {args.formats!r}; expected comma-separated json,csv,hdf5")
        except AWError as exc:
            sys.stderr.write(f"{exc}\n")
            return EXIT_USAGE

        rc, payload = property_command(
            args.model_dir,
            properties=args.properties,
            fermi_energy_eV=args.fermi_energy,
            kmesh=kmesh,
            tau_s=args.tau_s,
            spin_down=args.spin_down,
            ao_dir=args.ao_dir,
            out_dir=args.out_dir,
            out_json=args.out_json,
            formats=formats,
            strict=args.strict,
            compare_ao=args.compare_ao,
            backend=args.backend,
            cross_check_native=args.cross_check_native,
            cli_argv=list(sys.argv[1:]) if argv is None else list(argv),
        )
        if rc == EXIT_USAGE:
            sys.stderr.write(f"{payload.get('reason', 'usage error')}\n")
        else:
            print(json.dumps(payload, indent=2))
        return rc

    return EXIT_USAGE
