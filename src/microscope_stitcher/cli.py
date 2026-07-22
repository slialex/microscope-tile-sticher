"""Command-line interface for registration and reviewed BigTIFF export."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from . import __version__
from .outputs import export_bigtiff
from .pipeline import run_stitch


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Register translation-only snake-scanned microscope tiles and "
            "stream reviewed coordinates to a pyramidal BigTIFF."
        )
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    stitch = subparsers.add_parser(
        "stitch",
        help="Compute positions, diagnostics, and low-resolution previews.",
    )
    stitch.add_argument("input", type=Path, help="Directory containing Rxx rows")
    stitch.add_argument(
        "--output-dir",
        type=Path,
        default=Path("stitch_output"),
        help="Output directory (default: ./stitch_output)",
    )
    stitch.add_argument("--registration-max-dim", type=int, default=400)
    stitch.add_argument("--retry-max-dim", type=int, default=800)
    stitch.add_argument("--preview-max-dim", type=int, default=4000)
    stitch.add_argument("--max-inferred-fraction", type=float, default=0.20)
    stitch.add_argument("--max-consecutive-inferred", type=int, default=2)
    stitch.add_argument(
        "--high-precision",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stitch.add_argument("--force", action="store_true")

    export = subparsers.add_parser(
        "export",
        help="Stream reviewed positions into a pyramidal BigTIFF.",
    )
    export.add_argument("input", type=Path, help="Directory containing Rxx rows")
    export.add_argument("--positions", type=Path)
    export.add_argument("--output", type=Path)
    export.add_argument(
        "--confirm-preview",
        action="store_true",
        help="Confirm that preview.jpg was reviewed before export",
    )
    export.add_argument(
        "--compression",
        choices=("jpeg", "deflate", "zstd"),
        default="jpeg",
    )
    export.add_argument("--quality", type=int, default=90)
    export.add_argument("--force", action="store_true")
    return parser


def run_export(args: argparse.Namespace) -> int:
    base_dir = args.input.resolve()
    positions_path = (
        args.positions.resolve()
        if args.positions is not None
        else base_dir / "stitch_output" / "positions.csv"
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else base_dir / "stitch_output" / "stitched_pyramid.tif"
    )
    table = pd.read_csv(positions_path)
    width, height = export_bigtiff(
        base_dir,
        table,
        output_path,
        confirm_preview=args.confirm_preview,
        compression=args.compression,
        quality=args.quality,
        force=args.force,
    )
    print(f"BigTIFF bounds: {width}x{height}")
    print(f"BigTIFF: {output_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        if args.command == "stitch":
            return run_stitch(args)
        return run_export(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
