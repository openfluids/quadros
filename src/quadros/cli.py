"""Command-line interface for Nek5000 rendering and verification."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
from pathlib import Path

from . import __version__, encode
from .manifests import inspect_manifest
from .paraview import extract_camera


def _has_pymech() -> bool:
    try:
        return importlib.util.find_spec("pymech.neksuite.field") is not None
    except (ImportError, ValueError):
        return False


def _offscreen_render_smoke() -> bool:
    from contextlib import closing

    try:
        import pyvista as pv

        with closing(pv.Plotter(off_screen=True, window_size=[64, 64])) as plotter:
            plotter.add_mesh(pv.Sphere())
            image = plotter.screenshot(return_img=True)
            return image is not None and bool(image.max() != image.min())
    except Exception as exc:
        print(f"Offscreen test failed: {exc}", file=sys.stderr)
        return False


def doctor(args: argparse.Namespace) -> int:
    checks = {name: importlib.util.find_spec(name) is not None for name in ("pyvista", "vtk")}
    checks["offscreen_render"] = all(checks.values()) and _offscreen_render_smoke()
    checks["pymech"] = _has_pymech()
    try:
        checks["ffmpeg"] = bool(encode._resolve_ffmpeg())
    except (RuntimeError, OSError, ImportError):
        checks["ffmpeg"] = False
    for name, ok in checks.items():
        print(f"{name}: {'ok' if ok else 'missing'}")
    if getattr(args, "render_only", False):
        checks.pop("ffmpeg")
    return int(not all(checks.values()))


def cmd_render(args: argparse.Namespace) -> int:
    from .render import render_snapshots

    if args.command == "render-many":
        if Path(args.pattern).is_absolute():
            raise ValueError("--pattern must be relative to --case-dir")
        snapshots = sorted(args.case_dir.glob(args.pattern))
        parent = args.case_dir
    else:
        raw = args.snapshot
        snapshots = (
            [Path(raw)]
            if Path(raw).exists() or not glob.has_magic(raw)
            else sorted({Path(match) for match in glob.iglob(raw, recursive=True)})
        )
        parent = snapshots[0].parent if snapshots else Path(raw).parent
        if not args.out and (glob.has_magic(str(parent)) or any(p.parent != parent for p in snapshots)):
            raise ValueError("Set --out when matching snapshots across directories")
    out = args.out or parent / "quadros"
    result = render_snapshots(
        snapshots, args.config, out, check=args.check, field=args.field, iso=args.iso, body=args.body
    )
    print(out / "manifest_index.json")
    return result


def cmd_inspect(args: argparse.Namespace) -> int:
    print(inspect_manifest(args.manifest))
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    selectors = {key: getattr(args, key) for key in ("scene", "field", "view", "resolution", "composition", "value")}
    if args.frames:
        if any(value is not None for value in selectors.values()):
            raise ValueError("Frame selectors require a manifest or render directory")
        encode.encode_frames(args.frames, args.out, args.fps, args.glob or "*.png")
    else:
        if args.glob:
            raise ValueError("--glob requires --frames")
        encode.encode_manifest(args.manifest, args.out, args.fps, **selectors)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quadros")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--debug", action="store_true", help="show tracebacks")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor", help="check rendering and encoding dependencies")
    p.add_argument("--render-only", action="store_true", help="allow rendering without FFmpeg")
    p.set_defaults(func=doctor)
    for command in ("render", "render-many"):
        p = sub.add_parser(
            command,
            help="render one snapshot or a quoted pattern" if command == "render" else "render a case directory",
        )
        if command == "render":
            p.add_argument("snapshot")
        else:
            p.add_argument("--case-dir", type=Path, required=True)
            p.add_argument("--pattern", required=True)
        p.add_argument("--config", type=Path)
        p.add_argument("--field", help="scalar field (p, q, omz). With --iso, defaults to one isometric Full HD image")
        p.add_argument("--iso", type=float, help="isosurface value")
        p.add_argument(
            "--body",
            choices=["auto", "cube", "sphere", "none"],
            help="override body detection from the case and snapshot names",
        )
        p.add_argument("--out", type=Path, help="output root (default: quadros/ beside snapshots)")
        p.add_argument("--check", action="store_true", help="also check unused field aliases")
        p.set_defaults(func=cmd_render)

    p = sub.add_parser("inspect", help="verify recorded frames and report missing output")
    p.add_argument("manifest", type=Path, help="render directory, index or snapshot manifest")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("encode", help="encode a verified series or explicit frame directory")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("manifest", nargs="?", type=Path)
    group.add_argument("--frames", type=Path)
    p.add_argument("--glob")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=int, default=24)
    for name in ("scene", "field", "view", "resolution", "composition"):
        p.add_argument("--" + name)
    p.add_argument("--value", type=float)
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("extract-camera", help="extract camera views from a ParaView state")
    p.add_argument("state", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=lambda args: extract_camera(args.state, args.out))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, ImportError, OSError, ArithmeticError, TypeError) as exc:
        if args.debug:
            raise
        print(f"quadros: {exc}", file=sys.stderr)
        return 1
