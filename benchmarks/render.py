"""Benchmark one case per process on Linux. Emit JSON to stdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict


class Options(argparse.Namespace):
    snapshots: list[Path]
    iso: str
    average: str
    roi: str
    hd: bool
    repeat: int


class Scene(TypedDict):
    name: str
    iso_specs: list[str]
    views: list[str]
    resolutions: list[str]
    roi: str


class Timing(TypedDict):
    seconds: float
    label: str


class Contour(TypedDict):
    points: int
    cells: int


class Manifest(TypedDict):
    nel: int
    lr1: list[int]
    isocontours: list[Contour]
    timings: list[Timing]


def memory_mib() -> tuple[float, float]:
    """Read current and peak resident sizes from the same Linux process sample."""
    sizes = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, kib, _ = line.split()
            sizes[key] = int(kib) / 1024
    return sizes["VmRSS:"], sizes["VmHWM:"]


def png_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--iso", default="p=0", help="One scalar and threshold")
    parser.add_argument("--average", choices=("off", "count", "mass"), default="off")
    parser.add_argument("--roi", default="none", help="xmin,xmax,ymin,ymax,zmin,zmax")
    parser.add_argument("--hd", action="store_true", help="Also save a 1280 x 720 frame")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(namespace=Options())
    if args.repeat < 3:
        parser.error("Use at least three measured runs")
    os.environ.update(
        NEK_OBJECT="cube",
        NEK_BODY_D="0.05",
        NEK_ANNOTATION="0",
        NEK_CASE_LABEL="benchmark",
        NEK_GRADIENT_AVERAGE=str(int(args.average != "off")),
        NEK_GRADIENT_AVERAGE_WEIGHT=args.average,
        NEK_GRADIENT_AVERAGE_MARGIN="0.05",
        PYVISTA_WINDOW_WIDTH="320",
        PYVISTA_WINDOW_HEIGHT="180",
        PYVISTA_OFF_SCREEN="true",
        PYVISTA_IMAGE_FORMAT="png",
        PYVISTA_RESOLUTION_SCALE="1",
        PYVISTA_SCENE_SUBDIRS="0",
        PYVISTA_HIGH_RES_SUBDIR_MIN_WIDTH="2560",
        PYVISTA_HIGH_RES_SUBDIR_MIN_HEIGHT="1440",
    )
    import quadros
    from quadros.encode import encode_frames
    from quadros.render import render_snapshots

    scene: Scene = {
        "name": "benchmark",
        "iso_specs": [args.iso],
        "views": ["iso"],
        "resolutions": ["custom", "hd"] if args.hd else ["custom"],
        "roi": args.roi,
    }
    measurements: defaultdict[str, list[float]] = defaultdict(list)
    fingerprints: list[str] = []
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        root = Path(tmp)
        config = root / "render.json"
        config.write_text(json.dumps({"scenes": [scene]}))
        out = root / "frames"
        movie = root / "movie.mp4"
        for run in range(args.repeat + 1):
            start = time.perf_counter()
            rc = render_snapshots(args.snapshots, config, out)
            elapsed = time.perf_counter() - start
            if rc:
                raise RuntimeError(f"Renderer exited with {rc}")
            start = time.perf_counter()
            encode_frames(out / "benchmark", movie, glob="*custom_320x180.png" if args.hd else "*.png")
            encode = time.perf_counter() - start
            rss_mib, peak_mib = memory_mib()
            manifests: list[Manifest] = [json.loads(p.read_text()) for p in sorted(out.rglob("*_render_manifest.json"))]
            images = sorted(out.rglob("*.png"))
            expected = len(args.snapshots) * len(scene["resolutions"])
            if len(manifests) != len(args.snapshots) or len(images) != expected or not movie.stat().st_size:
                raise RuntimeError("Incomplete benchmark output")
            hashes = [png_digest(p) for p in images]
            if run == 0:
                fingerprints = hashes
                continue
            if fingerprints != hashes:
                raise RuntimeError("PNG output changed across repetitions")
            measurements["wall_s"].append(elapsed)
            measurements["frames_per_s"].append(expected / elapsed)
            measurements["encode_s"].append(encode)
            measurements["rss_mib"].append(rss_mib)
            for label in (
                "read_nek",
                "average_velocity_gradients",
                "extract_field_isosurfaces",
                "render_view",
                "save_image",
            ):
                measurements[label].append(
                    sum(t["seconds"] for m in manifests for t in m["timings"] if t["label"] == label)
                )

        result = {
            "quadros": quadros.__version__,
            "versions": {name: version(name) for name in ("numpy", "pymech", "vtk", "pyvista", "pillow")},
            "scene": scene,
            "averaging": args.average,
            "meshes": [[m["nel"], m["lr1"]] for m in manifests],
            "contours": [[c["points"], c["cells"]] for m in manifests for c in m["isocontours"]],
            "png_hashes": fingerprints,
            "png_bytes": sum(p.stat().st_size for p in images),
            "movie_bytes": movie.stat().st_size,
            "peak_mib": peak_mib,
            "runs": measurements,
            "median": {key: statistics.median(values) for key, values in measurements.items()},
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
