"""Encode an ordered, consistent frame series with FFmpeg."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .manifests import verified_images


def _resolve_ffmpeg() -> str:
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    raise RuntimeError("no ffmpeg found — install imageio-ffmpeg or put a system ffmpeg on PATH.")


def _encode(paths: list[Path], out: Path, fps: int) -> None:
    if not paths:
        raise ValueError("no frames matched")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len({path.suffix.lower() for path in paths}) != 1:
        raise ValueError("cannot mix image formats in one movie")
    if out.resolve() in paths:
        raise ValueError("movie output would overwrite an input frame")
    if not out.suffix:
        raise ValueError("specify a movie extension, e.g. .mp4")

    ffmpeg = _resolve_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        # A concat file preserves simulation order without an unbounded command line.
        sequence = Path(tmp) / "frames.ffconcat"
        with sequence.open("w", encoding="utf-8") as handle:
            for path in paths:
                if "\n" in str(path) or "\r" in str(path):
                    raise ValueError("frame paths cannot contain line breaks")
                escaped = str(path).replace("'", "'\\''")
                handle.write(f"file '{escaped}'\n")
        movie = Path(tmp) / f"movie{out.suffix}"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-f",
            "concat",
            "-safe",
            "0",
            "-r",
            str(fps),
            "-i",
            str(sequence),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(movie),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"FFmpeg failed with exit status {exc.returncode}") from exc
        if not movie.is_file() or not movie.stat().st_size:
            raise RuntimeError("FFmpeg produced an empty movie")
        movie.replace(out)


def encode_frames(frames: Path, out: Path, fps: int = 24, glob: str = "*.png") -> None:
    """Encode an explicit filename pattern in lexical order."""
    paths = [path.resolve() for path in sorted(frames.glob(glob)) if path.is_file()]
    sizes = set()
    for path in paths:
        with Image.open(path) as image:
            sizes.add(image.size)
    if len(sizes) > 1:
        raise ValueError("cannot mix frame dimensions in one movie")
    _encode(paths, out, fps)


def encode_manifest(
    path: Path,
    out: Path,
    fps: int = 24,
    *,
    scene: str | None = None,
    field: str | None = None,
    view: str | None = None,
    resolution: str | None = None,
    composition: str | None = None,
    value: float | None = None,
) -> None:
    """Select one frame per requested snapshot and sort by simulation step or time."""
    if composition is not None and (field is not None or value is not None):
        raise ValueError("choose either a composition or an individual isosurface")
    images = verified_images(path)
    filters = {"scene": scene, "view": view, "resolution": resolution, "composition_name": composition, "value": value}
    selected = []
    for frame in images:
        if (field is not None or value is not None) and frame.get("composition_name"):
            continue
        if field is not None and field not in (frame.get("field"), frame.get("requested_field")):
            continue
        if all(v is None or frame.get(k) == v for k, v in filters.items()):
            selected.append(frame)
    if not selected:
        raise ValueError("no frames matched the movie selection")
    for key in ("scene", "composition_name", "view", "resolution", "field", "value"):
        choices = {img.get(key) for img in selected}
        if len(choices) > 1:
            raise ValueError(
                f"ambiguous movie selection, specify --{key.removesuffix('_name')} from {sorted(map(str, choices))}"
            )
    if selected[0].get("composition_name"):
        layer_sets = {tuple((layer["field"], layer["value"]) for layer in img.get("layers", [])) for img in selected}
        if len(layer_sets) != 1:
            raise ValueError("composition layers differ between snapshots")
    if len({(img["width"], img["height"]) for img in selected}) != 1:
        raise ValueError("cannot mix frame dimensions in one movie")
    sources = {img["source_file"] for img in selected}
    if sources != {img["source_file"] for img in images}:
        raise ValueError("missing selected frame for one or more snapshots")
    if len(sources) != len(selected):
        raise ValueError("more than one selected frame per snapshot")
    if len(selected) > 1:
        steps = [img["istep"] for img in selected if img.get("istep") is not None]
        if len(set(steps)) != len(steps):
            raise ValueError("duplicate simulation step")
        key = "istep" if len(steps) == len(selected) else "time"
        if not all(isinstance(img.get(key), (float, int)) and math.isfinite(img[key]) for img in selected):
            raise ValueError("every frame needs a simulation step or time")
        if key == "time" and len({img[key] for img in selected}) != len(selected):
            raise ValueError("duplicate simulation time")
        selected.sort(key=lambda img: img[key])
    _encode([Path(img["path"]) for img in selected], out, fps)
