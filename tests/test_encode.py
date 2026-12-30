import json
import shutil
import subprocess
from pathlib import Path
from typing import Never, TypedDict

import pytest
from PIL import Image

from quadros.encode import encode_frames, encode_manifest
from quadros.outputs import RenderRun

requires_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg and ffprobe"
)


class _Options(TypedDict, total=False):
    steps: tuple[int | None, ...]
    omit_front: bool
    mixed_sizes: bool


class _Selection(TypedDict, total=False):
    view: str
    field: str
    composition: str
    fps: int


def _case(
    root: Path, *, steps: tuple[int | None, ...] = (40, 20), omit_front: bool = False, mixed_sizes: bool = False
) -> Path:
    root.mkdir()
    entries = []
    for i, step in enumerate(steps):
        images = []
        source = f"source{i}"
        size = (64, 32) if mixed_sizes and i else (32, 32)
        for view in ("front", "side"):
            if i and omit_front and view == "front":
                continue
            name = f"{source}_{view}.png"
            color = ("blue" if i else "red") if view == "front" else "green"
            Image.new("RGB", size, color).save(root / name)
            images.append(dict(path=name, view=view, field="p", value=0.2, scene="wake", resolution="small"))
        manifest = f"manifest{i}.json"
        data = dict(
            source_file=source, images=images, expected_frames=len(images), nek_istep=step, nek_time=0.2 - i * 0.1
        )
        (root / manifest).write_text(json.dumps(data))
        entries.append({"snapshot": source, "manifest": manifest, "images": len(images)})
    index = dict(
        exit_code=0,
        snapshots_requested=[e["snapshot"] for e in entries],
        manifest_count=len(entries),
        manifests=entries,
    )
    (root / "manifest_index.json").write_text(json.dumps(index))
    return root


def _movie_colors(out: Path) -> list[str]:
    # Decode a pixel per frame to check both selection and ordering after compression.
    raw = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-i", str(out), "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    pixels = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    return ["rgb"[p.index(max(p))] for p in pixels]


@requires_ffmpeg
@pytest.mark.parametrize("steps", [(40, 20), (None, None)])
def test_verified_movie(tmp_path: Path, steps: tuple[int | None, ...]) -> None:
    case = _case(tmp_path / "simulation's frames", steps=steps)
    out = tmp_path / "results" / "movie.mp4"
    encode_manifest(case, out, 17, view="front", scene="wake", field="p", value=0.2, resolution="small")
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "stream=nb_frames,width,height,r_frame_rate",
            str(out),
        ]
    )
    assert json.loads(raw)["streams"] == [{"nb_frames": "2", "width": 32, "height": 32, "r_frame_rate": "17/1"}]
    assert _movie_colors(out) == ["b", "r"]


@requires_ffmpeg
def test_explicit_glob_preserves_filename_order(tmp_path: Path) -> None:
    case = _case(tmp_path / "case")
    out = tmp_path / "movie.mp4"
    encode_frames(case, out, glob="*_front.png")
    assert _movie_colors(out) == ["r", "b"]


@pytest.mark.parametrize(
    ("options", "selection", "error"),
    [
        ({}, {}, "ambiguous.*view"),
        ({}, {"view": "missing"}, "no frames"),
        ({"steps": (1, 1)}, {"view": "front"}, "duplicate simulation"),
        ({"omit_front": True}, {"view": "front"}, "missing selected frame"),
        ({"mixed_sizes": True}, {"view": "side"}, "dimensions"),
        ({}, {"view": "side", "field": "p", "composition": "wake"}, "composition"),
        ({}, {"view": "side", "fps": 0}, "fps"),
    ],
)
def test_reject_bad_selection(tmp_path: Path, options: _Options, selection: _Selection, error: str) -> None:
    case = _case(tmp_path / "case", **options)
    with pytest.raises(ValueError, match=error):
        encode_manifest(case, tmp_path / "movie.mp4", **selection)


def test_encoder_failure_preserves_movie(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = _case(tmp_path / "case")
    out = tmp_path / "movie.mp4"
    out.write_bytes(b"original")

    def fail(cmd: list[str], **kwargs: object) -> Never:
        Path(cmd[-1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr("quadros.encode._resolve_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr("subprocess.run", fail)
    with pytest.raises(RuntimeError, match="FFmpeg failed"):
        encode_manifest(case, out, view="side")
    assert out.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {case, out}


@requires_ffmpeg
def test_select_composition_without_mixing_individual_frames(tmp_path: Path) -> None:
    case = _case(tmp_path / "case")
    for i in range(2):
        manifest = case / f"manifest{i}.json"
        data = json.loads(manifest.read_text())
        data["images"][1].update(
            view="front",
            composition_name="combined",
            layers=[{"field": "p", "value": 0.2}, {"field": "q", "value": 0.3}],
        )
        manifest.write_text(json.dumps(data))
    out = tmp_path / "movie.mp4"
    encode_manifest(case, out, composition="combined")
    assert _movie_colors(out) == ["g", "g"]
    encode_manifest(case, out, field="p")
    assert _movie_colors(out) == ["b", "r"]
    data["images"][1]["layers"][1]["value"] = 0.7
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="composition layers"):
        encode_manifest(case, out, composition="combined")


def test_value_selection_accepts_roundoff_but_rejects_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path / "case", steps=(1,))
    manifest = case / "manifest0.json"
    data = json.loads(manifest.read_text())
    data["images"][0]["value"] = 0.1 + 0.2
    manifest.write_text(json.dumps(data))
    out = tmp_path / "movie.mp4"
    encoded: list[Path] = []

    def record(paths: list[Path], out: Path, fps: int) -> None:
        encoded.extend(paths)

    monkeypatch.setattr("quadros.encode._encode", record)
    encode_manifest(case, out, value=0.3)
    assert encoded == [case / "source0_front.png"]
    data["images"][1].update(value=0.3, view="front")
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="ambiguous.*value"):
        encode_manifest(case, out, value=0.3)


def test_encoder_holds_reader_lock_until_movie_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = _case(tmp_path / "case")
    out = tmp_path / "movie.mp4"

    def run(cmd: list[str], **kwargs: object) -> None:
        with pytest.raises(ValueError, match="reader"), RenderRun(case, [Path("source0")]):
            pytest.fail("writer accepted while FFmpeg was running")
        Path(cmd[-1]).write_bytes(b"encoded")

    monkeypatch.setattr("quadros.encode._resolve_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr("subprocess.run", run)
    encode_manifest(case, out, view="side")
    assert out.read_bytes() == b"encoded"
    with pytest.raises(ValueError, match="Incomplete run"), RenderRun(case, [Path("source0")]):
        pass
