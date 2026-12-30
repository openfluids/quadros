"""Exercise the public API and installed CLI with real Nek snapshots and PNGs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import pyvista as pv
from PIL import Image

from quadros.cli import main
from quadros.manifests import inspect_manifest, verified_images
from quadros.render import render_snapshots


def scene(folder: Path, **overrides: object) -> Path:
    path = folder / "render.json"
    path.write_text(json.dumps({"field": "p", "iso": 0.25, "views": ["iso"], "resolution": [160, 128], **overrides}))
    return path


def test_cli_batch_then_failed_retry(nek_case: Path) -> None:
    config = scene(nek_case)
    out = nek_case / "quadros"

    def cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "quadros", *args], text=True, capture_output=True)

    command = cli("render", str(nek_case / "cube0.f*"), "--config", config)
    assert command.returncode == 0, command.stderr
    assert "verified images: 2" in cli("inspect", out).stdout
    frames = verified_images(out)
    assert [f["istep"] for f in frames] == [1, 2]
    original = {Path(f["path"]): Path(f["path"]).read_bytes() for f in frames}
    for path in original:
        with Image.open(path) as image:
            assert image.size == (160, 128)
            assert any(channel.getextrema()[0] != channel.getextrema()[1] for channel in image.split())
    retry = cli("render", nek_case / "cube0.f00002", "--config", config, "--iso", "100")
    assert retry.returncode != 0 and "Traceback" not in retry.stderr
    assert cli("inspect", out).returncode != 0
    assert {p: p.read_bytes() for p in original} == original
    assert json.loads((out / "manifest_index.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    "updates",
    [
        {"iso_specs": ["p=0.25,0.25"]},
        {"iso_specs": ["p=0"], "views": ["iso", "iso"]},
        {"iso_specs": ["p=0"], "resolutions": ["hd", "720p"]},
        {"iso_specs": ["p=0"], "name": "..", "use_scene_subdir": True},
        {"iso_specs": ["p=0"], "views": ["unknown"]},
        {"iso_specs": ["p=nan"]},
    ],
)
def test_invalid_destinations_fail_before_render(nek_case: Path, updates: dict[str, object]) -> None:
    config = nek_case / "bad.json"
    config.write_text(json.dumps({"scenes": [{"views": ["iso"], "resolutions": ["custom"], **updates}]}))
    out = nek_case / "out"
    with pytest.raises(ValueError):
        render_snapshots([nek_case / "cube0.f00001"], config, out)
    assert not list(out.rglob("*.png"))
    assert json.loads((out / "manifest_index.json").read_text())["status"] == "failed"


def test_batch_rejects_duplicate_basenames_and_bad_header(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = nek_case / "cube0.f00001"
    second = nek_case / "other" / first.name
    second.parent.mkdir()
    second.write_bytes(first.read_bytes())
    monkeypatch.setenv("NEK_CASE_LABEL", "fixed")
    out = nek_case / "out"
    with pytest.raises(ValueError, match="Duplicate output"):
        render_snapshots([first, second], scene(nek_case), out)
    second.write_bytes(b"broken")
    with pytest.raises(ValueError):
        render_snapshots([first, second], scene(nek_case), out)
    assert not list(out.rglob("*.png"))
    index = json.loads((out / "manifest_index.json").read_text())
    assert [s["status"] for s in index["manifests"]] == ["skipped", "failed"]


def test_repeated_calls_are_independent(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = nek_case / "cube0.f00001"
    a, b = nek_case / "a", nek_case / "b"
    config = scene(
        nek_case,
        body="sphere",
        views=["special"],
        camera_views={"special": {"position": [2, 2, 2], "focal_point": [0, 0, 0]}},
    )
    render_snapshots([source], config, a)
    monkeypatch.setenv("PYVISTA_VIEWS", "front")
    monkeypatch.setenv("PYVISTA_RESOLUTION_PRESETS", "custom")
    monkeypatch.setenv("PYVISTA_WINDOW_WIDTH", "168")
    monkeypatch.setenv("PYVISTA_WINDOW_HEIGHT", "128")
    render_snapshots([source], None, b, field="p", iso=-0.5, body="none")
    assert verified_images(a)[0]["view"] == "special"
    assert verified_images(b)[0]["width"] == 168
    second = json.loads(next(b.rglob("*_render_manifest.json")).read_text())
    assert second["object_name"] == "none"
    assert second["registered_camera_views"] == {}
    assert second["render_config"] is None
    assert second["images"][0]["value"] == -0.5


def test_explicit_optional_contour_and_empty_render(nek_case: Path) -> None:
    config = nek_case / "optional.json"
    out = nek_case / "out"
    source = nek_case / "cube0.f00001"

    def render(spec: str) -> int:
        config.write_text(
            json.dumps({"skip_missing_iso": True, "iso_specs": spec, "views": ["front"], "resolution": [160, 128]})
        )
        return render_snapshots([source], config, out)

    assert render("p=0.25,100") == 0
    assert "skipped:" in inspect_manifest(out)
    with pytest.raises(ValueError, match="No frames"):
        render("p=100")
    assert len(list(out.rglob("*.png"))) == 1


def test_legacy_batch_and_unlabelled_geometry(nek_case: Path) -> None:
    (nek_case / "cube0.f00001").rename(nek_case / "wake.f00001")
    args = ["render-many", "--case-dir", str(nek_case), "--pattern", "wake.f*", "--config", str(scene(nek_case))]
    assert main(args) == 0
    manifest = json.loads(next(nek_case.rglob("*_render_manifest.json")).read_text())
    assert manifest["object_name"] == "none"
    assert manifest["isocontours"][0]["bounds"] == pytest.approx([0.25, 0.25, -1, 1, -1, 1], abs=1e-6, rel=1e-7)


def test_missing_reader_preserves_frames(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = nek_case / "cube0.f00001"
    out = nek_case / "out"
    config = scene(nek_case)
    render_snapshots([source], config, out)
    path = Path(verified_images(out)[0]["path"])
    before = path.read_bytes()
    monkeypatch.setitem(sys.modules, "pymech.neksuite.field", None)
    with pytest.raises(RuntimeError, match="pymech"):
        render_snapshots([source], config, out)
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        inspect_manifest(out)


@pytest.mark.parametrize(
    "invalid",
    [
        {"scenes": None},
        {"scenes": [{"name": "one"}], "field": "p", "iso": 0.25},
        {"settings": None},
        {"views": 123},
        {"name": None},
        {"resolution": [-2, 48]},
        {"settings": {"iso_opacity": 1.5}},
        {"compositions": 42},
        {"field_aliases": []},
        {"camera_zoom": "nan"},
    ],
)
def test_bad_config_has_useful_cli_failure(
    nek_case: Path, invalid: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    config = nek_case / "invalid.json"
    config.write_text(json.dumps(invalid))
    assert main(["render", str(nek_case / "cube0.f00001"), "--config", str(config)]) == 1
    message = capsys.readouterr().err
    assert "quadros:" in message and "Traceback" not in message


def test_no_geometry_uses_full_mesh(nek_case: Path) -> None:
    from pymech.neksuite import readnek, writenek

    data = readnek(nek_case / "cube0.f00001")
    data.elem[0].pos[0] += 200
    source = nek_case / "wake.f00001"
    writenek(str(source), data)
    out = nek_case / "out"
    render_snapshots([source], scene(nek_case), out, body="none")
    record = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
    assert record["scenes"][0]["roi_bounds"] is None
    assert record["isocontours"][0]["bounds"][0] == pytest.approx(200.25, abs=1e-6, rel=1e-7)
    with pytest.raises(RuntimeError, match="No p="):
        render_snapshots([source], scene(nek_case, roi="-1,1,-1,1,-1,1"), out, body="none")


def test_explicit_composition_views_override_empty_scene_views(nek_case: Path) -> None:
    config = nek_case / "comp.json"
    config.write_text(
        json.dumps(
            {
                "scenes": [
                    {
                        "iso_specs": [],
                        "views": [],
                        "resolution": [160, 128],
                        "compositions": [{"name": "pair", "iso_specs": ["p=0.25"], "views": ["iso"]}],
                    }
                ]
            }
        )
    )
    render_snapshots([nek_case / "cube0.f00001"], config, nek_case / "out")
    assert verified_images(nek_case / "out")[0]["composition_name"] == "pair"


def test_invalid_cleanup_flag_marks_failed_attempt(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEK_CLEAN_SNAPSHOT_OUTPUT", "typo")
    with pytest.raises(ValueError, match="boolean"):
        render_snapshots([nek_case / "cube0.f00001"], scene(nek_case), nek_case / "out")
    with pytest.raises(ValueError, match="boolean"):
        inspect_manifest(nek_case / "out")


def test_mixed_output_requires_choice_and_preserves_scene_schema(nek_case: Path) -> None:
    out = nek_case / "frames"
    config = scene(nek_case, views=["front", "side"])
    render_snapshots(sorted(nek_case.glob("*.f*")), config, out)
    manifest = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
    assert manifest["scenes"][0]["resolutions"][0]["output_width"] == 160
    assert manifest["scenes"][0]["surface_smoothing"]["iterations"] == 0
    movie = nek_case / "series.mp4"
    assert main(["encode", str(out), "--out", str(movie)]) != 0
    assert not movie.exists()
    assert main(["encode", str(out), "--out", str(movie), "--view", "side"]) == 0
    assert movie.stat().st_size > 0


def test_failed_screenshot_closes_plotter(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    closed = []
    original_close = pv.Plotter.close

    def close(plotter: pv.Plotter) -> None:
        closed.append(True)
        return original_close(plotter)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("simulated screenshot failure")

    monkeypatch.setattr(pv.Plotter, "close", close)
    monkeypatch.setattr(pv.Plotter, "screenshot", fail)
    with pytest.raises(OSError, match="screenshot failure"):
        render_snapshots([nek_case / "cube0.f00001"], scene(nek_case), nek_case / "out")
    assert closed
    assert not list(nek_case.rglob("*.png"))


@pytest.mark.parametrize("pattern", ["**/cube0.f*", "**/**/cube0.f*"])
def test_recursive_glob_includes_nested_snapshots(nek_case: Path, pattern: str) -> None:
    nested = nek_case / "set" / "run"
    nested.mkdir(parents=True)
    (nek_case / "cube0.f00002").rename(nested / "cube0.f00002")
    out = nek_case / "out"
    assert main(["render", str(nek_case / pattern), "--config", str(scene(nek_case)), "--out", str(out)]) == 0
    assert {image["istep"] for image in verified_images(out)} == {1, 2}
