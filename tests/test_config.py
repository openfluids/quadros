"""Render defaults, validation and compatibility with existing configurations."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from quadros.cli import main
from quadros.config import Settings, load_scenes
from quadros.manifests import verified_images
from quadros.render import _case, render_snapshots
from quadros.settings import OPTIONS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("data", "path", "fix"),
    [
        ({"resoluton": "hd"}, "config.resoluton", "resolution"),
        ({"gradient_averagin": "count"}, "config.gradient_averagin", "gradient_averaging"),
        ({"scenes": [{"vews": ["front"]}]}, "scenes[0].vews", "views"),
        ({"compositions": [{"iso_spec": "p=0"}]}, "compositions[0].iso_spec", "iso_specs"),
        ({"settings": {"annotaton": False}}, "settings.annotaton", "annotation"),
        ({"camera_views": {"wake": {"view_angel": 45}}}, "camera_views.wake.view_angel", "view_angle"),
    ],
)
def test_typos_fail_before_render_with_suggestions(nek_case, capsys, data, path, fix):
    config = nek_case / "bad.json"
    config.write_text(json.dumps(data))
    assert main(["render", str(nek_case / "cube0.f00001"), "--config", str(config)]) == 1
    message = capsys.readouterr().err
    assert path in message and f"Did you mean '{fix}'?" in message
    assert not list(nek_case.rglob("*.png"))


def test_duplicate_keys_rejected(nek_case):
    config = nek_case / "bad.json"
    config.write_text('{"settings":{"annotation":true,"annotation":false}}')
    with pytest.raises(ValueError, match="Duplicate JSON key 'annotation'"):
        render_snapshots([nek_case / "cube0.f00001"], config, nek_case / "out")


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("atmosphere/run/wake.f00001", "none"),
        ("atmosphere/atmosphere0.f00001", "none"),
        ("cube/archive/run/wake.f00001", "none"),
        ("cases/icecube.f00001", "none"),
        ("cases/Sphere0.f00001", "sphere"),
        ("flow_cube/200/wake.f00001", "cube"),
        ("cases/cube-run/wake.f00001", "cube"),
    ],
)
def test_auto_body_uses_case_tokens(path, body):
    assert _case(Path(path), Settings()).object_name == body


def test_ambiguous_geometry_needs_an_explicit_body():
    source = Path("sphere/cube0.f00001")
    with pytest.raises(ValueError, match="--body"):
        _case(source, Settings())
    assert _case(source, Settings(body_object="none")).object_name == "none"


def test_simple_cli_writes_one_full_hd_image(nek_case, monkeypatch):
    for key in ("PYVISTA_VIEWS", "PYVISTA_RESOLUTION_PRESET", "PYVISTA_RESOLUTION_PRESETS"):
        monkeypatch.delenv(key, raising=False)
    assert main(["render", str(nek_case / "cube0.f00001"), "--field", "p", "--iso", "0.25"]) == 0
    out = nek_case / "quadros"
    (image,) = verified_images(out)
    assert (image["view"], image["width"], image["height"]) == ("iso", 1920, 1080)
    manifest = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
    assert manifest["render_quality"]["image_format"] == "png"
    assert manifest["render_quality"]["iso_ambient"] == 0.3
    assert ".quadros-stage-" not in json.dumps(manifest)
    log = Path(manifest["log_path"]).read_text()
    assert image["path_relative_to_output_root"] in log and ".quadros-stage-" not in log
    events = [json.loads(line) for line in Path(manifest["events_path"]).read_text().splitlines()]
    assert [e["label"] for e in events if e["event"] == "timer_done"] == [t["label"] for t in manifest["timings"]]
    assert all(e["event"] != "log" for e in events)


def test_legacy_defaults_and_explicit_overrides(monkeypatch):
    (legacy,) = load_scenes({}, Settings())
    assert len(legacy.view_names) == 6
    assert [size.label for size in legacy.resolutions] == ["fullhd", "2k", "4k"]
    monkeypatch.setenv("PYVISTA_RESOLUTION_PRESET", "custom")
    monkeypatch.setenv("PYVISTA_VIEWS", "front")
    monkeypatch.setenv("NEK_BACKGROUND", "blue")
    monkeypatch.setenv("NEK_SURFACE_SMOOTH_ITERATIONS", "2")
    settings = Settings.from_env({"background": "green"}, simple=True)
    assert settings.appearance.background == "green"
    (scene,) = load_scenes({"field": "p", "iso": 0, "surface_smooth_iterations": 4}, settings)
    assert scene.view_names == ("front",)
    assert scene.resolutions[0].label == "custom_1200x850"
    assert settings.smoothing.surface_smooth_iterations == 2
    assert scene.smoothing.surface_smooth_iterations == 4


def test_settings_reference_matches_supported_defaults():
    docs = ROOT / "docs"
    generated = subprocess.check_output([sys.executable, str(docs / "settings_reference.py")], text=True)
    assert generated == (docs / "settings.md").read_text()
    for key in OPTIONS:
        assert f"| `{key}` |" in generated


@pytest.mark.parametrize(
    "invalid",
    [
        {"settings": {"window_width": 15.9}},
        {"surface_smooth_relaxation": "inf"},
        {"camera_views": {"wake": {"position": [2, 3, 4], "focal_point": [0, 0, 0], "parallel_projection": "typo"}}},
        {"gradient_averaging": None},
        {"iso": float("nan"), "field": "p"},
    ],
)
def test_invalid_values_fail_preflight(nek_case, invalid):
    config = nek_case / "invalid.json"
    config.write_text(json.dumps(invalid))
    with pytest.raises(ValueError):
        render_snapshots([nek_case / "cube0.f00001"], config, nek_case / "out")
    assert not list(nek_case.rglob("*.png"))


def test_legacy_scene_presets_and_composition_overrides():
    settings = Settings.from_env({"gradient_averaging": "off", "gradient_margin": 0})
    assert settings.gradient_options is None
    config = {
        "scenes": [
            {
                "name": "velocity",
                "iso_specs": ["u=0"],
                "resolutions": ["fullhd", "2k", "4k"],
                "surface_smooth_method": "taubin",
                "surface_smooth_iterations": 20,
            },
            {
                "name": "temperature",
                "iso_specs": [],
                "compositions": [{"iso_specs": ["temperature=0.52"], "resolutions": ["fullhd"]}],
            },
        ]
    }
    velocity, temperature = load_scenes(config, settings)
    assert [size.label for size in velocity.resolutions] == ["fullhd", "2k", "4k"]
    assert velocity.smoothing.surface_smooth_method == "taubin"
    assert temperature.smoothing == settings.smoothing
    assert temperature.compositions[0].resolutions == velocity.resolutions[:1]


def test_legacy_paraview_metadata():
    config = {
        "_generated_from": "wake.pvsm",
        "_note": "Visible contours",
        "scenes": [
            {
                "name": "wake_visible_contours",
                "iso_specs": [],
                "compositions": [{"name": "paraview_visible", "iso_specs": ["p=0.25"]}],
            }
        ],
    }
    (scene,) = load_scenes(config, Settings())
    assert scene.compositions[0].iso_specs_text == "p=0.25"
    with pytest.raises(ValueError, match="_notes"):
        load_scenes({**config, "_notes": "unknown"}, Settings())
