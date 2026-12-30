import json
from pathlib import Path

import pytest

from quadros.camera import camera_record, load_camera_views_from_path, register_camera_views
from quadros.paraview import extract_camera


def test_camera_roundtrip(tmp_path: Path) -> None:
    state = tmp_path / "wake.pvsm"
    state.write_text(
        """<ParaView><ServerManagerState>
        <Proxy group="views" type="RenderView" id="17">
          <Property name="CameraPosition">
            <Element index="2" value="4"/><Element index="0" value="2"/><Element index="1" value="3"/>
          </Property>
          <Property name="CameraFocalPoint">
            <Element value="1"/><Element value="0"/><Element value="0"/>
          </Property>
          <Property name="CameraViewUp">
            <Element value="0"/><Element value="0"/><Element value="1"/>
          </Property>
          <Property name="CameraParallelProjection"><Element index="0" value="1"/></Property>
          <Property name="CameraParallelScale"><Element index="0" value="2.5"/></Property>
          <Property name="CameraViewAngle" value="45"/>
        </Proxy>
        <ProxyCollection name="views"><Item id="17" name="Wake view"/></ProxyCollection>
        </ServerManagerState></ParaView>"""
    )
    exported = tmp_path / "camera.json"
    assert extract_camera(state, exported) == 0
    assert set(tmp_path.iterdir()) == {state, exported}
    assert list(json.loads(exported.read_text())["camera_views"]) == ["Wake_view"]

    views = load_camera_views_from_path(state)
    assert views == register_camera_views({"camera_file": "camera.json"}, tmp_path)
    assert views["17"] == views["Wake_view"]
    record = camera_record(views["17"])
    assert record["mode"] == "camera"
    assert record["parallel_projection"] is True
    for key, expected in {
        "position": [2, 3, 4],
        "focal_point": [1, 0, 0],
        "view_up": [0, 0, 1],
        "parallel_scale": 2.5,
        "view_angle": 45,
    }.items():
        assert record[key] == pytest.approx(expected, abs=1e-12, rel=1e-12)
    assert register_camera_views() == {}


def test_malformed_or_empty_state_preserves_export(tmp_path: Path) -> None:
    state = tmp_path / "wake.pvsm"
    out = tmp_path / "camera.json"
    out.write_text("original")
    for bad in ("<ParaView>", "<ParaView/>"):
        state.write_text(bad)
        with pytest.raises(ValueError):
            extract_camera(state, out)
    assert out.read_text() == "original"


def test_reject_ambiguous_camera_names() -> None:
    camera = {"camera_position": "1,2,3; 0,0,0; 0,1,0"}
    with pytest.raises(ValueError, match="ambiguous camera"):
        register_camera_views({"camera_views": {"View 1": camera, "View_1": camera}})


@pytest.mark.parametrize("position", ["0 0 0", "0 1 0", "nan 1 1"])
def test_reject_invalid_vectors(position: str) -> None:
    camera = {"position": position, "focal_point": "0,0,0", "view_up": "0,1,0"}
    with pytest.raises(ValueError, match="camera"):
        register_camera_views({"camera_views": {"case": camera}})


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_camera_rejects_nearly_parallel_up_at_any_scale(scale: float) -> None:
    camera = {"position": [scale, 0, 0], "focal_point": [0, 0, 0], "view_up": [scale, scale * 1e-12, 0]}
    with pytest.raises(ValueError, match="up vector"):
        register_camera_views({"camera_views": {"flat": camera}})
    camera["view_up"] = [0, scale, 0]
    assert "valid" in register_camera_views({"camera_views": {"valid": camera}})


def test_null_camera_properties_fall_back_to_paraview_aliases() -> None:
    raw = {
        "position": None,
        "CameraPosition": [2, 3, 4],
        "CameraFocalPoint": [0, 0, 0],
        "parallel_scale": None,
        "CameraParallelScale": 2.5,
        "view_angle": None,
        "CameraViewAngle": 45,
        "parallel_projection": None,
        "CameraParallelProjection": True,
    }
    _, camera = register_camera_views({"camera_views": {"view": raw}})["view"]
    assert camera["parallel_scale"] == pytest.approx(2.5, abs=1e-12, rel=1e-12)
    assert camera["view_angle"] == pytest.approx(45, abs=1e-12, rel=1e-12)
    assert camera["parallel_projection"] is True
    raw["parallel_projection"] = False
    assert register_camera_views({"camera_views": {"view": raw}})["view"][1]["parallel_projection"] is False
