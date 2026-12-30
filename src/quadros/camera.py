"""Shared ParaView and JSON camera parsing and PyVista view setup."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .validation import boolean, check_keys, read_object

CAMERA_KEYS = {
    "name",
    "proxy_id",
    "mode",
    "pyvista_camera_position",
    "camera_position",
    "position",
    "CameraPosition",
    "focal_point",
    "focalPoint",
    "CameraFocalPoint",
    "view_up",
    "viewUp",
    "CameraViewUp",
    "parallel_scale",
    "CameraParallelScale",
    "view_angle",
    "CameraViewAngle",
    "parallel_projection",
    "CameraParallelProjection",
    "zoom",
    "apply_scene_zoom",
}


def _name(text: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    if not label or label in {".", ".."}:
        raise ValueError(f"invalid camera name {text!r}")
    return label


def float_tuple(raw, expected: int | None = None) -> tuple[float, ...]:
    if isinstance(raw, str):
        raw = [part for part in re.split(r"[, ]+", raw.strip()) if part]
    try:
        values = tuple(float(part) for part in raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid camera vector {raw!r}") from exc
    if expected is not None and len(values) != expected:
        raise ValueError(f"expected {expected} values, got {len(values)}")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("camera vectors must be finite")
    return values


def pyvista_camera_position_tuple(raw) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    if isinstance(raw, str):
        pieces = [piece.strip() for piece in raw.split(";") if piece.strip()]
    else:
        pieces = raw
    if not isinstance(pieces, (tuple, list)) or len(pieces) != 3:
        raise ValueError("PyVista camera_position must contain position, focal_point, and view_up")
    return (
        float_tuple(pieces[0], 3),
        float_tuple(pieces[1], 3),
        float_tuple(pieces[2], 3),
    )


def camera_view_spec(raw: dict) -> tuple[str, dict[str, Any]]:
    pyvista_camera_position = raw.get("pyvista_camera_position", raw.get("camera_position"))
    if pyvista_camera_position is not None:
        position, focal_point, view_up = pyvista_camera_position_tuple(pyvista_camera_position)
    else:
        position = float_tuple(raw.get("position", raw.get("CameraPosition")), 3)
        focal_point = float_tuple(raw.get("focal_point", raw.get("CameraFocalPoint", raw.get("focalPoint"))), 3)
        view_up = float_tuple(raw.get("view_up", raw.get("CameraViewUp", raw.get("viewUp", (0, 1, 0)))), 3)
    camera: dict[str, Any] = {
        "position": position,
        "focal_point": focal_point,
        "view_up": view_up,
    }
    for source_key, target_key in (
        ("parallel_scale", "parallel_scale"),
        ("CameraParallelScale", "parallel_scale"),
        ("view_angle", "view_angle"),
        ("CameraViewAngle", "view_angle"),
        ("zoom", "zoom"),
    ):
        if source_key in raw and raw[source_key] is not None:
            camera[target_key] = float(raw[source_key])
    for source_key, target_key in (
        ("parallel_projection", "parallel_projection"),
        ("CameraParallelProjection", "parallel_projection"),
        ("apply_scene_zoom", "apply_scene_zoom"),
    ):
        if source_key in raw and raw[source_key] is not None:
            camera[target_key] = boolean(raw[source_key])
    for key in ("parallel_scale", "zoom", "view_angle"):
        if key in camera and (not math.isfinite(camera[key]) or camera[key] <= 0):
            raise ValueError(f"camera {key} must be finite and positive")
    if camera.get("view_angle", 30) >= 180:
        raise ValueError("camera view_angle must be below 180 degrees")
    if not np.any(np.cross(np.subtract(position, focal_point), view_up)):
        raise ValueError("camera position, focal point and up vector must define a view")
    return ("camera", camera)


def _xml_values(prop: ET.Element) -> list[str]:
    entries = [
        (int(child.get("index", str(i))), child.attrib["value"])
        for i, child in enumerate(prop.findall("Element"))
        if "value" in child.attrib
    ]
    if entries:
        return [value for _, value in sorted(entries)]
    return [prop.attrib["value"]] if "value" in prop.attrib else []


def paraview_cameras(path: Path) -> dict[str, dict]:
    """Read the registered view names, retaining proxy IDs for older render configs."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"invalid ParaView state {path}: {exc}") from exc
    names = {
        item.attrib["id"]: item.attrib["name"]
        for item in root.findall(".//ProxyCollection[@name='views']/Item")
        if item.get("id") and item.get("name")
    }
    cameras: dict[str, dict] = {}
    for proxy in root.iter("Proxy"):
        if proxy.find("Property[@name='CameraPosition']") is None:
            continue
        proxy_id = proxy.get("id", "")
        label = names.get(proxy_id) or proxy.get("registrationName") or proxy.get("name")
        name = _name(label or proxy_id or f"paraview_{len(cameras) + 1}")
        if name in cameras:
            raise ValueError(f"duplicate ParaView camera name {name!r}")
        raw: dict[str, Any] = {}
        for prop in proxy.findall("Property"):
            key = prop.get("name", "")
            if key in {
                "CameraPosition",
                "CameraFocalPoint",
                "CameraViewUp",
                "CameraParallelScale",
                "CameraParallelProjection",
                "CameraViewAngle",
            }:
                values = _xml_values(prop)
                if values:
                    raw[key] = values[0] if len(values) == 1 else values
        _, camera = camera_view_spec(raw)
        if proxy_id and proxy_id != name:
            camera["proxy_id"] = proxy_id
        camera["pyvista_camera_position"] = [camera[k] for k in ("position", "focal_point", "view_up")]
        cameras[name] = camera
    if not cameras:
        raise ValueError(f"no cameras found in {path}")
    return cameras


def parse_json_camera_views(config: dict) -> dict[str, tuple]:
    if "camera_views" in config and "cameras" in config:
        raise ValueError("Use either camera_views or cameras")
    raw_views = config.get("camera_views", config.get("cameras"))
    if raw_views is None and "scenes" not in config:
        raw_views = config.get("views", config)
    if raw_views is None:
        return {}
    if isinstance(raw_views, list):
        if not all(isinstance(item, dict) for item in raw_views):
            raise ValueError("camera entries must be objects")
        entries = [(item.get("name", f"camera_{i}"), item) for i, item in enumerate(raw_views, 1)]
    elif isinstance(raw_views, dict):
        entries = list(raw_views.items())
    else:
        raise ValueError("camera_views/cameras must be an object or list")
    views: dict[str, tuple] = {}
    for name, raw in entries:
        if not isinstance(raw, dict):
            raise ValueError(f"expected an object for camera {name!r}")
        check_keys(raw, CAMERA_KEYS, f"camera_views.{name}")
        spec = camera_view_spec(raw)
        labels = [_name(str(name))]
        if raw.get("proxy_id"):
            labels.append(_name(str(raw["proxy_id"])))
        for label in labels:
            if label in views:
                raise ValueError(f"ambiguous camera name or proxy ID {label!r}")
            views[label] = spec
    return views


def load_camera_views_from_path(path: Path) -> dict[str, tuple]:
    if path.suffix.lower() == ".json":
        config = read_object(path)
    else:
        config = {"camera_views": paraview_cameras(path)}
    return parse_json_camera_views(config)


def register_camera_views(
    config: dict | None = None, base_dir: Path | None = None, camera_file: str = ""
) -> dict[str, tuple]:
    config = config or {}
    views = {}
    for filename in (camera_file, config.get("camera_file")):
        if filename:
            path = Path(filename).expanduser()
            views.update(load_camera_views_from_path(base_dir / path if base_dir else path))
    if "camera_views" in config or "cameras" in config:
        views.update(parse_json_camera_views(config))
    return views


def set_view(plotter, view_spec, zoom: float, body_diameter: float = 1.0) -> None:
    mode = view_spec[0]
    if mode == "axis":
        view_name = view_spec[1]
        if view_name == "xy":
            plotter.view_xy()
        elif view_name == "xz":
            plotter.view_xz()
        elif view_name == "yz":
            plotter.view_yz()
        elif view_name == "iso":
            plotter.view_isometric()
        else:
            raise ValueError(f"unknown axis view: {view_name}")
    elif mode == "direction":
        direction = np.asarray(view_spec[1], dtype=float)
        viewup = tuple(float(x) for x in view_spec[2])
        direction /= np.linalg.norm(direction)
        xmin, xmax, ymin, ymax, zmin, zmax = plotter.bounds
        center = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)])
        span = np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])
        distance = max(span, body_diameter) * 1.8
        plotter.camera_position = [tuple(center + direction * distance), tuple(center), viewup]
    elif mode == "camera":
        camera = view_spec[1]
        plotter.camera_position = [
            tuple(camera["position"]),
            tuple(camera["focal_point"]),
            tuple(camera["view_up"]),
        ]
        if "parallel_projection" in camera:
            plotter.camera.parallel_projection = bool(camera["parallel_projection"])
        if "parallel_scale" in camera:
            plotter.camera.parallel_scale = float(camera["parallel_scale"])
        if "view_angle" in camera:
            plotter.camera.view_angle = float(camera["view_angle"])
        if "zoom" in camera:
            plotter.camera.zoom(float(camera["zoom"]))
        if camera.get("apply_scene_zoom", False):
            plotter.camera.zoom(zoom)
        return
    else:
        raise ValueError(f"unknown view mode: {mode}")
    plotter.camera.zoom(zoom)


def camera_record(view_spec) -> dict:
    if view_spec[0] != "camera":
        return {"mode": view_spec[0]}
    return {
        "mode": "camera",
        **{key: list(value) if isinstance(value, tuple) else value for key, value in view_spec[1].items()},
    }
