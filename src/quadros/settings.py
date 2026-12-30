"""Typed render defaults and compatibility with the original environment variables."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal, TypeVar

from .gradients import GradientOptions
from .validation import boolean, check_keys, finite_number


def default_config() -> Path | None:
    raw = os.getenv("NEK_RENDER_CONFIG")
    return Path(raw) if raw else None


def clean_snapshot_output() -> bool:
    return boolean(os.getenv("NEK_CLEAN_SNAPSHOT_OUTPUT", "true"))


def default_compositions() -> str:
    return os.getenv("NEK_COMPOSITIONS", "")


_T = TypeVar("_T")


def _option(default: _T, env: str) -> _T:
    return field(default=default, metadata={"env": env})


@dataclass(frozen=True)
class ImageSettings:
    image_format: str = _option("png", "PYVISTA_IMAGE_FORMAT")
    image_quality: int = _option(95, "PYVISTA_IMAGE_QUALITY")
    png_compress_level: int = _option(6, "PYVISTA_PNG_COMPRESS_LEVEL")
    window_width: int = _option(1200, "PYVISTA_WINDOW_WIDTH")
    window_height: int = _option(850, "PYVISTA_WINDOW_HEIGHT")
    resolution_presets_text: str = _option("fullhd,2k,4k", "PYVISTA_RESOLUTION_PRESETS")
    resolution_scale: int = _option(1, "PYVISTA_RESOLUTION_SCALE")
    high_res_subdir_min_width: int = _option(2560, "PYVISTA_HIGH_RES_SUBDIR_MIN_WIDTH")
    high_res_subdir_min_height: int = _option(1440, "PYVISTA_HIGH_RES_SUBDIR_MIN_HEIGHT")

    def __post_init__(self) -> None:
        if not 0 <= self.image_quality <= 100:
            raise ValueError("image_quality must be in [0,100]")
        if not 0 <= self.png_compress_level <= 9:
            raise ValueError("PNG compression must be in [0,9]")
        if min(self.window_width, self.window_height, self.resolution_scale) <= 0:
            raise ValueError("Dimensions and scale must be positive")
        if self.image_format not in {"png", "jpeg", "webp", "tiff"}:
            raise ValueError("Unsupported image format")

    @property
    def extension(self) -> str:
        return "jpg" if self.image_format == "jpeg" else self.image_format


@dataclass(frozen=True)
class SurfaceSettings:
    contour_method: Literal["contour"] = _option("contour", "NEK_CONTOUR_METHOD")
    contour_compute_normals: bool = _option(True, "NEK_CONTOUR_COMPUTE_NORMALS")
    contour_compute_gradients: bool = _option(False, "NEK_CONTOUR_COMPUTE_GRADIENTS")
    contour_compute_scalars: bool = _option(True, "NEK_CONTOUR_COMPUTE_SCALARS")
    surface_clean: bool = _option(True, "NEK_SURFACE_CLEAN")
    surface_clean_tolerance: float = _option(1e-10, "NEK_SURFACE_CLEAN_TOLERANCE")

    def __post_init__(self) -> None:
        if self.contour_method != "contour":
            raise ValueError("Nek elements require contour_method=contour")


@dataclass(frozen=True)
class Smoothing:
    surface_smooth_method: str = _option("laplacian", "NEK_SURFACE_SMOOTH_METHOD")
    surface_smooth_iterations: int = _option(0, "NEK_SURFACE_SMOOTH_ITERATIONS")
    surface_smooth_relaxation: float = _option(0.01, "NEK_SURFACE_SMOOTH_RELAXATION")
    surface_taubin_pass_band: float = _option(0.1, "NEK_SURFACE_TAUBIN_PASS_BAND")
    surface_smooth_edge_angle: float = _option(15.0, "NEK_SURFACE_SMOOTH_EDGE_ANGLE")
    surface_smooth_feature_angle: float = _option(45.0, "NEK_SURFACE_SMOOTH_FEATURE_ANGLE")
    surface_smooth_boundary: bool = _option(True, "NEK_SURFACE_SMOOTH_BOUNDARY")
    surface_smooth_feature: bool = _option(False, "NEK_SURFACE_SMOOTH_FEATURE")

    def __post_init__(self) -> None:
        if self.surface_smooth_method not in {"none", "laplacian", "taubin"}:
            raise ValueError(f"Unknown surface_smooth_method {self.surface_smooth_method!r}")
        if self.surface_smooth_iterations < 0:
            raise ValueError("Expected nonnegative smoothing iterations")

    def for_scene(self, scene: Mapping[str, object]) -> Smoothing:
        return replace(self, **_values(self, scene))


@dataclass(frozen=True)
class Appearance:
    anti_aliasing: str = _option("msaa", "PYVISTA_ANTI_ALIASING")
    anti_aliasing_samples: int = _option(8, "PYVISTA_ANTI_ALIASING_SAMPLES")
    iso_color_override: str = _option("auto", "NEK_ISO_COLOR")
    iso_colors_text: str = _option("", "NEK_ISO_COLORS")
    iso_opacity: float = _option(0.62, "NEK_ISO_OPACITY")
    iso_opacities_text: str = _option("", "NEK_ISO_OPACITIES")
    iso_smooth_shading: bool = _option(True, "NEK_ISO_SMOOTH_SHADING")
    iso_split_sharp_edges: bool = _option(False, "NEK_ISO_SPLIT_SHARP_EDGES")
    iso_lighting: bool = _option(True, "NEK_ISO_LIGHTING")
    iso_ambient: float = _option(0.3, "NEK_ISO_AMBIENT")
    iso_diffuse: float = _option(0.75, "NEK_ISO_DIFFUSE")
    iso_specular: float = _option(0.22, "NEK_ISO_SPECULAR")
    iso_specular_power: float = _option(24.0, "NEK_ISO_SPECULAR_POWER")
    body_color: str = _option("#8A8A8A", "NEK_BODY_COLOR")
    background: str = _option("white", "NEK_BACKGROUND")
    body_lighting: bool = _option(True, "NEK_BODY_LIGHTING")
    body_ambient: float = _option(0.4, "NEK_BODY_AMBIENT")
    body_diffuse: float = _option(0.7, "NEK_BODY_DIFFUSE")
    body_specular: float = _option(0.08, "NEK_BODY_SPECULAR")
    body_specular_power: float = _option(16.0, "NEK_BODY_SPECULAR_POWER")
    centerline: str = _option("", "NEK_CENTERLINE")
    centerline_color: str = _option("#E04040", "NEK_CENTERLINE_COLOR")
    centerline_width: float = _option(2.0, "NEK_CENTERLINE_WIDTH")
    annotation: bool = _option(True, "NEK_ANNOTATION")
    depth_peeling: bool = _option(False, "NEK_DEPTH_PEELING")
    depth_peels: int = _option(8, "NEK_DEPTH_PEELS")
    ssao: bool = _option(False, "NEK_SSAO")
    iso_pbr: bool = _option(False, "NEK_ISO_PBR")
    iso_metallic: float = _option(0.4, "NEK_ISO_METALLIC")
    iso_roughness: float = _option(0.35, "NEK_ISO_ROUGHNESS")
    environment_texture: str = _option("", "NEK_ENVIRONMENT")
    light_rig: bool = _option(False, "NEK_LIGHT_RIG")
    light_key: float = _option(0.95, "NEK_LIGHT_KEY")
    light_fill: float = _option(0.4, "NEK_LIGHT_FILL")
    light_rim: float = _option(0.75, "NEK_LIGHT_RIM")

    def __post_init__(self) -> None:
        if self.centerline:
            try:
                start, end = self.centerline.split(",")
                finite_number(start)
                finite_number(end)
            except ValueError as exc:
                raise ValueError("centerline requires two finite endpoints separated by a comma") from exc
        if not 0 <= self.iso_opacity <= 1:
            raise ValueError("Opacity must be in [0,1]")
        if self.anti_aliasing not in {"", "0", "false", "none", "msaa", "ssaa", "fxaa"}:
            raise ValueError("Unsupported anti-aliasing mode")


@dataclass(frozen=True)
class Settings:
    scene_subdirs: bool = _option(False, "PYVISTA_SCENE_SUBDIRS")
    camera_file: str = _option("", "PYVISTA_CAMERA_FILE")
    view_names_text: str = _option("top,side,front,iso,side_iso_left,side_iso_right", "PYVISTA_VIEWS")
    show_bounds: bool = _option(False, "PYVISTA_SHOW_BOUNDS")
    skip_missing_iso: bool = _option(False, "NEK_SKIP_MISSING_ISO")
    iso_specs_text: str = _option("u=+-0.01;v=+-0.02;w=+-0.01", "NEK_ISO_SPECS")
    body_object: str = _option("auto", "NEK_OBJECT")
    body_diameter: float = _option(1.0, "NEK_BODY_D")
    body_center: tuple[float, float, float] = _option((0.0, 0.0, 0.0), "NEK_BODY_CENTER")
    roi_text: str = _option("auto", "NEK_ROI")
    roi_upstream_d: float = _option(1.5, "NEK_ROI_UPSTREAM_D")
    roi_downstream_d: float = _option(12.0, "NEK_ROI_DOWNSTREAM_D")
    roi_radius_d: float = _option(4.0, "NEK_ROI_RADIUS_D")
    case_label_override: str = _option("auto", "NEK_CASE_LABEL")
    camera_zoom: float = _option(1.18, "PYVISTA_CAMERA_ZOOM")

    image: ImageSettings = ImageSettings()
    surface: SurfaceSettings = SurfaceSettings()
    smoothing: Smoothing = Smoothing()
    appearance: Appearance = Appearance()
    gradient_options: GradientOptions | None = None

    def __post_init__(self) -> None:
        if self.body_object not in {"cube", "sphere", "none", "auto"}:
            raise ValueError("body must be cube, sphere, none or auto")
        if len(self.body_center) != 3 or not all(map(math.isfinite, self.body_center)):
            raise ValueError("body_center must contain three finite coordinates")
        if self.body_diameter <= 0:
            raise ValueError("body_diameter must be positive")

    @classmethod
    def from_env(cls, overrides: Mapping[str, object] | None = None, *, simple: bool = False) -> Settings:
        env = os.environ
        options = dict(overrides or {})
        check_keys(options, OPTIONS.keys(), "settings")
        values: dict[str, object] = {}
        if simple:
            values.update(view_names_text="iso", resolution_presets_text="fullhd")
        if "NEK_ISO_FIELD" in env or "NEK_ISO_VALUE" in env:
            values["iso_specs_text"] = f"{env.get('NEK_ISO_FIELD', 'u')}={env.get('NEK_ISO_VALUE', '0.0')}"
        if "PYVISTA_RESOLUTION_PRESET" in env:
            values["resolution_presets_text"] = env["PYVISTA_RESOLUTION_PRESET"]
        if "NEK_CAMERA_FILE" in env:
            values["camera_file"] = env["NEK_CAMERA_FILE"]
        values.update({key: env[var] for key, (var, _) in OPTIONS.items() if var in env})
        values.update(options)
        return cls(
            **_values(cls, values),
            image=ImageSettings(**_values(ImageSettings, values)),
            surface=SurfaceSettings(**_values(SurfaceSettings, values)),
            smoothing=Smoothing(**_values(Smoothing, values)),
            appearance=Appearance(**_values(Appearance, values)),
            gradient_options=_gradients(values),
        )


GRADIENT_KEYS = {
    "gradient_averaging": ("NEK_GRADIENT_AVERAGE", "off"),
    "gradient_tolerance": ("NEK_GRADIENT_AVERAGE_TOLERANCE", GradientOptions.tolerance),
    "gradient_margin": ("NEK_GRADIENT_AVERAGE_MARGIN", GradientOptions.margin),
}


OPTION_GROUPS = (Settings, ImageSettings, SurfaceSettings, Smoothing, Appearance)
OPTIONS = {
    item.name: (item.metadata["env"], item.default)
    for group in OPTION_GROUPS
    for item in fields(group)
    if "env" in item.metadata
} | GRADIENT_KEYS


def _gradients(values: Mapping[str, object]) -> GradientOptions | None:
    averaging = values.get("gradient_averaging", "off")
    weight = str(averaging).strip().lower()
    if weight not in {"count", "mass"}:
        if not boolean(averaging):
            return None
        weight = os.getenv("NEK_GRADIENT_AVERAGE_WEIGHT", "count").strip().lower()
    return GradientOptions(
        tolerance=finite_number(values.get("gradient_tolerance", GradientOptions.tolerance)),
        margin=finite_number(values.get("gradient_margin", GradientOptions.margin)),
        weight=weight,
    )


def _values(
    group: type[Settings | ImageSettings | SurfaceSettings | Smoothing | Appearance] | Smoothing,
    values: Mapping[str, object],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in fields(group):
        key = item.name
        if key not in values or "env" not in item.metadata:
            continue
        raw = values[key]
        if raw is None:
            raise ValueError(f"{key} cannot be null")
        if key == "body_center":
            coordinates = raw.split(",") if isinstance(raw, str) else raw
            if not isinstance(coordinates, (list, tuple)):
                raise ValueError("body_center must contain three finite coordinates")
            raw = tuple(finite_number(v) for v in coordinates)
        elif isinstance(item.default, bool):
            raw = boolean(raw)
        elif isinstance(item.default, int):
            if isinstance(raw, bool) or not isinstance(raw, (str, int)):
                raise ValueError(f"{key} must be an integer")
            raw = int(raw)
        elif isinstance(item.default, float):
            raw = finite_number(raw)
        else:
            raw = str(raw)
            if key in {"anti_aliasing", "surface_smooth_method", "body_object", "contour_method", "image_format"}:
                raw = raw.lower()
            if key == "surface_smooth_method" and raw in {"", "0", "false", "off"}:
                raw = "none"
            if key == "image_format":
                raw = raw.lstrip(".")
                if raw == "jpg":
                    raw = "jpeg"
        result[key] = raw
    return result
