"""Resolve environment defaults and JSON scenes once per render call."""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar, overload

from .fields import canonical_field_name, expand_field_names, resolve_field_name
from .gradients import GradientOptions


def _option(default, env: str):
    return field(default=default, metadata={"env": env})


def boolean(value: object) -> bool:
    raw = str(value).strip().lower()
    if raw in {"0", "false", "off", "none", "no"}:
        return False
    if raw in {"1", "true", "on", "yes"}:
        return True
    raise ValueError(f"Expected a boolean, got {value!r}")


@dataclass(frozen=True)
class Settings:
    image_format: str = _option("png", "PYVISTA_IMAGE_FORMAT")
    image_quality: int = _option(95, "PYVISTA_IMAGE_QUALITY")
    png_compress_level: int = _option(6, "PYVISTA_PNG_COMPRESS_LEVEL")
    window_width: int = _option(1200, "PYVISTA_WINDOW_WIDTH")
    window_height: int = _option(850, "PYVISTA_WINDOW_HEIGHT")
    resolution_presets_text: str = _option("fullhd,2k,4k", "PYVISTA_RESOLUTION_PRESETS")
    resolution_scale: int = _option(1, "PYVISTA_RESOLUTION_SCALE")
    high_res_subdir_min_width: int = _option(2560, "PYVISTA_HIGH_RES_SUBDIR_MIN_WIDTH")
    high_res_subdir_min_height: int = _option(1440, "PYVISTA_HIGH_RES_SUBDIR_MIN_HEIGHT")
    scene_subdirs: bool = _option(False, "PYVISTA_SCENE_SUBDIRS")
    camera_file: str = _option("", "PYVISTA_CAMERA_FILE")
    view_names_text: str = _option("top,side,front,iso,side_iso_left,side_iso_right", "PYVISTA_VIEWS")
    show_bounds: bool = _option(False, "PYVISTA_SHOW_BOUNDS")
    skip_missing_iso: bool = _option(False, "NEK_SKIP_MISSING_ISO")
    anti_aliasing: str = _option("msaa", "PYVISTA_ANTI_ALIASING")
    anti_aliasing_samples: int = _option(8, "PYVISTA_ANTI_ALIASING_SAMPLES")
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
    contour_method: str = _option("contour", "NEK_CONTOUR_METHOD")
    contour_compute_normals: bool = _option(True, "NEK_CONTOUR_COMPUTE_NORMALS")
    contour_compute_gradients: bool = _option(False, "NEK_CONTOUR_COMPUTE_GRADIENTS")
    contour_compute_scalars: bool = _option(True, "NEK_CONTOUR_COMPUTE_SCALARS")
    surface_clean: bool = _option(True, "NEK_SURFACE_CLEAN")
    surface_clean_tolerance: float = _option(1e-10, "NEK_SURFACE_CLEAN_TOLERANCE")
    surface_smooth_method: str = _option("laplacian", "NEK_SURFACE_SMOOTH_METHOD")
    surface_smooth_iterations: int = _option(0, "NEK_SURFACE_SMOOTH_ITERATIONS")
    surface_smooth_relaxation: float = _option(0.01, "NEK_SURFACE_SMOOTH_RELAXATION")
    surface_taubin_pass_band: float = _option(0.1, "NEK_SURFACE_TAUBIN_PASS_BAND")
    surface_smooth_edge_angle: float = _option(15.0, "NEK_SURFACE_SMOOTH_EDGE_ANGLE")
    surface_smooth_feature_angle: float = _option(45.0, "NEK_SURFACE_SMOOTH_FEATURE_ANGLE")
    surface_smooth_boundary: bool = _option(True, "NEK_SURFACE_SMOOTH_BOUNDARY")
    surface_smooth_feature: bool = _option(False, "NEK_SURFACE_SMOOTH_FEATURE")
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

    gradient_options: GradientOptions | None = None

    @classmethod
    def from_env(cls, overrides: dict | None = None) -> Settings:
        values: dict[str, Any] = {}
        env = os.environ
        options = dict(overrides or {})
        if "NEK_ISO_FIELD" in env or "NEK_ISO_VALUE" in env:
            values["iso_specs_text"] = f"{env.get('NEK_ISO_FIELD', 'u')}={env.get('NEK_ISO_VALUE', '0.0')}"
        if "PYVISTA_RESOLUTION_PRESET" in env:
            values["resolution_presets_text"] = env["PYVISTA_RESOLUTION_PRESET"]
        if "NEK_CAMERA_FILE" in env:
            values["camera_file"] = env["NEK_CAMERA_FILE"]
        averaging = options.pop("gradient_averaging", env.get("NEK_GRADIENT_AVERAGE", "off"))
        tolerance = options.pop("gradient_tolerance", env.get("NEK_GRADIENT_AVERAGE_TOLERANCE", "1e-5"))
        margin = options.pop("gradient_margin", env.get("NEK_GRADIENT_AVERAGE_MARGIN", "1"))
        weight = str(averaging).strip().lower()
        if weight in {"count", "mass"} or boolean(averaging):
            if weight not in {"count", "mass"}:
                weight = env.get("NEK_GRADIENT_AVERAGE_WEIGHT", "count").strip().lower()
            values["gradient_options"] = GradientOptions(
                tolerance=float(tolerance),
                margin=float(margin),
                weight=weight,
            )
        for item in fields(cls):
            if "env" not in item.metadata:
                continue
            key = item.name
            raw = options.pop(key, env.get(item.metadata["env"]))
            if raw is None:
                continue
            if key == "body_center":
                raw = tuple(float(v) for v in (raw.split(",") if isinstance(raw, str) else raw))
            elif isinstance(item.default, bool):
                raw = boolean(raw)
            else:
                converter: Callable = type(item.default)
                raw = converter(raw)
            if key in {"anti_aliasing", "surface_smooth_method", "body_object", "contour_method", "image_format"}:
                raw = raw.lower()
            if key == "image_format":
                raw = raw.lstrip(".")
                if raw == "jpg":
                    raw = "jpeg"
            values[key] = raw
        if options:
            raise ValueError(f"Unknown settings: {', '.join(sorted(options))}")
        return cls(**values)

    def __post_init__(self):
        if any(isinstance(v, float) and not math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Render settings must be finite")
        if not 0 <= self.iso_opacity <= 1 or not 0 <= self.png_compress_level <= 9:
            raise ValueError("Opacity must be in [0,1] and PNG compression in [0,9]")
        if self.body_object not in {"cube", "sphere", "none", "auto"}:
            raise ValueError("body must be cube, sphere, none or auto")
        if len(self.body_center) != 3 or not all(map(math.isfinite, self.body_center)):
            raise ValueError("body_center must contain three finite coordinates")
        if min(self.window_width, self.window_height, self.resolution_scale, self.body_diameter) <= 0:
            raise ValueError("Dimensions and scale must be positive")
        if self.image_format not in {"png", "jpeg", "webp", "tiff"}:
            raise ValueError("Unsupported image format")
        if self.contour_method != "contour":
            raise ValueError("Nek elements require contour_method=contour")
        if self.anti_aliasing not in {"", "0", "false", "none", "msaa", "ssaa", "fxaa"}:
            raise ValueError("Unsupported anti-aliasing mode")

    @property
    def extension(self) -> str:
        return "jpg" if self.image_format == "jpeg" else self.image_format


RESOLUTION_PRESETS = {
    "hd": (1280, 720),
    "720p": (1280, 720),
    "fullhd": (1920, 1080),
    "fhd": (1920, 1080),
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "qhd": (2560, 1440),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "uhd": (3840, 2160),
    "2160p": (3840, 2160),
}

RESOLUTION_CANONICAL_LABELS = {
    "720p": "hd",
    "fhd": "fullhd",
    "1080p": "fullhd",
    "qhd": "2k",
    "1440p": "2k",
    "uhd": "4k",
    "2160p": "4k",
}

BUILTIN_VIEWS = {
    # Flow convention: x streamwise, y vertical, z spanwise.
    "top": ("axis", "xz"),
    "side": ("axis", "xy"),
    "front": ("axis", "yz"),
    "iso": ("axis", "iso"),
    "side_iso": ("direction", (1.0, 0.35, 1.0), (0.0, 1.0, 0.0)),
    "side_iso_left": ("direction", (1.0, 0.35, 1.0), (0.0, 1.0, 0.0)),
    "side_iso_right": ("direction", (1.0, 0.35, -1.0), (0.0, 1.0, 0.0)),
    "front_iso": ("direction", (1.0, 0.35, 0.45), (0.0, 1.0, 0.0)),
    "rear_iso": ("direction", (-1.0, 0.35, 0.45), (0.0, 1.0, 0.0)),
    "top_iso": ("direction", (0.75, 1.0, 0.75), (0.0, 0.0, 1.0)),
}

FIELD_STYLE_ALIASES = {
    "u": ("ux", "velx", "velocity_x"),
    "v": ("uy", "vely", "velocity_y"),
    "w": ("uz", "velz", "velocity_z"),
    "p": ("pressure",),
    "temp": ("temperature", "t"),
    "temp0": ("temperature", "t"),
    "speed": ("velocity_magnitude", "velmag", "mag", "magnitude"),
}


@dataclass(frozen=True)
class RenderResolution:
    label: str
    width: int
    height: int
    scale: int
    use_subdir: bool


@dataclass(frozen=True)
class IsoSpec:
    field: str
    value: float
    label: str
    color: str
    opacity: float
    requested_field: str = ""


@dataclass(frozen=True)
class CompositionSpec:
    name: str
    iso_specs_text: str
    view_names: tuple[str, ...] | None
    resolutions: tuple[RenderResolution, ...] | None


@dataclass(frozen=True)
class SceneSpec:
    name: str
    iso_specs_text: str
    iso_colors: dict[str, str]
    iso_opacities: dict[str, float]
    compositions: tuple[CompositionSpec, ...]
    view_names: tuple[str, ...]
    resolutions: tuple[RenderResolution, ...]
    roi_bounds: tuple[float, float, float, float, float, float] | None
    camera_zoom: float
    show_bounds: bool
    use_scene_subdir: bool
    surface_smooth_method: str
    surface_smooth_iterations: int
    surface_smooth_relaxation: float
    surface_taubin_pass_band: float
    surface_smooth_edge_angle: float
    surface_smooth_feature_angle: float
    surface_smooth_boundary: bool
    surface_smooth_feature: bool


@dataclass(frozen=True)
class RenderCase:
    field_path: Path
    output_dir: Path
    file_label: str
    object_name: str


def clean_label(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Labels must be strings")
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    if label in {"", ".", ".."}:
        raise ValueError(f"Invalid label {text!r}")
    return label


def value_label(value: float) -> str:
    if abs(value) < 1e-14:
        return "0"
    prefix = "p" if value > 0 else "m"
    body = f"{abs(value):g}".replace(".", "p").replace("+", "").replace("-", "")
    return f"{prefix}{body}"


def parse_roi(
    settings: Settings, text: str, upstream_d: float, downstream_d: float, radius_d: float
) -> tuple[float, float, float, float, float, float] | None:
    text = str(text).strip().lower()
    if text in {"none", "full", "all", "0", "false"}:
        return None

    cx, cy, cz = settings.body_center
    if text == "auto" and settings.body_object == "none":
        return None
    if text == "auto":
        return (
            cx - upstream_d * settings.body_diameter,
            cx + downstream_d * settings.body_diameter,
            cy - radius_d * settings.body_diameter,
            cy + radius_d * settings.body_diameter,
            cz - radius_d * settings.body_diameter,
            cz + radius_d * settings.body_diameter,
        )

    values = tuple(float(x) for x in re.split(r"[, ]+", text) if x)
    if (
        len(values) != 6
        or not all(map(math.isfinite, values))
        or any(a >= b for a, b in zip(values[::2], values[1::2]))
    ):
        raise ValueError("NEK_ROI must be auto, none, or six values: xmin,xmax,ymin,ymax,zmin,zmax")
    return values


def parse_resolutions(text, settings: Settings) -> tuple[RenderResolution, ...]:
    presets = {**RESOLUTION_PRESETS, "custom": (settings.window_width, settings.window_height)}
    if isinstance(text, list) and len(text) == 2 and all(type(v) is int for v in text):
        if min(text) < 1:
            raise ValueError("Resolution must be positive")
        presets["custom"] = (text[0], text[1])
        text = "custom"
    if isinstance(text, (list, tuple)):
        text = ",".join(str(item) for item in text)

    names = [name.strip().lower() for name in str(text).split(",") if name.strip()]
    if not names:
        raise ValueError("PYVISTA_RESOLUTION_PRESETS produced no resolutions")

    resolutions = []
    for name in names:
        if name not in presets:
            raise ValueError(f"unknown resolution preset {name!r}; choose from {sorted(presets)}")
        width, height = presets[name]
        label = RESOLUTION_CANONICAL_LABELS.get(name, name)
        if name == "custom":
            label = f"custom_{width}x{height}"
        if settings.resolution_scale != 1:
            label = f"{label}_x{settings.resolution_scale}"
        use_subdir = (
            width * settings.resolution_scale >= settings.high_res_subdir_min_width
            or height * settings.resolution_scale >= settings.high_res_subdir_min_height
        )
        resolutions.append(RenderResolution(label, width, height, settings.resolution_scale, use_subdir))

    return tuple(resolutions)


def group_resolutions_by_aspect(resolution_set: tuple[RenderResolution, ...]):
    groups = defaultdict(list)
    for resolution in resolution_set:
        width = resolution.width * resolution.scale
        height = resolution.height * resolution.scale
        groups[round(width / height, 6)].append(resolution)
    return tuple(tuple(group) for group in groups.values())


def csv_list(value, default: str) -> tuple[str, ...]:
    if value is None:
        value = default
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise ValueError("Views must be an array of names or a comma-separated string")
    return tuple(item.strip() for item in value if item.strip())


_Setting = TypeVar("_Setting")


@overload
def parse_setting_map(raw: object) -> dict[str, str]: ...


@overload
def parse_setting_map(raw: object, value_parser: Callable[[str], _Setting]) -> dict[str, _Setting]: ...


def parse_setting_map(raw: object, value_parser: Callable[[str], object] = str) -> Mapping[str, object]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {str(key).strip().lower(): value_parser(value) for key, value in raw.items()}
    if isinstance(raw, (list, tuple)):
        raw = ",".join(str(item) for item in raw)

    mapping = {}
    for entry in re.split(r"[,;\n]+", str(raw)):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"style-map entries must look like key=value, got {entry!r}")
        key, value = entry.split("=", 1)
        mapping[key.strip().lower()] = value_parser(value.strip())
    return mapping


def parse_compositions(raw, settings: Settings) -> tuple[CompositionSpec, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [entry.strip() for entry in raw.split("|") if entry.strip()]
    if not isinstance(raw, list):
        raise ValueError("Expected an array of compositions")

    compositions = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, str):
            if ":" in item:
                name, iso_text = item.split(":", 1)
                name = name.strip()
            else:
                name = f"composition_{index}"
                iso_text = item
            compositions.append(
                CompositionSpec(
                    name=clean_label(name),
                    iso_specs_text=iso_text.strip(),
                    view_names=None,
                    resolutions=None,
                )
            )
            continue

        if not isinstance(item, dict):
            raise ValueError("composition entries must be strings or objects")

        name = clean_label(item.get("name", f"composition_{index}"))
        raw_specs = item.get("iso_specs")
        if raw_specs is None:
            raise ValueError(f"composition {name!r} is missing iso_specs")
        iso_text = ";".join(str(part) for part in raw_specs) if isinstance(raw_specs, (list, tuple)) else str(raw_specs)

        compositions.append(
            CompositionSpec(
                name=name,
                iso_specs_text=str(iso_text),
                view_names=csv_list(item.get("views"), "") if item.get("views") is not None else None,
                resolutions=parse_resolutions(item["resolutions"], settings) if "resolutions" in item else None,
            )
        )

    return tuple(compositions)


def scene_from_dict(raw: dict, settings: Settings) -> SceneSpec:
    name = clean_label(raw.get("name", "scene"))
    iso_text = raw.get("iso_specs", settings.iso_specs_text)
    if isinstance(iso_text, (list, tuple)):
        iso_text = ";".join(str(item) for item in iso_text)
    smooth_method = str(raw.get("surface_smooth_method", settings.surface_smooth_method)).lower()
    if smooth_method in {"", "0", "false", "off"}:
        smooth_method = "none"
    if smooth_method not in {"none", "laplacian", "taubin"}:
        raise ValueError(f"scene {name!r} has unknown surface_smooth_method {smooth_method!r}")

    roi_bounds = parse_roi(
        settings,
        raw.get("roi", settings.roi_text),
        float(raw.get("roi_upstream_d", settings.roi_upstream_d)),
        float(raw.get("roi_downstream_d", settings.roi_downstream_d)),
        float(raw.get("roi_radius_d", settings.roi_radius_d)),
    )

    return SceneSpec(
        name=name,
        iso_specs_text=str(iso_text),
        iso_colors=parse_setting_map(raw.get("iso_colors", settings.iso_colors_text), str),
        iso_opacities=parse_setting_map(raw.get("iso_opacities", settings.iso_opacities_text), float),
        compositions=parse_compositions(raw.get("compositions"), settings),
        view_names=csv_list(raw.get("views"), settings.view_names_text),
        resolutions=parse_resolutions(raw.get("resolutions", settings.resolution_presets_text), settings),
        roi_bounds=roi_bounds,
        camera_zoom=float(raw.get("camera_zoom", settings.camera_zoom)),
        show_bounds=boolean(raw.get("show_bounds", settings.show_bounds)),
        use_scene_subdir=boolean(raw.get("use_scene_subdir", settings.scene_subdirs)),
        surface_smooth_method=smooth_method,
        surface_smooth_iterations=int(raw.get("surface_smooth_iterations", settings.surface_smooth_iterations)),
        surface_smooth_relaxation=float(raw.get("surface_smooth_relaxation", settings.surface_smooth_relaxation)),
        surface_taubin_pass_band=float(raw.get("surface_taubin_pass_band", settings.surface_taubin_pass_band)),
        surface_smooth_edge_angle=float(raw.get("surface_smooth_edge_angle", settings.surface_smooth_edge_angle)),
        surface_smooth_feature_angle=float(
            raw.get("surface_smooth_feature_angle", settings.surface_smooth_feature_angle)
        ),
        surface_smooth_boundary=boolean(raw.get("surface_smooth_boundary", settings.surface_smooth_boundary)),
        surface_smooth_feature=boolean(raw.get("surface_smooth_feature", settings.surface_smooth_feature)),
    )


def style_map_candidates(field: str, value: float) -> tuple[str, ...]:
    sign = "0" if abs(value) < 1e-14 else ("+" if value > 0 else "-")
    label = value_label(value)
    field = canonical_field_name(field)
    names = (field, *FIELD_STYLE_ALIASES.get(field, ()))
    candidates: list[str] = []
    for name in names:
        candidates.extend(
            (
                f"{name}:{value:g}",
                f"{name}:{label}",
                f"{name}{sign}",
                name,
            )
        )
    candidates.extend(("*", "all"))
    return tuple(candidates)


def lookup_style_setting(mapping: dict, field: str, value: float):
    for key in style_map_candidates(field, value):
        if key in mapping:
            return mapping[key]
    return None


def auto_iso_color(settings: Settings, field: str, value: float, color_map: dict[str, str] | None = None) -> str:
    mapped_color = lookup_style_setting(color_map or {}, field, value)
    if mapped_color is not None:
        return str(mapped_color)
    if settings.iso_color_override != "auto":
        return settings.iso_color_override

    colors = {
        ("u", -1): "#1F77B4",
        ("u", 1): "#FF7F0E",
        ("u", 0): "#5B8FF9",
        ("v", -1): "#D62728",
        ("v", 1): "#2CA02C",
        ("w", -1): "#7B61FF",
        ("w", 1): "#17BECF",
        ("p", -1): "#8C564B",
        ("p", 1): "#E377C2",
        ("speed", 1): "#17BECF",
    }
    sign = 0 if abs(value) < 1e-14 else (1 if value > 0 else -1)
    return colors.get((field, sign), colors.get((field, 1), "#5B8FF9"))


def iso_opacity(settings: Settings, field: str, value: float, opacity_map: dict[str, float] | None = None) -> float:
    mapped_opacity = lookup_style_setting(opacity_map or {}, field, value)
    if mapped_opacity is not None:
        return float(mapped_opacity)
    return settings.iso_opacity


def parse_iso_specs(
    text: str,
    available_fields: tuple[str, ...],
    color_map: dict[str, str] | None = None,
    opacity_map: dict[str, float] | None = None,
    allow_empty: bool = False,
    *,
    settings: Settings | None = None,
    aliases: dict | None = None,
) -> tuple[IsoSpec, ...]:
    settings = settings or Settings()
    specs: list[IsoSpec] = []
    chunks = [part.strip() for part in text.replace(";", "\n").splitlines() if part.strip()]
    for chunk in chunks:
        if "=" not in chunk:
            raise ValueError(
                "NEK_ISO_SPECS entries must look like field=value[,value], for example: all=0 or u=0;w=+-0.01;v=+-0.02"
            )
        field_text, values_text = chunk.split("=", 1)
        fields = expand_field_names(field_text.strip(), available_fields)
        if not fields:
            raise ValueError(f"No renderable fields for {field_text!r}")
        for raw_value in values_text.split(","):
            token = raw_value.strip().replace("−", "-")
            if token.startswith("+-"):
                values = [-abs(float(token[2:])), abs(float(token[2:]))]
            elif token.startswith("±"):
                values = [-abs(float(token[1:])), abs(float(token[1:]))]
            else:
                values = [float(token)]

            for field_name in fields:
                resolved_field, missing_reason = resolve_field_name(field_name, available_fields, aliases or {})
                if resolved_field is None:
                    raise ValueError(f"Unavailable field {field_name!r}: {missing_reason}")
                for value in values:
                    if not math.isfinite(value):
                        raise ValueError("Isovalues must be finite")
                    specs.append(
                        IsoSpec(
                            field=resolved_field,
                            requested_field=field_name,
                            value=value,
                            label=f"{resolved_field}_{value_label(value)}",
                            color=auto_iso_color(settings, resolved_field, value, color_map),
                            opacity=iso_opacity(settings, resolved_field, value, opacity_map),
                        )
                    )
    if not specs and not allow_empty:
        raise ValueError("No renderable isosurfaces requested")
    return tuple(specs)


def group_iso_specs(specs: tuple[IsoSpec, ...]):
    grouped = defaultdict(list)
    for spec in specs:
        grouped[spec.field].append(spec)
    return grouped


def unique_iso_specs(spec_groups: Iterable[tuple[IsoSpec, ...]]) -> tuple[IsoSpec, ...]:
    unique: dict[tuple[str, float], IsoSpec] = {}
    for specs in spec_groups:
        for spec in specs:
            unique.setdefault((spec.field, spec.value), spec)
    return tuple(unique.values())


def iso_summary(specs: tuple[IsoSpec, ...]) -> str:
    grouped = defaultdict(list)
    for spec in specs:
        grouped[spec.field].append(spec.value)
    parts = []
    for field_name in sorted(grouped):
        values = ",".join(f"{value:g}" for value in sorted(grouped[field_name]))
        parts.append(f"{field_name}={values}")
    return "; ".join(parts)


def load_scenes(
    config: dict, settings: Settings, field_name: str | None = None, iso: float | None = None
) -> tuple[SceneSpec, ...]:
    raw = config.get("scenes")
    if "scenes" in config:
        mixed = {
            "field",
            "iso",
            "iso_specs",
            "resolution",
            "resolutions",
            "views",
            "compositions",
            "roi",
        } & config.keys()
        if mixed:
            raise ValueError(f"Move {', '.join(sorted(mixed))} into individual scenes")
    else:
        raw = [{**config, "name": config.get("name", "default")}]
        if not config and os.getenv("NEK_COMPOSITIONS"):
            raw[0]["compositions"] = os.environ["NEK_COMPOSITIONS"]
    if not isinstance(raw, list) or not raw or not all(isinstance(scene, dict) for scene in raw):
        raise ValueError("Expected a nonempty array of scenes")
    scenes: list[SceneSpec] = []
    for item in raw:
        item = dict(item)
        if "resolution" in item and "resolutions" in item:
            raise ValueError("Use either resolution or resolutions")
        if "iso_specs" in item and ("field" in item or "iso" in item):
            raise ValueError("Use either iso_specs or field and iso")
        if "resolution" in item:
            item["resolutions"] = item.pop("resolution")
        if field_name is not None or iso is not None or "field" in item or "iso" in item:
            name = field_name or item.get("field")
            value = iso if iso is not None else item.get("iso")
            if not name or value is None:
                raise ValueError("Provide both field and iso")
            item["iso_specs"] = [f"{name}={float(value)}"]
        scene = scene_from_dict(item, settings)
        if scene.surface_smooth_iterations < 0 or any(not 0 <= v <= 1 for v in scene.iso_opacities.values()):
            raise ValueError("Expected nonnegative smoothing iterations and opacities between zero and one")
        if not math.isfinite(scene.camera_zoom) or scene.camera_zoom <= 0:
            raise ValueError(f"Scene {scene.name} needs a finite positive zoom")
        if any(s.name == scene.name for s in scenes):
            raise ValueError(f"Duplicate scene name {scene.name}")
        scenes.append(scene)
    return tuple(scenes)
