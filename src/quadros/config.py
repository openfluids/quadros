"""Resolve environment defaults and JSON scenes once per render call."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar, overload

from .camera import ViewSpec
from .fields import canonical_field_name, expand_field_names, resolve_field_name
from .settings import GRADIENT_KEYS, Smoothing, default_compositions
from .settings import Settings as Settings
from .validation import boolean, check_keys, finite_number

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

BUILTIN_VIEWS: dict[str, ViewSpec] = {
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
class Frame:
    label: str
    layers: tuple[IsoSpec, ...]
    views: tuple[str, ...]
    resolutions: tuple[RenderResolution, ...]
    composition: CompositionSpec | None = None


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
    smoothing: Smoothing


@dataclass(frozen=True)
class RenderCase:
    field_path: Path
    output_dir: Path
    file_label: str
    object_name: str


def clean_label(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("Labels must be strings")
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    if label in {"", ".", ".."}:
        raise ValueError(f"Invalid label {text!r}")
    return label


def value_label(value: float) -> str:
    if value == 0:
        return "0"
    prefix = "p" if value > 0 else "m"
    # repr preserves the exact float, including tiny values and the exponent sign.
    body = repr(abs(value)).removesuffix(".0").replace(".", "p").replace("+", "p").replace("-", "m")
    return f"{prefix}{body}"


def parse_roi(
    settings: Settings, text: object, upstream_d: float, downstream_d: float, radius_d: float
) -> tuple[float, float, float, float, float, float] | None:
    text = str(text).strip().lower()
    if text in {"none", "full", "all", "0", "false"}:
        return None

    cx, cy, cz = settings.body_center
    if text == "auto" and settings.body_object == "none":
        return None
    if text == "auto":
        if not all(math.isfinite(x) and x > 0 for x in (upstream_d, downstream_d, radius_d)):
            raise ValueError("Automatic ROI distances must be finite and positive")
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


def parse_resolutions(text: object, settings: Settings) -> tuple[RenderResolution, ...]:
    presets = {**RESOLUTION_PRESETS, "custom": (settings.image.window_width, settings.image.window_height)}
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
        if settings.image.resolution_scale != 1:
            label = f"{label}_x{settings.image.resolution_scale}"
        use_subdir = (
            width * settings.image.resolution_scale >= settings.image.high_res_subdir_min_width
            or height * settings.image.resolution_scale >= settings.image.high_res_subdir_min_height
        )
        resolutions.append(RenderResolution(label, width, height, settings.image.resolution_scale, use_subdir))

    return tuple(resolutions)


def group_resolutions_by_aspect(
    resolution_set: tuple[RenderResolution, ...],
) -> tuple[tuple[RenderResolution, ...], ...]:
    groups: defaultdict[float, list[RenderResolution]] = defaultdict(list)
    for resolution in resolution_set:
        width = resolution.width * resolution.scale
        height = resolution.height * resolution.scale
        groups[round(width / height, 6)].append(resolution)
    return tuple(tuple(group) for group in groups.values())


def csv_list(value: object, default: str) -> tuple[str, ...]:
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


def parse_compositions(raw: object, settings: Settings) -> tuple[CompositionSpec, ...]:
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

        check_keys(item, COMPOSITION_KEYS, f"compositions[{index - 1}]")
        if "resolution" in item and "resolutions" in item:
            raise ValueError("Use either resolution or resolutions")
        sizes = item.get("resolution", item.get("resolutions"))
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
                resolutions=parse_resolutions(sizes, settings) if sizes is not None else None,
            )
        )

    return tuple(compositions)


def scene_from_dict(raw: Mapping[str, object], settings: Settings) -> SceneSpec:
    name = clean_label(raw.get("name", "scene"))
    iso_text = raw.get("iso_specs", settings.iso_specs_text)
    if isinstance(iso_text, (list, tuple)):
        iso_text = ";".join(str(item) for item in iso_text)
    roi_bounds = parse_roi(
        settings,
        raw.get("roi", settings.roi_text),
        finite_number(raw.get("roi_upstream_d", settings.roi_upstream_d)),
        finite_number(raw.get("roi_downstream_d", settings.roi_downstream_d)),
        finite_number(raw.get("roi_radius_d", settings.roi_radius_d)),
    )

    return SceneSpec(
        name=name,
        iso_specs_text=str(iso_text),
        iso_colors=parse_setting_map(raw.get("iso_colors", settings.appearance.iso_colors_text), str),
        iso_opacities=parse_setting_map(raw.get("iso_opacities", settings.appearance.iso_opacities_text), float),
        compositions=parse_compositions(raw.get("compositions"), settings),
        view_names=csv_list(raw.get("views"), settings.view_names_text),
        resolutions=parse_resolutions(raw.get("resolutions", settings.image.resolution_presets_text), settings),
        roi_bounds=roi_bounds,
        camera_zoom=finite_number(raw.get("camera_zoom", settings.camera_zoom)),
        show_bounds=boolean(raw.get("show_bounds", settings.show_bounds)),
        use_scene_subdir=boolean(raw.get("use_scene_subdir", settings.scene_subdirs)),
        smoothing=settings.smoothing.for_scene(raw),
    )


def style_map_candidates(field: str, value: float) -> tuple[str, ...]:
    sign = "0" if value == 0 else ("+" if value > 0 else "-")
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


def lookup_style_setting(mapping: Mapping[str, _Setting], field: str, value: float) -> _Setting | None:
    for key in style_map_candidates(field, value):
        if key in mapping:
            return mapping[key]
    return None


def auto_iso_color(settings: Settings, field: str, value: float, color_map: dict[str, str] | None = None) -> str:
    mapped_color = lookup_style_setting(color_map or {}, field, value)
    if mapped_color is not None:
        return str(mapped_color)
    if settings.appearance.iso_color_override != "auto":
        return settings.appearance.iso_color_override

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
    sign = 0 if value == 0 else (1 if value > 0 else -1)
    return colors.get((field, sign), colors.get((field, 1), "#5B8FF9"))


def iso_opacity(settings: Settings, field: str, value: float, opacity_map: dict[str, float] | None = None) -> float:
    mapped_opacity = lookup_style_setting(opacity_map or {}, field, value)
    if mapped_opacity is not None:
        return float(mapped_opacity)
    return settings.appearance.iso_opacity


def parse_iso_specs(
    text: str,
    available_fields: tuple[str, ...],
    color_map: dict[str, str] | None = None,
    opacity_map: dict[str, float] | None = None,
    allow_empty: bool = False,
    *,
    settings: Settings | None = None,
    aliases: Mapping[str, str] | None = None,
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


def group_iso_specs(specs: tuple[IsoSpec, ...]) -> dict[str, list[IsoSpec]]:
    grouped: defaultdict[str, list[IsoSpec]] = defaultdict(list)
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


GLOBAL_KEYS = {
    # Metadata emitted by the 0.1.4 ParaView configuration exporter.
    "_generated_from",
    "_note",
    "scenes",
    "body",
    "camera_file",
    "cameras",
    "camera_views",
    "field_aliases",
    "settings",
    "skip_missing_iso",
    *GRADIENT_KEYS,
}
COMPOSITION_KEYS = {"name", "iso_specs", "views", "resolution", "resolutions"}
SCENE_KEYS = COMPOSITION_KEYS | {
    "field",
    "iso",
    "compositions",
    "roi",
    "roi_upstream_d",
    "roi_downstream_d",
    "roi_radius_d",
    "camera_zoom",
    "show_bounds",
    "use_scene_subdir",
    "iso_colors",
    "iso_opacities",
    *(item.name for item in fields(Smoothing)),
}


def load_scenes(
    config: Mapping[str, object], settings: Settings, field_name: str | None = None, iso: float | None = None
) -> tuple[SceneSpec, ...]:
    check_keys(config, GLOBAL_KEYS | SCENE_KEYS, "config")
    raw = config.get("scenes")
    if "scenes" in config:
        mixed = SCENE_KEYS & config.keys()
        if mixed:
            raise ValueError(f"Move {', '.join(sorted(mixed))} into individual scenes")
    else:
        raw = [{**config, "name": config.get("name", "default")}]
        if not config and (compositions := default_compositions()):
            raw[0]["compositions"] = compositions
    if not isinstance(raw, list) or not raw or not all(isinstance(scene, dict) for scene in raw):
        raise ValueError("Expected a nonempty array of scenes")
    scenes: list[SceneSpec] = []
    for index, item in enumerate(raw):
        if "scenes" in config:
            check_keys(item, SCENE_KEYS, f"scenes[{index}]")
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
        if any(not 0 <= v <= 1 for v in scene.iso_opacities.values()):
            raise ValueError("Expected opacities between zero and one")
        if not math.isfinite(scene.camera_zoom) or scene.camera_zoom <= 0:
            raise ValueError(f"Scene {scene.name} needs a finite positive zoom")
        if any(s.name == scene.name for s in scenes):
            raise ValueError(f"Duplicate scene name {scene.name}")
        scenes.append(scene)
    return tuple(scenes)
