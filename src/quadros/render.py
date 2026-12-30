"""Plan a whole batch from its headers, then render one snapshot at a time."""

from __future__ import annotations

import re
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .camera import ViewSpec, camera_record, register_camera_views
from .config import (
    BUILTIN_VIEWS,
    Frame,
    IsoSpec,
    RenderCase,
    RenderResolution,
    SceneSpec,
    Settings,
    clean_label,
    group_iso_specs,
    load_scenes,
    parse_iso_specs,
    unique_iso_specs,
)
from .fields import VORTEX_FIELDS, available_field_names, check_aliases, field_names, renderable_field_names
from .gradients import GradientCache, average_velocity_gradients
from .nek import read_header, read_snapshot
from .outputs import RenderRun
from .settings import GRADIENT_KEYS, clean_snapshot_output, default_config
from .surfaces import elem_intersects_roi, extract_isosurfaces_for_field
from .validation import JsonObject, read_object
from .views import ImageRecord, RunLogger, Snapshot, make_body_mesh, output_path, render_view

if TYPE_CHECKING:
    import pyvista as pv
    from pymech.core import HexaData


@dataclass(frozen=True)
class Scene:
    spec: SceneSpec
    frames: list[Frame]
    contours: tuple[IsoSpec, ...]


def _resolve(scene: SceneSpec, names: tuple[str, ...], settings: Settings, aliases: dict[str, str]) -> Scene:
    def parse(text: str, allow_empty: bool = False) -> tuple[IsoSpec, ...]:
        return parse_iso_specs(
            text, names, scene.iso_colors, scene.iso_opacities, allow_empty, settings=settings, aliases=aliases
        )

    singles = parse(scene.iso_specs_text, bool(scene.compositions))
    frames = [Frame(s.label, (s,), scene.view_names, scene.resolutions) for s in singles]
    for comp in scene.compositions:
        frames.append(
            Frame(
                comp.name,
                parse(comp.iso_specs_text),
                comp.view_names or scene.view_names,
                comp.resolutions or scene.resolutions,
                comp,
            )
        )
    return Scene(scene, frames, unique_iso_specs(f.layers for f in frames))


def _case(path: Path, settings: Settings) -> RenderCase:
    label = settings.case_label_override
    if label == "auto":
        parent = path.parent.name
        series = path.parent.parent.name or "case"
        label = f"{series}_Re_{parent}" if parent.isdigit() else f"{series}_{parent}"
    body = settings.body_object
    if body == "auto":
        # Only the case directory and snapshot are meaningful. A numeric
        # Reynolds-number directory may sit between them.
        directory = path.parent.parent if path.parent.name.isdigit() else path.parent
        tokens = re.findall(r"(?<![a-z0-9])(cube|sphere)\d*(?![a-z0-9])", f"{directory.name}/{path.name}".lower())
        if len(set(tokens)) > 1:
            raise ValueError(f"Ambiguous geometry for {path.name}. Choose --body cube, sphere or none.")
        body = tokens[0] if tokens else "none"
    return RenderCase(path, Path(clean_label(label)), clean_label(path.name.replace(".", "_")), body)


def _destinations(
    case: RenderCase, scenes: list[Scene], views: dict[str, ViewSpec], settings: Settings, owners: dict[Path, str]
) -> Path:
    def reserve(path: Path, source: str) -> None:
        if path in owners:
            raise ValueError(f"Duplicate output {path} for {owners[path]} and {source}")
        owners[path] = source

    manifest = case.output_dir / f"{case.file_label}_render_manifest.json"
    reserve(manifest, str(case.field_path))
    for scene in scenes:
        for frame in scene.frames:
            if not frame.views:
                raise ValueError(f"Missing views for {frame.label}")
            for view in frame.views:
                if view not in views:
                    raise ValueError(f"Unknown view {view!r} in {scene.spec.name}")
                for res in frame.resolutions:
                    reserve(
                        output_path(case, scene.spec, frame, view, res, settings.image.extension),
                        f"{case.field_path.name} {scene.spec.name} {frame.label} {[(s.field, s.value) for s in frame.layers]}",
                    )
    return manifest


def _average(
    field: HexaData, scenes: list[Scene], settings: Settings, cache: GradientCache, logger: RunLogger
) -> dict[str, int] | None:
    options = settings.gradient_options
    boxes = [scene.spec.roi_bounds for scene in scenes if any(spec.field in VORTEX_FIELDS for spec in scene.contours)]
    if options is None or not boxes:
        return None
    bounds = None
    bounded = [box for box in boxes if box is not None]
    if len(bounded) == len(boxes):
        bounds = tuple(
            min(b[i] for b in bounded) - options.margin if i % 2 == 0 else max(b[i] for b in bounded) + options.margin
            for i in range(6)
        )
    with logger.timed("average_velocity_gradients"):
        return average_velocity_gradients(
            (e for e in field.elem if elem_intersects_roi(e, bounds)), options.tolerance, options.weight, cache=cache
        )


def _resolution_record(resolution: RenderResolution) -> JsonObject:
    return dict(
        label=resolution.label,
        width=resolution.width,
        height=resolution.height,
        scale=resolution.scale,
        output_width=resolution.width * resolution.scale,
        output_height=resolution.height * resolution.scale,
        uses_resolution_subdir=resolution.use_subdir,
    )


def _scene_record(scene: Scene) -> JsonObject:
    spec = scene.spec
    record: JsonObject = dict(
        name=spec.name,
        views=spec.view_names,
        roi_bounds=spec.roi_bounds,
        camera_zoom=spec.camera_zoom,
        show_bounds=spec.show_bounds,
        iso_specs_text=spec.iso_specs_text,
        iso_colors=spec.iso_colors,
        iso_opacities=spec.iso_opacities,
        resolutions=[_resolution_record(r) for r in spec.resolutions],
        surface_smoothing=dict(
            method=spec.smoothing.surface_smooth_method,
            iterations=spec.smoothing.surface_smooth_iterations,
            relaxation=spec.smoothing.surface_smooth_relaxation,
            taubin_pass_band=spec.smoothing.surface_taubin_pass_band,
            edge_angle=spec.smoothing.surface_smooth_edge_angle,
            feature_angle=spec.smoothing.surface_smooth_feature_angle,
            boundary_smoothing=spec.smoothing.surface_smooth_boundary,
            feature_smoothing=spec.smoothing.surface_smooth_feature,
        ),
    )
    record["iso_specs"] = [asdict(f.layers[0]) for f in scene.frames if not f.composition]
    record["extracted_iso_specs"] = [asdict(s) for s in scene.contours]
    record["compositions"] = [
        dict(
            name=f.label,
            views=f.views,
            iso_specs=[asdict(s) for s in f.layers],
            resolutions=[_resolution_record(r) for r in f.resolutions],
            iso_specs_text=f.composition.iso_specs_text,
        )
        for f in scene.frames
        if f.composition
    ]
    return record


def _render_case(
    case: RenderCase,
    root: Path,
    scenes: list[Scene],
    settings: Settings,
    views: dict[str, ViewSpec],
    config: Path | None,
) -> JsonObject:
    case = replace(case, output_dir=root / case.output_dir)
    case.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = case.output_dir / f"{case.file_label}_render.log"
    events = case.output_dir / f"{case.file_label}_render_events.jsonl"
    with closing(RunLogger(log_path, events)) as logger:
        source = case.field_path
        stat = source.stat()
        with logger.timed("read_nek", source_file=str(source)):
            field = read_snapshot(source)
        available = available_field_names(field)
        cache: GradientCache = {}
        stats = _average(field, scenes, settings, cache, logger)
        quality = asdict(settings)
        for group in ("image", "surface", "smoothing", "appearance"):
            quality.update(quality.pop(group))
        options = quality.pop("gradient_options")
        quality.update(
            gradient_average=bool(options),
            gradient_average_stats=stats,
            default_iso_opacity=settings.appearance.iso_opacity,
            default_surface_smooth_method=settings.smoothing.surface_smooth_method,
        )
        for key in ("tolerance", "weight", "margin"):
            quality["gradient_average_" + key] = options[key] if options else None
        snapshot = Snapshot(
            case,
            settings,
            logger,
            views,
            make_body_mesh(case.object_name, settings),
            float(field.time),
            int(field.istep),
        )
        images: list[ImageRecord] = []
        contours: list[JsonObject] = []
        skipped: list[dict[str, str]] = []
        expected = 0
        for scene in scenes:
            surfaces: dict[tuple[str, float], pv.PolyData] = {}
            for name, specs in group_iso_specs(scene.contours).items():
                with logger.timed("extract_field_isosurfaces", field=name, scene=scene.spec.name):
                    extracted, records = extract_isosurfaces_for_field(field, specs, scene.spec, settings, cache=cache)
                    surfaces.update({(s.field, s.value): surface for s, surface in extracted.items()})
                    contours.extend(dict(record, scene=scene.spec.name) for record in records.values())
            for frame in scene.frames:
                if any((s.field, s.value) not in surfaces for s in frame.layers):
                    skipped.append(dict(scene=scene.spec.name, label=frame.label, reason="Missing isosurface"))
                    continue
                layers = tuple((s, surfaces[s.field, s.value]) for s in frame.layers)
                expected += len(frame.views) * len(frame.resolutions)
                for view in frame.views:
                    images.extend(render_view(snapshot, scene.spec, frame, layers, view))
        if not images:
            raise ValueError(f"No frames rendered for {source.name}")
        return dict(
            source_file=str(source),
            source_file_size_bytes=stat.st_size,
            source_file_mtime=stat.st_mtime,
            file_label=case.file_label,
            object_name=case.object_name,
            body_diameter=settings.body_diameter,
            body_center=settings.body_center,
            nek_time=float(field.time),
            nek_istep=int(field.istep),
            nel=int(field.nel),
            lr1=list(field.lr1),
            vars=list(field.var),
            available_fields=available,
            renderable_fields=renderable_field_names(available),
            image_format=settings.image.extension,
            render_config=str(config) if config else None,
            camera_file=settings.camera_file or None,
            registered_camera_views={name: camera_record(view) for name, view in views.items() if view[0] == "camera"},
            render_quality=quality,
            log_path=str(log_path),
            events_path=str(events),
            scenes=[_scene_record(scene) for scene in scenes],
            isocontours=contours,
            images=images,
            skipped=skipped,
            expected_frames=expected,
            timings=logger.timings,
        )


def render_snapshots(
    snapshots: list[Path],
    config: Path | None,
    out: Path,
    *,
    check: bool = False,
    field: str | None = None,
    iso: float | None = None,
    body: str | None = None,
) -> int:
    config = config or default_config()
    snapshots = [path.absolute() for path in snapshots]
    with RenderRun(out, snapshots) as run:
        run.clean = clean_snapshot_output()
        data = read_object(config) if config else {}
        raw_settings = data.get("settings", {})
        aliases = data.get("field_aliases", {})
        if not isinstance(raw_settings, dict) or not isinstance(aliases, dict):
            raise ValueError("settings and field_aliases must be JSON objects")
        overrides = dict(raw_settings)
        for key in (*GRADIENT_KEYS, "skip_missing_iso"):
            if key in data:
                overrides[key] = data[key]
        if body or "body" in data:
            overrides["body_object"] = body or data["body"]
        simple = "scenes" not in data and (field is not None or "field" in data)
        settings = Settings.from_env(overrides, simple=simple)
        views: dict[str, ViewSpec] = {
            **BUILTIN_VIEWS,
            **register_camera_views(data, config.parent if config else None, settings.camera_file),
        }
        owners: dict[Path, str] = {}
        plans = []
        by_body: dict[str, tuple[SceneSpec, ...]] = {}
        by_fields: dict[tuple[str, tuple[str, ...]], list[Scene]] = {}
        for source in snapshots:
            with run.checking(source):
                names = field_names(read_header(source).nb_vars)
                if check:
                    check_aliases(source, aliases, names)
                case = _case(source, settings)
                kind = case.object_name
                if kind not in by_body:
                    by_body[kind] = load_scenes(data, replace(settings, body_object=kind), field, iso)
                if (kind, names) not in by_fields:
                    by_fields[kind, names] = [_resolve(scene, names, settings, aliases) for scene in by_body[kind]]
                resolved = by_fields[kind, names]
                manifest = _destinations(case, resolved, views, settings, owners)
                plans.append((case, manifest, resolved))
        del owners
        for case, manifest, resolved in plans:
            with run.snapshot(case.field_path, manifest) as (stage, record):
                record.update(_render_case(case, stage, resolved, settings, views, config))
    return 0
