"""Plan a whole batch from its headers, then render one snapshot at a time."""

from __future__ import annotations

import json
import os
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .camera import camera_record, register_camera_views
from .config import (
    BUILTIN_VIEWS,
    IsoSpec,
    RenderCase,
    RenderResolution,
    SceneSpec,
    Settings,
    boolean,
    clean_label,
    group_iso_specs,
    iso_summary,
    load_scenes,
    parse_iso_specs,
    unique_iso_specs,
)
from .fields import VORTEX_FIELDS, available_field_names, check_aliases, field_names, renderable_field_names
from .gradients import GradientCache, average_velocity_gradients
from .nek import read_header, read_snapshot
from .outputs import RenderRun
from .surfaces import elem_intersects_roi, extract_isosurfaces_for_field
from .views import RunLogger, make_body_mesh, output_dir_for_resolution, output_name_for_resolution, render_view


@dataclass(frozen=True)
class Frame:
    label: str
    layers: tuple[IsoSpec, ...]
    views: tuple[str, ...]
    resolutions: tuple[RenderResolution, ...]
    composition: bool = False


@dataclass(frozen=True)
class Scene:
    spec: SceneSpec
    frames: list[Frame]
    contours: tuple[IsoSpec, ...]


def _resolve(scene: SceneSpec, names: tuple[str, ...], settings: Settings, aliases: dict) -> Scene:
    def parse(text: str, allow_empty: bool = False):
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
                True,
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
        body = next((name for name in ("cube", "sphere") if name in str(path).lower()), "none")
    return RenderCase(path, Path(clean_label(label)), clean_label(path.name.replace(".", "_")), body)


def _destinations(
    case: RenderCase, scenes: list[Scene], views: dict, settings: Settings, owners: dict[Path, str]
) -> Path:
    def reserve(path: Path, source: str):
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
                    directory = output_dir_for_resolution(case, scene.spec, res)
                    filename = output_name_for_resolution(
                        case, scene.spec, frame.label, view, res, frame.resolutions, settings.extension
                    )
                    reserve(
                        directory / filename,
                        f"{case.field_path.name} {scene.spec.name} {frame.label} {[(s.field, s.value) for s in frame.layers]}",
                    )
    return manifest


def _average(field, scenes: list[Scene], settings: Settings, cache: GradientCache, logger: RunLogger):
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


def _resolution_record(resolution: RenderResolution) -> dict:
    return dict(
        label=resolution.label,
        width=resolution.width,
        height=resolution.height,
        scale=resolution.scale,
        output_width=resolution.width * resolution.scale,
        output_height=resolution.height * resolution.scale,
        uses_resolution_subdir=resolution.use_subdir,
    )


def _scene_record(scene: Scene) -> dict:
    spec = scene.spec
    record: dict = dict(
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
            method=spec.surface_smooth_method,
            iterations=spec.surface_smooth_iterations,
            relaxation=spec.surface_smooth_relaxation,
            taubin_pass_band=spec.surface_taubin_pass_band,
            edge_angle=spec.surface_smooth_edge_angle,
            feature_angle=spec.surface_smooth_feature_angle,
            boundary_smoothing=spec.surface_smooth_boundary,
            feature_smoothing=spec.surface_smooth_feature,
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
            iso_specs_text=c.iso_specs_text,
        )
        for f, c in zip((f for f in scene.frames if f.composition), spec.compositions, strict=True)
    ]
    return record


def _render_case(
    case: RenderCase,
    root: Path,
    manifest: Path,
    scenes: list[Scene],
    settings: Settings,
    views: dict,
    config: Path | None,
):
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
        options = quality.pop("gradient_options")
        quality.update(
            gradient_average=bool(options),
            gradient_average_stats=stats,
            default_iso_opacity=settings.iso_opacity,
            default_surface_smooth_method=settings.surface_smooth_method,
        )
        for key in ("tolerance", "weight", "margin"):
            quality["gradient_average_" + key] = options[key] if options else None
        body = make_body_mesh(case.object_name, settings)
        images: list[dict] = []
        contours: list[dict] = []
        skipped: list[dict] = []
        expected = 0
        for scene in scenes:
            surfaces = {}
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
                    images.extend(
                        render_view(
                            settings,
                            logger,
                            root,
                            layers,
                            body,
                            case,
                            scene.spec,
                            frame.label,
                            iso_summary(frame.layers),
                            view,
                            views[view],
                            frame.resolutions,
                            float(field.time),
                            int(field.istep),
                            image_kind="composition" if frame.composition else "single_iso",
                            composition_name=frame.label if frame.composition else None,
                        )
                    )
        if not images:
            raise ValueError(f"No frames rendered for {source.name}")
        data = dict(
            source_file=str(source),
            source_file_size_bytes=stat.st_size,
            source_file_mtime=stat.st_mtime,
            case_output_dir=str(case.output_dir),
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
            image_format=settings.extension,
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
        (root / manifest).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
    from_env = os.getenv("NEK_RENDER_CONFIG")
    if config is None and from_env:
        config = Path(from_env)
    snapshots = [path.absolute() for path in snapshots]
    with RenderRun(out, snapshots) as run:
        run.clean = boolean(os.getenv("NEK_CLEAN_SNAPSHOT_OUTPUT", "true"))
        data = json.loads(config.read_text(encoding="utf-8")) if config else {}
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if not isinstance(data.get("settings", {}), dict) or not isinstance(data.get("field_aliases", {}), dict):
            raise ValueError("settings and field_aliases must be JSON objects")
        overrides = dict(data.get("settings", {}))
        for key in ["gradient_averaging", "gradient_tolerance", "gradient_margin", "skip_missing_iso"]:
            if key in data:
                overrides[key] = data[key]
        if body or "body" in data:
            overrides["body_object"] = body or data["body"]
        settings = Settings.from_env(overrides)
        aliases = data.get("field_aliases", {})
        views = {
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
                    check_aliases(source, aliases)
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
            with run.snapshot(case.field_path, manifest) as stage:
                _render_case(case, stage, manifest, resolved, settings, views, config)
    return 0
