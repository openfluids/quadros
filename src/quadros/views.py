"""Render one camera per aspect ratio, then downsample smaller outputs."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import pyvista as pv
from PIL import Image

from .camera import ViewSpec, set_view
from .config import (
    Frame,
    IsoSpec,
    RenderCase,
    RenderResolution,
    SceneSpec,
    Settings,
    clean_label,
    group_resolutions_by_aspect,
    iso_summary,
)

MetadataValue = str | float
ImageRecord = dict[str, str | float | None | list[dict[str, object]]]


class RunLogger:
    def __init__(self, log_path: Path, events_path: Path) -> None:
        self.log_handle = log_path.open("w", encoding="utf-8")
        self.events_handle = events_path.open("w", encoding="utf-8")
        self.run_start = time.perf_counter()
        self.timings: list[dict[str, MetadataValue]] = []

    def close(self) -> None:
        self.log_handle.close()
        self.events_handle.close()

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def event(self, event_type: str, **metadata: MetadataValue) -> None:
        record = {
            "ts": self._timestamp(),
            "elapsed_s": round(time.perf_counter() - self.run_start, 6),
            "event": event_type,
            **metadata,
        }
        self.events_handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.events_handle.flush()

    def info(self, message: str) -> None:
        line = f"{self._timestamp()} [INFO] {message}"
        self.log_handle.write(line + "\n")
        self.log_handle.flush()

    @contextmanager
    def timed(self, label: str, **metadata: MetadataValue) -> Iterator[None]:
        start = time.perf_counter()
        self.event("timer_start", label=label, **metadata)
        try:
            yield
        finally:
            seconds = time.perf_counter() - start
            record: dict[str, MetadataValue] = {"label": label, "seconds": seconds, **metadata}
            self.timings.append(record)
            self.info(f"{label}: {seconds:.3f} s")
            self.event("timer_done", **record)


def make_body_mesh(object_name: str, settings: Settings) -> pv.PolyData | None:
    cx, cy, cz = settings.body_center
    radius = settings.body_diameter / 2.0
    if object_name == "cube":
        cube: pv.PolyData = pv.Cube(
            bounds=(cx - radius, cx + radius, cy - radius, cy + radius, cz - radius, cz + radius)
        ).triangulate()
        return cube
    if object_name == "sphere":
        return pv.Sphere(radius=radius, center=settings.body_center, theta_resolution=96, phi_resolution=48)
    return None


def save_image(settings: Settings, image: Image.Image, output: Path) -> None:
    save_kwargs = {}
    if settings.image.image_format in {"jpeg", "webp"}:
        save_kwargs["quality"] = settings.image.image_quality
        save_kwargs["optimize"] = True
    elif settings.image.image_format == "png":
        save_kwargs["compress_level"] = settings.image.png_compress_level
    image.save(output, format=settings.image.image_format.upper(), **save_kwargs)


def image_for_resolution(source_image: Image.Image, resolution: RenderResolution) -> Image.Image:
    target_size = (resolution.width * resolution.scale, resolution.height * resolution.scale)
    if source_image.size == target_size:
        return source_image
    return source_image.resize(target_size, Image.Resampling.LANCZOS)


def output_path(
    case: RenderCase, scene: SceneSpec, frame: Frame, view_label: str, resolution: RenderResolution, extension: str
) -> Path:
    directory = case.output_dir / scene.name if scene.use_scene_subdir else case.output_dir
    if resolution.use_subdir:
        directory /= resolution.label
    stem_parts = [case.file_label]
    if scene.name != "default" and not scene.use_scene_subdir:
        stem_parts.append(scene.name)
    stem_parts.extend([clean_label(frame.label), view_label])

    low_resolution_count = sum(not item.use_subdir for item in frame.resolutions)
    if not resolution.use_subdir and low_resolution_count > 1:
        stem_parts.append(resolution.label)

    return directory / f"{'_'.join(stem_parts)}.{extension}"


class _SurfaceMaterial(TypedDict, total=False):
    pbr: bool
    metallic: float
    roughness: float


@dataclass(frozen=True)
class Snapshot:
    case: RenderCase
    settings: Settings
    logger: RunLogger
    views: dict[str, ViewSpec]
    body: pv.PolyData | None
    time: float
    istep: int


Layers = tuple[tuple[IsoSpec, pv.PolyData], ...]


def _draw(
    plotter: pv.Plotter, snapshot: Snapshot, scene: SceneSpec, frame: Frame, layers: Layers, view_label: str
) -> None:
    style = snapshot.settings.appearance
    case = snapshot.case
    body = snapshot.body
    plotter.set_background(style.background)
    if style.anti_aliasing == "msaa":
        plotter.enable_anti_aliasing("msaa", multi_samples=style.anti_aliasing_samples)
    elif style.anti_aliasing == "ssaa":
        plotter.enable_anti_aliasing("ssaa")
    elif style.anti_aliasing == "fxaa":
        plotter.enable_anti_aliasing("fxaa")
    if style.depth_peeling:
        if plotter.enable_depth_peeling(number_of_peels=style.depth_peels, occlusion_ratio=0.0) is False:
            raise RuntimeError("Depth peeling unavailable on this renderer")
    if style.ssao:
        plotter.enable_ssao()
    if style.environment_texture:
        plotter.set_environment_texture(pv.read_texture(style.environment_texture))
    if style.light_rig:
        plotter.remove_all_lights()
        for position, intensity in [
            ((0.4, 0.5, 1.0), style.light_key),
            ((-0.6, 0.2, 0.6), style.light_fill),
            ((0, 0.3, -1), style.light_rim),
        ]:
            plotter.add_light(pv.Light(position=position, light_type="camera light", intensity=intensity))
    iso_pbr_kwargs: _SurfaceMaterial = (
        dict(pbr=True, metallic=style.iso_metallic, roughness=style.iso_roughness) if style.iso_pbr else {}
    )
    for spec, surface in layers:
        plotter.add_mesh(
            surface,
            color=spec.color,
            opacity=spec.opacity,
            smooth_shading=style.iso_smooth_shading,
            split_sharp_edges=style.iso_split_sharp_edges,
            lighting=style.iso_lighting,
            ambient=style.iso_ambient,
            diffuse=style.iso_diffuse,
            specular=style.iso_specular,
            specular_power=style.iso_specular_power,
            **iso_pbr_kwargs,
        )
    if body is not None:
        plotter.add_mesh(
            body,
            color=style.body_color,
            show_edges=False,
            edge_color="white",
            line_width=0.9,
            smooth_shading=(case.object_name == "sphere"),
            lighting=style.body_lighting,
            ambient=style.body_ambient,
            diffuse=style.body_diffuse,
            specular=style.body_specular,
            specular_power=style.body_specular_power,
        )
    if style.centerline:
        _cx0, _cx1 = (float(v) for v in style.centerline.split(","))
        plotter.add_mesh(
            pv.Line((_cx0, 0.0, 0.0), (_cx1, 0.0, 0.0)),
            color=style.centerline_color,
            line_width=style.centerline_width,
            lighting=False,
        )
    if style.annotation:
        plotter.add_text(
            (
                f"{case.field_path.name}: t={snapshot.time:.6g}, step={snapshot.istep}\n"
                f"{scene.name}: {iso_summary(frame.layers)}, {view_label}"
            ),
            position="upper_left",
            font_size=12,
            color="black",
        )
    if scene.show_bounds:
        plotter.show_bounds(
            grid="front",
            location="outer",
            ticks="outside",
            xtitle="x",
            ytitle="y",
            ztitle="z",
            font_size=8,
        )
    set_view(plotter, snapshot.views[view_label], scene.camera_zoom, snapshot.settings.body_diameter)


def render_view(
    snapshot: Snapshot, scene: SceneSpec, frame: Frame, layers: Layers, view_label: str
) -> list[ImageRecord]:
    settings = snapshot.settings
    case = snapshot.case
    logger = snapshot.logger
    image_kind = "composition" if frame.composition else "single_iso"
    image_records = []
    primary_spec = frame.layers[0]
    layer_records: list[dict[str, object]] = [
        {**asdict(spec), "points": int(surface.n_points), "cells": int(surface.n_cells)} for spec, surface in layers
    ]
    context: dict[str, MetadataValue] = dict(
        scene=scene.name, image=frame.label, view=view_label, layers=len(layers), image_kind=image_kind
    )
    for aspect_group in group_resolutions_by_aspect(frame.resolutions):
        render_resolution = max(aspect_group, key=lambda item: item.width * item.height * item.scale**2)
        with logger.timed("render_view", render_resolution=render_resolution.label, **context):
            with closing(
                pv.Plotter(
                    off_screen=True,
                    border=False,
                    window_size=[render_resolution.width, render_resolution.height],
                )
            ) as plotter:
                _draw(plotter, snapshot, scene, frame, layers, view_label)
                image_array = plotter.screenshot(return_img=True, scale=render_resolution.scale)
            if image_array is None:
                raise RuntimeError("PyVista returned no image for the requested view.")
            source_image = Image.fromarray(image_array).convert("RGB")

        for resolution in aspect_group:
            output = output_path(case, scene, frame, view_label, resolution, settings.image.extension)
            output.parent.mkdir(parents=True, exist_ok=True)
            with logger.timed("save_image", resolution=resolution.label, **context):
                save_image(settings, image_for_resolution(source_image, resolution), output)
            size = output.stat().st_size
            if not size:
                raise RuntimeError(f"failed to write {output}")
            relative = str(output.relative_to(case.output_dir.parent))
            record: ImageRecord = {
                "path_relative_to_output_root": relative,
                "bytes": size,
                "image_format": settings.image.extension,
                "resolution": resolution.label,
                "width": resolution.width * resolution.scale,
                "height": resolution.height * resolution.scale,
                "rendered_from_resolution": render_resolution.label,
                "view": view_label,
                "scene": scene.name,
                "image_kind": image_kind,
                "composition_name": frame.label if frame.composition else None,
                "time": snapshot.time,
                "istep": snapshot.istep,
                "field": primary_spec.field,
                "requested_field": primary_spec.requested_field,
                "value": primary_spec.value,
                "iso_label": frame.label,
                "iso_color": primary_spec.color,
                "iso_opacity": primary_spec.opacity,
                "layers": layer_records,
            }
            image_records.append(record)
            logger.info(f"Wrote {relative} ({size} bytes)")

    return image_records
