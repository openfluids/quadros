"""Render one camera per aspect ratio, then downsample smaller outputs."""

from __future__ import annotations

import json
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import pyvista as pv
from PIL import Image

from .camera import set_view
from .config import IsoSpec, RenderCase, RenderResolution, SceneSpec, Settings, clean_label, group_resolutions_by_aspect


class RunLogger:
    def __init__(self, log_path: Path, events_path: Path):
        self.log_path = log_path
        self.events_path = events_path
        self.log_handle = log_path.open("w", encoding="utf-8")
        self.events_handle = events_path.open("w", encoding="utf-8")
        self.run_start = time.perf_counter()
        self.timings: list[dict] = []

    def close(self) -> None:
        self.log_handle.close()
        self.events_handle.close()

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def event(self, event_type: str, **metadata) -> None:
        record = {
            "ts": self._timestamp(),
            "elapsed_s": round(time.perf_counter() - self.run_start, 6),
            "event": event_type,
            **metadata,
        }
        self.events_handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.events_handle.flush()

    def info(self, message: str, **metadata) -> None:
        line = f"{self._timestamp()} [INFO] {message}"
        self.log_handle.write(line + "\n")
        self.log_handle.flush()
        self.event("log", level="info", message=message, **metadata)

    @contextmanager
    def timed(self, label: str, **metadata):
        start = time.perf_counter()
        self.event("timer_start", label=label, **metadata)
        try:
            yield
        finally:
            seconds = time.perf_counter() - start
            record = {"label": label, "seconds": seconds, **metadata}
            self.timings.append(record)
            self.info(f"{label}: {seconds:.3f} s", **metadata)
            self.event("timer_done", label=label, seconds=seconds, **metadata)


def make_body_mesh(object_name: str, settings: Settings):
    cx, cy, cz = settings.body_center
    radius = settings.body_diameter / 2.0
    if object_name == "cube":
        return pv.Cube(
            bounds=(cx - radius, cx + radius, cy - radius, cy + radius, cz - radius, cz + radius)
        ).triangulate()
    if object_name == "sphere":
        return pv.Sphere(radius=radius, center=settings.body_center, theta_resolution=96, phi_resolution=48)
    return None


def save_image(settings: Settings, image: Image.Image, output: Path) -> None:
    save_kwargs = {}
    if settings.image_format in {"jpeg", "webp"}:
        save_kwargs["quality"] = settings.image_quality
        save_kwargs["optimize"] = True
    elif settings.image_format == "png":
        save_kwargs["compress_level"] = settings.png_compress_level
    image.save(output, format=settings.image_format.upper(), **save_kwargs)


def image_for_resolution(source_image: Image.Image, resolution: RenderResolution) -> Image.Image:
    target_size = (resolution.width * resolution.scale, resolution.height * resolution.scale)
    if source_image.size == target_size:
        return source_image
    return source_image.resize(target_size, Image.Resampling.LANCZOS)


def output_dir_for_resolution(case: RenderCase, scene: SceneSpec, resolution: RenderResolution) -> Path:
    base_dir = case.output_dir / scene.name if scene.use_scene_subdir else case.output_dir
    if resolution.use_subdir:
        return base_dir / resolution.label
    return base_dir


def output_name_for_resolution(
    case: RenderCase,
    scene: SceneSpec,
    image_label: str,
    view_label: str,
    resolution: RenderResolution,
    resolution_set: tuple[RenderResolution, ...],
    extension: str,
) -> str:
    stem_parts = [case.file_label]
    if scene.name != "default" and not scene.use_scene_subdir:
        stem_parts.append(scene.name)
    stem_parts.extend([clean_label(image_label), view_label])

    low_resolution_count = sum(not item.use_subdir for item in resolution_set)
    if not resolution.use_subdir and low_resolution_count > 1:
        stem_parts.append(resolution.label)

    return f"{'_'.join(stem_parts)}.{extension}"


class _SurfaceMaterial(TypedDict, total=False):
    pbr: bool
    metallic: float
    roughness: float


def render_view(
    settings: Settings,
    logger: RunLogger,
    root: Path,
    layers: tuple[tuple[IsoSpec, pv.PolyData], ...],
    body,
    case: RenderCase,
    scene: SceneSpec,
    image_label: str,
    title_label: str,
    view_label: str,
    view_spec,
    resolution_set: tuple[RenderResolution, ...],
    snapshot_time: float,
    snapshot_istep: int,
    image_kind: str = "single_iso",
    composition_name: str | None = None,
) -> list[dict]:
    extension = settings.extension
    image_records = []
    primary_spec = layers[0][0]
    layer_records = [
        {
            "field": spec.field,
            "requested_field": spec.requested_field,
            "value": spec.value,
            "label": spec.label,
            "color": spec.color,
            "opacity": spec.opacity,
            "points": int(surface.n_points),
            "cells": int(surface.n_cells),
        }
        for spec, surface in layers
    ]

    for aspect_group in group_resolutions_by_aspect(resolution_set):
        render_resolution = max(
            aspect_group,
            key=lambda item: item.width * item.scale * item.height * item.scale,
        )
        with logger.timed(
            "render_view",
            scene=scene.name,
            image=image_label,
            view=view_label,
            render_resolution=render_resolution.label,
            layers=len(layers),
            image_kind=image_kind,
        ):
            with closing(
                pv.Plotter(
                    off_screen=True,
                    border=False,
                    window_size=[render_resolution.width, render_resolution.height],
                )
            ) as plotter:
                plotter.set_background(settings.background)
                if settings.anti_aliasing == "msaa":
                    plotter.enable_anti_aliasing("msaa", multi_samples=settings.anti_aliasing_samples)
                elif settings.anti_aliasing == "ssaa":
                    plotter.enable_anti_aliasing("ssaa")
                elif settings.anti_aliasing == "fxaa":
                    plotter.enable_anti_aliasing("fxaa")
                elif settings.anti_aliasing not in {"", "0", "false", "none"}:
                    raise ValueError(f"Unsupported PYVISTA_ANTI_ALIASING mode {settings.anti_aliasing!r}")
                if settings.depth_peeling:
                    if plotter.enable_depth_peeling(number_of_peels=settings.depth_peels, occlusion_ratio=0.0) is False:
                        raise RuntimeError("Depth peeling unavailable on this renderer")
                if settings.ssao:
                    plotter.enable_ssao()
                if settings.environment_texture:
                    plotter.set_environment_texture(pv.read_texture(settings.environment_texture))
                if settings.light_rig:
                    plotter.remove_all_lights()
                    for position, intensity in [
                        ((0.4, 0.5, 1.0), settings.light_key),
                        ((-0.6, 0.2, 0.6), settings.light_fill),
                        ((0, 0.3, -1), settings.light_rim),
                    ]:
                        plotter.add_light(pv.Light(position=position, light_type="camera light", intensity=intensity))
                iso_pbr_kwargs: _SurfaceMaterial = (
                    dict(pbr=True, metallic=settings.iso_metallic, roughness=settings.iso_roughness)
                    if settings.iso_pbr
                    else {}
                )
                for spec, surface in layers:
                    plotter.add_mesh(
                        surface,
                        color=spec.color,
                        opacity=spec.opacity,
                        smooth_shading=settings.iso_smooth_shading,
                        split_sharp_edges=settings.iso_split_sharp_edges,
                        lighting=settings.iso_lighting,
                        ambient=settings.iso_ambient,
                        diffuse=settings.iso_diffuse,
                        specular=settings.iso_specular,
                        specular_power=settings.iso_specular_power,
                        **iso_pbr_kwargs,
                    )
                if body is not None:
                    plotter.add_mesh(
                        body,
                        color=settings.body_color,
                        show_edges=False,
                        edge_color="white",
                        line_width=0.9,
                        smooth_shading=(case.object_name == "sphere"),
                        lighting=settings.body_lighting,
                        ambient=settings.body_ambient,
                        diffuse=settings.body_diffuse,
                        specular=settings.body_specular,
                        specular_power=settings.body_specular_power,
                    )
                if settings.centerline:
                    _cx0, _cx1 = (float(v) for v in settings.centerline.split(","))
                    plotter.add_mesh(
                        pv.Line((_cx0, 0.0, 0.0), (_cx1, 0.0, 0.0)),
                        color=settings.centerline_color,
                        line_width=settings.centerline_width,
                        lighting=False,
                    )
                if settings.annotation:
                    plotter.add_text(
                        (
                            f"{case.field_path.name}: t={snapshot_time:.6g}, step={snapshot_istep}\n"
                            f"{scene.name}: {title_label}, {view_label}"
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
                set_view(plotter, view_spec, scene.camera_zoom, settings.body_diameter)
                image_array = plotter.screenshot(return_img=True, scale=render_resolution.scale)
            if image_array is None:
                raise RuntimeError("PyVista returned no image for the requested view.")
            source_image = Image.fromarray(image_array).convert("RGB")

        for resolution in aspect_group:
            output_dir = output_dir_for_resolution(case, scene, resolution)
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / output_name_for_resolution(
                case,
                scene,
                image_label,
                view_label,
                resolution,
                resolution_set,
                extension,
            )
            with logger.timed(
                "save_image",
                scene=scene.name,
                image=image_label,
                view=view_label,
                resolution=resolution.label,
                layers=len(layers),
                image_kind=image_kind,
            ):
                save_image(settings, image_for_resolution(source_image, resolution), output)
            if not output.exists() or output.stat().st_size == 0:
                raise RuntimeError(f"failed to write {output}")
            record = {
                "path": str(output),
                "path_relative_to_output_root": str(output.relative_to(root)),
                "bytes": output.stat().st_size,
                "image_format": settings.extension,
                "resolution": resolution.label,
                "width": resolution.width * resolution.scale,
                "height": resolution.height * resolution.scale,
                "rendered_from_resolution": render_resolution.label,
                "view": view_label,
                "scene": scene.name,
                "image_kind": image_kind,
                "composition_name": composition_name,
                "time": snapshot_time,
                "istep": snapshot_istep,
                "field": primary_spec.field,
                "requested_field": primary_spec.requested_field,
                "value": primary_spec.value,
                "iso_label": image_label,
                "iso_color": primary_spec.color,
                "iso_opacity": primary_spec.opacity,
                "layers": layer_records,
            }
            image_records.append(record)
            logger.info(f"Wrote {output} ({output.stat().st_size} bytes)", **record)

    return image_records
