"""Contour Nek elements, then merge and smooth the extracted surfaces."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv
import vtk

from .fields import FieldElement, scalar_values
from .gradients import GradientCache, SnapshotArray, VelocityElement, checked_positions

if TYPE_CHECKING:
    from pymech.core import HexaData

    from .config import IsoSpec, SceneSpec
    from .settings import Settings


def structured_grid_from_elem(elem: FieldElement, scalars: SnapshotArray, field_name: str) -> pv.StructuredGrid:
    grid = pv.StructuredGrid(elem.pos[0], elem.pos[1], elem.pos[2])
    grid.point_data[field_name] = scalars.ravel(order="F")
    return grid


def append_polydata(pieces: Iterable[pv.PolyData]) -> pv.PolyData:
    append = vtk.vtkAppendPolyData()
    for piece in pieces:
        if piece.n_points > 0:
            append.AddInputData(piece)
    append.Update()
    merged: pv.PolyData = pv.wrap(append.GetOutput())
    return merged


def postprocess_surface(surface: pv.PolyData, scene: SceneSpec, settings: Settings) -> pv.PolyData:
    if settings.surface.surface_clean and surface.n_points > 0:
        surface = surface.clean(
            point_merging=True,
            tolerance=settings.surface.surface_clean_tolerance,
            absolute=True,
        )

    if scene.smoothing.surface_smooth_iterations > 0 and surface.n_points > 0:
        if scene.smoothing.surface_smooth_method == "taubin":
            surface = surface.smooth_taubin(
                n_iter=scene.smoothing.surface_smooth_iterations,
                pass_band=scene.smoothing.surface_taubin_pass_band,
                edge_angle=scene.smoothing.surface_smooth_edge_angle,
                feature_angle=scene.smoothing.surface_smooth_feature_angle,
                boundary_smoothing=scene.smoothing.surface_smooth_boundary,
                feature_smoothing=scene.smoothing.surface_smooth_feature,
            )
        elif scene.smoothing.surface_smooth_method == "laplacian":
            surface = surface.smooth(
                n_iter=scene.smoothing.surface_smooth_iterations,
                relaxation_factor=scene.smoothing.surface_smooth_relaxation,
                edge_angle=scene.smoothing.surface_smooth_edge_angle,
                feature_angle=scene.smoothing.surface_smooth_feature_angle,
                boundary_smoothing=scene.smoothing.surface_smooth_boundary,
                feature_smoothing=scene.smoothing.surface_smooth_feature,
            )

    if settings.surface.contour_compute_normals and surface.n_points > 0:
        surface = surface.compute_normals(
            point_normals=True,
            cell_normals=True,
            split_vertices=False,
            consistent_normals=True,
        )

    return surface


def elem_intersects_roi(elem: VelocityElement, bounds: tuple[float, ...] | None) -> bool:
    pos = checked_positions(elem)
    if bounds is None:
        return True

    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    exmin = float(np.min(pos[0]))
    exmax = float(np.max(pos[0]))
    eymin = float(np.min(pos[1]))
    eymax = float(np.max(pos[1]))
    ezmin = float(np.min(pos[2]))
    ezmax = float(np.max(pos[2]))
    return not (exmax < xmin or exmin > xmax or eymax < ymin or eymin > ymax or ezmax < zmin or ezmin > zmax)


def extract_isosurfaces_for_field(
    field: HexaData, specs: list[IsoSpec], scene: SceneSpec, settings: Settings, *, cache: GradientCache | None = None
) -> tuple[dict[IsoSpec, pv.PolyData], dict[IsoSpec, dict[str, object]]]:
    field_name = specs[0].field
    bounds = scene.roi_bounds
    pieces_by_spec: dict[IsoSpec, list[pv.PolyData]] = {spec: [] for spec in specs}
    candidates_by_spec = {spec: 0 for spec in specs}
    roi_elements = 0

    elem: FieldElement
    for elem in field.elem:
        if not elem_intersects_roi(elem, bounds):
            continue
        roi_elements += 1

        values = scalar_values(elem, field_name, cache)
        if not np.isfinite(values).all():
            raise ValueError(f"Field {field_name!r} contains non-finite values.")
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        active_specs = [spec for spec in specs if vmin <= spec.value <= vmax]
        if not active_specs:
            continue

        grid = structured_grid_from_elem(elem, values, field_name)
        for spec in active_specs:
            candidates_by_spec[spec] += 1
            piece = grid.contour(
                isosurfaces=[spec.value],
                scalars=field_name,
                compute_normals=settings.surface.contour_compute_normals,
                compute_gradients=settings.surface.contour_compute_gradients,
                compute_scalars=settings.surface.contour_compute_scalars,
                method=settings.surface.contour_method,
            )
            if piece.n_points > 0:
                pieces_by_spec[spec].append(piece)

    surfaces = {}
    stats: dict[IsoSpec, dict[str, object]] = {}
    for spec in specs:
        pieces = pieces_by_spec[spec]
        record: dict[str, object] = {
            "field": spec.field,
            "requested_field": spec.requested_field or spec.field,
            "value": spec.value,
            "label": spec.label,
            "candidates": candidates_by_spec[spec],
            "roi_elements": roi_elements,
        }
        stats[spec] = record
        if not pieces:
            message = f"No {spec.field}={spec.value:g} isosurface pieces found"
            if settings.skip_missing_iso:
                record.update(points=0, cells=0, skipped=True, skip_reason=message)
                continue
            raise RuntimeError(message)

        raw_surface = append_polydata(pieces)
        surface = postprocess_surface(raw_surface, scene, settings)
        surfaces[spec] = surface
        record.update(
            {
                "raw_points": int(raw_surface.n_points),
                "raw_cells": int(raw_surface.n_cells),
                "points": int(surface.n_points),
                "cells": int(surface.n_cells),
                "skipped": False,
                "bounds": list(surface.bounds),
                "contour_method": settings.surface.contour_method,
                "compute_normals": settings.surface.contour_compute_normals,
                "surface_clean": settings.surface.surface_clean,
                "surface_clean_tolerance": settings.surface.surface_clean_tolerance,
                **asdict(scene.smoothing),
            }
        )

    return surfaces, stats
