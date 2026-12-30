"""Contour Nek elements, then merge and smooth the extracted surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv
import vtk

from .fields import scalar_values
from .gradients import GradientCache

if TYPE_CHECKING:
    from .config import IsoSpec, SceneSpec, Settings


def structured_grid_from_elem(elem, scalars, field_name: str):
    grid = pv.StructuredGrid(elem.pos[0], elem.pos[1], elem.pos[2])
    grid.point_data[field_name] = scalars.ravel(order="F")
    return grid


def append_polydata(pieces):
    append = vtk.vtkAppendPolyData()
    for piece in pieces:
        if piece.n_points > 0:
            append.AddInputData(piece)
    append.Update()
    return pv.wrap(append.GetOutput())


def postprocess_surface(surface, scene: SceneSpec, settings: Settings):
    if settings.surface_clean and surface.n_points > 0:
        surface = surface.clean(
            point_merging=True,
            tolerance=settings.surface_clean_tolerance,
            absolute=True,
        )

    if scene.surface_smooth_iterations > 0 and surface.n_points > 0:
        if scene.surface_smooth_method == "taubin":
            surface = surface.smooth_taubin(
                n_iter=scene.surface_smooth_iterations,
                pass_band=scene.surface_taubin_pass_band,
                edge_angle=scene.surface_smooth_edge_angle,
                feature_angle=scene.surface_smooth_feature_angle,
                boundary_smoothing=scene.surface_smooth_boundary,
                feature_smoothing=scene.surface_smooth_feature,
            )
        elif scene.surface_smooth_method == "laplacian":
            surface = surface.smooth(
                n_iter=scene.surface_smooth_iterations,
                relaxation_factor=scene.surface_smooth_relaxation,
                edge_angle=scene.surface_smooth_edge_angle,
                feature_angle=scene.surface_smooth_feature_angle,
                boundary_smoothing=scene.surface_smooth_boundary,
                feature_smoothing=scene.surface_smooth_feature,
            )

    if settings.contour_compute_normals and surface.n_points > 0:
        surface = surface.compute_normals(
            point_normals=True,
            cell_normals=True,
            split_vertices=False,
            consistent_normals=True,
        )

    return surface


def elem_intersects_roi(elem, bounds) -> bool:
    if bounds is None:
        return True

    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    exmin = float(np.nanmin(elem.pos[0]))
    exmax = float(np.nanmax(elem.pos[0]))
    eymin = float(np.nanmin(elem.pos[1]))
    eymax = float(np.nanmax(elem.pos[1]))
    ezmin = float(np.nanmin(elem.pos[2]))
    ezmax = float(np.nanmax(elem.pos[2]))
    return not (exmax < xmin or exmin > xmax or eymax < ymin or eymin > ymax or ezmax < zmin or ezmin > zmax)


def extract_isosurfaces_for_field(
    field, specs: list[IsoSpec], scene: SceneSpec, settings: Settings, *, cache: GradientCache | None = None
):
    field_name = specs[0].field
    bounds = scene.roi_bounds
    pieces_by_spec: dict[IsoSpec, list[pv.PolyData]] = {spec: [] for spec in specs}
    candidates_by_spec = {spec: 0 for spec in specs}
    roi_elements = 0

    for elem in field.elem:
        if not elem_intersects_roi(elem, bounds):
            continue
        roi_elements += 1

        values = scalar_values(elem, field_name, cache)
        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        active_specs = [spec for spec in specs if vmin <= spec.value <= vmax]
        if not active_specs:
            continue

        grid = structured_grid_from_elem(elem, values, field_name)
        for spec in active_specs:
            candidates_by_spec[spec] += 1
            piece = grid.contour(
                isosurfaces=[spec.value],
                scalars=field_name,
                compute_normals=settings.contour_compute_normals,
                compute_gradients=settings.contour_compute_gradients,
                compute_scalars=settings.contour_compute_scalars,
                method=settings.contour_method,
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
                "contour_method": settings.contour_method,
                "compute_normals": settings.contour_compute_normals,
                "surface_clean": settings.surface_clean,
                "surface_clean_tolerance": settings.surface_clean_tolerance,
                "surface_smooth_method": scene.surface_smooth_method,
                "surface_smooth_iterations": scene.surface_smooth_iterations,
                "surface_smooth_relaxation": scene.surface_smooth_relaxation,
                "surface_taubin_pass_band": scene.surface_taubin_pass_band,
                "surface_smooth_edge_angle": scene.surface_smooth_edge_angle,
                "surface_smooth_feature_angle": scene.surface_smooth_feature_angle,
                "surface_smooth_boundary": scene.surface_smooth_boundary,
                "surface_smooth_feature": scene.surface_smooth_feature,
            }
        )

    return surfaces, stats
