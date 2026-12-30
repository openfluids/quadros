"""Check vortex scalars on curved spectral elements."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from quadros.fields import renderable_field_names, scalar_values
from quadros.gradients import (
    GradientCache,
    GradientOptions,
    SnapshotArray,
    average_velocity_gradients,
    gll_nodes,
    node_mass,
    velocity_gradient,
)
from quadros.surfaces import extract_isosurfaces_for_field

_Array = NDArray[np.float64]
_Velocity = Callable[[_Array, _Array, _Array], tuple[_Array, _Array, _Array]]
_CurvedVelocity = Callable[[_Array, _Array, _Array, _Array, _Array, _Array], tuple[_Array, _Array, _Array]]


class _Elem:
    def __init__(self, pos: _Array, vel: _Array) -> None:
        self.pos = pos
        self.vel = vel
        self.pres = self.temp = self.scal = np.empty((0, *pos.shape[1:]))


class _Field:
    def __init__(self, elem: _Elem) -> None:
        self.elem = [elem]


def _curved_geometry(lx: int, ly: int, lz: int) -> tuple[_Array, _Array, _Array, _Array, _Array, _Array]:
    """Sample one curved hex at Gauss-Lobatto-Legendre nodes.

    The map is quadratic, so a grid of order 2 or higher resolves it.
    """
    r = gll_nodes(lx).reshape(1, 1, lx)
    s = gll_nodes(ly).reshape(1, ly, 1)
    t = gll_nodes(lz).reshape(lz, 1, 1)
    shape = (lz, ly, lx)
    r3 = np.broadcast_to(r, shape)
    s3 = np.broadcast_to(s, shape)
    t3 = np.broadcast_to(t, shape)
    x = r3 + 0.15 * r3 * s3
    y = s3 + 0.10 * s3 * t3
    z = t3 + 0.08 * r3 * t3 + 0.05 * s3**2
    return r3, s3, t3, x, y, z


def _element(lx: int, ly: int, lz: int, velocity: _CurvedVelocity) -> _Elem:
    r3, s3, t3, x, y, z = _curved_geometry(lx, ly, lz)
    pos = np.stack((x, y, z), axis=0)
    vel = np.stack(velocity(r3, s3, t3, x, y, z), axis=0)
    return _Elem(pos, vel)


def _assert_close(got: SnapshotArray, expected: float, rtol: float = 1e-10) -> None:
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=1e-12)


def test_solid_body_rotation_on_a_curved_element() -> None:
    """Check solid-body rotation about x on a curved element.

    The rotation rate is Omega.
    omx equals 2*Omega.
    omy and omz equal 0.
    q equals Omega**2.
    lambda2 equals -Omega**2.
    """
    omega = 0.8
    elem = _element(
        6,
        5,
        7,
        lambda _r, _s, _t, _x, y, z: (np.zeros_like(y), -omega * z, omega * y),
    )
    _assert_close(scalar_values(elem, "omx"), 2.0 * omega)
    _assert_close(scalar_values(elem, "omy"), 0.0)
    _assert_close(scalar_values(elem, "omz"), 0.0)
    _assert_close(scalar_values(elem, "q"), omega**2)
    _assert_close(scalar_values(elem, "lambda2"), -(omega**2))
    cache: GradientCache = {}
    assert velocity_gradient(elem, cache) is velocity_gradient(elem, cache)
    assert velocity_gradient(elem, {}) is not velocity_gradient(elem, cache)


def test_pure_strain_middle_eigenvalue() -> None:
    """Check pure strain u=a*x, v=-a*y, w=0 on a curved element.

    Vorticity is 0.
    q equals -a**2.
    Eigenvalues of S^2 + Omega^2 follow lambda1 >= lambda2 >= lambda3.
    lambda2 is the middle eigenvalue.
    For diag(a**2, a**2, 0) the middle eigenvalue is a**2.
    The value 0 is lambda3.
    """
    rate = 0.7
    elem = _element(
        5,
        6,
        5,
        lambda _r, _s, _t, x, y, z: (rate * x, -rate * y, np.zeros_like(z)),
    )
    _assert_close(scalar_values(elem, "omx"), 0.0)
    _assert_close(scalar_values(elem, "omy"), 0.0)
    _assert_close(scalar_values(elem, "omz"), 0.0)
    _assert_close(scalar_values(elem, "q"), -(rate**2))
    _assert_close(scalar_values(elem, "lambda2"), rate**2)
    moment = np.diag([rate**2, rate**2, 0.0])
    descending = np.sort(np.linalg.eigvalsh(moment))[::-1]
    assert descending[1] == rate**2
    assert descending[2] == 0.0


def test_polynomial_gradient_is_spectrally_exact() -> None:
    """Check a polynomial of degree N on a curved element.

    The analytic gradient is known in closed form.
    The max error must stay below 1e-8.
    """
    nodes = gll_nodes(5)
    closed_form = np.array([-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0])
    np.testing.assert_allclose(nodes, closed_form, rtol=0, atol=1e-12)

    lx, ly, lz = 5, 6, 4
    nr, ns, nt = lx - 1, ly - 1, lz - 1
    r, s, t, x, y, z = _curved_geometry(lx, ly, lz)
    u = r**nr + 0.25 * r * s
    v = s**ns
    w = t**nt + 0.2 * r * t
    elem = _Elem(np.stack((x, y, z), axis=0), np.stack((u, v, w), axis=0))

    du = np.stack((nr * r ** (nr - 1) + 0.25 * s, 0.25 * r, np.zeros_like(r)), axis=-1)
    dv = np.stack((np.zeros_like(s), ns * s ** (ns - 1), np.zeros_like(s)), axis=-1)
    dw = np.stack((0.2 * t, np.zeros_like(t), nt * t ** (nt - 1) + 0.2 * r), axis=-1)
    reference = np.stack((du, dv, dw), axis=-2)
    dx = np.stack((1.0 + 0.15 * s, 0.15 * r, np.zeros_like(r)), axis=-1)
    dy = np.stack((np.zeros_like(s), 1.0 + 0.10 * t, 0.10 * s), axis=-1)
    dz = np.stack((0.08 * t, 0.10 * s, 1.0 + 0.08 * r), axis=-1)
    jacobian = np.stack((dx, dy, dz), axis=-2)
    assert float(np.min(np.abs(np.linalg.det(jacobian)))) > 0.2
    expected = reference @ np.linalg.inv(jacobian)
    error = float(np.max(np.abs(velocity_gradient(elem) - expected)))
    assert error < 1e-8, f"max gradient error is {error:.3e}"


def test_renderable_field_names_include_vortex_fields() -> None:
    """Check that velocity and pressure expose the vortex fields."""
    names = renderable_field_names(("u", "v", "w", "p"))
    for name in ("speed", "omx", "omy", "omz", "q", "lambda2"):
        assert name in names
    partial = renderable_field_names(("u", "v", "p"))
    for name in ("speed", "omx", "omy", "omz", "q", "lambda2"):
        assert name not in partial


def test_q_isosurface_reaches_scalar_values() -> None:
    """Check that an IsoSpec on q reaches scalar_values and contours."""
    from quadros.config import Settings, parse_iso_specs, scene_from_dict

    elem = _element(
        5,
        5,
        5,
        lambda r, s, t, _x, _y, _z: (r**3 + 0.2 * s, s**2 * t, 0.3 * r * t),
    )
    q_values = scalar_values(elem, "q")
    level = float(np.min(q_values) + 0.3 * (np.max(q_values) - np.min(q_values)))
    assert float(np.min(q_values)) < level < float(np.max(q_values))
    specs = parse_iso_specs(f"q={level:.16g}", ("u", "v", "w", "p"))
    assert len(specs) == 1
    assert specs[0].field == "q"
    assert scalar_values(elem, specs[0].field).shape == q_values.shape
    omx_specs = parse_iso_specs("omx=0", ("u", "v", "w"))
    assert omx_specs[0].field == "omx"
    assert scalar_values(elem, omx_specs[0].field).shape == elem.vel.shape[1:]
    settings = Settings()
    scene = scene_from_dict({"roi": "none", "surface_smooth_method": "none"}, settings)
    _surfaces, stats = extract_isosurfaces_for_field(_Field(elem), list(specs), scene, settings)
    points = stats[specs[0]]["points"]
    assert isinstance(points, int) and points > 0


def _box_element(n: int, x0: float, velocity: _Velocity, length: float = 1.0) -> _Elem:
    """Affine element [x0, x0 + length] x [0, 1] x [0, 1] with n GLL points per direction."""
    g = 0.5 * (gll_nodes(n) + 1.0)
    z, y, x = np.meshgrid(g, g, length * g + x0, indexing="ij")
    return _Elem(np.stack((x, y, z), axis=0), np.stack(velocity(x, y, z), axis=0))


def _linear_velocity(x: _Array, y: _Array, z: _Array) -> tuple[_Array, _Array, _Array]:
    return 0.3 * x + 0.1 * y, -0.2 * y + 0.4 * z, 0.5 * x - 0.1 * z


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_invalid_coordinates_rejected_before_gradient(bad: float) -> None:
    elem = _box_element(4, 0.0, _linear_velocity)
    elem.pos[0, 0, 0, 0] = bad
    cache: GradientCache = {}
    with pytest.raises(ValueError, match="non-finite coordinates"):
        velocity_gradient(elem, cache)
    assert not cache


def test_gradient_average_keeps_a_continuous_gradient() -> None:
    """Averaging preserves the constant gradient of a linear velocity field."""
    left, right = _box_element(6, 0.0, _linear_velocity), _box_element(6, 1.0, _linear_velocity)
    before = [velocity_gradient(left).copy(), velocity_gradient(right).copy()]
    cache: GradientCache = {}
    stats = average_velocity_gradients([left, right], cache=cache)
    assert stats["shared_nodes"] == 36
    for elem, ref in zip((left, right), before, strict=True):
        np.testing.assert_allclose(velocity_gradient(elem, cache), ref, rtol=1e-12, atol=1e-12)


def test_gradient_average_takes_the_mean_on_a_shared_face() -> None:
    """Check a continuous velocity with a jump in dv/dx at x = 1.

    Both elements have du/dx = 2 on the face. The left element has dv/dx = 1.
    The right element has dv/dx = 3. Averaging gives 2 on the shared face.
    Each element keeps its own gradient elsewhere.
    """
    left = _box_element(5, 0.0, lambda x, y, z: (x**2, x, np.zeros_like(z)))
    right = _box_element(5, 1.0, lambda x, y, z: (2.0 * x - 1.0, 3.0 * x - 2.0, np.zeros_like(z)))
    cache: GradientCache = {}
    average_velocity_gradients([left, right], cache=cache)
    gl, gr = velocity_gradient(left, cache), velocity_gradient(right, cache)
    np.testing.assert_allclose(gl[..., -1, 1, 0], 2.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gr[..., 0, 1, 0], 2.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gl[..., 0, 1, 0], 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gr[..., -1, 1, 0], 3.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gl[..., -1, 0, 0], 2.0, rtol=0, atol=1e-10)


def test_node_mass_sums_to_the_element_volume() -> None:
    """The node masses of a 2 x 1 x 1 box sum to 2."""
    elem = _box_element(6, 0.0, lambda x, y, z: (x, y, z), length=2.0)
    np.testing.assert_allclose(node_mass(elem).sum(), 2.0, rtol=1e-12, atol=0)


def test_mass_weighted_average_keeps_a_continuous_gradient() -> None:
    """Mass weighting preserves the gradient of a linear velocity field."""
    left, right = _box_element(6, 0.0, _linear_velocity), _box_element(6, 1.0, _linear_velocity, length=2.0)
    before = [velocity_gradient(left).copy(), velocity_gradient(right).copy()]
    cache: GradientCache = {}
    average_velocity_gradients([left, right], cache=cache, weight="mass")
    for elem, ref in zip((left, right), before, strict=True):
        np.testing.assert_allclose(velocity_gradient(elem, cache), ref, rtol=1e-12, atol=1e-12)


def test_mass_weighted_average_on_a_shared_face() -> None:
    """Check the weighted mean where dv/dx jumps from 1 to 3.

    The right element has twice the length of the left element.
    Its face nodes carry twice the mass. The weighted derivative is 7/3.
    The arithmetic mean would be 2.
    """
    left = _box_element(5, 0.0, lambda x, y, z: (x, x, np.zeros_like(z)))
    right = _box_element(5, 1.0, lambda x, y, z: (x, 3.0 * x - 2.0, np.zeros_like(z)), length=2.0)
    cache: GradientCache = {}
    average_velocity_gradients([left, right], cache=cache, weight="mass")
    gl, gr = velocity_gradient(left, cache), velocity_gradient(right, cache)
    np.testing.assert_allclose(gl[..., -1, 1, 0], 7.0 / 3.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gr[..., 0, 1, 0], 7.0 / 3.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gl[..., 0, 1, 0], 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gr[..., -1, 1, 0], 3.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("weight", ["count", "mass"])
def test_gradient_average_at_a_four_element_edge(weight: str) -> None:
    """Four boxes meet at x=y=1. The right boxes have double the width."""
    elems: list[_Elem] = []
    edges = []
    for y in (0, 1):
        for x in (0, 1):
            elem = _box_element(4, x, _linear_velocity, length=1 + x)
            elem.pos[1] += y
            elem.vel *= len(elems) + 1
            elems.append(elem)
            edges.append((slice(None), y - 1, x - 1))
    original = [velocity_gradient(elem) for elem in elems]
    masses = np.array([1, 2, 1, 2] if weight == "mass" else [1] * 4)
    expected = sum(g[edge] * w for g, edge, w in zip(original, edges, masses / masses.sum(), strict=True))

    cache: GradientCache = {}
    average_velocity_gradients(elems, cache=cache, weight=weight)
    for elem, edge, before in zip(elems, edges, original, strict=True):
        result = velocity_gradient(elem, cache)
        np.testing.assert_allclose(result[edge], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result[:, 1:3, 1:3], before[:, 1:3, 1:3], rtol=0, atol=0)


@pytest.mark.parametrize("offset, expected", [(6e-6, 16), (1.1e-5, 0)])
def test_gradient_average_uses_physical_distance(offset: float, expected: int) -> None:
    """Two close faces can fall in different rounding bins."""
    left = _box_element(4, 0.0, lambda x, y, z: (x, x, z))
    right = _box_element(4, 1.0 + offset, lambda x, y, z: (x, 3 * x, z))
    cache: GradientCache = {}
    stats = average_velocity_gradients([left, right], cache=cache, tolerance=1e-5)
    assert stats == {"elements": 2, "nodes": 128, "shared_nodes": expected}
    np.testing.assert_allclose(scalar_values(left, "omz", cache)[..., -1], 2 if expected else 1, rtol=1e-12, atol=0)
    np.testing.assert_allclose(scalar_values(right, "omz", cache)[..., 0], 2 if expected else 3, rtol=1e-12, atol=0)


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.inf, np.nan])
def test_gradient_average_rejects_invalid_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        average_velocity_gradients([], cache={}, tolerance=tolerance)


def test_gradient_average_rejects_merging_distinct_nodes_in_one_element() -> None:
    elem = _box_element(4, 0.0, lambda x, y, z: (x, x**2, z))
    with pytest.raises(ValueError, match="same element"):
        average_velocity_gradients([elem], cache={}, tolerance=0.3)


def test_gradient_average_rejects_invalid_weight() -> None:
    with pytest.raises(ValueError, match="weight"):
        average_velocity_gradients([], cache={}, weight="bad")


@pytest.mark.parametrize("margin", ["-1", "inf", "nan"])
def test_invalid_gradient_margin(margin: str) -> None:
    with pytest.raises(ValueError, match="MARGIN"):
        GradientOptions(margin=float(margin))


@pytest.mark.parametrize("vortex", [False, True])
def test_gradient_average_render_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vortex: bool) -> None:
    """Only scenes requesting vortex fields should invoke gradient averaging."""
    pymech = pytest.importorskip("pymech.core")
    from pymech.neksuite import writenek

    from quadros.render import render_snapshots

    data = pymech.HexaData(3, 3, [5, 5, 5], [3, 3, 1, 0, 0])
    data.time, data.istep, data.wdsz, data.endian = 0.0, 1, 8, "little"
    for i, elem in enumerate(data.elem):
        box = _box_element(5, float(i), lambda x, y, z: (x, x + 2 * np.maximum(x - 1, 0), z))
        elem.pos[:] = box.pos
        elem.vel[:] = box.vel
        elem.pres[0] = box.pos[0]
    source = tmp_path / "cube0.f00001"
    writenek(str(source), data)

    monkeypatch.setenv("NEK_GRADIENT_AVERAGE", "1")
    monkeypatch.setenv("NEK_GRADIENT_AVERAGE_MARGIN", "0")
    monkeypatch.setenv("NEK_GRADIENT_AVERAGE_WEIGHT", "mass")
    monkeypatch.setenv("PYVISTA_WINDOW_WIDTH", "160")
    monkeypatch.setenv("PYVISTA_WINDOW_HEIGHT", "128")
    views = {"views": ["iso"], "resolutions": ["custom"]}
    scenes = [{"name": "pressure", "iso_specs": "p=1.5", "roi": "none", **views}]
    if vortex:
        scenes.append(
            {
                "name": "vortex",
                "iso_specs": [],
                "compositions": ["curl:omz=1.5"],
                "roi": "0.5,1.5,0,1,0,1",
                "surface_smooth_method": "none",
                **views,
            }
        )
    config = tmp_path / "render.json"
    config.write_text(json.dumps({"scenes": scenes}))
    out = tmp_path / "out"
    assert render_snapshots([source], config, out) == 0
    manifest = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
    stats = manifest["render_quality"]["gradient_average_stats"]
    if vortex:
        assert stats == {"elements": 2, "nodes": 250, "shared_nodes": 25}
        assert any(c["field"] == "omz" and c["points"] > 0 for c in manifest["isocontours"])
    else:
        assert stats is None
