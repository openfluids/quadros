"""Physical gradients of 3D Nek5000 spectral elements."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
from numpy.polynomial import legendre
from numpy.typing import NDArray

_FloatArray = NDArray[np.float64]
SnapshotArray = NDArray[np.float32] | _FloatArray


class VelocityElement(Protocol):
    """The geometry and velocity arrays used from a Nek element."""

    @property
    def pos(self) -> SnapshotArray: ...

    @property
    def vel(self) -> SnapshotArray: ...


# One cache per snapshot. It also holds shared-node averages when enabled.
GradientCache = dict[VelocityElement, _FloatArray]


@dataclass(frozen=True)
class GradientOptions:
    tolerance: float = 1e-5
    margin: float = 1.0
    weight: str = "count"

    def __post_init__(self) -> None:
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("NEK_GRADIENT_AVERAGE_TOLERANCE requires a finite positive tolerance.")
        if self.weight not in ("count", "mass"):
            raise ValueError("NEK_GRADIENT_AVERAGE_WEIGHT requires weight 'count' or 'mass'.")
        if not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("NEK_GRADIENT_AVERAGE_MARGIN must be finite and nonnegative.")


def gll_nodes(n: int) -> _FloatArray:
    """Return n Gauss-Lobatto-Legendre nodes on [-1, 1].

    Nek5000 places n nodes on one element edge.
    The polynomial order is n - 1.
    Interior nodes are the roots of the derivative of P_{n-1}.
    """
    if n < 2:
        raise ValueError(f"GLL nodes need at least 2 points. The axis has {n}.")
    coeff = np.zeros(n)
    coeff[-1] = 1.0
    interior = np.atleast_1d(np.asarray(legendre.legroots(legendre.legder(coeff))))
    if np.iscomplexobj(interior):
        imag = float(np.max(np.abs(interior.imag))) if interior.size else 0.0
        if imag > 1e-8:
            raise ValueError(f"Legendre derivative roots are complex. The largest imaginary part is {imag:.3e}.")
        interior = np.real(interior)
    nodes = np.concatenate(([-1.0], np.sort(interior), [1.0]))
    if nodes.size != n or np.any(np.diff(nodes) <= 0.0):
        raise ValueError(f"GLL nodes for {n} points are not strictly increasing.")
    return nodes


@lru_cache(maxsize=64)
def gll_differentiation_matrix(n: int) -> _FloatArray:
    """Return the derivative matrix on Gauss-Lobatto-Legendre nodes.

    D[i, j] is the derivative at node i of the basis polynomial at node j.
    Off-diagonal entries use P_{n-1} at the nodes.
    A constant row sums to zero, so the diagonal closes the row.
    """
    nodes = gll_nodes(n)
    coeff = np.zeros(n)
    coeff[-1] = 1.0
    pn = legendre.legval(nodes, coeff)
    gap = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(gap, 1.0)
    matrix = pn[:, None] / (pn[None, :] * gap)
    np.fill_diagonal(matrix, 0.0)
    index = np.arange(n)
    matrix[index, index] = -np.sum(matrix, axis=1)
    matrix.setflags(write=False)
    return matrix


def _reference_derivatives(
    vector: _FloatArray,
    matrices: tuple[_FloatArray, _FloatArray, _FloatArray],
) -> _FloatArray:
    """Differentiate all three components together on the (t, s, r) grid."""
    matrix_r, matrix_s, matrix_t = matrices
    dr = vector @ matrix_r.T
    ds = (vector.swapaxes(-1, -2) @ matrix_s.T).swapaxes(-1, -2)
    dt = np.moveaxis(np.moveaxis(vector, -3, -1) @ matrix_t.T, -1, -3)
    # (component, derivative, t, s, r) -> (t, s, r, component, derivative)
    return np.stack((dr, ds, dt), axis=1).transpose(2, 3, 4, 0, 1)


def velocity_gradient(elem: VelocityElement, cache: GradientCache | None = None) -> _FloatArray:
    """Return the velocity gradient at the nodes of one element.

    In the (lz, ly, lx, 3, 3) result, [..., i, j] is the derivative of
    velocity component i along physical coordinate j. A snapshot cache
    can supply gradients already averaged over shared faces.
    """
    if cache is not None and elem in cache:
        return cache[elem]
    gradient, _ = _gradient_and_jacobian(elem)
    if cache is not None:
        cache[elem] = gradient
    return gradient


def checked_positions(elem: VelocityElement) -> SnapshotArray:
    if not np.isfinite(elem.pos).all():
        raise ValueError("Element contains non-finite coordinates.")
    return elem.pos


def _element_geometry(elem: VelocityElement) -> tuple[tuple[_FloatArray, _FloatArray, _FloatArray], _FloatArray]:
    pos = np.asarray(checked_positions(elem), dtype=np.float64)
    if pos.ndim != 4 or pos.shape[0] != 3:
        raise ValueError("Position needs shape (3, lz, ly, lx).")
    lz, ly, lx = pos.shape[1:]
    for count in (lx, ly, lz):
        if count < 2:
            raise ValueError(f"GLL nodes need at least 2 points. The axis has {count}.")
    matrices = (
        gll_differentiation_matrix(lx),
        gll_differentiation_matrix(ly),
        gll_differentiation_matrix(lz),
    )
    return matrices, _reference_derivatives(pos, matrices)


def _gradient_and_jacobian(elem: VelocityElement) -> tuple[_FloatArray, _FloatArray]:
    matrices, jac = _element_geometry(elem)
    vel = np.asarray(elem.vel, dtype=np.float64)
    if vel.ndim != 4:
        raise ValueError("Velocity needs shape (3, lz, ly, lx).")
    if vel.shape[0] < 3:
        raise ValueError(f"The velocity array needs 3 components. This element has {vel.shape[0]}.")
    if vel.shape[1:] != jac.shape[:3]:
        raise ValueError("Position and velocity use different node counts on this element.")
    inv_jac = np.linalg.inv(jac)
    return _reference_derivatives(vel[:3], matrices) @ inv_jac, jac


def node_mass(elem: VelocityElement) -> _FloatArray:
    """Return the GLL mass at each node of one element, shape (lz, ly, lx)."""
    _, jac = _element_geometry(elem)
    return _node_mass(jac)


def _node_mass(jac: _FloatArray) -> _FloatArray:
    """Nek5000 bm1 is the tensor product of GLL weights times the local volume scale."""
    lz, ly, lx = jac.shape[:3]
    weights = [gll_weights(n) for n in (lz, ly, lx)]
    tensor = weights[0][:, None, None] * weights[1][None, :, None] * weights[2][None, None, :]
    mass: _FloatArray = tensor * np.abs(np.linalg.det(jac))
    return mass


@lru_cache(maxsize=64)
def gll_weights(n: int) -> _FloatArray:
    """Return the Gauss-Lobatto-Legendre quadrature weights for n nodes."""
    order = n - 1
    coeff = np.zeros(n)
    coeff[-1] = 1.0
    pn = legendre.legval(gll_nodes(n), coeff)
    weights = np.asarray(2.0 / (order * (order + 1) * pn**2), dtype=np.float64)
    weights.setflags(write=False)
    return weights


def _node_groups(elems: list[VelocityElement], tolerance: float) -> NDArray[np.int64]:
    """Map coincident nodes to one representative in input order."""
    import pyvista as pv
    import vtk

    # Use physical distances. Rounding each coordinate can split neighbouring
    # nodes across bins or merge points farther apart than the tolerance.
    points = np.concatenate([np.asarray(elem.pos, dtype=np.float64).reshape(3, -1).T for elem in elems])
    if not np.isfinite(points).all():
        raise ValueError("Gradient averaging needs finite node coordinates.")
    cloud = pv.PolyData()
    cloud.points = points
    locator = vtk.vtkStaticPointLocator()
    locator.SetDataSet(cloud)
    locator.SetTraversalOrder(locator.POINT_ORDER)
    locator.BuildLocator()
    group = np.empty(len(points), dtype=np.int64)
    locator.MergePoints(tolerance, group)
    local_groups = group.reshape(len(elems), -1)
    if np.any(np.diff(np.sort(local_groups, axis=1), axis=1) == 0):
        raise ValueError("Gradient averaging tolerance merges distinct nodes of the same element.")

    return group


def average_velocity_gradients(
    elems: Iterable[VelocityElement], tolerance: float = 1e-5, weight: str = "count", *, cache: GradientCache
) -> dict[str, int]:
    """Average velocity gradients at shared GLL nodes.

    Each element differentiates its own velocity. The gradient can jump at a
    shared face. Match nodes within the absolute distance ``tolerance``.
    Use ``count`` for an arithmetic mean. Use ``mass`` to weight each gradient
    by its GLL node mass. As in Nek5000, divide the weighted sum by the sum
    of the masses (``bm1``).

    Cache the result for all vortex fields. Leave other elements unchanged.
    """
    GradientOptions(tolerance=tolerance, weight=weight)
    elems = list(elems)
    if not elems:
        return {"elements": 0, "nodes": 0, "shared_nodes": 0}
    shape = elems[0].pos.shape
    if len(shape) != 4 or shape[0] != 3 or min(shape[1:]) < 2:
        raise ValueError("Gradient averaging requires 3D elements with at least two nodes per axis.")
    if any(elem.pos.shape != shape for elem in elems):
        raise ValueError("Gradient averaging needs the same node count in every element.")

    group = _node_groups(elems, tolerance)
    shared = np.bincount(group)[group] > 1
    inverse = np.unique(group[shared], return_inverse=True)[1].ravel()
    del group
    shared_by_element = shared.reshape(len(elems), -1)
    gradients = np.empty((len(elems), *shape[1:], 3, 3))
    masses = np.ones(inverse.size)
    offset = 0
    for k, elem in enumerate(elems):
        gradients[k], jac = _gradient_and_jacobian(elem)
        if weight == "mass":
            local = _node_mass(jac).ravel()[shared_by_element[k]]
            masses[offset : offset + local.size] = local
            offset += local.size
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Shared node masses must be finite and positive.")
    totals = np.bincount(inverse, weights=masses)
    masses /= totals[inverse]

    # Reduce each component in input order to avoid copying the full shared tensor.
    rows = np.flatnonzero(shared)
    for component in gradients.reshape(-1, 9).T:
        sums = np.bincount(inverse, weights=component[rows] * masses)
        component[rows] = sums[inverse]
    for elem, block in zip(elems, gradients, strict=True):
        cache[elem] = block
    return {"elements": len(elems), "nodes": int(shared.size), "shared_nodes": int(totals.size)}
