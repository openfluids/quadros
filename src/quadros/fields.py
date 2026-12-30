"""Resolve Nek header names, render fields and configured scalar aliases."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from .gradients import GradientCache, SnapshotArray, VelocityElement, velocity_gradient
from .nek import read_header
from .validation import read_object

if TYPE_CHECKING:
    from pymech.core import HexaData


FIELD_ALIASES = {
    "ux": "u",
    "velx": "u",
    "velocity_x": "u",
    "uy": "v",
    "vely": "v",
    "velocity_y": "v",
    "uz": "w",
    "velz": "w",
    "velocity_z": "w",
    "pressure": "p",
    "temperature": "temp",
    "t": "temp",
    "velocity_magnitude": "speed",
    "velmag": "speed",
    "mag": "speed",
    "magnitude": "speed",
}

_VELOCITY = ("u", "v", "w")
VORTEX_FIELDS = ("omx", "omy", "omz", "q", "lambda2")
_DERIVED = ("speed", *VORTEX_FIELDS)
_GROUPS = {"all", "fields", "file", "available", "renderable", "known", "derived", "computed", "velocity", "vel", "uvw"}


def field_names(counts: Sequence[int]) -> tuple[str, ...]:
    """Decode pymech's (coordinates, velocity, pressure, temperature, scalars)."""
    _, velocity, pressure, temperature, scalars = counts
    names = list(_VELOCITY[:velocity])
    if pressure:
        names.append("p")
    if temperature:
        names.append("temp")
    names.extend(f"scal{i}" for i in range(scalars))
    return tuple(names)


def available_field_names(field: HexaData) -> tuple[str, ...]:
    # pymech allocates three velocity arrays even when velocity is absent.
    return field_names(field.var)


def renderable_field_names(available_fields: tuple[str, ...]) -> tuple[str, ...]:
    if all(name in available_fields for name in _VELOCITY):
        return available_fields + tuple(name for name in _DERIVED if name not in available_fields)
    return available_fields


def _normalize(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def canonical_field_name(field_name: str) -> str:
    """Nek uses s01 to s99. Explicit scalN and legacy single-digit sN start at zero."""
    name = _normalize(field_name)
    if re.fullmatch(r"s[0-9]{2}", name):
        if name == "s00":
            raise ValueError("Nek scalar numbering starts at s01. Use scal0 for the first array.")
        return f"scal{int(name[1:]) - 1}"
    if re.fullmatch(r"s[0-9]", name):
        return f"scal{name[1:]}"
    if name == "temp0":
        return "temp"
    return FIELD_ALIASES.get(name, name)


def _alias_targets(aliases: Mapping[str, str] | None) -> dict[str, str]:
    if aliases is None:
        return {}
    if not isinstance(aliases, Mapping):
        raise ValueError("field_aliases must be an object mapping names to scalar fields.")
    targets = {}
    for key, value in aliases.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value.strip():
            raise ValueError("field_aliases requires nonempty string names and targets.")
        name = _normalize(key)
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise ValueError(f"Invalid field alias {key!r}.")
        if (
            name in targets
            or name in _GROUPS
            or name in FIELD_ALIASES
            or name in _DERIVED
            or re.fullmatch(r"u|v|w|p|temp[0-9]*|s(?:cal)?[0-9]+", name)
        ):
            raise ValueError(f"Ambiguous field alias {key!r} conflicts with another field or alias.")
        target = canonical_field_name(value)
        if target in _GROUPS:
            raise ValueError(f"Field alias {key!r} must name one scalar. Replace {value!r} with a component or speed.")
        targets[name] = target
    return targets


def resolve_field_name(
    requested_field: str,
    available_fields: tuple[str, ...],
    aliases: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    requested = _normalize(requested_field)
    target = _alias_targets(aliases).get(requested, canonical_field_name(requested))
    reason = _unavailable_reason(requested, target, available_fields)
    return (None, reason) if reason else (target, None)


def _unavailable_reason(requested: str, target: str, available_fields: tuple[str, ...]) -> str | None:
    if target in renderable_field_names(available_fields):
        return None
    reason = f"field {target!r} unavailable. Stored fields: {', '.join(available_fields)}."
    if target in _DERIVED:
        reason += " Derived fields require all three velocity components."
    if requested.startswith("omr") or "omega" in requested:
        reason += " Rebuild the NekStab case with ifvox = .true. and mks <CASE>, then rerun."
    return reason


def expand_field_names(field_text: str, available_fields: tuple[str, ...]) -> list[str]:
    """Expand groups while preserving the spelling of explicitly requested fields."""
    fields: list[str] = []
    for token in re.split(r"[,/| +]+", field_text):
        key = _normalize(token)
        if key in {"all", "fields", "file", "available"}:
            fields.extend(available_fields)
        elif key in {"renderable", "known"}:
            fields.extend(renderable_field_names(available_fields))
        elif key in {"derived", "computed"}:
            fields.extend(name for name in renderable_field_names(available_fields) if name not in available_fields)
        elif key in {"velocity", "vel", "uvw"}:
            fields.extend(name for name in _VELOCITY if name in available_fields)
        elif key:
            fields.append(token)
    return list(dict.fromkeys(fields))


def check_aliases(snapshot: Path, aliases: Mapping[str, str], names: tuple[str, ...] | None = None) -> None:
    """Validate all configured aliases against the header before reading the volume."""
    targets = _alias_targets(aliases)
    if targets:
        if names is None:
            names = field_names(read_header(snapshot).nb_vars)
        for key, target in targets.items():
            reason = _unavailable_reason(key, target, names)
            if reason:
                raise ValueError(f"{snapshot}: alias {key!r}: {reason}")


def assert_expected_fields(snapshot: Path, config: Path | None) -> None:
    if config is not None:
        data = read_object(config)
        aliases = data.get("field_aliases", {})
        if not isinstance(aliases, dict):
            raise ValueError("field_aliases must be a JSON object.")
        check_aliases(snapshot, aliases)


def available_field_codes(snapshot: Path) -> dict[str, int]:
    """Return the header variable counts using Nek scalar labels."""
    counts = read_header(snapshot).nb_vars
    result = dict(zip(("mesh", "velocity", "pressure", "temperature"), counts[:4], strict=True))
    result.update({f"s{i + 1:02d}": 1 for i in range(counts[4])})
    return {name: count for name, count in result.items() if count}


class FieldElement(VelocityElement, Protocol):
    @property
    def pres(self) -> SnapshotArray: ...

    @property
    def temp(self) -> SnapshotArray: ...

    @property
    def scal(self) -> SnapshotArray: ...


def vortex_scalar(elem: VelocityElement, field_name: str, cache: GradientCache | None = None) -> NDArray[np.float64]:
    """Return one vortex scalar on an element.

    omx, omy and omz are the vorticity components.
    q equals 0.5*(||Omega||^2 - ||S||^2), with Frobenius norms.
    S is the symmetric part of the velocity gradient.
    Omega is the antisymmetric part.
    lambda2 is the middle eigenvalue of S^2 + Omega^2.
    Eigenvalues follow lambda1 >= lambda2 >= lambda3.
    A vortex is a region where lambda2 is negative.
    """
    gradient = velocity_gradient(elem, cache)
    if field_name == "omx":
        return gradient[..., 2, 1] - gradient[..., 1, 2]
    if field_name == "omy":
        return gradient[..., 0, 2] - gradient[..., 2, 0]
    if field_name == "omz":
        return gradient[..., 1, 0] - gradient[..., 0, 1]
    strain = 0.5 * (gradient + np.swapaxes(gradient, -1, -2))
    rotation = 0.5 * (gradient - np.swapaxes(gradient, -1, -2))
    if field_name == "q":
        rotation_norm = np.sum(rotation * rotation, axis=(-2, -1))
        strain_norm = np.sum(strain * strain, axis=(-2, -1))
        return 0.5 * (rotation_norm - strain_norm)
    if field_name == "lambda2":
        moment = strain @ strain + rotation @ rotation
        eigenvalues = np.linalg.eigvalsh(moment)
        return eigenvalues[..., 1]
    raise ValueError(f"unsupported vortex field {field_name!r}")


def scalar_values(elem: FieldElement, field_name: str, cache: GradientCache | None = None) -> SnapshotArray:
    name = canonical_field_name(field_name)
    if name in _VELOCITY:
        return elem.vel[_VELOCITY.index(name), ...]
    if name == "p":
        return elem.pres[0, ...]
    if name == "temp":
        return elem.temp[0, ...]
    if name.startswith("scal") and name[4:].isdigit():
        index = int(name[4:])
        if index >= len(elem.scal):
            raise ValueError(f"Scalar {field_name!r} unavailable. This element has {len(elem.scal)} scalars.")
        return elem.scal[index, ...]
    if name == "speed":
        return np.sqrt(elem.vel[0, ...] ** 2 + elem.vel[1, ...] ** 2 + elem.vel[2, ...] ** 2)
    if name in VORTEX_FIELDS:
        return vortex_scalar(elem, name, cache)
    raise ValueError(f"Unsupported field {field_name!r}")
