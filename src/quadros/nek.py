"""Read complete, single-file Nek5000 snapshots with embedded coordinates."""

from __future__ import annotations

import re
import struct
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymech.core import HexaData
    from pymech.neksuite.field import Header


def is_nek_format(path: Path) -> bool:
    return re.fullmatch(r"\.f[0-9]{5}", path.suffix) is not None


def read_header(path: Path) -> Header:
    """Check the geometry and minimum payload size before allocating the mesh."""
    if not is_nek_format(path):
        raise ValueError(f"Unsupported snapshot {path}. Expected a Nek5000 file ending in .fNNNNN.")
    try:
        from pymech.neksuite.field import read_header as load_header
    except ImportError as exc:
        raise RuntimeError("Reading Nek5000 files requires pymech. Install 'quadros[nek5000]'.") from exc

    try:
        header = load_header(path)
    except (ValueError, OSError, IndexError) as exc:
        raise ValueError(f"Cannot read Nek5000 header from {path}: {exc}") from exc
    if header.nb_files != 1 or header.nb_elems != header.nb_elems_file:
        raise ValueError(f"{path} is part of a split Nek5000 snapshot. Supply a single complete file.")
    if not header.nb_vars[0]:
        raise ValueError(f"{path} contains no mesh coordinates. Supply a snapshot with the X field.")
    if header.nb_elems < 1 or min(header.orders) < 1 or min(header.nb_vars) < 0:
        raise ValueError(f"Invalid Nek5000 mesh or variable counts in {path}.")

    # Header, endianness marker, element map, then the field data (optional metadata follows).
    bytes_per_element = prod(header.orders) * sum(header.nb_vars) * header.wdsz
    if path.stat().st_size < 132 + 4 + header.nb_elems * (4 + bytes_per_element):
        raise ValueError(f"Truncated Nek5000 snapshot {path}.")
    return header


def read_snapshot(path: Path) -> HexaData:
    read_header(path)
    from pymech.neksuite import readnek

    try:
        return readnek(path)
    except (ValueError, OSError, IndexError, OverflowError, struct.error) as exc:
        raise ValueError(f"Cannot read Nek5000 snapshot {path}: {exc}") from exc
