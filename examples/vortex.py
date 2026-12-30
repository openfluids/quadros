"""Generate two synthetic ABC flow velocity fields on one GLL element."""

import sys
from pathlib import Path

import numpy as np
from pymech.core import HexaData
from pymech.neksuite import writenek

from quadros.gradients import gll_nodes


def write_vortex(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    n = 29
    data = HexaData(3, 1, [n, n, n], [3, 3, 0, 0, 0])
    data.wdsz, data.endian = 8, "little"
    g = gll_nodes(n) * np.pi
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    elem = data.elem[0]
    elem.pos[:] = x, y, z
    for step in (1, 2):
        path = directory / f"vortex0.f{step:05d}"
        if path.exists():
            raise FileExistsError(path)
        data.time, data.istep = (step - 1) * 0.5, step
        elem.vel[0] = np.sin(z) + np.cos(y)
        elem.vel[1] = np.sin(x + data.time) + np.cos(z)
        elem.vel[2] = np.sin(y) + np.cos(x + data.time)
        writenek(str(path), data)


if __name__ == "__main__":
    write_vortex(Path(sys.argv[1]))
