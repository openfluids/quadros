"""Write two small Nek snapshots with a known pressure field and passive scalars."""

import sys
from pathlib import Path

import numpy as np
from pymech.core import HexaData
from pymech.neksuite import writenek


def write_sample(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data = HexaData(3, 1, [5, 5, 5], [3, 3, 1, 0, 2])
    data.wdsz, data.endian = 8, "little"
    g = np.array([-1, -np.sqrt(3 / 7), 0, np.sqrt(3 / 7), 1])
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    elem = data.elem[0]
    elem.pos[:] = x, y, z
    elem.vel[:] = y, z, x
    elem.pres[0] = x
    elem.scal[:] = x, y
    for step in (1, 2):
        path = folder / f"cube0.f{step:05d}"
        if path.exists():
            raise FileExistsError(path)
        data.time, data.istep = step * 0.1, step
        writenek(str(path), data)


if __name__ == "__main__":
    write_sample(Path(sys.argv[1]))
