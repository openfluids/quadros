"""Export ParaView cameras for use in render configurations."""

from __future__ import annotations

import json
from pathlib import Path


def extract_camera(state: Path, out: Path) -> int:
    from .camera import paraview_cameras

    if state.resolve() == out.resolve() or (out.exists() and state.samefile(out)):
        raise ValueError("camera output would overwrite the ParaView state")
    payload = {"camera_views": paraview_cameras(state)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0
