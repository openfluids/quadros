"""Nonblocking locks for publication and manifest readers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO


def output_lock(root: Path, *, reader: bool = False) -> IO[bytes]:
    """Hold this stream open to prevent publication during verification or encoding."""
    path = root / ".quadros.lock"
    stream = path.open("rb" if reader and path.exists() else "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            stream.seek(0)
            # Both CRT lock modes are exclusive. Serialize readers on Windows.
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_SH if reader else fcntl.LOCK_EX
            fcntl.flock(stream.fileno(), mode | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        if reader:
            raise ValueError(
                f"{root}: output busy, verification incomplete. Retry after the active operation."
            ) from exc
        raise ValueError(f"Another render or reader owns {root}") from exc
    return stream
