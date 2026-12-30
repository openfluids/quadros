"""Verify recorded outputs without requiring the original snapshots."""

from __future__ import annotations

import errno
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from PIL import Image

from .locking import output_lock
from .validation import JsonObject, read_object

Manifest = JsonObject


class _Layer(TypedDict):
    field: str
    value: float


class VerifiedImage(TypedDict):
    source_file: str
    path: str
    width: int
    height: int
    bytes: int
    time: float | None
    istep: int | None
    scene: NotRequired[str]
    view: NotRequired[str]
    resolution: NotRequired[str]
    field: NotRequired[str]
    requested_field: NotRequired[str]
    value: NotRequired[float]
    composition_name: NotRequired[str | None]
    layers: NotRequired[list[_Layer]]
    path_relative_to_output_root: NotRequired[str]


def load_manifest(path: Path) -> Manifest:
    try:
        data = read_object(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read manifest {path}: {exc}") from exc
    if data.get("error"):
        raise ValueError(f"{path}: {data['error']}")
    return data


def source_name(data: Manifest) -> str:
    # v1 indexes sometimes stored a null snapshot even when the file named it.
    for key in ("source_file", "snapshot", "input", "source"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError("Missing snapshot identity in manifest")


def records_for(data: Manifest, key: str) -> list[Manifest]:
    items = data.get(key, [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError(f"Invalid {key} records in manifest")
    return items


def _relative_path(root: Path, name: object) -> Path:
    if not isinstance(name, str) or not name.strip() or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Invalid relative output path: {name!r}")
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Path outside the output directory: {name}")
    return path


def _legacy_path(base: Path, name: object) -> Path:
    """Older renderers wrote paths relative to the original working directory."""
    if not isinstance(name, str) or not name:
        raise ValueError("Missing path in manifest")
    path = Path(name)
    if path.is_absolute() or (base / path).exists():
        return base / path
    for parent in path.parents:
        if parent.name == base.name:
            return base / path.relative_to(parent)
    return base / path


def frame_path(record: Manifest, manifest: Path, root: Path | None = None) -> Path:
    """Keep the recorded path intact so cleanup can reject symlinks before deleting files."""
    if "path_relative_to_output_root" in record:
        relative = record["path_relative_to_output_root"]
        if not isinstance(relative, str):
            raise ValueError("Invalid relative output path in frame record")
        if root is None:
            # Per-snapshot manifests live in the case directory.
            root = manifest.parent.parent if Path(relative).parts[:1] == (manifest.parent.name,) else manifest.parent
        return _relative_path(root, relative)
    return _legacy_path(manifest.parent, record.get("path", ""))


def checked_frames(data: Manifest, manifest: Path, root: Path | None = None) -> list[VerifiedImage]:
    """Decode each image and return absolute paths usable by the movie encoder."""
    source = source_name(data)
    if data.get("status", "success") != "success" or data.get("exit_code", 0) != 0:
        raise ValueError(f"{source}: failed or incomplete render")
    records = records_for(data, "images")
    expected = data.get("expected_frames", len(records))
    if not records or type(expected) is not int or len(records) != expected:
        raise ValueError(f"{source}: expected {expected} frames, found {len(records)}")
    frames: list[VerifiedImage] = []
    seen = set()
    for record in records:
        path = frame_path(record, manifest, root).resolve()
        if path in seen:
            raise ValueError(f"{source}: duplicate frame destination {path}")
        seen.add(path)
        try:
            size = path.stat().st_size
            with Image.open(path) as image:
                image.load()
                width, height = image.size
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot decode frame {path}: {exc}") from exc
        actual = {"width": width, "height": height, "bytes": size}
        for key, value in actual.items():
            if record.get(key, value) != value:
                raise ValueError(f"{path}: {key} is {value}, expected {record[key]}")
        frames.append(
            cast(
                VerifiedImage,
                {
                    "istep": data.get("nek_istep"),
                    "time": data.get("nek_time"),
                    **record,
                    **actual,
                    "path": str(path),
                    "source_file": source,
                },
            )
        )
    return frames


def _verify(path: Path) -> tuple[list[VerifiedImage], list[str]]:
    data = load_manifest(path)
    index = "manifests" in data or "manifest_count" in data
    root = path.parent if index else None
    entries = records_for(data, "manifests") if index else [{}]
    requested = data.get("snapshots_requested", []) if index else []
    if not isinstance(requested, list):
        raise ValueError(f"{path}: invalid requested snapshots")
    lines = [f"{'index' if index else 'manifest'}: {path}"]
    if index:
        if data.get("exit_code") != 0 or data.get("status", "success") != "success":
            raise ValueError(f"{path}: failed or incomplete render")
        if (
            not all(isinstance(name, str) for name in requested)
            or not entries
            or len(entries) != len(requested)
            or data.get("manifest_count") != len(entries)
        ):
            raise ValueError(f"{path}: inconsistent snapshot and manifest counts")
        lines.extend(["exit_code: 0", f"snapshots_requested: {len(requested)}", f"manifest_count: {len(entries)}"])

    frames: list[VerifiedImage] = []
    sources: set[str] = set()
    seen: set[str] = set()
    for entry in entries:
        if entry.get("error") or entry.get("status", "success") != "success":
            raise ValueError(f"Incomplete snapshot: {entry.get('error') or entry.get('snapshot')}")
        if root is not None:
            path = (
                _relative_path(root, entry["manifest_relative_to_output_root"])
                if "manifest_relative_to_output_root" in entry
                else _legacy_path(root, entry.get("manifest", ""))
            ).resolve()
            data = load_manifest(path)
        source = source_name(data)
        if source in sources or entry.get("snapshot") and entry["snapshot"] != source:
            raise ValueError(f"Duplicate or unexpected snapshot: {source}")
        sources.add(source)
        batch = checked_frames(data, path, root)
        if any(entry.get(key, len(batch)) != len(batch) for key in ("images", "expected_frames")):
            raise ValueError(f"{source}: index and manifest disagree on frame count")
        for frame in batch:
            if frame["path"] in seen:
                raise ValueError(f"Duplicate frame across snapshots: {frame['path']}")
            seen.add(frame["path"])
        frames.extend(batch)
        contours = records_for(data, "isocontours")
        skipped = records_for(data, "skipped") or [
            c for c in contours + records_for(data, "scenes") if c.get("skipped")
        ]
        lines.append(f"{source}: images={len(batch)}, contours={len(contours)}")
        for item in skipped:
            label = item.get("label") or item.get("name") or "?"
            reason = item.get("reason") or item.get("skip_reason") or "no contour"
            lines.append(f"  skipped: {label} ({reason})")
        if "expected_frames" not in data:
            lines.append("  Legacy manifest: all recorded images verified, expected frame count unknown.")
    if index and set(requested) != sources:
        raise ValueError(f"{path}: manifests do not match the requested snapshots")
    lines.append(f"verified images: {len(frames)}")
    return frames, lines


@contextmanager
def verified_manifest(path: Path) -> Iterator[tuple[list[VerifiedImage], list[str]]]:
    """Keep the same render generation locked while the caller consumes its frames."""
    path = (path / "manifest_index.json" if path.is_dir() else path).resolve()
    # Quadros publishes each snapshot in a case directory one level below the index.
    root = path.parent
    if path.name.endswith("_render_manifest.json") and (root.parent / "manifest_index.json").exists():
        root = root.parent
    try:
        lock = output_lock(root, reader=True)
    except OSError as exc:
        # An archived read-only directory may predate the lock file.
        if exc.errno not in (errno.EACCES, errno.EROFS) or (root / ".quadros.lock").exists():
            raise
        yield _verify(path)
    else:
        with lock:
            yield _verify(path)


def inspect_manifest(path: Path) -> str:
    with verified_manifest(path) as (_, lines):
        return "\n".join(lines)


def verified_images(path: Path) -> list[VerifiedImage]:
    with verified_manifest(path) as (images, _):
        return images
