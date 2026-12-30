"""Verify recorded outputs without requiring the original snapshots."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest {path}: expected a JSON object")
    if data.get("error"):
        raise ValueError(f"{path}: {data['error']}")
    return data


def source_name(data: dict) -> str:
    # v1 indexes sometimes stored a null snapshot even when the file named it.
    for key in ("source_file", "snapshot", "input", "source"):
        if isinstance(data.get(key), str) and data[key]:
            return data[key]
    raise ValueError("Missing snapshot identity in manifest")


def _records(data: dict, key: str) -> list[dict]:
    items = data.get(key, [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError(f"Invalid {key} records in manifest")
    return items


def _relative_path(root: Path, name: str) -> Path:
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Path outside the output directory: {name}")
    return path


def _legacy_path(base: Path, name: str) -> Path:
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


def frame_path(record: dict, manifest: Path, root: Path | None = None) -> Path:
    """Keep the recorded path intact so cleanup can reject symlinks before deleting files."""
    relative = record.get("path_relative_to_output_root")
    if isinstance(relative, str) and relative:
        if root is None:
            # Per-snapshot manifests live in the case directory.
            root = manifest.parent.parent if Path(relative).parts[:1] == (manifest.parent.name,) else manifest.parent
        return _relative_path(root, relative)
    return _legacy_path(manifest.parent, record.get("path", ""))


def checked_frames(data: dict, manifest: Path, root: Path | None = None) -> list[dict]:
    """Decode each image and return absolute paths usable by the movie encoder."""
    source = source_name(data)
    if data.get("status", "success") != "success" or data.get("exit_code", 0) != 0:
        raise ValueError(f"{source}: failed or incomplete render")
    records = _records(data, "images")
    expected = data.get("expected_frames", len(records))
    if not records or type(expected) is not int or len(records) != expected:
        raise ValueError(f"{source}: expected {expected} frames, found {len(records)}")
    frames = []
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
            {
                "istep": data.get("nek_istep"),
                "time": data.get("nek_time"),
                **record,
                **actual,
                "path": str(path),
                "source_file": source,
            }
        )
    return frames


def _verify(path: Path) -> tuple[list[dict], list[str]]:
    path = (path / "manifest_index.json" if path.is_dir() else path).resolve()
    data = load_manifest(path)
    index = "manifests" in data or "manifest_count" in data
    root = path.parent if index else None
    entries = _records(data, "manifests") if index else [{}]
    requested = data.get("snapshots_requested", [])
    lines = [f"{'index' if index else 'manifest'}: {path}"]
    if index:
        if data.get("exit_code") != 0 or data.get("status", "success") != "success":
            raise ValueError(f"{path}: failed or incomplete render")
        if (
            not isinstance(requested, list)
            or not all(isinstance(name, str) for name in requested)
            or not entries
            or len(entries) != len(requested)
            or data.get("manifest_count") != len(entries)
        ):
            raise ValueError(f"{path}: inconsistent snapshot and manifest counts")
        lines.extend(["exit_code: 0", f"snapshots_requested: {len(requested)}", f"manifest_count: {len(entries)}"])

    frames: list[dict] = []
    sources: set[str] = set()
    seen: set[str] = set()
    for entry in entries:
        if entry.get("error") or entry.get("status", "success") != "success":
            raise ValueError(f"Incomplete snapshot: {entry.get('error') or entry.get('snapshot')}")
        if root is not None:
            relative = entry.get("manifest_relative_to_output_root")
            path = (
                _relative_path(root, relative)
                if isinstance(relative, str)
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
        contours = _records(data, "isocontours")
        skipped = _records(data, "skipped") or [c for c in contours + _records(data, "scenes") if c.get("skipped")]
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


def inspect_manifest(path: Path) -> str:
    return "\n".join(_verify(path)[1])


def verified_images(path: Path) -> list[dict]:
    return _verify(path)[0]
