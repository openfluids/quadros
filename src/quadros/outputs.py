"""Stage each snapshot privately. Publish its files as a recoverable set."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from types import TracebackType
from typing import NotRequired, TypedDict

from .locking import output_lock
from .manifests import Manifest, checked_frames, frame_path, load_manifest, records_for, source_name


class _IndexEntry(TypedDict):
    snapshot: str
    status: str
    images: int
    error: NotRequired[str]
    manifest: NotRequired[str]
    manifest_relative_to_output_root: NotRequired[str]
    expected_frames: NotRequired[int]
    isocontours: NotRequired[int]
    available_fields: NotRequired[list[str]]
    skipped: NotRequired[list[Manifest]]


class _Recovery(TypedDict):
    work: str
    files: dict[str, list[int] | None]
    manifest: NotRequired[str]


def _write_json(path: Path, data: Mapping[str, object]) -> None:
    stream = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _path(raw: object) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ValueError("Invalid file path in render record")
    return Path(raw)


def _names(data: Manifest, key: str) -> list[str]:
    values = data.get(key, [])
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"Invalid {key} in render record")
    return list(values)


def _target(root: Path, relative: Path) -> Path:
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or path.resolve() != path:
        raise ValueError(f"Unsafe render destination: {relative}")
    return path


def _identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino]


def _validate_names(manifest: Path, names: set[Path]) -> None:
    label = manifest.name.removesuffix("_render_manifest.json")
    if not label or label == manifest.name:
        raise ValueError(f"Invalid snapshot manifest name: {manifest}")
    logs = {manifest.with_name(label + suffix) for suffix in ("_render.log", "_render_events.jsonl")}
    for name in names - logs - {manifest}:
        if (
            not name.is_relative_to(manifest.parent)
            or not name.name.startswith(label + "_")
            or name.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
        ):
            raise ValueError(f"Unrelated output in {manifest}: {name}")


class RenderRun:
    """Serialize writers to an output root and track only this attempt's snapshots."""

    def __init__(self, out: Path, snapshots: list[Path], *, clean: bool = True) -> None:
        self.clean = clean
        self.root = out.resolve()
        self.journal = self.root / ".quadros-recovery.json"
        self.entries: dict[Path, _IndexEntry] = {
            p: {"snapshot": str(p), "status": "pending", "images": 0} for p in snapshots
        }
        self.owners: dict[Path, Path] = {}
        self.snapshots = snapshots

    def _index(self, status: str, error: str | None = None) -> None:
        entries = list(self.entries.values())
        data: Manifest = {
            "version": 2,
            "produced_at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "exit_code": {"pending": None, "success": 0, "failed": 1}[status],
            "snapshots_requested": [str(p) for p in self.snapshots],
            "manifest_count": sum("manifest" in e for e in entries),
            "manifests": entries,
        }
        if error:
            data["error"] = error
        _write_json(self.root / "manifest_index.json", data)

    def __enter__(self) -> RenderRun:
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = output_lock(self.root)
        try:
            self._index("pending")
            self._recover()
            if not self.snapshots or len(self.entries) != len(self.snapshots):
                reason = "Duplicate snapshots requested" if self.snapshots else "no snapshots matched"
                self._index("failed", reason)
                raise ValueError(reason)
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        try:
            pending = [e for e in self.entries.values() if e["status"] == "pending"]
            if exc is not None or any(e["status"] != "success" for e in self.entries.values()):
                for entry in pending:
                    entry.update({"status": "skipped", "error": "Run aborted before rendering"})
                reason = "Incomplete run" if exc is None else (str(exc) or type(exc).__name__)
                self._index("failed", reason)
                if exc is None:
                    raise ValueError("Incomplete run")
            else:
                self._index("success")
        finally:
            self.lock.close()

    @contextmanager
    def checking(self, snapshot: Path) -> Iterator[None]:
        entry = self.entries[snapshot]
        try:
            yield
        except BaseException as exc:
            entry.update({"status": "failed", "error": str(exc) or type(exc).__name__})
            raise

    @contextmanager
    def snapshot(self, snapshot: Path, manifest: Path) -> Iterator[tuple[Path, Manifest]]:
        with self.checking(snapshot):
            _target(self.root, manifest)
            work = Path(mkdtemp(dir=self.root, prefix=".quadros-stage-"))
            stage = work / "new"
            stage.mkdir()
            _write_json(self.journal, {"work": work.name, "files": {}})
            try:
                record: Manifest = {}
                yield stage, record
                self._publish(snapshot, work, manifest, record)
            finally:
                self._recover()

    def _recover(self) -> None:
        """Undo an interrupted publication. Each restore is safe to repeat."""
        if not self.journal.exists():
            return
        journal = load_manifest(self.journal)
        files = journal.get("files")
        if not isinstance(files, dict) or not isinstance(journal.get("work"), str):
            raise ValueError(f"Invalid recovery record: {self.journal}")
        work = _target(self.root, _path(journal["work"]))
        if work.parent != self.root or not work.name.startswith(".quadros-stage-") or not (work / "new").is_dir():
            raise ValueError(f"Invalid recovery directory: {work}")
        if files:
            _validate_names(_path(journal.get("manifest")), {Path(name) for name in files})
        for name, identity in files.items():
            target = _target(self.root, Path(name))
            backup = _target(work / "old", Path(name))
            # Leave original files and files created by other tools untouched.
            if target.exists() and _identity(target) != identity:
                continue
            if backup.exists():
                backup.replace(target)
            elif identity:
                target.unlink(missing_ok=True)
        self.journal.unlink()
        shutil.rmtree(work, ignore_errors=True)

    def _publish(self, snapshot: Path, work: Path, relative: Path, data: Manifest) -> None:
        stage = work / "new"
        manifest = _target(stage, relative)
        if Path(source_name(data)).resolve() != snapshot.resolve():
            raise ValueError(f"{manifest}: unexpected snapshot for {snapshot}")
        data["source_file"] = str(snapshot)
        data["source_absolute"] = str(snapshot.resolve())
        frames = checked_frames(data, manifest, stage)
        data.setdefault("expected_frames", len(frames))
        dest = _target(self.root, relative)
        data["case_output_dir"] = str(dest.parent)
        files: list[Path] = []
        for record, frame in zip(records_for(data, "images"), frames, strict=True):
            name = Path(frame["path"]).relative_to(stage)
            record.update(path=str(self.root / name), path_relative_to_output_root=str(name))
            files.append(name)
        for key in ("log_path", "events_path"):
            if key in data:
                log = _path(data[key])
                name = log.relative_to(stage)
                data[key] = str(self.root / name)
                files.append(name)
        files.append(relative)  # Publish the manifest last.
        previous = self._previous(snapshot, dest)
        _validate_names(relative, previous.union(files))
        obsolete = previous.difference(files)
        if not self.clean:
            data["retained_outputs"] = sorted(str(name) for name in obsolete)
            previous.difference_update(obsolete)
        _write_json(manifest, data)
        for name in files:
            if name in self.owners:
                raise ValueError(f"Duplicate destination {name} for {snapshot} and {self.owners[name]}")
            self.owners[name] = snapshot
            if _target(self.root, name).exists() and name not in previous:
                raise ValueError(f"Refusing to overwrite unrelated file {name}")

        entry = _IndexEntry(
            snapshot=str(snapshot),
            status="success",
            manifest=str(dest),
            manifest_relative_to_output_root=str(relative),
            images=len(frames),
            expected_frames=len(frames),
            isocontours=len(records_for(data, "isocontours")),
            available_fields=_names(data, "available_fields"),
            skipped=records_for(data, "skipped"),
        )
        self._replace_set(work, relative, previous, files)
        self.entries[snapshot] = entry

    def _replace_set(self, work: Path, relative: Path, previous: set[Path], files: list[Path]) -> None:
        stage = work / "new"
        # Hard links retain the previous generation without copying large frames.
        # Record even newly created destinations so rollback can remove them.
        changes: dict[str, list[int] | None] = {}
        for name in previous.union(files):
            target = _target(self.root, name)
            changes[str(name)] = _identity(stage / name) if (stage / name).is_file() else None
            if target.exists():
                backup = work / "old" / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(target, backup)
                except OSError:
                    shutil.copy2(target, backup)
        journal: _Recovery = {"work": work.name, "manifest": str(relative), "files": changes}
        _write_json(self.journal, journal)
        for name in files:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(target)
        for name in previous.difference(files):
            (self.root / name).unlink(missing_ok=True)
        self.journal.unlink()
        shutil.rmtree(work, ignore_errors=True)

    def _previous(self, snapshot: Path, manifest: Path) -> set[Path]:
        if not manifest.exists():
            return set()
        data = load_manifest(manifest)
        try:
            source = _path(data.get("source_absolute") or source_name(data))
            if source.resolve() != snapshot.resolve():
                raise ValueError(f"{manifest} already belongs to {source}, requested {snapshot}")
            owned = {manifest}
            owned.update(self.root / name for name in _names(data, "retained_outputs"))
            owned.update(frame_path(record, manifest, self.root) for record in records_for(data, "images"))
            for key in ("log_path", "events_path"):
                if key in data:
                    owned.add(manifest.parent / _path(data[key]).name)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Cannot establish ownership from {manifest}") from exc
        return {p.relative_to(self.root) for p in owned}
