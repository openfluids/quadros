"""Publication tests exercise actual files, including rollback after interruption."""

from __future__ import annotations

import errno
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from PIL import Image

from quadros.manifests import inspect_manifest, verified_images
from quadros.outputs import RenderRun

A = Path("cube0.f00001")
B = Path("cube0.f00002")
MANIFEST = Path("case/cube0_f00001_render_manifest.json")
FRAME = Path("case/cube0_f00001_front.png")


def _render(run: RenderRun, source: Path = A, views: tuple[str, ...] = ("front",), color: str = "red") -> None:
    label = source.name.replace(".", "_")
    relative = Path("case") / f"{label}_render_manifest.json"
    with run.snapshot(source, relative) as (stage, record):
        case = stage / "case"
        case.mkdir()
        records = []
        for view in views:
            path = case / f"{label}_{view}.png"
            Image.new("RGB", (12, 16), color).save(path)
            records.append({"path": str(path), "bytes": path.stat().st_size, "width": 12, "height": 16, "view": view})
        log = case / f"{label}_render.log"
        log.write_text(str(case.relative_to(stage)))
        data = {
            "images": records,
            "source_file": str(source),
            "nek_istep": int(source.name[-1]),
            "log_path": str(log),
            "expected_frames": len(views),
        }
        record.update(data)


def test_current_attempt_only_and_movable_results(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with RenderRun(out, [A, B]) as run:
        _render(run)
        with pytest.raises(ValueError, match="incomplete"):
            inspect_manifest(out)
        with pytest.raises(ValueError, match="Another render"), RenderRun(out, [B]):
            pytest.fail("concurrent writer accepted")
        _render(run, B)
    assert [f["istep"] for f in verified_images(out)] == [1, 2]
    assert ".quadros-stage" not in (out / MANIFEST).read_text()
    assert next((out / "case").glob("*00001_render.log")).read_text() == "case"
    with RenderRun(out, [B]) as run:
        _render(run, B)
    moved = out.rename(tmp_path / "moved")
    assert [f["source_file"] for f in verified_images(moved)] == [str(B)]
    assert verified_images(moved / MANIFEST)[0]["path"] == str(moved / FRAME)


def test_failed_preflight_accounts_for_every_request(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reader"), RenderRun(tmp_path, [A, B]) as run, run.checking(B):
        raise ValueError("reader unavailable")
    entries = json.loads((tmp_path / "manifest_index.json").read_text())["manifests"]
    assert [entry["status"] for entry in entries] == ["skipped", "failed"]
    with pytest.raises(ValueError, match="reader"):
        inspect_manifest(tmp_path)


@pytest.mark.parametrize("crash", [False, True])
def test_failed_replacement_rolls_back_whole_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash: bool) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    previous = {p: p.read_bytes() for p in (tmp_path / "case").iterdir()}
    replace = Path.replace

    def fail_before_manifest(self: Path, target: Path) -> Path:
        if target == tmp_path / MANIFEST and "new" in self.parts:
            assert (tmp_path / FRAME).read_bytes() != previous[tmp_path / FRAME]
            raise OSError("simulated disk fault")
        return replace(self, target)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="disk fault"), RenderRun(tmp_path, [A]) as run:
        patch.setattr(Path, "replace", fail_before_manifest)
        if crash:
            # Simulate process death before finally can restore the previous files.
            patch.setattr(run, "_recover", lambda: None)
        _render(run, views=("front", "side"), color="blue")
    with pytest.raises(ValueError, match="disk fault"):
        inspect_manifest(tmp_path)
    if crash:
        assert (tmp_path / ".quadros-recovery.json").is_file()
    else:
        assert not (tmp_path / ".quadros-recovery.json").exists()
        assert previous == {p: p.read_bytes() for p in (tmp_path / "case").iterdir()}
    with RenderRun(tmp_path, [A]) as run:
        assert previous == {p: p.read_bytes() for p in (tmp_path / "case").iterdir()}
        _render(run)
    assert not list(tmp_path.glob(".quadros-stage-*"))


def test_cleanup_is_limited_to_owned_outputs(tmp_path: Path) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run, views=("front", "side"))
    side = tmp_path / "case/cube0_f00001_side.png"
    keep = tmp_path / "case/cube0_f00001_user.png"
    keep.write_bytes(b"unrelated")
    with RenderRun(tmp_path, [A], clean=False) as run:
        _render(run)
    assert side.exists()
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    assert keep.read_bytes() == b"unrelated"
    assert not side.exists()
    with pytest.raises(ValueError, match="unrelated"), RenderRun(tmp_path, [A]) as run:
        _render(run, views=("user",))
    assert keep.read_bytes() == b"unrelated"
    assert verified_images(tmp_path / MANIFEST)


def test_rejects_duplicate_frames_and_empty_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate frame"), RenderRun(tmp_path, [A]) as run:
        _render(run, views=("front", "front"))
    assert not (tmp_path / FRAME).exists()
    with pytest.raises(ValueError, match="no snapshots"), RenderRun(tmp_path, []):
        pytest.fail("empty run accepted")
    assert json.loads((tmp_path / "manifest_index.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("damage", ["missing", "corrupt", "width", "bytes", "expected_frames", "manifest"])
def test_inspect_checks_actual_files(tmp_path: Path, damage: str) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    path = tmp_path / MANIFEST
    if damage == "missing":
        (tmp_path / FRAME).unlink()
    elif damage == "corrupt":
        (tmp_path / FRAME).write_bytes(b"broken")
    elif damage == "manifest":
        path.write_text("{")
    else:
        data = json.loads(path.read_text())
        record = data if damage == "expected_frames" else data["images"][0]
        record[damage] += 1
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        inspect_manifest(tmp_path)
    with pytest.raises(ValueError):
        verified_images(path)


def test_legacy_index_checks_frames_and_recovers_source_file(tmp_path: Path) -> None:
    (tmp_path / "case").mkdir()
    Image.new("RGB", (12, 16)).save(tmp_path / FRAME)
    data = {"source_file": str(A), "images": [{"path": FRAME.name}]}
    (tmp_path / MANIFEST).write_text(json.dumps(data))
    index = {
        "version": 1,
        "exit_code": 0,
        "snapshots_requested": [str(A)],
        "manifest_count": 1,
        "manifests": [{"manifest": str(MANIFEST), "snapshot": None, "images": 1}],
    }
    (tmp_path / "manifest_index.json").write_text(json.dumps(index))
    summary = inspect_manifest(tmp_path)
    assert str(A) in summary
    assert "expected frame count unknown" in summary


def test_corrupt_ownership_never_removes_unrelated_output(tmp_path: Path) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    unrelated = tmp_path / "case/other.png"
    unrelated.write_bytes(b"keep")
    manifest = tmp_path / MANIFEST
    data = json.loads(manifest.read_text())
    data["images"].append({"path": str(unrelated)})
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unrelated output"), RenderRun(tmp_path, [A]) as run:
        _render(run)
    assert unrelated.read_bytes() == b"keep"


def test_invalid_recovery_entries_are_rejected_before_cleanup(tmp_path: Path) -> None:
    work = tmp_path / ".quadros-stage-test"
    (work / "new").mkdir(parents=True)
    unrelated = tmp_path / "keep.png"
    unrelated.write_bytes(b"keep")
    stat = unrelated.stat()
    journal = {
        "work": work.name,
        "manifest": str(MANIFEST),
        "files": {unrelated.name: [stat.st_dev, stat.st_ino]},
    }
    (tmp_path / ".quadros-recovery.json").write_text(json.dumps(journal))
    with pytest.raises(ValueError, match="Unrelated output"), RenderRun(tmp_path, [A]):
        pytest.fail("invalid recovery record accepted")
    assert unrelated.read_bytes() == b"keep"


@pytest.mark.parametrize("fail", [True, False])
def test_only_write_full_index_at_start_and_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    from quadros import outputs

    statuses = []
    write = outputs._write_json

    def track(path: Path, data: Mapping[str, object]) -> None:
        if path.name == "manifest_index.json":
            statuses.append(data["status"])
        write(path, data)

    monkeypatch.setattr(outputs, "_write_json", track)
    sources = [Path(f"cube0.f{i:05d}") for i in range(1, 9)]
    try:
        with RenderRun(tmp_path, sources) as run:
            for source in sources:
                if fail and source == sources[-1]:
                    with run.checking(source):
                        raise RuntimeError("interrupted")
                _render(run, source)
    except RuntimeError as error:
        assert fail and str(error) == "interrupted"
    assert statuses == ["pending", "failed" if fail else "success"]
    index = json.loads((tmp_path / "manifest_index.json").read_text())
    assert index["manifest_count"] == len(sources) - int(fail)
    assert index["manifests"][-1]["status"] == statuses[-1]


@pytest.mark.parametrize("legacy", [True, False])
def test_cleanup_rejects_replaced_frame_symlink(tmp_path: Path, legacy: bool) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run, views=("front", "side"))
    if legacy:
        path = tmp_path / MANIFEST
        data = json.loads(path.read_text())
        for record in data["images"]:
            record.pop("path_relative_to_output_root")
        path.write_text(json.dumps(data))
    side = tmp_path / "case/cube0_f00001_side.png"
    original = tmp_path / "case/cube0_f00001_original.png"
    side.rename(original)
    side.symlink_to(original.name)
    before = original.read_bytes()
    with pytest.raises(ValueError, match="Unsafe render destination"), RenderRun(tmp_path, [A]) as run:
        _render(run, views=("front",))
    assert side.is_symlink() and original.read_bytes() == before


@pytest.mark.parametrize("bad_path", [None, 1, "", "   ", "../case/image.png"])
@pytest.mark.parametrize("index", [True, False])
def test_invalid_relative_path_never_falls_back_to_legacy(tmp_path: Path, bad_path: object, index: bool) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    path = tmp_path / ("manifest_index.json" if index else MANIFEST)
    data = json.loads(path.read_text())
    if index:
        data["manifests"][0]["manifest_relative_to_output_root"] = bad_path
    else:
        data["images"][0]["path_relative_to_output_root"] = bad_path
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid relative output path"):
        inspect_manifest(tmp_path)


@pytest.mark.parametrize("relative", [Path("."), Path("manifest_index.json"), MANIFEST])
def test_verification_blocks_concurrent_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: Path) -> None:
    from quadros import manifests

    with RenderRun(tmp_path, [A, B]) as run:
        _render(run, A)
        _render(run, B)

    load = manifests.load_manifest

    def retry(path: Path) -> manifests.Manifest:
        data = load(path)
        with pytest.raises(ValueError, match="reader"), RenderRun(tmp_path, [A, B]):
            pytest.fail("retry was allowed during verification")
        return data

    monkeypatch.setattr(manifests, "load_manifest", retry)
    assert verified_images(tmp_path / relative)


def test_read_only_archive_without_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    (tmp_path / ".quadros.lock").unlink()

    def read_only(root: Path, *, reader: bool) -> None:
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr("quadros.manifests.output_lock", read_only)
    assert verified_images(tmp_path)
    (tmp_path / ".quadros.lock").touch()
    with pytest.raises(OSError):
        verified_images(tmp_path)


def test_concurrent_readers_follow_platform_locking(tmp_path: Path) -> None:
    from quadros.manifests import verified_manifest

    with RenderRun(tmp_path, [A]) as run:
        _render(run)
    with verified_manifest(tmp_path) as (images, _):
        if sys.platform == "win32":
            with pytest.raises(ValueError, match="output busy"):
                verified_images(tmp_path)
        else:
            assert verified_images(tmp_path) == images
    assert verified_images(tmp_path) == images
