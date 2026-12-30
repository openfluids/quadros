from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quadros import cli, encode, render


def test_parser_exposes_expected_commands() -> None:
    parser = cli.build_parser()
    actions = [action for action in parser._actions if action.dest == "command"]
    assert actions[0].choices is not None
    choices = set(actions[0].choices)
    assert {"doctor", "render", "render-many", "inspect", "encode", "extract-camera"} <= choices


def test_doctor_runs_and_reports_every_check(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0
    for check in ("pyvista", "vtk", "ffmpeg", "pymech"):
        assert check in out, f"doctor did not report {check}"


def test_doctor_accepts_the_ffmpeg_the_encoder_would_actually_use(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(encode, "_resolve_ffmpeg", lambda: "/venv/lib/imageio_ffmpeg/ffmpeg")

    rc = cli.doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert "ffmpeg: ok" in out, out
    assert rc == 0


def test_doctor_reports_ffmpeg_missing_when_nothing_can_supply_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _no_ffmpeg() -> str:
        raise RuntimeError("no ffmpeg found")

    monkeypatch.setattr(encode, "_resolve_ffmpeg", _no_ffmpeg)

    rc = cli.doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert "ffmpeg: missing" in out, out
    assert rc == 1
    assert cli.doctor(argparse.Namespace(render_only=True)) == 0


def test_has_pymech_reports_false_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib.util, "find_spec", _missing)
    assert cli._has_pymech() is False


def test_resolve_ffmpeg_prefers_the_bundled_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(get_ffmpeg_exe=lambda: "/venv/bundled/ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    monkeypatch.setattr(shutil, "which", lambda _n: "/usr/bin/ffmpeg")

    assert encode._resolve_ffmpeg() == "/venv/bundled/ffmpeg"


def test_resolve_ffmpeg_falls_back_to_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setattr(shutil, "which", lambda _n: "/usr/bin/ffmpeg")
    assert encode._resolve_ffmpeg() == "/usr/bin/ffmpeg"


def test_resolve_ffmpeg_raises_an_actionable_error_when_nothing_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setattr(shutil, "which", lambda _n: None)
    with pytest.raises(RuntimeError, match="imageio-ffmpeg"):
        encode._resolve_ffmpeg()


def test_render_snapshots_refuses_an_empty_snapshot_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no snapshots matched"):
        render.render_snapshots([], None, tmp_path / "out")
