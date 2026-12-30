from __future__ import annotations

from quadros.cli import build_parser


def test_parser_exposes_expected_commands() -> None:
    parser = build_parser()
    actions = [action for action in parser._actions if action.dest == "command"]
    choices = set(actions[0].choices)
    assert {"doctor", "render", "render-many", "inspect", "encode", "extract-camera"} <= choices


def test_doctor_runs_and_reports_every_check(capsys) -> None:
    import argparse

    from quadros.cli import doctor

    rc = doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0
    for check in ("pyvista", "vtk", "ffmpeg", "pymech"):
        assert check in out, f"doctor did not report {check}"


def test_doctor_accepts_the_ffmpeg_the_encoder_would_actually_use(monkeypatch, capsys) -> None:
    import argparse

    from quadros import cli, encode

    monkeypatch.setattr(encode, "_resolve_ffmpeg", lambda: "/venv/lib/imageio_ffmpeg/ffmpeg")

    rc = cli.doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert "ffmpeg: ok" in out, out
    assert rc == 0


def test_doctor_reports_ffmpeg_missing_when_nothing_can_supply_it(monkeypatch, capsys) -> None:
    import argparse

    from quadros import cli, encode

    def _no_ffmpeg() -> str:
        raise RuntimeError("no ffmpeg found")

    monkeypatch.setattr(encode, "_resolve_ffmpeg", _no_ffmpeg)

    rc = cli.doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert "ffmpeg: missing" in out, out
    assert rc == 1
    assert cli.doctor(argparse.Namespace(render_only=True)) == 0


def test_has_pymech_reports_false_when_absent(monkeypatch) -> None:
    import importlib.util

    from quadros import cli

    def _missing(name, *a, **k):
        if name.startswith("pymech"):
            raise ModuleNotFoundError(name)
        return importlib.util.find_spec(name, *a, **k)

    monkeypatch.setattr(cli.importlib.util, "find_spec", _missing)
    assert cli._has_pymech() is False


def test_resolve_ffmpeg_prefers_the_bundled_binary(monkeypatch) -> None:
    import sys
    import types

    from quadros import encode

    fake = types.ModuleType("imageio_ffmpeg")
    fake.get_ffmpeg_exe = lambda: "/venv/bundled/ffmpeg"
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    monkeypatch.setattr(encode.shutil, "which", lambda _n: "/usr/bin/ffmpeg")

    assert encode._resolve_ffmpeg() == "/venv/bundled/ffmpeg"


def test_resolve_ffmpeg_falls_back_to_path(monkeypatch) -> None:
    import builtins
    import sys

    from quadros import encode

    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    real_import = builtins.__import__

    def no_imageio(name, *a, **k):
        if name == "imageio_ffmpeg":
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_imageio)
    monkeypatch.setattr(encode.shutil, "which", lambda _n: "/usr/bin/ffmpeg")
    assert encode._resolve_ffmpeg() == "/usr/bin/ffmpeg"


def test_resolve_ffmpeg_raises_a_actionable_error_when_nothing_is_available(monkeypatch) -> None:
    import builtins

    import pytest

    from quadros import encode

    real_import = builtins.__import__

    def no_imageio(name, *a, **k):
        if name == "imageio_ffmpeg":
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_imageio)
    monkeypatch.setattr(encode.shutil, "which", lambda _n: None)
    with pytest.raises(RuntimeError, match="imageio-ffmpeg"):
        encode._resolve_ffmpeg()


def test_render_snapshots_refuses_an_empty_snapshot_list(tmp_path) -> None:
    import pytest

    from quadros import render

    with pytest.raises(ValueError, match="no snapshots matched"):
        render.render_snapshots([], None, tmp_path / "out")
