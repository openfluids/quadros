"""Field checks on real Nek headers, scalar arrays and isosurfaces."""

import json
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import pyvista as pv

from quadros.config import Settings, parse_iso_specs, scene_from_dict
from quadros.fields import (
    assert_expected_fields,
    available_field_codes,
    available_field_names,
    canonical_field_name,
    check_aliases,
    field_names,
    renderable_field_names,
    scalar_values,
)
from quadros.nek import is_nek_format, read_header, read_snapshot
from quadros.surfaces import extract_isosurfaces_for_field


def test_scalar_names_in_header_and_arrays(nek_case: Path) -> None:
    path = nek_case / "cube0.f00001"
    data = read_snapshot(path)
    assert available_field_codes(path) == {"mesh": 3, "velocity": 3, "pressure": 1, "s01": 1, "s02": 1}
    names = available_field_names(data)
    assert names == field_names(read_header(path).nb_vars) == ("u", "v", "w", "p", "scal0", "scal1")
    elem = data.elem[0]
    for label in ("s01", "scal0", "s0"):
        np.testing.assert_array_equal(scalar_values(elem, label), elem.pos[0])
    for label in ("s02", "scal1", "s1"):
        np.testing.assert_array_equal(scalar_values(elem, label), elem.pos[1])
    assert canonical_field_name("s99") == "scal98"
    with pytest.raises(ValueError, match="2 scalars"):
        scalar_values(elem, "s03")
    with pytest.raises(ValueError, match="s01"):
        canonical_field_name("s00")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_contour_rejects_nonfinite_pressure(nek_case: Path, bad: float) -> None:
    data = read_snapshot(nek_case / "cube0.f00001")
    data.elem[0].pres[0, 0, 0, 0] = bad
    settings = Settings(skip_missing_iso=True)
    scene = scene_from_dict({"roi": "none"}, settings)
    specs = parse_iso_specs("p=0", ("p",))
    with pytest.raises(ValueError, match="Field 'p' contains non-finite values"):
        extract_isosurfaces_for_field(data, list(specs), scene, settings)


@pytest.mark.parametrize("roi", ["none", "2,3,2,3,2,3"])
def test_invalid_coordinates_fail_before_roi_filtering(nek_case: Path, roi: str) -> None:
    data = read_snapshot(nek_case / "cube0.f00001")
    data.elem[0].pos[1, 0, 0, 0] = np.nan
    settings = Settings(skip_missing_iso=True)
    scene = scene_from_dict({"roi": roi}, settings)
    specs = parse_iso_specs("p=0", ("p",))
    with pytest.raises(ValueError, match="non-finite coordinates"):
        extract_isosurfaces_for_field(data, list(specs), scene, settings)


def test_pressure_only_snapshot_does_not_expose_zero_velocity(tmp_path: Path) -> None:
    pymech = pytest.importorskip("pymech.core")
    from pymech.neksuite import writenek

    path = tmp_path / "pressure.f00001"
    data = pymech.HexaData(3, 1, [3, 3, 3], [3, 0, 1, 0, 0])
    data.wdsz, data.endian, data.time, data.istep = 8, "little", 0, 1
    writenek(str(path), data)
    names = available_field_names(read_snapshot(path))
    assert names == renderable_field_names(names) == ("p",)
    with pytest.raises(ValueError, match="velocity"):
        parse_iso_specs("q=0.1", names)


def test_temperature_and_passive_scalars_are_distinct() -> None:
    names = field_names((3, 0, 0, 1, 1))
    specs = parse_iso_specs("t=0;omR=1", names, aliases={"omr": "s01"})
    assert [(s.requested_field, s.field) for s in specs] == [("t", "temp"), ("omR", "scal0")]


@pytest.mark.parametrize(
    "aliases",
    [
        {"q": "s01"},
        {"s01": "s02"},
        {"omR-x": "s01", "omR_x": "s02"},
        {"omR": "velocity"},
        {"omR": ""},
        {"omR": 1},
        ["s01"],
    ],
)
def test_invalid_or_ambiguous_aliases(aliases: dict[str, str | int] | list[str]) -> None:
    with pytest.raises(ValueError, match="alias"):
        parse_iso_specs("omR=0", ("u", "v", "w", "scal0", "scal1"), aliases=cast(dict[str, str], aliases))


def test_alias_missing_before_or_during_render(nek_case: Path) -> None:
    snapshot = nek_case / "cube0.f00001"
    config = nek_case / "scene.json"
    aliases = {"omR": "s03"}
    config.write_text(json.dumps({"field_aliases": aliases}))
    with pytest.raises(ValueError, match="ifvox"):
        assert_expected_fields(snapshot, config)
    with pytest.raises(ValueError, match="ifvox"):
        parse_iso_specs("omR=0", available_field_names(read_snapshot(snapshot)), aliases=aliases)
    with pytest.raises(ValueError, match="scal2"):
        check_aliases(snapshot, {"dye": "scal2"})


def test_unsupported_format_and_invalid_suffix(tmp_path: Path) -> None:
    path = tmp_path / "cube.vtu"
    pv.ImageData(dimensions=(4, 4, 4)).cast_to_unstructured_grid().save(path)
    with pytest.raises(ValueError, match="Unsupported snapshot"):
        read_snapshot(path)
    assert is_nek_format(Path("cube0.f12345"))
    for name in ("cube0.f12345.log", "cube0.f1234", "cube0.f123456"):
        assert not is_nek_format(Path(name))


def test_truncated_snapshot(nek_case: Path) -> None:
    path = nek_case / "cube0.f00001"
    path.write_bytes(path.read_bytes()[:136])
    with pytest.raises(ValueError, match="Truncated"):
        read_snapshot(path)


def test_missing_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pymech.neksuite.field", None)
    with pytest.raises(RuntimeError, match=r"quadros\[nek5000\]"):
        read_snapshot(Path("cube0.f00001"))


def test_checked_alias_render_and_composition(nek_case: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sample stores s01=x and s02=y, so the resulting planes are perpendicular."""
    from quadros.render import render_snapshots

    monkeypatch.setenv("PYVISTA_WINDOW_WIDTH", "160")
    monkeypatch.setenv("PYVISTA_WINDOW_HEIGHT", "128")
    cfg = nek_case / "scene.json"
    out = nek_case / "frames"
    scene = {
        "name": "scalars",
        "roi": "none",
        "iso_specs": ["omR=0.25"],
        "compositions": ["pair:omR=0.25;s02=0.25"],
        "views": ["iso"],
        "resolutions": ["custom"],
    }
    cfg.write_text(json.dumps({"field_aliases": {"omR": "s01"}, "scenes": [scene]}))
    assert render_snapshots([nek_case / "cube0.f00001"], cfg, out, check=True) == 0
    manifest = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
    contours = {c["requested_field"]: c for c in manifest["isocontours"]}
    assert contours["omR"]["field"] == "scal0"
    assert contours["s02"]["field"] == "scal1"
    assert contours["omR"]["bounds"] == pytest.approx([0.25, 0.25, -1, 1, -1, 1], rel=1e-6, abs=1e-12)
    assert contours["s02"]["bounds"] == pytest.approx([-1, 1, 0.25, 0.25, -1, 1], rel=1e-6, abs=1e-12)
    assert len(manifest["images"]) == 2
    composition = next(image for image in manifest["images"] if image["composition_name"] == "pair")
    assert [layer["field"] for layer in composition["layers"]] == ["scal0", "scal1"]


def test_checked_cli_alias_matches_direct_scalar(nek_case: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from quadros.cli import main

    source = nek_case / "cube0.f00001"
    cfg = nek_case / "alias.json"
    cfg.write_text(
        json.dumps(
            {
                "field_aliases": {"omR": "s01"},
                "views": ["iso"],
                "resolution": [160, 128],
                "roi": "none",
            }
        )
    )
    bounds = []
    command = ["render", str(source), "--config", str(cfg), "--iso", "0.25", "--check"]
    for name in ("omR", "scal0", "scal1"):
        out = nek_case / name
        assert main([*command, "--field", name, "--out", str(out)]) == 0
        record = json.loads(next(out.rglob("*_render_manifest.json")).read_text())
        bounds.append(record["isocontours"][0]["bounds"])
    assert bounds[0] == bounds[1] != bounds[2]
    cfg.write_text(json.dumps({"field_aliases": {"omR": "s03"}, "field": "p", "iso": 0.25}))
    assert main(["render", str(source), "--config", str(cfg), "--check"]) != 0
    assert "ifvox" in capsys.readouterr().err


def test_double_digit_scalar_migration() -> None:
    assert canonical_field_name("s10") == "scal9"
    assert canonical_field_name("scal10") == "scal10"
