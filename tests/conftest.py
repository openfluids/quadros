import runpy
from pathlib import Path

import pytest


@pytest.fixture
def nek_case(tmp_path: Path) -> Path:
    pytest.importorskip("pymech")
    folder = tmp_path / "case"
    sample = Path(__file__).resolve().parents[1] / "examples/sample.py"
    runpy.run_path(str(sample))["write_sample"](folder)
    return folder
