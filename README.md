![quadros banner](https://raw.githubusercontent.com/openfluids/quadros/main/assets/readme-banner-v1.jpg)

[![CI](https://github.com/openfluids/quadros/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/openfluids/quadros/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/quadros.svg)](https://pypi.org/project/quadros/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fopenfluids%2Fquadros%2Fmain%2Fpyproject.toml&label=python)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`quadros` is a Python CLI package for rendering snapshots into checked frame sets and videos. It can run locally, over SSH, inside containers, or from scheduler jobs without copying scripts into case directories. Nek5000 is the format with dedicated support; other VTK-readable formats are supported via PyVista.

## Features

- Render one snapshot or a globbed case directory of snapshots (Nek5000 with dedicated support).
- Keep JSON render configs compatible with the original `auto_snp` workflow.
- Write manifests, logs, events, frames, and encoded movies under a run output directory.
- Inspect render manifests before deleting dense snapshots.
- Extract camera settings from ParaView `.pvsm` state files.
- Gate NekStab omega-R renders with explicit field aliases and a rebuild hint.

## Install

### With `uv` (recommended for local development)

```bash
git clone https://github.com/openfluids/quadros.git
cd quadros
uv venv .venv
. .venv/bin/activate
uv pip install -e .
quadros doctor
```

For development tools and tests:

```bash
uv pip install -e . --group dev
python -m pytest
```

### With standard `venv` + `pip`

```bash
git clone https://github.com/openfluids/quadros.git
cd quadros
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
quadros doctor
```

For development tools and tests:

```bash
python -m pip install -e . pytest build twine
python -m pytest
```

For a cluster/native rendering setup, see `docs/native-stack.md`.

## CLI

```bash
quadros doctor
quadros render snapshot.f00001 --config configs/render_scenes_example.json
quadros render-many --case-dir /path/to/case --pattern 'sphere0.f*' --config render.json
quadros inspect manifest.json
quadros encode --frames frames/ --out movies/movie.mp4
quadros extract-camera qp_comp.pvsm --out camera.json
```

By default, render outputs are written in loco under `SNAPSHOT_PARENT/quadros` for `render` and `CASE_DIR/quadros` for `render-many`. Use `--out` only when you intentionally want a different output root.

`--check` enables an omega-R preflight gate for configs that declare `field_aliases` for `omR*`/omega fields. If the configured payload is absent, the command points the operator to rebuild the NekStab case with `ifvox = .true.` and `mks <CASE>`.

### Smooth vortex fields across Nek5000 element faces

Install the Nek5000 extra with `uv sync --extra nek5000`. By default, each
element computes its own velocity gradient. To average the gradients at shared
Gauss–Lobatto–Legendre nodes before computing vorticity, Q or lambda2, run

```bash
NEK_GRADIENT_AVERAGE=1 NEK_GRADIENT_AVERAGE_WEIGHT=mass NEK_ISO_SPECS='q=0.1' \
  uv run --extra nek5000 quadros render sphere0.f00001
```

- `NEK_GRADIENT_AVERAGE_WEIGHT` defaults to `count` for an arithmetic mean.
  Use `mass` to weight each contribution by the local GLL quadrature mass.
- `NEK_GRADIENT_AVERAGE_TOLERANCE` is a positive distance in mesh coordinates
  (default `1e-5`). Keep it smaller than the spacing between distinct nodes.
  Matching uses position, so coincident surfaces must be physically connected.
- `NEK_GRADIENT_AVERAGE_MARGIN` expands the bounding box of the vortex scenes
  by a nonnegative distance on each side (default `1.0`). An unrestricted
  vortex scene includes the full mesh.

This option applies to three-dimensional elements of the same order. It leaves
the stored velocity and pressure untouched. The snapshot manifest records
the settings and shared-node count under `render_quality`.

## Package layout

- `src/quadros/` — importable package and public CLI entrypoint.
- `configs/` — JSON render config examples compatible with the original workflow.
- `slurm/render_snapshots.sbatch` — generic Slurm starter template; copy it and add cluster-specific account, partition, module, or container directives as needed.
- `tests/` — packaging and CLI smoke tests.
- `docs/` — native-stack notes and operating guidance.

## Validation

```bash
python -m compileall src tests
python -m quadros --help
quadros doctor
```

## Disclaimer

This software is provided "as is", without warranty of any kind. To the extent
permitted by law, the authors and contributors are not liable for any damage, loss
or claim arising from its use or misuse. You are responsible for how you use it and
for following the laws and rules that apply to you. The full terms are in
[LICENSE](LICENSE).

This is research software. It has not been validated for engineering design,
certification or safety-critical use. Check its results independently before you
rely on them.
