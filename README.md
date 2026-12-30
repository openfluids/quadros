# Quadros

Render Nek5000 snapshots as isosurfaces, check the resulting frames and encode a movie. Quadros reads single-file snapshots with embedded mesh coordinates and uses PyVista for offscreen rendering.

![Isosurfaces of positive and negative Q in a synthetic ABC flow](https://raw.githubusercontent.com/openfluids/quadros/main/assets/abc-flow.png)

The first frame of the example below shows Q = +0.86 in coral and Q = −0.86 in teal.

## Render two snapshots

From a checkout with Python 3.11–3.14 and FFmpeg on your path, run the following commands in a virtual environment.

```bash
python -m pip install .
quadros doctor
python examples/vortex.py case
quadros render 'case/vortex0.f*' --config examples/vortex.json
quadros inspect case/quadros
quadros encode case/quadros --fps 2 --out case/vortex.mp4
```

The generator writes two small synthetic snapshots into a fresh `case` directory. Inspection should end with `verified images: 2`. The movie lasts one second. A render-only machine can use `quadros doctor --render-only` without FFmpeg.

## Use your own data

```bash
quadros render wake.f00001 --field q --iso 0.1 --body none
```

Choose a value inside the range of your field. This command defaults to one isometric image at 1920 × 1080. Use [a configuration file](examples/basic.json) to change the view or image size. Quote patterns so Quadros receives the whole series. By default the output directory is `quadros/` beside the snapshots. Use `--out` to keep separate runs.

A failed retry leaves the last good frames in place. The directory index reports the latest attempt. Inspection checks file integrity and completeness against recorded expectations. Keep the original snapshots for scientific verification and future renders.

- [Scenes, cameras and movie selection](docs/configuration.md)
- [Vorticity, Q, λ₂ and gradient averaging](docs/numerics.md)
- [Upgrading from 0.1.4](docs/migration.md) and [release history](CHANGELOG.md)
- [Headless rendering and Slurm](docs/hpc-install.md)
- [Benchmark results](docs/performance.md)

Quadros is research software distributed under the [Apache 2.0 license](LICENSE). Validate numerical results independently before relying on them for engineering decisions.
