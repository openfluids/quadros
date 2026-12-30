# Headless rendering and Slurm

Install Quadros in a Python 3.11–3.14 environment visible on the compute node. A source checkout provides the examples and the [batch script](../slurm/render_snapshots.sbatch). Add the account, partition and environment setup required at your site.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
export PYVISTA_OFF_SCREEN=true
quadros doctor --render-only
```

The offscreen check draws a small sphere. If it fails, check the site's OpenGL, EGL or virtual-display setup. A login node can have a different rendering backend from a compute node. FFmpeg is required only for movie encoding.

## Submit a small case

Run these commands from the checkout in the activated environment. Slurm opens its log files before starting the script, so the submission directory must already contain `quadros-slurm/`.

```bash
python examples/sample.py case
mkdir -p quadros-slurm
export CASE_DIR="$PWD/case"
export RENDER_CONFIG="$PWD/examples/basic.json"
export QUADROS_BIN="$(command -v quadros)"
sbatch --wait slurm/render_snapshots.sbatch
quadros inspect "$CASE_DIR/quadros"
```

The script uses Bash and the exported environment. Load modules explicitly if your scheduler does not inherit the submission environment. Run `bash slurm/render_snapshots.sbatch` to exercise the same commands locally.

For production data, set `CASE_DIR` and `RENDER_CONFIG` to absolute paths. The default pattern matches exactly five digits after `.f`. Narrow it with `SNAPSHOT_PATTERN`, change the output directory with `OUT_DIR`, or set `QUADROS_RENDER_CHECK=1` to validate every field alias. Use different output roots for concurrent jobs.

Plan disk space for the current snapshot's staged images and the previous successful set. Recheck `manifest_index.json` after cancellation. Retry with the same output root to recover interrupted publication. Verify file locking and rename behavior on a new cluster filesystem before relying on recovery.

A single-node local Slurm test rendered and verified two example snapshots. A separate cavity run preserved the previous PNG across a failed contour and reproduced its checksum on retry. Multi-node storage and power-loss recovery remain untested.
