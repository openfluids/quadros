# Render benchmarks

## Reproduce a run

On Linux, use the same installed dependencies, graphics backend and thread limits for both versions. From the repository root, activate a virtual environment with Python 3.11–3.14 and make FFmpeg available on your path. Install the checkout, generate the two-snapshot example and run the benchmark.

```bash
python -m pip install -e .
export PYVISTA_OFF_SCREEN=true VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 VTK_SMP_MAX_THREADS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python examples/sample.py "$work/sample"
python benchmarks/render.py "$work"/sample/cube0.f0000[12] > "$work/sample.json"
```

For a 3D velocity snapshot, choose levels inside the field ranges. These commands use the levels and region from the cavity measurements below. Set `snapshot` to your input file.

```bash
python benchmarks/render.py "$snapshot" --iso p=0.1 > "$work/pressure.json"
for mode in off count mass; do
    python benchmarks/render.py "$snapshot" --iso q=5 --average "$mode" > "$work/q-$mode.json"
done
python benchmarks/render.py "$snapshot" --iso lambda2=-1 --average mass \
    --roi=-0.25,0.25,-0.5,0.5,-0.25,0.25 --hd > "$work/lambda2.json"
```

The script fixes the image format to PNG, uses scale 1 and writes temporary frames and a movie outside the input directory. It samples memory immediately after encoding, before checking the output files. Each process warms up once and times three subsequent runs against the same output directory. Increase `--repeat` to check memory over longer runs. JSON includes all timings in seconds, peak resident memory in MiB, PNG and movie sizes, contour counts and PNG digests. The script fails if the expected frame count or PNG digests change across repeats.

## Local results

These measurements compare the 0.1.4 source with the 0.2.0 candidate on one workstation. Each cell under a version gives median render time in milliseconds and the measured range. Wall time includes writing frames and manifests. FFmpeg runs separately. Rates count output images, including downsampled versions.

| Workload | 0.1.4 ms | 0.2.0 ms | Images/s | Peak MiB | PNG bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sample, two snapshots, pressure 0 | 89.8 (88.5–93.6) | 104.1 (100.5–105.5) | 19.2 | 427 | 2,552 |
| Cavity, pressure 0.1 | 78.7 (78.5–81.9) | 83.5 (83.0–88.1) | 12.0 | 442 | 2,733 |
| Cavity, Q 5, per element | 248.5 (247.4–284.0) | 184.3 (183.8–187.7) | 5.43 | 457 | 5,812 |
| Cavity, Q 5, count | 286.5 (277.7–289.0) | 211.2 (210.6–215.8) | 4.73 | 471 | 5,560 |
| Cavity, Q 5, mass | 294.4 (292.3–298.1) | 236.4 (231.8–239.4) | 4.23 | 471 | 5,671 |
| Cavity, λ₂ −1, mass, restricted region, two sizes | 215.4 (211.2–235.5) | 205.2 (203.5–222.3) | 9.75 | 544 | 36,683 |

The sample uses one element with 5³ nodes per snapshot. The cavity case uses one single-precision snapshot with 1,000 elements and 6³ nodes per element. The cavity data is external. Both versions used the same isometric camera, a 0.05-unit cube for compatibility with the older renderer, no annotations, and a 320 × 180 image. The last row also saves 1280 × 720. The averaging margin was 0.05. FFmpeg encoded the small images only.

Profiling full-domain Q with mass weighting identified repeated component-wise differentiation as the main cost. Evaluating all three components together reduced the median averaging stage from 185.7 to 122.6 ms within the candidate. The resulting gradient arrays matched exactly on all 1,000 elements. All eight output PNGs and all contour counts matched 0.1.4. The Q measurements show a 20–26% reduction in render time. The pressure runs took longer, and the λ₂ timing ranges overlap.

| Candidate stage, median ms | Cavity pressure | Q, mass | λ₂, restricted |
| --- | ---: | ---: | ---: |
| Read snapshot | 17.2 | 15.9 | 16.4 |
| Compute and average gradients | — | 122.6 | 55.5 |
| Extract contours | 17.5 | 48.7 | 35.3 |
| Draw view | 38.8 | 36.7 | 59.7 |
| Resize and save PNGs | 1.1 | 1.3 | 21.8 |
| Encode with FFmpeg | 43.1 | 42.8 | 43.0 |

Without averaging, per-element differentiation falls inside contour extraction. In a separate 20-repeat mass-weighted Q run, resident memory after render and encoding was 457 MiB on the first measured iteration, 472 MiB on the fourth and 473 MiB on the last. Peak memory covers the Python process, excluding FFmpeg. Longer series, larger meshes, a GPU or a cluster filesystem can change these results substantially.

**Environment.** Linux, Ryzen 9 9900X, 30 GiB usable RAM, EGL with Mesa 26.3.1 llvmpipe, Python 3.13.18, NumPy 2.5.1, pymech 2.0.1, PyVista 0.49.2, VTK 9.7.2, Pillow 13.0.0 and FFmpeg 9.1. The commands above set the thread limits.

## Shared-node averaging memory

A separate test isolated `average_velocity_gradients` without rendering. It compared the original all-component reduction with one that stores weights only for shared nodes and reduces one tensor component at a time. Each number is median peak process RSS in MiB across three fresh Linux processes, including the mesh, VTK and the gradient cache.

| Mesh | Weight | All components | One component at a time |
| --- | --- | ---: | ---: |
| Cavity, 1,000 elements | Count | 320.0 | 298.5 |
| Cavity, 1,000 elements | Mass | 319.3 | 298.2 |
| Cartesian, 8,000 elements | Count | 668.8 | 476.9 |
| Cartesian, 8,000 elements | Mass | 668.4 | 476.6 |

The Cartesian mesh used 20 × 20 × 20 unit cubes with 6³ GLL nodes each, or 1,728,000 nodes counting shared copies. Both meshes used a matching tolerance of 0.00001. For each mesh and weight, the cached gradients matched byte for byte.
