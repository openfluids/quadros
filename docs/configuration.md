# Scenes and output

Start with [a single pressure contour](../examples/basic.json) or [a two-layer composition](../examples/vortex.json). A configuration contains a single scene at the top level or a `scenes` array. Put field, camera selection and resolution inside each scene when using the array.

```json
{
  "body": "none",
  "field_aliases": {"omR": "s01"},
  "scenes": [
    {
      "name": "wake",
      "iso_specs": ["omR=0.25", "p=0.1"],
      "views": ["side", "iso"],
      "resolutions": ["hd", "fullhd"],
      "roi": "none"
    }
  ]
}
```

This example needs pressure and at least one passive scalar. The eight images per snapshot come from two contours, two views and two resolutions. With `--check` Quadros checks every configured alias before loading the volume. Requested fields are always checked. An absent NekStab omega-R payload requires a case rebuild with `ifvox = .true.` and `mks <CASE>` before regenerating snapshots.

With a single top-level `field` and `iso`, the default is one isometric view at 1920 × 1080. The same applies to `--field` and `--iso` without a config file. Legacy `iso_specs` and `scenes` keep their six views and three resolutions unless you specify them.

Quadros rejects duplicate and unknown configuration keys. For example, `scenes[0].vews` suggests `views` in the first scene. Field alias names and color map keys remain user-defined.

## Fields and appearance

- Use `field` and `iso` for a single scalar, or `iso_specs` for several. `"u=+-0.1"` requests both signs. A composition overlays multiple specs in one frame. Set `"iso_specs": []` at scene level when only the composition should render.
- Choose `u`, `v`, `w`, `p`, `temp`, `s01` through `s99`, `speed` or a [derived vortex scalar](numerics.md). Use `scal0` for the first zero-based scalar array. Inspect an existing snapshot manifest's `available_fields` and `renderable_fields` for exact names.
- `iso_colors` and `iso_opacities` map field names to colors and opacities from 0 to 1. Add a sign to the field name to style positive and negative levels separately. The keys use resolved field names.
- `body` accepts `cube`, `sphere`, `none` or `auto`. Auto looks for a separate word in the filename or case directory, ignoring case and allowing trailing digits. It recognizes `sphere0.f00001` and `cube/200/wake.f00001` but ignores `atmosphere`. If both names appear, choose one explicitly with `--body` or `body`. Position and size come from `settings.body_center` and `settings.body_diameter`.
- `roi` selects whole elements whose bounds intersect the region. Use `"none"` for the full mesh or `"xmin,xmax,ymin,ymax,zmin,zmax"` with numeric limits. Automatic selection uses the full mesh without a body. For a cube or sphere it spans 1.5 diameters upstream, 12 downstream and 4 either side of the center in y and z.
- `resolution` accepts a width and height pair such as `[640, 480]`. `resolutions` accepts preset names including `hd`, `fullhd`, `2k`, `4k` and `custom`. Quadros renders the largest size of each aspect ratio and downsamples the others. Presets starting at 2560 × 1440 normally use subdirectories.
- The `settings` object accepts the typed [render settings](settings.md), including `background`, `annotation`, `anti_aliasing` and `image_format`. The reference lists defaults and environment variables. Choose PNG for lossless output. Numerical fields are calculated before any surface smoothing.

## Cameras

Built-in views include `top`, `side`, `front`, `iso`, `side_iso_left` and `side_iso_right`. To reuse a ParaView camera, run `quadros extract-camera state.pvsm --out camera.json`. In the render JSON, set `"camera_file": "camera.json"` and include a key from `camera_views` in `views`. Relative camera paths resolve beside the render configuration. A `.pvsm` file can also be loaded directly. The export reads camera settings only.

## Verification and movies

A recursive pattern such as `quadros render 'runs/**/wake.f*' --field p --iso 0.25 --out frames` searches every level under `runs`.

The output root contains `manifest_index.json`. Its status stays `pending` throughout the run. Quadros writes snapshot counts to the index when the batch finishes or reports an error. If the process is killed, inspect individual snapshot manifests for completed work. Per-case directories hold one manifest, event log and text log per snapshot plus images.

Inspection and manifest-based encoding normally hold a lock until they finish. On Linux, several readers can run together. On Windows, run one operation at a time per output directory. If an older archive has no `.quadros.lock` and is read-only, Quadros can read it without locking. Keep the archive unchanged during inspection or encoding.

A writer reserves the output root, checks the batch headers and destinations, stages each snapshot, decodes its images and then publishes the set. A failed batch can contain completed snapshots. Earlier completed snapshots remain available. The next writer recovers an interrupted file replacement on filesystems supporting the required locks and renames.

`quadros inspect` accepts a directory, an index or an individual snapshot manifest. For a failed attempt inspect the directory first. An older individual manifest may describe a previous successful run. Verification checks identities, counts, paths, image decoding, dimensions and byte sizes. It cannot establish physical correctness.

Missing contours fail by default. Use `"skip_missing_iso": true` only when a contour may legitimately disappear. Inspection reports skips. A snapshot with zero frames always fails.

To select one series from the example at the top of this page, run

```bash
quadros encode case/quadros --scene wake --field p --value 0.1 --view iso --resolution hd --out wake.mp4
```

Use `--composition NAME` in place of field and value for a composition. The encoder sorts by simulation step, falling back to time when needed. It rejects duplicate steps, ambiguous selection, missing selected frames and mixed dimensions. Constant FPS controls playback speed. It does not resample uneven simulation times. For a standalone image folder, `quadros encode --frames frames --glob '*.png' --out movie.mp4` uses filename order and bypasses manifest checks.
