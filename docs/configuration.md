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

## Fields and appearance

- Use `field` and `iso` for a single scalar, or `iso_specs` for several. `"u=+-0.1"` requests both signs. A composition overlays multiple specs in one frame. Set `"iso_specs": []` at scene level when only the composition should render.
- Choose `u`, `v`, `w`, `p`, `temp`, `s01` through `s99`, `speed` or a [derived vortex scalar](numerics.md). Use `scal0` for the first zero-based scalar array. Inspect an existing snapshot manifest's `available_fields` and `renderable_fields` for exact names.
- `iso_colors` and `iso_opacities` map field names to colors and opacities from 0 to 1. Add a sign to the field name to style positive and negative levels separately. The keys use resolved field names.
- `body` accepts `cube`, `sphere`, `none` or `auto`. Auto uses cube or sphere when that word occurs in the input path. Use an explicit choice for ambiguous names. Position and size come from `settings.body_center` and `settings.body_diameter`.
- `roi` selects whole elements whose bounds intersect the region. Use `"none"` for the full mesh or `"xmin,xmax,ymin,ymax,zmin,zmax"` with numeric limits. Automatic selection uses the full mesh without a body. For a cube or sphere it spans 1.5 diameters upstream, 12 downstream and 4 either side of the center in y and z.
- `resolution` accepts a width and height pair such as `[640, 480]`. `resolutions` accepts preset names including `hd`, `fullhd`, `2k`, `4k` and `custom`. Quadros renders the largest size of each aspect ratio and downsamples the others. Presets starting at 2560 × 1440 normally use subdirectories.
- The `settings` object accepts the typed [render settings](../src/quadros/config.py), including `background`, `annotation`, `anti_aliasing` and `image_format`. Its declarations list defaults and corresponding environment names. Choose PNG for lossless output. Numerical fields are calculated before any surface smoothing.

## Cameras

Built-in views include `top`, `side`, `front`, `iso`, `side_iso_left` and `side_iso_right`. To reuse a ParaView camera, run `quadros extract-camera state.pvsm --out camera.json`. In the render JSON, set `"camera_file": "camera.json"` and include a key from `camera_views` in `views`. Relative camera paths resolve beside the render configuration. A `.pvsm` file can also be loaded directly. The export reads camera settings only.

## Verification and movies

The output root contains `manifest_index.json`. Per-case directories hold one manifest, event log and text log per snapshot plus images. A writer reserves the output root, checks the batch headers and destinations, stages each snapshot, decodes its images and then publishes the set. A failed batch can contain completed snapshots. Earlier completed snapshots remain available. The next writer recovers an interrupted file replacement on filesystems supporting the required locks and renames.

`quadros inspect` accepts a directory, an index or an individual snapshot manifest. For a failed attempt inspect the directory first. An older individual manifest may describe a previous successful run. Verification checks identities, counts, paths, image decoding, dimensions and byte sizes. It cannot establish physical correctness.

Missing contours fail by default. Use `"skip_missing_iso": true` only when a contour may legitimately disappear. Inspection reports skips. A snapshot with zero frames always fails.

To select one series from the example at the top of this page, run

```bash
quadros encode case/quadros --scene wake --field p --value 0.1 --view iso --resolution hd --out wake.mp4
```

Use `--composition NAME` in place of field and value for a composition. The encoder sorts by simulation step, falling back to time when needed. It rejects duplicate steps, ambiguous selection, missing selected frames and mixed dimensions. Constant FPS controls playback speed. It does not resample uneven simulation times. For a standalone image folder, `quadros encode --frames frames --glob '*.png' --out movie.mp4` uses filename order and bypasses manifest checks.
