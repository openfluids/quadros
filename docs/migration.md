# Moving from 0.1.4 to 0.2.0

Review scalar numbering and missing-contour behavior before rerunning an existing series. Keep a copy of the original configuration and compare one snapshot first.

| Existing use | Behavior in 0.2.0 |
| --- | --- |
| `pip install 'quadros[nek5000]'` | Still accepted. The base installation includes pymech. Only single-file Nek snapshots with mesh coordinates are supported as render inputs. |
| `render-many --case-dir CASE --pattern PATTERN` | Still supported. `render 'CASE/cube0.f*'` also accepts a quoted pattern. Choose `--out` when matching across directories. |
| `--check` | Validates unused aliases too. Requested fields are validated during every render. |
| `s01` through `s99` | One-based Nek header numbering. `s01` means `scal0`. **Old `s10` addressed `scal10`. Change it to `scal10` to retain the eleventh array.** Apply the same rule to old two-digit short names through `s99`. |
| `s0` through `s9` and `scalN` | Zero-based as before. Prefer `scalN` for explicit array indices. `s00` is rejected. |
| High-precision or very small isovalues | Filenames now preserve the exact isovalue and exponent sign. Use the manifest for frame paths. |
| A missing contour | Fails by default. Use `skip_missing_iso` explicitly to allow partial scenes. An unknown field or zero images still fails. |
| `NEK_OBJECT=auto` | Auto checks the snapshot and case directory for distinct `cube` or `sphere` names, including numeric suffixes. Check paths that previously relied on substrings or a distant parent. Set `--body cube`, `--body sphere` or `--body none` explicitly to override detection. |
| Old scene lists and compositions | Retained. Place scene keys inside `scenes` or use a single top-level scene. Fix unknown and duplicate JSON keys before rendering. Duplicate output paths fail before drawing. |
| `extract-camera` | Writes only the requested JSON file. Direct and exported views support registered names and numeric proxy IDs. |
| `inspect manifest.json` | Also accepts a directory. Checks real files, identifies the source and reports a nonzero exit on errors. Old manifests lack proof of the intended number of frames. |
| `manifest_index.json` | Version 2 describes only the latest attempt. The index stays pending until the batch ends. Check `status` and `exit_code` before reading per-snapshot entries. Paths relative to the output directory survive moving the whole tree. |
| `encode --frames DIR` | Keeps filename ordering. Pass the render directory as a positional argument to select and verify one time series. |
| Old ParaView states and case configs | The original files remain in the [0.1.4 source tree](https://github.com/openfluids/quadros/tree/v0.1.4). For new renders, start with [the examples](../examples/) or [import a camera](configuration.md#cameras) from your own state. |

The text log lists output paths relative to the output directory. The JSON event log contains `timer_start` and `timer_done` events. For image metadata, use the snapshot manifest's `images` array.

## Setting precedence

Explicit CLI options override corresponding JSON fields. Scene values override defaults in `settings`. JSON values override environment defaults. Existing `NEK_*` and `PYVISTA_*` variables are read anew for each call. In particular, `NEK_RENDER_CONFIG` still supplies a config if `--config` is omitted. Relative camera filenames are resolved beside it.

The gradient keys `gradient_averaging`, `gradient_tolerance` and `gradient_margin` replace the common combination of `NEK_GRADIENT_AVERAGE`, `NEK_GRADIENT_AVERAGE_WEIGHT`, `NEK_GRADIENT_AVERAGE_TOLERANCE` and `NEK_GRADIENT_AVERAGE_MARGIN`. Set `NEK_CLEAN_SNAPSHOT_OUTPUT=0` to keep obsolete images when a snapshot is successfully replaced. Cleanup normally retires only files recorded for that snapshot.

Use `quadros --debug render ...` for a Python traceback. The two private script entry points have been removed. Call `quadros.render.render_snapshots` for repeated runs from Python.
