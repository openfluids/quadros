# Changelog

## [0.2.0](https://github.com/openfluids/quadros/releases/tag/v0.2.0) — 2026-12-30

### Breaking changes

- **Check passive scalar names before rerunning a case.** Two-digit names now follow Nek numbering. `s01` selects the first scalar and `s10` selects the tenth. To keep the eleventh scalar that `s10` selected in 0.1.4, use `scal10`. The explicit `scalN` spelling remains zero-based.
- **Missing contours now fail the render.** Set `"skip_missing_iso": true` for optional contours. A snapshot that produces no frames still fails.
- **Check automatic body selection.** Quadros now matches `cube` and `sphere` as distinct names in the snapshot or case directory. Paths such as `atmosphere/run/wake.f00001` use the full mesh. Use `--body` to resolve an ambiguous name.
- **Fix unknown and duplicate JSON keys.** Quadros rejects them before drawing and suggests corrections for common typos.
- **Check the latest attempt before encoding.** Version 2 of `manifest_index.json` covers only the requested snapshots. Check `status` and `exit_code`. `quadros inspect` returns a nonzero exit code for failed or incomplete runs.

See the [migration guide](docs/migration.md) for configuration and command changes.

### Fixed

- Recursive snapshot patterns such as `'runs/**/wake.f*'` include nested directories. Use `--out` to collect results from multiple directories.
- Inspection and manifest-based encoding lock the output directory while reading frames. Older read-only archives without a lock file remain readable.
- Distinct isovalues retain their precision in filenames. Rendering rejects non-finite mesh coordinates and contour data.
- A failed rerender preserves the last good frames. The next run recovers interrupted file replacements. Cleanup refuses to follow a replaced frame’s symlink.
- `inspect` verifies the recorded files and identifies each snapshot. Stale manifests from other runs no longer inflate the frame count.
- Field aliases resolve consistently in preflight, individual contours and compositions. Conflicting output filenames fail before rendering.
- Repeated Python calls no longer reuse another run’s output directory, settings or cameras.

### Added

- `render` accepts a quoted snapshot pattern. With `--field` and `--iso`, it defaults to one isometric image at 1920 × 1080 per snapshot.
- `encode` can select one verified series by scene, field, value, composition, view and resolution.
- [A reproducible example](README.md#render-two-snapshots) generates two Nek snapshots and a movie.

### Changed

- The [settings reference](docs/settings.md) lists JSON keys, defaults and environment variables.
- The batch index is written at the start and end of a run. Snapshot manifests still publish as each snapshot finishes. The JSON event log now records timings without duplicating image metadata.
- The default installation includes pymech. Rendering requires single-file Nek5000 snapshots with mesh coordinates.
- `extract-camera` writes only the requested JSON file. Direct ParaView loading and exported JSON use the same camera names.

### Removed

- Removed old ParaView states, camera bookmarks and case-specific configurations. The [0.1.4 source tree](https://github.com/openfluids/quadros/tree/v0.1.4) still contains them. You can still import cameras from your own `.pvsm` files.

### Performance

- On a [1,000-element cavity benchmark](docs/performance.md), median Q render time fell by 20–26% compared with 0.1.4. Pressure-only rendering took 6% longer. All eight benchmark PNGs matched the previous version byte for byte.
- Shared-node gradient averaging used 29% less peak memory on an 8,000-element mesh and about 7% less on the cavity case. Both produced identical gradients.

[Compare with 0.1.4](https://github.com/openfluids/quadros/compare/v0.1.4...v0.2.0)

## [0.1.4](https://github.com/openfluids/quadros/releases/tag/v0.1.4) — 2026-12-30

- Added optional velocity-gradient averaging at shared Nek5000 nodes. Choose equal weights or GLL quadrature masses. Per-element gradients remain the default.
- Added averaging settings and shared-node counts to snapshot manifests.

[Compare with 0.1.3](https://github.com/openfluids/quadros/compare/v0.1.3...v0.1.4)

## [0.1.3](https://github.com/openfluids/quadros/releases/tag/v0.1.3) — 2026-11-13

- Added vorticity components (`omx`, `omy`, `omz`), Q and `lambda2` calculated from velocity snapshots.
- Updated locked dependencies to include security fixes for Pillow, certifi and urllib3.

[Compare with 0.1.2](https://github.com/openfluids/quadros/compare/v0.1.2...v0.1.3)

## [0.1.2](https://github.com/openfluids/quadros/releases/tag/v0.1.2) — 2026-08-02

- Reduced the source download by excluding six ParaView state files. The renderer was unchanged.

[Compare with 0.1.1](https://github.com/openfluids/quadros/compare/v0.1.1...v0.1.2)

## [0.1.1](https://github.com/openfluids/quadros/releases/tag/v0.1.1) — 2026-08-01

- Added the PyPI version badge to the README. No changes to rendering or command behavior.

[Compare with 0.1.0](https://github.com/openfluids/quadros/compare/v0.1.0...v0.1.1)

## [0.1.0](https://github.com/openfluids/quadros/releases/tag/v0.1.0) — 2026-07-31

- First release. Render individual Nek5000 snapshots or a batch, inspect manifests, encode PNG frames with FFmpeg and extract ParaView cameras.
- Added `quadros doctor` to check the rendering environment.
