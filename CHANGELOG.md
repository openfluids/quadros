# Changelog

## 0.2.0 — Unreleased

### Breaking changes

- **Check passive scalar names before rerunning a case.** Two-digit names now follow Nek numbering. `s01` selects the first scalar and `s10` selects the tenth. To keep the eleventh scalar that `s10` selected in 0.1.4, use `scal10`. The explicit `scalN` spelling remains zero-based.
- **Missing contours now fail the render.** Set `"skip_missing_iso": true` for optional contours. A snapshot that produces no frames still fails.
- **Check the latest attempt before encoding.** Version 2 of `manifest_index.json` covers only the requested snapshots. Check `status` and `exit_code`. `quadros inspect` returns a nonzero exit code for failed or incomplete runs.

See the [migration guide](docs/migration.md) for configuration and command changes.

### Fixed

- A failed rerender preserves the last good frames. The next run recovers interrupted file replacements.
- `inspect` verifies the recorded files and identifies each snapshot. Stale manifests from other runs no longer inflate the frame count.
- Field aliases resolve consistently in preflight, individual contours and compositions. Conflicting output filenames fail before rendering.
- Repeated Python calls no longer reuse another run’s output directory, settings or cameras.

### Added

- `render` accepts a quoted snapshot pattern, `--field`, `--iso` and `--body none`.
- `encode` can select one verified series by scene, field, value, composition, view and resolution.
- [A reproducible example](README.md#render-two-snapshots) generates two Nek snapshots and a movie.

### Changed

- The default installation includes pymech. Rendering requires single-file Nek5000 snapshots with mesh coordinates.
- `extract-camera` writes only the requested JSON file. Direct ParaView loading and exported JSON use the same camera names.

### Performance

On a [1,000-element cavity benchmark](docs/performance.md), median Q render time fell by 20–26% compared with 0.1.4. Pressure-only rendering took 6% longer. All eight benchmark PNGs matched the previous version byte for byte.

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
