# Changelog

## Unreleased

## 0.2.0

- Fixed failed rerenders removing previously successful images. Quadros stages each snapshot and recovers interrupted replacements on the next run.
- Fixed stale indexes and missing snapshot names. Inspection now verifies the actual frames and fails on incomplete runs.
- Fixed field alias resolution, accidental filename collisions and configuration leaking between Python calls. Review the [scalar numbering changes](docs/migration.md) before rerunning a case.
- Changed missing contours to fail by default. Explicitly allow optional contours with `skip_missing_iso`.
- Added quoted snapshot patterns, field and isovalue flags, optional body geometry and movie selection from verified manifests.
- Included pymech by default and clarified that the renderer accepts single-file Nek5000 snapshots with coordinates.
- Unified ParaView camera loading and export. Camera extraction writes only the requested file.
- Improved velocity gradient computation by evaluating all three components together.
- Added reproducible examples, headless batch instructions and local render benchmarks.

## 0.1.4

- Added opt-in averaging of velocity gradients at shared Nek5000 nodes for
  vorticity, Q and lambda2. Choose equal weights or GLL quadrature masses.
  Existing renders keep per-element gradients by default.
- Added gradient settings and shared-node counts to snapshot manifests.
- Updated the review gate to check that reviews belong to the current pull
  request and were started after the last change of target branch.
- Updated locked dependencies and GitHub Actions.

## 0.1.3

- Added vortex fields `omx`, `omy`, `omz`, `q` and `lambda2`, computed from velocity restarts
- Added a disclaimer section to the README
- Changed the locked build, test and rendering dependencies to newer releases, including security fixes for `pillow`, `certifi` and `urllib3`
- Changed the author metadata to "Ricardo Frantz"
- Changed `uv` to resolve only releases at least 7 days old in a source checkout

## 0.1.2

- Added the earlier releases 0.1.0 to 0.1.2; their notes are at https://github.com/openfluids/quadros/releases
