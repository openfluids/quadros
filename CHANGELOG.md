# Changelog

## Unreleased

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
