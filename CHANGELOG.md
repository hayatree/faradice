# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0,
minor versions may change file formats and interfaces.

## [Unreleased]

## [0.2.0] - 2026-11-30

### Added

- RWCap v4 as a third reference solver in `bench/compare` (`--solvers rwcap`,
  `--confidence-sigma 1` for matched targets), with the results in
  `docs/validation/external.md`: at the same σ, faradice is 4–16 times faster on the seven
  comparison cases, and RWCap is off by about 0.5 % with thin or conformal dielectrics (#7).
- `solve`, `sens`, `map` and `check` take the GDSII tracing options of `gds`
  (`--join-same-name`, `--label-depth`), so their nets match what `gds export` writes (#13).

### Changed

- Edge-cube tables of weak contrasts (up to 1.3, the SKY130-like stacks) skip their finest grid
  level, corrected by the homogeneous cube's: conformal-shell runs use about half the table
  build time (C5 −11 % instructions, C4 −24 %). The tables stay within the 10⁻⁵ error
  contract, but results are not bit-identical to 0.1.0 for such runs (#5).
- Unlabelled GDSII components (`$0`, `$1`, …) are no longer targets by default: target
  globs match them only when they start with `$`. They remain conductors (#8).
- Lengths follow one rule: everything that describes the input geometry is in the input's
  units. The structure file's `substrate_z`, the sensitivity file (`at`, `delta`, `sigma`,
  `[[add]]` boxes) and `map --grid` / `--radius` were always µm; they now use the
  structure file's `units` (µm for GDSII input, so GDSII runs are unchanged). Files with
  `units = "um"` are unaffected. The default `--radius` stays 0.05 µm (#14).

### Fixed

- `faradice check` applies the structure's `substrate_z`, as `solve` does (#9).
- `faradice check` runs every check `solve` runs before walking (including `[walk]` and
  `[accuracy]` values), accepts GDSII input with `--tech` / `--top`, and prints the domain
  readably instead of in Rust debug format (#10).
- An unknown entry in `output.formats` is rejected when the configuration is loaded, not
  after the solve (#11).
- `faradice report` names the SPEF after the design instead of always `design.spef`;
  `result.json` now stores the design name (#12).
- The automatic domain margin follows the conductors' height above the substrate plane
  (or their vertical extent without one) instead of their absolute `z_max` (#15).
- `Accuracy::default()` (library) now matches the `default` preset of the run configuration:
  1 % on totals instead of 0.5 % (#16).
- Technology files reject a background `eps_r` below 1, as structure files do (#17).
- `faradice map` refuses dielectric boxes and conformal shells before any solver setup, with
  a message that names the requirement (#18).

## [0.1.0] - 2026-11-22

First public release.

### Solver

- Floating random walk extraction of totals and couplings for Manhattan (box) geometry,
  with a statistical error (σ) on every value and per-net accuracy targets (presets
  `fast`, `default`, `signoff`, `reference`).
- Results bit-identical for any thread count (per-walk random streams).
- Boundaries: open space, a grounded box, a substrate plane, reflecting sides.
- Dielectrics: uniform; stratified stacks with exact transition cubes crossing an
  interface; dielectric boxes and conformal shells around conductors, with transition cubes
  centred on dielectric edges and first hops adapted to thin layers and cross-sections.
- Ground handling and coupling thresholds as explicit options.

### Input and output

- Structure files (`*.faradice.toml`) and run configurations (`faradice.toml`).
- GDSII input: flattening, Manhattan decomposition, connectivity tracing from labels, with
  technology files (`*.tech.toml`); a SKY130 stack with its conformal sidewall dielectrics
  is included.
- Outputs: raw statistics (`result.json`), reports (JSON, CSV) and SPEF; reports can be
  regenerated with other options without re-solving (`faradice report`).

### Analysis

- `faradice sens`: dC/dp for widths, thicknesses and positions (finite differences with
  path continuation, or shape derivatives), exact deletions and additions of conductors.
- `faradice whatif`: ground, float, merge or swap conductors in an extracted matrix without
  re-solving.
- `faradice map`: maps of where a small grounded or floating object would change a coupling
  most.

### Tools

- Desktop GUI (iced, `gui/`): live convergence, results, the capacitance matrix and a 3D
  view.
- Experimental GPU walk engine (wgpu/Vulkan, uniform dielectric; CLI feature `gpu`).
- `bench/compare/`: accuracy comparisons with Palace (FEM) and FasterCap (BEM).
- Golden tests: short fixed-seed runs whose statistics must match stored results, so
  numerical changes show up in every pull request.

### Known limitations

- Walks near conformal shells are several times slower than in stacks without shells.
- SPEF output has lumped capacitances per net only (no `*CONN`, no resistance).
- Only Linux (x86_64) is tested.

[Unreleased]: https://github.com/hayatree/faradice/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/hayatree/faradice/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hayatree/faradice/releases/tag/v0.1.0
