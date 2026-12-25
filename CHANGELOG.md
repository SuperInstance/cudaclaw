# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2026-12-25

### Documentation

- README: install instructions, the latest version, and a version history.

## [0.2.1] - 2026-12-25

### Changed
- The library code is formatted with `cargo fmt`. That is the only change to `src/`, and it is formatting only -
  the diff is empty when whitespace is ignored.

### Fixed
- The CI no longer discards the exit status of five checks, so a failing check fails the build.
- The Python package matches only the same request, not one that is spelled like it.

### Compatibility
- The public API is unchanged. `cargo semver-checks` against 0.2.0, over the crate's default features, reports that
  no version bump is required beyond this one: 208 checks pass.

[0.2.1]: https://github.com/SuperInstance/cudaclaw/compare/v0.2.0...v0.2.1
