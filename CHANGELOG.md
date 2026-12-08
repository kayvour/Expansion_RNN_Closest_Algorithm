# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Added a small dependency-free interactive frontend in `frontend/` demonstrating seed selection, RNN expansion, closest-point augmentation, cluster creation, and singleton outliers.
- Expanded the unit test suite to 15 tests, covering single-point clustering, invalid point arrays, mixed and all-outlier metrics, experiment input validation, CLI argument parsing, all-settings execution, and the uniform experiment wrapper.
- Added input validation for clustering inputs and experiment point-count values.

### Changed
- Updated the README test-suite description to reflect the expanded verification coverage.

---

Maintain this file with every subsequent update. Add user-visible changes under `[Unreleased]` before release-specific version headings are introduced. Group entries under `Added`, `Changed`, `Fixed`, `Deprecated`, `Removed`, or `Security`, and move entries to a dated version section when a release is made.
