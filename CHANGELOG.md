# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Standard repository files (CODE_OF_CONDUCT.md, GOVERNANCE.md, MAINTAINERS.md, SUPPORT.md, CODEOWNERS, LICENSE, CHANGELOG.md).
- Enhanced README.md with enterprise-grade presentation structure.
- Enhanced SECURITY.md and CONTRIBUTING.md.

## [1.0.0] - Initial Release

### Added
- Core span model, ID generation, semantic conventions, and redaction.
- SDK for context propagation, exporters, and tail sampling.
- SQLite-based idempotent trace storage.
- Analysis kernel with full statistics suite (Mann-Whitney U, two-proportion z-tests, Benjamini-Hochberg, etc.).
- Trace Query Language (TQL).
- Baseline alerting rules.
- CLI, live playground, and Prometheus metrics.
