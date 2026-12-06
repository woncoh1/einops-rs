# Changelog

## 0.2.0 — Unreleased

Release preparation. CUDA/WGPU hardware validation and publication are pending.
The public API, Rust 1.95 minimum, and Burn 0.22.1 support are unchanged.

- Replace the yanked `pin-project-lite` 0.2.18 in the lockfile with 0.2.19.
- Share reference and regression tests across Flex and CubeCL CPU, with optional
  WGPU/CUDA targets and backend-selectable, synchronized benchmarks.
- Reduce common patterns directly along native Burn axes, avoiding intermediate
  reshapes while preserving reduction order and the general fallback.
- Broadcast new axes in common `repeat` patterns to preserve views and avoid
  unnecessary reshapes and copies, with the general fallback retained.
- Avoid unnecessary reshapes and preserve views in common `rearrange` patterns,
  including attention-head splitting, while retaining the general fallback.
- Standardize rustfmt and strict Clippy checks in the editor and CI.
- Add Criterion benchmarks against equivalent Burn operations, with output
  checks and a documented CPU performance baseline.

## 0.1.0 — 2026-11-24

Initial source release.

- Add `rearrange`, `reduce`, `repeat`, and `parse_shape`.
- Support Burn 0.22.1 tensors with runtime pattern and shape validation.
- Support named axes, grouped dimensions, singletons, ellipses, and numeric
  reduction or repetition factors.
- Include reference-value tests, examples, and GitHub Actions checks.
- Release under MIT and acknowledge Alex Rogozhnikov's original Einops.
