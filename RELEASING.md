# Releasing

## v0.2.0 status

The version and release notes are prepared; v0.2.0 is not yet released.
CUDA and WGPU runtime tests and benchmarks on physical GPU hardware remain
pending and will be documented in a separate PR. Complete that validation
before tagging v0.2.0 or publishing to crates.io.

The release keeps the existing public API and requires Rust 1.95+ and Burn 0.22.1.
See [CHANGELOG.md](CHANGELOG.md) for changes and
[BENCHMARKS.md](BENCHMARKS.md) for CPU results and their limitations.

## Verify the candidate

Run from a clean checkout of the candidate commit. The stable toolchain includes
rustfmt and Clippy through `rust-toolchain.toml`. Install the minimum toolchain
once with `rustup toolchain install 1.95.0 --profile minimal`.

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo test --locked --all-features
cargo test --locked --features test-cpu --test backends --test reference
cargo test --locked --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
cargo +1.95.0 check --locked --all-targets --all-features
cargo run --locked --example basics
cargo bench --locked --features test-cpu --bench tensor_ops -- --test
EINOPS_BACKEND=cpu cargo bench --locked --features test-cpu --bench tensor_ops -- --test
cargo package --locked --list
cargo publish --locked --dry-run
```

These commands use Bash syntax. In PowerShell, set environment variables with
`$env:NAME = "value"` before the command and remove them afterward with
`Remove-Item Env:NAME`.

`--locked` keeps the committed dependency versions. Benchmark smoke checks
validate the cases without collecting timings. The publish dry run packages
and builds the crate without uploading it; it does not reserve the crate name.
Check that the package includes the license, source, fixtures, benchmark harness,
and documentation. Ordinary all-feature tests ignore GPU tests.

## Complete GPU validation

Follow the [backend commands](BENCHMARKS.md#multi-backend-checks) on suitable
hardware. Run CUDA and WGPU correctness tests both with and without
`test-fusion`, then collect synchronized benchmarks. Check the printed device
and adapter information to confirm the intended physical GPU is used.

Record the commit, GPU, driver, operating system, Rust version, selected graphics
API, fusion mode, commands, and results in the follow-up PR. Keep failures and
measurement limitations visible. Compare matching cases on the same machine;
current-versus-native Burn timings alone do not establish a v0.1.0 speedup.

## Tag and publish

1. Merge the preparation PR through the protected `main` branch after review
   and successful CI.
2. Complete the GPU validation PR. When ready to release, update the pending
   status and replace the changelog's `Unreleased` label with the actual release
   date. For crates.io publication, update the README installation example to
   `einops-rs = "0.2.0"` and remove its unpublished status before the final
   package checks, so the published README is accurate. Verify the package
   version, then merge after the checks pass.
3. Update a clean local checkout and rerun the candidate checks above on the
   exact commit to release:

   ```bash
   git switch main
   git pull --ff-only origin main
   git status --short
   ```

4. Tag that verified commit and create a GitHub release using the changelog:

   ```bash
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   ```

5. When ready for crates.io, confirm the crate name and account permissions,
   authenticate with `cargo login`, and publish from the same clean commit:

   ```bash
   cargo publish --locked --dry-run
   cargo publish --locked
   ```

After publication, verify the registry and documentation pages. GitHub releases
and crates.io publication are separate steps.

Reference: [Cargo's publishing guide](https://doc.rust-lang.org/cargo/reference/publishing.html).
