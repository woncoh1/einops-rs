# einops-rs

Simple, readable tensor transformations for Rust and [Burn](https://burn.dev/).

Inspired by **Alex Rogozhnikov's [Einops](https://github.com/arogozhnikov/einops)**
and its [pattern notation](https://einops.rocks/). This is an independent Rust
implementation, not an official Einops project.

## Install

Version **0.2.0** is being prepared. It requires **Rust 1.95+** and supports
**Burn 0.22.1**. The crate has not been published to crates.io; use a local
checkout alongside your application:

```toml
[dependencies]
einops-rs = { path = "../einops-rs" }
burn = { version = "0.22.1", default-features = false, features = ["std", "flex"] }
```

`flex` selects Burn's CPU backend for this example. Choose the Burn backend
appropriate to your application. `einops-rs` does not select an execution backend.

## Quick start

```rust
use burn::prelude::*;
use einops_rs::{parse_shape, rearrange, reduce, repeat, Reduction};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::flex();
    let x = Tensor::<3>::ones([2, 4, 12], &device);

    // Split the last dimension into three attention heads.
    let heads: Tensor<4> = rearrange(x, "b t (h d) -> b h t d", &[("h", 3)])?;
    assert_eq!(heads.dims(), [2, 3, 4, 4]);

    // Average across time.
    let pooled: Tensor<3> = reduce(heads, "b h t d -> b h d", Reduction::Mean, &[])?;
    assert_eq!(pooled.dims(), [2, 3, 4]);

    // Add a repeated axis.
    let copies: Tensor<4> = repeat(pooled, "b h d -> b h copy d", &[("copy", 2)])?;
    assert_eq!(copies.dims(), [2, 3, 2, 4]);

    let shape = parse_shape(&copies.dims(), "batch _ _ width")?;
    assert_eq!(shape["batch"], 2);
    assert_eq!(shape["width"], 4);
    Ok(())
}
```

The package name is `einops-rs`; the Rust import is `einops_rs`.
Annotate the output tensor's rank when Rust cannot infer it from surrounding code.
Pass `&[]` when no axis lengths are needed.

## Four operations

| Operation | Purpose |
| --- | --- |
| `rearrange(tensor, pattern, lengths)` | Reorder, split, merge, insert, or remove singleton axes. |
| `reduce(tensor, pattern, reduction, lengths)` | Reduce axes omitted from the output. |
| `repeat(tensor, pattern, lengths)` | Introduce repeated axes and reorder or merge them. |
| `parse_shape(shape, pattern)` | Return named dimensions as a `BTreeMap<String, usize>`. |

`rearrange` and `repeat` support Burn float, integer, and boolean tensors.
`reduce` supports float tensors with `Reduction::{Sum, Mean, Min, Max, Prod}`.
The tensor operations consume their input; clone a tensor first if you also need
to retain it.

## Patterns

| Pattern | Meaning |
| --- | --- |
| `b h w c -> b c h w` | Move channels before spatial dimensions. |
| `b c h w -> b (c h w)` | Flatten each image. |
| `b (h d) -> b h d`, with `h` supplied | Split a dimension and infer `d`. |
| `b 1 c -> b c` | Remove a singleton axis. |
| `... c -> c ...` | Move the last axis to the front. |
| `... c -> c (...)` | Merge the leading axes. |
| `b c h w -> b c` | Reduce spatial dimensions. |
| `b (h 2) (w 2) c -> b h w c` | Reduce each 2 × 2 patch. |
| `h w -> h w c`, with `c` supplied | Repeat a grayscale image across channels. |
| `h w -> (h 2) (w 2)` | Repeat each pixel into a 2 × 2 block. |

Parentheses group axes in row-major order: the last axis changes fastest.
An input group may have at most one unknown length. `1` and `()` represent
singleton dimensions. Numeric axes larger than one are supported on the reduced
side of `reduce` and the introduced side of `repeat`.
Axis names start with an ASCII letter and may contain letters, digits, and
internal underscores. Separate names with spaces.

`parse_shape` accepts a shape slice and a pattern without `->`. Use `_` to skip
one dimension, `...` to skip any number, or a number to check a dimension's size.
Groups are not supported by `parse_shape`.

```rust
use einops_rs::parse_shape;

let shape = parse_shape(&[2, 3, 16, 16], "batch 3 ...").unwrap();
assert_eq!(shape["batch"], 2);
```

## Scope of 0.2.0

- Patterns and dimension sizes are validated at runtime and return descriptive
  errors. The API uses ordinary functions, with output rank represented in the
  Rust type. It does not provide compile-time pattern macros.
- Tensor transformations require positive dimension sizes and at least one
  input and output axis. For a total reduction, use a pattern such as `b c -> 1`.
  Quantized tensors are not supported.
- Tensor work stays in Burn operations; this crate does not copy tensors to the
  host. Allocations, numerical behavior, and backend failures follow Burn.
  There is no guarantee that a transformation is a zero-copy view.
- Tensor-list stacking, `einsum`, `pack`, and `unpack` are outside this release.

The `burn` feature is enabled by default. For shape parsing without Burn:

```toml
einops-rs = { path = "../einops-rs", default-features = false }
```

## Development

`rust-toolchain.toml` selects stable Rust with rustfmt and Clippy. Install the
recommended rust-analyzer extension in VS Code/VSCodium; the included settings
format on save and run Clippy in the editor. Use the default Rust formatting
style with `cargo fmt --all`.

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo doc --locked --all-features --no-deps
```

Tests include expected tensor values generated with Python Einops. The committed
fixtures allow normal Rust tests to run without Python.

Run the shared correctness suite on Flex and CubeCL CPU:

```bash
cargo test --locked --features test-cpu --test backends --test reference
```

Optional `test-wgpu` and `test-cuda` features compile GPU targets; their tests
require hardware and an explicit `--ignored` run. `test-fusion` enables Burn's
fusion layer on CubeCL backends. See [backend checks](BENCHMARKS.md#multi-backend-checks)
for commands and coverage. CubeCL CPU/CUDA builds download a verified LLVM bundle.

Flex and CubeCL CPU have runtime coverage. **CUDA and WGPU hardware validation
is pending** and will be recorded in a follow-up PR before v0.2.0 is released.
See [RELEASING.md](RELEASING.md) for the release checklist.

## Benchmarks

Version 0.2.0 optimizes common `rearrange`, `repeat`, and `reduce` patterns with
fewer Burn operations and fewer unnecessary reshapes and copies. Views are
preserved where the backend and layout allow; other patterns retain the general
fallback. The public API is unchanged.

[Criterion](https://github.com/criterion-rs/criterion.rs) compares these operations
with equivalent handwritten Burn code. Flex is the default backend:

```bash
cargo bench --locked --bench tensor_ops
```

See [BENCHMARKS.md](BENCHMARKS.md) for measured results, methodology, and limitations.
HTML reports are written to `target/criterion/report/index.html`.
Set `EINOPS_BACKEND=cpu`, `wgpu`, or `cuda` with the matching `test-*` feature to
select another backend. Report names include the backend and fusion mode.
CI checks the benchmark examples on both CPU backends without timing thresholds.

## Related projects

[VasanthakumarV/einops](https://github.com/VasanthakumarV/einops) provides an
Einops-inspired Rust DSL with compile-time code generation for tch-rs. In
contrast, einops-rs targets Burn and prioritizes compatibility with the original
Python Einops API and pattern notation.

## Acknowledgments and license

Alex Rogozhnikov created the original [Einops](https://einops.rocks/), which
introduced the notation and operations that inspired this library. See the
[upstream repository](https://github.com/arogozhnikov/einops) for the original
implementation, documentation, and contributors.

This Rust implementation is licensed under the [MIT License](LICENSE).
