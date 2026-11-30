# Performance benchmarks

## Reduce optimization — 2026-11-30

Common `reduce` patterns now reduce native axes directly, avoiding intermediate
reshapes. The medium strided mean improved **4.51x**, and the medium global mean
improved **8.27x**. The medium contiguous mean changed by about 3%; no reliable
gain is claimed for that case.

**Mean wall time per call, in microseconds (µs).** Speedup = v0.1.0 / optimized,
computed from unrounded means. Native Burn is from the optimized run.

| Operation | Input shape | v0.1.0 (µs) | Optimized (µs) | Speedup | Native Burn (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| Contiguous mean (small) | `[2, 8, 32]` | 3.856 | 3.138 | 1.23x | 0.587 |
| Contiguous mean (medium) | `[8, 128, 256]` | 38.345 | 37.251 | 1.03x | 31.920 |
| Strided mean (small) | `[2, 8, 32]` | 4.842 | 3.763 | 1.29x | 0.581 |
| Strided mean (medium) | `[8, 128, 256]` | 174.137 | 38.607 | 4.51x | 33.096 |
| Global mean (small) | `[2, 8, 4, 8]` | 6.538 | 5.498 | 1.19x | 1.034 |
| Global mean (medium) | `[8, 32, 32, 32]` | 702.458 | 84.919 | 8.27x | 82.246 |

The first two operations use `b t d -> b d`; strided inputs are created from
`[t, b, d]` by swapping the first two axes before timing. Global mean uses
`b c h w -> b c`, reducing `w` and then `h` in both implementations.
Runtime parsing and planning remain overhead, especially for small tensors.

### What changed

- Reduced axes stay at length one until the final reshape. The single-axis
  benchmark uses **2 tensor operation calls instead of 5**; global mean uses
  **3 instead of 8**. These counts are API calls, not kernel launches.
- Strided inputs reach Burn without an initial flatten. Identity and
  singleton-only reductions with unchanged retained-axis order preserve views
  when the requested shape matches.
- Retained axes are permuted only when needed, and equal-shape reshapes are
  skipped. The native path applies when the elementary rank matches the input
  or output rank; other patterns retain the general fallback without a rank cap.

The global-mean gain also reflects Flex's kernel selection: keeping the natural
rank lets the first reduction use its trailing-axis kernel instead of the
middle-axis kernel selected by the old `[before, axis, 1]` grouping. Removing
reshape calls alone does not explain that gain.

Reduction axes keep their previous right-to-left order and are not combined.
Native kernels can still round differently for different ranks or layouts;
bitwise equality is not guaranteed. Regression tests cover all five reductions,
strides, broadcasts, grouped axes, F64 precision, gradients, and view sharing.
Copies remain backend- and layout-dependent; an actual reduction computes new
values rather than merely creating a view.

### Comparison method

- Baseline: [`5b57d62`](https://github.com/woncoh1/einops-rs/commit/5b57d6229008d9edc2e700cce7ac9db48d300538), whose library source matches `v0.1.0`.
  The expanded reduce harness from this PR was copied into that checkout.
- Identical harness, deterministic inputs, `Cargo.lock`, Rust 1.100.0 / LLVM
  23.1.5, and default optimized Cargo bench profile in both runs.
- Intel Xeon Platinum 8573C; 9 visible logical CPUs; shared x86-64 Linux runner;
  Burn 0.22.1, Flex CPU, `f32`, no autodiff; Criterion 0.8.2.
- 50 samples, 1-second warmup, and 2-second target measurement per case;
  sequential runs with no concurrent local builds or benchmark runs.
- Both paths check shapes, dtype, and values before timing. Value tolerance is
  `1e-5 * max(abs(expected), 1)`. Input-handle cloning, synchronization (a Flex
  no-op), and output destruction are timed; construction and readback are not.

Native controls also varied: medium global mean changed from **96.766 µs to
82.246 µs**, about 15%. Treat the speedups as observed results on this shared
runner, not precise portable guarantees. These are Flex CPU call timings only.
Both runs' means, medians, 95% confidence intervals, source hashes, and commands
are retained in [the comparison data](benchmarks/reduce-flex-cpu-2026-11-30.json).

To reproduce, put the current `benches/tensor_ops.rs` in both checkouts and use
the same absolute `CARGO_TARGET_DIR`, toolchain, and lockfile. Run the first
command in the baseline checkout and the second in the optimized checkout:

```bash
cargo bench --locked --bench tensor_ops -- reduce --save-baseline v0.1.0-reduce
cargo bench --locked --bench tensor_ops -- reduce --baseline v0.1.0-reduce
```

## Repeat optimization — 2026-11-30

Common `repeat` patterns now broadcast new axes through Burn's `expand`, keeping
a view on Flex. Repeating a separate axis improved from **32.079 µs to 3.946 µs
(8.13x)** for the medium input and **1.51x** for the small input. The measured
merged-output pattern retains the general executor; no improvement is claimed
for its small timing differences.

**Mean wall time per call, in microseconds (µs).** Each case repeats four times.
Speedup = v0.1.0 / optimized, computed from unrounded means.

| Operation | Input shape | v0.1.0 (µs) | Optimized (µs) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Separate axis (small) | `[4, 32]` | 4.392 | 2.904 | 1.51x |
| Separate axis (medium) | `[128, 256]` | 32.079 | 3.946 | 8.13x |
| Merge repeated axis (small) | `[4, 32]` | 4.339 | 4.481 | 0.97x |
| Merge repeated axis (medium) | `[128, 256]` | 31.518 | 29.901 | 1.05x |

The patterns are `b d -> b r d` and `b d -> b (r d)`, with `r=4`. The harness
compares each with **both** native `repeat_dim` (materialized copies) and native
`expand` (broadcasting), including the final reshape for merged outputs. Native
Burn can also preserve views: its medium separate-axis `expand` path averaged
**0.321 µs** in the optimized run. Runtime parsing and planning remain overhead.

### What changed

- New axes are prepended with one expansion and permuted into position. This
  uses two tensor operations instead of five for the separate-axis benchmark.
- Already-decomposed inputs can be expanded directly, preserving strided views
  and slice offsets. Identity permutations and unnecessary reshapes are skipped.
- Unit repetitions with unchanged axis order use at most one necessary reshape.
- The direct path applies when the expanded elementary rank matches the input
  or output rank. Other patterns retain the general fallback without a rank cap.

Views depend on the backend and layout; grouping axes or later consumers may
materialize data. These timings cover result creation, including output drop.
They do not include downstream computation. Regression tests check storage
sharing, independent updates to repeated positions, tensor kinds, and gradient
sums across multiple repeated axes.

### Comparison method

- The library baseline is [`5b57d62`](https://github.com/woncoh1/einops-rs/commit/5b57d6229008d9edc2e700cce7ac9db48d300538), matching the `v0.1.0` tag.
  The expanded benchmark harness from this PR was copied into that checkout.
- Both runs use the same harness, deterministic inputs, `Cargo.lock`, Rust
  1.100.0 / LLVM 23.1.5, and default optimized Cargo bench profile.
- Intel Xeon Platinum 8573C; 9 visible logical CPUs; shared x86-64 Linux runner;
  Burn 0.22.1, Flex CPU, `f32`, no autodiff; Criterion 0.8.2.
- 50 samples, 1-second warmup, and 2-second target measurement per case; runs
  were sequential, with no concurrent local builds or benchmark runs.
- All three paths check matching shapes, dtype, and values before timing.
  Input-handle cloning, synchronization (a Flex no-op), and output destruction
  are included; construction, equivalence checks, and host readback are excluded.

Unchanged native controls also varied between runs. Results cover Flex CPU
call latency only. Both runs' means, medians, 95% confidence intervals, source
hashes, and commands are retained in
[the comparison data](benchmarks/repeat-flex-cpu-2026-11-30.json).

To reproduce, put the current `benches/tensor_ops.rs` in both checkouts and use
the same absolute `CARGO_TARGET_DIR`, toolchain, and lockfile. Run the first
command in the baseline checkout and the second in the optimized checkout:

```bash
cargo bench --locked --bench tensor_ops -- repeat --save-baseline v0.1.0-repeat-20261130
cargo bench --locked --bench tensor_ops -- repeat --baseline v0.1.0-repeat-20261130
```

## Rearrange optimization — 2026-11-30

Attention-head splitting now preserves a Flex tensor view instead of copying
its data. The medium case improved from **217.500 µs to 4.499 µs (48.34x)**.
Small head splitting improved **1.41x**. Flattening changed little, and
permutation-plus-merge showed no meaningful improvement.

**Mean wall time per call, in microseconds (µs).** Speedup = v0.1.0 / optimized,
computed from unrounded means. Both versions were measured again on the same
runner with the same harness, inputs, toolchain, and dependency lockfile.

| Operation | Input shape | v0.1.0 (µs) | Optimized (µs) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Flatten (small) | `[2, 8, 32]` | 3.090 | 2.985 | 1.03x |
| Flatten (medium) | `[8, 128, 256]` | 3.661 | 3.570 | 1.03x |
| Split heads (small) | `[2, 8, 32], h=4` | 6.444 | 4.580 | 1.41x |
| Split heads (medium) | `[8, 128, 256], h=8` | 217.500 | 4.499 | 48.34x |
| Permute + merge (small) | `[2, 4, 4, 8]` | 5.253 | 5.147 | 1.02x |
| Permute + merge (medium) | `[8, 32, 32, 32]` | 1017.453 | 1015.357 | 1.00x |

These measurements include runtime parsing and planning. Their overhead remains:
direct Burn averaged **0.269 µs** for the optimized run's medium head split.

### What changed

- Identity patterns skip tensor operations when the shape already matches.
- Flattening uses one reshape instead of two. The measured head split and
  permutation-plus-merge use two native operations instead of five.
- A direct reshape/permutation path handles patterns whose elementary-axis
  rank matches the input or output rank. Other patterns keep the general
  executor, so there is no new rank limit.
- Equal-shape tensors are rewrapped through Burn's public bridge API. This
  avoids even a same-shape reshape, which can copy strided data on Flex.

View preservation remains backend- and layout-dependent. Merging permuted axes
can still require a copy. The new Flex storage-sharing tests cover head splits,
strided identity, and pure permutation; value and gradient tests cover strided
and sliced inputs, singletons, integer/boolean tensors, and the fallback.

### Comparison method

- Baseline: [`5b57d62`](https://github.com/woncoh1/einops-rs/commit/5b57d6229008d9edc2e700cce7ac9db48d300538), whose library source matches the `v0.1.0` tag.
- Intel Xeon Platinum 8573C; 9 visible logical CPUs; shared x86-64 Linux runner.
- Rust 1.100.0, LLVM 23.1.5; Burn 0.22.1, Flex CPU, `f32`, no autodiff;
  Criterion 0.8.2 and the default optimized Cargo bench profile.
- 50 samples, 1-second warmup, and 2-second target measurement time per case.
  Baseline and optimized runs were sequential, with no concurrent local builds.
- The unchanged harness checks shapes, dtype, and values before timing. Cloning
  the input handle, synchronization, and output destruction are timed; tensor
  construction and host readback are excluded. Direct Burn is remeasured as a
  control in both runs.

The small changes around 2–3% should not be treated as reliable gains on this
shared runner. Results cover Flex CPU call latency only.
Both runs' mean/median estimates and 95% confidence intervals, source hashes,
and exact commands are retained in
[the comparison data](benchmarks/rearrange-flex-cpu-2026-11-30.json).

To compare checkouts, use the same absolute `CARGO_TARGET_DIR` for both, with the
same Rust toolchain and `Cargo.lock`. Run the first command in the baseline
checkout and the second in the optimized checkout:

```bash
cargo bench --locked --bench tensor_ops -- rearrange --save-baseline v0.1.0-20261130
cargo bench --locked --bench tensor_ops -- rearrange --baseline v0.1.0-20261130
```

## v0.1.0 baseline — 2026-11-26

The v0.1.0 runtime API adds several microseconds to small operations. The largest
relative gap is splitting attention heads: direct Burn can retain a strided view,
while the v0.1.0 executor flattens after swapping axes and materializes
that data. Medium repetition, mean reduction, and permutation-plus-merge were
about **1.15–1.26x** the direct Burn latency in this run.

**Mean wall time per call, in microseconds (µs).** Ratio = einops-rs / direct Burn,
computed from unrounded means; larger values mean higher latency.

| Operation | Input shape | Direct Burn (µs) | einops-rs (µs) | Ratio |
| --- | --- | ---: | ---: | ---: |
| Flatten (small) | `[2, 8, 32]` | 0.206 | 3.351 | 16.27x |
| Flatten (medium) | `[8, 128, 256]` | 0.184 | 4.306 | 23.38x |
| Split heads (small) | `[2, 8, 32], h=4` | 0.258 | 7.303 | 28.35x |
| Split heads (medium) | `[8, 128, 256], h=8` | 0.529 | 206.805 | 391.22x |
| Permute + merge (small) | `[2, 4, 4, 8]` | 0.865 | 6.603 | 7.63x |
| Permute + merge (medium) | `[8, 32, 32, 32]` | 1009.467 | 1226.522 | 1.22x |
| Repeat x4 (small) | `[4, 32]` | 0.571 | 4.667 | 8.17x |
| Repeat x4 (medium) | `[128, 256]` | 29.768 | 34.364 | 1.15x |
| Mean over time (small) | `[2, 8, 32]` | 0.548 | 5.179 | 9.45x |
| Mean over time (medium) | `[8, 128, 256]` | 33.478 | 42.121 | 1.26x |

`parse_shape(&[8, 128, 256], "batch time width")` averaged
**0.676 µs**. It has no tensor-computation baseline.

These are approximate results from one shared Linux runner, not GPU measurements
or end-to-end model throughput. Noise is visible: the medium direct-Burn head-split
mean has a 95% confidence interval of **0.366–0.756 µs**, so its large ratio is
especially approximate. All mean/median estimates and their 95% confidence
intervals are retained in [the measurement data](benchmarks/flex-cpu-2026-11-26.json).

### Reproduce the full suite

```bash
cargo bench --locked --bench tensor_ops
```

Open `target/criterion/report/index.html` for Criterion's HTML reports. The source
is [benches/tensor_ops.rs](benches/tensor_ops.rs); the dependency versions are locked
in `Cargo.lock`. CI checks the cases with `-- --test`, without enforcing timings.

### Method

- Intel Xeon Platinum 8573C; 9 visible logical CPUs; x86-64 Linux container.
- Rust 1.100.0, LLVM 23.1.5; default optimized Cargo bench profile, no `RUSTFLAGS`.
- Burn 0.22.1, Flex CPU, `f32`, autodiff disabled; Criterion 0.8.2.
- 50 samples per case, 1-second warmup, 2-second target measurement time.
- Each pair checks shapes, dtype, and values using deterministic nonconstant
  inputs before timing. Both paths include input-handle cloning, synchronization,
  and output destruction; input construction and tensor readback are excluded.
- Direct Burn uses the known shape parameters. einops-rs includes runtime parsing,
  validation, planning, and execution on every call. This is a complete-call
  comparison; the difference does not isolate parsing alone.
- Flex executes these operations eagerly; its explicit synchronization is a no-op.
  Direct Burn may retain views. The permutation-plus-merge case requires
  materialization in both paths.

The library source measured in this original baseline was unchanged from
[`76b68e5`](https://github.com/woncoh1/einops-rs/commit/76b68e585235a21cf69c2ab08f6c36cd2334064a).
This baseline supports prioritizing fewer reshapes/materializations and cheaper
repeated planning. It does not measure an optimized or cached implementation.
