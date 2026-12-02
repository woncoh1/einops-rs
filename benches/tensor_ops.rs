//! Completed-operation latency on an explicit Burn backend, with f32 and no autodiff.
//! EINOPS_BACKEND selects flex (default), cpu, wgpu, or cuda; optional backends
//! need their test-* Cargo feature. Names include backend and fusion mode.
//!
//! Inputs are constructed and results compared before timing. Each path includes
//! an input-handle clone, the operation, device synchronization, and output drop.
//! Synchronization drains fusion and waits for execution while the output lives.
//! No tensor-to-host conversion occurs inside a timed iteration.
//!
//! Storage behavior is backend-dependent; correctness compares logical values
//! and shapes, without requiring identical storage layouts.
//! Repeat includes both a materializing repeat_dim reference (direct_burn) and
//! a broadcast-view expand reference (direct_burn_expand). Merging the repeated
//! axis into a data axis requires materialization. Only result creation is timed.
//! Reductions use the same right-to-left axis order in both implementations;
//! strided inputs are prepared before timing, and global means remain sequential.

use std::{hint::black_box, time::Duration};

use burn_tensor::{DType, Device, Tensor, TensorData};
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use einops_rs::{Reduction, parse_shape, rearrange, reduce, repeat};

#[path = "../tests/support/backends.rs"]
mod backend_devices;

fn benchmark_device() -> (String, Device) {
    let backend = match std::env::var("EINOPS_BACKEND") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => "flex".to_owned(),
        Err(error) => panic!("invalid EINOPS_BACKEND: {error}"),
    };
    let device = match backend.as_str() {
        "flex" => backend_devices::flex(),
        #[cfg(feature = "test-cpu")]
        "cpu" => backend_devices::cpu(),
        #[cfg(not(feature = "test-cpu"))]
        "cpu" => panic!("EINOPS_BACKEND=cpu requires --features test-cpu"),
        #[cfg(feature = "test-wgpu")]
        "wgpu" => backend_devices::wgpu(),
        #[cfg(not(feature = "test-wgpu"))]
        "wgpu" => panic!("EINOPS_BACKEND=wgpu requires --features test-wgpu"),
        #[cfg(feature = "test-cuda")]
        "cuda" => backend_devices::cuda(),
        #[cfg(not(feature = "test-cuda"))]
        "cuda" => panic!("EINOPS_BACKEND=cuda requires --features test-cuda"),
        other => panic!("unknown EINOPS_BACKEND={other:?}; choose flex, cpu, wgpu, or cuda"),
    };
    let mode = if backend != "flex" && cfg!(feature = "test-fusion") {
        "fusion"
    } else {
        "eager"
    };
    eprintln!("Backend: {backend}; mode: {mode}; device: {device:?}");
    #[cfg(any(feature = "test-cpu", feature = "test-wgpu", feature = "test-cuda"))]
    eprintln!("Device identity: {:?}", device.identity());
    (format!("{backend}_{mode}"), device)
}

fn input<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    let values: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|index| ((index * 37 % 257) as f32 - 128.0) / 32.0)
        .collect();
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn assert_equivalent<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) {
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(actual.dtype(), DType::F32);
    assert_eq!(expected.dtype(), DType::F32);
    let actual = actual.into_data().try_to_vec::<f32>().unwrap();
    let expected = expected.into_data().try_to_vec::<f32>().unwrap();
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        let tolerance = 1e-5 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: einops-rs={actual}, direct Burn={expected}",
        );
    }
}

fn bench_pair<const IN: usize, const OUT: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    size: &str,
    input: Tensor<IN>,
    device: &Device,
    einops: impl Fn(Tensor<IN>) -> Tensor<OUT>,
    direct: impl Fn(Tensor<IN>) -> Tensor<OUT>,
) {
    assert!(!input.is_autodiff());
    assert_equivalent(einops(input.clone()), direct(input.clone()));
    device.sync().unwrap();

    bench_implementation(group, size, "einops_rs", &input, device, einops);
    bench_implementation(group, size, "direct_burn", &input, device, direct);
}

fn bench_implementation<const IN: usize, const OUT: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    size: &str,
    name: &str,
    input: &Tensor<IN>,
    device: &Device,
    operation: impl Fn(Tensor<IN>) -> Tensor<OUT>,
) {
    // Compile/warm the same operation before Criterion's own timed warmup.
    for _ in 0..3 {
        let output = operation(input.clone());
        device.sync().unwrap();
        black_box(output);
    }
    group.bench_function(BenchmarkId::new(name, size), |b| {
        b.iter(|| {
            let output = operation(black_box(input.clone()));
            device.sync().unwrap();
            black_box(output)
        });
    });
}

fn bench_repeat<const OUT: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    size: &str,
    input: Tensor<2>,
    device: &Device,
    einops: impl Fn(Tensor<2>) -> Tensor<OUT>,
    direct: impl Fn(Tensor<2>) -> Tensor<OUT>,
    expand: impl Fn(Tensor<2>) -> Tensor<OUT>,
) {
    assert!(!input.is_autodiff());
    assert_equivalent(einops(input.clone()), direct(input.clone()));
    assert_equivalent(einops(input.clone()), expand(input.clone()));
    device.sync().unwrap();

    bench_implementation(group, size, "einops_rs", &input, device, einops);
    bench_implementation(group, size, "direct_burn", &input, device, direct);
    bench_implementation(group, size, "direct_burn_expand", &input, device, expand);
}

fn tensor_ops(c: &mut Criterion) {
    let (backend, device) = benchmark_device();

    let mut group = c.benchmark_group(format!("{backend}_rearrange_flatten"));
    for (size, [batch, time, width]) in [("small", [2, 8, 32]), ("medium", [8, 128, 256])] {
        bench_pair(
            &mut group,
            size,
            input([batch, time, width], &device),
            &device,
            |x| rearrange(x, "b t d -> b (t d)", &[]).unwrap(),
            |x| x.reshape([batch, time * width]),
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_rearrange_split_heads"));
    for (size, [batch, time, width], heads) in
        [("small", [2, 8, 32], 4), ("medium", [8, 128, 256], 8)]
    {
        bench_pair(
            &mut group,
            size,
            input([batch, time, width], &device),
            &device,
            |x| rearrange(x, "b t (h d) -> b h t d", &[("h", heads)]).unwrap(),
            |x| {
                x.reshape([batch, time, heads, width / heads])
                    .swap_dims(1, 2)
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_rearrange_permute_merge"));
    for (size, [batch, height, width, channels]) in
        [("small", [2, 4, 4, 8]), ("medium", [8, 32, 32, 32])]
    {
        bench_pair(
            &mut group,
            size,
            input([batch, height, width, channels], &device),
            &device,
            |x| rearrange(x, "b h w c -> b (c h w)", &[]).unwrap(),
            // Merging the permuted axes requires materialization in both paths.
            |x| {
                x.permute([0, 3, 1, 2])
                    .reshape([batch, channels * height * width])
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_repeat"));
    let copies = 4;
    for (size, [batch, width]) in [("small", [4, 32]), ("medium", [128, 256])] {
        bench_repeat(
            &mut group,
            size,
            input([batch, width], &device),
            &device,
            |x| repeat(x, "b d -> b r d", &[("r", copies)]).unwrap(),
            |x| x.reshape([batch, 1, width]).repeat_dim(1, copies),
            |x| x.reshape([batch, 1, width]).expand([batch, copies, width]),
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_repeat_merge"));
    for (size, [batch, width]) in [("small", [4, 32]), ("medium", [128, 256])] {
        bench_repeat(
            &mut group,
            size,
            input([batch, width], &device),
            &device,
            |x| repeat(x, "b d -> b (r d)", &[("r", copies)]).unwrap(),
            |x| {
                x.reshape([batch, 1, width])
                    .repeat_dim(1, copies)
                    .reshape([batch, copies * width])
            },
            |x| {
                x.reshape([batch, 1, width])
                    .expand([batch, copies, width])
                    .reshape([batch, copies * width])
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_reduce_mean"));
    for (size, [batch, time, width]) in [("small", [2, 8, 32]), ("medium", [8, 128, 256])] {
        bench_pair(
            &mut group,
            size,
            input([batch, time, width], &device),
            &device,
            |x| reduce(x, "b t d -> b d", Reduction::Mean, &[]).unwrap(),
            |x| x.mean_dim(1).reshape([batch, width]),
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_reduce_mean_strided"));
    for (size, [batch, time, width]) in [("small", [2, 8, 32]), ("medium", [8, 128, 256])] {
        bench_pair(
            &mut group,
            size,
            // Prepare a strided [batch, time, width] view before timing.
            input([time, batch, width], &device).swap_dims(0, 1),
            &device,
            |x| reduce(x, "b t d -> b d", Reduction::Mean, &[]).unwrap(),
            |x| x.mean_dim(1).reshape([batch, width]),
        );
    }
    group.finish();

    let mut group = c.benchmark_group(format!("{backend}_reduce_global_mean"));
    for (size, [batch, channels, height, width]) in
        [("small", [2, 8, 4, 8]), ("medium", [8, 32, 32, 32])]
    {
        bench_pair(
            &mut group,
            size,
            input([batch, channels, height, width], &device),
            &device,
            |x| reduce(x, "b c h w -> b c", Reduction::Mean, &[]).unwrap(),
            |x| x.mean_dim(3).mean_dim(2).reshape([batch, channels]),
        );
    }
    group.finish();
}

fn shape_metadata(c: &mut Criterion) {
    c.bench_function("parse_shape/three_axes", |b| {
        b.iter(|| {
            black_box(
                parse_shape(black_box(&[8, 128, 256]), black_box("batch time width")).unwrap(),
            )
        });
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = tensor_ops, shape_metadata
}
criterion_main!(benches);
