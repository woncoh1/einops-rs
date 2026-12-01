//! Numerical compatibility with the documented Python Einops subset.
//!
//! Expected values are checked in; Python is only needed to regenerate them.

#![cfg(feature = "burn")]

use burn_tensor::{DType, Device, Tensor, TensorData};
use einops_rs::{Reduction, rearrange, reduce, repeat};

#[path = "support/backends.rs"]
mod backend_devices;

struct Fixture {
    name: &'static str,
    operation: &'static str,
    input_shape: &'static [usize],
    input: &'static [f32],
    pattern: &'static str,
    axes: &'static [(&'static str, usize)],
    reduction: Option<&'static str>,
    output_shape: &'static [usize],
    output: &'static [f32],
}

include!("fixtures/einops.rs");

fn check<const IN: usize, const OUT: usize>(fixture: &Fixture, device: &Device) {
    let tensor = Tensor::<IN>::from_data(
        TensorData::new(fixture.input.to_vec(), fixture.input_shape.to_vec()),
        (device, DType::F32),
    );
    let result: Tensor<OUT> = match fixture.operation {
        "rearrange" => rearrange(tensor, fixture.pattern, fixture.axes),
        "repeat" => repeat(tensor, fixture.pattern, fixture.axes),
        "reduce" => {
            let reduction = match fixture.reduction.expect("reduction fixture") {
                "sum" => Reduction::Sum,
                "mean" => Reduction::Mean,
                "min" => Reduction::Min,
                "max" => Reduction::Max,
                "prod" => Reduction::Prod,
                other => panic!("unknown reference reduction: {other}"),
            };
            reduce(tensor, fixture.pattern, reduction, fixture.axes)
        }
        other => panic!("unknown reference operation: {other}"),
    }
    .unwrap_or_else(|error| panic!("{}: {error}", fixture.name));
    assert_eq!(
        result.dims().as_slice(),
        fixture.output_shape,
        "{}",
        fixture.name
    );
    assert_eq!(result.dtype(), DType::F32, "{}", fixture.name);
    assert_eq!(result.device(), *device, "{}", fixture.name);
    let actual = result.into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), fixture.output.len(), "{}", fixture.name);
    for (index, (&actual, &expected)) in actual.iter().zip(fixture.output).enumerate() {
        let tolerance = 1e-5 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{} at index {index}: actual {actual}, expected {expected}",
            fixture.name,
        );
    }
}

fn dispatch_output<const IN: usize>(fixture: &Fixture, device: &Device) {
    match fixture.output_shape.len() {
        1 => check::<IN, 1>(fixture, device),
        2 => check::<IN, 2>(fixture, device),
        3 => check::<IN, 3>(fixture, device),
        4 => check::<IN, 4>(fixture, device),
        5 => check::<IN, 5>(fixture, device),
        6 => check::<IN, 6>(fixture, device),
        rank => panic!("reference runner does not handle output rank {rank}"),
    }
}

fn check_fixtures(device: &Device) {
    for fixture in FIXTURES {
        match fixture.input_shape.len() {
            1 => dispatch_output::<1>(fixture, device),
            2 => dispatch_output::<2>(fixture, device),
            3 => dispatch_output::<3>(fixture, device),
            4 => dispatch_output::<4>(fixture, device),
            5 => dispatch_output::<5>(fixture, device),
            6 => dispatch_output::<6>(fixture, device),
            rank => panic!("reference runner does not handle input rank {rank}"),
        }
    }
}

macro_rules! backend_reference {
    ($backend:ident, $factory:ident $(, $reason:literal)?) => {
        mod $backend {
            #[test]
            $(#[ignore = $reason])?
            fn matches_python_einops_values_and_shapes() {
                super::check_fixtures(&super::backend_devices::$factory());
            }
        }
    };
}

backend_reference!(flex, flex);
#[cfg(feature = "test-cpu")]
backend_reference!(cpu, cpu);
#[cfg(feature = "test-wgpu")]
backend_reference!(wgpu, wgpu, "requires a WGPU GPU and driver");
#[cfg(feature = "test-cuda")]
backend_reference!(cuda, cuda, "requires a CUDA GPU and driver");
