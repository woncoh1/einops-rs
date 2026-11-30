//! Reduction order, strided inputs, Flex view preservation, and gradients.

#![cfg(feature = "burn")]

use burn_tensor::{DType, Device, Tensor, TensorData};
use einops_rs::{ErrorKind, Reduction, reduce};

const REDUCTIONS: [Reduction; 5] = [
    Reduction::Sum,
    Reduction::Mean,
    Reduction::Min,
    Reduction::Max,
    Reduction::Prod,
];

fn sequence<const D: usize>(shape: [usize; D]) -> Tensor<D> {
    let values = (0..shape.iter().product::<usize>())
        .map(|value| value as f32)
        .collect();
    Tensor::from_data(TensorData::new(values, shape), &Device::flex())
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().unwrap()
}

fn values_f64<const D: usize>(tensor: &Tensor<D>) -> Vec<f64> {
    tensor.to_data().try_to_vec::<f64>().unwrap()
}

#[test]
fn all_reductions_respect_strides_and_slice_offsets() {
    let source = Tensor::<2>::from_data(
        [
            [99.0_f32, 99.0, 99.0, 99.0],
            [99.0, -2.0, 3.0, 4.0],
            [99.0, 6.0, 0.0, -2.0],
        ],
        &Device::flex(),
    )
    .slice([1..3, 1..4])
    .transpose();
    // Logical rows are [-2, 6], [3, 0], and [4, -2].
    for (reduction, expected) in [
        (Reduction::Sum, [4.0, 3.0, 2.0]),
        (Reduction::Mean, [2.0, 1.5, 1.0]),
        (Reduction::Min, [-2.0, 0.0, -2.0]),
        (Reduction::Max, [6.0, 3.0, 4.0]),
        (Reduction::Prod, [-12.0, 0.0, -8.0]),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "h w -> h", reduction, &[]).unwrap();
        assert_eq!(output.dims(), [3]);
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(values(&output), expected, "{reduction:?}");
    }
}

#[test]
fn all_reductions_count_every_broadcast_element() {
    let source = Tensor::<1>::from_data([-2.0_f32, 3.0], &Device::flex()).expand([3, 2]);
    for (reduction, expected) in [
        (Reduction::Sum, [-6.0, 9.0]),
        (Reduction::Mean, [-2.0, 3.0]),
        (Reduction::Min, [-2.0, 3.0]),
        (Reduction::Max, [-2.0, 3.0]),
        (Reduction::Prod, [-8.0, 27.0]),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "r d -> d", reduction, &[]).unwrap();
        assert_eq!(output.dims(), [2]);
        assert_eq!(values(&output), expected, "{reduction:?}");
    }
}

#[test]
fn multiple_axes_preserve_right_to_left_reduction_order() {
    let source = Tensor::<3>::from_data(
        [[[1e20_f64, 1.0], [2.0, 4.0]], [[-1e20, 1.0], [6.0, 8.0]]],
        (&Device::flex(), DType::F64),
    );

    // Each two-element row loses its small addend before the rows are combined.
    // F64 uses Flex's scalar fold, so this does not depend on F32 SIMD lane width.
    for (reduction, expected) in [(Reduction::Sum, [0.0, 20.0]), (Reduction::Mean, [0.0, 5.0])] {
        let output: Tensor<1> = reduce(source.clone(), "a b c -> b", reduction, &[]).unwrap();
        let (native, reversed, collapsed) = match reduction {
            Reduction::Sum => (
                source.clone().sum_dim(2).sum_dim(0).reshape([2]),
                source.clone().sum_dim(0).sum_dim(2).reshape([2]),
                source
                    .clone()
                    .permute([1, 0, 2])
                    .reshape([2, 4])
                    .sum_dim(1)
                    .reshape([2]),
            ),
            Reduction::Mean => (
                source.clone().mean_dim(2).mean_dim(0).reshape([2]),
                source.clone().mean_dim(0).mean_dim(2).reshape([2]),
                source
                    .clone()
                    .permute([1, 0, 2])
                    .reshape([2, 4])
                    .mean_dim(1)
                    .reshape([2]),
            ),
            _ => unreachable!(),
        };
        assert_eq!(output.dims(), [2]);
        assert_eq!(values_f64(&output), expected, "{reduction:?}");
        assert_eq!(values_f64(&output), values_f64(&native));
        assert_ne!(values_f64(&output), values_f64(&reversed));
        assert_ne!(values_f64(&output), values_f64(&collapsed));
    }
}

#[test]
fn grouped_axes_preserve_pooling_and_output_order() {
    // Two elementary axes match OUT, but the actual input must first be split.
    let source = sequence([6]);
    let columns: Tensor<2> = reduce(source, "(h d) -> d 1", Reduction::Mean, &[("h", 2)]).unwrap();
    assert_eq!(columns.dims(), [3, 1]);
    assert_eq!(values(&columns), [1.5, 2.5, 3.5]);

    let source = sequence([4, 4]);
    let axes = [("p", 2), ("q", 2)];
    let pooled: Tensor<4> = reduce(
        source.clone(),
        "(h p) (w q) -> w h 1 1",
        Reduction::Mean,
        &axes,
    )
    .unwrap();
    assert_eq!(pooled.dims(), [2, 2, 1, 1]);
    assert_eq!(values(&pooled), [2.5, 10.5, 4.5, 12.5]);

    // Merging those retained axes also exercises the general execution path.
    let grouped: Tensor<1> =
        reduce(source, "(h p) (w q) -> (w h)", Reduction::Mean, &axes).unwrap();
    assert_eq!(grouped.dims(), [4]);
    assert_eq!(values(&grouped), [2.5, 10.5, 4.5, 12.5]);
}

#[test]
fn full_reductions_preserve_f64_precision() {
    let source = Tensor::<2>::from_data(
        [[16_777_217.0_f64, -2.0], [3.0, 4.0]],
        (&Device::flex(), DType::F64),
    );
    for (reduction, expected) in [
        (Reduction::Sum, 16_777_222.0),
        (Reduction::Mean, 4_194_305.5),
        (Reduction::Min, -2.0),
        (Reduction::Max, 16_777_217.0),
        (Reduction::Prod, -402_653_208.0),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "h w -> 1", reduction, &[]).unwrap();
        assert_eq!(output.dims(), [1]);
        assert_eq!(output.dtype(), DType::F64);
        assert_eq!(values_f64(&output), [expected], "{reduction:?}");
    }
}

#[test]
fn no_reduction_patterns_preserve_strided_flex_views() {
    let source = sequence([2, 3]).transpose();
    assert!(source.can_mut());
    for reduction in REDUCTIONS {
        for (pattern, shape, expected) in [
            ("h w -> h w", [3, 2], [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]),
            ("h w -> w h", [2, 3], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        ] {
            let output: Tensor<2> = reduce(source.clone(), pattern, reduction, &[]).unwrap();
            assert_eq!(output.dims(), shape);
            assert_eq!(values(&output), expected, "{pattern} / {reduction:?}");

            // On eager Flex, losing and regaining buffer uniqueness while only
            // output is alive proves sharing; it does not prove a dense layout.
            assert!(!source.can_mut(), "{pattern} / {reduction:?}");
            drop(output);
            assert!(source.can_mut());
        }
    }
}

#[test]
fn singleton_reductions_preserve_strided_flex_views() {
    let source = sequence([2, 1, 3]).swap_dims(0, 2);
    assert!(source.can_mut());
    for reduction in REDUCTIONS {
        for pattern in ["h s w -> h 1 w", "h () w -> h 1 w"] {
            let output: Tensor<3> = reduce(source.clone(), pattern, reduction, &[]).unwrap();
            assert_eq!(output.dims(), [3, 1, 2]);
            assert_eq!(values(&output), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
            assert!(!source.can_mut(), "{pattern} / {reduction:?}");
            drop(output);
            assert!(source.can_mut());
        }
    }

    // Literal singletons leave no elementary axes and must not create Tensor<0>.
    let scalar_like = Tensor::<2>::from_data([[9.0_f32]], &Device::flex());
    let output: Tensor<1> = reduce(scalar_like, "1 () -> 1", Reduction::Prod, &[]).unwrap();
    assert_eq!(values(&output), [9.0]);
}

#[test]
fn many_elementary_axes_retain_general_reduce_support() {
    let output: Tensor<1> = reduce(
        sequence([1024]),
        "(a b c d e f g h i j) -> (j a)",
        Reduction::Sum,
        &[
            ("a", 2),
            ("b", 2),
            ("c", 2),
            ("d", 2),
            ("e", 2),
            ("f", 2),
            ("g", 2),
            ("h", 2),
            ("i", 2),
        ],
    )
    .unwrap();
    assert_eq!(output.dims(), [4]);
    // For fixed a and j, the 256 values are 512*a + 2*k + j, k=0..255.
    assert_eq!(values(&output), [65_280.0, 196_352.0, 65_536.0, 196_608.0]);
}

#[test]
fn weighted_sum_and_mean_gradients_follow_reordered_axes() {
    for (reduction, expected) in [
        (
            Reduction::Sum,
            [
                2.0, 10.0, 2.0, 10.0, 6.0, 14.0, 6.0, 14.0, 2.0, 10.0, 2.0, 10.0, 6.0, 14.0, 6.0,
                14.0,
            ],
        ),
        (
            Reduction::Mean,
            [
                0.5, 2.5, 0.5, 2.5, 1.5, 3.5, 1.5, 3.5, 0.5, 2.5, 0.5, 2.5, 1.5, 3.5, 1.5, 3.5,
            ],
        ),
    ] {
        let device = Device::flex().autodiff();
        let source = Tensor::<4>::from_data(
            TensorData::new((1..=16).map(|value| value as f32).collect(), [2, 2, 2, 2]),
            &device,
        )
        .require_grad();
        let output: Tensor<2> = reduce(
            source.clone().swap_dims(0, 1),
            "a b c d -> d a",
            reduction,
            &[],
        )
        .unwrap();
        let weights = Tensor::<2>::from_data([[2.0_f32, 6.0], [10.0, 14.0]], &device);
        let gradients = (output * weights).sum().backward();
        let gradient = source.grad(&gradients).expect("source gradient retained");
        assert_eq!(values(&gradient), expected, "{reduction:?}");
    }
}

#[test]
fn product_gradients_handle_single_and_multiple_zero_factors() {
    let device = Device::flex().autodiff();
    let source = Tensor::<2>::from_data(
        [[0.0_f32, 2.0, 3.0], [4.0, 0.0, 5.0], [0.0, 0.0, 2.0]],
        &device,
    )
    .require_grad();
    let output: Tensor<1> = reduce(source.clone(), "b d -> b", Reduction::Prod, &[]).unwrap();
    assert_eq!(values(&output), [0.0, 0.0, 0.0]);
    let weights = Tensor::<1>::from_data([1.0_f32, 2.0, 3.0], &device);
    let gradients = (output * weights).sum().backward();
    let gradient = source.grad(&gradients).expect("source gradient retained");
    assert_eq!(
        values(&gradient),
        [6.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn no_reduction_fast_paths_still_validate_shape_and_axes() {
    let source = sequence([2, 3]);
    let error = reduce::<2, 3>(source.clone(), "h w -> h w", Reduction::Sum, &[]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RankMismatch);

    for (axes, kind) in [
        (&[("h", 3)][..], ErrorKind::InvalidShape),
        (&[("typo", 2)][..], ErrorKind::InvalidAxes),
        (&[("h", 2), ("h", 2)][..], ErrorKind::InvalidAxes),
    ] {
        let error =
            reduce::<2, 2>(source.clone(), "h w -> h w", Reduction::Mean, axes).unwrap_err();
        assert_eq!(error.kind(), kind);
    }
}
