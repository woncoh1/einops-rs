//! Shared numerical and autodiff regressions; storage-sharing checks stay Flex-specific.

#![cfg(feature = "burn")]

use burn_tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use einops_rs::{Reduction, rearrange, reduce, repeat};

#[path = "support/backends.rs"]
mod backend_devices;

fn sequence<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    let values = (0..shape.iter().product::<usize>())
        .map(|value| value as f32)
        .collect();
    Tensor::from_data(TensorData::new(values, shape), (device, DType::F32))
}

fn assert_f32<const D: usize>(
    tensor: &Tensor<D>,
    shape: [usize; D],
    expected: &[f32],
    device: &Device,
) {
    assert_eq!(tensor.dims(), shape);
    assert_eq!(tensor.dtype(), DType::F32);
    assert_eq!(tensor.device(), *device);
    let actual = tensor.to_data().try_to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-5 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: actual {actual}, expected {expected}",
        );
    }
}

fn strided_rearrange(device: &Device) {
    let source = sequence([4, 6], device).slice([1..4, 1..5]).transpose();
    let merged: Tensor<2> = rearrange(source, "(h p) w -> (p w) h", &[("p", 2)]).unwrap();
    assert_f32(
        &merged,
        [6, 2],
        &[
            7.0, 9.0, 13.0, 15.0, 19.0, 21.0, 8.0, 10.0, 14.0, 16.0, 20.0, 22.0,
        ],
        device,
    );

    let source = sequence([2, 3, 4], device).swap_dims(0, 1);
    let permuted: Tensor<3> = rearrange(source, "h b d -> b d h", &[]).unwrap();
    assert_f32(
        &permuted,
        [2, 4, 3],
        &[
            0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 12.0, 16.0, 20.0, 13.0,
            17.0, 21.0, 14.0, 18.0, 22.0, 15.0, 19.0, 23.0,
        ],
        device,
    );
}

fn repeat_layouts_and_aliases(device: &Device) {
    let source = sequence([3, 4], device).slice([1..3, 1..4]).transpose();
    let repeated: Tensor<3> = repeat(source, "d b -> b r d", &[("r", 2)]).unwrap();
    assert_f32(
        &repeated,
        [2, 2, 3],
        &[
            5.0, 6.0, 7.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 9.0, 10.0, 11.0,
        ],
        device,
    );

    let source = Tensor::<1>::from_data([1.0_f32, 4.0], (device, DType::F32));
    let blocks: Tensor<1> = repeat(source.clone(), "d -> (r d)", &[("r", 3)]).unwrap();
    let interleaved: Tensor<1> = repeat(source.clone(), "d -> (d r)", &[("r", 3)]).unwrap();
    assert_f32(&blocks, [6], &[1.0, 4.0, 1.0, 4.0, 1.0, 4.0], device);
    assert_f32(&interleaved, [6], &[1.0, 1.0, 1.0, 4.0, 4.0, 4.0], device);

    let repeated: Tensor<2> = repeat(source.clone(), "d -> r d", &[("r", 3)]).unwrap();
    let sibling = repeated.clone();
    let changed = repeated.slice_assign(
        [1..2, 0..2],
        Tensor::from_data([[9.0_f32, 8.0]], (device, DType::F32)),
    );
    assert_f32(&changed, [3, 2], &[1.0, 4.0, 9.0, 8.0, 1.0, 4.0], device);
    assert_f32(&source, [2], &[1.0, 4.0], device);
    assert_f32(&sibling, [3, 2], &[1.0, 4.0, 1.0, 4.0, 1.0, 4.0], device);

    // Consuming arithmetic must update logical lanes independently.
    let shifted = sibling + 10.0;
    assert_f32(
        &shifted,
        [3, 2],
        &[11.0, 14.0, 11.0, 14.0, 11.0, 14.0],
        device,
    );
    assert_f32(&changed, [3, 2], &[1.0, 4.0, 9.0, 8.0, 1.0, 4.0], device);

    // Also exercise consuming updates with no other source/output handle alive.
    let unique: Tensor<2> = repeat(
        Tensor::<1>::from_data([1.0_f32, 4.0], (device, DType::F32)),
        "d -> r d",
        &[("r", 3)],
    )
    .unwrap();
    let changed = unique.slice_assign(
        [2..3, 0..2],
        Tensor::from_data([[7.0_f32, 6.0]], (device, DType::F32)),
    );
    assert_f32(&changed, [3, 2], &[1.0, 4.0, 1.0, 4.0, 7.0, 6.0], device);
}

fn reductions_on_strides_and_broadcasts(device: &Device) {
    let source = Tensor::<2>::from_data(
        [
            [99.0_f32; 4],
            [99.0, -2.0, 3.0, 4.0],
            [99.0, 6.0, 0.0, -2.0],
        ],
        (device, DType::F32),
    )
    .slice([1..3, 1..4])
    .transpose();
    for (reduction, expected) in [
        (Reduction::Sum, [4.0, 3.0, 2.0]),
        (Reduction::Mean, [2.0, 1.5, 1.0]),
        (Reduction::Min, [-2.0, 0.0, -2.0]),
        (Reduction::Max, [6.0, 3.0, 4.0]),
        (Reduction::Prod, [-12.0, 0.0, -8.0]),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "h w -> h", reduction, &[]).unwrap();
        assert_f32(&output, [3], &expected, device);
    }

    let source = Tensor::<1>::from_data([-2.0_f32, 3.0], (device, DType::F32)).expand([3, 2]);
    for (reduction, expected) in [
        (Reduction::Sum, [-6.0, 9.0]),
        (Reduction::Mean, [-2.0, 3.0]),
        (Reduction::Min, [-2.0, 3.0]),
        (Reduction::Max, [-2.0, 3.0]),
        (Reduction::Prod, [-8.0, 27.0]),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "r d -> d", reduction, &[]).unwrap();
        assert_f32(&output, [2], &expected, device);
    }
}

fn grouped_and_full_reductions(device: &Device) {
    let split: Tensor<2> = reduce(
        sequence([6], device),
        "(h d) -> d 1",
        Reduction::Mean,
        &[("h", 2)],
    )
    .unwrap();
    assert_f32(&split, [3, 1], &[1.5, 2.5, 3.5], device);

    let source = sequence([4, 4], device);
    let axes = [("p", 2), ("q", 2)];
    let pooled: Tensor<4> = reduce(
        source.clone(),
        "(h p) (w q) -> w h 1 1",
        Reduction::Mean,
        &axes,
    )
    .unwrap();
    let merged: Tensor<1> = reduce(source, "(h p) (w q) -> (w h)", Reduction::Mean, &axes).unwrap();
    assert_f32(&pooled, [2, 2, 1, 1], &[2.5, 10.5, 4.5, 12.5], device);
    assert_f32(&merged, [4], &[2.5, 10.5, 4.5, 12.5], device);

    let source = Tensor::<2>::from_data([[1.0_f32, -2.0], [3.0, 4.0]], (device, DType::F32));
    for (reduction, expected) in [
        (Reduction::Sum, 6.0),
        (Reduction::Mean, 1.5),
        (Reduction::Min, -2.0),
        (Reduction::Max, 4.0),
        (Reduction::Prod, -24.0),
    ] {
        let output: Tensor<1> = reduce(source.clone(), "h w -> 1", reduction, &[]).unwrap();
        assert_f32(&output, [1], &[expected], device);
    }
}

fn singletons_and_identity(device: &Device) {
    let source = sequence([2, 1, 3], device).swap_dims(0, 2);
    let expected = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0];
    let identity: Tensor<3> = rearrange(source.clone(), "h 1 w -> h 1 w", &[]).unwrap();
    let repeated: Tensor<3> = repeat(source.clone(), "h 1 w -> h 1 (r w)", &[("r", 1)]).unwrap();
    let reduced: Tensor<3> = reduce(source, "h s w -> h 1 w", Reduction::Prod, &[]).unwrap();
    for output in [&identity, &repeated, &reduced] {
        assert_f32(output, [3, 1, 2], &expected, device);
    }

    let scalar_like = Tensor::<2>::from_data([[9.0_f32]], (device, DType::F32));
    let copies: Tensor<3> =
        repeat(scalar_like.clone(), "1 () -> r s 1", &[("r", 2), ("s", 3)]).unwrap();
    let reduced: Tensor<1> = reduce(scalar_like, "1 () -> 1", Reduction::Sum, &[]).unwrap();
    assert_f32(&copies, [2, 3, 1], &[9.0; 6], device);
    assert_f32(&reduced, [1], &[9.0], device);
}

fn integer_and_boolean_kinds(device: &Device) {
    let source = Tensor::<2, Int>::from_data(
        [[0_i32, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]],
        (device, DType::I32),
    );
    let rearranged: Tensor<3, Int> = rearrange(source, "b (h d) -> h b d", &[("h", 2)]).unwrap();
    assert_eq!(rearranged.dims(), [2, 2, 3]);
    assert_eq!(rearranged.dtype(), DType::I32);
    assert_eq!(rearranged.device(), *device);
    assert_eq!(
        rearranged.to_data().try_to_vec::<i32>().unwrap(),
        [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]
    );
    let repeated: Tensor<3, Int> = repeat(rearranged, "h b d -> h b (r d)", &[("r", 2)]).unwrap();
    assert_eq!(repeated.dims(), [2, 2, 6]);
    assert_eq!(repeated.dtype(), DType::I32);
    assert_eq!(repeated.device(), *device);
    assert_eq!(
        repeated.into_data().try_to_vec::<i32>().unwrap(),
        [
            0, 1, 2, 0, 1, 2, 6, 7, 8, 6, 7, 8, 3, 4, 5, 3, 4, 5, 9, 10, 11, 9, 10, 11
        ]
    );

    let source = Tensor::<2, Bool>::from_data(
        [[true, false, true, true], [false, false, true, false]],
        device,
    );
    let dtype = source.dtype();
    let rearranged: Tensor<2, Bool> = rearrange(source, "b (h d) -> h (b d)", &[("h", 2)]).unwrap();
    assert_eq!(rearranged.dims(), [2, 4]);
    assert_eq!(rearranged.dtype(), dtype);
    assert_eq!(rearranged.device(), *device);
    assert_eq!(
        rearranged.to_data().try_to_vec_as::<bool>().unwrap(),
        [true, false, false, false, true, true, true, false]
    );
    let repeated: Tensor<3, Bool> = repeat(rearranged, "h d -> h d r", &[("r", 2)]).unwrap();
    assert_eq!(repeated.dims(), [2, 4, 2]);
    assert_eq!(repeated.dtype(), dtype);
    assert_eq!(repeated.device(), *device);
    assert_eq!(
        repeated.into_data().try_to_vec_as::<bool>().unwrap(),
        [
            true, true, false, false, false, false, false, false, true, true, true, true, true,
            true, false, false
        ]
    );
}

fn many_elementary_axes(device: &Device) {
    let source = sequence([1024], device);
    let axes = [
        ("a", 2),
        ("b", 2),
        ("c", 2),
        ("d", 2),
        ("e", 2),
        ("f", 2),
        ("g", 2),
        ("h", 2),
        ("i", 2),
    ];
    let reversed: Vec<f32> = (0_u32..1024)
        .map(|index| (index.reverse_bits() >> 22) as f32)
        .collect();
    let rearranged: Tensor<1> = rearrange(
        source.clone(),
        "(a b c d e f g h i j) -> (j i h g f e d c b a)",
        &axes,
    )
    .unwrap();
    assert_f32(&rearranged, [1024], &reversed, device);

    let mut repeated_axes = axes.to_vec();
    repeated_axes.extend([("r", 2), ("s", 2)]);
    let repeated: Tensor<3> = repeat(
        source.clone(),
        "(a b c d e f g h i j) -> r (j i h g f e d c b a) s",
        &repeated_axes,
    )
    .unwrap();
    let expected: Vec<f32> = (0..2)
        .flat_map(|_| reversed.iter().flat_map(|&value| [value, value]))
        .collect();
    assert_f32(&repeated, [2, 1024, 2], &expected, device);

    let reduced: Tensor<1> = reduce(
        source,
        "(a b c d e f g h i j) -> (j a)",
        Reduction::Sum,
        &axes,
    )
    .unwrap();
    assert_f32(
        &reduced,
        [4],
        &[65_280.0, 196_352.0, 65_536.0, 196_608.0],
        device,
    );
}

fn gradients(device: &Device) {
    let autodiff = device.clone().autodiff();
    let source = Tensor::<2>::from_data(
        [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]],
        (&autodiff, DType::F32),
    )
    .require_grad();
    let rearranged: Tensor<2> = rearrange(source.clone().transpose(), "d b -> b d", &[]).unwrap();
    let repeated: Tensor<3> = repeat(rearranged, "b d -> r b d", &[("r", 2)]).unwrap();
    let weights = Tensor::<3>::from_data(
        [
            [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        ],
        (&autodiff, DType::F32),
    );
    let reduced: Tensor<1> =
        reduce(repeated * weights, "r b d -> b", Reduction::Mean, &[]).unwrap();
    assert!(reduced.is_tracked());
    assert_eq!(reduced.device(), *device);
    let weights = Tensor::<1>::from_data([6.0_f32, 12.0], (&autodiff, DType::F32));
    let grads = (reduced * weights).sum().backward();
    let gradient = source.grad(&grads).expect("source gradient retained");
    // Each input receives two repeat weights / 6, times its final row weight.
    assert_f32(
        &gradient,
        [2, 3],
        &[8.0, 10.0, 12.0, 28.0, 32.0, 36.0],
        device,
    );

    let source = Tensor::<2>::from_data(
        [[0.0_f32, 2.0, 3.0], [4.0, 0.0, 5.0], [0.0, 0.0, 2.0]],
        (&autodiff, DType::F32),
    )
    .require_grad();
    let product: Tensor<1> = reduce(source.clone(), "b d -> b", Reduction::Prod, &[]).unwrap();
    let weights = Tensor::<1>::from_data([1.0_f32, 2.0, 3.0], (&autodiff, DType::F32));
    let grads = (product * weights).sum().backward();
    let gradient = source.grad(&grads).expect("product gradient retained");
    assert_f32(
        &gradient,
        [3, 3],
        &[6.0, 0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0, 0.0],
        device,
    );
}

macro_rules! backend_tests {
    ($backend:ident, $factory:ident $(, $reason:literal)?) => {
        mod $backend {
            #[test]
            $(#[ignore = $reason])?
            fn strided_rearrange() {
                super::strided_rearrange(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn repeat_layouts_and_aliases() {
                super::repeat_layouts_and_aliases(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn reductions_on_strides_and_broadcasts() {
                super::reductions_on_strides_and_broadcasts(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn grouped_and_full_reductions() {
                super::grouped_and_full_reductions(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn singletons_and_identity() {
                super::singletons_and_identity(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn integer_and_boolean_kinds() {
                super::integer_and_boolean_kinds(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn many_elementary_axes() {
                super::many_elementary_axes(&super::backend_devices::$factory());
            }
            #[test]
            $(#[ignore = $reason])?
            fn gradients() {
                super::gradients(&super::backend_devices::$factory());
            }
        }
    };
}

backend_tests!(flex, flex);
#[cfg(feature = "test-cpu")]
backend_tests!(cpu, cpu);
#[cfg(feature = "test-wgpu")]
backend_tests!(wgpu, wgpu, "requires a WGPU GPU and driver");
#[cfg(feature = "test-cuda")]
backend_tests!(cuda, cuda, "requires a CUDA GPU and driver");
