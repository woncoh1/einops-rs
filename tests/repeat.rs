//! Repeat semantics, Flex storage sharing, and safe use of broadcast results.

#![cfg(feature = "burn")]

use burn_tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use einops_rs::repeat;

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().unwrap()
}

#[test]
fn standalone_repeats_preserve_shared_flex_storage() {
    let source = Tensor::<2>::from_data([[1.0_f32, 2.0], [3.0, 4.0]], &Device::flex());
    assert!(source.can_mut());
    let output: Tensor<3> = repeat(source.clone(), "b d -> b r d", &[("r", 3)]).unwrap();
    assert_eq!(output.dims(), [2, 3, 2]);
    assert_eq!(
        values(&output),
        [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
    );

    // Eager Flex tracks buffer ownership through can_mut. Losing and regaining
    // source uniqueness while only output is alive proves storage sharing.
    // It does not imply that different repeated lanes have separate storage.
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn grouped_input_is_split_before_broadcasting() {
    let source = Tensor::<1>::from_data([0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0], &Device::flex());
    let output: Tensor<3> = repeat(source, "(h d) -> h r d", &[("h", 2), ("r", 2)]).unwrap();
    assert_eq!(output.dims(), [2, 2, 3]);
    assert_eq!(
        values(&output),
        [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0]
    );
}

#[test]
fn multiple_inserted_axes_preserve_shared_flex_storage() {
    let source = Tensor::<1>::from_data([2.0_f32, 5.0], &Device::flex());
    assert!(source.can_mut());
    let output: Tensor<3> = repeat(source.clone(), "d -> a d b", &[("a", 2), ("b", 3)]).unwrap();
    assert_eq!(output.dims(), [2, 2, 3]);
    assert_eq!(
        values(&output),
        [2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0]
    );
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn merging_repeated_axes_distinguishes_blocks_from_interleaving() {
    let source = Tensor::<2>::from_data([[1.0_f32, 2.0], [3.0, 4.0]], &Device::flex());
    let blocks: Tensor<2> = repeat(source.clone(), "b d -> b (r d)", &[("r", 2)]).unwrap();
    let interleaved: Tensor<2> = repeat(source, "b d -> b (d r)", &[("r", 2)]).unwrap();
    assert_eq!(blocks.dims(), [2, 4]);
    assert_eq!(interleaved.dims(), [2, 4]);
    assert_eq!(values(&blocks), [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    assert_eq!(
        values(&interleaved),
        [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    );
}

#[test]
fn unit_repetition_preserves_a_strided_identity() {
    let source =
        Tensor::<2>::from_data([[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]], &Device::flex()).transpose();
    assert!(source.can_mut());
    let output: Tensor<2> = repeat(source.clone(), "h w -> h (r w)", &[("r", 1)]).unwrap();
    assert_eq!(output.dims(), [3, 2]);
    assert_eq!(values(&output), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn singleton_and_ellipsis_patterns_preserve_shape_and_values() {
    let source = Tensor::<2>::from_data([[3.0_f32, 7.0]], &Device::flex());
    let singleton: Tensor<3> =
        repeat(source.clone(), "1 ... d -> r ... d ()", &[("r", 1)]).unwrap();
    assert_eq!(singleton.dims(), [1, 2, 1]);
    assert_eq!(values(&singleton), [3.0, 7.0]);

    // Two elementary output axes match the input rank, but are merged to rank 1.
    let merged: Tensor<1> = repeat(source, "1 d -> (r d)", &[("r", 3)]).unwrap();
    assert_eq!(merged.dims(), [6]);
    assert_eq!(values(&merged), [3.0, 7.0, 3.0, 7.0, 3.0, 7.0]);

    // There are no named or non-singleton elementary axes on the input side.
    let scalar_like = Tensor::<2>::from_data([[9.0_f32]], &Device::flex());
    let copies: Tensor<3> = repeat(scalar_like, "1 () -> r s 1", &[("r", 2), ("s", 3)]).unwrap();
    assert_eq!(copies.dims(), [2, 3, 1]);
    assert_eq!(values(&copies), [9.0; 6]);

    let source = Tensor::<2>::from_data([[1.0_f32, 2.0], [3.0, 4.0]], &Device::flex());
    let copies: Tensor<3> = repeat(source, "... d -> r ... d", &[("r", 2)]).unwrap();
    assert_eq!(copies.dims(), [2, 2, 2]);
    assert_eq!(values(&copies), [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn repeating_a_strided_slice_preserves_shared_flex_storage() {
    let source = Tensor::<2>::from_data(
        [
            [0.0_f32, 1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0],
        ],
        &Device::flex(),
    )
    .slice([1..3, 1..4])
    .transpose();
    assert!(source.can_mut());
    let output: Tensor<3> = repeat(source.clone(), "d b -> b r d", &[("r", 2)]).unwrap();
    assert_eq!(output.dims(), [2, 2, 3]);
    assert_eq!(
        values(&output),
        [
            5.0, 6.0, 7.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 9.0, 10.0, 11.0
        ]
    );
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn broadcast_results_preserve_integer_and_boolean_kinds() {
    let integers = Tensor::<1, Int>::from_data([-2_i32, 3], &Device::flex());
    let repeated: Tensor<2, Int> = repeat(integers, "d -> r d", &[("r", 2)]).unwrap();
    assert_eq!(repeated.dims(), [2, 2]);
    assert_eq!(repeated.dtype(), DType::I32);
    assert_eq!(
        repeated.into_data().try_to_vec::<i32>().unwrap(),
        [-2, 3, -2, 3]
    );

    let booleans = Tensor::<1, Bool>::from_data([true, false], &Device::flex());
    let dtype = booleans.dtype();
    let repeated: Tensor<2, Bool> = repeat(booleans, "d -> d r", &[("r", 3)]).unwrap();
    assert_eq!(repeated.dims(), [2, 3]);
    assert_eq!(repeated.dtype(), dtype);
    assert_eq!(
        repeated.into_data().try_to_vec::<bool>().unwrap(),
        [true, true, true, false, false, false]
    );
}

#[test]
fn many_elementary_axes_retain_general_repeat_support() {
    let source = Tensor::<1>::from_data(
        TensorData::new((0..1024).map(|value| value as f32).collect(), [1024]),
        &Device::flex(),
    );
    let output: Tensor<3> = repeat(
        source,
        "(a b c d e f g h i j) -> r (j i h g f e d c b a) s",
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
            ("r", 2),
            ("s", 2),
        ],
    )
    .unwrap();
    assert_eq!(output.dims(), [2, 1024, 2]);
    // Reversing ten binary coordinates reverses the ten bits of the flat index.
    let expected: Vec<f32> = (0..2)
        .flat_map(|_| {
            (0_u32..1024).flat_map(|index| {
                let value = (index.reverse_bits() >> 22) as f32;
                [value, value]
            })
        })
        .collect();
    assert_eq!(values(&output), expected);
}

#[test]
fn weighted_gradients_sum_across_both_inserted_axes() {
    let device = Device::flex().autodiff();
    let source = Tensor::<1>::from_data([2.0_f32, 5.0], &device).require_grad();
    let output: Tensor<3> = repeat(source.clone(), "d -> a d b", &[("a", 2), ("b", 3)]).unwrap();
    let weights = Tensor::<3>::from_data(
        [
            [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        ],
        &device,
    );
    let gradients = (output * weights).sum().backward();
    let gradient = source.grad(&gradients).expect("source gradient retained");
    // First value: 1+2+3+7+8+9; second value: 4+5+6+10+11+12.
    assert_eq!(values(&gradient), [30.0, 48.0]);
}

#[test]
fn consuming_a_broadcast_view_preserves_other_lanes_and_aliases() {
    let device = Device::flex();
    let source = Tensor::<1>::from_data([1.0_f32, 4.0], &device);
    let output: Tensor<2> = repeat(source.clone(), "d -> r d", &[("r", 3)]).unwrap();
    let sibling = output.clone();
    let replacement = Tensor::<2>::from_data([[9.0_f32, 8.0]], &device);
    let changed = output.slice_assign([1..2, 0..2], replacement);

    assert_eq!(values(&changed), [1.0, 4.0, 9.0, 8.0, 1.0, 4.0]);
    assert_eq!(values(&source), [1.0, 4.0]);
    assert_eq!(values(&sibling), [1.0, 4.0, 1.0, 4.0, 1.0, 4.0]);

    // Even when only the broadcast handle remains, consuming arithmetic must
    // work on every logical element, not mutate overlapping lanes repeatedly.
    drop(source);
    let shifted = sibling + 10.0;
    assert_eq!(values(&shifted), [11.0, 14.0, 11.0, 14.0, 11.0, 14.0]);
    assert_eq!(values(&changed), [1.0, 4.0, 9.0, 8.0, 1.0, 4.0]);

    let unique: Tensor<2> = repeat(
        Tensor::<1>::from_data([1.0_f32, 4.0], &device),
        "d -> r d",
        &[("r", 3)],
    )
    .unwrap();
    // This establishes sole buffer ownership, not a dense or nonoverlapping layout.
    assert!(unique.can_mut());
    let replacement = Tensor::<2>::from_data([[7.0_f32, 6.0]], &device);
    let changed = unique.slice_assign([2..3, 0..2], replacement);
    assert_eq!(values(&changed), [1.0, 4.0, 1.0, 4.0, 7.0, 6.0]);
}
