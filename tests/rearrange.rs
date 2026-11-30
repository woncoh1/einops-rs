//! Regression tests for rearrangement execution and Flex view preservation.

#![cfg(feature = "burn")]

use burn_tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use einops_rs::rearrange;

fn sequence<const D: usize>(shape: [usize; D]) -> Tensor<D> {
    let values = (0..shape.iter().product::<usize>())
        .map(|value| value as f32)
        .collect();
    Tensor::from_data(TensorData::new(values, shape), &Device::flex())
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().unwrap()
}

#[test]
fn split_heads_preserves_shared_flex_storage() {
    let source = sequence([2, 3, 8]);
    assert!(source.can_mut());

    let output: Tensor<4> = rearrange(source.clone(), "b t (h d) -> b h t d", &[("h", 2)]).unwrap();
    assert_eq!(output.dims(), [2, 2, 3, 4]);
    let expected: Vec<f32> = (0..2)
        .flat_map(|b| {
            (0..2).flat_map(move |h| {
                (0..3).flat_map(move |t| (0..4).map(move |d| ((b * 3 + t) * 8 + h * 4 + d) as f32))
            })
        })
        .collect();
    assert_eq!(values(&output), expected);

    // On eager Flex, can_mut tracks unique ownership. With only these two
    // tensors alive, losing and regaining uniqueness proves storage sharing.
    assert!(!source.can_mut());
    assert!(!output.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn pure_permutation_preserves_a_strided_flex_view() {
    let source = sequence([2, 3, 4]).swap_dims(0, 1);
    assert!(source.can_mut());

    let output: Tensor<3> = rearrange(source.clone(), "h b d -> b d h", &[]).unwrap();
    assert_eq!(output.dims(), [2, 4, 3]);
    assert_eq!(
        values(&output),
        [
            0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 12.0, 16.0, 20.0, 13.0,
            17.0, 21.0, 14.0, 18.0, 22.0, 15.0, 19.0, 23.0,
        ]
    );
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn identity_preserves_a_strided_flex_view() {
    let source = sequence([2, 3]).transpose();
    assert!(source.can_mut());

    let output: Tensor<2> = rearrange(source.clone(), "h w -> h w", &[]).unwrap();
    assert_eq!(output.dims(), [3, 2]);
    assert_eq!(values(&output), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert!(!source.can_mut());
    drop(output);
    assert!(source.can_mut());
}

#[test]
fn singleton_edits_preserve_logical_order_of_strided_input() {
    let source = sequence([2, 3]).transpose();
    let expanded: Tensor<4> = rearrange(source, "h w -> 1 h () w", &[]).unwrap();
    assert_eq!(expanded.dims(), [1, 3, 1, 2]);
    assert_eq!(values(&expanded), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    // Changing singleton dimensions may materialize a strided tensor in Burn;
    // only its logical values and dimensions are part of this assertion.
    let squeezed: Tensor<2> = rearrange(expanded, "1 h () w -> w h", &[]).unwrap();
    assert_eq!(squeezed.dims(), [2, 3]);
    assert_eq!(values(&squeezed), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn split_permute_and_merge_respect_strides_and_slice_offsets() {
    let source = sequence([4, 6]).slice([1..4, 1..5]).transpose();
    let output: Tensor<2> = rearrange(source, "(h p) w -> (p w) h", &[("p", 2)]).unwrap();
    assert_eq!(output.dims(), [6, 2]);
    assert_eq!(
        values(&output),
        [
            7.0, 9.0, 13.0, 15.0, 19.0, 21.0, 8.0, 10.0, 14.0, 16.0, 20.0, 22.0
        ]
    );
}

#[test]
fn split_permutation_preserves_integer_kind_and_values() {
    let source = Tensor::<2, Int>::from_data(
        [[0_i32, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]],
        &Device::flex(),
    );
    let output: Tensor<3, Int> = rearrange(source, "b (h d) -> h b d", &[("h", 2)]).unwrap();
    assert_eq!(output.dims(), [2, 2, 3]);
    assert_eq!(output.dtype(), DType::I32);
    assert_eq!(
        output.into_data().try_to_vec::<i32>().unwrap(),
        [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]
    );
}

#[test]
fn split_permute_merge_preserves_boolean_kind_and_values() {
    let source = Tensor::<2, Bool>::from_data(
        [[true, false, true, true], [false, false, true, false]],
        &Device::flex(),
    );
    let dtype = source.dtype();
    let output: Tensor<2, Bool> = rearrange(source, "b (h d) -> h (b d)", &[("h", 2)]).unwrap();
    assert_eq!(output.dims(), [2, 4]);
    assert_eq!(output.dtype(), dtype);
    assert_eq!(
        output.into_data().try_to_vec::<bool>().unwrap(),
        [true, false, false, false, true, true, true, false]
    );
}

#[test]
fn weighted_gradients_follow_contiguous_and_strided_rearrangements() {
    for strided in [false, true] {
        let device = Device::flex().autodiff();
        let source = Tensor::<2>::from_data(
            [
                [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            ],
            &device,
        )
        .require_grad();
        let (input, pattern) = if strided {
            (source.clone().transpose(), "(h d) b -> h b d")
        } else {
            (source.clone(), "b (h d) -> h b d")
        };
        let output: Tensor<3> = rearrange(input, pattern, &[("h", 2)]).unwrap();
        let weights = Tensor::<3>::from_data(
            [
                [[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            ],
            &device,
        );
        let gradients = (output * weights).sum().backward();
        let gradient = source.grad(&gradients).expect("source gradient retained");
        assert_eq!(
            values(&gradient),
            [
                1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0
            ],
            "strided={strided}",
        );
    }
}
