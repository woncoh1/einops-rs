//! Explicit devices shared by correctness tests and benchmarks.

use burn_tensor::Device;

pub fn flex() -> Device {
    Device::flex()
}

#[cfg(feature = "test-cpu")]
pub fn cpu() -> Device {
    Device::cpu()
}

#[cfg(feature = "test-wgpu")]
pub fn wgpu() -> Device {
    use burn_tensor::{DeviceKind, wgpu::wgpu::DeviceType};
    use std::sync::OnceLock;

    // Explicit WGPU initialization may only happen once per runtime selector.
    static DEVICE: OnceLock<Device> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let (device, setup) = Device::wgpu_options()
                .device_kind(DeviceKind::DefaultDevice)
                .init_with_setup()
                .expect("WGPU initialization failed; a compatible GPU and driver are required");
            let info = setup.adapter.get_info();
            assert!(
                matches!(
                    info.device_type,
                    DeviceType::DiscreteGpu | DeviceType::IntegratedGpu | DeviceType::VirtualGpu
                ),
                "WGPU selected {info:?}; GPU runs must not silently use a CPU/software adapter"
            );
            eprintln!("WGPU adapter: {info:?}");
            device
        })
        .clone()
}

#[cfg(feature = "test-cuda")]
pub fn cuda() -> Device {
    use burn_tensor::Tensor;
    use std::sync::OnceLock;

    static DEVICE: OnceLock<Device> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let index = match std::env::var("EINOPS_CUDA_DEVICE") {
                Ok(value) => value
                    .parse::<usize>()
                    .expect("EINOPS_CUDA_DEVICE must be a nonnegative device index"),
                Err(std::env::VarError::NotPresent) => 0,
                Err(error) => panic!("invalid EINOPS_CUDA_DEVICE: {error}"),
            };
            let device = Device::cuda(index);
            // The constructor is lazy. Force initialization and a real readback.
            let value = Tensor::<1>::from_data([1.0_f32], &device)
                .into_data()
                .try_to_vec::<f32>()
                .expect("CUDA initialization/readback failed");
            assert_eq!(value, [1.0]);
            eprintln!("CUDA device {index}: {:?}", device.identity());
            device
        })
        .clone()
}
