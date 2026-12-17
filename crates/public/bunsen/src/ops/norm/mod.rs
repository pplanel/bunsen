//! # Normalization operations
//!
//! [`RmsNormOptions::norm`] is root-mean-square normalization with no
//! trainable parameters: `x / sqrt(mean(x²) + eps)` over the last axis, the
//! result in the input's dtype. [`RmsNormOptions`] is its value object: `eps`
//! (default `1e-5`), and the dtypes the input is divided in and its mean of
//! squares taken in (by default, the mean in f32 and the division in the
//! input's dtype; the norm seam's `Rms` kind, in `blocks::norm`, widens a half
//! input to f32 for both, as `transformers` does).
//!
//! burn's [`RmsNorm`] module computes the same normalization and then scales
//! by a learnable `gamma`. Use `RmsNorm` when the scale should train; use
//! `RmsNormOptions::norm` for a parameter-free norm (`PyTorch`'s `F.rms_norm`
//! with no weight).
//!
//! [`RmsNorm`]: burn::nn::RmsNorm

mod rms_norm_impl;
pub use rms_norm_impl::*;

pub mod fallback;
#[cfg(feature = "cube-kernels")]
mod cube;
#[cfg(feature = "cube-kernels")]
mod extension;

#[cfg(feature = "cube-kernels")]
pub use extension::RmsNormOps;

use burn::{
    Tensor,
    backend::{
        Backend,
        Dispatch,
    },
    prelude::Device,
};

/// `x / sqrt(mean(x², last) + eps) · gamma`: a half input normalized in f32,
/// narrowed, and scaled by `gamma` (`[features]`) in its own dtype.
///
/// On a cube device in a build with `cube-kernels`, one fused kernel
/// ([`RmsNormOps`]); elsewhere the composed ops of [`fallback`]. The kernel
/// scales in f32 before it narrows, so a half result can differ from the
/// composed one in the last bit.
pub fn rms_norm_gained<const D: usize>(
    x: Tensor<D>,
    gamma: Tensor<1>,
    eps: f32,
) -> Tensor<D> {
    match has_rms_norm_kernel(&x.device()) {
        #[cfg(feature = "cube-kernels")]
        true => Tensor::from_dispatch(<Dispatch as RmsNormOps>::rms_norm_gained(
            x.into_dispatch(),
            gamma.into_dispatch(),
            eps,
        )),
        _ => Tensor::from_dispatch(fallback::rms_norm_gained::<Dispatch>(
            x.into_dispatch(),
            gamma.into_dispatch(),
            eps,
        )),
    }
}

/// Whether this build runs the fused RMS norm on `device`: a cube device, under
/// fusion only with bunsen's `fusion` feature, in a build with `cube-kernels`.
/// `BUNSEN_RMS_NORM_COMPOSED=1` turns it off, to compare the two.
pub fn has_rms_norm_kernel(device: &Device) -> bool {
    #[cfg(feature = "cube-kernels")]
    {
        let name = Dispatch::name(device.as_dispatch());
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| {
            std::env::var_os("BUNSEN_RMS_NORM_COMPOSED").is_some_and(|v| v == "1")
        });
        !off && name.contains("cubecl<") && (cfg!(feature = "fusion") || !name.contains("fusion<"))
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = device;
        false
    }
}
