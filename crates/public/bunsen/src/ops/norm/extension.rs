//! The gained RMS norm as a burn backend extension: one kernel on burn's cube
//! backends instead of the ~9 small ones the composed norm launches.

#[cfg(feature = "fusion")]
use burn::backend::Shape;
use burn::backend::{
    Autodiff,
    Backend,
    autodiff::checkpoint::strategy::CheckpointStrategy,
    backend_extension,
    tensor::FloatTensor,
};

use super::fallback;

/// [`rms_norm_gained`](super::rms_norm_gained) as a burn backend extension.
///
/// Implemented for burn's cube backends by cubek's RMS-norm routines, and for
/// `Autodiff` by the composed norm ([`fallback`]), which burn differentiates.
/// Call the free function: it falls back on devices this trait has no
/// implementation for.
#[backend_extension(Cube, Autodiff, Fusion: cfg(feature = "fusion"))]
pub trait RmsNormOps: Backend {
    /// `x / sqrt(mean(x², last) + eps) · gamma`, in `x`'s dtype; `gamma` is
    /// `[features]`, the last dim of `x`.
    #[fusion(dtype = x, shape = same_shape(x))]
    fn rms_norm_gained(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self>;
}

/// The norm's output shape under fusion: the input's.
#[cfg(feature = "fusion")]
fn same_shape(x: &Shape) -> Shape {
    x.clone()
}

/// The composed norm, which autodiff differentiates op by op.
impl<B: RmsNormOps, C: CheckpointStrategy> RmsNormOps for Autodiff<B, C> {
    fn rms_norm_gained(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        fallback::rms_norm_gained::<Self>(x, gamma, eps)
    }
}
