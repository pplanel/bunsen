//! The gained RMS norm composed from burn's ops, on any backend.
//!
//! [`rms_norm_gained`](super::rms_norm_gained) takes this path on devices
//! without the fused kernel, and autodiff takes it to differentiate the norm.
//! It computes what [`RmsNormOptions::norm`](super::RmsNormOptions::norm)
//! with `widen_input = F32` does, then the gain: a half input normalized in
//! f32, narrowed, and scaled in its own dtype.

use burn::{
    backend::{
        Backend,
        Scalar,
        Shape,
        TensorMetadata,
        tensor::FloatTensor,
    },
    tensor::FloatDType,
};

/// `x / sqrt(mean(x², last) + eps) · gamma`, normalized in f32 and scaled in
/// `x`'s dtype; `gamma` is `[features]`, the last dim of `x`.
pub fn rms_norm_gained<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    eps: f32,
) -> FloatTensor<B> {
    let dtype = FloatDType::from(x.dtype());
    let rank = x.shape().num_dims();
    let last = rank - 1;
    let wide = match dtype {
        FloatDType::F64 | FloatDType::F32 => x,
        _ => B::float_cast(x, FloatDType::F32),
    };
    let square_mean = B::float_mean_dim(B::float_mul(wide.clone(), wide.clone()), last);
    let rms = B::float_sqrt(B::float_add_scalar(square_mean, Scalar::from(eps)));
    let normed = B::float_div(wide, rms);
    let normed = match FloatDType::from(normed.dtype()) {
        d if d == dtype => normed,
        _ => B::float_cast(normed, dtype),
    };
    let features = gamma.shape()[0];
    let mut dims = alloc::vec![1; rank];
    dims[last] = features;
    let gamma = match FloatDType::from(gamma.dtype()) {
        d if d == dtype => gamma,
        _ => B::float_cast(gamma, dtype),
    };
    B::float_mul(normed, B::float_reshape(gamma, Shape::from(dims)))
}
