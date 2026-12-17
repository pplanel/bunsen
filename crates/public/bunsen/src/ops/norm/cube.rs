//! The gained RMS norm on burn's cube backends: cubek's routines, autotuned
//! by `burn-cubecl`, one launch per norm.

use burn::backend::{
    Shape,
    TensorMetadata,
    ops::FloatTensorOps,
    tensor::FloatTensor,
};
use burn_cubecl::{
    CubeBackend,
    kernel::{
        into_contiguous,
        rms_norm::launch_tuned,
    },
    tensor::CubeTensor,
    tune::GroupPriority,
};
use cubek::rms_norm::kernels::RmsNormCall;

use super::{
    extension::RmsNormOps,
    fallback,
};

impl RmsNormOps for CubeBackend {
    fn rms_norm_gained(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f32,
    ) -> FloatTensor<Self> {
        let shape = x.shape();
        let features = shape[shape.num_dims() - 1];
        let rows = shape.num_elements() / features.max(1);
        if rows == 0 || features == 0 {
            return fallback::rms_norm_gained::<Self>(x, gamma, eps);
        }
        // The routines take the rows dense, one matrix, and a weight of the
        // rows' element.
        let dtype = x.dtype;
        let x = into_contiguous(Self::float_reshape(x, Shape::new([rows, features])));
        let gamma = match gamma.dtype == dtype {
            true => gamma,
            false => Self::float_cast(gamma, dtype.into()),
        };
        let gamma = into_contiguous(gamma);
        let (client, device) = (x.client.clone(), x.device.clone());
        let call = RmsNormCall {
            client: client.clone(),
            input: x.plain(),
            weight: gamma.plain(),
            epsilon: eps,
        };
        let out = launch_tuned(call, &device, GroupPriority::DEFAULT);
        let out = CubeTensor::new(client, out.handle, *out.metadata, device, dtype);
        Self::float_reshape(out, shape)
    }
}
