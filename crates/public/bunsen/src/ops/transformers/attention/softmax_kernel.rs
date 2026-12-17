//! Fused scaled softmax over the last axis of `[B, H, T_q, T_k]` scores for burn's cube backends.
//!
//! Accumulates in `f32` using hardware plane reductions (`plane_max` + `plane_sum`) and writes
//! back in the input's dtype, replacing 10 separate dispatches per attention layer (`scalar_mul`,
//! `cast bf16->f32`, `max`, `sub`, `exp`, `sum`, `div`, `cast f32->bf16`) with 1 dispatch and
//! zero vectorization-width churn as `T_k` grows during decode.

use burn::Tensor;

/// Attempts `softmax(scores * scale, dim=3)` in `f32` accumulation via one fused CubeCL kernel.
/// Returns `None` on non-Cube devices, autodiff tensors, or when `BUNSEN_FUSED_KERNELS=0`.
pub fn try_fused_scaled_softmax(
    scores: &Tensor<4>,
    scale: f32,
) -> Option<Tensor<4>> {
    #[cfg(feature = "cube-kernels")]
    {
        cube::try_fused_scaled_softmax(scores, scale)
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = (scores, scale);
        None
    }
}

#[cfg(feature = "cube-kernels")]
mod cube {
    use burn::{
        Tensor,
        backend::{BackendTensor, DispatchTensor, DispatchTensorKind},
        tensor::{DType, Shape},
    };
    use burn_cubecl::tensor::CubeTensor;
    use cubecl::{
        ir::{ElemType, FloatKind},
        prelude::*,
    };

    const fn dtype_to_elem(dtype: DType) -> Option<ElemType> {
        match dtype {
            DType::F32 | DType::Flex32 => Some(ElemType::Float(FloatKind::F32)),
            DType::BF16 => Some(ElemType::Float(FloatKind::BF16)),
            DType::F16 => Some(ElemType::Float(FloatKind::F16)),
            DType::F64 => Some(ElemType::Float(FloatKind::F64)),
            _ => None,
        }
    }

    fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !std::env::var_os("BUNSEN_FUSED_KERNELS").is_some_and(|v| v == "0"))
    }

    /// One cube (one hardware plane) reduces one row `[b, h, q, ..]` of `scores` in `f32`.
    #[allow(
        clippy::all,
        clippy::pedantic,
        clippy::nursery,
        clippy::as_conversions,
        clippy::unwrap_used,
        clippy::expect_used,
        reason = "cubecl #[cube] macro expansion generates casts and internal glue"
    )]
    #[cube(launch)]
    fn scaled_softmax_kernel<E: Float>(
        scores: &cubecl::prelude::Tensor<E>,
        out: &mut cubecl::prelude::Tensor<E>,
        scale: f32,
        #[define(E)] dtype: ElemType,
    ) {
        let _ = dtype;
        let h_dim = scores.shape(1);
        let q_dim = scores.shape(2);
        let k_dim = scores.shape(3);

        let row = CUBE_POS_X as usize;
        let q = row % q_dim;
        let rem = row / q_dim;
        let h = rem % h_dim;
        let b = rem / h_dim;

        let in_base = b * scores.stride(0) + h * scores.stride(1) + q * scores.stride(2);
        let in_step = scores.stride(3);
        let out_base = row * k_dim;
        let step = CUBE_DIM_X as usize;

        // Pass 1: row max in f32 (initialized from element 0; k_dim >= 1 is checked on host)
        let mut local_max = f32::cast_from(scores[in_base]) * scale;
        let mut j = UNIT_POS as usize;
        while j < k_dim {
            let v = f32::cast_from(scores[in_base + j * in_step]) * scale;
            local_max = local_max.max(v);
            j += step;
        }
        let row_max = plane_max(local_max);

        // Pass 2: sum of exp(v - row_max) in f32
        let mut local_sum = 0.0_f32;
        let mut j = UNIT_POS as usize;
        while j < k_dim {
            let v = f32::cast_from(scores[in_base + j * in_step]) * scale;
            local_sum += f32::exp(v - row_max);
            j += step;
        }
        let row_sum = plane_sum(local_sum);
        let inv_sum = 1.0_f32 / row_sum;

        // Pass 3: normalize and write output in E
        let mut j = UNIT_POS as usize;
        while j < k_dim {
            let v = f32::cast_from(scores[in_base + j * in_step]) * scale;
            let p = f32::exp(v - row_max) * inv_sum;
            out[out_base + j] = E::cast_from(p);
            j += step;
        }
    }

    pub(super) fn try_fused_scaled_softmax(
        scores: &Tensor<4>,
        scale: f32,
    ) -> Option<Tensor<4>> {
        if !enabled() {
            return None;
        }
        let [b, h, t_q, t_k] = scores.dims();
        let rows = b.checked_mul(h)?.checked_mul(t_q)?;
        if rows == 0 || t_k == 0 {
            return None;
        }
        let dispatch = scores.clone().into_dispatch();
        let scores_cube = match &dispatch.kind {
            DispatchTensorKind::Cube(BackendTensor::Float(cube)) => cube.clone(),
            _ => return None,
        };
        if scores_cube.meta.is_tiled() {
            return None;
        }
        let elem = dtype_to_elem(scores_cube.dtype)?;
        let rows_u32 = u32::try_from(rows).ok()?;
        let total_elems = rows.checked_mul(t_k)?;
        let out_bytes = total_elems.checked_mul(scores_cube.dtype.size())?;

        let client = scores_cube.client.clone();
        let device = scores_cube.device.clone();
        let plane_dim = client.properties().hardware.plane_size_min.max(1);
        let out_handle = client.empty(out_bytes);
        let out_cube = CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::new([b, h, t_q, t_k]),
            out_handle,
            scores_cube.dtype,
        );

        scaled_softmax_kernel::launch(
            &client,
            CubeCount::Static(rows_u32, 1, 1),
            CubeDim::new_1d(plane_dim),
            scores_cube.into_tensor_arg(),
            out_cube.clone().into_tensor_arg(),
            scale,
            elem,
        );

        Some(Tensor::from_dispatch(DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(out_cube)),
            autodiff: dispatch.autodiff,
        }))
    }
}
