//! Fused rotary position embedding (`RoPE`) kernel for burn's cube backends.
//!
//! Replaces the composed path (`slice_dim` × 2, `cos`/`sin` casts, 6 elementwise binary ops, and
//! `Tensor::cat` with 2 `slice_assign` launches) with a single GPU dispatch per tensor.

use burn::Tensor;

/// Attempts to apply `RoPE` in a single fused CubeCL kernel. Returns `None` on non-Cube devices,
/// autodiff tensors, partial rotary (`rotary_dim < head_dim`), or when `BUNSEN_FUSED_KERNELS=0`.
#[allow(clippy::too_many_arguments)]
pub fn try_fused_rope(
    input: &Tensor<4>,
    cos: &Tensor<4>,
    sin: &Tensor<4>,
    forward: bool,
    interleaved: bool,
    widen_f32: bool,
) -> Option<Tensor<4>> {
    #[cfg(feature = "cube-kernels")]
    {
        cube::try_fused_rope(input, cos, sin, forward, interleaved, widen_f32)
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = (input, cos, sin, forward, interleaved, widen_f32);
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

    /// Rotates every `(x0, x1)` pair of `input [B, T, H, D]` using `cos`/`sin [1, T, 1, D/2]`.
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
    fn rope_kernel<E: Float, C: Float>(
        input: &cubecl::prelude::Tensor<E>,
        cos: &cubecl::prelude::Tensor<C>,
        sin: &cubecl::prelude::Tensor<C>,
        out: &mut cubecl::prelude::Tensor<E>,
        #[comptime] forward: bool,
        #[comptime] interleaved: bool,
        #[comptime] widen_f32: bool,
        #[define(E, C)] dtypes: [ElemType; 2],
    ) {
        let _ = dtypes;
        let b_dim = input.shape(0);
        let t_dim = input.shape(1);
        let h_dim = input.shape(2);
        let d_dim = input.shape(3);
        let half = d_dim / 2;
        let total_pairs = b_dim * t_dim * h_dim * half;
        let idx = ABSOLUTE_POS as usize;
        if idx >= total_pairs {
            terminate!();
        }

        let pair = idx % half;
        let rem = idx / half;
        let h = rem % h_dim;
        let rem = rem / h_dim;
        let t = rem % t_dim;
        let b = rem / t_dim;

        let d0 = if interleaved { pair * 2 } else { pair };
        let d1 = if interleaved {
            pair * 2 + 1
        } else {
            pair + half
        };

        let in_base = b * input.stride(0) + t * input.stride(1) + h * input.stride(2);
        let in_s3 = input.stride(3);
        let x0 = input[in_base + d0 * in_s3];
        let x1 = input[in_base + d1 * in_s3];

        let angle_idx = t * cos.stride(1) + pair * cos.stride(3);
        let sin_idx = t * sin.stride(1) + pair * sin.stride(3);
        let c_raw = cos[angle_idx];
        let s_raw = sin[sin_idx];

        let out_base = ((b * t_dim + t) * h_dim + h) * d_dim;
        if widen_f32 {
            let x0f = f32::cast_from(x0);
            let x1f = f32::cast_from(x1);
            let cf = f32::cast_from(c_raw);
            let sf = f32::cast_from(s_raw);
            let (y0, y1) = if forward {
                (x0f * cf - x1f * sf, x1f * cf + x0f * sf)
            } else {
                (x0f * cf + x1f * sf, x1f * cf - x0f * sf)
            };
            out[out_base + d0] = E::cast_from(y0);
            out[out_base + d1] = E::cast_from(y1);
        } else {
            let c = E::cast_from(c_raw);
            let s = E::cast_from(s_raw);
            let (y0, y1) = if forward {
                (x0 * c - x1 * s, x1 * c + x0 * s)
            } else {
                (x0 * c + x1 * s, x1 * c - x0 * s)
            };
            out[out_base + d0] = y0;
            out[out_base + d1] = y1;
        }
    }

    fn as_cube(tensor: &Tensor<4>) -> Option<(CubeTensor, DispatchTensor)> {
        let dispatch = tensor.clone().into_dispatch();
        let cube = match &dispatch.kind {
            DispatchTensorKind::Cube(BackendTensor::Float(cube)) => cube.clone(),
            _ => return None,
        };
        Some((cube, dispatch))
    }

    pub(super) fn try_fused_rope(
        input: &Tensor<4>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        forward: bool,
        interleaved: bool,
        widen_f32: bool,
    ) -> Option<Tensor<4>> {
        if !enabled() {
            return None;
        }
        let [b, t, h, d] = input.dims();
        let half = cos.dims()[3];
        if half == 0 || 2 * half != d || b == 0 || t == 0 || h == 0 {
            return None;
        }
        let (x_cube, x_dispatch) = as_cube(input)?;
        let (cos_cube, _) = as_cube(cos)?;
        let (sin_cube, _) = as_cube(sin)?;
        if x_cube.meta.is_tiled()
            || cos_cube.meta.is_tiled()
            || sin_cube.meta.is_tiled()
            || cos_cube.dtype != sin_cube.dtype
        {
            return None;
        }

        let elem_x = dtype_to_elem(x_cube.dtype)?;
        let elem_c = dtype_to_elem(cos_cube.dtype)?;

        let total_pairs = b.checked_mul(t)?.checked_mul(h)?.checked_mul(half)?;
        let total_elems = total_pairs.checked_mul(2)?;
        let out_bytes = total_elems.checked_mul(x_cube.dtype.size())?;

        let client = x_cube.client.clone();
        let device = x_cube.device.clone();
        let out_handle = client.empty(out_bytes);
        let out_cube = CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::new([b, t, h, d]),
            out_handle,
            x_cube.dtype,
        );

        let threads: u32 = if total_pairs >= 128 { 128 } else { 64 };
        let cubes = u32::try_from(total_pairs.div_ceil(threads as usize)).ok()?;

        rope_kernel::launch(
            &client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(threads),
            x_cube.into_tensor_arg(),
            cos_cube.into_tensor_arg(),
            sin_cube.into_tensor_arg(),
            out_cube.clone().into_tensor_arg(),
            forward,
            interleaved,
            widen_f32,
            [elem_x, elem_c],
        );

        Some(Tensor::from_dispatch(DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(out_cube)),
            autodiff: x_dispatch.autodiff,
        }))
    }
}
