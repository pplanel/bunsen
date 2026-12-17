//! Fused `silu(gate) * up` (`SwiGLU`) kernel for burn's cube backends.
//!
//! Replaces `sigmoid(gate)`, `gate * sigmoid`, and `silu * up` (3 dispatches + 2 intermediate
//! tensors) with a single GPU dispatch.

use burn::Tensor;

/// Attempts `silu(gate) * up` in one fused CubeCL kernel. Returns `None` on non-Cube devices,
/// autodiff tensors, non-contiguous/mismatched layouts, or when `BUNSEN_FUSED_KERNELS=0`.
pub fn try_fused_silu_mul<const D: usize>(
    gate: &Tensor<D>,
    up: &Tensor<D>,
) -> Option<Tensor<D>> {
    #[cfg(feature = "cube-kernels")]
    {
        cube::try_fused_silu_mul(gate, up)
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = (gate, up);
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
    fn silu_mul_kernel<E: Float>(
        gate: &cubecl::prelude::Tensor<E>,
        up: &cubecl::prelude::Tensor<E>,
        out: &mut cubecl::prelude::Tensor<E>,
        len: u32,
        #[define(E)] dtype: ElemType,
    ) {
        let _ = dtype;
        let idx = ABSOLUTE_POS;
        if idx >= len as usize {
            terminate!();
        }
        let g = f32::cast_from(gate[idx]);
        let u = f32::cast_from(up[idx]);
        let silu = g / (1.0_f32 + f32::exp(-g));
        out[idx] = E::cast_from(silu * u);
    }

    fn as_cube<const D: usize>(tensor: &Tensor<D>) -> Option<(CubeTensor, DispatchTensor)> {
        let dispatch = tensor.clone().into_dispatch();
        let cube = match &dispatch.kind {
            DispatchTensorKind::Cube(BackendTensor::Float(cube)) => cube.clone(),
            _ => return None,
        };
        Some((cube, dispatch))
    }

    pub(super) fn try_fused_silu_mul<const D: usize>(
        gate: &Tensor<D>,
        up: &Tensor<D>,
    ) -> Option<Tensor<D>> {
        if !enabled() {
            return None;
        }
        let dims = gate.dims();
        if dims != up.dims() {
            return None;
        }
        let (gate_cube, gate_dispatch) = as_cube(gate)?;
        let (up_cube, _) = as_cube(up)?;
        if gate_cube.dtype != up_cube.dtype
            || !gate_cube.is_contiguous()
            || !up_cube.is_contiguous()
            || gate_cube.meta.is_tiled()
            || up_cube.meta.is_tiled()
        {
            return None;
        }
        let elem = dtype_to_elem(gate_cube.dtype)?;
        let num_elems = gate_cube.meta.num_elements();
        if num_elems == 0 {
            return None;
        }
        let len_u32 = u32::try_from(num_elems).ok()?;
        let out_bytes = num_elems.checked_mul(gate_cube.dtype.size())?;

        let client = gate_cube.client.clone();
        let device = gate_cube.device.clone();
        let out_handle = client.empty(out_bytes);
        let out_cube = CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::from(dims),
            out_handle,
            gate_cube.dtype,
        );

        let threads: u32 = 128;
        let cubes = len_u32.div_ceil(threads);

        silu_mul_kernel::launch(
            &client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(threads),
            gate_cube.into_tensor_arg(),
            up_cube.into_tensor_arg(),
            out_cube.clone().into_tensor_arg(),
            len_u32,
            elem,
        );

        Some(Tensor::from_dispatch(DispatchTensor {
            kind: DispatchTensorKind::Cube(BackendTensor::Float(out_cube)),
            autodiff: gate_dispatch.autodiff,
        }))
    }
}
