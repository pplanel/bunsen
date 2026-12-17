//! Scaled dot-product attention, as functions.

use alloc::vec::Vec;

use burn::{
    Tensor,
    config::Config,
    prelude::{
        Bool,
        Int,
    },
    tensor::{
        DType,
        Device,
        activation::softmax,
    },
};
// `std` has these float methods inherently; `core` has them through `Float`.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use crate::{
    burner::tensor::Widening,
    contracts::unpack_shape_contract,
    ops::drop::dropout,
};

/// Config options for [`scaled_dot_product_attention`].
///
/// A value object: [`CausalSelfAttention`] builds one per call, setting
/// `is_causal` from its KV-cache mode and `enable_gqa` from its head counts.
///
/// [`CausalSelfAttention`]: crate::blocks::transformers::attention::csa::CausalSelfAttention
#[derive(Config, Debug, Copy)]
pub struct ScaledDotProductAttentionOptions {
    /// Causal or not.
    #[config(default = false)]
    pub is_causal: bool,

    /// Enable Group Query Attention: each key/value head serves `H_q / H_kv`
    /// consecutive query heads, as if repeated that many times (the query
    /// heads are grouped by key/value head; the keys and values are never
    /// copied).
    #[config(default = false)]
    pub enable_gqa: bool,

    /// Manual Scale factor; `None` means `1 / sqrt(D)`.
    #[config(default = "None")]
    pub scale: Option<f64>,

    /// Dropout rate.
    #[config(default = "None")]
    pub dropout: Option<f64>,

    /// Enable dropout during inference.
    #[config(default = true)]
    pub enable_dropout_during_inference: bool,

    /// The widening the softmax runs in, from the query's dtype: the scores
    /// are widened, their bias built in the compute dtype, and the weights
    /// narrowed back to the query's dtype after. [`Widening::NONE`] runs it
    /// in the query's dtype; [`Widening::F32`] is `transformers`' f32 softmax
    /// for a half model (`softmax(..., dtype=torch.float32)`).
    #[config(default = "Widening::NONE")]
    pub softmax_widening: Widening,

    /// A soft-cap on the scaled scores, `c · tanh(s / c)`, before the bias
    /// and mask (Gemma 2's 50); `None`, none.
    #[config(default = "None")]
    pub softcap: Option<f64>,

    /// The most scores (`B · H_q · rows · T_k` elements) one block of query
    /// rows builds: past it, the queries run in blocks of rows, each its own
    /// scores and softmax. Exact, as a query's softmax is its row's alone; it
    /// bounds the scores' memory (and the widened softmax's) at a long
    /// sequence's quadratic cost. `None`, one block. Defaults to
    /// [`DEFAULT_MAX_SCORES`].
    #[config(default = "Some(DEFAULT_MAX_SCORES)")]
    pub max_scores: Option<usize>,
}

/// [`ScaledDotProductAttentionOptions::max_scores`]'s default: `2^27`
/// scores, 512 MiB in float32.
pub const DEFAULT_MAX_SCORES: usize = 1 << 27;

/// Computes scaled dot product attention.
///
/// See:
/// - [pytorch scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
///
/// # Arguments
/// - `q`: the query tensor, as `[B, H_q, T_q, D]`.
/// - `k`: the key tensor, as `[B, H_k, T_kv, D]`.
/// - `v`: the value tensor, as `[B, H_v, T_kv, D]`.
/// - `bias`: optional additive bias, as `[H_b, T_q, T_kv]`: one bias every
///   query head shares (`H_b` 1), or one per query head (`H_b` `H_q`).
/// - `mask`: optional boolean mask, as `[T_q, T_kv]`; `true` means attend.
/// - `visible`: optional per-item mask, as `[B, T_q, T_kv]`, or `[B, 1, T_kv]`
///   for one every query shares (the keys that are not padding); `true` means
///   attend.
/// - `config`: attention config.
///
/// # Returns
/// - the `[B, H_q, T_q, D]` attention result.
pub fn scaled_dot_product_attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    bias: Option<Tensor<3>>,
    mask: Option<Tensor<2, Bool>>,
    visible: Option<Tensor<3, Bool>>,
    config: ScaledDotProductAttentionOptions,
) -> Tensor<4> {
    let [b, d] = unpack_shape_contract!(["B", "H_q", "T_q", "D"], &q.dims(), &["B", "D"]);
    let [h_kv] = unpack_shape_contract!(
        ["B", "H_kv", "T_k", "D"],
        &k.dims(),
        &["H_kv"],
        &[("B", b), ("D", d)]
    );
    #[cfg(any(debug_assertions, test))]
    crate::contracts::assert_shape_contract_periodically!(
        ["B", "H_kv", "T_v", "D"],
        &v.dims(),
        &[("B", b), ("H_kv", h_kv), ("D", d)]
    );
    #[cfg(not(any(debug_assertions, test)))]
    let _ = h_kv;

    if let Some(rows) = sdpa_block_rows(&q, &k, config) {
        return sdpa_row_blocks(q, k, v, bias, mask, visible, config, rows);
    }
    let attn_weight = sdpa_attn_weight(q, k, bias, mask, visible, config);
    sdpa_apply_weight(attn_weight, v, config)
}

/// [`scaled_dot_product_attention`], its weights handed to `on_weights`
/// between its two halves: what it returns is applied to the values.
///
/// It computes what [`scaled_dot_product_attention`] computes, the same
/// operations on the same blocks of query rows
/// ([`max_scores`](ScaledDotProductAttentionOptions::max_scores)): with an
/// `on_weights` that returns what it is handed, or a copy of it, the result
/// is that function's, bit for bit. What it gives up is the bound on the
/// scores' memory: the weights are handed over whole.
///
/// # Arguments
/// - `q`, `k`, `v`, `bias`, `mask`, `visible`, `config`: as
///   [`scaled_dot_product_attention`]'s.
/// - `on_weights`: takes the `[B, H_q, T_q, T_kv]` weights
///   ([`sdpa_attn_weight`]'s), and returns the weights to attend with, of the
///   same shape.
///
/// # Returns
/// - the `[B, H_q, T_q, D]` attention result.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_with(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    bias: Option<Tensor<3>>,
    mask: Option<Tensor<2, Bool>>,
    visible: Option<Tensor<3, Bool>>,
    config: ScaledDotProductAttentionOptions,
    on_weights: impl FnOnce(Tensor<4>) -> Tensor<4>,
) -> Tensor<4> {
    let Some(rows) = sdpa_block_rows(&q, &k, config) else {
        let attn_weight = sdpa_attn_weight(q, k, bias, mask, visible, config);
        return sdpa_apply_weight(on_weights(attn_weight), v, config);
    };
    // The blocks' weights, as the fused pass builds them; handed over whole;
    // then each block's rows of what came back against the values, as the
    // fused pass applies them.
    let t_q = q.dims()[2];
    let block_config = sdpa_block_config(config);
    let weights = (0..t_q)
        .step_by(rows)
        .map(|start| {
            let end = (start + rows).min(t_q);
            sdpa_block_weight(&q, &k, &bias, &mask, &visible, config, start..end)
        })
        .collect::<Vec<_>>();
    let weights = on_weights(Tensor::cat(weights, 2));
    let blocks = (0..t_q)
        .step_by(rows)
        .map(|start| {
            let end = (start + rows).min(t_q);
            sdpa_apply_weight(
                weights.clone().slice_dim(2, start..end),
                v.clone(),
                block_config,
            )
        })
        .collect::<Vec<_>>();
    Tensor::cat(blocks, 2)
}

/// The query rows one block of [`scaled_dot_product_attention`] builds
/// scores for, when the config's
/// [`max_scores`](ScaledDotProductAttentionOptions::max_scores) splits the
/// queries; `None` when they run as one block.
pub(crate) fn sdpa_block_rows(
    q: &Tensor<4>,
    k: &Tensor<4>,
    config: ScaledDotProductAttentionOptions,
) -> Option<usize> {
    let [b, h_q, t_q, _] = q.dims();
    let t_k = k.dims()[2];
    let rows = (config.max_scores? / (b * h_q * t_k).max(1)).max(1);
    (rows < t_q).then_some(rows)
}

/// The config of one block of query rows: the causal mask is the block's
/// own rows of it ([`sdpa_block_weight`]), and a block is not split again.
fn sdpa_block_config(config: ScaledDotProductAttentionOptions) -> ScaledDotProductAttentionOptions {
    config.with_is_causal(false).with_max_scores(None)
}

/// The weights of the query rows `rows`, `[B, H_q, rows, T_k]`: those
/// queries against every key, their slice of the bias and masks, and the
/// causal mask as their rows of it.
fn sdpa_block_weight(
    q: &Tensor<4>,
    k: &Tensor<4>,
    bias: &Option<Tensor<3>>,
    mask: &Option<Tensor<2, Bool>>,
    visible: &Option<Tensor<3, Bool>>,
    config: ScaledDotProductAttentionOptions,
    rows: core::ops::Range<usize>,
) -> Tensor<4> {
    let t_k = k.dims()[2];
    let (start, end) = (rows.start, rows.end);
    let mut block_mask = mask.as_ref().map(|m| m.clone().slice_dim(0, start..end));
    if config.is_causal {
        // `sdpa_bias`'s causal mask, rows `start..end`: query `start + i`
        // sees keys `0..=start + i`.
        let causal = Tensor::<2, Int>::ones([end - start, t_k], &q.device())
            .tril(start as i64)
            .bool();
        block_mask = Some(match block_mask {
            Some(m) => m.bool_and(causal),
            None => causal,
        });
    }
    let block_visible = visible.as_ref().map(|vis| {
        if vis.dims()[1] == 1 {
            vis.clone()
        } else {
            vis.clone().slice_dim(1, start..end)
        }
    });
    sdpa_attn_weight(
        q.clone().slice_dim(2, start..end),
        k.clone(),
        bias.as_ref().map(|b| b.clone().slice_dim(1, start..end)),
        block_mask,
        block_visible,
        sdpa_block_config(config),
    )
}

/// Applies an attention weight to the values: the second half of
/// [`scaled_dot_product_attention`], whose first is [`sdpa_attn_weight`].
///
/// Taken apart, a caller reaches the weights between the two: to keep them,
/// or to attend with others.
///
/// # Arguments
/// - `attn_weight`: the weights, as `[B, H_q, T_q, T_kv]`.
/// - `v`: the value tensor, as `[B, H_v, T_kv, D]`.
/// - `config`: attention config: its
///   [`enable_gqa`](ScaledDotProductAttentionOptions::enable_gqa).
///
/// # Returns
/// - the `[B, H_q, T_q, D]` attention result.
pub fn sdpa_apply_weight(
    attn_weight: Tensor<4>,
    v: Tensor<4>,
    config: ScaledDotProductAttentionOptions,
) -> Tensor<4> {
    let [b, h_q, t_q, t_k] =
        unpack_shape_contract!(["B", "H_q", "T_q", "T_k"], &attn_weight.dims());
    let [h_kv, d] = unpack_shape_contract!(
        ["B", "H_kv", "T_k", "D"],
        &v.dims(),
        &["H_kv", "D"],
        &[("B", b), ("T_k", t_k)]
    );

    if config.enable_gqa && h_q != h_kv {
        // Each key/value head's `g` query heads as one `[g T_q, T_k]` block
        // of rows: the weights against the head's values, never repeated.
        let g = h_q / h_kv;
        return attn_weight
            .reshape([b, h_kv, g * t_q, t_k])
            .matmul(v)
            .reshape([b, h_q, t_q, d]);
    }

    attn_weight.matmul(v)
}

/// [`scaled_dot_product_attention`] in blocks of `rows` query rows: each
/// block's weights ([`sdpa_block_weight`]) against the values, one block's
/// scores alive at a time.
#[allow(clippy::too_many_arguments)]
fn sdpa_row_blocks(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    bias: Option<Tensor<3>>,
    mask: Option<Tensor<2, Bool>>,
    visible: Option<Tensor<3, Bool>>,
    config: ScaledDotProductAttentionOptions,
    rows: usize,
) -> Tensor<4> {
    let t_q = q.dims()[2];
    let block_config = sdpa_block_config(config);
    let blocks = (0..t_q)
        .step_by(rows)
        .map(|start| {
            let end = (start + rows).min(t_q);
            let weight = sdpa_block_weight(&q, &k, &bias, &mask, &visible, config, start..end);
            sdpa_apply_weight(weight, v.clone(), block_config)
        })
        .collect::<Vec<_>>();
    Tensor::cat(blocks, 2)
}

/// Builds the Attention Weight for [`scaled_dot_product_attention`].
///
/// The weight is `softmax(cap(q k^T * scale) + bias)` over the keys, `cap`
/// the config's soft-cap if it has one (`c · tanh(s / c)`), then
/// dropout on those probabilities when the config sets a rate, as in
/// `PyTorch`'s reference. The scores are the query's dtype; the softmax runs
/// widened by the config's `softmax_widening`, and the weight is the query's
/// dtype either way.
///
/// # Arguments
/// - `q`: the query tensor, as `[B, H_q, T_q, D]`.
/// - `k`: the key tensor, as `[B, H_k, T_k, D]`.
/// - `bias`: optional additive bias, as `[H_b, T_q, T_k]`, `H_b` 1 or `H_q`.
/// - `mask`: optional bias mask, as `[T_q, T_k]`.
/// - `visible`: optional per-item mask, as `[B, T_q, T_k]`, or `[B, 1, T_k]`
///   for one every query shares (the keys that are not padding); `true` means
///   attend. A query it and the other masks leave no key (a padding query whose
///   window holds only padding) has a row of zeros.
/// - `config`: attention config.
pub fn sdpa_attn_weight(
    q: Tensor<4>,
    k: Tensor<4>,
    bias: Option<Tensor<3>>,
    mask: Option<Tensor<2, Bool>>,
    visible: Option<Tensor<3, Bool>>,
    config: ScaledDotProductAttentionOptions,
) -> Tensor<4> {
    let [b, h_q, t_q, d] = unpack_shape_contract!(["B", "H_q", "T_q", "D"], &q.dims());
    let [h_k, t_k] = unpack_shape_contract!(
        ["B", "H_k", "T_k", "D"],
        &k.dims(),
        &["H_k", "T_k"],
        &[("B", b), ("D", d)]
    );

    let device = q.device();
    let dtype = q.dtype();

    let scale_factor = config.scale.unwrap_or(1.0 / (q.dims()[3] as f64).sqrt());
    let raw_scores = if config.enable_gqa && h_q != h_k {
        // Query head `h` attends with key head `h / g`: a key head's `g`
        // query heads, grouped as rows against its keys, which are never
        // repeated to the query heads.
        let g = h_q / h_k;
        q.reshape([b, h_k, g * t_q, d])
            .matmul(k.swap_dims(2, 3))
            .reshape([b, h_q, t_q, t_k])
    } else {
        q.matmul(k.swap_dims(2, 3))
    };
    if !config.is_causal
        && bias.is_none()
        && mask.is_none()
        && visible.is_none()
        && config.softcap.is_none()
        && config.dropout.is_none()
        && let Some(attn_weight) =
            super::try_fused_scaled_softmax(&raw_scores, scale_factor as f32)
    {
        return attn_weight;
    }
    let scores = raw_scores * scale_factor;
    // Capped in the scores' dtype, before the softmax's cast, as
    // `transformers`' eager attention caps them.
    let scores = match config.softcap {
        Some(cap) => scores.div_scalar(cap).tanh().mul_scalar(cap),
        None => scores,
    };

    let scope = config.softmax_widening.scope(dtype);
    let scores = scope.widen(scores);
    // A decode step (one query, no window) has nothing to mask: no bias is
    // built, nor added.
    let mut scores = if config.is_causal || bias.is_some() || mask.is_some() {
        let attn_bias = sdpa_bias(
            t_q,
            t_k,
            config.is_causal,
            bias,
            mask,
            scope.compute(),
            &device,
        );
        scores + attn_bias.unsqueeze()
    } else {
        scores
    };
    let mut blind = None;
    if let Some(visible) = visible {
        let [rows] = unpack_shape_contract!(
            ["B", "rows", "T_k"],
            &visible.dims(),
            &["rows"],
            &[("B", b), ("T_k", t_k)]
        );
        assert!(
            rows == 1 || rows == t_q,
            "a per-item mask of {rows} query rows over {t_q} queries"
        );
        scores = scores.mask_fill(
            visible.bool_not().reshape([b, 1, rows, t_k]),
            f32::NEG_INFINITY,
        );
        // A query that sees no key (a padding query whose window holds no
        // valid key) attends to nothing: its row is zero, not the NaN of a
        // softmax over no keys, which the next layer's zero weights would
        // carry into every query.
        blind = Some(
            scores
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY)
                .expand(scores.shape()),
        );
    }
    let mut attn_weight = softmax(scores, 3);
    if let Some(blind) = blind {
        attn_weight = attn_weight.mask_fill(blind, 0.0);
    }
    let mut attn_weight = scope.narrow(attn_weight);

    if let Some(prob) = config.dropout
        && (config.enable_dropout_during_inference || attn_weight.device().is_autodiff())
    {
        attn_weight = dropout(prob, attn_weight);
    }

    attn_weight
}

/// Builds the Attention Bias for [`scaled_dot_product_attention`].
///
/// # Arguments
/// - `l`: the query time dimension.
/// - `s`: the key time dimension.
/// - `causal`: whether the attention is causal.
/// - `bias`: optional additive bias, `[h, l, s]` (`h` 1, or one per query
///   head), in any float dtype: cast to `dtype`.
/// - `mask`: optional bias mask, `[l, s]`.
/// - `dtype`: the desired dtype of the output tensor.
/// - `device`: the target device of the bias.
///
/// # Returns
/// - a `[h, l, s]` attention bias tensor, `h` the bias's heads, or 1 without
///   one.
pub fn sdpa_bias(
    l: usize,
    s: usize,
    causal: bool,
    bias: Option<Tensor<3>>,
    mask: Option<Tensor<2, Bool>>,
    dtype: DType,
    device: &Device,
) -> Tensor<3> {
    #[cfg(any(debug_assertions, test))]
    {
        if let Some(bias) = &bias {
            crate::contracts::assert_shape_contract_periodically!(
                ["h", "l", "s"],
                &bias.dims(),
                &[("l", l), ("s", s)]
            );
        }
        if let Some(mask) = &mask {
            crate::contracts::assert_shape_contract_periodically!(
                ["l", "s"],
                &mask.dims(),
                &[("l", l), ("s", s)]
            );
        }
    }
    let mut attn_bias = Tensor::<2>::zeros([l, s], device).cast(dtype);
    if causal {
        attn_bias = attn_bias.mask_fill(
            Tensor::<2, Int>::ones([l, s], device)
                .tril(0)
                .bool()
                .bool_not(),
            f32::NEG_INFINITY,
        );
    }
    if let Some(mask) = mask {
        attn_bias = attn_bias.mask_fill(mask.bool_not(), f32::NEG_INFINITY);
    }
    let attn_bias = attn_bias.unsqueeze::<3>();
    match bias {
        Some(bias) => attn_bias + bias.cast(dtype),
        None => attn_bias,
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::support::testing::{
        ROUNDING,
        assert_tensors_close,
        cpu_device,
        guarded_performance_device,
        seeded_tensor,
        tensor_to_vec_as,
    };

    /// The soft-cap bounds the scaled scores before the causal mask:
    /// `softmax(c · tanh(q kᵀ · scale / c) + bias)`.
    #[test]
    fn test_sdpa_attn_weight_softcap() {
        let device = cpu_device();
        let shape = [1, 2, 4, 8];
        let q = seeded_tensor::<4>(1, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(2, shape, Distribution::Default, &device);
        let (scale, cap) = (0.5, 0.4);
        let config = ScaledDotProductAttentionOptions::new()
            .with_is_causal(true)
            .with_scale(Some(scale))
            .with_softcap(Some(cap));
        let scores = q
            .clone()
            .matmul(k.clone().swap_dims(2, 3))
            .mul_scalar(scale);
        let capped = scores.div_scalar(cap).tanh().mul_scalar(cap);
        let bias = sdpa_bias(4, 4, true, None, None, DType::F32, &device);
        let expected = softmax(capped + bias.unsqueeze(), 3);
        assert_tensors_close(
            &sdpa_attn_weight(q, k, None, None, None, config),
            &expected,
            Tolerance::default(),
        );
    }

    /// A per-head bias biases each head's scores by its own row:
    /// `softmax(q kᵀ · scale + bias_h)`, and one shared bias every head.
    #[test]
    fn test_sdpa_attn_weight_per_head_bias() {
        let device = cpu_device();
        let shape = [2, 3, 4, 8];
        let q = seeded_tensor::<4>(3, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(4, shape, Distribution::Default, &device);
        let per_head = seeded_tensor::<3>(5, [3, 4, 4], Distribution::Default, &device);
        let scores = q.clone().matmul(k.clone().swap_dims(2, 3)) / 8f64.sqrt();
        let config = ScaledDotProductAttentionOptions::new();
        assert_tensors_close(
            &sdpa_attn_weight(
                q.clone(),
                k.clone(),
                Some(per_head.clone()),
                None,
                None,
                config,
            ),
            &softmax(scores.clone() + per_head.unsqueeze(), 3),
            ROUNDING,
        );
        let shared = seeded_tensor::<3>(6, [1, 4, 4], Distribution::Default, &device);
        assert_tensors_close(
            &sdpa_attn_weight(q, k, Some(shared.clone()), None, None, config),
            &softmax(scores + shared.unsqueeze(), 3),
            ROUNDING,
        );
    }

    /// A query that the window and the padding leave no key attends to
    /// nothing: its row is zero, not NaN, and every other row is a
    /// distribution.
    #[test]
    fn test_sdpa_query_without_keys() {
        let device = cpu_device();
        let shape = [1, 1, 4, 4];
        let q = seeded_tensor::<4>(3, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(4, shape, Distribution::Default, &device);
        let v = seeded_tensor::<4>(5, shape, Distribution::Default, &device);
        // Keys 2 and 3 are padding; query 3's window, |i - j| < 2, is keys 2
        // and 3 alone.
        let valid = crate::ops::transformers::attention::length_mask(&[2], 4, &device);
        let window = crate::ops::transformers::attention::two_sided_window_visible(4, 2, &device);
        let config = ScaledDotProductAttentionOptions::new();
        let w = sdpa_attn_weight(
            q.clone(),
            k.clone(),
            None,
            Some(window.clone()),
            Some(valid.clone().unsqueeze_dim(1)),
            config.clone(),
        );
        assert!(!w.clone().is_nan().any().into_scalar::<bool>());
        let sums: Vec<f32> = w.clone().sum_dim(3).into_data().iter::<f32>().collect();
        for (row, sum) in sums.iter().enumerate() {
            let want = if row == 3 { 0.0 } else { 1.0 };
            assert!((sum - want).abs() < 1e-5, "row {row}: {sum}");
        }
        let y = scaled_dot_product_attention(
            q,
            k,
            v,
            None,
            Some(window),
            Some(valid.unsqueeze_dim(1)),
            config,
        );
        assert_eq!(
            y.slice([0..1, 0..1, 3..4, 0..4])
                .abs()
                .max()
                .into_scalar::<f32>(),
            0.0
        );
    }

    /// A padding key is attended to by no query of its item: its weight is
    /// zero, and the rest of the row is the softmax over the valid keys.
    #[test]
    fn test_sdpa_key_valid() {
        let device = cpu_device();
        let shape = [2, 1, 3, 4];
        let q = seeded_tensor::<4>(1, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(2, shape, Distribution::Default, &device);
        let valid = crate::ops::transformers::attention::length_mask(&[3, 2], 3, &device);
        let w = sdpa_attn_weight(
            q.clone(),
            k.clone(),
            None,
            None,
            Some(valid.unsqueeze_dim(1)),
            ScaledDotProductAttentionOptions::new(),
        );
        // Item 1's last key is padding.
        let padded = w.clone().slice([1..2, 0..1, 0..3, 2..3]);
        assert_eq!(padded.abs().max().into_scalar::<f32>(), 0.0);
        // Item 1's rows are the softmax over its first two keys alone.
        let alone = sdpa_attn_weight(
            q.slice([1..2, 0..1, 0..3, 0..4]),
            k.slice([1..2, 0..1, 0..2, 0..4]),
            None,
            None,
            None,
            ScaledDotProductAttentionOptions::new(),
        );
        assert_tensors_close(
            &w.slice([1..2, 0..1, 0..3, 0..2]),
            &alone,
            Tolerance::default(),
        );
    }

    /// A per-query mask: each item's query sees its own keys; a row is the
    /// softmax over its visible keys alone, its hidden keys weigh zero.
    #[test]
    fn test_sdpa_per_query_visible() {
        let device = cpu_device();
        let shape = [2, 1, 3, 4];
        let q = seeded_tensor::<4>(1, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(2, shape, Distribution::Default, &device);
        // Item 0: query i sees keys 0..=i; item 1: every query sees key 2
        // alone.
        let visible = Tensor::<3, Int>::from_ints(
            [
                [[1, 0, 0], [1, 1, 0], [1, 1, 1]],
                [[0, 0, 1], [0, 0, 1], [0, 0, 1]],
            ],
            &device,
        )
        .bool();
        let w = sdpa_attn_weight(
            q.clone(),
            k.clone(),
            None,
            None,
            Some(visible),
            ScaledDotProductAttentionOptions::new(),
        );
        let causal = sdpa_attn_weight(
            q.clone().slice([0..1]),
            k.clone().slice([0..1]),
            None,
            None,
            None,
            ScaledDotProductAttentionOptions::new().with_is_causal(true),
        );
        assert_tensors_close(&w.clone().slice([0..1]), &causal, Tolerance::default());
        let item1: Vec<f32> = w.slice([1..2]).into_data().iter::<f32>().collect();
        for row in item1.chunks(3) {
            assert_eq!(row, [0.0, 0.0, 1.0]);
        }
    }

    /// Row blocks are the whole: under a score budget of a few rows, the
    /// result is the one-block result, causal, with a per-head bias, a mask,
    /// per-query and shared per-item masks, and grouped query heads; a
    /// budget past the scores (or `None`) runs one block.
    #[test]
    fn test_sdpa_row_blocks() {
        let device = cpu_device();
        let [b, h_q, h_kv, t_q, t_k, d] = [2, 4, 2, 7, 9, 8];
        let q = seeded_tensor::<4>(1, [b, h_q, t_q, d], Distribution::Default, &device);
        let k = seeded_tensor::<4>(2, [b, h_kv, t_k, d], Distribution::Default, &device);
        let v = seeded_tensor::<4>(3, [b, h_kv, t_k, d], Distribution::Default, &device);
        let bias = seeded_tensor::<3>(4, [h_q, t_q, t_k], Distribution::Default, &device);
        // Every query sees key 0, so no row is blind.
        let key_0 = Tensor::<1, Int>::arange(0..t_k as i64, &device).equal_elem(0);
        let mask = seeded_tensor::<2>(5, [t_q, t_k], Distribution::Default, &device)
            .greater_elem(-0.5)
            .bool_or(key_0.clone().unsqueeze::<2>().expand([t_q, t_k]));
        let per_query = seeded_tensor::<3>(6, [b, t_q, t_k], Distribution::Default, &device)
            .greater_elem(-0.5)
            .bool_or(key_0.clone().unsqueeze::<3>().expand([b, t_q, t_k]));
        let shared = seeded_tensor::<3>(7, [b, 1, t_k], Distribution::Default, &device)
            .greater_elem(-0.5)
            .bool_or(key_0.unsqueeze::<3>().expand([b, 1, t_k]));
        for (causal, visible) in [(true, None), (false, Some(per_query)), (true, Some(shared))] {
            let attend = |max_scores: Option<usize>| {
                scaled_dot_product_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    Some(bias.clone()),
                    Some(mask.clone()),
                    visible.clone(),
                    ScaledDotProductAttentionOptions::new()
                        .with_is_causal(causal)
                        .with_enable_gqa(true)
                        .with_max_scores(max_scores),
                )
            };
            let whole = attend(None);
            // 2 rows a block: 4 blocks, the last of 1 row.
            let blocks = attend(Some(b * h_q * t_k * 2));
            assert_tensors_close(&blocks, &whole, Tolerance::default());
            let one = attend(Some(b * h_q * t_k * t_q));
            assert_tensors_close(&one, &whole, Tolerance::default());
        }
    }

    /// With its weights handed back as they came, or as a copy uploaded
    /// again, [`scaled_dot_product_attention_with`] is
    /// [`scaled_dot_product_attention`] bit for bit: as one block of query
    /// rows and split into blocks, under each kind of mask.
    ///
    /// Under burn's fusion (the `fusion` feature) the two are held to
    /// rounding on the device the tests compute on: weights handed over
    /// whole end the kernel that built them, and the next rounds on its own.
    #[test]
    #[serial]
    fn test_sdpa_with_weights_is_the_fused_pass() {
        let (performance, _memory) = guarded_performance_device();
        for (device, exact) in [
            (cpu_device(), true),
            (performance, cfg!(not(feature = "fusion"))),
        ] {
            let [b, h_q, h_kv, t_q, t_k, d] = [2, 4, 2, 7, 9, 8];
            let q = seeded_tensor::<4>(1, [b, h_q, t_q, d], Distribution::Default, &device);
            let k = seeded_tensor::<4>(2, [b, h_kv, t_k, d], Distribution::Default, &device);
            let v = seeded_tensor::<4>(3, [b, h_kv, t_k, d], Distribution::Default, &device);
            let bias = seeded_tensor::<3>(4, [h_q, t_q, t_k], Distribution::Default, &device);
            // Every query sees key 0, so no row is blind.
            let key_0 = Tensor::<1, Int>::arange(0..t_k as i64, &device).equal_elem(0);
            let mask = seeded_tensor::<2>(5, [t_q, t_k], Distribution::Default, &device)
                .greater_elem(-0.5)
                .bool_or(key_0.clone().unsqueeze::<2>().expand([t_q, t_k]));
            let per_query = seeded_tensor::<3>(6, [b, t_q, t_k], Distribution::Default, &device)
                .greater_elem(-0.5)
                .bool_or(key_0.clone().unsqueeze::<3>().expand([b, t_q, t_k]));
            let shared = seeded_tensor::<3>(7, [b, 1, t_k], Distribution::Default, &device)
                .greater_elem(-0.5)
                .bool_or(key_0.unsqueeze::<3>().expand([b, 1, t_k]));
            let bits = |t: &Tensor<4>| -> Vec<u32> {
                tensor_to_vec_as::<f32, _>(t)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            };
            for (causal, visible) in [(true, None), (false, Some(per_query)), (true, Some(shared))]
            {
                // One block; 2 rows a block (4 blocks, the last of 1 row); a
                // row a block.
                for max_scores in [None, Some(b * h_q * t_k * 2), Some(1)] {
                    let config = ScaledDotProductAttentionOptions::new()
                        .with_is_causal(causal)
                        .with_enable_gqa(true)
                        .with_max_scores(max_scores);
                    let fused = scaled_dot_product_attention(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        Some(bias.clone()),
                        Some(mask.clone()),
                        visible.clone(),
                        config,
                    );
                    for upload in [false, true] {
                        let mut handed = None;
                        let through = scaled_dot_product_attention_with(
                            q.clone(),
                            k.clone(),
                            v.clone(),
                            Some(bias.clone()),
                            Some(mask.clone()),
                            visible.clone(),
                            config,
                            |weights| {
                                handed = Some(weights.dims());
                                if upload {
                                    Tensor::from_data(weights.to_data(), &weights.device())
                                } else {
                                    weights
                                }
                            },
                        );
                        assert_eq!(handed, Some([b, h_q, t_q, t_k]));
                        if !exact {
                            assert_tensors_close(&through, &fused, Tolerance::default());
                            continue;
                        }
                        let (through, fused) = (bits(&through), bits(&fused));
                        assert!(
                            through == fused,
                            "causal {causal}, max_scores {max_scores:?}, upload {upload}: {} of \
                             {} values differ",
                            through.iter().zip(&fused).filter(|(a, b)| a != b).count(),
                            fused.len(),
                        );
                    }
                }
            }
        }
    }

    /// Dropout acts on the attention probabilities, after the softmax, as in
    /// PyTorch's reference: each weight is either dropped (zero) or the
    /// undropped weight scaled by `1 / (1 - p)`.
    #[test]
    #[serial]
    fn test_sdpa_attn_weight_drops_out_after_softmax() {
        let (device, _memory) = guarded_performance_device();

        let shape = [2, 2, 4, 8];
        let q = seeded_tensor::<4>(1, shape, Distribution::Default, &device);
        let k = seeded_tensor::<4>(2, shape, Distribution::Default, &device);

        let p = 0.5;
        let config = ScaledDotProductAttentionOptions::new();
        let read = |t: Tensor<4>| tensor_to_vec_as::<f32, _>(&t);
        let kept = read(sdpa_attn_weight(
            q.clone(),
            k.clone(),
            None,
            None,
            None,
            config,
        ));
        let dropped = read(sdpa_attn_weight(
            q,
            k,
            None,
            None,
            None,
            config.with_dropout(Some(p)),
        ));

        let scale = (1.0 / (1.0 - p)) as f32;
        let mut n_dropped = 0;
        for (&w, &d) in kept.iter().zip(&dropped) {
            if d == 0.0 {
                n_dropped += 1;
            } else {
                let expected = w * scale;
                assert!(
                    (d - expected).abs() <= 1e-4 * expected.abs() + 1e-6,
                    "expected 0 or {expected} (= {w} / (1 - p)), got {d}"
                );
            }
        }
        // 128 weights, each dropped with p = 0.5.
        assert!(n_dropped > 0 && n_dropped < kept.len(), "{n_dropped}");
    }

    /// Grouped-query attention is attention against each key/value head
    /// repeated to its query heads, causal and not, one query and several.
    #[test]
    fn test_gqa_is_attention_over_repeated_heads() {
        let device = cpu_device();
        let [b, h_q, h_kv, t_k, d] = [2, 6, 2, 7, 4];
        let k = seeded_tensor::<4>(2, [b, h_kv, t_k, d], Distribution::Default, &device);
        let v = seeded_tensor::<4>(3, [b, h_kv, t_k, d], Distribution::Default, &device);
        let repeated = |x: Tensor<4>| crate::ops::repeat::repeat_interleave::<4, 5, _>(x, 3, 1);
        for (t_q, causal) in [(1, false), (t_k, true), (t_k, false)] {
            let q = seeded_tensor::<4>(1, [b, h_q, t_q, d], Distribution::Default, &device);
            let config = ScaledDotProductAttentionOptions::new().with_is_causal(causal);
            let grouped = scaled_dot_product_attention(
                q.clone(),
                k.clone(),
                v.clone(),
                None,
                None,
                None,
                config.with_enable_gqa(true),
            );
            let expected = scaled_dot_product_attention(
                q,
                repeated(k.clone()),
                repeated(v.clone()),
                None,
                None,
                None,
                config,
            );
            assert_tensors_close(&grouped, &expected, ROUNDING);
        }
    }

    const L: usize = 3;
    const S: usize = 5;
    const NI: f32 = f32::NEG_INFINITY;

    /// An `[L, S]` bias counting up from 1, row-major.
    fn counting_bias(device: &Device) -> Tensor<2> {
        Tensor::<2>::from_data(
            [
                [1., 2., 3., 4., 5.],
                [6., 7., 8., 9., 10.],
                [11., 12., 13., 14., 15.],
            ],
            device,
        )
    }

    /// An `[L, S]` mask hiding the first row's last key and the last row's
    /// first key.
    fn corner_mask(device: &Device) -> Tensor<2, Bool> {
        Tensor::<2, Bool>::from_data(
            [
                [true, true, true, true, false],
                [true, true, true, true, true],
                [false, true, true, true, true],
            ],
            device,
        )
    }

    fn assert_bias(
        actual: Tensor<3>,
        expected: [[f32; S]; L],
    ) {
        let device = actual.device();
        actual
            .reshape([L, S])
            .to_data()
            .assert_eq(&Tensor::<2>::from_data(expected, &device).to_data(), false);
    }

    /// With no causality, bias or mask, `sdpa_bias` is all zeros.
    #[test]
    #[serial]
    fn test_sdpa_bias_without_inputs_is_zero() {
        let (device, _memory) = guarded_performance_device();
        assert_bias(
            sdpa_bias(L, S, false, None, None, DType::F32, &device),
            [[0.; S]; L],
        );
    }

    /// Causal `sdpa_bias` is `-inf` above the diagonal, the queries aligned
    /// to the first keys.
    #[test]
    #[serial]
    fn test_sdpa_bias_causal() {
        let (device, _memory) = guarded_performance_device();
        assert_bias(
            sdpa_bias(L, S, true, None, None, DType::F32, &device),
            [
                [0., NI, NI, NI, NI],
                [0., 0., NI, NI, NI],
                [0., 0., 0., NI, NI],
            ],
        );
    }

    /// A bias alone passes through `sdpa_bias` unchanged.
    #[test]
    #[serial]
    fn test_sdpa_bias_passes_the_bias_through() {
        let (device, _memory) = guarded_performance_device();
        assert_bias(
            sdpa_bias(
                L,
                S,
                false,
                Some(counting_bias(&device).unsqueeze()),
                None,
                DType::F32,
                &device,
            ),
            [
                [1., 2., 3., 4., 5.],
                [6., 7., 8., 9., 10.],
                [11., 12., 13., 14., 15.],
            ],
        );
    }

    /// A mask sets the bias to `-inf` where it is false, and leaves it
    /// elsewhere.
    #[test]
    #[serial]
    fn test_sdpa_bias_masks_the_bias() {
        let (device, _memory) = guarded_performance_device();
        assert_bias(
            sdpa_bias(
                L,
                S,
                false,
                Some(counting_bias(&device).unsqueeze()),
                Some(corner_mask(&device)),
                DType::F32,
                &device,
            ),
            [
                [1., 2., 3., 4., NI],
                [6., 7., 8., 9., 10.],
                [NI, 12., 13., 14., 15.],
            ],
        );
    }

    /// Causality and a mask hide the union of what each hides; the bias
    /// shows through the rest.
    #[test]
    #[serial]
    fn test_sdpa_bias_causal_with_mask_hides_the_union() {
        let (device, _memory) = guarded_performance_device();
        assert_bias(
            sdpa_bias(
                L,
                S,
                true,
                Some(counting_bias(&device).unsqueeze()),
                Some(corner_mask(&device)),
                DType::F32,
                &device,
            ),
            [
                [1., NI, NI, NI, NI],
                [6., 7., NI, NI, NI],
                [NI, 12., 13., NI, NI],
            ],
        );
    }

    /// With the softmax widened to f32, bf16 attention keeps the query's
    /// dtype and lands nearer the f32 attention than an all-bf16 softmax: the
    /// scores' exponentials are where bf16 loses most. An f64 attention's
    /// softmax stays in f64.
    #[test]
    fn test_softmax_widening() {
        let device = cpu_device();
        let q = seeded_tensor::<4>(1, [1, 2, 6, 8], Distribution::Normal(0.0, 3.0), &device);
        let k = seeded_tensor::<4>(2, [1, 2, 6, 8], Distribution::Normal(0.0, 3.0), &device);
        let v = seeded_tensor::<4>(3, [1, 2, 6, 8], Distribution::Default, &device);
        let causal = ScaledDotProductAttentionOptions::new().with_is_causal(true);
        let f32_out =
            scaled_dot_product_attention(q.clone(), k.clone(), v.clone(), None, None, None, causal);
        let half = |t: &Tensor<4>| t.clone().cast(DType::BF16);
        let run = |config| {
            let out = scaled_dot_product_attention(
                half(&q),
                half(&k),
                half(&v),
                None,
                None,
                None,
                config,
            );
            assert_eq!(out.dtype(), DType::BF16);
            (out.cast(DType::F32) - f32_out.clone())
                .abs()
                .max()
                .into_scalar::<f32>()
        };
        let in_bf16 = run(causal);
        let in_f32 = run(causal.with_softmax_widening(Widening::F32));
        assert!(
            in_f32 <= in_bf16,
            "f32 softmax {in_f32}, bf16 softmax {in_bf16}"
        );

        // A bias in another dtype is cast to the softmax's.
        let bias = Tensor::<3>::zeros([1, 6, 6], &device);
        let out = scaled_dot_product_attention(
            half(&q),
            half(&k),
            half(&v),
            Some(bias),
            None,
            None,
            causal.with_softmax_widening(Widening::F32),
        );
        assert_eq!(out.dtype(), DType::BF16);

        assert!(device.supports_dtype(DType::F64));
        let wide = |t: &Tensor<4>| t.clone().cast(DType::F64);
        let run64 = |config| {
            scaled_dot_product_attention(wide(&q), wide(&k), wide(&v), None, None, None, config)
                .into_data()
        };
        run64(causal.with_softmax_widening(Widening::F32)).assert_eq(&run64(causal), true);
    }
}
