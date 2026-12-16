//! # Forward hooks
//!
//! A seam in a decoder's forward pass. At named places ([`HookSite`]) a
//! caller's [`ForwardHooks`] is handed the tensor that is there, and gives
//! back the tensor the pass goes on with: the same one, to observe; another
//! of its shape, to intervene (an ablation, a patch, a steering vector).
//!
//! - [`HookSite`]: the places, on the residual stream and inside a layer.
//! - [`HookPoint`]: a site of one layer, in one pass.
//! - [`ForwardHooks`]: what a caller implements.
//! - [`HookScope`]: hooks, with where the pass is: what a stack hands each of
//!   its layers, and a layer its attention.
//!
//! The hooked forwards are
//! [`DecoderStack::forward_hooked`](crate::blocks::transformers::decoders::stack::DecoderStack::forward_hooked)
//! and
//! [`DecoderStack::forward_cached_hooked`](crate::blocks::transformers::decoders::stack::DecoderStack::forward_cached_hooked),
//! which run
//! [`CausalDecoderBlock::forward_hooked`](crate::blocks::transformers::decoders::causal::CausalDecoderBlock::forward_hooked)
//! in each layer, and it
//! [`CausalSelfAttention::forward_hooked`](crate::blocks::transformers::attention::csa::CausalSelfAttention::forward_hooked)
//! in a layer that attends.
//!
//! Hooks are a pass's context, as its caches are: a module keeps none, so one
//! loaded model serves hooked and plain passes alike.
//!
//! ## On the device
//!
//! A hook is handed the device's tensor and returns one. Nothing in the seam
//! reads a tensor back or waits for the device, and a hook that only keeps or
//! combines what it is handed does not either: a reduction of what was kept (a
//! norm, a slice, a projection) is tensor operations the device runs, read
//! back when its caller chooses.
//!
//! A pass asks [`ForwardHooks::wants`] before each site, and skips what
//! nobody wants: the call, and the work a site costs. [`HookSite::Pattern`]
//! is the one that costs: the fused attention never holds its weights whole,
//! so a layer whose pattern is wanted builds them, hands them over, and
//! applies what comes back to its values
//! ([`scaled_dot_product_attention_with`](crate::ops::transformers::attention::scaled_dot_product_attention_with)).
//!
//! ## Replaying a pass
//!
//! A hooked pass runs the plain pass's operations, in its order, on what its
//! hooks return. So a pass whose hooks put back at each site the tensor a
//! pass over the same input had there (the one it was handed, kept on the
//! device, or its values uploaded again) is the plain pass bit for bit:
//! its output, and what every site is handed. That holds with the weights
//! wanted and without, uncached and through a cache, in whatever dtype the
//! stack runs in (a site's tensor is in the stream's dtype, half or not, and
//! the seam casts nothing); it is what replaying a recorded pass, and
//! changing one site of it, stands on.
//!
//! It holds where a device runs each operation as it is written. Under
//! burn's fusion, which compiles a run of operations into one kernel, a pass
//! that only keeps what it is handed is still the plain pass bit for bit;
//! but a tensor put back ends the kernel its operation was in, and what the
//! next kernel computes from it (a normalization of the stream, and what
//! reads that) can differ from the recording in its last bits. A replay is
//! a pass of its own there, and a repeatable one: two replays of one
//! recording are each other bit for bit, and a replay that hands one site of
//! a layer another tensor is the plain replay at every site of the layers
//! before it. So under fusion a branch is held against the recording
//! replayed, not against the pass that was recorded.
//!
//! ## Which layers
//!
//! The stream's sites fire in every stack without attention-residual routes,
//! and a layer's [`AttnOut`](HookSite::AttnOut),
//! [`ResidMid`](HookSite::ResidMid) and [`MlpOut`](HookSite::MlpOut) in every
//! layer that runs, whatever its token mixer. The head sites fire in a layer
//! whose mixer is a
//! [`CausalSelfAttention`](crate::blocks::transformers::attention::csa::CausalSelfAttention),
//! and in no other: a caller that asked for one in a linear-attention,
//! window-attention or cross-attention layer hears nothing from it.

use burn::Tensor;

/// A place in a decoder stack's forward pass.
///
/// The first seven are on the residual stream, `[B, T, D]`, and reach
/// [`ForwardHooks::hook3`]; the last five are inside an attention, one row per
/// head, and reach [`ForwardHooks::hook4`]. `T` is the pass's own positions:
/// under a KV cache, the new ones alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HookSite {
    /// The stream entering the first layer, `[B, T, D]`: the stack's input,
    /// after its input norm if it has one. Once a pass, at layer 0.
    ResidIn,

    /// The stream entering a layer, `[B, T, D]`, after the stack's residual
    /// mix if the pass has one.
    ResidPre,

    /// A layer's token mixer's update, `[B, T, D]`, as it joins the stream:
    /// after the sublayer's post norm, layer scale and gate.
    AttnOut,

    /// The stream between a layer's two sublayers, `[B, T, D]`: after the
    /// token mixer's update joined it.
    ResidMid,

    /// A layer's feed-forward's update, `[B, T, D]`, as it joins the stream:
    /// after the sublayer's post norm, layer scale and gate.
    MlpOut,

    /// The stream leaving a layer, `[B, T, D]`.
    ResidPost,

    /// The stack's output, `[B, T, D]`: the stream after the final norm. Once
    /// a pass, at layer 0.
    ResidFinal,

    /// An attention's queries, `[B, H_q, T, head_dim]`, as it attends with
    /// them: projected, normalized and rotated.
    HeadQ,

    /// An attention's keys for the pass's positions,
    /// `[B, H_kv, T, head_dim]`, projected, normalized and rotated: before
    /// they join a KV cache, so what a hook returns is what the cache keeps.
    HeadK,

    /// An attention's values for the pass's positions,
    /// `[B, H_kv, T, head_dim]`, with the value residual if it has one:
    /// before they join a KV cache, so what a hook returns is what the cache
    /// keeps.
    HeadV,

    /// An attention's result by head, `[B, H_q, T, head_dim]`: each head's
    /// weights applied to its values, before the output gate, the output norm
    /// and the output projection.
    HeadZ,

    /// An attention's weights, `[B, H_q, T, T_kv]`, each row a query's
    /// distribution over the keys it attends: a KV cache's prefix and the
    /// pass's positions, or a sliding window's last keys on a one-token step.
    /// What a hook returns is applied to the values.
    Pattern,
}

impl HookSite {
    /// The rank of the tensor at this site: 3 on the stream, 4 inside an
    /// attention.
    pub const fn rank(self) -> usize {
        match self {
            Self::ResidIn
            | Self::ResidPre
            | Self::AttnOut
            | Self::ResidMid
            | Self::MlpOut
            | Self::ResidPost
            | Self::ResidFinal => 3,
            Self::HeadQ | Self::HeadK | Self::HeadV | Self::HeadZ | Self::Pattern => 4,
        }
    }
}

/// A [`HookSite`] of one layer, in one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HookPoint {
    /// The layer, by its index in the stack; 0 for the sites of the whole
    /// stack ([`ResidIn`](HookSite::ResidIn),
    /// [`ResidFinal`](HookSite::ResidFinal)).
    pub layer: usize,

    /// The site.
    pub site: HookSite,

    /// The sequence position of the pass's first token: 0 without a KV
    /// cache, the cache's position with one.
    pub start: usize,
}

/// What a hooked forward calls at each [`HookPoint`].
///
/// A pass asks [`wants`](Self::wants) first, and calls
/// [`hook3`](Self::hook3) or [`hook4`](Self::hook4) (by the site's
/// [`rank`](HookSite::rank)) only on a yes. Both give back what they were
/// handed unless overridden, so an implementation writes the one its sites
/// reach.
///
/// The tensors are the device's: see the [module docs](self#on-the-device).
pub trait ForwardHooks {
    /// Whether the pass should call a hook at `point`.
    fn wants(
        &self,
        point: &HookPoint,
    ) -> bool;

    /// Takes the stream's tensor at `point`, and returns the one the pass
    /// goes on with.
    ///
    /// # Arguments
    /// * `x` - `[B, T, D]`.
    ///
    /// # Returns
    /// `[B, T, D]`, in `x`'s dtype and on its device.
    fn hook3(
        &mut self,
        point: &HookPoint,
        x: Tensor<3>,
    ) -> Tensor<3> {
        let _ = point;
        x
    }

    /// Takes an attention's tensor at `point`, and returns the one the pass
    /// goes on with.
    ///
    /// # Arguments
    /// * `x` - the site's rank-4 tensor ([`HookSite`]).
    ///
    /// # Returns
    /// A tensor of `x`'s shape, in its dtype and on its device.
    fn hook4(
        &mut self,
        point: &HookPoint,
        x: Tensor<4>,
    ) -> Tensor<4> {
        let _ = point;
        x
    }
}

/// [`ForwardHooks`] with where a pass is: the layer it is in, and the
/// position of its first token.
///
/// A stack makes one for each layer; a layer hands it to its attention. Its
/// [`apply3`](Self::apply3) and [`apply4`](Self::apply4) are the seam itself:
/// ask, call on a yes, and hold the hook to the shape and dtype it was
/// handed.
pub struct HookScope<'a> {
    /// The pass's hooks.
    hooks: &'a mut dyn ForwardHooks,

    /// The layer the pass is in.
    layer: usize,

    /// The position of the pass's first token.
    start: usize,
}

impl core::fmt::Debug for HookScope<'_> {
    fn fmt(
        &self,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        f.debug_struct("HookScope")
            .field("layer", &self.layer)
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl<'a> HookScope<'a> {
    /// `hooks`, in layer `layer` of a pass whose first token is at `start`.
    pub fn new(
        hooks: &'a mut dyn ForwardHooks,
        layer: usize,
        start: usize,
    ) -> Self {
        Self {
            hooks,
            layer,
            start,
        }
    }

    /// `site`, here.
    pub fn point(
        &self,
        site: HookSite,
    ) -> HookPoint {
        HookPoint {
            layer: self.layer,
            site,
            start: self.start,
        }
    }

    /// Whether the hooks want `site`, here.
    pub fn wants(
        &self,
        site: HookSite,
    ) -> bool {
        self.hooks.wants(&self.point(site))
    }

    /// `x` through the hook at `site`, if the hooks want it; else `x`.
    ///
    /// # Panics
    /// If `site` is not on the stream, or the hook returns another shape or
    /// dtype.
    pub fn apply3(
        &mut self,
        site: HookSite,
        x: Tensor<3>,
    ) -> Tensor<3> {
        assert_eq!(site.rank(), 3, "{site:?} is not on the stream");
        let point = self.point(site);
        if !self.hooks.wants(&point) {
            return x;
        }
        let (shape, dtype) = (x.dims(), x.dtype());
        let y = self.hooks.hook3(&point, x);
        assert_eq!(y.dims(), shape, "a hook at {point:?} changed the shape");
        assert_eq!(y.dtype(), dtype, "a hook at {point:?} changed the dtype");
        y
    }

    /// `x` through the hook at `site`, if the hooks want it; else `x`.
    ///
    /// # Panics
    /// If `site` is on the stream, or the hook returns another shape or
    /// dtype.
    pub fn apply4(
        &mut self,
        site: HookSite,
        x: Tensor<4>,
    ) -> Tensor<4> {
        assert_eq!(site.rank(), 4, "{site:?} is on the stream");
        let point = self.point(site);
        if !self.hooks.wants(&point) {
            return x;
        }
        let (shape, dtype) = (x.dims(), x.dtype());
        let y = self.hooks.hook4(&point, x);
        assert_eq!(y.dims(), shape, "a hook at {point:?} changed the shape");
        assert_eq!(y.dtype(), dtype, "a hook at {point:?} changed the dtype");
        y
    }
}

/// `x` through `site`'s hook when a pass has hooks that want it; else `x`.
pub(crate) fn hooked3(
    hooks: &mut Option<&mut HookScope<'_>>,
    site: HookSite,
    x: Tensor<3>,
) -> Tensor<3> {
    match hooks {
        Some(scope) => scope.apply3(site, x),
        None => x,
    }
}

/// `x` through `site`'s hook when a pass has hooks that want it; else `x`.
pub(crate) fn hooked4(
    hooks: &mut Option<&mut HookScope<'_>>,
    site: HookSite,
    x: Tensor<4>,
) -> Tensor<4> {
    match hooks {
        Some(scope) => scope.apply4(site, x),
        None => x,
    }
}

#[cfg(test)]
mod tests {
    use alloc::{
        collections::VecDeque,
        vec,
        vec::Vec,
    };
    use core::ops::Range;

    use burn::{
        module::Module,
        nn::norm::RmsNormConfig,
        tensor::{
            DType,
            Device,
            Distribution,
            Tolerance,
        },
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        blocks::{
            mlp::BunsenGatedMlpConfig,
            norm::BunsenNormalizationConfig,
            transformers::{
                attention::csa::{
                    CausalSelfAttentionConfig,
                    row_blocks,
                },
                decoders::{
                    attn_res::AttnResRoutesConfig,
                    causal::CausalDecoderBlockConfig,
                    stack::{
                        DecoderStack,
                        DecoderStackSides,
                        DecoderStackStructureConfig,
                        PatternedStackConfig,
                        UniformStackConfig,
                    },
                },
                embedding::{
                    RotaryEmbeddingConfig,
                    RotarySet,
                },
                mixers::GatedDeltaNetConfig,
            },
        },
        burner::module::{
            DTypeMapper,
            ModuleInit,
            ToStructureConfig,
        },
        ops::transformers::attention::KVCacheStorage,
        support::testing::{
            IDENTICAL,
            assert_tensors_close,
            cpu_device,
            guarded_performance_device,
            seeded_tensor,
            tensor_to_vec_as,
        },
    };

    /// The stream's sites, in a layer's order.
    const STREAM: [HookSite; 7] = [
        HookSite::ResidIn,
        HookSite::ResidPre,
        HookSite::AttnOut,
        HookSite::ResidMid,
        HookSite::MlpOut,
        HookSite::ResidPost,
        HookSite::ResidFinal,
    ];

    /// An attention's sites the fused pass has too: every one but its
    /// weights.
    const HEADS: [HookSite; 4] = [
        HookSite::HeadQ,
        HookSite::HeadK,
        HookSite::HeadV,
        HookSite::HeadZ,
    ];

    /// Hooks that keep what they are handed at the sites they want, and
    /// return it; or zeros in its place, at the points they are told to
    /// silence.
    #[derive(Default)]
    struct Recorder {
        /// The sites wanted.
        sites: Vec<HookSite>,

        /// The `(layer, site)` pairs whose tensor is replaced by zeros.
        silenced: Vec<(usize, HookSite)>,

        /// What the stream's sites were handed, in the pass's order.
        stream: Vec<(HookPoint, Tensor<3>)>,

        /// What the attentions' sites were handed, in the pass's order.
        heads: Vec<(HookPoint, Tensor<4>)>,

        /// The rank of each call's tensor, in the pass's order: how
        /// `stream` and `heads` interleave.
        order: Vec<usize>,
    }

    impl Recorder {
        /// A recorder of `sites`.
        fn of(sites: impl IntoIterator<Item = HookSite>) -> Self {
            Self {
                sites: sites.into_iter().collect(),
                ..Self::default()
            }
        }

        /// A recorder of every site.
        fn of_all() -> Self {
            Self::of(STREAM.into_iter().chain(HEADS).chain([HookSite::Pattern]))
        }

        /// This recorder, also silencing `site` of `layer`.
        fn silencing(
            mut self,
            layer: usize,
            site: HookSite,
        ) -> Self {
            self.silenced.push((layer, site));
            self
        }

        /// Every tensor the stream's `site` of `layer` was handed, in order.
        fn stream_at(
            &self,
            layer: usize,
            site: HookSite,
        ) -> Vec<Tensor<3>> {
            self.stream
                .iter()
                .filter(|(point, _)| point.layer == layer && point.site == site)
                .map(|(_, x)| x.clone())
                .collect()
        }

        /// Every tensor the attention's `site` of `layer` was handed, in
        /// order.
        fn heads_at(
            &self,
            layer: usize,
            site: HookSite,
        ) -> Vec<Tensor<4>> {
            self.heads
                .iter()
                .filter(|(point, _)| point.layer == layer && point.site == site)
                .map(|(_, x)| x.clone())
                .collect()
        }

        /// The `(layer, site)` of every call, in the pass's order.
        fn calls(&self) -> Vec<(usize, HookSite)> {
            let mut calls: Vec<(usize, HookSite)> = Vec::new();
            let (mut stream, mut heads) = (self.stream.iter(), self.heads.iter());
            for at in &self.order {
                let point = match at {
                    3 => stream.next().expect("a stream call").0,
                    _ => heads.next().expect("a heads call").0,
                };
                calls.push((point.layer, point.site));
            }
            calls
        }
    }

    impl ForwardHooks for Recorder {
        fn wants(
            &self,
            point: &HookPoint,
        ) -> bool {
            self.sites.contains(&point.site)
        }

        fn hook3(
            &mut self,
            point: &HookPoint,
            x: Tensor<3>,
        ) -> Tensor<3> {
            self.order.push(3);
            self.stream.push((*point, x.clone()));
            if self.silenced.contains(&(point.layer, point.site)) {
                x.zeros_like()
            } else {
                x
            }
        }

        fn hook4(
            &mut self,
            point: &HookPoint,
            x: Tensor<4>,
        ) -> Tensor<4> {
            self.order.push(4);
            self.heads.push((*point, x.clone()));
            if self.silenced.contains(&(point.layer, point.site)) {
                x.zeros_like()
            } else {
                x
            }
        }
    }

    /// A grouped-query attention layer: 4 heads of 8 over 2 key/value heads,
    /// 16 wide.
    fn layer(window: Option<usize>) -> CausalDecoderBlockConfig {
        CausalDecoderBlockConfig::new(
            CausalSelfAttentionConfig::new(4, 2, 16)
                .with_head_dim(Some(8))
                .with_sliding_window(window)
                .into(),
            BunsenGatedMlpConfig::new(16, 32).into(),
        )
    }

    /// A linear-attention layer, 16 wide.
    fn linear_layer() -> CausalDecoderBlockConfig {
        CausalDecoderBlockConfig::new(
            GatedDeltaNetConfig::new(16, 2, 4, 4, 3).into(),
            BunsenGatedMlpConfig::new(16, 32).into(),
        )
    }

    fn uniform(n: usize) -> UniformStackConfig {
        UniformStackConfig::new(
            n,
            layer(None),
            BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)),
            RotaryEmbeddingConfig::new(0, 8),
        )
    }

    /// Windowed, full, windowed: a window of 3, shorter than the inputs
    /// here.
    fn windowed() -> DecoderStackStructureConfig {
        PatternedStackConfig::new(
            vec![layer(Some(3)), layer(None)],
            vec![0, 1, 0],
            BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)),
            RotaryEmbeddingConfig::new(0, 8),
        )
        .to_structure()
    }

    /// A seeded stack of `structure`, a `[1, n, 16]` input, and the stack's
    /// rotary tables over it.
    fn setup(
        structure: DecoderStackStructureConfig,
        n: usize,
        device: &Device,
    ) -> (DecoderStack, Tensor<3>, RotarySet) {
        device.seed(7);
        let stack: DecoderStack = structure.init(device);
        let x: Tensor<3> = seeded_tensor(13, [1, n, 16], Distribution::Default, device);
        let r_emb = stack.rotary(n, device);
        (stack, x, r_emb)
    }

    /// `stack`'s uncached hooked pass over `x`.
    fn hooked(
        stack: &DecoderStack,
        x: &Tensor<3>,
        r_emb: &RotarySet,
        hooks: &mut Recorder,
    ) -> Tensor<3> {
        stack.forward_hooked(
            x.clone(),
            r_emb,
            None,
            None,
            DecoderStackSides::default(),
            hooks,
        )
    }

    /// Hooks that return what they are handed leave the pass as it was, to
    /// the bit, wherever the fused attention runs: every site but the
    /// weights. The sites fire in the pass's order, each once a layer.
    #[test]
    #[serial]
    fn test_identity_hooks_are_the_plain_pass() {
        let device = cpu_device();
        for structure in [uniform(3).to_structure(), windowed()] {
            let (stack, x, r_emb) = setup(structure, 6, &device);
            let plain = stack.forward_hidden(x.clone(), &r_emb, None);

            let mut hooks = Recorder::of(STREAM.into_iter().chain(HEADS));
            let y = hooked(&stack, &x, &r_emb, &mut hooks);
            assert_tensors_close(&y, &plain, IDENTICAL);

            let mut expected = vec![(0, HookSite::ResidIn)];
            for layer in 0..3 {
                expected.extend(
                    [
                        HookSite::ResidPre,
                        HookSite::HeadQ,
                        HookSite::HeadK,
                        HookSite::HeadV,
                        HookSite::HeadZ,
                        HookSite::AttnOut,
                        HookSite::ResidMid,
                        HookSite::MlpOut,
                        HookSite::ResidPost,
                    ]
                    .map(|site| (layer, site)),
                );
            }
            expected.push((0, HookSite::ResidFinal));
            assert_eq!(hooks.calls(), expected);
            assert!(hooks.stream.iter().all(|(point, _)| point.start == 0));

            // The ends of the stream are the pass's own.
            assert_tensors_close(&hooks.stream_at(0, HookSite::ResidIn)[0], &x, IDENTICAL);
            assert_tensors_close(
                &hooks.stream_at(0, HookSite::ResidFinal)[0],
                &plain,
                IDENTICAL,
            );
            assert_eq!(
                hooks.heads_at(1, HookSite::HeadQ)[0].dims(),
                [1, 4, 6, 8],
                "queries by head"
            );
            assert_eq!(
                hooks.heads_at(1, HookSite::HeadK)[0].dims(),
                [1, 2, 6, 8],
                "keys by key/value head"
            );
            assert_eq!(
                hooks.heads_at(1, HookSite::HeadV)[0].dims(),
                [1, 2, 6, 8],
                "values by key/value head"
            );
            assert_eq!(
                hooks.heads_at(1, HookSite::HeadZ)[0].dims(),
                [1, 4, 6, 8],
                "results by head"
            );
        }
    }

    /// With no site wanted, no hook is called.
    #[test]
    #[serial]
    fn test_unwanted_sites_are_not_called() {
        let device = cpu_device();
        let (stack, x, r_emb) = setup(uniform(2).to_structure(), 5, &device);
        let mut hooks = Recorder::default();
        let y = hooked(&stack, &x, &r_emb, &mut hooks);
        assert_tensors_close(&y, &stack.forward_hidden(x, &r_emb, None), IDENTICAL);
        assert!(hooks.stream.is_empty() && hooks.heads.is_empty());
    }

    /// What leaves each layer is what
    /// [`forward_layers_with`](DecoderStack::forward_layers_with) keeps.
    #[test]
    #[serial]
    fn test_resid_post_is_the_layer_outputs() {
        let device = cpu_device();
        let (stack, x, r_emb) = setup(uniform(3).to_structure(), 5, &device);
        let (y, states) =
            stack.forward_layers_with(x.clone(), &r_emb, DecoderStackSides::default());

        let mut hooks = Recorder::of([HookSite::ResidPost]);
        assert_tensors_close(&hooked(&stack, &x, &r_emb, &mut hooks), &y, IDENTICAL);
        assert_eq!(states.len(), 3);
        for (layer, state) in states.iter().enumerate() {
            assert_tensors_close(
                &hooks.stream_at(layer, HookSite::ResidPost)[0],
                state,
                IDENTICAL,
            );
        }
    }

    /// A pre-norm layer adds its two updates to the stream: the stream
    /// between its sublayers is what entered plus the mixer's update, and
    /// what leaves is that plus the feed-forward's.
    #[test]
    #[serial]
    fn test_a_layer_adds_its_two_updates() {
        let (device, _memory) = guarded_performance_device();
        let (stack, x, r_emb) = setup(uniform(3).to_structure(), 5, &device);
        let mut hooks = Recorder::of(STREAM);
        hooked(&stack, &x, &r_emb, &mut hooks);

        let tolerance = Tolerance::rel_abs(1e-5, 1e-5);
        for layer in 0..3 {
            let at = |site| hooks.stream_at(layer, site)[0].clone();
            let mid = at(HookSite::ResidPre) + at(HookSite::AttnOut);
            assert_tensors_close(&at(HookSite::ResidMid), &mid, tolerance);
            assert_tensors_close(
                &at(HookSite::ResidPost),
                &(mid + at(HookSite::MlpOut)),
                tolerance,
            );
            // Each layer enters with what the one before left.
            if layer > 0 {
                assert_tensors_close(
                    &at(HookSite::ResidPre),
                    &hooks.stream_at(layer - 1, HookSite::ResidPost)[0],
                    tolerance,
                );
            }
        }
        assert_tensors_close(
            &hooks.stream_at(0, HookSite::ResidPre)[0],
            &hooks.stream_at(0, HookSite::ResidIn)[0],
            tolerance,
        );
    }

    /// A layer's weights, where they are wanted, are
    /// [`attention_weights`](DecoderStack::attention_weights)'s; and the pass
    /// that builds them apart is the fused pass, to rounding.
    #[test]
    #[serial]
    fn test_pattern_is_the_attention_weights() {
        let (device, _memory) = guarded_performance_device();
        for structure in [uniform(3).to_structure(), windowed()] {
            let n = 6;
            let (stack, x, r_emb) = setup(structure, n, &device);
            let mut hooks = Recorder::of([HookSite::Pattern]);
            let y = hooked(&stack, &x, &r_emb, &mut hooks);

            let tolerance = Tolerance::rel_abs(1e-4, 1e-5);
            assert_tensors_close(
                &y,
                &stack.forward_hidden(x.clone(), &r_emb, None),
                tolerance,
            );
            let weights = stack.attention_weights(x.clone(), &r_emb, &[0, 1, 2], 0..n, 0..n);
            for (layer, expected) in weights.iter().enumerate() {
                let pattern = &hooks.heads_at(layer, HookSite::Pattern)[0];
                assert_eq!(pattern.dims(), [1, 4, n, n]);
                assert_tensors_close(pattern, expected, tolerance);
            }
        }
    }

    /// A decode through a cache, a prompt and then a token at a time, hands
    /// every site what the uncached pass does, for its own positions; each
    /// step's points say where it began.
    #[test]
    #[serial]
    fn test_hooked_cached_matches_uncached() {
        let (device, _memory) = guarded_performance_device();
        let n = 6;
        let (stack, x, r_emb) = setup(uniform(2).to_structure(), n, &device);
        let mut whole = Recorder::of_all();
        let y = hooked(&stack, &x, &r_emb, &mut whole);

        let steps = [0..3, 3..4, 4..5, 5..6];
        let mut cache = stack.decode_cache(1, n, KVCacheStorage::Auto, &device);
        let mut stepped = Recorder::of_all();
        let parts: Vec<Tensor<3>> = steps
            .iter()
            .map(|step| {
                stack.forward_cached_hooked(
                    x.clone().slice_dim(1, step.clone()),
                    &mut cache,
                    &mut stepped,
                )
            })
            .collect();

        let tolerance = Tolerance::rel_abs(1e-4, 1e-4);
        assert_tensors_close(&Tensor::cat(parts, 1), &y, tolerance);
        for layer in 0..2 {
            for site in STREAM {
                let all = whole.stream_at(layer, site);
                let by_step = stepped.stream_at(layer, site);
                if all.is_empty() {
                    assert!(by_step.is_empty(), "{site:?} of layer {layer}");
                    continue;
                }
                assert_eq!(by_step.len(), steps.len(), "{site:?} of layer {layer}");
                assert_tensors_close(&Tensor::cat(by_step, 1), &all[0], tolerance);
            }
            for site in HEADS {
                let by_step = stepped.heads_at(layer, site);
                assert_eq!(by_step.len(), steps.len(), "{site:?} of layer {layer}");
                assert_tensors_close(
                    &Tensor::cat(by_step, 2),
                    &whole.heads_at(layer, site)[0],
                    tolerance,
                );
            }
            // A step's weights: its queries' rows, over every key so far.
            let pattern = &whole.heads_at(layer, HookSite::Pattern)[0];
            let by_step = stepped.heads_at(layer, HookSite::Pattern);
            for (step, rows) in steps.iter().zip(&by_step) {
                assert_eq!(rows.dims(), [1, 4, step.len(), step.end]);
                assert_tensors_close(
                    rows,
                    &pattern
                        .clone()
                        .slice_dim(2, step.clone())
                        .slice_dim(3, 0..step.end),
                    tolerance,
                );
            }
        }
        let begun: Vec<usize> = stepped
            .stream
            .iter()
            .filter(|(point, _)| point.site == HookSite::ResidIn)
            .map(|(point, _)| point.start)
            .collect();
        assert_eq!(begun, [0, 3, 4, 5]);
        let in_attention: Vec<usize> = stepped
            .heads
            .iter()
            .filter(|(point, _)| point.layer == 1 && point.site == HookSite::HeadZ)
            .map(|(point, _)| point.start)
            .collect();
        assert_eq!(in_attention, [0, 3, 4, 5]);
    }

    /// With every head's result silenced, an attention's update is its
    /// output projection of nothing; the pass goes on from there, and is no
    /// longer the plain one.
    #[test]
    #[serial]
    fn test_silenced_heads_leave_the_projection_of_nothing() {
        let (device, _memory) = guarded_performance_device();
        for bias in [false, true] {
            device.seed(7);
            let block = CausalDecoderBlockConfig::new(
                CausalSelfAttentionConfig::new(4, 2, 16)
                    .with_head_dim(Some(8))
                    .with_output_bias(bias)
                    .into(),
                BunsenGatedMlpConfig::new(16, 32).into(),
            );
            let stack: DecoderStack = UniformStackConfig::new(
                3,
                block,
                BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)),
                RotaryEmbeddingConfig::new(0, 8),
            )
            .init(&device);
            let n = 5;
            let x: Tensor<3> = seeded_tensor(13, [1, n, 16], Distribution::Default, &device);
            let r_emb = stack.rotary(n, &device);

            let mut hooks =
                Recorder::of([HookSite::HeadZ, HookSite::AttnOut]).silencing(1, HookSite::HeadZ);
            let y = hooked(&stack, &x, &r_emb, &mut hooks);

            let attention = stack.layers[1].attn.branch.attention();
            let nothing = attention
                .c_proj
                .forward(Tensor::<3>::zeros([1, n, 32], &device));
            let tolerance = Tolerance::rel_abs(1e-5, 1e-6);
            assert_tensors_close(
                &hooks.stream_at(1, HookSite::AttnOut)[0],
                &nothing,
                tolerance,
            );

            let plain = stack.forward_hidden(x.clone(), &r_emb, None);
            let moved: f32 = (y - plain).abs().max().into_scalar();
            assert!(moved > 1e-3, "silencing a layer's heads moved nothing");
        }
    }

    /// The keys and values a hook returns are what the cache keeps: with a
    /// layer's values silenced at every step, a decode through a cache is the
    /// uncached pass with them silenced.
    #[test]
    #[serial]
    fn test_the_cache_keeps_what_a_hook_returns() {
        let (device, _memory) = guarded_performance_device();
        let n = 5;
        let (stack, x, r_emb) = setup(uniform(2).to_structure(), n, &device);
        let silencer = || Recorder::of([HookSite::HeadV]).silencing(0, HookSite::HeadV);
        let whole = hooked(&stack, &x, &r_emb, &mut silencer());

        let mut cache = stack.decode_cache(1, n, KVCacheStorage::Auto, &device);
        let mut hooks = silencer();
        let parts: Vec<Tensor<3>> = [0..2, 2..3, 3..4, 4..5]
            .into_iter()
            .map(|step| {
                stack.forward_cached_hooked(x.clone().slice_dim(1, step), &mut cache, &mut hooks)
            })
            .collect();
        let tolerance = Tolerance::rel_abs(1e-4, 1e-4);
        assert_tensors_close(&Tensor::cat(parts, 1), &whole, tolerance);

        let plain = stack.forward_hidden(x, &r_emb, None);
        let moved: f32 = (whole - plain).abs().max().into_scalar();
        assert!(moved > 1e-3, "silencing a layer's values moved nothing");
    }

    /// A layer that does not attend has the stream's sites and no head
    /// sites; the pass is the plain one.
    #[test]
    #[serial]
    fn test_a_linear_layer_has_the_streams_sites_alone() {
        let (device, _memory) = guarded_performance_device();
        // Linear, linear, attention, linear, attention.
        let structure = PatternedStackConfig::new(
            vec![linear_layer(), layer(None)],
            vec![0, 0, 1, 0, 1],
            BunsenNormalizationConfig::Rms(RmsNormConfig::new(0)),
            RotaryEmbeddingConfig::new(0, 8),
        )
        .to_structure();
        let (stack, x, r_emb) = setup(structure, 5, &device);
        let mut hooks = Recorder::of_all();
        let y = hooked(&stack, &x, &r_emb, &mut hooks);
        assert_tensors_close(
            &y,
            &stack.forward_hidden(x, &r_emb, None),
            Tolerance::rel_abs(1e-4, 1e-5),
        );
        for layer in 0..5 {
            assert_eq!(hooks.stream_at(layer, HookSite::AttnOut).len(), 1);
            assert_eq!(hooks.stream_at(layer, HookSite::MlpOut).len(), 1);
            let attends = [2, 4].contains(&layer);
            for site in HEADS.into_iter().chain([HookSite::Pattern]) {
                assert_eq!(
                    hooks.heads_at(layer, site).len(),
                    usize::from(attends),
                    "{site:?} of layer {layer}"
                );
            }
        }
    }

    /// A stack with attention-residual routes has no stream to hook.
    #[test]
    #[serial]
    #[should_panic(expected = "a stack with routes has no per-layer stream")]
    fn test_routes_take_no_hooks() {
        let device = cpu_device();
        let structure = uniform(2)
            .to_structure()
            .with_routes(Some(AttnResRoutesConfig::new()));
        let (stack, x, r_emb) = setup(structure, 4, &device);
        hooked(&stack, &x, &r_emb, &mut Recorder::default());
    }

    /// A hook gives back the shape it was handed.
    #[test]
    #[serial]
    #[should_panic(expected = "changed the shape")]
    fn test_a_hook_keeps_the_shape() {
        struct Shortens;
        impl ForwardHooks for Shortens {
            fn wants(
                &self,
                point: &HookPoint,
            ) -> bool {
                point.site == HookSite::ResidMid
            }

            fn hook3(
                &mut self,
                _point: &HookPoint,
                x: Tensor<3>,
            ) -> Tensor<3> {
                x.slice_dim(1, 0..1)
            }
        }
        let device = cpu_device();
        let (stack, x, r_emb) = setup(uniform(1).to_structure(), 4, &device);
        stack.forward_hooked(
            x,
            &r_emb,
            None,
            None,
            DecoderStackSides::default(),
            &mut Shortens,
        );
    }

    /// How a [`Replay`] puts a recorded tensor back in a pass.
    #[derive(Clone, Copy, Debug)]
    enum PutBack {
        /// The device's tensor, as the recording pass kept it.
        Kept,

        /// Its values read back to the host and uploaded again, in its
        /// dtype: a tensor the device has never computed.
        Uploaded,
    }

    impl PutBack {
        /// `recorded`, as this way puts it back.
        fn tensor<const D: usize>(
            self,
            recorded: Tensor<D>,
        ) -> Tensor<D> {
            match self {
                Self::Kept => recorded,
                Self::Uploaded => {
                    let options = (&recorded.device(), recorded.dtype());
                    let again = Tensor::from_data(recorded.to_data(), options);
                    assert_eq!(again.dtype(), recorded.dtype());
                    again
                }
            }
        }
    }

    /// Hooks that replace the tensor at every site they want with the one a
    /// recording pass kept there, call for call; and keep what they were
    /// handed, as a [`Recorder`] does.
    struct Replay {
        /// What this pass's sites were handed.
        seen: Recorder,

        /// The recording's stream tensors, in the pass's order.
        stream: VecDeque<(HookPoint, Tensor<3>)>,

        /// The recording's attention tensors, in the pass's order.
        heads: VecDeque<(HookPoint, Tensor<4>)>,

        /// How a recorded tensor is put back.
        put_back: PutBack,

        /// The `(layer, site)` that is handed its recorded tensor negated
        /// instead, if any: a branch off the recording.
        changed: Option<(usize, HookSite)>,
    }

    impl Replay {
        /// A replay of `recording`, at the sites it wanted.
        fn of(
            recording: &Recorder,
            put_back: PutBack,
        ) -> Self {
            Self {
                seen: Recorder::of(recording.sites.iter().copied()),
                stream: recording.stream.iter().cloned().collect(),
                heads: recording.heads.iter().cloned().collect(),
                put_back,
                changed: None,
            }
        }

        /// This replay, branching at `site` of `layer`.
        fn changing(
            mut self,
            layer: usize,
            site: HookSite,
        ) -> Self {
            self.changed = Some((layer, site));
            self
        }

        /// What goes back at `point`: the recorded tensor, or its negation
        /// where the replay branches.
        ///
        /// A branch must be a change the layers after it cannot undo. A
        /// scale by a power of two is not one: it is exact in every dtype,
        /// and the norm on a sublayer's input divides it out again but for
        /// its epsilon, which bf16 rounds away. A sign is exact too, and no
        /// norm removes it.
        fn put<const D: usize>(
            &self,
            point: &HookPoint,
            recorded: Tensor<D>,
        ) -> Tensor<D> {
            let recorded = self.put_back.tensor(recorded);
            if self.changed == Some((point.layer, point.site)) {
                recorded.neg()
            } else {
                recorded
            }
        }
    }

    impl ForwardHooks for Replay {
        fn wants(
            &self,
            point: &HookPoint,
        ) -> bool {
            self.seen.wants(point)
        }

        fn hook3(
            &mut self,
            point: &HookPoint,
            x: Tensor<3>,
        ) -> Tensor<3> {
            drop(self.seen.hook3(point, x));
            let (at, recorded) = self.stream.pop_front().expect("a recorded call");
            assert_eq!(&at, point, "the replay is the recording's pass");
            self.put(point, recorded)
        }

        fn hook4(
            &mut self,
            point: &HookPoint,
            x: Tensor<4>,
        ) -> Tensor<4> {
            drop(self.seen.hook4(point, x));
            let (at, recorded) = self.heads.pop_front().expect("a recorded call");
            assert_eq!(&at, point, "the replay is the recording's pass");
            self.put(point, recorded)
        }
    }

    /// Whether `a` and `b` are one shape, one dtype and the same bytes.
    fn same_bits<const D: usize>(
        a: &Tensor<D>,
        b: &Tensor<D>,
    ) -> bool {
        a.dims() == b.dims()
            && a.dtype() == b.dtype()
            && a.to_data().as_bytes() == b.to_data().as_bytes()
    }

    /// Asserts that `actual` is `expected` bit for bit, in the dtype they
    /// are in: their bytes as the device holds them, with no cast and no
    /// tolerance. A negative zero is not a zero, and a NaN is its own
    /// payload.
    #[track_caller]
    fn assert_same_bits<const D: usize>(
        actual: &Tensor<D>,
        expected: &Tensor<D>,
        what: &str,
    ) {
        assert_eq!(actual.dims(), expected.dims(), "{what}: the shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{what}: the dtype");
        let (a, e) = (actual.to_data(), expected.to_data());
        let width = e.as_bytes().len() / e.num_elements().max(1);
        let differing: Vec<usize> = a
            .as_bytes()
            .chunks(width)
            .zip(e.as_bytes().chunks(width))
            .enumerate()
            .filter(|(_, (a, e))| a != e)
            .map(|(i, _)| i)
            .collect();
        if let Some(&i) = differing.first() {
            // The values, for the report alone.
            let (va, ve) = (
                tensor_to_vec_as::<f32, D>(actual),
                tensor_to_vec_as::<f32, D>(expected),
            );
            let widest = differing
                .iter()
                .map(|&i| (va[i] - ve[i]).abs())
                .fold(0.0_f32, f32::max);
            panic!(
                "{what}: {} of {} {:?} values differ, by at most {widest:e}; the first at {i}: \
                 bytes {:02x?} ({:e}) against {:02x?} ({:e})",
                differing.len(),
                e.num_elements(),
                expected.dtype(),
                &a.as_bytes()[i * width..(i + 1) * width],
                va[i],
                &e.as_bytes()[i * width..(i + 1) * width],
                ve[i],
            );
        }
    }

    /// One way to replay a pass.
    #[derive(Clone, Copy, Debug)]
    struct Variant {
        /// The dtype the stack and its stream are in.
        dtype: DType,

        /// Through a decode cache (a prompt, then a token at a time), or
        /// uncached.
        cached: bool,

        /// Whether the attention weights are wanted, and put back.
        pattern: bool,

        /// How a recorded tensor is put back.
        put_back: PutBack,

        /// The scores an attention builds in one block of query rows, when
        /// the test makes its layers attend in blocks.
        max_scores: Option<usize>,
    }

    impl Variant {
        /// The calls of a pass over `n` positions.
        fn steps(
            &self,
            n: usize,
        ) -> Vec<Range<usize>> {
            if self.cached {
                (3..n).fold(vec![0..3], |mut steps, at| {
                    steps.push(at..at + 1);
                    steps
                })
            } else {
                vec![0..n]
            }
        }

        /// Every site this variant records and puts back.
        fn sites(&self) -> Vec<HookSite> {
            STREAM
                .into_iter()
                .chain(HEADS)
                .chain(self.pattern.then_some(HookSite::Pattern))
                .collect()
        }
    }

    /// The float dtypes `device` computes in, of the three a model runs in.
    fn dtypes_on(device: &Device) -> Vec<DType> {
        [DType::F32, DType::F16, DType::BF16]
            .into_iter()
            .filter(|&dtype| device.supports_dtype(dtype))
            .collect()
    }

    /// A budget of scores that makes these tests' layers attend in blocks:
    /// 4 heads over 6 keys, a row a block; over a prompt's 3, two rows.
    const BLOCKED: usize = 24;

    /// [`setup`], with the stack and its input in `dtype`.
    fn setup_as(
        structure: DecoderStackStructureConfig,
        n: usize,
        dtype: DType,
        device: &Device,
    ) -> (DecoderStack, Tensor<3>, RotarySet) {
        let (stack, x, _) = setup(structure, n, device);
        let stack = stack.map(&mut DTypeMapper::new(dtype));
        let r_emb = stack.rotary(n, device);
        (stack, x.cast(dtype), r_emb)
    }

    /// One pass of `stack` over `x`, call by call of `steps`: uncached when
    /// `cached` is false (one step, the whole input), else through a new
    /// decode cache; plain without hooks, hooked with them.
    fn pass(
        stack: &DecoderStack,
        x: &Tensor<3>,
        r_emb: &RotarySet,
        steps: &[Range<usize>],
        cached: bool,
        mut hooks: Option<&mut dyn ForwardHooks>,
    ) -> Vec<Tensor<3>> {
        let device = x.device();
        if !cached {
            assert_eq!(steps, [0..x.dims()[1]]);
            return vec![match hooks {
                Some(hooks) => stack.forward_hooked(
                    x.clone(),
                    r_emb,
                    None,
                    None,
                    DecoderStackSides::default(),
                    hooks,
                ),
                None => stack.forward_hidden(x.clone(), r_emb, None),
            }];
        }
        let mut cache = stack.decode_cache(1, x.dims()[1], KVCacheStorage::Auto, &device);
        steps
            .iter()
            .map(|step| {
                let x = x.clone().slice_dim(1, step.clone());
                match hooks.as_deref_mut() {
                    Some(hooks) => stack.forward_cached_hooked(x, &mut cache, hooks),
                    None => stack.forward_cached(x, &mut cache),
                }
            })
            .collect()
    }

    /// [`pass`], its attentions under `variant`'s budget of scores: what it
    /// returned, after checking that every layer attended in blocks where
    /// the budget asks it to (in the one call whose queries are several),
    /// and none did without one.
    fn pass_of(
        variant: Variant,
        stack: &DecoderStack,
        x: &Tensor<3>,
        r_emb: &RotarySet,
        hooks: Option<&mut dyn ForwardHooks>,
    ) -> Vec<Tensor<3>> {
        let steps = variant.steps(x.dims()[1]);
        let (outputs, split) = row_blocks::with_max_scores(variant.max_scores, || {
            pass(stack, x, r_emb, &steps, variant.cached, hooks)
        });
        let expected = match variant.max_scores {
            Some(_) => stack.layers.len(),
            None => 0,
        };
        assert_eq!(split, expected, "{variant:?}: layers attending in blocks");
        outputs
    }

    /// A pass that records every site, then a pass that puts each recorded
    /// tensor back at its site: both are the plain pass, and the second's
    /// sites are handed what the first's were, bit for bit, in the stack's
    /// dtype.
    ///
    /// Under burn's fusion (`fused`), a tensor put back ends the kernel its
    /// operation was fused in, and the kernel after it rounds on its own: the
    /// recording is still the plain pass bit for bit, once the model has run
    /// a pass, and the replay's sites are the recording's to rounding
    /// ([`check_replays_agree`] holds two replays to each other, to the bit).
    fn check_replay(
        structure: DecoderStackStructureConfig,
        variant: Variant,
        fused: bool,
        device: &Device,
    ) {
        let what = alloc::format!("{variant:?}, {} layers", structure.layers.len());
        let n = 6;
        let n_layers = structure.layers.len();
        let (stack, x, r_emb) = setup_as(structure, n, variant.dtype, device);
        let steps = variant.steps(n);
        if fused {
            // A new model's first pass under fusion is not its later ones',
            // to rounding: the pass compared is one after it.
            pass_of(variant, &stack, &x, &r_emb, None);
        }
        let plain = pass_of(variant, &stack, &x, &r_emb, None);
        assert!(plain.iter().all(|y| y.dtype() == variant.dtype), "{what}");

        let mut recording = Recorder::of(variant.sites());
        let recorded = pass_of(variant, &stack, &x, &r_emb, Some(&mut recording));
        assert_eq!(
            recording.heads_at(0, HookSite::Pattern).len(),
            if variant.pattern { steps.len() } else { 0 },
            "{what}"
        );
        // Every site of every layer, every step: 2 of the stack, and 5 on
        // the stream and 4 or 5 in the attention of each layer; each in the
        // stack's dtype.
        assert_eq!(recording.stream.len(), steps.len() * (2 + 5 * n_layers));
        assert_eq!(
            recording.heads.len(),
            steps.len() * n_layers * (4 + usize::from(variant.pattern))
        );
        assert!(
            recording
                .stream
                .iter()
                .all(|(_, x)| x.dtype() == variant.dtype)
                && recording
                    .heads
                    .iter()
                    .all(|(_, x)| x.dtype() == variant.dtype),
            "{what}: every site in the stack's dtype"
        );

        let mut replay = Replay::of(&recording, variant.put_back);
        let replayed = pass_of(variant, &stack, &x, &r_emb, Some(&mut replay));
        assert!(
            replay.stream.is_empty() && replay.heads.is_empty(),
            "{what}"
        );

        for (step, plain) in plain.iter().enumerate() {
            let at = alloc::format!("{what}, step {step}");
            assert_same_bits(&recorded[step], plain, &alloc::format!("{at}: recorded"));
            assert_same_bits(&replayed[step], plain, &alloc::format!("{at}: replayed"));
        }
        // What a fused replay's sites are handed, against the recording's.
        let rounding = Tolerance::rel_abs(1e-5, 1e-6);
        assert_eq!(replay.seen.stream.len(), recording.stream.len());
        for ((point, seen), (at, kept)) in replay.seen.stream.iter().zip(&recording.stream) {
            assert_eq!(point, at);
            if fused {
                assert_tensors_close(seen, kept, rounding);
            } else {
                assert_same_bits(seen, kept, &alloc::format!("{what}: {point:?}"));
            }
        }
        assert_eq!(replay.seen.heads.len(), recording.heads.len());
        for ((point, seen), (at, kept)) in replay.seen.heads.iter().zip(&recording.heads) {
            assert_eq!(point, at);
            if fused {
                assert_tensors_close(seen, kept, rounding);
            } else {
                assert_same_bits(seen, kept, &alloc::format!("{what}: {point:?}"));
            }
        }
        // The stream's last site is what each step returned.
        let last: Vec<Tensor<3>> = recording.stream_at(0, HookSite::ResidFinal);
        for (step, plain) in plain.iter().enumerate() {
            assert_same_bits(&last[step], plain, &alloc::format!("{what}: ResidFinal"));
        }
    }

    /// Every [`Variant`] of a replay on `device`, in each dtype it computes
    /// in: uncached and through a cache, with the attention weights wanted
    /// and not, the recording put back as the device kept it and as uploaded
    /// again; its layers attending under `max_scores`.
    fn variants_on(
        max_scores: Option<usize>,
        device: &Device,
    ) -> Vec<Variant> {
        let mut variants = Vec::new();
        for dtype in dtypes_on(device) {
            for cached in [false, true] {
                for pattern in [false, true] {
                    for put_back in [PutBack::Kept, PutBack::Uploaded] {
                        variants.push(Variant {
                            dtype,
                            cached,
                            pattern,
                            put_back,
                            max_scores,
                        });
                    }
                }
            }
        }
        variants
    }

    /// [`check_replay`] over grouped-query stacks, full and windowed, in
    /// every variant `device` runs.
    fn check_replays(
        max_scores: Option<usize>,
        fused: bool,
        device: &Device,
    ) {
        for structure in [uniform(3).to_structure(), windowed()] {
            for variant in variants_on(max_scores, device) {
                check_replay(structure.clone(), variant, fused, device);
            }
        }
    }

    /// Putting every site's own tensor back is the plain pass, bit for bit,
    /// on the CPU: in f32, and in each half dtype it computes in.
    #[test]
    #[serial]
    fn test_replaying_every_site_is_the_plain_pass_on_the_cpu() {
        let device = cpu_device();
        // Every dtype is run here, whatever the tests' device computes in.
        assert_eq!(dtypes_on(&device), [DType::F32, DType::F16, DType::BF16]);
        check_replays(None, false, &device);
    }

    /// Putting every site's own tensor back is the plain pass, bit for bit,
    /// on the device the tests compute on, in each dtype it computes in; to
    /// rounding at the replay's sites under burn's fusion (the `fusion`
    /// feature), where the recording alone is held to the bit.
    #[test]
    #[serial]
    fn test_replaying_every_site_is_the_plain_pass() {
        let (device, _memory) = guarded_performance_device();
        check_replays(None, cfg!(feature = "fusion"), &device);
    }

    /// The same, through layers that attend in blocks of query rows: the
    /// weights handed over whole are the blocks', and what comes back is
    /// applied in the plain pass's blocks.
    #[test]
    #[serial]
    fn test_replaying_through_row_blocks_is_the_plain_pass_on_the_cpu() {
        check_replays(Some(BLOCKED), false, &cpu_device());
    }

    /// The same, through layers that attend in blocks of query rows, on the
    /// device the tests compute on.
    #[test]
    #[serial]
    fn test_replaying_through_row_blocks_is_the_plain_pass() {
        let (device, _memory) = guarded_performance_device();
        check_replays(Some(BLOCKED), cfg!(feature = "fusion"), &device);
    }

    /// Two replays of one recording are one pass, bit for bit: their
    /// outputs, and what their sites are handed. And a replay that branches
    /// (one site of one layer handed another tensor) is the plain replay at
    /// every site of the layers before the branch, in every call; and is not
    /// at the site the branch feeds.
    fn check_replays_agree(
        structure: DecoderStackStructureConfig,
        variant: Variant,
        device: &Device,
    ) {
        let what = alloc::format!("{variant:?}, {} layers", structure.layers.len());
        let (stack, x, r_emb) = setup_as(structure, 6, variant.dtype, device);
        // Past a new model's first pass, which fusion rounds on its own.
        pass_of(variant, &stack, &x, &r_emb, None);
        let mut recording = Recorder::of(variant.sites());
        pass_of(variant, &stack, &x, &r_emb, Some(&mut recording));

        let replay = |branch: Option<(usize, HookSite)>| {
            let mut hooks = Replay::of(&recording, variant.put_back);
            if let Some((layer, site)) = branch {
                hooks = hooks.changing(layer, site);
            }
            let outputs = pass_of(variant, &stack, &x, &r_emb, Some(&mut hooks));
            (outputs, hooks.seen)
        };
        let (first, first_seen) = replay(None);
        let (second, second_seen) = replay(None);
        for (step, (a, b)) in second.iter().zip(&first).enumerate() {
            assert_same_bits(a, b, &alloc::format!("{what}: two replays, step {step}"));
        }
        for ((point, a), (_, b)) in second_seen.stream.iter().zip(&first_seen.stream) {
            assert_same_bits(a, b, &alloc::format!("{what}: two replays, {point:?}"));
        }
        for ((point, a), (_, b)) in second_seen.heads.iter().zip(&first_seen.heads) {
            assert_same_bits(a, b, &alloc::format!("{what}: two replays, {point:?}"));
        }

        // A branch, and the site computed from it.
        let at = 1;
        for (site, fed) in [
            (HookSite::ResidMid, HookSite::MlpOut),
            (HookSite::HeadZ, HookSite::AttnOut),
        ] {
            let (_, branched) = replay(Some((at, site)));
            let what = alloc::format!("{what}: a branch at {site:?}");
            let before = |point: &HookPoint| point.layer < at && point.site != HookSite::ResidFinal;
            let mut held = 0;
            for ((point, a), (_, b)) in branched.stream.iter().zip(&first_seen.stream) {
                if before(point) {
                    assert_same_bits(a, b, &alloc::format!("{what}, {point:?}"));
                    held += 1;
                }
            }
            for ((point, a), (_, b)) in branched.heads.iter().zip(&first_seen.heads) {
                if before(point) {
                    assert_same_bits(a, b, &alloc::format!("{what}, {point:?}"));
                    held += 1;
                }
            }
            // Layer 0's sites, in every call: ResidIn, 5 on the stream and 4
            // or 5 in the attention.
            let calls = variant.steps(6).len();
            assert_eq!(held, calls * (10 + usize::from(variant.pattern)), "{what}");
            // The branch is real: the site it feeds is handed another tensor.
            let handed = |seen: &Recorder| seen.stream_at(at, fed)[0].clone();
            assert!(
                !same_bits(&handed(&branched), &handed(&first_seen)),
                "{what} changed nothing"
            );
        }
    }

    /// [`check_replays_agree`] over grouped-query stacks, full and windowed,
    /// in every variant `device` runs.
    fn check_all_replays_agree(device: &Device) {
        for structure in [uniform(3).to_structure(), windowed()] {
            for variant in variants_on(None, device) {
                check_replays_agree(structure.clone(), variant, device);
            }
        }
    }

    /// Replays of one recording agree with each other, and a branch leaves
    /// the layers before it alone, bit for bit, on the CPU.
    #[test]
    #[serial]
    fn test_replays_agree_with_each_other_on_the_cpu() {
        check_all_replays_agree(&cpu_device());
    }

    /// Replays of one recording agree with each other, and a branch leaves
    /// the layers before it alone, bit for bit, on the device the tests
    /// compute on: under burn's fusion too.
    #[test]
    #[serial]
    fn test_replays_agree_with_each_other() {
        let (device, _memory) = guarded_performance_device();
        check_all_replays_agree(&device);
    }

    /// The comparison the replay tests stand on tells a last bit, and a
    /// zero's sign, apart.
    #[test]
    #[serial]
    fn test_same_bits_tells_a_last_bit() {
        let device = cpu_device();
        let of = |values: [f32; 2]| Tensor::<1>::from_data(values, &device);
        assert_same_bits(&of([1.0, 0.0]), &of([1.0, 0.0]), "the same");
        for other in [[1.0 + f32::EPSILON, 0.0], [1.0, -0.0]] {
            let caught = std::panic::catch_unwind(|| {
                assert_same_bits(&of(other), &of([1.0, 0.0]), "one bit");
            });
            assert!(caught.is_err(), "{other:?} passed for [1.0, 0.0]");
        }
        // A half dtype's last bit, in that dtype: 2^-10 above 1 in f16, 2^-7
        // in bf16.
        for (dtype, last_bit) in [(DType::F16, 1.0 / 1024.0), (DType::BF16, 1.0 / 128.0)] {
            if !device.supports_dtype(dtype) {
                continue;
            }
            let one = of([1.0, 0.0]).cast(dtype);
            let next = of([1.0 + last_bit, 0.0]).cast(dtype);
            assert_same_bits(&one, &one.clone(), "the same");
            let caught = std::panic::catch_unwind(|| assert_same_bits(&next, &one, "one bit"));
            assert!(caught.is_err(), "{dtype:?}: its last bit passed");
            // The same values in another dtype are not the same bits.
            let caught = std::panic::catch_unwind(|| {
                assert_same_bits(&of([1.0, 0.0]), &one, "a dtype");
            });
            assert!(caught.is_err(), "f32 passed for {dtype:?}");
        }
    }

    /// A hook gives back the dtype it was handed: a put-back in another
    /// dtype is refused, not cast.
    #[test]
    #[serial]
    #[should_panic(expected = "changed the dtype")]
    fn test_a_hook_keeps_the_dtype() {
        struct Narrows;
        impl ForwardHooks for Narrows {
            fn wants(
                &self,
                point: &HookPoint,
            ) -> bool {
                point.site == HookSite::ResidMid
            }

            fn hook3(
                &mut self,
                _point: &HookPoint,
                x: Tensor<3>,
            ) -> Tensor<3> {
                x.cast(DType::F16)
            }
        }
        let device = cpu_device();
        let (stack, x, r_emb) = setup(uniform(1).to_structure(), 4, &device);
        stack.forward_hooked(
            x,
            &r_emb,
            None,
            None,
            DecoderStackSides::default(),
            &mut Narrows,
        );
    }

    /// A site's rank says which hook it reaches.
    #[test]
    fn test_site_ranks() {
        assert!(STREAM.iter().all(|site| site.rank() == 3));
        assert!(HEADS.iter().all(|site| site.rank() == 4));
        assert_eq!(HookSite::Pattern.rank(), 4);
    }
}
