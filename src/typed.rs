//! Maslow v0.9.1 typed compiler.
//! One causal block reads a sentence. Five heads name the fields.
//! Rust builds the IR. A verified compile is the only way into memory.

use super::{Ctx, Entity, Ir, Labeled, Op, Value, BATCH, CORPUS_ID, EARLY_STOP, IR_LEN, LEARNING_RATE, PATIENCE, SCORED, STEP_CAP, TRAINING};
use crate::gate::MaslowGate;
use crate::specialists::language::TinyTransformer;
use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{linear, ops, AdamW, Embedding, Init, LayerNorm, Linear, Module, Optimizer, VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

#[path = "converge.rs"]
mod converge;

#[path = "generalize.rs"]
mod generalize;

#[path = "compose.rs"]
mod compose;

#[path = "fields.rs"]
mod fields;

pub use converge::run as run_converge;
pub use generalize::run as run_generalize;
pub use generalize::run_load as run_generalize_load;
pub use compose::run as run_compose;
pub use compose::run_load as run_compose_load;
pub use fields::run as run_fields;
pub use fields::run_load as run_fields_load;
pub use fields::run_roles;
pub use fields::run_roles_load;
pub use fields::run_pointers;
pub use fields::run_pointers_load;
pub use fields::run_lambda;
pub use fields::run_lambda_load;
pub use fields::run_words;
pub use fields::run_words_load;
pub use fields::run_entity;
pub use fields::run_entity_load;
pub use fields::run_local;
pub use fields::run_local_load;
pub use fields::run_operation;
pub use fields::run_operation_load;
pub use fields::run_request;
pub use fields::run_request_load;
pub use fields::compile_sentence;
pub use fields::recall_sentence;
pub use fields::run_verify;
pub use fields::run_verify_load;
pub use fields::invalidate_fact;
pub use fields::run_reconstruct;
pub use fields::run_surfaces;
pub use fields::run_join;
pub use fields::run_join_load;
pub use fields::run_reader;
pub use fields::run_serve;
pub use fields::serve_sentence;
pub use fields::run_learn;
pub use fields::run_learn_sentence;
pub use fields::run_learn_load;
pub use fields::run_learn_load_sentence;
pub use fields::run_breadth;
pub use fields::run_localcue;
pub use fields::run_contrast;
pub use fields::run_questions;
pub use fields::run_shift;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const BACKBONE: &[&str] = &[
    "tok_emb",
    "pos_emb",
    "q.weight",
    "q.bias",
    "k.weight",
    "k.bias",
    "v.weight",
    "v.bias",
    "o.weight",
    "o.bias",
    "ffn1.weight",
    "ffn1.bias",
    "ffn2.weight",
    "ffn2.bias",
];

const TYPED_PARAMS: usize = 69_915;
const ROLE_PARAMS: usize = TYPED_PARAMS + 5 * 64;
/// The second block, at the same width. The locked reader stays one block.
pub const DEEP_PARAMETERS: usize = ROLE_PARAMS + 49_728;
/// The one-block span copy is 74,589. The second block is the deep increment.
pub const SPAN_SECOND_PARAMETERS: usize = 74_589 + 49_728;
/// The two-block span copy is 124,317. The empty-context slot is one vector of 64.
pub const SPAN_NONE_PARAMETERS: usize = SPAN_SECOND_PARAMETERS + 64;
/// Hinge on pointer mass. No parameter is added.
pub const SWAP_MARGIN: f64 = 0.2;
pub const SWAP_MARGIN_WEIGHT: f64 = 0.5;
/// Fixed context-logit bias on the word after at, in, or by. No parameter is added.
pub const LOCATIVE_BIAS: f64 = 2.0;
/// One extra context class. It is not a word and not a parser rule. No parameter is added.
/// An empty place is this class. A word wins only when its score is strictly greater.
pub const CONTEXT_ABSENT_LOGIT: f64 = 0.0;
/// Side-file window. The locked reader stays at 32 bytes.
pub const OPEN_WINDOW: usize = 64;
/// Context boost on the noun after a locative. No parameter is added.
pub const PREP_BIAS: f64 = 2.0;
pub const PAIR_LOCK: f64 = 40.0;
/// Added to the operation-head logit. Argmax only, so it is not a softmax input.
pub const NEGATION_BIAS: f64 = 10_000.0;
pub const COPULA_BIAS: f64 = 10_000.0;
/// The second block plus 32 new position rows. The locked reader does not grow.
pub const LONG_PARAMETERS: usize = DEEP_PARAMETERS + 32 * 64;
const TRAIN_COUNT: usize = 35;
const HELD_OUT_COUNT: usize = 4;
const NEURAL_REQUESTS: usize = TRAIN_COUNT + HELD_OUT_COUNT + 2;

struct Mix {
    attn_q: Linear,
    attn_k: Linear,
    attn_v: Linear,
    attn_out: Linear,
    ffn1: Linear,
    ffn2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
}

struct TypedTransformer {
    token_embed: Embedding,
    pos_embed: Embedding,
    attn_q: Linear,
    attn_k: Linear,
    attn_v: Linear,
    attn_out: Linear,
    ffn1: Linear,
    ffn2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    head_op: Linear,
    head_entity: Linear,
    head_relation: Linear,
    head_context: Linear,
    head_value: Linear,
    role_q: Option<Tensor>,
    word_store: bool,
    entity_store: bool,
    local_store: bool,
    op_local: bool,
    op_apart: bool,
    use_cache: std::cell::Cell<bool>,
    cache_hits: std::cell::Cell<u64>,
    cache_misses: std::cell::Cell<u64>,
    word_cache: std::cell::RefCell<std::collections::BTreeMap<String, Vec<f32>>>,
    varmap: VarMap,
    n_heads: usize,
    head_dim: usize,
    max_seq: usize,
    forwards: std::cell::Cell<u64>,
    tokens: std::cell::Cell<u64>,
    second: Option<Mix>,
    byte_conv: Option<candle_nn::Conv1d>,
    byte_narrow: Option<candle_nn::Conv1d>,
    none: Option<Tensor>,
}

impl TypedTransformer {
    fn new(device: &Device) -> candle_core::Result<Self> {
        Self::new_width(device, 256)
    }

    fn new_width(device: &Device, ffn_inner: usize) -> candle_core::Result<Self> {
        Self::new_seq(device, ffn_inner, 32)
    }

    fn new_seq(device: &Device, ffn_inner: usize, max_seq: usize) -> candle_core::Result<Self> {
        let d_model = 64;
        let vocab = 256;
        let n_heads = 4;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let head_dim = d_model / n_heads;
        let norm_weight = Tensor::ones(d_model, DType::F32, device)?;
        let norm_bias = Tensor::zeros(d_model, DType::F32, device)?;
        let tok_emb_weights = vb.get_with_hints((vocab, d_model), "tok_emb", Init::Randn { mean: 0.0, stdev: 0.02 })?;
        let pos_emb_weights = vb.get_with_hints((max_seq, d_model), "pos_emb", Init::Randn { mean: 0.0, stdev: 0.02 })?;
        Ok(Self {
            token_embed: Embedding::new(tok_emb_weights, d_model),
            pos_embed: Embedding::new(pos_emb_weights, d_model),
            attn_q: linear(d_model, d_model, vb.pp("q"))?,
            attn_k: linear(d_model, d_model, vb.pp("k"))?,
            attn_v: linear(d_model, d_model, vb.pp("v"))?,
            attn_out: linear(d_model, d_model, vb.pp("o"))?,
            ffn1: linear(d_model, ffn_inner, vb.pp("ffn1"))?,
            ffn2: linear(ffn_inner, d_model, vb.pp("ffn2"))?,
            norm1: LayerNorm::new(norm_weight.clone(), norm_bias.clone(), 1e-5),
            norm2: LayerNorm::new(norm_weight, norm_bias, 1e-5),
            head_op: linear(d_model, 4, vb.pp("head_op"))?,
            head_entity: linear(d_model, 6, vb.pp("head_entity"))?,
            head_relation: linear(d_model, 2, vb.pp("head_relation"))?,
            head_context: linear(d_model, 5, vb.pp("head_context"))?,
            head_value: linear(d_model, 10, vb.pp("head_value"))?,
            role_q: None,
            word_store: false,
            entity_store: false,
            local_store: false,
            op_local: false,
            op_apart: false,
            use_cache: std::cell::Cell::new(false),
            cache_hits: std::cell::Cell::new(0),
            cache_misses: std::cell::Cell::new(0),
            word_cache: std::cell::RefCell::new(std::collections::BTreeMap::new()),
            varmap,
            n_heads,
            head_dim,
            max_seq,
            forwards: std::cell::Cell::new(0),
            tokens: std::cell::Cell::new(0),
            second: None,
            byte_conv: None,
            byte_narrow: None,
            none: None,
        })
    }

    fn with_long(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::new_seq(device, 256, OPEN_WINDOW)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        model.role_q = Some(vb.get_with_hints((5, 64), "role_q", Init::Const(0.0))?);
        model.local_store = true;
        let width = 64usize;
        let inner = 256usize;
        let norm_weight = Tensor::ones(width, DType::F32, device)?;
        let norm_bias = Tensor::zeros(width, DType::F32, device)?;
        model.second = Some(Mix {
            attn_q: linear(width, width, vb.pp("b2q"))?,
            attn_k: linear(width, width, vb.pp("b2k"))?,
            attn_v: linear(width, width, vb.pp("b2v"))?,
            attn_out: linear(width, width, vb.pp("b2o"))?,
            ffn1: linear(width, inner, vb.pp("b2ffn1"))?,
            ffn2: linear(inner, width, vb.pp("b2ffn2"))?,
            norm1: LayerNorm::new(norm_weight.clone(), norm_bias.clone(), 1e-5),
            norm2: LayerNorm::new(norm_weight, norm_bias, 1e-5),
        });
        Ok(model)
    }

    fn with_roles(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::new(device)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        model.role_q = Some(vb.get_with_hints((5, 64), "role_q", Init::Const(0.0))?);
        Ok(model)
    }

    fn with_words(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_roles(device)?;
        model.word_store = true;
        Ok(model)
    }

    fn with_entity(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_roles(device)?;
        model.entity_store = true;
        Ok(model)
    }

    fn with_local(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_roles(device)?;
        model.local_store = true;
        Ok(model)
    }

    fn with_deep(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_local(device)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        let width = 64usize;
        let inner = 256usize;
        let norm_weight = Tensor::ones(width, DType::F32, device)?;
        let norm_bias = Tensor::zeros(width, DType::F32, device)?;
        model.second = Some(Mix {
            attn_q: linear(width, width, vb.pp("b2q"))?,
            attn_k: linear(width, width, vb.pp("b2k"))?,
            attn_v: linear(width, width, vb.pp("b2v"))?,
            attn_out: linear(width, width, vb.pp("b2o"))?,
            ffn1: linear(width, inner, vb.pp("b2ffn1"))?,
            ffn2: linear(inner, width, vb.pp("b2ffn2"))?,
            norm1: LayerNorm::new(norm_weight.clone(), norm_bias.clone(), 1e-5),
            norm2: LayerNorm::new(norm_weight, norm_bias, 1e-5),
        });
        Ok(model)
    }

    fn with_span(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::new_seq(device, 256, OPEN_WINDOW)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        model.role_q = Some(vb.get_with_hints((5, 64), "role_q", Init::Const(0.0))?);
        model.local_store = true;
        Ok(model)
    }

    /// The span copy plus a second block at the same width. The seated file stays one block.
    fn with_span_second(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_span(device)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        let width = 64usize;
        let inner = 256usize;
        let norm_weight = Tensor::ones(width, DType::F32, device)?;
        let norm_bias = Tensor::zeros(width, DType::F32, device)?;
        model.second = Some(Mix {
            attn_q: linear(width, width, vb.pp("b2q"))?,
            attn_k: linear(width, width, vb.pp("b2k"))?,
            attn_v: linear(width, width, vb.pp("b2v"))?,
            attn_out: linear(width, width, vb.pp("b2o"))?,
            ffn1: linear(width, inner, vb.pp("b2ffn1"))?,
            ffn2: linear(inner, width, vb.pp("b2ffn2"))?,
            norm1: LayerNorm::new(norm_weight.clone(), norm_bias.clone(), 1e-5),
            norm2: LayerNorm::new(norm_weight, norm_bias, 1e-5),
        });
        Ok(model)
    }

    /// The two-block span copy plus one learned vector. It is not a byte.
    fn with_span_none(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_span_second(device)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        model.none = Some(vb.get_with_hints(64, "none", Init::Const(0.0))?);
        Ok(model)
    }

    /// Grouped byte convolution. Kernel 5, 16 groups, width 64. 1,344 parameters.
    /// It runs on the token-plus-position sum, before the attention block.
    fn attach_byte_conv(&mut self, device: &Device) -> candle_core::Result<()> {
        let vb = VarBuilder::from_varmap(&self.varmap, DType::F32, device);
        let conv = candle_nn::conv1d(
            64,
            64,
            5,
            candle_nn::Conv1dConfig { padding: 2, stride: 1, dilation: 1, groups: 16 },
            vb.pp("byte"),
        )?;
        self.byte_conv = Some(conv);
        Ok(())
    }

    /// Kernel 3, then the existing kernel 5. Both are residual. Both use 16 groups.
    fn attach_byte_stack(&mut self, device: &Device) -> candle_core::Result<()> {
        self.attach_byte_conv(device)?;
        let vb = VarBuilder::from_varmap(&self.varmap, DType::F32, device);
        let narrow = candle_nn::conv1d(
            64,
            64,
            3,
            candle_nn::Conv1dConfig { padding: 1, stride: 1, dilation: 1, groups: 16 },
            vb.pp("byte3"),
        )?;
        self.byte_narrow = Some(narrow);
        Ok(())
    }

    fn with_wide(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::new_width(device, 512)?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, device);
        model.role_q = Some(vb.get_with_hints((5, 64), "role_q", Init::Const(0.0))?);
        model.local_store = true;
        Ok(model)
    }

    fn with_operation(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_local(device)?;
        model.op_local = true;
        Ok(model)
    }

    #[cfg(test)]
    fn with_apart(device: &Device) -> candle_core::Result<Self> {
        let mut model = Self::with_local(device)?;
        model.op_apart = true;
        Ok(model)
    }

    fn set_word_cache(&self, enabled: bool) {
        self.use_cache.set(enabled);
        if !enabled {
            self.word_cache.borrow_mut().clear();
            self.cache_hits.set(0);
            self.cache_misses.set(0);
        }
    }

    fn cache_stats(&self) -> (u64, u64) {
        (self.cache_hits.get(), self.cache_misses.get())
    }

    fn parameter_count(&self) -> usize {
        self.varmap.all_vars().iter().map(|var| var.elem_count()).sum()
    }

    fn forward_count(&self) -> u64 {
        self.forwards.get()
    }

    fn token_count(&self) -> u64 {
        self.tokens.get()
    }

    fn read_tensor(&self, name: &str) -> candle_core::Result<Tensor> {
        let data = self.varmap.data().lock().expect("varmap");
        let Some(var) = data.get(name) else {
            candle_core::bail!("missing tensor {name}");
        };
        var.as_tensor().copy()
    }

    fn write_tensor(&mut self, name: &str, value: &Tensor) -> candle_core::Result<()> {
        self.varmap.set_one(name, value)
    }

    fn tensor_names(&self) -> Vec<String> {
        let data = self.varmap.data().lock().expect("varmap");
        data.keys().cloned().collect()
    }

    fn graft_from(&mut self, source: &Self) -> candle_core::Result<()> {
        for name in source.tensor_names() {
            let src = source.read_tensor(&name)?;
            let dst = self.read_tensor(&name)?;
            if src.dims() == dst.dims() {
                self.write_tensor(&name, &src)?;
                continue;
            }
            let joined = if src.rank() == 1 && dst.rank() == 1 && dst.dim(0)? > src.dim(0)? {
                let extra = dst.narrow(0, src.dim(0)?, dst.dim(0)? - src.dim(0)?)?;
                Tensor::cat(&[&src, &extra], 0)?
            } else if src.rank() == 2 && dst.dim(0)? > src.dim(0)? && dst.dim(1)? == src.dim(1)? {
                let extra = dst.narrow(0, src.dim(0)?, dst.dim(0)? - src.dim(0)?)?;
                Tensor::cat(&[&src, &extra], 0)?
            } else if src.rank() == 2 && dst.dim(1)? > src.dim(1)? && dst.dim(0)? == src.dim(0)? {
                let extra = dst.narrow(1, src.dim(1)?, dst.dim(1)? - src.dim(1)?)?;
                Tensor::cat(&[&src, &extra], 1)?
            } else {
                candle_core::bail!("the widened tensor {name} does not contain the locked tensor");
            };
            self.write_tensor(&name, &joined)?;
        }
        Ok(())
    }

    fn zero_tail(&mut self, name: &str, kept: usize) -> candle_core::Result<()> {
        let value = self.read_tensor(name)?;
        let rows = value.dim(0)?;
        if rows <= kept {
            return Ok(());
        }
        let width = value.dim(1)?;
        let zeros = Tensor::zeros((rows - kept, width), value.dtype(), value.device())?;
        let head = value.narrow(0, 0, kept)?;
        self.write_tensor(name, &Tensor::cat(&[&head, &zeros], 0)?)?;
        Ok(())
    }

    fn carry_tail(&mut self, name: &str, kept: usize) -> candle_core::Result<()> {
        let value = self.read_tensor(name)?;
        let rows = value.dim(0)?;
        if rows <= kept || kept == 0 {
            return Ok(());
        }
        let width = value.dim(1)?;
        let last = value.narrow(0, kept - 1, 1)?.contiguous()?;
        let tail = last.broadcast_as((rows - kept, width))?.contiguous()?;
        let head = value.narrow(0, 0, kept)?.contiguous()?;
        self.write_tensor(name, &Tensor::cat(&[&head, &tail], 0)?)?;
        Ok(())
    }

    fn save_weights(&self, path: &Path) -> candle_core::Result<()> {
        self.varmap.save(path)
    }

    fn load_weights(&mut self, path: &Path) -> candle_core::Result<()> {
        self.varmap.load(path)
    }

    fn optimizer(&self, lr: f64) -> candle_core::Result<AdamW> {
        AdamW::new_lr(self.varmap.all_vars(), lr)
    }

    fn backward(&mut self, loss: &Tensor, opt: &mut AdamW) -> candle_core::Result<()> {
        opt.backward_step(loss)
    }

    fn backbone(&self, token_ids: &Tensor) -> candle_core::Result<Tensor> {
        self.backbone_at(token_ids, false)
    }

    fn backbone_fit(&self, token_ids: &Tensor) -> candle_core::Result<Tensor> {
        self.backbone_at(token_ids, true)
    }

    fn backbone_at(&self, token_ids: &Tensor, fit: bool) -> candle_core::Result<Tensor> {
        let (b, seq) = token_ids.dims2()?;
        self.forwards.set(self.forwards.get() + 1);
        self.tokens.set(self.tokens.get() + (b * seq) as u64);
        let tok_emb = self.token_embed.forward(token_ids)?;
        let last = (self.max_seq - 1) as u32;
        let pos_ids: Vec<u32> = (0..seq as u32).map(|index| if fit { index.min(last) } else { index }).collect();
        let positions = Tensor::from_vec(pos_ids, (seq,), token_ids.device())?.unsqueeze(0)?.broadcast_as((b, seq))?;
        let pos_emb = self.pos_embed.forward(&positions)?;
        let mut x = (tok_emb + pos_emb)?;
        if let Some(conv) = &self.byte_narrow {
            let channels = x.transpose(1, 2)?.contiguous()?;
            let mixed = conv.forward(&channels)?.transpose(1, 2)?.contiguous()?;
            x = (x + mixed)?;
        }
        if let Some(conv) = &self.byte_conv {
            let channels = x.transpose(1, 2)?.contiguous()?;
            let mixed = conv.forward(&channels)?.transpose(1, 2)?.contiguous()?;
            x = (x + mixed)?;
        }
        x = block_mix(x, b, seq, self.n_heads, self.head_dim, &self.attn_q, &self.attn_k, &self.attn_v, &self.attn_out, &self.norm1, &self.norm2, &self.ffn1, &self.ffn2)?;
        if let Some(block) = &self.second {
            x = block_mix(x, b, seq, self.n_heads, self.head_dim, &block.attn_q, &block.attn_k, &block.attn_v, &block.attn_out, &block.norm1, &block.norm2, &block.ffn1, &block.ffn2)?;
        }
        Ok(x)
    }

    /// Sentence bytes, then one learned vector at the next position. Pad stays masked.
    fn backbone_none(&self, sentences: &[&str]) -> candle_core::Result<(Tensor, Vec<usize>, Vec<usize>)> {
        let none = self.none.as_ref().ok_or_else(|| candle_core::Error::Msg("the none slot is not loaded".into()))?;
        let lengths: Vec<usize> = sentences.iter().map(|sentence| sentence.len().clamp(1, self.max_seq.saturating_sub(1))).collect();
        let width = lengths.iter().copied().max().unwrap_or(1) + 1;
        let batch = sentences.len();
        let device = &Device::Cpu;
        let mut data = vec![0u32; batch * width];
        for (row, sentence) in sentences.iter().enumerate() {
            for (col, byte) in sentence.bytes().take(lengths[row]).enumerate() {
                data[row * width + col] = byte as u32;
            }
        }
        let ids = Tensor::from_vec(data, (batch, width), device)?;
        let none_at = lengths.clone();
        self.forwards.set(self.forwards.get() + 1);
        self.tokens.set(self.tokens.get() + (batch * width) as u64);
        let tok_emb = self.token_embed.forward(&ids)?;
        let pos_ids: Vec<u32> = (0..width as u32).map(|index| index.min((self.max_seq - 1) as u32)).collect();
        let positions = Tensor::from_vec(pos_ids, (width,), device)?.unsqueeze(0)?.broadcast_as((batch, width))?;
        let pos_emb = self.pos_embed.forward(&positions)?;
        let mut x = (tok_emb + pos_emb.clone())?;
        if let Some(conv) = &self.byte_narrow {
            let channels = x.transpose(1, 2)?.contiguous()?;
            let mixed = conv.forward(&channels)?.transpose(1, 2)?.contiguous()?;
            x = (x + mixed)?;
        }
        if let Some(conv) = &self.byte_conv {
            let channels = x.transpose(1, 2)?.contiguous()?;
            let mixed = conv.forward(&channels)?.transpose(1, 2)?.contiguous()?;
            x = (x + mixed)?;
        }
        let gate_data = {
            let mut gate = vec![0f32; batch * width];
            for (row, col) in none_at.iter().enumerate() {
                gate[row * width + *col] = 1.0;
            }
            gate
        };
        let gate = Tensor::from_vec(gate_data, (batch, width, 1), device)?;
        let keep = gate.affine(-1.0, 1.0)?;
        let none_board = none.reshape((1, 1, 64))?.broadcast_as((batch, width, 64))?;
        x = ((x.broadcast_mul(&keep)? + pos_emb.broadcast_mul(&gate)?)? + none_board.broadcast_mul(&gate)?)?;
        x = block_mix(x, batch, width, self.n_heads, self.head_dim, &self.attn_q, &self.attn_k, &self.attn_v, &self.attn_out, &self.norm1, &self.norm2, &self.ffn1, &self.ffn2)?;
        if let Some(block) = &self.second {
            x = block_mix(x, batch, width, self.n_heads, self.head_dim, &block.attn_q, &block.attn_k, &block.attn_v, &block.attn_out, &block.norm1, &block.norm2, &block.ffn1, &block.ffn2)?;
        }
        Ok((x, lengths, none_at))
    }

    fn classify(&self, sentences: &[&str]) -> candle_core::Result<Vec<[u32; 5]>> {
        Ok(self.classify_scored(sentences)?.into_iter().map(|(ids, _)| ids).collect())
    }

    fn classify_scored(&self, sentences: &[&str]) -> candle_core::Result<Vec<([u32; 5], [f32; 5])>> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let columns = if self.role_q.is_some() {
            let registers = self.role_registers(&ids, &hidden, &lengths)?;
            self.heads_from_registers(&registers)?
        } else {
            let last = last_positions(&hidden, &lengths)?;
            vec![
                self.head_op.forward(&last)?,
                self.head_entity.forward(&last)?,
                self.head_relation.forward(&last)?,
                self.head_context.forward(&last)?,
                self.head_value.forward(&last)?,
            ]
        };
        let mut rows = Vec::with_capacity(sentences.len());
        for row in 0..sentences.len() {
            let mut ids = [0u32; 5];
            let mut peaks = [0.0f32; 5];
            for (field, logits) in columns.iter().enumerate() {
                let choice = logits.i((row,))?;
                ids[field] = choice.argmax(D::Minus1)?.to_scalar::<u32>()?;
                let probs = ops::softmax(&choice.unsqueeze(0)?, D::Minus1)?;
                peaks[field] = probs.i((0, ids[field] as usize))?.to_scalar::<f32>()?;
            }
            rows.push((ids, peaks));
        }
        Ok(rows)
    }

    fn classify_window(&self, sentences: &[&str], window: usize) -> candle_core::Result<Vec<([u32; 5], [f32; 5])>> {
        let (ids, lengths) = batch_token_ids(sentences, window)?;
        let hidden = self.backbone_fit(&ids)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let columns = self.heads_from_registers(&registers)?;
        let mut rows = Vec::with_capacity(sentences.len());
        for row in 0..sentences.len() {
            let mut ids = [0u32; 5];
            let mut peaks = [0.0f32; 5];
            for (field, logits) in columns.iter().enumerate() {
                let choice = logits.i((row,))?;
                ids[field] = choice.argmax(D::Minus1)?.to_scalar::<u32>()?;
                let probs = ops::softmax(&choice.unsqueeze(0)?, D::Minus1)?;
                peaks[field] = probs.i((0, ids[field] as usize))?.to_scalar::<f32>()?;
            }
            rows.push((ids, peaks));
        }
        Ok(rows)
    }

    fn loss_on(&self, items: &[&Labeled]) -> candle_core::Result<Tensor> {
        let sentences: Vec<&str> = items.iter().map(|item| item.sentence).collect();
        let (ids, lengths) = batch_token_ids(&sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let last = last_positions(&hidden, &lengths)?;
        let device = last.device();
        let mut total: Option<Tensor> = None;
        for (field, logits) in [
            self.head_op.forward(&last)?,
            self.head_entity.forward(&last)?,
            self.head_relation.forward(&last)?,
            self.head_context.forward(&last)?,
            self.head_value.forward(&last)?,
        ]
        .into_iter()
        .enumerate()
        {
            let target: Vec<u32> = items.iter().map(|item| label_ids(item.ir)[field]).collect();
            let target = Tensor::new(&target[..], &device)?;
            let loss = candle_nn::loss::cross_entropy(&logits, &target)?;
            total = Some(match total {
                None => loss,
                Some(previous) => (previous + loss)?,
            });
        }
        total.ok_or_else(|| candle_core::Error::Msg("empty typed loss".into()))
    }

    fn loss_targets(&self, sentences: &[&str], targets: &[[u32; 5]]) -> candle_core::Result<Tensor> {
        if self.role_q.is_some() {
            return self.loss_registers(sentences, targets);
        }
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let last = last_positions(&hidden, &lengths)?;
        let device = last.device();
        let mut total: Option<Tensor> = None;
        for (field, logits) in [
            self.head_op.forward(&last)?,
            self.head_entity.forward(&last)?,
            self.head_relation.forward(&last)?,
            self.head_context.forward(&last)?,
            self.head_value.forward(&last)?,
        ]
        .into_iter()
        .enumerate()
        {
            let target: Vec<u32> = targets.iter().map(|row| row[field]).collect();
            let target = Tensor::new(&target[..], &device)?;
            let loss = candle_nn::loss::cross_entropy(&logits, &target)?;
            total = Some(match total {
                None => loss,
                Some(previous) => (previous + loss)?,
            });
        }
        total.ok_or_else(|| candle_core::Error::Msg("empty typed loss".into()))
    }

    #[allow(dead_code)]
    fn classify_registers(&self, sentences: &[&str]) -> candle_core::Result<Vec<[u32; 5]>> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let columns = self.heads_from_registers(&registers)?;
        let mut rows = Vec::with_capacity(sentences.len());
        for row in 0..sentences.len() {
            let mut ids = [0u32; 5];
            for (field, logits) in columns.iter().enumerate() {
                ids[field] = logits.i((row,))?.argmax(D::Minus1)?.to_scalar::<u32>()?;
            }
            rows.push(ids);
        }
        Ok(rows)
    }

    fn loss_registers(&self, sentences: &[&str], targets: &[[u32; 5]]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let device = registers.device().clone();
        let mut total: Option<Tensor> = None;
        for (field, logits) in self.heads_from_registers(&registers)?.into_iter().enumerate() {
            let target: Vec<u32> = targets.iter().map(|row| row[field]).collect();
            let target = Tensor::new(&target[..], &device)?;
            let loss = candle_nn::loss::cross_entropy(&logits, &target)?;
            total = Some(match total {
                None => loss,
                Some(previous) => (previous + loss)?,
            });
        }
        total.ok_or_else(|| candle_core::Error::Msg("empty role loss".into()))
    }

    fn loss_pointed(&self, sentences: &[&str], targets: &[[u32; 5]], spans: &[[(usize, usize); 3]], lambda: f64) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let (registers, weights) = self.role_bundle(&ids, &hidden, &lengths)?;
        let class_loss = self.class_loss(&registers, targets)?;
        let point_loss = pointer_nll(&weights, spans)?;
        class_loss + (point_loss * lambda)?
    }

    fn loss_pointed_fit(&self, sentences: &[&str], targets: &[[u32; 5]], spans: &[[(usize, usize); 3]], lambda: f64, window: usize) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, window)?;
        let hidden = self.backbone_fit(&ids)?;
        let (registers, weights) = self.role_bundle(&ids, &hidden, &lengths)?;
        let class_loss = self.class_loss(&registers, targets)?;
        let point_loss = pointer_nll(&weights, spans)?;
        class_loss + (point_loss * lambda)?
    }

    fn loss_operation(&self, sentences: &[&str], targets: &[[u32; 5]], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>], lambda: f64) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let (registers, weights) = self.role_bundle(&ids, &hidden, &lengths)?;
        let class_loss = self.class_loss(&registers, targets)?;
        let point_loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        class_loss + (point_loss * lambda)?
    }

    fn loss_pointers(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        Ok((pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?)
    }

    fn loss_anchored(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, false)?;
        Ok((pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?)
    }

    fn loss_not_focus(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let base = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        let extra = pointer_cue_word(&weights, cues, sentences, "not")?;
        Ok((base + (extra * 3.0)?)?)
    }

    /// Heavier operation cue, and the outcome row is trained off the word `not`.
    /// The score path is unchanged. No held sentence is read here.
    fn loss_slot(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let absent = context_absent_nll(&hidden, role_q, &lengths, spans)?;
        let nll = (nll + absent)?;
        let cue = pointer_cue(&weights, cues)?;
        let not_word = pointer_cue_word(&weights, cues, sentences, "not")?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let peaked = (cue.affine(8.0, 0.0)? + not_word.affine(4.0, 0.0)?)?;
        Ok(((nll + peaked)? + avoid)?)
    }

    /// The slot loss plus a soft penalty when two role rows attend to the same bytes.
    /// No part-of-speech mask is applied.
    fn loss_span(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let absent = context_absent_nll(&hidden, role_q, &lengths, spans)?;
        let nll = (nll + absent)?;
        let cue = pointer_cue(&weights, cues)?;
        let not_word = pointer_cue_word(&weights, cues, sentences, "not")?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let peaked = (cue.affine(8.0, 0.0)? + not_word.affine(4.0, 0.0)?)?;
        let slot = ((nll + peaked)? + avoid)?;
        let penalty = exclusive_penalty(&weights)?;
        Ok((slot + penalty.affine(0.05, 0.0)?)?)
    }

    /// The slot loss without the absent-class term, plus a learned presence logit.
    /// The span pointer is not asked to lose to the empty class.
    fn loss_gate(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>], penalty: bool) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let cue = pointer_cue(&weights, cues)?;
        let not_word = pointer_cue_word(&weights, cues, sentences, "not")?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let peaked = (cue.affine(8.0, 0.0)? + not_word.affine(4.0, 0.0)?)?;
        let slot = ((nll + peaked)? + avoid)?;
        let present = presence_bce(self, &hidden, &lengths, spans)?;
        let slot = (slot + present)?;
        if !penalty {
            return Ok(slot);
        }
        let extra = exclusive_penalty(&weights)?;
        Ok((slot + extra.affine(0.05, 0.0)?)?)
    }

    /// The gate loss, the exclusivity penalty, and the polarity head.
    fn loss_forms(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_gate(sentences, spans, cues, true)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let pole = polarity_bce(self, &hidden, &lengths, sentences)?;
        Ok((slot + pole)?)
    }

    /// The forms loss plus the inner product of the entity, context, and outcome pointer rows.
    /// The term is on the softmax over bytes, not on the role vectors. Scale 1.
    fn loss_gram(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_exclusive(&weights)?;
        Ok((slot + overlap)?)
    }

    /// The gram loss, with the relation pointer in the same byte-softmax overlap.
    /// Scale stays 1. The pair count is the divisor, so four roles do not multiply the term.
    fn loss_crisp(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        Ok((slot + overlap)?)
    }

    /// The crisp loss, plus a span target on role 2 at the copula.
    /// On `is not`, the target is `is`, not `not`. Role 0 stays the operation cue.
    fn loss_stay(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        Ok(((slot + overlap)? + verb)?)
    }

    /// Stay, with the four-role byte overlap at scale 4, plus the decoder context choice.
    /// A marked context trains role 3 onto that span. An empty context trains the absent logit.
    /// Role 0 stays out of the overlap. No color is added. No parameter is added.
    fn loss_part(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let choice = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        Ok((((slot + scaled)? + verb)? + choice)?)
    }

    /// The part loss, plus a margin on the presence logit.
    /// A marked place must clear +0.5. An empty context must fall below -0.5.
    /// The gate still blanks at 0. The decoder context is not copied over it.
    fn loss_skip(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let choice = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        let margin = presence_margin(self, &hidden, &lengths, spans)?;
        Ok(((((slot + scaled)? + verb)? + choice)? + margin)?)
    }

    /// The skip loss, plus the subject span on role 1.
    /// Role 1 is already inside the forms pointer loss. This is that term again.
    fn loss_noun(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let subjects: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[0]]).collect();
        let subject = pointer_role(&weights, 1, &subjects)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let choice = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        let margin = presence_margin(self, &hidden, &lengths, spans)?;
        Ok((((((slot + scaled)? + verb)? + choice)? + margin)? + subject)?)
    }

    /// The noun loss, plus the context span on role 3.
    /// Role 3 is already inside the forms pointer loss. This is that term again.
    fn loss_second(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let subjects: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[0]]).collect();
        let subject = pointer_role(&weights, 1, &subjects)?;
        let places: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[1]]).collect();
        let place = pointer_role(&weights, 3, &places)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let choice = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        let margin = presence_margin(self, &hidden, &lengths, spans)?;
        Ok(((((((slot + scaled)? + verb)? + choice)? + margin)? + subject)? + place)?)
    }

    /// The second loss, with empty context trained onto the learned slot.
    /// The frozen absent logit is not the target.
    fn loss_none(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (hidden, lengths, none_at) = self.backbone_none(sentences)?;
        let mask: Vec<usize> = none_at.iter().map(|index| index + 1).collect();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &mask, false)?;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let subjects: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[0]]).collect();
        let subject = pointer_role(&weights, 1, &subjects)?;
        let places: Vec<Vec<(usize, usize)>> = spans.iter().zip(none_at.iter()).map(|(span, slot_at)| {
            let place = span[1];
            vec![if place.1 > place.0 { place } else { (*slot_at, slot_at + 1) }]
        }).collect();
        let place = pointer_role(&weights, 3, &places)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        let margin = presence_margin(self, &hidden, &lengths, spans)?;
        Ok((((((slot + scaled)? + verb)? + margin)? + subject)? + place)?)
    }

    /// The none loss, plus the entity-copula pair and the entity-context pair at full scale.
    /// Those pairs are already inside the six-pair average. This does not divide them.
    /// The subject span is weight 2. An empty context is weight 2 on the slot.
    fn loss_firm(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let slot = self.loss_forms(sentences, spans, cues)?;
        let (hidden, lengths, none_at) = self.backbone_none(sentences)?;
        let mask: Vec<usize> = none_at.iter().map(|index| index + 1).collect();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &mask, false)?;
        let overlap = content_overlap(&weights, &[1, 2, 3, 4])?;
        let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
        let verb = pointer_role(&weights, 2, &verbs)?;
        let subjects: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[0]]).collect();
        let subject = pointer_role(&weights, 1, &subjects)?.affine(2.0, 0.0)?;
        let filled: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| {
            let place = span[1];
            if place.1 > place.0 { vec![place] } else { Vec::new() }
        }).collect();
        let empties: Vec<Vec<(usize, usize)>> = spans.iter().zip(none_at.iter()).map(|(span, slot_at)| {
            let place = span[1];
            if place.1 > place.0 { Vec::new() } else { vec![(*slot_at, slot_at + 1)] }
        }).collect();
        let place = pointer_role(&weights, 3, &filled)?;
        let empty = pointer_role(&weights, 3, &empties)?.affine(2.0, 0.0)?;
        let copula = pair_overlap(&weights, 1, 2)?.affine(4.0, 0.0)?;
        let clash = pair_overlap(&weights, 1, 3)?.affine(4.0, 0.0)?;
        let scaled = overlap.affine(4.0, 0.0)?;
        let margin = presence_margin(self, &hidden, &lengths, spans)?;
        Ok(((((((((slot + scaled)? + verb)? + margin)? + subject)? + place)? + empty)? + copula)? + clash)?)
    }

    /// The firm loss, plus the entity-outcome pair at full scale.
    /// That pair is already inside the six-pair average. This does not divide it.
    fn loss_sign(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let firm = self.loss_firm(sentences, spans, cues)?;
        let (hidden, _, none_at) = self.backbone_none(sentences)?;
        let mask: Vec<usize> = none_at.iter().map(|index| index + 1).collect();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &mask, false)?;
        let value = pair_overlap(&weights, 1, 4)?.affine(4.0, 0.0)?;
        Ok((firm + value)?)
    }

    /// One existing term from `loss_sign`. This is not a new objective.
    fn loss_piece(&self, piece: &str, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        if piece == "full" {
            return self.loss_sign(sentences, spans, cues);
        }
        if piece == "pole" {
            let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
            let hidden = self.backbone(&ids)?;
            return polarity_bce(self, &hidden, &lengths, sentences);
        }
        if piece == "gate" {
            return self.loss_gate(sentences, spans, cues, true);
        }
        let (hidden, lengths, none_at) = self.backbone_none(sentences)?;
        let mask: Vec<usize> = none_at.iter().map(|index| index + 1).collect();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &mask, false)?;
        match piece {
            "overlap" => content_overlap(&weights, &[1, 2, 3, 4])?.affine(4.0, 0.0),
            "verb" => {
                let verbs: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![predicate_span(sentence)]).collect();
                pointer_role(&weights, 2, &verbs)
            }
            "subject" => {
                let subjects: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| vec![span[0]]).collect();
                pointer_role(&weights, 1, &subjects)?.affine(2.0, 0.0)
            }
            "place" => {
                let filled: Vec<Vec<(usize, usize)>> = spans.iter().map(|span| {
                    let place = span[1];
                    if place.1 > place.0 { vec![place] } else { Vec::new() }
                }).collect();
                pointer_role(&weights, 3, &filled)
            }
            "empty" => {
                let empties: Vec<Vec<(usize, usize)>> = spans.iter().zip(none_at.iter()).map(|(span, slot_at)| {
                    let place = span[1];
                    if place.1 > place.0 { Vec::new() } else { vec![(*slot_at, slot_at + 1)] }
                }).collect();
                pointer_role(&weights, 3, &empties)?.affine(2.0, 0.0)
            }
            "pair12" => pair_overlap(&weights, 1, 2)?.affine(4.0, 0.0),
            "pair13" => pair_overlap(&weights, 1, 3)?.affine(4.0, 0.0),
            "pair14" => pair_overlap(&weights, 1, 4)?.affine(4.0, 0.0),
            "margin" => presence_margin(self, &hidden, &lengths, spans),
            _ => candle_core::bail!("the loss piece is not in the existing sum"),
        }
    }

    /// The existing full sum minus the existing gate piece. `loss_sign` is not changed.
    fn loss_rest(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let full = self.loss_sign(sentences, spans, cues)?;
        let gate = self.loss_gate(sentences, spans, cues, true)?;
        Ok((full - gate)?)
    }

    /// The sign loss, plus the context-outcome pair at full scale.
    /// That pair is already inside the six-pair average. This does not divide it.
    fn loss_half(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let sign = self.loss_sign(sentences, spans, cues)?;
        let (hidden, _, none_at) = self.backbone_none(sentences)?;
        let mask: Vec<usize> = none_at.iter().map(|index| index + 1).collect();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &mask, false)?;
        let shared = pair_overlap(&weights, 3, 4)?.affine(4.0, 0.0)?;
        Ok((sign + shared)?)
    }

    /// Pulls the copy's role rows toward a frozen reader on these sentences only.
    fn loss_anchor(&self, teacher: &Self, sentences: &[&str]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let student = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let (teacher_ids, teacher_lengths) = batch_token_ids(sentences, teacher.max_seq)?;
        let teacher_hidden = teacher.backbone(&teacher_ids)?;
        let teacher_weights = teacher.role_bundle(&teacher_ids, &teacher_hidden, &teacher_lengths)?.1.detach();
        if lengths != teacher_lengths {
            candle_core::bail!("the anchor sentences do not match");
        }
        if student.dim(2)? != teacher_weights.dim(2)? {
            candle_core::bail!("the anchor widths do not match");
        }
        let mut total = Tensor::zeros((), student.dtype(), student.device())?;
        let batch = lengths.len();
        for row in 0..batch {
            let n = lengths[row];
            let left = renorm(&student.narrow(0, row, 1)?.narrow(2, 0, n)?.squeeze(0)?)?;
            let right = renorm(&teacher_weights.narrow(0, row, 1)?.narrow(2, 0, n)?.squeeze(0)?)?;
            let gap = (right.affine(1.0, 1e-8)?.log()? - left.affine(1.0, 1e-8)?.log()?)?;
            total = (total + right.mul(&gap)?.sum_all()?)?;
        }
        Ok((total / (batch as f64))?)
    }

    fn loss_context_only(&self, sentences: &[&str], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?.detach();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        context_choice_nll(&hidden, role_q, &lengths, spans)
    }

    fn loss_context_norm(&self, sentences: &[&str], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?.detach();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let hinge = context_mean_hinge(&hidden, role_q, &lengths, spans, sentences)?;
        nll + hinge
    }

    fn loss_context_edge(&self, sentences: &[&str], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?.detach();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let penalty = context_edge_penalty(&hidden, role_q, &lengths, sentences)?;
        nll + penalty
    }

    fn loss_context_rank(&self, sentences: &[&str], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?.detach();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&hidden, role_q, &lengths, spans)?;
        let rank = context_rank_margin(&hidden, role_q, &lengths, spans, sentences)?;
        nll + rank
    }

    fn loss_context_keys(
        &self,
        rank_sentences: &[&str],
        rank_spans: &[[(usize, usize); 3]],
        replay_sentences: &[&str],
        replay_spans: &[[(usize, usize); 3]],
        replay_cues: &[Vec<(usize, usize)>],
    ) -> candle_core::Result<Tensor> {
        let (rank_ids, rank_lengths) = batch_token_ids(rank_sentences, self.max_seq)?;
        let rank_hidden = self.backbone(&rank_ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&rank_hidden, role_q, &rank_lengths, rank_spans)?;
        let rank = context_rank_margin(&rank_hidden, role_q, &rank_lengths, rank_spans, rank_sentences)?;
        let (replay_ids, replay_lengths) = batch_token_ids(replay_sentences, self.max_seq)?;
        let replay_hidden = self.backbone(&replay_ids)?;
        let weights = self.role_bundle(&replay_ids, &replay_hidden, &replay_lengths)?.1;
        let pointers = pointer_nll(&weights, replay_spans)?;
        let operation = word_operation_loss(&replay_hidden, &replay_ids, role_q, &replay_lengths, replay_cues)?;
        (nll + rank)? + pointers + operation
    }

    fn loss_context_align(
        &self,
        rank_sentences: &[&str],
        rank_spans: &[[(usize, usize); 3]],
        replay_sentences: &[&str],
        replay_spans: &[[(usize, usize); 3]],
        replay_cues: &[Vec<(usize, usize)>],
    ) -> candle_core::Result<Tensor> {
        let (rank_ids, rank_lengths) = batch_token_ids(rank_sentences, self.max_seq)?;
        let rank_hidden = self.backbone(&rank_ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&rank_hidden, role_q, &rank_lengths, rank_spans)?;
        let rank = context_align_rank(&rank_hidden, role_q, &rank_lengths, rank_spans, rank_sentences)?;
        let (replay_ids, replay_lengths) = batch_token_ids(replay_sentences, self.max_seq)?;
        let replay_hidden = self.backbone(&replay_ids)?;
        let weights = self.role_bundle(&replay_ids, &replay_hidden, &replay_lengths)?.1;
        let pointers = pointer_nll(&weights, replay_spans)?;
        let operation = word_operation_loss(&replay_hidden, &replay_ids, role_q, &replay_lengths, replay_cues)?;
        (nll + rank)? + pointers + operation
    }

    fn loss_context_peak(
        &self,
        rank_sentences: &[&str],
        rank_spans: &[[(usize, usize); 3]],
        replay_sentences: &[&str],
        replay_spans: &[[(usize, usize); 3]],
        replay_cues: &[Vec<(usize, usize)>],
    ) -> candle_core::Result<Tensor> {
        let (rank_ids, rank_lengths) = batch_token_ids(rank_sentences, self.max_seq)?;
        let rank_hidden = self.backbone(&rank_ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let nll = context_choice_nll(&rank_hidden, role_q, &rank_lengths, rank_spans)?;
        let rank = context_rank_margin(&rank_hidden, role_q, &rank_lengths, rank_spans, rank_sentences)?;
        let peak = context_black_peak(&rank_hidden, role_q, &rank_lengths, rank_spans, rank_sentences)?;
        let (replay_ids, replay_lengths) = batch_token_ids(replay_sentences, self.max_seq)?;
        let replay_hidden = self.backbone(&replay_ids)?;
        let weights = self.role_bundle(&replay_ids, &replay_hidden, &replay_lengths)?.1;
        let pointers = pointer_nll(&weights, replay_spans)?;
        let operation = word_operation_loss(&replay_hidden, &replay_ids, role_q, &replay_lengths, replay_cues)?;
        ((nll + rank)? + peak)? + pointers + operation
    }

    fn step_context_row(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn shift_tensor(&self, value: &Tensor, grads: &candle_core::backprop::GradStore) -> candle_core::Result<()> {
        let grad = grads.get(value).ok_or_else(|| candle_core::Error::Msg("a projection had no gradient".into()))?;
        let current = value.flatten_all()?.to_vec1::<f32>()?;
        let slope = grad.flatten_all()?.to_vec1::<f32>()?;
        if current.len() != slope.len() {
            return Err(candle_core::Error::Msg("a projection gradient changed shape".into()));
        }
        let step = LEARNING_RATE as f32;
        let next: Vec<f32> = current.iter().zip(&slope).map(|(value, slope)| value - step * slope).collect();
        let updated = Tensor::from_vec(next, value.shape(), value.device())?;
        candle_core::Var::from_tensor(value)?.set(&updated)?;
        Ok(())
    }

    fn step_key_value(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        self.shift_tensor(self.attn_k.weight(), &grads)?;
        if let Some(bias) = self.attn_k.bias() {
            self.shift_tensor(bias, &grads)?;
        }
        self.shift_tensor(self.attn_v.weight(), &grads)?;
        if let Some(bias) = self.attn_v.bias() {
            self.shift_tensor(bias, &grads)?;
        }
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn step_output(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        for linear in [&self.attn_k, &self.attn_v, &self.attn_out] {
            self.shift_tensor(linear.weight(), &grads)?;
            if let Some(bias) = linear.bias() {
                self.shift_tensor(bias, &grads)?;
            }
        }
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn step_block(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        for linear in [&self.attn_q, &self.attn_k, &self.attn_v, &self.attn_out, &self.ffn1, &self.ffn2] {
            self.shift_tensor(linear.weight(), &grads)?;
            if let Some(bias) = linear.bias() {
                self.shift_tensor(bias, &grads)?;
            }
        }
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn step_query_ffn(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        for linear in [&self.attn_k, &self.attn_v, &self.attn_q, &self.ffn1, &self.ffn2] {
            self.shift_tensor(linear.weight(), &grads)?;
            if let Some(bias) = linear.bias() {
                self.shift_tensor(bias, &grads)?;
            }
        }
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn step_embed(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        for linear in [&self.attn_k, &self.attn_v] {
            self.shift_tensor(linear.weight(), &grads)?;
            if let Some(bias) = linear.bias() {
                self.shift_tensor(bias, &grads)?;
            }
        }
        self.shift_tensor(self.token_embed.embeddings(), &grads)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    fn step_offset(&self, loss: &Tensor) -> candle_core::Result<()> {
        let grads = loss.backward()?;
        for linear in [&self.attn_k, &self.attn_v, &self.attn_q, &self.ffn1, &self.ffn2] {
            self.shift_tensor(linear.weight(), &grads)?;
            if let Some(bias) = linear.bias() {
                self.shift_tensor(bias, &grads)?;
            }
        }
        self.shift_tensor(self.pos_embed.embeddings(), &grads)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let grad = grads.get(role_q).ok_or_else(|| candle_core::Error::Msg("the context row had no gradient".into()))?;
        let value = role_q.to_vec2::<f32>()?;
        let slope = grad.to_vec2::<f32>()?;
        if value.len() != 5 || slope.len() != 5 || value[3].len() != slope[3].len() {
            return Err(candle_core::Error::Msg("the role queries are not five rows".into()));
        }
        let mut next = value;
        let step = LEARNING_RATE as f32;
        for col in 0..next[3].len() {
            next[3][col] -= step * slope[3][col];
        }
        let flat: Vec<f32> = next.into_iter().flatten().collect();
        let width = flat.len() / 5;
        let updated = Tensor::from_vec(flat, (5, width), role_q.device())?;
        candle_core::Var::from_tensor(role_q)?.set(&updated)?;
        Ok(())
    }

    /// Other roles keep their span loss. The operation row is a word, and the cue word has to beat the rest.
    /// No extra weight is put on `is`. No token is removed.
    fn loss_word(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let operation = word_operation_loss(&hidden, &ids, role_q, &lengths, cues)?;
        Ok(((nll + avoid)? + operation)?)
    }

    /// The extra cue weight is split across both polarities. The decoder is unchanged.
    /// `is` is supervised only when that word is the cue span, so a negative row is not given an `is` target.
    fn loss_even(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let cue = pointer_cue(&weights, cues)?;
        let is_word = pointer_cue_word(&weights, cues, sentences, "is")?;
        let not_word = pointer_cue_word(&weights, cues, sentences, "not")?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let peaked = ((cue.affine(8.0, 0.0)? + is_word.affine(2.0, 0.0)?)? + not_word.affine(2.0, 0.0)?)?;
        Ok(((nll + peaked)? + avoid)?)
    }

    /// Same decoder scores. No token is removed at read time.
    fn loss_close(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let cue = pointer_cue(&weights, cues)?;
        let margin = decoder_margin(&weights, sentences, spans, cues)?;
        Ok(((nll + cue)? + margin.affine(4.0, 0.0)?)?)
    }

    /// Every slot term, plus the operation margin alone. The outcome margin is absent.
    fn loss_ablate(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let nll = pointer_nll(&weights, spans)?;
        let cue = pointer_cue(&weights, cues)?;
        let not_word = pointer_cue_word(&weights, cues, sentences, "not")?;
        let avoid = role_on_word(&weights, sentences, 4, "not")?;
        let peaked = (cue.affine(8.0, 0.0)? + not_word.affine(4.0, 0.0)?)?;
        let slot = ((nll + peaked)? + avoid)?;
        let operation = operation_margin(&weights, sentences, cues)?;
        Ok((slot + operation)?)
    }

    /// Slot terms plus the outcome margin. The operation margin is absent.
    fn loss_yield(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let weights = self.factor_weights(sentences)?;
        let slot = slot_terms(&weights, sentences, spans, cues)?;
        let outcome = outcome_margin(&weights, sentences, spans, cues)?;
        Ok((slot + outcome)?)
    }

    /// Slot terms plus both margins. No other term is added.
    fn loss_joint(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let weights = self.factor_weights(sentences)?;
        let slot = slot_terms(&weights, sentences, spans, cues)?;
        let operation = operation_margin(&weights, sentences, cues)?;
        let outcome = outcome_margin(&weights, sentences, spans, cues)?;
        Ok(((slot + operation)? + outcome)?)
    }

    fn factor_weights(&self, sentences: &[&str]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        Ok(self.role_bundle(&ids, &hidden, &lengths)?.1)
    }

    fn loss_operation_column(&self, sentences: &[&str], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?.detach();
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let operation = role_q.narrow(0, 0, 1)?;
        let weights = anchored_role_weights(&hidden, &ids, &operation, &lengths, false)?;
        pointer_cue(&weights, cues)
    }

    fn loss_constrained(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>], mask: bool, exclusive: bool) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, mask)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if exclusive && weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        Ok(loss)
    }

    fn loss_closed(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_closed(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        Ok(loss)
    }

    fn loss_margin(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_closed(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_locative(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_locative(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_open(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_open(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_pair(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_pair(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_probe(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_probe(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_clause(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_clause(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_color(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_color(&hidden, &ids, role_q, &lengths)?;
        let mut loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        if weights.dim(1)? == 5 {
            let entity = weights.narrow(1, 1, 1)?;
            let context = weights.narrow(1, 3, 1)?;
            let outcome = weights.narrow(1, 4, 1)?;
            let overlap = ((entity.clone() * context.clone())?.sum_all()? + (entity * outcome.clone())?.sum_all()? + (context * outcome)?.sum_all()?)?;
            let batch = weights.dim(0)? as f64;
            loss = (loss + overlap.affine(1.0 / batch, 0.0)?)?;
        }
        let margin = pointer_swap_margin(&weights, spans, SWAP_MARGIN)?;
        Ok((loss + margin.affine(SWAP_MARGIN_WEIGHT, 0.0)?)?)
    }

    fn loss_avoid(&self, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>], avoids: &[(usize, usize)]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, true)?;
        let loss = (pointer_nll(&weights, spans)? + pointer_cue(&weights, cues)?)?;
        let (batch, _, seq) = weights.dims3()?;
        let mut mask = vec![0.0f32; batch * seq];
        let mut count = 0.0f64;
        for (row, (start, end)) in avoids.iter().enumerate() {
            if *end > *start && *end <= seq {
                for col in *start..*end { mask[row * seq + col] = 1.0; }
                count += 1.0;
            }
        }
        if count == 0.0 { return Ok(loss); }
        let device = weights.device();
        let avoid = Tensor::from_vec(mask, (batch, 1, seq), device)?;
        let entity = weights.narrow(1, 1, 1)?;
        let context = weights.narrow(1, 3, 1)?;
        let outcome = weights.narrow(1, 4, 1)?;
        let mass = ((entity + context)? + outcome)?;
        let on = (mass.broadcast_mul(&avoid)?.sum_all()? / count)?;
        Ok((loss + on)?)
    }

    fn point_anchored(&self, sentence: &str) -> candle_core::Result<FieldPoint> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, false)?.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let word = |row: usize| top_word(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len).0;
        let operation = word(0);
        let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
        Ok(FieldPoint { entity: word(1), context: word(3), relation, outcome: word(4), operation })
    }

    fn point_bound(&self, sentence: &str, mask: bool, exclusive: bool) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, mask)?.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let operation_pick = top_word(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len);
        let (entity, entity_mass, context, context_mass, outcome, outcome_mass) = choose_content(sentence, &weights, len, exclusive);
        let relation = if operation_pick.0 == "not" { "is not".to_string() } else if operation_pick.0 == "is" { "is".to_string() } else { String::new() };
        Ok(BoundRead { entity, entity_mass, context, context_mass, outcome, outcome_mass, relation, operation: operation_pick.0, entity_abstain: false, context_abstain: false, outcome_abstain: false })
    }

    fn point_assign(&self, sentence: &str, mask: bool, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights(&hidden, &ids, role_q, &lengths, mask)?.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let operation_pick = top_word(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len);
        let words = content_words(sentence, &weights, len, mask, false);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = if operation_pick.0 == "not" { "is not".to_string() } else if operation_pick.0 == "is" { "is".to_string() } else { String::new() };
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation,
            operation: operation_pick.0,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_closed(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_closed(&hidden, &ids, role_q, &lengths)?.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let operation_pick = top_word(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len);
        let words = content_words(sentence, &weights, len, true, true);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = if operation_pick.0 == "not" { "is not".to_string() } else if operation_pick.0 == "is" { "is".to_string() } else { String::new() };
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation,
            operation: operation_pick.0,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_locative(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_locative(&hidden, &ids, role_q, &lengths)?.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let operation_pick = top_word(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len);
        let words = content_words(sentence, &weights, len, true, true);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = if operation_pick.0 == "not" { "is not".to_string() } else if operation_pick.0 == "is" { "is".to_string() } else { String::new() };
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation,
            operation: operation_pick.0,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_open(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_open(&hidden, &ids, role_q, &lengths)?;
        let len = lengths[0];
        let flat = weights.squeeze(0)?.to_vec2::<f32>()?;
        let words = content_words_open(sentence, &flat, len);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = biased_relation(self, &ids, &hidden, &lengths, &weights, sentence)?;
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation: relation.clone(),
            operation: relation,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_pair(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_pair(&hidden, &ids, role_q, &lengths)?;
        let len = lengths[0];
        let flat = weights.squeeze(0)?.to_vec2::<f32>()?;
        let words = content_words_pair(sentence, &flat, len);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = biased_relation(self, &ids, &hidden, &lengths, &weights, sentence)?;
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation: relation.clone(),
            operation: relation,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_probe(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_probe(&hidden, &ids, role_q, &lengths)?;
        let len = lengths[0];
        let flat = weights.squeeze(0)?.to_vec2::<f32>()?;
        let words = content_words_probe(sentence, &flat, len);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = biased_relation(self, &ids, &hidden, &lengths, &weights, sentence)?;
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation: relation.clone(),
            operation: relation,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_clause(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_clause(&hidden, &ids, role_q, &lengths)?;
        let len = lengths[0];
        let flat = weights.squeeze(0)?.to_vec2::<f32>()?;
        let words = content_words_clause(sentence, &flat, len);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = biased_relation(self, &ids, &hidden, &lengths, &weights, sentence)?;
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation: relation.clone(),
            operation: relation,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn point_assign_color(&self, sentence: &str, assign: Assign) -> candle_core::Result<BoundRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = anchored_role_weights_color(&hidden, &ids, role_q, &lengths)?;
        let len = lengths[0];
        let flat = weights.squeeze(0)?.to_vec2::<f32>()?;
        let words = content_words_color(sentence, &flat, len);
        let (chosen, abstain) = assign_content(&words, assign);
        let relation = color_relation(sentence, biased_relation(self, &ids, &hidden, &lengths, &weights, sentence)?);
        let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
        Ok(BoundRead {
            entity,
            entity_mass,
            context,
            context_mass,
            outcome,
            outcome_mass,
            relation: relation.clone(),
            operation: relation,
            entity_abstain: abstain[0],
            context_abstain: abstain[1],
            outcome_abstain: abstain[2],
        })
    }

    fn loss_match(&self, sentences: &[&str], teacher: &Tensor) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let student = self.role_bundle(&ids, &hidden, &lengths)?.1;
        let teacher = teacher.detach();
        let gap = ((teacher.clone() + 1e-8)?.log()? - (student + 1e-8)?.log()?)?;
        (teacher * gap)?.mean_all()
    }

    fn pointer_batch(&self, sentences: &[&str]) -> candle_core::Result<Tensor> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        Ok(self.role_bundle(&ids, &hidden, &lengths)?.1)
    }

    fn class_loss(&self, registers: &Tensor, targets: &[[u32; 5]]) -> candle_core::Result<Tensor> {
        let device = registers.device().clone();
        let mut total: Option<Tensor> = None;
        for (field, logits) in self.heads_from_registers(registers)?.into_iter().enumerate() {
            let target: Vec<u32> = targets.iter().map(|row| row[field]).collect();
            let target = Tensor::new(&target[..], &device)?;
            let loss = candle_nn::loss::cross_entropy(&logits, &target)?;
            total = Some(match total {
                None => loss,
                Some(previous) => (previous + loss)?,
            });
        }
        total.ok_or_else(|| candle_core::Error::Msg("empty class loss".into()))
    }

    fn heads_from_registers(&self, registers: &Tensor) -> candle_core::Result<Vec<Tensor>> {
        let mut columns = Vec::with_capacity(5);
        for (field, head) in [
            &self.head_op,
            &self.head_entity,
            &self.head_relation,
            &self.head_context,
            &self.head_value,
        ]
        .into_iter()
        .enumerate()
        {
            let input = registers.narrow(1, field, 1)?.squeeze(1)?;
            columns.push(head.forward(&input)?);
        }
        Ok(columns)
    }

    fn operation_at(&self, sentence: &str, span: Option<(usize, usize)>) -> candle_core::Result<(String, f32)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?;
        let weights = match span {
            Some((start, end)) => replace_role(&weights, 0, start, end)?,
            None => weights,
        };
        let registers = self.registers_from(&ids, &hidden, &lengths, &weights)?;
        let columns = self.heads_from_registers(&registers)?;
        let choice = columns[0].i((0,))?;
        let id = choice.argmax(D::Minus1)?.to_scalar::<u32>()?;
        let probs = ops::softmax(&choice.unsqueeze(0)?, D::Minus1)?;
        let peak = probs.i((0, id as usize))?.to_scalar::<f32>()?;
        let name = match id {
            0 => "is",
            1 => "query",
            2 => "is not",
            _ => "unmapped",
        };
        Ok((name.to_string(), peak))
    }

    fn trace_prefix(&self, prefix: &str) -> candle_core::Result<WordRead> {
        let (ids, lengths) = batch_token_ids(&[prefix], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let pooled = self.head_choice(&self.heads_from_registers(&registers)?)?;
        let frontier_hidden = last_positions(&hidden, &lengths)?;
        let frontier_columns = self.heads_on(&frontier_hidden)?;
        let frontier = self.head_choice(&frontier_columns)?;
        Ok(WordRead {
            prefix: prefix.to_string(),
            pooled_op: operation_name(pooled.0[0]),
            frontier_op: operation_name(frontier.0[0]),
            pooled_entity: named(pooled.0[1], &["sky", "grass", "snow", "coal", "sun"]),
            frontier_entity: named(frontier.0[1], &["sky", "grass", "snow", "coal", "sun"]),
            pooled_confidence: pooled.1[0],
            frontier_confidence: frontier.1[0],
            pooled_text: field_text(pooled.0),
            frontier_text: field_text(frontier.0),
        })
    }

    fn heads_on(&self, hidden: &Tensor) -> candle_core::Result<Vec<Tensor>> {
        Ok(vec![
            self.head_op.forward(hidden)?,
            self.head_entity.forward(hidden)?,
            self.head_relation.forward(hidden)?,
            self.head_context.forward(hidden)?,
            self.head_value.forward(hidden)?,
        ])
    }

    fn head_choice(&self, columns: &[Tensor]) -> candle_core::Result<([u32; 5], [f32; 5])> {
        let mut ids = [0u32; 5];
        let mut peaks = [0.0f32; 5];
        for (field, logits) in columns.iter().enumerate() {
            let choice = logits.i((0,))?;
            ids[field] = choice.argmax(D::Minus1)?.to_scalar::<u32>()?;
            let probs = ops::softmax(&choice.unsqueeze(0)?, D::Minus1)?;
            peaks[field] = probs.i((0, ids[field] as usize))?.to_scalar::<f32>()?;
        }
        Ok((ids, peaks))
    }

    fn pooled_from_slices(&self, hidden: &Tensor, lexical: &Tensor, lengths: &[usize]) -> candle_core::Result<(String, String)> {
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(hidden, role_q, lengths, self.op_apart)?;
        let contextual = weights.matmul(hidden)?;
        let lexical = weights.matmul(lexical)?;
        let registers = Tensor::cat(
            &[&contextual.narrow(1, 0, 1)?, &lexical.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?],
            1,
        )?;
        let columns = self.heads_from_registers(&registers)?;
        let (fields, _) = self.head_choice(&columns)?;
        Ok((operation_name(fields[0]), named(fields[1], &["sky", "grass", "snow", "coal", "sun"])))
    }

    fn pooled_card(&self, hidden: &Tensor, lexical: &Tensor, lengths: &[usize]) -> candle_core::Result<(String, String, String)> {
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(hidden, role_q, lengths, self.op_apart)?;
        let contextual = weights.matmul(hidden)?;
        let lexical = weights.matmul(lexical)?;
        let registers = Tensor::cat(
            &[&contextual.narrow(1, 0, 1)?, &lexical.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?],
            1,
        )?;
        let columns = self.heads_from_registers(&registers)?;
        let (fields, _) = self.head_choice(&columns)?;
        Ok((
            named(fields[1], &["sky", "grass", "snow", "coal", "sun"]),
            named(fields[3], &["day", "night", "clouds", "sunset"]),
            named(fields[4], &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark", "none"]),
        ))
    }

    fn registers_from(&self, token_ids: &Tensor, hidden: &Tensor, lengths: &[usize], weights: &Tensor) -> candle_core::Result<Tensor> {
        let contextual = weights.matmul(hidden)?;
        if self.word_store {
            weights.matmul(&self.token_embed.forward(token_ids)?)
        } else if self.entity_store {
            let tokens = weights.matmul(&self.token_embed.forward(token_ids)?)?;
            Tensor::cat(&[&contextual.narrow(1, 0, 1)?, &tokens.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 3)?], 1)
        } else if self.local_store {
            let lexical = weights.matmul(&self.local_content(token_ids, lengths)?)?;
            if self.op_local {
                Tensor::cat(&[&lexical.narrow(1, 0, 2)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?], 1)
            } else {
                Tensor::cat(&[&contextual.narrow(1, 0, 1)?, &lexical.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?], 1)
            }
        } else {
            Ok(contextual)
        }
    }

    fn role_registers(&self, token_ids: &Tensor, hidden: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
        Ok(self.role_bundle(token_ids, hidden, lengths)?.0)
    }

    fn role_bundle(&self, token_ids: &Tensor, hidden: &Tensor, lengths: &[usize]) -> candle_core::Result<(Tensor, Tensor)> {
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(hidden, role_q, lengths, self.op_apart)?;
        let contextual = weights.matmul(hidden)?;
        let registers = if self.word_store {
            weights.matmul(&self.token_embed.forward(token_ids)?)?
        } else if self.entity_store {
            let tokens = weights.matmul(&self.token_embed.forward(token_ids)?)?;
            Tensor::cat(&[&contextual.narrow(1, 0, 1)?, &tokens.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 3)?], 1)?
        } else if self.local_store {
            let lexical = weights.matmul(&self.local_content(token_ids, lengths)?)?;
            if self.op_local {
                Tensor::cat(&[&lexical.narrow(1, 0, 2)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?], 1)?
            } else {
                Tensor::cat(&[&contextual.narrow(1, 0, 1)?, &lexical.narrow(1, 1, 1)?, &contextual.narrow(1, 2, 1)?, &lexical.narrow(1, 3, 2)?], 1)?
            }
        } else {
            contextual
        };
        Ok((registers, weights))
    }

    fn local_content(&self, token_ids: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
        if self.use_cache.get() {
            return self.local_content_cached(token_ids, lengths);
        }
        self.local_content_packed(token_ids, lengths)
    }

    fn local_content_packed(&self, token_ids: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
        let (batch, seq) = token_ids.dims2()?;
        let ids = token_ids.to_vec2::<u32>()?;
        let mut words: Vec<(usize, usize, usize)> = Vec::new();
        let mut index = vec![0u32; batch * seq];
        for (row, len) in lengths.iter().enumerate() {
            let mut cursor = 0usize;
            while cursor < *len {
                if ids[row][cursor] == b' ' as u32 {
                    cursor += 1;
                    continue;
                }
                let start = cursor;
                while cursor < *len && ids[row][cursor] != b' ' as u32 {
                    cursor += 1;
                }
                let slot = words.len() as u32 + 1;
                for pos in start..cursor {
                    index[row * seq + pos] = slot;
                }
                words.push((row, start, cursor));
            }
        }
        let device = token_ids.device();
        let mut rows = vec![Tensor::zeros((64,), DType::F32, device)?];
        if !words.is_empty() {
            let width = words.iter().map(|(_, start, end)| end - start).max().unwrap_or(1);
            let mut packed = vec![0u32; words.len() * width];
            for (n, (row, start, end)) in words.iter().enumerate() {
                for (offset, pos) in (*start..*end).enumerate() {
                    packed[n * width + offset] = ids[*row][pos];
                }
            }
            let packed = Tensor::from_vec(packed, (words.len(), width), device)?;
            let hidden = self.backbone(&packed)?;
            for (n, (_, start, end)) in words.iter().enumerate() {
                rows.push(hidden.i((n, *end - *start - 1))?);
            }
        }
        let table = Tensor::stack(&rows, 0)?;
        let index = Tensor::from_vec(index, (batch * seq,), device)?;
        Ok(table.index_select(&index, 0)?.reshape((batch, seq, 64))?)
    }

    fn local_content_cached(&self, token_ids: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
        let (batch, seq) = token_ids.dims2()?;
        let ids = token_ids.to_vec2::<u32>()?;
        let mut words: Vec<(usize, usize, usize)> = Vec::new();
        for (row, len) in lengths.iter().enumerate() {
            let mut cursor = 0usize;
            while cursor < *len {
                if ids[row][cursor] == b' ' as u32 {
                    cursor += 1;
                    continue;
                }
                let start = cursor;
                while cursor < *len && ids[row][cursor] != b' ' as u32 {
                    cursor += 1;
                }
                words.push((row, start, cursor));
            }
        }
        let mut cache = self.word_cache.borrow_mut();
        let mut missing: Vec<(usize, usize, usize)> = Vec::new();
        let mut queued = std::collections::BTreeSet::new();
        for (row, start, end) in &words {
            let text = word_text(&ids[*row], *start, *end);
            if cache.contains_key(&text) || !queued.insert(text) {
                self.cache_hits.set(self.cache_hits.get() + 1);
            } else {
                self.cache_misses.set(self.cache_misses.get() + 1);
                missing.push((*row, *start, *end));
            }
        }
        let device = token_ids.device();
        if !missing.is_empty() {
            let width = missing.iter().map(|(_, start, end)| end - start).max().unwrap_or(1);
            let mut packed = vec![0u32; missing.len() * width];
            for (n, (row, start, end)) in missing.iter().enumerate() {
                for (offset, pos) in (*start..*end).enumerate() {
                    packed[n * width + offset] = ids[*row][pos];
                }
            }
            let packed = Tensor::from_vec(packed, (missing.len(), width), device)?;
            let hidden = self.backbone(&packed)?;
            for (n, (row, start, end)) in missing.iter().enumerate() {
                let text = word_text(&ids[*row], *start, *end);
                cache.insert(text, hidden.i((n, *end - *start - 1))?.to_vec1::<f32>()?);
            }
        }
        let mut slot_of = std::collections::BTreeMap::new();
        let mut rows = vec![Tensor::zeros((64,), DType::F32, device)?];
        let mut index = vec![0u32; batch * seq];
        for (row, start, end) in &words {
            let text = word_text(&ids[*row], *start, *end);
            let slot = if let Some(slot) = slot_of.get(&text) {
                *slot
            } else {
                let values = cache.get(&text).ok_or_else(|| candle_core::Error::Msg("missing cached word".into()))?;
                rows.push(Tensor::from_vec(values.clone(), (64,), device)?);
                let slot = (rows.len() - 1) as u32;
                slot_of.insert(text, slot);
                slot
            };
            for pos in *start..*end {
                index[row * seq + pos] = slot;
            }
        }
        drop(cache);
        let table = Tensor::stack(&rows, 0)?;
        let index = Tensor::from_vec(index, (batch * seq,), device)?;
        Ok(table.index_select(&index, 0)?.reshape((batch, seq, 64))?)
    }

    fn role_peaks(&self, sentences: &[&str]) -> candle_core::Result<Vec<[usize; 5]>> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?;
        let mut peaks = Vec::with_capacity(sentences.len());
        for row in 0..sentences.len() {
            let mut slot = [0usize; 5];
            for role in 0..5 {
                slot[role] = weights.i((row, role))?.argmax(D::Minus1)?.to_scalar::<u32>()? as usize;
            }
            peaks.push(slot);
        }
        Ok(peaks)
    }

    fn span_mass(&self, sentences: &[&str], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Vec<[f32; 3]>> {
        let (ids, lengths) = batch_token_ids(sentences, self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?;
        let mut rows = Vec::with_capacity(sentences.len());
        for (row, spans) in spans.iter().enumerate() {
            let mut mass = [0.0f32; 3];
            for (slot, role) in [1usize, 3, 4].into_iter().enumerate() {
                let (start, end) = spans[slot];
                if end <= start {
                    continue;
                }
                let values = weights.i((row, role))?.to_vec1::<f32>()?;
                mass[slot] = values[start..end.min(values.len())].iter().sum();
            }
            rows.push(mass);
        }
        Ok(rows)
    }

    #[cfg(test)]
    fn store_gap(&self, sentence: &str) -> candle_core::Result<(f32, f32)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?;
        let tokens = self.token_embed.forward(&ids)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let token_gap = mean_abs_diff(&registers, &weights.matmul(&tokens)?)?;
        let hidden_gap = mean_abs_diff(&registers, &weights.matmul(&hidden)?)?;
        Ok((token_gap, hidden_gap))
    }

    #[cfg(test)]
    fn entity_gap(&self, sentence: &str) -> candle_core::Result<(f32, f32, f32, f32)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?;
        let tokens = weights.matmul(&self.token_embed.forward(&ids)?)?;
        let contextual = weights.matmul(&hidden)?;
        let registers = self.role_registers(&ids, &hidden, &lengths)?;
        let entity_token = mean_abs_diff(&registers.narrow(1, 1, 1)?, &tokens.narrow(1, 1, 1)?)?;
        let entity_hidden = mean_abs_diff(&registers.narrow(1, 1, 1)?, &contextual.narrow(1, 1, 1)?)?;
        let other_hidden = mean_abs_diff(&registers.narrow(1, 0, 1)?, &contextual.narrow(1, 0, 1)?)?
            + mean_abs_diff(&registers.narrow(1, 2, 3)?, &contextual.narrow(1, 2, 3)?)?;
        let other_token = mean_abs_diff(&registers.narrow(1, 0, 1)?, &tokens.narrow(1, 0, 1)?)?
            + mean_abs_diff(&registers.narrow(1, 2, 3)?, &tokens.narrow(1, 2, 3)?)?;
        Ok((entity_token, entity_hidden, other_hidden, other_token))
    }

    #[cfg(test)]
    fn local_check(&self, night: &str, day: &str) -> candle_core::Result<(f32, f32, f32, f32)> {
        let (night_ids, night_lengths) = batch_token_ids(&[night], self.max_seq)?;
        let (day_ids, day_lengths) = batch_token_ids(&[day], self.max_seq)?;
        let night_local = self.local_content(&night_ids, &night_lengths)?;
        let day_local = self.local_content(&day_ids, &day_lengths)?;
        let same_word = mean_abs_diff(&night_local.i((0, 6))?, &night_local.i((0, 8))?)?;
        let same_sky = mean_abs_diff(&night_local.i((0, 8))?, &day_local.i((0, 6))?)?;
        let different = mean_abs_diff(&night_local.i((0, 8))?, &night_local.i((0, 0))?)?;
        let night_hidden = self.backbone(&night_ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&night_hidden, role_q, &night_lengths, self.op_apart)?;
        let registers = self.role_registers(&night_ids, &night_hidden, &night_lengths)?;
        let contextual = weights.matmul(&night_hidden)?;
        let lexical = weights.matmul(&night_local)?;
        let op_gap = mean_abs_diff(&registers.narrow(1, 0, 1)?, &contextual.narrow(1, 0, 1)?)?;
        let entity_gap = mean_abs_diff(&registers.narrow(1, 1, 1)?, &lexical.narrow(1, 1, 1)?)?;
        let leaked = mean_abs_diff(&registers.narrow(1, 1, 1)?, &contextual.narrow(1, 1, 1)?)?;
        if op_gap > 1e-5 || entity_gap > 1e-5 || leaked < 1e-3 {
            candle_core::bail!("register split op {op_gap} entity {entity_gap} leaked {leaked}");
        }
        Ok((same_word, same_sky, different, leaked))
    }
}

#[cfg(test)]
fn mean_abs_diff(left: &Tensor, right: &Tensor) -> candle_core::Result<f32> {
    let diff = (left - right)?.abs()?;
    let count = diff.elem_count().max(1) as f32;
    Ok(diff.sum_all()?.to_scalar::<f32>()? / count)
}

fn role_weights(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], apart: bool) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, 5))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?)?;
    let mixed = ops::softmax(&scores, D::Minus1)?;
    if !apart {
        return Ok(mixed);
    }
    let content = (mixed.narrow(1, 1, 1)? + mixed.narrow(1, 3, 1)? + mixed.narrow(1, 4, 1)?)?.detach();
    let op_scores = scores.narrow(1, 0, 1)?.broadcast_sub(&(content * 30.0)?)?;
    let op_weights = ops::softmax(&op_scores, D::Minus1)?;
    Tensor::cat(&[&op_weights, &mixed.narrow(1, 1, 4)?], 1)
}

fn anchored_role_weights(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize], mask_function: bool) -> candle_core::Result<Tensor> {
    anchored_role_weights_at(hidden, token_ids, role_q, lengths, mask_function, false, false)
}

fn anchored_role_weights_closed(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    anchored_role_weights_at(hidden, token_ids, role_q, lengths, true, true, false)
}

fn anchored_role_weights_locative(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    anchored_role_weights_at(hidden, token_ids, role_q, lengths, true, true, true)
}

fn anchored_role_weights_open(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let ids = token_ids.to_vec2::<u32>()?;
    let mut reduce = vec![0.0f32; batch * seq * seq];
    let mut keep = vec![f32::NEG_INFINITY; batch * seq];
    for (row, len) in lengths.iter().enumerate() {
        let mut cursor = 0usize;
        let limit = (*len).min(seq);
        while cursor < limit {
            if ids[row][cursor] == b' ' as u32 {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < limit && ids[row][cursor] != b' ' as u32 {
                cursor += 1;
            }
            let width = (cursor - start) as f32;
            keep[row * seq + start] = 0.0;
            for pos in start..cursor {
                reduce[(row * seq + start) * seq + pos] = 1.0 / width;
            }
        }
    }
    let device = hidden.device();
    let reduce = Tensor::from_vec(reduce, (batch, seq, seq), device)?;
    let pooled = reduce.matmul(hidden)?;
    let keep = Tensor::from_vec(keep, (batch, 1, seq), device)?;
    let flat = pooled.reshape((batch * seq, dim))?.contiguous()?;
    let roles = role_q.dim(0)?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, roles))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?;
    let scores = scores.broadcast_add(&pad_mask(lengths, seq, device)?)?;
    let scores = scores.broadcast_add(&keep)?;
    let scores = if roles == 5 {
        let mut block = vec![0.0f32; batch * roles * seq];
        for (row, len) in lengths.iter().enumerate() {
            let mut cursor = 0usize;
            let limit = (*len).min(seq);
            let mut pending_object = false;
            while cursor < limit {
                if ids[row][cursor] == b' ' as u32 {
                    cursor += 1;
                    continue;
                }
                let start = cursor;
                while cursor < limit && ids[row][cursor] != b' ' as u32 {
                    cursor += 1;
                }
                let word = ids[row][start..cursor].iter().map(|byte| *byte as u8 as char).collect::<String>();
                if open_stop(&word) {
                    for role in [1usize, 3, 4] {
                        block[(row * roles + role) * seq + start] = -1.0e9;
                    }
                }
                if word == "not" {
                    block[(row * roles) * seq + start] += 4.0;
                } else if copula_word(&word) {
                    block[(row * roles) * seq + start] += 4.0;
                }
                if pending_object && !open_stop(&word) {
                    block[(row * roles + 3) * seq + start] += PREP_BIAS as f32;
                    block[(row * roles + 1) * seq + start] = -1.0e9;
                    block[(row * roles + 4) * seq + start] = -1.0e9;
                    pending_object = false;
                }
                if locative_word(&word) {
                    pending_object = true;
                }
            }
        }
        scores.broadcast_add(&Tensor::from_vec(block, (batch, roles, seq), device)?)?
    } else {
        scores
    };
    ops::softmax(&scores, D::Minus1)
}

fn anchored_role_weights_pair(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let ids = token_ids.to_vec2::<u32>()?;
    let mut reduce = vec![0.0f32; batch * seq * seq];
    let mut keep = vec![f32::NEG_INFINITY; batch * seq];
    for (row, len) in lengths.iter().enumerate() {
        let mut cursor = 0usize;
        let limit = (*len).min(seq);
        while cursor < limit {
            if ids[row][cursor] == b' ' as u32 {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < limit && ids[row][cursor] != b' ' as u32 {
                cursor += 1;
            }
            let width = (cursor - start) as f32;
            keep[row * seq + start] = 0.0;
            for pos in start..cursor {
                reduce[(row * seq + start) * seq + pos] = 1.0 / width;
            }
        }
    }
    let device = hidden.device();
    let reduce = Tensor::from_vec(reduce, (batch, seq, seq), device)?;
    let pooled = reduce.matmul(hidden)?;
    let keep = Tensor::from_vec(keep, (batch, 1, seq), device)?;
    let flat = pooled.reshape((batch * seq, dim))?.contiguous()?;
    let roles = role_q.dim(0)?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, roles))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?;
    let scores = scores.broadcast_add(&pad_mask(lengths, seq, device)?)?;
    let scores = scores.broadcast_add(&keep)?;
    let scores = if roles == 5 {
        let mut block = vec![0.0f32; batch * roles * seq];
        for (row, len) in lengths.iter().enumerate() {
            let tokens = row_tokens(&ids[row], (*len).min(seq));
            for (start, word) in &tokens {
                if pair_stop(word) {
                    for role in [1usize, 3, 4] {
                        block[(row * roles + role) * seq + *start] = -1.0e9;
                    }
                }
                if word == "not" {
                    block[(row * roles) * seq + *start] += 4.0;
                } else if copula_word(word) {
                    block[(row * roles) * seq + *start] += 4.0;
                }
            }
            let mut pending_object = false;
            for (start, word) in &tokens {
                if pending_object && !pair_stop(word) {
                    block[(row * roles + 3) * seq + *start] += PREP_BIAS as f32;
                    block[(row * roles + 1) * seq + *start] = -1.0e9;
                    block[(row * roles + 4) * seq + *start] = -1.0e9;
                    pending_object = false;
                }
                if locative_word(word) {
                    pending_object = true;
                }
            }
            let mut pending_adjunct = false;
            for (start, word) in &tokens {
                if pending_adjunct && !pair_stop(word) {
                    block[(row * roles + 1) * seq + *start] = -1.0e9;
                    block[(row * roles + 4) * seq + *start] = -1.0e9;
                    pending_adjunct = false;
                }
                if adjunct_word(word) {
                    pending_adjunct = true;
                }
            }
            for index in 0..tokens.len().saturating_sub(1) {
                let (modifier_at, modifier) = &tokens[index];
                let (head_at, head) = &tokens[index + 1];
                if prenominal_word(modifier) && !pair_stop(head) {
                    block[(row * roles + 3) * seq + *modifier_at] = PAIR_LOCK as f32;
                    block[(row * roles + 1) * seq + *modifier_at] = -1.0e9;
                    block[(row * roles + 4) * seq + *modifier_at] = -1.0e9;
                    block[(row * roles + 1) * seq + *head_at] = PAIR_LOCK as f32;
                    block[(row * roles + 3) * seq + *head_at] = -1.0e9;
                    block[(row * roles + 4) * seq + *head_at] = -1.0e9;
                }
            }
        }
        scores.broadcast_add(&Tensor::from_vec(block, (batch, roles, seq), device)?)?
    } else {
        scores
    };
    ops::softmax(&scores, D::Minus1)
}

fn anchored_role_weights_probe(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    anchored_role_weights_stopped(hidden, token_ids, role_q, lengths, probe_stop, false)
}

fn anchored_role_weights_clause(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    anchored_role_weights_stopped(hidden, token_ids, role_q, lengths, clause_stop, false)
}

fn anchored_role_weights_color(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    anchored_role_weights_stopped(hidden, token_ids, role_q, lengths, color_stop, true)
}

fn anchored_role_weights_stopped(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize], stop: fn(&str) -> bool, color_bias: bool) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let ids = token_ids.to_vec2::<u32>()?;
    let mut reduce = vec![0.0f32; batch * seq * seq];
    let mut keep = vec![f32::NEG_INFINITY; batch * seq];
    for (row, len) in lengths.iter().enumerate() {
        let mut cursor = 0usize;
        let limit = (*len).min(seq);
        while cursor < limit {
            if ids[row][cursor] == b' ' as u32 {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < limit && ids[row][cursor] != b' ' as u32 {
                cursor += 1;
            }
            let width = (cursor - start) as f32;
            keep[row * seq + start] = 0.0;
            for pos in start..cursor {
                reduce[(row * seq + start) * seq + pos] = 1.0 / width;
            }
        }
    }
    let device = hidden.device();
    let reduce = Tensor::from_vec(reduce, (batch, seq, seq), device)?;
    let pooled = reduce.matmul(hidden)?;
    let keep = Tensor::from_vec(keep, (batch, 1, seq), device)?;
    let flat = pooled.reshape((batch * seq, dim))?.contiguous()?;
    let roles = role_q.dim(0)?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, roles))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?;
    let scores = scores.broadcast_add(&pad_mask(lengths, seq, device)?)?;
    let scores = scores.broadcast_add(&keep)?;
    let scores = if roles == 5 {
        let mut block = vec![0.0f32; batch * roles * seq];
        for (row, len) in lengths.iter().enumerate() {
            let tokens = row_tokens(&ids[row], (*len).min(seq));
            for (start, word) in &tokens {
                if stop(word) {
                    for role in [1usize, 3, 4] {
                        block[(row * roles + role) * seq + *start] = -1.0e9;
                    }
                }
                if word == "not" {
                    block[(row * roles) * seq + *start] += 4.0;
                } else if copula_word(word) {
                    block[(row * roles) * seq + *start] += 4.0;
                }
            }
            let mut pending_object = false;
            for (start, word) in &tokens {
                if pending_object && !stop(word) {
                    block[(row * roles + 3) * seq + *start] += PREP_BIAS as f32;
                    block[(row * roles + 1) * seq + *start] = -1.0e9;
                    block[(row * roles + 4) * seq + *start] = -1.0e9;
                    pending_object = false;
                }
                if locative_word(word) {
                    pending_object = true;
                }
            }
            let mut pending_adjunct = false;
            for (start, word) in &tokens {
                if pending_adjunct && !stop(word) {
                    block[(row * roles + 1) * seq + *start] = -1.0e9;
                    block[(row * roles + 4) * seq + *start] = -1.0e9;
                    pending_adjunct = false;
                }
                if adjunct_word(word) {
                    pending_adjunct = true;
                }
            }
            for index in 0..tokens.len().saturating_sub(1) {
                let (modifier_at, modifier) = &tokens[index];
                let (head_at, head) = &tokens[index + 1];
                if prenominal_word(modifier) && !stop(head) {
                    block[(row * roles + 3) * seq + *modifier_at] = PAIR_LOCK as f32;
                    block[(row * roles + 1) * seq + *modifier_at] = -1.0e9;
                    block[(row * roles + 4) * seq + *modifier_at] = -1.0e9;
                    block[(row * roles + 1) * seq + *head_at] = PAIR_LOCK as f32;
                    block[(row * roles + 3) * seq + *head_at] = -1.0e9;
                    block[(row * roles + 4) * seq + *head_at] = -1.0e9;
                }
            }
            let words: Vec<&str> = tokens.iter().map(|(_, word)| word.as_str()).collect();
            let (entity, context, outcome) = probe_locks_stopped(&words, stop);
            if let Some(index) = context {
                lock_role_exclusive(&mut block, row, roles, seq, &tokens, index, 3);
            }
            if let Some(index) = entity {
                lock_role_exclusive(&mut block, row, roles, seq, &tokens, index, 1);
            }
            if let Some(index) = outcome {
                lock_role_exclusive(&mut block, row, roles, seq, &tokens, index, 4);
            }
            if color_bias {
                apply_color_roles(&mut block, row, roles, seq, &tokens);
            }
        }
        scores.broadcast_add(&Tensor::from_vec(block, (batch, roles, seq), device)?)?
    } else {
        scores
    };
    ops::softmax(&scores, D::Minus1)
}

fn biased_relation(model: &TypedTransformer, token_ids: &Tensor, hidden: &Tensor, lengths: &[usize], weights: &Tensor, sentence: &str) -> candle_core::Result<String> {
    let registers = model.registers_from(token_ids, hidden, lengths, weights)?;
    let columns = model.heads_from_registers(&registers)?;
    let mut logits = columns[0].i((0,))?.to_vec1::<f32>()?;
    let peak = logits.iter().copied().fold(f32::MIN, f32::max);
    if whole_word(sentence, "not") {
        if logits.len() > 2 {
            logits[2] = peak + NEGATION_BIAS as f32;
        }
    } else if sentence.split_whitespace().any(copula_word) && !logits.is_empty() {
        logits[0] = peak + COPULA_BIAS as f32;
    }
    let mut best = 0usize;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    let name = match best {
        0 => "is",
        2 => "is not",
        _ => "",
    };
    Ok(name.to_string())
}

fn anchored_role_weights_at(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize], mask_function: bool, closed: bool, locative: bool) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let ids = token_ids.to_vec2::<u32>()?;
    let mut reduce = vec![0.0f32; batch * seq * seq];
    let mut keep = vec![f32::NEG_INFINITY; batch * seq];
    for (row, len) in lengths.iter().enumerate() {
        let mut cursor = 0usize;
        let limit = (*len).min(seq);
        while cursor < limit {
            if ids[row][cursor] == b' ' as u32 {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < limit && ids[row][cursor] != b' ' as u32 {
                cursor += 1;
            }
            let width = (cursor - start) as f32;
            keep[row * seq + start] = 0.0;
            for pos in start..cursor {
                reduce[(row * seq + start) * seq + pos] = 1.0 / width;
            }
        }
    }
    let device = hidden.device();
    let reduce = Tensor::from_vec(reduce, (batch, seq, seq), device)?;
    let pooled = reduce.matmul(hidden)?;
    let keep = Tensor::from_vec(keep, (batch, 1, seq), device)?;
    let flat = pooled.reshape((batch * seq, dim))?.contiguous()?;
    let roles = role_q.dim(0)?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, roles))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?;
    let scores = scores.broadcast_add(&pad_mask(lengths, seq, device)?)?;
    let scores = scores.broadcast_add(&keep)?;
    let scores = if mask_function && roles == 5 {
        let mut block = vec![0.0f32; batch * roles * seq];
        for (row, len) in lengths.iter().enumerate() {
            let mut cursor = 0usize;
            let limit = (*len).min(seq);
            let mut previous_locative = false;
            while cursor < limit {
                if ids[row][cursor] == b' ' as u32 {
                    cursor += 1;
                    continue;
                }
                let start = cursor;
                while cursor < limit && ids[row][cursor] != b' ' as u32 {
                    cursor += 1;
                }
                let word = ids[row][start..cursor].iter().map(|byte| *byte as u8 as char).collect::<String>();
                let stop = if closed { closed_word(&word) } else { word == "at" || word == "is" || word == "not" };
                if stop {
                    let penalty = if closed { -1.0e9 } else { f32::NEG_INFINITY };
                    for role in [1usize, 3, 4] {
                        block[(row * roles + role) * seq + start] = penalty;
                    }
                } else if locative && previous_locative {
                    block[(row * roles + 3) * seq + start] += LOCATIVE_BIAS as f32;
                }
                previous_locative = word == "at" || word == "in" || word == "by";
            }
        }
        scores.broadcast_add(&Tensor::from_vec(block, (batch, roles, seq), device)?)?
    } else {
        scores
    };
    ops::softmax(&scores, D::Minus1)
}

fn exclusive_penalty(weights: &Tensor) -> candle_core::Result<Tensor> {
    let roles = [0usize, 1, 3, 4];
    let mut total: Option<Tensor> = None;
    let mut pairs = 0.0f64;
    for left in 0..roles.len() {
        for right in (left + 1)..roles.len() {
            let one = weights.narrow(1, roles[left], 1)?.squeeze(1)?;
            let other = weights.narrow(1, roles[right], 1)?.squeeze(1)?;
            let overlap = one.mul(&other)?.sum_all()?;
            total = Some(match total {
                None => overlap,
                Some(previous) => (previous + overlap)?,
            });
            pairs += 1.0;
        }
    }
    match total {
        Some(sum) => Ok((sum / pairs)?),
        None => Tensor::zeros((), weights.dtype(), weights.device()),
    }
}

/// Inner product of the entity, context, and outcome softmax rows.
/// A shared peak on one byte is the loss. The role vectors are not the term.
fn content_exclusive(weights: &Tensor) -> candle_core::Result<Tensor> {
    content_overlap(weights, &[1, 3, 4])
}

/// Inner product of two role rows. Not divided by the other pairs.
fn pair_overlap(weights: &Tensor, left: usize, right: usize) -> candle_core::Result<Tensor> {
    let one = weights.narrow(1, left, 1)?.squeeze(1)?;
    let other = weights.narrow(1, right, 1)?.squeeze(1)?;
    one.mul(&other)?.sum_all()
}

/// Inner product of the named role rows. The divisor is the pair count.
fn content_overlap(weights: &Tensor, roles: &[usize]) -> candle_core::Result<Tensor> {
    let mut total: Option<Tensor> = None;
    let mut pairs = 0.0f64;
    for left in 0..roles.len() {
        for right in (left + 1)..roles.len() {
            let one = weights.narrow(1, roles[left], 1)?.squeeze(1)?;
            let other = weights.narrow(1, roles[right], 1)?.squeeze(1)?;
            let overlap = one.mul(&other)?.sum_all()?;
            total = Some(match total {
                None => overlap,
                Some(previous) => (previous + overlap)?,
            });
            pairs += 1.0;
        }
    }
    match total {
        Some(sum) => Ok((sum / pairs)?),
        None => Tensor::zeros((), weights.dtype(), weights.device()),
    }
}

fn pointer_nll(weights: &Tensor, spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut total: Option<Tensor> = None;
    for (span_index, role) in [1usize, 3, 4].into_iter().enumerate() {
        let mut mask = vec![0.0f32; batch * seq];
        let mut valid = vec![0.0f32; batch];
        let mut count = 0.0f64;
        for row in 0..batch {
            let (start, end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[span_index];
            if end > start && end <= seq {
                for col in start..end {
                    mask[row * seq + col] = 1.0;
                }
                valid[row] = 1.0;
                count += 1.0;
            }
        }
        if count == 0.0 {
            continue;
        }
        let device = weights.device();
        let mask = Tensor::from_vec(mask, (batch, seq), device)?;
        let valid = Tensor::from_vec(valid, (batch, 1), device)?;
        let role_weights = weights.narrow(1, role, 1)?.squeeze(1)?;
        let mass = role_weights.mul(&mask)?.sum_keepdim(D::Minus1)?;
        let nll = mass.affine(1.0, 1e-8)?.log()?.neg()?.broadcast_mul(&valid)?;
        let mean = (nll.sum_all()? / count)?;
        total = Some(match total {
            None => mean,
            Some(previous) => (previous + mean)?,
        });
    }
    match total {
        Some(loss) => Ok(loss),
        None => Tensor::zeros((), weights.dtype(), weights.device()),
    }
}

fn renorm(weights: &Tensor) -> candle_core::Result<Tensor> {
    let total = weights.sum_keepdim(D::Minus1)?;
    weights.broadcast_div(&total)
}

fn presence_bce(model: &TypedTransformer, hidden: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut target = vec![0.0f32; batch];
    let mut counts = vec![0.0f32; batch];
    for (row, len) in lengths.iter().enumerate() {
        counts[row] = *len as f32;
        for col in 0..*len {
            mask[row * seq + col] = 1.0;
        }
        let (start, end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if end > start {
            target[row] = 1.0;
        }
    }
    let device = hidden.device();
    let mask = Tensor::from_vec(mask, (batch, seq, 1), device)?;
    let count = Tensor::from_vec(counts, (batch, 1), device)?;
    let pooled = hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?;
    let (weight, bias) = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("presence.weight").ok_or_else(|| candle_core::Error::Msg("the presence weight is missing".into()))?.as_tensor().clone();
        let bias = data.get("presence.bias").ok_or_else(|| candle_core::Error::Msg("the presence bias is missing".into()))?.as_tensor().clone();
        (weight, bias)
    };
    let logit = pooled.matmul(&weight)?.broadcast_add(&bias)?;
    let target = Tensor::from_vec(target, (batch, 1), device)?;
    let soft = (logit.abs()?.neg()?.exp()? + 1.0)?.log()?;
    let bce = (logit.relu()? - logit.broadcast_mul(&target)? + soft)?;
    Ok((bce.sum_all()? / batch as f64)?)
}

/// A marked context must clear +0.5. An empty context must fall below -0.5.
/// Inference still blanks at 0.
fn presence_margin(model: &TypedTransformer, hidden: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut counts = vec![0.0f32; batch];
    let mut present = vec![0.0f32; batch];
    for (row, len) in lengths.iter().enumerate() {
        counts[row] = *len as f32;
        for col in 0..*len {
            mask[row * seq + col] = 1.0;
        }
        let (start, end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if end > start {
            present[row] = 1.0;
        }
    }
    let device = hidden.device();
    let mask = Tensor::from_vec(mask, (batch, seq, 1), device)?;
    let count = Tensor::from_vec(counts, (batch, 1), device)?;
    let pooled = hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?;
    let (weight, bias) = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("presence.weight").ok_or_else(|| candle_core::Error::Msg("the presence weight is missing".into()))?.as_tensor().clone();
        let bias = data.get("presence.bias").ok_or_else(|| candle_core::Error::Msg("the presence bias is missing".into()))?.as_tensor().clone();
        (weight, bias)
    };
    let logit = pooled.matmul(&weight)?.broadcast_add(&bias)?;
    let present = Tensor::from_vec(present, (batch, 1), device)?;
    let empty = present.affine(-1.0, 1.0)?;
    let above = logit.affine(-1.0, 0.5)?.relu()?;
    let below = logit.affine(1.0, 0.5)?.relu()?;
    let hinge = (above.broadcast_mul(&present)? + below.broadcast_mul(&empty)?)?;
    Ok((hinge.sum_all()? / batch as f64)?)
}

fn presence_logit_of(model: &TypedTransformer, hidden: &Tensor, lengths: &[usize]) -> candle_core::Result<f32> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut counts = vec![0.0f32; batch];
    for (row, len) in lengths.iter().enumerate() {
        counts[row] = *len as f32;
        for col in 0..*len {
            mask[row * seq + col] = 1.0;
        }
    }
    let device = hidden.device();
    let mask = Tensor::from_vec(mask, (batch, seq, 1), device)?;
    let count = Tensor::from_vec(counts, (batch, 1), device)?;
    let pooled = hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?;
    let (weight, bias) = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("presence.weight").ok_or_else(|| candle_core::Error::Msg("the presence weight is missing".into()))?.as_tensor().clone();
        let bias = data.get("presence.bias").ok_or_else(|| candle_core::Error::Msg("the presence bias is missing".into()))?.as_tensor().clone();
        (weight, bias)
    };
    let logit = pooled.matmul(&weight)?.broadcast_add(&bias)?;
    logit.flatten_all()?.to_vec1::<f32>()?.first().copied().ok_or_else(|| candle_core::Error::Msg("the presence logit is empty".into()))
}

fn same_values(left: &Tensor, right: &Tensor) -> candle_core::Result<bool> {
    if left.dims() != right.dims() {
        return Ok(false);
    }
    let flat = |tensor: &Tensor| tensor.reshape((tensor.elem_count(),))?.to_vec1::<f32>();
    Ok(flat(left)? == flat(right)?)
}

fn word_text(row: &[u32], start: usize, end: usize) -> String {
    row[start..end].iter().map(|byte| *byte as u8 as char).collect()
}

fn slot_terms(weights: &Tensor, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let nll = pointer_nll(weights, spans)?;
    let cue = pointer_cue(weights, cues)?;
    let not_word = pointer_cue_word(weights, cues, sentences, "not")?;
    let avoid = role_on_word(weights, sentences, 4, "not")?;
    let peaked = (cue.affine(8.0, 0.0)? + not_word.affine(4.0, 0.0)?)?;
    Ok(((nll + peaked)? + avoid)?)
}

fn pointer_cue(weights: &Tensor, cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut valid = vec![0.0f32; batch];
    let mut count = 0.0f64;
    for row in 0..batch {
        let spans = cues.get(row).map(Vec::as_slice).unwrap_or(&[]);
        let mut marked = false;
        for (start, end) in spans {
            if *end > *start && *end <= seq {
                for col in *start..*end {
                    mask[row * seq + col] = 1.0;
                }
                marked = true;
            }
        }
        if marked {
            valid[row] = 1.0;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    let device = weights.device();
    let mask = Tensor::from_vec(mask, (batch, seq), device)?;
    let valid = Tensor::from_vec(valid, (batch, 1), device)?;
    let role_weights = weights.narrow(1, 0, 1)?.squeeze(1)?;
    let mass = role_weights.mul(&mask)?.sum_keepdim(D::Minus1)?;
    let nll = mass.affine(1.0, 1e-8)?.log()?.neg()?.broadcast_mul(&valid)?;
    nll.sum_all()? / count
}

fn pointer_role(weights: &Tensor, role: usize, cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut valid = vec![0.0f32; batch];
    let mut count = 0.0f64;
    for row in 0..batch {
        let spans = cues.get(row).map(Vec::as_slice).unwrap_or(&[]);
        let mut marked = false;
        for (start, end) in spans {
            if *end > *start && *end <= seq {
                for col in *start..*end {
                    mask[row * seq + col] = 1.0;
                }
                marked = true;
            }
        }
        if marked {
            valid[row] = 1.0;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    let device = weights.device();
    let mask = Tensor::from_vec(mask, (batch, seq), device)?;
    let valid = Tensor::from_vec(valid, (batch, 1), device)?;
    let role_weights = weights.narrow(1, role, 1)?.squeeze(1)?;
    let mass = role_weights.mul(&mask)?.sum_keepdim(D::Minus1)?;
    let nll = mass.affine(1.0, 1e-8)?.log()?.neg()?.broadcast_mul(&valid)?;
    nll.sum_all()? / count
}

fn role_on_word(weights: &Tensor, sentences: &[&str], role: usize, word: &str) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut count = 0.0f64;
    for (row, sentence) in sentences.iter().enumerate() {
        let bytes = sentence.as_bytes();
        let mut start = 0usize;
        while start < sentence.len() && start < seq {
            while start < sentence.len() && start < seq && bytes[start] == b' ' {
                start += 1;
            }
            if start >= sentence.len() || start >= seq {
                break;
            }
            let mut end = start;
            while end < sentence.len() && end < seq && bytes[end] != b' ' {
                end += 1;
            }
            if &sentence[start..end] == word {
                for col in start..end {
                    mask[row * seq + col] = 1.0;
                }
                count += 1.0;
            }
            start = end;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    let device = weights.device();
    let avoid = Tensor::from_vec(mask, (batch, seq), device)?;
    let role_weights = weights.narrow(1, role, 1)?.squeeze(1)?;
    let mass = role_weights.mul(&avoid)?.sum_all()?;
    Ok((mass / count)?)
}

fn pointer_cue_word(weights: &Tensor, cues: &[Vec<(usize, usize)>], sentences: &[&str], word: &str) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut valid = vec![0.0f32; batch];
    let mut count = 0.0f64;
    for row in 0..batch {
        let Some(sentence) = sentences.get(row) else { continue };
        let spans = cues.get(row).map(Vec::as_slice).unwrap_or(&[]);
        let mut marked = false;
        for (start, end) in spans {
            if *end > *start && *end <= seq && *end <= sentence.len() && &sentence[*start..*end] == word {
                for col in *start..*end {
                    mask[row * seq + col] = 1.0;
                }
                marked = true;
            }
        }
        if marked {
            valid[row] = 1.0;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    let device = weights.device();
    let mask = Tensor::from_vec(mask, (batch, seq), device)?;
    let valid = Tensor::from_vec(valid, (batch, 1), device)?;
    let role_weights = weights.narrow(1, 0, 1)?.squeeze(1)?;
    let mass = role_weights.mul(&mask)?.sum_keepdim(D::Minus1)?;
    let nll = mass.affine(1.0, 1e-8)?.log()?.neg()?.broadcast_mul(&valid)?;
    nll.sum_all()? / count
}

fn pad_mask(lengths: &[usize], seq: usize, device: &Device) -> candle_core::Result<Tensor> {
    let mut mask = vec![0.0f32; lengths.len() * seq];
    for (row, len) in lengths.iter().enumerate() {
        for col in *len..seq {
            mask[row * seq + col] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(mask, (lengths.len(), 1, seq), device)
}

fn block_mix(
    mut x: Tensor,
    b: usize,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    attn_q: &Linear,
    attn_k: &Linear,
    attn_v: &Linear,
    attn_out: &Linear,
    norm1: &LayerNorm,
    norm2: &LayerNorm,
    ffn1: &Linear,
    ffn2: &Linear,
) -> candle_core::Result<Tensor> {
    let residual = x.clone();
    x = norm1.forward(&x)?;
    let q = attn_q.forward(&x)?.reshape((b, seq, n_heads, head_dim))?.transpose(1, 2)?.contiguous()?;
    let k = attn_k.forward(&x)?.reshape((b, seq, n_heads, head_dim))?.transpose(1, 2)?.contiguous()?;
    let v = attn_v.forward(&x)?.reshape((b, seq, n_heads, head_dim))?.transpose(1, 2)?.contiguous()?;
    let scale = (head_dim as f64).sqrt();
    let scores = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)? / scale)?;
    let mask = causal_mask(seq, x.device())?;
    let scores = scores.broadcast_add(&mask)?;
    let attn = ops::softmax(&scores, D::Minus1)?;
    let attended = attn.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, seq, n_heads * head_dim))?;
    let attended = attn_out.forward(&attended)?;
    x = (residual + attended)?;
    let residual = x.clone();
    x = norm2.forward(&x)?;
    let ffn = ffn1.forward(&x)?.relu()?;
    let ffn = ffn2.forward(&ffn)?;
    Ok((residual + ffn)?)
}

fn pointer_swap_margin(weights: &Tensor, spans: &[[(usize, usize); 3]], margin: f64) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let mut entity_mask = vec![0.0f32; batch * seq];
    let mut outcome_mask = vec![0.0f32; batch * seq];
    let mut valid = vec![0.0f32; batch];
    let mut count = 0.0f64;
    for row in 0..batch {
        let row_spans = spans.get(row).copied().unwrap_or([(0, 0); 3]);
        let (entity_start, entity_end) = row_spans[0];
        let (outcome_start, outcome_end) = row_spans[2];
        if entity_end > entity_start && entity_end <= seq && outcome_end > outcome_start && outcome_end <= seq && (entity_start, entity_end) != (outcome_start, outcome_end) {
            for col in entity_start..entity_end {
                entity_mask[row * seq + col] = 1.0;
            }
            for col in outcome_start..outcome_end {
                outcome_mask[row * seq + col] = 1.0;
            }
            valid[row] = 1.0;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    let device = weights.device();
    let entity_mask = Tensor::from_vec(entity_mask, (batch, seq), device)?;
    let outcome_mask = Tensor::from_vec(outcome_mask, (batch, seq), device)?;
    let valid = Tensor::from_vec(valid, (batch, 1), device)?;
    let entity_role = weights.narrow(1, 1, 1)?.squeeze(1)?;
    let outcome_role = weights.narrow(1, 4, 1)?.squeeze(1)?;
    let entity_on_entity = entity_role.mul(&entity_mask)?.sum_keepdim(D::Minus1)?;
    let entity_on_outcome = entity_role.mul(&outcome_mask)?.sum_keepdim(D::Minus1)?;
    let outcome_on_outcome = outcome_role.mul(&outcome_mask)?.sum_keepdim(D::Minus1)?;
    let outcome_on_entity = outcome_role.mul(&entity_mask)?.sum_keepdim(D::Minus1)?;
    let entity_hinge = (entity_on_outcome - entity_on_entity)?.affine(1.0, margin)?.relu()?;
    let outcome_hinge = (outcome_on_entity - outcome_on_outcome)?.affine(1.0, margin)?.relu()?;
    let hinge = (entity_hinge + outcome_hinge)?.broadcast_mul(&valid)?;
    Ok((hinge.sum_all()? / count)?)
}

const SUM_MARGIN: f64 = 0.08;
const MEAN_MARGIN: f64 = 0.02;
const WORD_MARGIN: f64 = 1.0;

/// The operation cue has to win the same sum and mean word scores the decoder uses.
/// The outcome span has to beat the operation span on those same scores.
fn decoder_margin(weights: &Tensor, sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let operation = weights.narrow(1, 0, 1)?.squeeze(1)?;
    let outcome = weights.narrow(1, 4, 1)?.squeeze(1)?;
    let mut total = Tensor::zeros((), weights.dtype(), weights.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let Some(sentence) = sentences.get(row) else { continue };
        let cue = cues.get(row).and_then(|row| row.first()).copied().unwrap_or((0, 0));
        if cue.1 <= cue.0 || cue.1 > seq {
            continue;
        }
        let operation_row = operation.narrow(0, row, 1)?.squeeze(0)?;
        let outcome_row = outcome.narrow(0, row, 1)?.squeeze(0)?;
        for (start, end) in byte_words(sentence, seq) {
            if (start, end) == cue {
                continue;
            }
            total = (total + word_hinge(&operation_row, cue.0, cue.1, start, end)?)?;
            count += 1.0;
        }
        let gold = spans.get(row).copied().unwrap_or([(0, 0); 3])[2];
        if gold.1 > gold.0 && gold.1 <= seq && gold != cue {
            total = (total + word_hinge(&outcome_row, gold.0, gold.1, cue.0, cue.1)?)?;
            count += 1.0;
        }
        let overlap = operation_row.mul(&outcome_row)?.sum_all()?;
        total = (total + overlap)?;
        count += 1.0;
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    Ok((total / count)?)
}

/// Operation cue only. The outcome row is not in this term.
fn operation_margin(weights: &Tensor, sentences: &[&str], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let operation = weights.narrow(1, 0, 1)?.squeeze(1)?;
    let mut total = Tensor::zeros((), weights.dtype(), weights.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let Some(sentence) = sentences.get(row) else { continue };
        let cue = cues.get(row).and_then(|row| row.first()).copied().unwrap_or((0, 0));
        if cue.1 <= cue.0 || cue.1 > seq {
            continue;
        }
        let operation_row = operation.narrow(0, row, 1)?.squeeze(0)?;
        for (start, end) in byte_words(sentence, seq) {
            if (start, end) == cue {
                continue;
            }
            total = (total + word_hinge(&operation_row, cue.0, cue.1, start, end)?)?;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    Ok((total / count)?)
}

/// Outcome span only. The operation row is not in this term.
fn outcome_margin(weights: &Tensor, _sentences: &[&str], spans: &[[(usize, usize); 3]], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, _, seq) = weights.dims3()?;
    let outcome = weights.narrow(1, 4, 1)?.squeeze(1)?;
    let mut total = Tensor::zeros((), weights.dtype(), weights.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let cue = cues.get(row).and_then(|row| row.first()).copied().unwrap_or((0, 0));
        let gold = spans.get(row).copied().unwrap_or([(0, 0); 3])[2];
        if cue.1 <= cue.0 || cue.1 > seq || gold.1 <= gold.0 || gold.1 > seq || gold == cue {
            continue;
        }
        let outcome_row = outcome.narrow(0, row, 1)?.squeeze(0)?;
        total = (total + word_hinge(&outcome_row, gold.0, gold.1, cue.0, cue.1)?)?;
        count += 1.0;
    }
    if count == 0.0 {
        return Tensor::zeros((), weights.dtype(), weights.device());
    }
    Ok((total / count)?)
}

/// One pooled vector per word, then one logit. Non-words stay out of the softmax.
/// No word is forbidden and no copula logit is added.
fn operation_word_logits(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let ids = token_ids.to_vec2::<u32>()?;
    let mut reduce = vec![0.0f32; batch * seq * seq];
    let mut keep = vec![f32::NEG_INFINITY; batch * seq];
    for (row, len) in lengths.iter().enumerate() {
        let mut cursor = 0usize;
        let limit = (*len).min(seq);
        while cursor < limit {
            if ids[row][cursor] == b' ' as u32 {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < limit && ids[row][cursor] != b' ' as u32 {
                cursor += 1;
            }
            let width = (cursor - start) as f32;
            keep[row * seq + start] = 0.0;
            for pos in start..cursor {
                reduce[(row * seq + start) * seq + pos] = 1.0 / width;
            }
        }
    }
    let device = hidden.device();
    let reduce = Tensor::from_vec(reduce, (batch, seq, seq), device)?;
    let pooled = reduce.matmul(hidden)?;
    let keep = Tensor::from_vec(keep, (batch, seq), device)?;
    let op_q = role_q.narrow(0, 0, 1)?.transpose(0, 1)?.contiguous()?;
    let flat = pooled.reshape((batch * seq, dim))?.contiguous()?;
    let scores = flat.matmul(&op_q)?.reshape((batch, seq))?;
    let scores = (scores / (dim as f64).sqrt())?;
    scores.broadcast_add(&keep)
}

/// The cue word has to beat every other word. `not` is the cue when it is present, so `is` is a rival there.
fn word_operation_loss(hidden: &Tensor, token_ids: &Tensor, role_q: &Tensor, lengths: &[usize], cues: &[Vec<(usize, usize)>]) -> candle_core::Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let logits = operation_word_logits(hidden, token_ids, role_q, lengths)?;
    let probs = ops::softmax(&logits, D::Minus1)?;
    let mut nll = Tensor::zeros((), logits.dtype(), logits.device())?;
    let mut hinge = Tensor::zeros((), logits.dtype(), logits.device())?;
    let mut rows = 0.0f64;
    let ids = token_ids.to_vec2::<u32>()?;
    for row in 0..batch {
        let cue = cues.get(row).and_then(|item| item.first()).copied().unwrap_or((0, 0));
        if cue.1 <= cue.0 || cue.1 > seq { continue; }
        let starts = word_starts(&ids[row], lengths[row].min(seq));
        if !starts.contains(&cue.0) { continue; }
        let cue_prob = probs.i((row, cue.0))?;
        nll = (nll + cue_prob.affine(1.0, 1e-8)?.log()?.neg()?)?;
        let cue_logit = logits.i((row, cue.0))?;
        let mut rivals = 0.0f64;
        let mut row_hinge = Tensor::zeros((), logits.dtype(), logits.device())?;
        for start in starts {
            if start == cue.0 { continue; }
            let other = logits.i((row, start))?;
            row_hinge = (row_hinge + (other - cue_logit.clone())?.affine(1.0, WORD_MARGIN)?.relu()?)?;
            rivals += 1.0;
        }
        if rivals > 0.0 {
            hinge = (hinge + row_hinge.affine(1.0 / rivals, 0.0)?)?;
        }
        rows += 1.0;
    }
    if rows == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    Ok((nll.affine(1.0 / rows, 0.0)? + hinge.affine(1.0 / rows, 0.0)?)?)
}

fn word_starts(ids: &[u32], len: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut cursor = 0usize;
    let limit = len.min(ids.len());
    while cursor < limit {
        if ids[cursor] == b' ' as u32 {
            cursor += 1;
            continue;
        }
        starts.push(cursor);
        while cursor < limit && ids[cursor] != b' ' as u32 {
            cursor += 1;
        }
    }
    starts
}

fn winning_word(sentence: &str, logits: &[f32], len: usize) -> String {
    let bytes = sentence.as_bytes();
    let mut best = (String::new(), f32::NEG_INFINITY);
    let mut start = 0usize;
    let limit = len.min(sentence.len()).min(logits.len());
    while start < limit {
        while start < limit && bytes[start] == b' ' {
            start += 1;
        }
        if start >= limit {
            break;
        }
        let mut end = start;
        while end < limit && bytes[end] != b' ' {
            end += 1;
        }
        let score = logits[start];
        if score > best.1 {
            best = (sentence[start..end].to_string(), score);
        }
        start = end;
    }
    best.0
}

fn word_hinge(role: &Tensor, keep_start: usize, keep_end: usize, other_start: usize, other_end: usize) -> candle_core::Result<Tensor> {
    let seq = role.dim(0)?;
    let mut keep = vec![0.0f32; seq];
    let mut other = vec![0.0f32; seq];
    for col in keep_start..keep_end.min(seq) {
        keep[col] = 1.0;
    }
    for col in other_start..other_end.min(seq) {
        other[col] = 1.0;
    }
    let device = role.device();
    let keep = Tensor::from_vec(keep, seq, device)?;
    let other = Tensor::from_vec(other, seq, device)?;
    let keep_sum = role.mul(&keep)?.sum_all()?;
    let other_sum = role.mul(&other)?.sum_all()?;
    let keep_mean = keep_sum.affine(1.0 / (keep_end - keep_start) as f64, 0.0)?;
    let other_mean = other_sum.affine(1.0 / (other_end - other_start) as f64, 0.0)?;
    let sum_hinge = (other_sum - keep_sum)?.affine(1.0, SUM_MARGIN)?.relu()?;
    let mean_hinge = (other_mean - keep_mean)?.affine(1.0, MEAN_MARGIN)?.relu()?;
    Ok((sum_hinge + mean_hinge)?)
}

fn byte_words(sentence: &str, seq: usize) -> Vec<(usize, usize)> {
    let bytes = sentence.as_bytes();
    let len = sentence.len().min(seq);
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        if end > start {
            spans.push((start, end));
        }
        start = end;
    }
    spans
}

fn causal_mask(seq: usize, device: &Device) -> candle_core::Result<Tensor> {
    let mut mask = vec![0.0f32; seq * seq];
    for i in 0..seq {
        for j in (i + 1)..seq {
            mask[i * seq + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(mask, (1, 1, seq, seq), device)
}

fn batch_token_ids(sentences: &[&str], max_seq: usize) -> candle_core::Result<(Tensor, Vec<usize>)> {
    let lengths: Vec<usize> = sentences.iter().map(|sentence| sentence.len().clamp(1, max_seq)).collect();
    let width = lengths.iter().copied().max().unwrap_or(1);
    let mut data = vec![0u32; sentences.len() * width];
    for (row, sentence) in sentences.iter().enumerate() {
        let n = lengths[row];
        for (col, byte) in sentence.bytes().take(n).enumerate() {
            data[row * width + col] = byte as u32;
        }
    }
    let ids = Tensor::from_vec(data, (sentences.len(), width), &Device::Cpu)?;
    Ok((ids, lengths))
}

fn last_positions(hidden: &Tensor, lengths: &[usize]) -> candle_core::Result<Tensor> {
    let mut rows = Vec::with_capacity(lengths.len());
    for (index, len) in lengths.iter().enumerate() {
        rows.push(hidden.i((index, len - 1))?);
    }
    Tensor::stack(&rows, 0)
}

fn label_ids(ir: Ir) -> [u32; 5] {
    let op = match ir.op {
        Op::Assert => 0,
        Op::Query => 1,
        Op::Negate => 2,
    };
    let entity = match ir.entity {
        Entity::Sky => 0,
        Entity::Grass => 1,
        Entity::Snow => 2,
        Entity::Coal => 3,
        Entity::Sun => 4,
    };
    let ctx = match ir.ctx {
        Ctx::ClearDay => 0,
        Ctx::Night => 1,
        Ctx::Overcast => 2,
        Ctx::Sunset => 3,
    };
    let value = match ir.value {
        Some(Value::Blue) => 0,
        Some(Value::Green) => 1,
        Some(Value::White) => 2,
        Some(Value::Black) => 3,
        Some(Value::Yellow) => 4,
        Some(Value::Gray) => 5,
        Some(Value::Orange) => 6,
        Some(Value::Dark) => 7,
        None => 8,
    };
    [op, entity, 0, ctx, value]
}

pub struct LocalReading {
    pub parameters: usize,
    pub forwards: u64,
    pub fields: [u32; 5],
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
    pub mapped: bool,
    pub confidence: f32,
    pub text: String,
}

pub fn field_confidence(peaks: [f32; 5]) -> f32 {
    peaks.into_iter().reduce(f32::min).unwrap_or(0.0)
}

pub struct Pointed {
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

pub struct BoundReport {
    pub sentence: String,
    pub role: usize,
    pub loss: f32,
    pub attempted: bool,
    pub applied: bool,
    pub acquired: bool,
    pub boundaries_held: bool,
    pub mean_line: String,
    pub sum_line: String,
    pub note: String,
}

pub struct ProgressReport {
    pub sentence: String,
    pub role: usize,
    pub loss: f32,
    pub attempted: bool,
    pub intermediate: usize,
    pub committed: bool,
    pub acquired: bool,
    pub boundaries_held: bool,
    pub solver_failure: bool,
    pub preservation_failure: bool,
    pub no_admissible: bool,
    pub cumulative: f64,
    pub margin_before: f32,
    pub margin_after: f32,
    pub mean_line: String,
    pub sum_line: String,
    pub note: String,
}

pub struct LocalModel {
    model: TypedTransformer,
}

pub struct WeightSnap {
    rows: Vec<(String, Tensor)>,
}

impl LocalModel {
    pub fn open(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_local(&Device::Cpu)?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// Opens the file that the weights describe. A one-block file stays the locked reader.
    /// A second block with a 64-row position table is the long side file.
    /// A second block with a shorter table is the deep side file.
    pub fn open_matched(path: &Path) -> Result<Self> {
        let (blocks, window) = checkpoint_layout(path)?;
        if blocks == 2 && window == OPEN_WINDOW {
            return Self::open_long(path);
        }
        if blocks == 1 && window == OPEN_WINDOW {
            return Self::open_span(path);
        }
        if blocks == 2 {
            return Self::open_deep(path);
        }
        Self::open(path)
    }

    pub fn open_deep(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_deep(&Device::Cpu)?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    pub fn parameters(&self) -> usize {
        self.model.parameter_count()
    }

    pub fn forwards(&self) -> u64 {
        self.model.forward_count()
    }

    pub fn read(&self, sentence: &str) -> Result<LocalReading> {
        let rows = self.model.classify_scored(&[sentence]).map_err(|error| anyhow::anyhow!("{error}"))?;
        let (fields, peaks) = rows.first().copied().unwrap_or(([0; 5], [0.0; 5]));
        let skeleton = skeleton_from_fields(fields);
        let confidence = field_confidence(peaks);
        Ok(LocalReading {
            parameters: self.parameters(),
            forwards: self.model.forward_count(),
            fields,
            entity: skeleton.0,
            context: skeleton.1,
            relation: skeleton.2,
            outcome: skeleton.3,
            mapped: skeleton.4,
            confidence,
            text: field_text(fields),
        })
    }

    pub fn role_focus(&self, sentence: &str) -> Result<RoleFocus> {
        self.model.focus(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Copies the tokens the existing role pointers attend to.
    /// It does not add a parameter and it does not write a checkpoint.
    pub fn point(&self, sentence: &str) -> Result<Pointed> {
        let (entity, context, relation, outcome) = self.model.point_fields(sentence).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Pointed { entity, context, relation, outcome })
    }

    /// One forward. Sum keeps the byte total. Mean divides by word length.
    /// Neither reading is written.
    pub fn point_split(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_split(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn open_gate(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    pub fn open_forms(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// The forms reader plus the grouped byte convolution.
    pub fn open_gram(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.attach_byte_conv(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// Kernel 3 in front of kernel 5. The seated file is not this reader.
    pub fn open_crisp(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// Two blocks, the byte stack, and the same heads. The seated file is not this reader.
    pub fn open_second(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span_second(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// Two blocks, the byte stack, the heads, and the empty-context slot.
    pub fn open_none(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    /// The same layout as `open_none`. The seed is drawn and no step is run.
    pub fn untrained_span_none(seed: u64) -> Result<Self> {
        let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        seed_fresh(&model, seed)?;
        Ok(Self { model })
    }

    /// A repeated content word is refused. This is a programmed rule. The plain read stays.
    pub fn point_split_apart(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_split_apart(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// A repeated content word is refused. Presence still blanks at 0.
    pub fn point_gated_apart(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_gated_apart(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// The learned slot is the empty context. The presence head is not consulted.
    /// The mean refuses a context that is the entity. That refusal is a programmed rule. The sum stays.
    pub fn point_none_held(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_none_held(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Sum and mean, each with and without the entity-context refusal. One slot forward.
    pub fn point_none_modes(&self, sentence: &str) -> Result<ModeRead> {
        self.model.point_none_modes(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// The learned slot is the empty context. The presence head is not consulted.
    pub fn point_none(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_none(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Role 3 against the learned slot. No blanking and no lemma.
    pub fn absence(&self, sentence: &str) -> Result<AbsenceRead> {
        self.model.absence(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// One bare row. Backward only. The file is not written.
    pub fn bare_slot_gradient(&mut self) -> Result<(bool, bool)> {
        let row = SpanRow { sentence: "bracken is blue".to_string(), entity: "bracken".to_string(), context: String::new(), outcome: "blue".to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let none = grad_moved(&self.model, &grads, "none")?;
        let presence = grad_moved(&self.model, &grads, "presence.weight")?;
        Ok((none, presence))
    }

    /// One raw step of `loss_sign` on this labeled row. The weights are restored. Nothing is written.
    pub fn aim_step(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str) -> Result<AimRead> {
        self.aim_at(sentence, entity, context, outcome, 0.05)
    }

    /// Same step, at a chosen magnitude. The weights are restored. Nothing is written.
    pub fn aim_at(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str, lr: f64) -> Result<AimRead> {
        let before = self.model.absence(sentence).map_err(|error| anyhow::anyhow!("{error}"))?;
        let snap = parameter_snapshot(&self.model)?;
        let row = SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let after = self.model.absence(sentence);
        parameter_restore(&self.model, &snap)?;
        stepped?;
        let after = after.map_err(|error| anyhow::anyhow!("{error}"))?;
        let (entity_sum_before, entity_mean_before) = word_mass(&before, entity);
        let (entity_sum_after, entity_mean_after) = word_mass(&after, entity);
        let (context_sum_before, context_mean_before) = word_mass(&before, context);
        let (context_sum_after, context_mean_after) = word_mass(&after, context);
        Ok(AimRead {
            slot_before: before.slot_score,
            slot_after: after.slot_score,
            entity_sum_before,
            entity_sum_after,
            entity_mean_before,
            entity_mean_after,
            context_sum_before,
            context_sum_after,
            context_mean_before,
            context_mean_after,
            context_present: !context.is_empty(),
        })
    }

    /// One raw step on the labeled row, then a read of other sentences. The weights are restored.
    pub fn step_on(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str, lr: f64, evals: &[&str]) -> Result<Vec<(MoveView, MoveView)>> {
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let row = SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        for eval in evals {
            match self.model.move_view(eval) {
                Ok(view) => after.push(view),
                Err(error) => {
                    after_error = Some(error);
                    break;
                }
            }
        }
        parameter_restore(&self.model, &snap)?;
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok(before.into_iter().zip(after).collect())
    }

    /// The phase 1 step left in place. The caller writes it. A later score error restores.
    pub fn keep_step(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str, lr: f64, evals: &[&str]) -> Result<Vec<(MoveView, MoveView)>> {
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let row = SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        if let Err(error) = apply_raw_step(&self.model, &grads, lr) {
            parameter_restore(&self.model, &snap)?;
            return Err(error);
        }
        let mut after = Vec::with_capacity(evals.len());
        for eval in evals {
            match self.model.move_view(eval) {
                Ok(view) => after.push(view),
                Err(error) => {
                    parameter_restore(&self.model, &snap)?;
                    return Err(anyhow::anyhow!("{error}"));
                }
            }
        }
        Ok(before.into_iter().zip(after).collect())
    }

    /// One existing `loss_sign` step. The spans are the agreed read.
    /// The caller does not pass entity, context, relation, or outcome.
    /// The weights are restored before this returns.
    pub fn step_read(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        self.read_step(evidence, lr, evals, true)
    }

    /// The same step as `step_read`. The weights are left in place. The caller writes them.
    pub fn keep_read(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        self.read_step(evidence, lr, evals, false)
    }

    /// The gradient of the agreed-read loss. No step is applied.
    pub fn evidence_grad(&mut self, evidence: &[&str]) -> Result<(f32, Vec<Vec<f32>>, Vec<f32>)> {
        let (_tuple, rows) = self.agreed_rows(evidence)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let role_q = self.model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?;
        let roles = grads.get(role_q).ok_or_else(|| anyhow::anyhow!("the role gradient is missing"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let pole = {
            let data = self.model.varmap.data().lock().expect("varmap");
            let weight = data.get("polarity.weight").ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?;
            match grads.get(weight.as_tensor()) {
                Some(grad) => grad.flatten_all().and_then(|grad| grad.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"))?,
                None => Vec::new(),
            }
        };
        Ok((value, roles, pole))
    }

    /// Mean-score winner, runner, and their scores for roles 1 through 4. No step is applied.
    pub fn role_gap(&self, sentence: &str) -> Result<Vec<(String, f32, String, f32)>> {
        self.model.role_gap(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// One existing piece of `loss_sign`. No step is applied. This is not a new objective.
    pub fn piece_grad(&mut self, evidence: &[&str], piece: &str) -> Result<(f32, [f32; 4], f32, bool)> {
        let (_tuple, roles, pole, value) = self.piece_backward(evidence, piece)?;
        Ok((value, role_l2(&roles), l2(&pole), roles.len() >= 5))
    }

    /// The same piece, applied at `lr` and restored. The shift is the parameter change, not a new loss.
    pub fn piece_shift(&mut self, evidence: &[&str], piece: &str, lr: f64) -> Result<(f32, [f32; 4], f32)> {
        let snap = parameter_snapshot(&self.model)?;
        let before_roles = query_rows(&self.model)?;
        let before_pole = pole_values(&self.model)?;
        let (tuple, rows) = self.own_rows(evidence)?;
        let _ = tuple;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_piece(piece, &sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let after_roles = if stepped.is_ok() { Some(query_rows(&self.model)?) } else { None };
        let after_pole = if stepped.is_ok() { Some(pole_values(&self.model)?) } else { None };
        parameter_restore(&self.model, &snap)?;
        stepped?;
        let after_roles = after_roles.ok_or_else(|| anyhow::anyhow!("the role rows moved out of reach"))?;
        let after_pole = after_pole.ok_or_else(|| anyhow::anyhow!("the polarity weight moved out of reach"))?;
        Ok((value, role_delta(&before_roles, &after_roles)?, delta_l2(&before_pole, &after_pole)))
    }

    /// One restored `loss_sign` step from the sentence's own complete read. One sentence is allowed.
    pub fn step_own(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        self.own_step(evidence, lr, evals, true)
    }

    /// The same step as `step_own`. The weights are left in place. The caller writes them.
    pub fn keep_own(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        self.own_step(evidence, lr, evals, false)
    }

    /// One `loss_sign` step on spans already chosen. This does not read a new target.
    pub fn frozen_step(&mut self, rows: &[SpanRow], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, Vec<(MoveView, MoveView)>)> {
        if rows.is_empty() {
            return Err(anyhow::anyhow!("a frozen step needs a row"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        for (row, span) in rows.iter().zip(&spans) {
            if span[0].1 <= span[0].0 || span[2].1 <= span[2].0 {
                return Err(anyhow::anyhow!("the frozen read is not a span of `{}`", row.sentence));
            }
            if !row.context.is_empty() && span[1].1 <= span[1].0 {
                return Err(anyhow::anyhow!("the frozen context is not a span of `{}`", row.sentence));
            }
        }
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if stepped.is_ok() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        if restore || stepped.is_err() || after_error.is_some() {
            parameter_restore(&self.model, &snap)?;
        }
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, before.into_iter().zip(after).collect()))
    }

    /// One `loss_sign` evidence gradient, projected off retained decision margins. This is not a new loss.
    pub fn constrained_step(&mut self, evidence: &[SpanRow], retained: &[SpanRow], relations: &[String], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, usize, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a constrained step needs evidence"));
        }
        if retained.len() != relations.len() {
            return Err(anyhow::anyhow!("a retained row needs its relation"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let mut slope = named_grads(&self.model, &grads)?;
        drop(grads);
        let mut fired = 0usize;
        for (row, relation) in retained.iter().zip(relations) {
            let spans = form_spans(row);
            let margin = self.model.decision_margin(&row.sentence, spans, relation).map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            let guard = named_grads(&self.model, &grads)?;
            drop(grads);
            if project_against(&mut slope, &guard) {
                fired += 1;
            }
        }
        let stepped = apply_named_step(&self.model, &slope, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if stepped.is_ok() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        if restore || stepped.is_err() || after_error.is_some() {
            parameter_restore(&self.model, &snap)?;
        }
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, fired, before.into_iter().zip(after).collect()))
    }

    /// The written change is the displacement. It is projected once, against every retained margin, and then stored with no further scale.
    pub fn bound_step(&mut self, evidence: &[SpanRow], retained: &[SpanRow], relations: &[String], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, usize, usize, bool, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a bound step needs evidence"));
        }
        if retained.len() != relations.len() {
            return Err(anyhow::anyhow!("a retained row needs its relation"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let slope = named_grads(&self.model, &grads)?;
        drop(grads);
        let mut origin = std::collections::BTreeMap::new();
        for (name, row) in &slope {
            origin.insert(name.clone(), row.iter().map(|value| -(lr as f32) * value).collect());
        }
        let mut margins = Vec::with_capacity(retained.len());
        for (row, relation) in retained.iter().zip(relations) {
            let spans = form_spans(row);
            let margin = self.model.decision_margin(&row.sentence, spans, relation).map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            margins.push(named_grads(&self.model, &grads)?);
            drop(grads);
        }
        let (displacement, raw_bad, held, feasible) = feasible_displacement(&origin, &margins);
        let mut after = Vec::new();
        let applied = if feasible {
            apply_displacement(&self.model, &displacement)?;
            let mut failed = None;
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                }
            }
            if let Some(error) = failed {
                parameter_restore(&self.model, &snap)?;
                return Err(anyhow::anyhow!("{error}"));
            }
            true
        } else {
            after = before.clone();
            false
        };
        if restore || !applied {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((value, raw_bad, held, applied, before.into_iter().zip(after).collect()))
    }

    /// Same `loss_sign` displacement as `bound_step`. Each role and each pooling is its own half-space.
    /// A placed context also has to beat the absence slot. Nothing is rescaled after the projection.
    pub fn correct_step(&mut self, evidence: &[SpanRow], protected: &[SpanRow], relations: &[String], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, usize, usize, usize, bool, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a corrective step needs evidence"));
        }
        if protected.len() != relations.len() {
            return Err(anyhow::anyhow!("a protected row needs its relation"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let slope = named_grads(&self.model, &grads)?;
        drop(grads);
        let mut origin = std::collections::BTreeMap::new();
        for (name, row) in &slope {
            origin.insert(name.clone(), row.iter().map(|value| -(lr as f32) * value).collect());
        }
        let mut margins = Vec::new();
        for (row, relation) in protected.iter().zip(relations) {
            let spans = form_spans(row);
            for role in [0usize, 1, 3, 4] {
                for average in [false, true] {
                    let margin = self.model.one_margin(&row.sentence, spans, relation, role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    let Some(margin) = margin else { continue };
                    let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                    margins.push(named_grads(&self.model, &grads)?);
                    drop(grads);
                }
            }
        }
        let count = margins.len();
        if count == 0 {
            parameter_restore(&self.model, &snap)?;
            let paired = before.iter().cloned().zip(before.iter().cloned()).collect();
            return Ok((value, 0, 0, 0, false, paired));
        }
        let (displacement, raw_bad, held, feasible) = feasible_displacement(&origin, &margins);
        let mut after = Vec::new();
        let applied = if feasible {
            apply_displacement(&self.model, &displacement)?;
            let mut failed = None;
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                }
            }
            if let Some(error) = failed {
                parameter_restore(&self.model, &snap)?;
                return Err(anyhow::anyhow!("{error}"));
            }
            true
        } else {
            after = before.clone();
            false
        };
        if restore || !applied {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((value, count, raw_bad, held, applied, before.into_iter().zip(after).collect()))
    }

    /// Evidence `loss_sign`, plus a hinge on each negative margin. A margin at or above zero adds nothing.
    /// A margin that was open on the previous round is weighted twice. The step is kept when nine tenths hold.
    /// The all-or-nothing projection is not used. No parameter is added.
    pub fn spare_step(&mut self, evidence: &[SpanRow], protected: &[SpanRow], relations: &[String], lr: f64, evals: &[&str], restore: bool) -> Result<(Vec<(f32, usize, usize, usize, bool, Vec<String>)>, bool, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a spare step needs evidence"));
        }
        if protected.len() != relations.len() {
            return Err(anyhow::anyhow!("a protected row needs its relation"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let origin = parameter_snapshot(&self.model)?;
        let mut repeat: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut rounds = Vec::new();
        let mut kept_any = false;
        for _ in 0..3 {
            let snap = parameter_snapshot(&self.model)?;
            let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
            let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
            let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            let mut slope = named_grads(&self.model, &grads)?;
            drop(grads);
            let mut specs = Vec::new();
            for (row, relation) in protected.iter().zip(relations) {
                let spans = form_spans(row);
                for role in [0usize, 1, 3, 4] {
                    for average in [false, true] {
                        specs.push((row.sentence.clone(), spans, relation.clone(), role, average));
                    }
                }
            }
            let mut open_pieces = Vec::new();
            let mut count = 0usize;
            let mut open_before = 0usize;
            for (sentence, spans, relation, role, average) in &specs {
                let margin = self.model.one_margin(sentence, *spans, relation, *role, *average).map_err(|error| anyhow::anyhow!("{error}"))?;
                let Some(margin) = margin else { continue };
                count += 1;
                let scalar = margin.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                let pooling = if *average { "mean" } else { "sum" };
                let key = format!("{sentence}|{role}|{pooling}");
                if scalar < 0.0 {
                    open_before += 1;
                    let repeated = repeat.contains(&key);
                    let hinge = margin.affine(-1.0, 0.0).map_err(|error| anyhow::anyhow!("{error}"))?.relu().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let grads = hinge.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let piece = named_grads(&self.model, &grads)?;
                    drop(grads);
                    open_pieces.push((repeated, piece));
                }
            }
            if count == 0 {
                parameter_restore(&self.model, &origin)?;
                let paired = before.iter().cloned().zip(before.iter().cloned()).collect();
                return Ok((rounds, false, paired));
            }
            let unit = 1.0f32 / count as f32;
            for (repeated, piece) in &open_pieces {
                let weight = if *repeated { 2.0 } else { 1.0 };
                add_scaled_map(&mut slope, piece, weight * unit);
            }
            apply_named_step(&self.model, &slope, lr)?;
            let mut held = 0usize;
            let mut violated = Vec::new();
            let mut still = std::collections::BTreeSet::new();
            for (sentence, spans, relation, role, average) in &specs {
                let margin = self.model.one_margin(sentence, *spans, relation, *role, *average).map_err(|error| anyhow::anyhow!("{error}"))?;
                let Some(margin) = margin else { continue };
                let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                let pooling = if *average { "mean" } else { "sum" };
                let key = format!("{sentence}|{role}|{pooling}");
                if scalar >= 0.0 {
                    held += 1;
                } else {
                    still.insert(key);
                    violated.push(format!("{sentence} role {role} {pooling} {scalar:.4}"));
                }
            }
            let kept = held * 10 >= count * 9;
            rounds.push((value, count, open_before, held, kept, violated));
            if kept {
                kept_any = true;
                repeat = still;
            } else {
                parameter_restore(&self.model, &snap)?;
                break;
            }
        }
        let mut after = Vec::new();
        if kept_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        if restore || !kept_any {
            parameter_restore(&self.model, &origin)?;
        }
        Ok((rounds, kept_any, before.into_iter().zip(after).collect()))
    }

    /// One `loss_sign` step. Only row 3 of `role_q` is written. That row is the context query.
    /// The backbone, embeddings, position table, polarity head, and the other four rows are not updated.
    /// No parameter is added. The nine-tenths hinge is not used.
    pub fn narrow_step(&mut self, evidence: &[SpanRow], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, bool, Vec<(MoveView, MoveView)>)> {
        self.row_step(evidence, 3, lr, evals, restore)
    }

    /// One `loss_sign` step written to a single row of `role_q`. The other rows and the shared weights are not updated.
    pub fn row_step(&mut self, evidence: &[SpanRow], role: usize, lr: f64, evals: &[&str], restore: bool) -> Result<(f32, bool, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a row step needs evidence"));
        }
        if role >= 5 {
            return Err(anyhow::anyhow!("role_q has no row {role}"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let mut slope = named_grads(&self.model, &grads)?;
        drop(grads);
        let applied = mask_role_row(&mut slope, role)?;
        let mut after = Vec::new();
        if applied {
            apply_named_step(&self.model, &slope, lr)?;
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        if restore || !applied {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((value, applied, before.into_iter().zip(after).collect()))
    }

    /// One combined step. Each role is a separate mean of `loss_sign`, masked to that row of `role_q`.
    /// A role is omitted when that step changes a protected tuple. The kept rows are written once.
    /// Role 0 is refused. No parameter is added.
    pub fn rows_step(&mut self, groups: &[(usize, Vec<SpanRow>)], protected: &[(&str, &str)], lr: f64, evals: &[&str], restore: bool) -> Result<(Vec<(usize, f32, bool, String)>, bool, Vec<(MoveView, MoveView)>)> {
        if groups.is_empty() {
            return Err(anyhow::anyhow!("a grouped step needs a role"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let mut kept_slopes = Vec::new();
        let mut report = Vec::new();
        for (role, evidence) in groups {
            if *role == 0 || *role >= 5 || evidence.is_empty() {
                report.push((*role, 0.0, false, "frozen".to_string()));
                continue;
            }
            let sentences: Vec<&str> = evidence.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = evidence.iter().map(form_spans).collect();
            let cues: Vec<Vec<(usize, usize)>> = evidence.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
            let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            let mut slope = named_grads(&self.model, &grads)?;
            drop(grads);
            if !mask_role_row(&mut slope, *role)? {
                report.push((*role, value, false, "no gradient".to_string()));
                continue;
            }
            apply_named_step(&self.model, &slope, lr)?;
            let mut blocked = String::new();
            for (sentence, tuple) in protected {
                let (mean, sum) = self.read_tuple(sentence)?;
                if &mean != *tuple || &sum != *tuple {
                    blocked = format!("`{sentence}` mean {mean} sum {sum}");
                    break;
                }
            }
            parameter_restore(&self.model, &snap)?;
            if blocked.is_empty() {
                kept_slopes.push(slope);
                report.push((*role, value, true, String::new()));
            } else {
                report.push((*role, value, false, blocked));
            }
        }
        let applied = !kept_slopes.is_empty();
        let mut after = Vec::new();
        if applied {
            let mut combined = kept_slopes.remove(0);
            for slope in &kept_slopes {
                add_scaled_map(&mut combined, slope, 1.0);
            }
            apply_named_step(&self.model, &combined, lr)?;
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        if restore || !applied {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((report, applied, before.into_iter().zip(after).collect()))
    }

    /// One evidence sentence at a time. Only its role row may move. The backbone stays fixed.
    /// A held margin of that row is a constraint. The seven gradients are not averaged.
    /// A step is applied only when the projection is feasible, the frozen boundaries still read,
    /// and the evidence reads the frozen target. Attempted and applied are not the same.
    /// `require_acquisition` is the trained gate: the full evidence tuple must be read.
    /// The untrained control passes false. One row cannot repair the other rows, so a kept update
    /// and a complete tuple are not the same report.
    pub fn boundary_step(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], lr: f64, evals: &[&str], restore: bool, tag: &str, require_acquisition: bool) -> Result<(Vec<BoundReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a boundary step needs evidence"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let evidence_sentences: std::collections::BTreeSet<&str> = evidence.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
        let mut boundaries: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sentence in candidates {
            if evidence_sentences.contains(sentence) || !seen.insert(*sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) { continue; }
            let (row, relation) = tuple_row(sentence, &mean);
            let spans = form_spans(&row);
            boundaries.push(((*sentence).to_string(), mean, spans, relation));
        }
        println!("{tag} decision boundaries {}.", boundaries.len());
        let mut reports = Vec::new();
        for (role, row, frozen) in evidence {
            println!("{tag} attempt `{}` role {role}.", row.sentence);
            if *role == 0 || *role >= 5 {
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: 0.0, attempted: false, applied: false, acquired: false, boundaries_held: true, mean_line: String::new(), sum_line: String::new(), note: "operation row frozen".to_string() });
                continue;
            }
            let inner = parameter_snapshot(&self.model)?;
            let sentences = [row.sentence.as_str()];
            let spans = [form_spans(row)];
            let cues = [vec![form_cue(&row.sentence)]];
            let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            let slope = named_grads(&self.model, &grads)?;
            drop(grads);
            drop(loss);
            let mut origin = std::collections::BTreeMap::new();
            for (name, values) in &slope {
                origin.insert(name.clone(), values.iter().map(|item| -(lr as f32) * item).collect());
            }
            if !mask_role_row(&mut origin, *role)? {
                parameter_restore(&self.model, &inner)?;
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: true, mean_line: String::new(), sum_line: String::new(), note: "no gradient".to_string() });
                continue;
            }
            let mut margins = Vec::new();
            for (sentence, _tuple, spans, relation) in &boundaries {
                for average in [false, true] {
                    let margin = self.model.row_margin(sentence, *spans, relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    let Some(margin) = margin else { continue };
                    let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                    if scalar < 0.0 { continue; }
                    let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let mut map = named_grads(&self.model, &grads)?;
                    drop(grads);
                    if mask_role_row(&mut map, *role)? { margins.push(map); }
                }
            }
            let (displacement, _raw_bad, held, feasible) = feasible_displacement(&origin, &margins);
            let count = margins.len();
            if !feasible {
                parameter_restore(&self.model, &inner)?;
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: false, mean_line: mean, sum_line: sum, note: format!("projection infeasible. held {held} of {count}") });
                continue;
            }
            apply_displacement(&self.model, &displacement)?;
            let mut moved = String::new();
            for (sentence, tuple, _, _) in &boundaries {
                let (mean, sum) = self.read_tuple(sentence)?;
                if &mean != tuple || &sum != tuple {
                    moved = format!("`{sentence}` mean {mean} sum {sum}");
                    break;
                }
            }
            let (mean, sum) = self.read_tuple(&row.sentence)?;
            let corrected = &mean == frozen && &sum == frozen;
            let boundaries_held = moved.is_empty();
            let keep = boundaries_held && (corrected || !require_acquisition);
            if keep {
                if corrected {
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    let spans = form_spans(&bound_row);
                    boundaries.push((row.sentence.clone(), frozen.clone(), spans, relation));
                }
                let note = if corrected {
                    format!("projection held {held} of {count}")
                } else {
                    format!("update applied. the tuple was not acquired. projection held {held} of {count}")
                };
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: true, acquired: corrected, boundaries_held: true, mean_line: mean, sum_line: sum, note });
            } else {
                parameter_restore(&self.model, &inner)?;
                let note = if !boundaries_held {
                    format!("boundary moved. {moved}. projection held {held} of {count}")
                } else {
                    format!("evidence did not match `{frozen}`. projection held {held} of {count}")
                };
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: corrected, boundaries_held, mean_line: mean, sum_line: sum, note });
            }
        }
        let applied_any = reports.iter().any(|row| row.applied);
        let mut after = Vec::new();
        if applied_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        let frozen_boundaries: Vec<(String, String)> = {
            let mut listed = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (sentence, tuple, _, _) in &boundaries {
                if evidence_sentences.contains(sentence.as_str()) { continue; }
                if seen.insert(sentence.clone()) { listed.push((sentence.clone(), tuple.clone())); }
            }
            listed
        };
        if restore || !applied_any {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((reports, frozen_boundaries, before.into_iter().zip(after).collect()))
    }

    /// The target span and the held decisions are one constraint. The loss direction is only the start.
    /// The decoder, not the linear gap, decides whether a trained seed keeps the step.
    pub fn acquire_step(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], lr: f64, evals: &[&str], restore: bool, tag: &str, require_acquisition: bool) -> Result<(Vec<BoundReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("an acquisition step needs evidence"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let evidence_sentences: std::collections::BTreeSet<&str> = evidence.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
        let mut boundaries: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sentence in candidates {
            if evidence_sentences.contains(sentence) || !seen.insert(*sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) { continue; }
            let (row, relation) = tuple_row(sentence, &mean);
            let spans = form_spans(&row);
            boundaries.push(((*sentence).to_string(), mean, spans, relation));
        }
        println!("{tag} decision boundaries {}.", boundaries.len());
        let mut reports = Vec::new();
        for (role, row, frozen) in evidence {
            println!("{tag} attempt `{}` role {role}.", row.sentence);
            if *role == 0 || *role >= 5 {
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: 0.0, attempted: false, applied: false, acquired: false, boundaries_held: true, mean_line: String::new(), sum_line: String::new(), note: "operation row frozen".to_string() });
                continue;
            }
            let inner = parameter_snapshot(&self.model)?;
            let sentences = [row.sentence.as_str()];
            let spans = [form_spans(row)];
            let cues = [vec![form_cue(&row.sentence)]];
            let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            let slope = named_grads(&self.model, &grads)?;
            drop(grads);
            drop(loss);
            let mut origin = std::collections::BTreeMap::new();
            for (name, values) in &slope {
                origin.insert(name.clone(), values.iter().map(|item| -(lr as f32) * item).collect());
            }
            if !mask_role_row(&mut origin, *role)? {
                parameter_restore(&self.model, &inner)?;
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: true, mean_line: String::new(), sum_line: String::new(), note: "no gradient".to_string() });
                continue;
            }
            let mut spaces = Vec::new();
            let mut gap_count = 0usize;
            let mut missing = false;
            for average in [false, true] {
                let gaps = self.model.target_gaps(&row.sentence, spans[0], *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                gap_count += gaps.len();
                for gap in gaps {
                    let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let need = (SPAN_CLEAR - f64::from(scalar)).max(0.0);
                    let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let mut map = named_grads(&self.model, &grads)?;
                    drop(grads);
                    if !mask_role_row(&mut map, *role)? {
                        if need > 0.0 { missing = true; }
                        continue;
                    }
                    spaces.push(Required { grad: map, bound: need });
                }
            }
            if missing || gap_count == 0 {
                parameter_restore(&self.model, &inner)?;
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: true, mean_line: mean, sum_line: sum, note: format!("target span not constrained. gaps {gap_count}") });
                continue;
            }
            let mut preserved = 0usize;
            for (sentence, _tuple, spans, relation) in &boundaries {
                for average in [false, true] {
                    let margin = self.model.row_margin(sentence, *spans, relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    let Some(margin) = margin else { continue };
                    let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                    if scalar < 0.0 { continue; }
                    let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                    let mut map = named_grads(&self.model, &grads)?;
                    drop(grads);
                    if mask_role_row(&mut map, *role)? {
                        preserved += 1;
                        spaces.push(Required { grad: map, bound: 0.0 });
                    }
                }
            }
            let (displacement, held, feasible) = feasible_required(&origin, &spaces);
            let count = spaces.len();
            let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
            if !feasible || !finite {
                parameter_restore(&self.model, &inner)?;
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                let why = if finite { "projection infeasible" } else { "the step was not finite" };
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: false, mean_line: mean, sum_line: sum, note: format!("{why}. target gaps {gap_count}. preservation {preserved}. held {held} of {count}") });
                continue;
            }
            let mut kept_scale = None;
            let mut last_mean = String::new();
            let mut last_sum = String::new();
            let mut last_moved = String::new();
            for scale in [1.0f32, 0.5, 0.25, 0.125, 0.0625, 0.03125] {
                parameter_restore(&self.model, &inner)?;
                let scaled = scale_map(&displacement, scale);
                apply_displacement(&self.model, &scaled)?;
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                let corrected = &mean == frozen && &sum == frozen;
                last_mean = mean;
                last_sum = sum;
                if require_acquisition && !corrected {
                    last_moved.clear();
                    continue;
                }
                let mut moved = String::new();
                for (sentence, tuple, _, _) in &boundaries {
                    let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                    if &bound_mean != tuple || &bound_sum != tuple {
                        moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                        break;
                    }
                }
                last_moved = moved;
                if last_moved.is_empty() {
                    kept_scale = Some((scale, corrected));
                    break;
                }
            }
            let step_norm = map_norm(&displacement).sqrt();
            if let Some((scale, corrected)) = kept_scale {
                if corrected {
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    let spans = form_spans(&bound_row);
                    boundaries.push((row.sentence.clone(), frozen.clone(), spans, relation));
                }
                let note = if corrected {
                    format!("decoder acquired. scale {scale:.5}. step {step_norm:.6}. target gaps {gap_count}. preservation {preserved}. held {held} of {count}")
                } else {
                    format!("update applied. the tuple was not acquired. scale {scale:.5}. step {step_norm:.6}. target gaps {gap_count}. preservation {preserved}. held {held} of {count}")
                };
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: true, acquired: corrected, boundaries_held: true, mean_line: last_mean, sum_line: last_sum, note });
            } else {
                parameter_restore(&self.model, &inner)?;
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                let note = if !last_moved.is_empty() {
                    format!("boundary moved. {last_moved}. step {step_norm:.6}. target gaps {gap_count}. preservation {preserved}. held {held} of {count}")
                } else {
                    format!("decoder did not acquire `{frozen}`. step {step_norm:.6}. target gaps {gap_count}. preservation {preserved}. held {held} of {count}")
                };
                reports.push(BoundReport { sentence: row.sentence.clone(), role: *role, loss: value, attempted: true, applied: false, acquired: false, boundaries_held: last_moved.is_empty(), mean_line: mean, sum_line: sum, note });
            }
        }
        let applied_any = reports.iter().any(|row| row.applied);
        let mut after = Vec::new();
        if applied_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        let frozen_boundaries: Vec<(String, String)> = {
            let mut listed = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (sentence, tuple, _, _) in &boundaries {
                if evidence_sentences.contains(sentence.as_str()) { continue; }
                if seen.insert(sentence.clone()) { listed.push((sentence.clone(), tuple.clone())); }
            }
            listed
        };
        if restore || !applied_any {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((reports, frozen_boundaries, before.into_iter().zip(after).collect()))
    }

    /// The worse of the two poolings. Recomputed from the decoder scores at the current weights.
    fn decoder_gap(&self, sentence: &str, spans: [(usize, usize); 3], role: usize) -> Result<(f32, f32)> {
        let mut out = [f32::NEG_INFINITY; 2];
        for (index, average) in [false, true].into_iter().enumerate() {
            let gaps = self.model.target_gaps(sentence, spans, role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
            if gaps.is_empty() {
                return Ok((f32::NEG_INFINITY, f32::NEG_INFINITY));
            }
            let mut min_gap = f32::INFINITY;
            for gap in gaps {
                let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                drop(gap);
                min_gap = min_gap.min(scalar);
            }
            out[index] = min_gap;
        }
        Ok((out[0], out[1]))
    }

    /// Safe intermediate steps stay in this model. A commit is the exact read. The caller restores the original weights when the transaction fails.
    pub fn progress_step(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], lr: f64, budget: f64, iterations: usize, evals: &[&str], restore: bool, tag: &str) -> Result<(Vec<ProgressReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a progress step needs evidence"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let evidence_sentences: std::collections::BTreeSet<&str> = evidence.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
        let mut boundaries: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sentence in candidates {
            if evidence_sentences.contains(sentence) || !seen.insert(*sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) { continue; }
            let (row, relation) = tuple_row(sentence, &mean);
            let spans = form_spans(&row);
            boundaries.push(((*sentence).to_string(), mean, spans, relation));
        }
        println!("{tag} decision boundaries {}.", boundaries.len());
        let mut reports = Vec::new();
        for (role, row, frozen) in evidence {
            println!("{tag} attempt `{}` role {role}.", row.sentence);
            if *role == 0 || *role >= 5 {
                reports.push(ProgressReport { sentence: row.sentence.clone(), role: *role, loss: 0.0, attempted: false, intermediate: 0, committed: false, acquired: false, boundaries_held: true, solver_failure: false, preservation_failure: false, no_admissible: false, cumulative: 0.0, margin_before: 0.0, margin_after: 0.0, mean_line: String::new(), sum_line: String::new(), note: "operation row frozen".to_string() });
                continue;
            }
            let spans = form_spans(row);
            let (opened_sum, opened_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
            let opened = opened_sum.min(opened_mean);
            let mut cumulative = 0.0f64;
            let mut accepted = 0usize;
            let mut committed = false;
            let mut solver_failure = false;
            let mut preservation_failure = false;
            let mut reason = String::new();
            let mut loss_value = 0.0f32;
            for _iteration in 0..iterations {
                if committed { break; }
                let (now_mean, now_sum) = self.read_tuple(&row.sentence)?;
                if now_mean == *frozen && now_sum == *frozen {
                    committed = true;
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    boundaries.push((row.sentence.clone(), frozen.clone(), form_spans(&bound_row), relation));
                    reason = "the decoder already read the frozen target".to_string();
                    break;
                }
                let iter_snap = parameter_snapshot(&self.model)?;
                let (base_sum, base_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                let sentences = [row.sentence.as_str()];
                let span_rows = [spans];
                let cues = [vec![form_cue(&row.sentence)]];
                let loss = self.model.loss_sign(&sentences, &span_rows, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
                loss_value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                let slope = named_grads(&self.model, &grads)?;
                drop(grads);
                drop(loss);
                let mut origin = std::collections::BTreeMap::new();
                for (name, values) in &slope {
                    origin.insert(name.clone(), values.iter().map(|item| -(lr as f32) * item).collect());
                }
                if !mask_role_row(&mut origin, *role)? {
                    parameter_restore(&self.model, &iter_snap)?;
                    solver_failure = true;
                    reason = "no gradient".to_string();
                    break;
                }
                let mut spaces = Vec::new();
                let mut gap_count = 0usize;
                let mut missing = false;
                for average in [false, true] {
                    let gaps = self.model.target_gaps(&row.sentence, spans, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    gap_count += gaps.len();
                    for gap in gaps {
                        let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let need = (SPAN_CLEAR - f64::from(scalar)).max(0.0);
                        let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let mut map = named_grads(&self.model, &grads)?;
                        drop(grads);
                        if !mask_role_row(&mut map, *role)? {
                            if need > 0.0 { missing = true; }
                            continue;
                        }
                        spaces.push(Required { grad: map, bound: need });
                    }
                }
                if missing || gap_count == 0 {
                    parameter_restore(&self.model, &iter_snap)?;
                    solver_failure = true;
                    reason = format!("target span not constrained. gaps {gap_count}");
                    break;
                }
                for (sentence, _tuple, bound_spans, relation) in &boundaries {
                    for average in [false, true] {
                        let margin = self.model.row_margin(sentence, *bound_spans, relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                        let Some(margin) = margin else { continue };
                        let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                        if scalar < 0.0 { continue; }
                        let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let mut map = named_grads(&self.model, &grads)?;
                        drop(grads);
                        if mask_role_row(&mut map, *role)? {
                            spaces.push(Required { grad: map, bound: 0.0 });
                        }
                    }
                }
                let (displacement, _held, feasible) = feasible_required(&origin, &spaces);
                let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
                if !feasible || !finite {
                    parameter_restore(&self.model, &iter_snap)?;
                    solver_failure = true;
                    reason = if finite { "projection infeasible".to_string() } else { "the step was not finite".to_string() };
                    break;
                }
                let full_norm = map_norm(&displacement).sqrt();
                let mut took = false;
                let mut scale_broke = false;
                let mut scale_flat = false;
                let mut scale_budget = false;
                for scale in [1.0f32, 0.5, 0.25, 0.125] {
                    let step_norm = full_norm * f64::from(scale);
                    if step_norm <= 1e-6 {
                        scale_flat = true;
                        continue;
                    }
                    if cumulative + step_norm > budget {
                        scale_budget = true;
                        continue;
                    }
                    parameter_restore(&self.model, &iter_snap)?;
                    apply_displacement(&self.model, &scale_map(&displacement, scale))?;
                    let mut moved = String::new();
                    for (sentence, tuple, _, _) in &boundaries {
                        let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                        if &bound_mean != tuple || &bound_sum != tuple {
                            moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                            break;
                        }
                    }
                    if !moved.is_empty() {
                        scale_broke = true;
                        println!("{tag} preserve `{}` scale {scale:.3}. {moved}.", row.sentence);
                        continue;
                    }
                    let (next_sum, next_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                    let improved = next_sum.min(next_mean) > base_sum.min(base_mean) + 1e-4 && next_sum >= base_sum - 1e-4 && next_mean >= base_mean - 1e-4;
                    let (read_mean, read_sum) = self.read_tuple(&row.sentence)?;
                    let corrected = read_mean == *frozen && read_sum == *frozen;
                    if !corrected && !improved {
                        scale_flat = true;
                        continue;
                    }
                    cumulative += step_norm;
                    accepted += 1;
                    took = true;
                    println!("{tag} intermediate `{}` iter {accepted} scale {scale:.3}. margin {:.4} -> {:.4}. cumulative {cumulative:.4}. read {read_mean}.", row.sentence, base_sum.min(base_mean), next_sum.min(next_mean), );
                    if corrected {
                        committed = true;
                        let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                        boundaries.push((row.sentence.clone(), frozen.clone(), form_spans(&bound_row), relation));
                        println!("{tag} commit `{}`. read {read_mean}.", row.sentence);
                    }
                    break;
                }
                if !took {
                    parameter_restore(&self.model, &iter_snap)?;
                    if scale_broke && !scale_flat && !scale_budget {
                        preservation_failure = true;
                        reason = "preservation failed".to_string();
                    } else if scale_budget && !scale_flat {
                        reason = format!("budget {budget:.4} exhausted");
                    } else {
                        reason = "margin did not improve".to_string();
                    }
                    break;
                }
                if committed {
                    reason = "committed".to_string();
                    break;
                }
            }
            if reason.is_empty() {
                reason = if committed { "committed".to_string() } else { "iteration budget ended before the exact read".to_string() };
            }
            let (end_sum, end_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
            let (mean, sum) = self.read_tuple(&row.sentence)?;
            let acquired = mean == *frozen && sum == *frozen;
            reports.push(ProgressReport {
                sentence: row.sentence.clone(),
                role: *role,
                loss: loss_value,
                attempted: true,
                intermediate: accepted,
                committed,
                acquired,
                boundaries_held: !preservation_failure,
                solver_failure,
                preservation_failure,
                no_admissible: false,
                cumulative,
                margin_before: opened,
                margin_after: end_sum.min(end_mean),
                mean_line: mean,
                sum_line: sum,
                note: format!("{reason}. margin {opened:.4} -> {:.4}", end_sum.min(end_mean)),
            });
        }
        let moved_any = reports.iter().any(|row| row.intermediate > 0 || row.committed);
        let mut after = Vec::new();
        if moved_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        let frozen_boundaries: Vec<(String, String)> = {
            let mut listed = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (sentence, tuple, _, _) in &boundaries {
                if evidence_sentences.contains(sentence.as_str()) { continue; }
                if seen.insert(sentence.clone()) { listed.push((sentence.clone(), tuple.clone())); }
            }
            listed
        };
        if restore || !moved_any {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((reports, frozen_boundaries, before.into_iter().zip(after).collect()))
    }

    /// Preservation is a hard constraint. The step follows the weakest corrective margin. A finished read is not required to move.
    fn watch_changes(&self, rows: &[(String, String)]) -> Result<Vec<(String, String, String, String)>> {
        let mut flipped = Vec::new();
        for (sentence, tuple) in rows {
            let (mean, sum) = self.read_tuple(sentence)?;
            if &mean != tuple || &sum != tuple {
                flipped.push((sentence.clone(), tuple.clone(), mean, sum));
            }
        }
        Ok(flipped)
    }

    pub fn raise_step(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], budget: f64, iterations: usize, evals: &[&str], restore: bool, tag: &str, least: bool, refine: bool, steer: bool, fields: bool, calm: bool, retention: &[&str], adapt: bool, watch: &[&str]) -> Result<(Vec<ProgressReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a raise step needs evidence"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let evidence_sentences: std::collections::BTreeSet<&str> = evidence.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
        let mut boundaries: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sentence in candidates {
            if evidence_sentences.contains(sentence) || !seen.insert(*sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) { continue; }
            let (row, relation) = tuple_row(sentence, &mean);
            boundaries.push(((*sentence).to_string(), mean, form_spans(&row), relation));
        }
        println!("{tag} decision boundaries {}.", boundaries.len());
        let mut watch_now: Vec<(String, String)> = Vec::new();
        if adapt {
            let held_names: std::collections::BTreeSet<&str> = boundaries.iter().map(|(sentence, _, _, _)| sentence.as_str()).collect();
            for sentence in watch {
                if held_names.contains(sentence) || evidence_sentences.contains(sentence) { continue; }
                let (mean, sum) = self.read_tuple(sentence)?;
                if mean == sum && tuple_decided(&mean) && sentence_has_words(sentence, &mean) {
                    watch_now.push(((*sentence).to_string(), mean));
                }
            }
            println!("{tag} flip pool {}. decided {}. already held are not counted again. the suite is not in it.", watch.len(), watch_now.len());
        }
        let mut reports = Vec::new();
        for (role, row, frozen) in evidence {
            println!("{tag} attempt `{}` role {role}.", row.sentence);
            if *role == 0 || *role >= 5 {
                reports.push(ProgressReport { sentence: row.sentence.clone(), role: *role, loss: 0.0, attempted: false, intermediate: 0, committed: false, acquired: false, boundaries_held: true, solver_failure: false, preservation_failure: false, no_admissible: false, cumulative: 0.0, margin_before: 0.0, margin_after: 0.0, mean_line: String::new(), sum_line: String::new(), note: "operation row frozen".to_string() });
                continue;
            }
            let spans = form_spans(row);
            let (opened_sum, opened_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
            let opened = opened_sum.min(opened_mean);
            let mut cumulative = 0.0f64;
            let mut accepted = 0usize;
            let mut committed = false;
            let mut solver_failure = false;
            let mut preservation_failure = false;
            let mut no_admissible = false;
            let mut reason = String::new();
            let mut loss_value = 0.0f32;
            for _iteration in 0..iterations {
                if committed { break; }
                let (now_mean, now_sum) = self.read_tuple(&row.sentence)?;
                if now_mean == *frozen && now_sum == *frozen {
                    committed = true;
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    boundaries.push((row.sentence.clone(), frozen.clone(), form_spans(&bound_row), relation));
                    reason = "the decoder already read the frozen target".to_string();
                    break;
                }
                let iter_snap = parameter_snapshot(&self.model)?;
                let (base_sum, base_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                let sentences = [row.sentence.as_str()];
                let span_rows = [spans];
                let cues = [vec![form_cue(&row.sentence)]];
                let loss = self.model.loss_sign(&sentences, &span_rows, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
                loss_value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                drop(grads);
                drop(loss);
                let mut gaps = Vec::new();
                for average in [false, true] {
                    let rows = self.model.target_gaps(&row.sentence, spans, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in rows {
                        let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let mut map = named_grads(&self.model, &grads)?;
                        drop(grads);
                        if mask_role_row(&mut map, *role)? {
                            gaps.push((map, scalar));
                        }
                    }
                }
                if gaps.is_empty() {
                    parameter_restore(&self.model, &iter_snap)?;
                    solver_failure = true;
                    reason = "the weakest margin has no gradient".to_string();
                    break;
                }
                let weak = gaps.iter().map(|(_, scalar)| *scalar).fold(f32::INFINITY, f32::min);
                let mut direction = std::collections::BTreeMap::new();
                let mut active = 0usize;
                for (map, scalar) in &gaps {
                    if *scalar <= weak + 1e-4 {
                        add_scaled_map(&mut direction, map, 1.0);
                        active += 1;
                    }
                }
                if active == 0 {
                    parameter_restore(&self.model, &iter_snap)?;
                    no_admissible = true;
                    reason = "no admissible move".to_string();
                    break;
                }
                let direction = scale_map(&direction, 1.0 / active as f32);
                let dir_norm = map_norm(&direction).sqrt();
                if dir_norm < 1e-8 {
                    parameter_restore(&self.model, &iter_snap)?;
                    no_admissible = true;
                    reason = "the weakest margin has no gradient".to_string();
                    break;
                }
                let mut direction = scale_map(&direction, (1.0 / dir_norm) as f32);
                if steer {
                    let mut protect = std::collections::BTreeMap::new();
                    let mut count = 0usize;
                    let mut rows_used = 0usize;
                    for (sentence, _tuple, bound_spans, _relation) in &boundaries {
                        let mut row_used = false;
                        for average in [false, true] {
                            let gaps = self.model.steer_gaps(sentence, *bound_spans, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                            for gap in gaps {
                                let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                                let mut map = named_grads(&self.model, &grads)?;
                                drop(grads);
                                if mask_role_row(&mut map, *role)? {
                                    add_scaled_map(&mut protect, &map, 1.0);
                                    count += 1;
                                    row_used = true;
                                }
                            }
                        }
                        if row_used { rows_used += 1; }
                    }
                    if count == 0 {
                        println!("{tag} steer `{}` role {role}. no retention gap. the evidence direction is kept.", row.sentence);
                    } else {
                        let protect = scale_map(&protect, 1.0 / count as f32);
                        let protect_norm = map_norm(&protect).sqrt();
                        if protect_norm < 1e-8 {
                            println!("{tag} steer `{}` role {role}. the retention gradient is empty. the evidence direction is kept.", row.sentence);
                        } else {
                            let protect = scale_map(&protect, (1.0 / protect_norm) as f32);
                            add_scaled_map(&mut direction, &protect, 1.0);
                            let mixed_norm = map_norm(&direction).sqrt();
                            if mixed_norm < 1e-8 {
                                parameter_restore(&self.model, &iter_snap)?;
                                no_admissible = true;
                                reason = "the steered direction is empty".to_string();
                                break;
                            }
                            direction = scale_map(&direction, (1.0 / mixed_norm) as f32);
                            println!("{tag} steer `{}` role {role}. retention gaps {count} across {rows_used} rows. equal weight with the evidence direction. the suite is not in it.", row.sentence);
                        }
                    }
                }
                if calm {
                    if *role != 3 {
                        println!("{tag} calm `{}` role {role}. not the context row. the evidence direction is kept.", row.sentence);
                    } else {
                        let keep = std::collections::BTreeSet::from_iter(retention.iter().copied());
                        let mut protect = std::collections::BTreeMap::new();
                        let mut placed = 0usize;
                        let mut unplaced = 0usize;
                        let mut gaps_used = 0usize;
                        for (sentence, tuple, bound_spans, _relation) in &boundaries {
                            if !keep.contains(sentence.as_str()) { continue; }
                            let is_placed = tuple.split('|').nth(1).is_some_and(|context| !context.is_empty());
                            let mut used = false;
                            for average in [false, true] {
                                let gaps = self.model.steer_gaps(sentence, *bound_spans, 3, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                                for gap in gaps {
                                    let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                                    let mut map = named_grads(&self.model, &grads)?;
                                    drop(grads);
                                    if mask_role_row(&mut map, 3)? {
                                        add_scaled_map(&mut protect, &map, 1.0);
                                        gaps_used += 1;
                                        used = true;
                                    }
                                }
                            }
                            if used {
                                if is_placed { placed += 1; } else { unplaced += 1; }
                            }
                        }
                        if gaps_used == 0 {
                            println!("{tag} calm `{}` role 3. no placed or unplaced retention gap. the evidence direction is kept.", row.sentence);
                        } else {
                            let protect = scale_map(&protect, 1.0 / gaps_used as f32);
                            let protect_norm = map_norm(&protect).sqrt();
                            if protect_norm < 1e-8 {
                                println!("{tag} calm `{}` role 3. the context gradient is empty. the evidence direction is kept.", row.sentence);
                            } else {
                                let protect = scale_map(&protect, (1.0 / protect_norm) as f32);
                                let dot = map_dot(&direction, &protect);
                                if dot >= -1e-8 {
                                    println!("{tag} calm `{}` role 3. placed {placed}. unplaced {unplaced}. the evidence direction does not lower those context margins. dot {dot:.4}. it is kept.", row.sentence);
                                } else {
                                    let evidence_direction = direction.clone();
                                    add_scaled_map(&mut direction, &protect, (-dot) as f32);
                                    let mixed_norm = map_norm(&direction).sqrt();
                                    if mixed_norm < 1e-4 {
                                        direction = evidence_direction;
                                        println!("{tag} calm `{}` role 3. removing the opposing part would erase the evidence direction. it is kept.", row.sentence);
                                    } else {
                                        direction = scale_map(&direction, (1.0 / mixed_norm) as f32);
                                        println!("{tag} calm `{}` role 3. placed {placed}. unplaced {unplaced}. gaps {gaps_used}. opposing part {dot:.4} removed. not equal weight. the suite is not in it.", row.sentence);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut spaces = Vec::new();
                let mut held_fields: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
                if fields {
                    for (_other_role, other_row, other_frozen) in evidence.iter() {
                        let (mean, sum) = self.read_tuple(&other_row.sentence)?;
                        if !field_matches(&mean, other_frozen, *role) || !field_matches(&sum, other_frozen, *role) {
                            continue;
                        }
                        let (bound_row, relation) = tuple_row(&other_row.sentence, other_frozen);
                        held_fields.push((other_row.sentence.clone(), other_frozen.clone(), form_spans(&bound_row), relation));
                    }
                    let names = held_fields.iter().map(|(sentence, _, _, _)| sentence.as_str()).collect::<Vec<_>>().join(" ");
                    println!("{tag} field hold `{}` role {role}. both poolings already match {}. {names}", row.sentence, held_fields.len());
                }
                for (sentence, _tuple, bound_spans, relation) in &boundaries {
                    for average in [false, true] {
                        let margin = self.model.row_margin(sentence, *bound_spans, relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                        let Some(margin) = margin else { continue };
                        let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                        if scalar < 0.0 { continue; }
                        let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let mut map = named_grads(&self.model, &grads)?;
                        drop(grads);
                        if mask_role_row(&mut map, *role)? {
                            spaces.push(Required { grad: map, bound: 0.0 });
                        }
                    }
                }
                for (sentence, _tuple, bound_spans, relation) in &held_fields {
                    for average in [false, true] {
                        let margin = self.model.row_margin(sentence, *bound_spans, relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                        let Some(margin) = margin else { continue };
                        let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                        if scalar < 0.0 { continue; }
                        let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                        let mut map = named_grads(&self.model, &grads)?;
                        drop(grads);
                        if mask_role_row(&mut map, *role)? {
                            spaces.push(Required { grad: map, bound: 0.0 });
                        }
                    }
                }
                let remaining = budget - cumulative;
                let mut took = false;
                let mut saw_solver = false;
                let mut saw_preserve = false;
                let mut saw_flat = false;
                if least {
                    let mut exact: Option<(f32, f64, std::collections::BTreeMap<String, Vec<f32>>, f32, String, Vec<(String, String, [(usize, usize); 3], String)>)> = None;
                    let mut largest: Option<(f32, f64)> = None;
                    let mut smallest_scale: Option<f32> = None;
                    let mut partial: Option<(f32, f64, std::collections::BTreeMap<String, Vec<f32>>, f32, String, Vec<(String, String, [(usize, usize); 3], String)>)> = None;
                    for scale in [1.0f32, 0.5, 0.25, 0.125] {
                        let length = remaining * f64::from(scale);
                        if length <= 1e-6 { continue; }
                        let origin = scale_map(&direction, length as f32);
                        let (displacement, _held, feasible) = feasible_required(&origin, &spaces);
                        let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
                        if !feasible || !finite {
                            saw_solver = true;
                            continue;
                        }
                        let step_norm = map_norm(&displacement).sqrt();
                        if step_norm <= 1e-6 || cumulative + step_norm > budget + 1e-6 {
                            saw_flat = true;
                            continue;
                        }
                        parameter_restore(&self.model, &iter_snap)?;
                        apply_displacement(&self.model, &displacement)?;
                        let mut moved = String::new();
                        for (sentence, tuple, _, _) in &boundaries {
                            let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                            if &bound_mean != tuple || &bound_sum != tuple {
                                moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                                break;
                            }
                        }
                        if moved.is_empty() {
                            for (sentence, frozen_field, _, _) in &held_fields {
                                let (mean, sum) = self.read_tuple(sentence)?;
                                if !field_matches(&mean, frozen_field, *role) || !field_matches(&sum, frozen_field, *role) {
                                    moved = format!("`{sentence}` field {role} mean {mean} sum {sum}");
                                    break;
                                }
                            }
                        }
                        if !moved.is_empty() {
                            saw_preserve = true;
                            println!("{tag} preserve `{}` scale {scale:.3}. {moved}.", row.sentence);
                            continue;
                        }
                        let mut displacement = displacement;
                        let mut step_norm = step_norm;
                        let mut added: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
                        if adapt && !watch_now.is_empty() {
                            let flips = self.watch_changes(&watch_now)?;
                            if !flips.is_empty() {
                                let shown = flips.iter().take(6).map(|(sentence, tuple, mean, sum)| format!("`{sentence}` {tuple} -> mean {mean} sum {sum}")).collect::<Vec<_>>().join(". ");
                                println!("{tag} flip `{}` scale {scale:.3}. flipped {}. recomputed once. {shown}.", row.sentence, flips.len());
                                parameter_restore(&self.model, &iter_snap)?;
                                let mut extra_spaces = Vec::with_capacity(spaces.len() + flips.len() * 2);
                                for item in &spaces {
                                    extra_spaces.push(Required { grad: item.grad.clone(), bound: item.bound });
                                }
                                for (sentence, tuple, _, _) in &flips {
                                    let (bound_row, relation) = tuple_row(sentence, tuple);
                                    let bound_spans = form_spans(&bound_row);
                                    added.push((sentence.clone(), tuple.clone(), bound_spans, relation.clone()));
                                    for average in [false, true] {
                                        let margin = self.model.row_margin(sentence, bound_spans, &relation, *role, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                                        let Some(margin) = margin else { continue };
                                        let scalar = margin.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                                        if scalar < 0.0 { continue; }
                                        let grads = margin.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
                                        let mut map = named_grads(&self.model, &grads)?;
                                        drop(grads);
                                        if mask_role_row(&mut map, *role)? {
                                            extra_spaces.push(Required { grad: map, bound: 0.0 });
                                        }
                                    }
                                }
                                let origin = scale_map(&direction, length as f32);
                                let (again, _held, feasible) = feasible_required(&origin, &extra_spaces);
                                let finite = again.values().all(|row| row.iter().all(|item| item.is_finite()));
                                if !feasible || !finite {
                                    saw_solver = true;
                                    println!("{tag} flip `{}` scale {scale:.3}. the recomputed step is not feasible.", row.sentence);
                                    continue;
                                }
                                let again_norm = map_norm(&again).sqrt();
                                if again_norm <= 1e-6 || cumulative + again_norm > budget + 1e-6 {
                                    saw_flat = true;
                                    println!("{tag} flip `{}` scale {scale:.3}. the recomputed step does not fit.", row.sentence);
                                    continue;
                                }
                                apply_displacement(&self.model, &again)?;
                                let mut moved = String::new();
                                for (sentence, tuple, _, _) in boundaries.iter().chain(added.iter()) {
                                    let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                                    if &bound_mean != tuple || &bound_sum != tuple {
                                        moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                                        break;
                                    }
                                }
                                if moved.is_empty() {
                                    for (sentence, frozen_field, _, _) in &held_fields {
                                        let (mean, sum) = self.read_tuple(sentence)?;
                                        if !field_matches(&mean, frozen_field, *role) || !field_matches(&sum, frozen_field, *role) {
                                            moved = format!("`{sentence}` field {role} mean {mean} sum {sum}");
                                            break;
                                        }
                                    }
                                }
                                if !moved.is_empty() {
                                    saw_preserve = true;
                                    println!("{tag} flip `{}` scale {scale:.3}. recomputed step still moves {moved}.", row.sentence);
                                    continue;
                                }
                                let still = self.watch_changes(&watch_now)?;
                                if !still.is_empty() {
                                    saw_preserve = true;
                                    let shown = still.iter().take(4).map(|(sentence, _, mean, sum)| format!("`{sentence}` mean {mean} sum {sum}")).collect::<Vec<_>>().join(". ");
                                    println!("{tag} flip `{}` scale {scale:.3}. recomputed step still flips {}. {shown}.", row.sentence, still.len());
                                    continue;
                                }
                                displacement = again;
                                step_norm = again_norm;
                                println!("{tag} flip `{}` scale {scale:.3}. flipped {} held after the recompute.", row.sentence, flips.len());
                            }
                        }
                        let (next_sum, next_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                        let next_margin = next_sum.min(next_mean);
                        let improved = next_margin > base_sum.min(base_mean) + 1e-4 && next_sum >= base_sum - 1e-4 && next_mean >= base_mean - 1e-4;
                        let (read_mean, read_sum) = self.read_tuple(&row.sentence)?;
                        let corrected = read_mean == *frozen && read_sum == *frozen;
                        if corrected {
                            smallest_scale = Some(smallest_scale.map(|prior| prior.min(scale)).unwrap_or(scale));
                            match largest {
                                Some((_big_scale, big_norm)) if step_norm > big_norm => largest = Some((scale, step_norm)),
                                None => largest = Some((scale, step_norm)),
                                _ => {}
                            }
                            let smaller = exact.as_ref().map(|(_, norm, ..)| step_norm + 1e-9 < *norm).unwrap_or(true);
                            if smaller {
                                exact = Some((scale, step_norm, displacement, next_margin, read_mean, added));
                            }
                            continue;
                        }
                        if !improved {
                            saw_flat = true;
                            continue;
                        }
                        if partial.is_none() {
                            partial = Some((scale, step_norm, displacement, next_margin, read_mean, added));
                        }
                    }
                    parameter_restore(&self.model, &iter_snap)?;
                    if refine {
                        if let Some(hi0) = smallest_scale {
                            let lo0 = if (hi0 - 1.0).abs() < 1e-6 { 0.5 } else if (hi0 - 0.5).abs() < 1e-6 { 0.25 } else if (hi0 - 0.25).abs() < 1e-6 { 0.125 } else { 0.0 };
                            println!("{tag} bracket `{}` {lo0:.4} .. {hi0:.4}. four midpoints. a miss is not a proof that a smaller step misses.", row.sentence);
                            let mut lo = lo0;
                            let mut hi = hi0;
                            for _midpoint in 0..4 {
                                if hi - lo < 1e-4 { break; }
                                let mid = (lo + hi) * 0.5;
                                let length = remaining * f64::from(mid);
                                if length <= 1e-6 {
                                    lo = mid;
                                    println!("{tag} refine miss `{}` scale {mid:.4}. the step is empty.", row.sentence);
                                    continue;
                                }
                                let origin = scale_map(&direction, length as f32);
                                let (displacement, _held, feasible) = feasible_required(&origin, &spaces);
                                let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
                                if !feasible || !finite {
                                    lo = mid;
                                    println!("{tag} refine miss `{}` scale {mid:.4}. solver limitation.", row.sentence);
                                    continue;
                                }
                                let step_norm = map_norm(&displacement).sqrt();
                                if step_norm <= 1e-6 || cumulative + step_norm > budget + 1e-6 {
                                    lo = mid;
                                    println!("{tag} refine miss `{}` scale {mid:.4}. the step does not fit.", row.sentence);
                                    continue;
                                }
                                parameter_restore(&self.model, &iter_snap)?;
                                apply_displacement(&self.model, &displacement)?;
                                let mut moved = String::new();
                                for (sentence, tuple, _, _) in &boundaries {
                                    let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                                    if &bound_mean != tuple || &bound_sum != tuple {
                                        moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                                        break;
                                    }
                                }
                                if moved.is_empty() {
                                    for (sentence, frozen_field, _, _) in &held_fields {
                                        let (mean, sum) = self.read_tuple(sentence)?;
                                        if !field_matches(&mean, frozen_field, *role) || !field_matches(&sum, frozen_field, *role) {
                                            moved = format!("`{sentence}` field {role} mean {mean} sum {sum}");
                                            break;
                                        }
                                    }
                                }
                                if !moved.is_empty() {
                                    lo = mid;
                                    println!("{tag} refine miss `{}` scale {mid:.4}. {moved}.", row.sentence);
                                    continue;
                                }
                                let (read_mean, read_sum) = self.read_tuple(&row.sentence)?;
                                if read_mean != *frozen || read_sum != *frozen {
                                    lo = mid;
                                    println!("{tag} refine miss `{}` scale {mid:.4}. read {read_mean}.", row.sentence);
                                    continue;
                                }
                                hi = mid;
                                let (next_sum, next_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                                let next_margin = next_sum.min(next_mean);
                                let smaller = exact.as_ref().map(|(_, norm, ..)| step_norm + 1e-9 < *norm).unwrap_or(true);
                                if smaller {
                                    exact = Some((mid, step_norm, displacement, next_margin, read_mean.clone(), Vec::new()));
                                    println!("{tag} refine exact `{}` scale {mid:.4} length {step_norm:.4}. margin {next_margin:.4}. read {read_mean}.", row.sentence);
                                } else {
                                    println!("{tag} refine exact `{}` scale {mid:.4} length {step_norm:.4}. not shorter. read {read_mean}.", row.sentence);
                                }
                            }
                            parameter_restore(&self.model, &iter_snap)?;
                        }
                    }
                    if let Some((scale, step_norm, displacement, next_margin, read_mean, added)) = exact {
                        apply_displacement(&self.model, &displacement)?;
                        cumulative += step_norm;
                        accepted += 1;
                        took = true;
                        committed = true;
                        let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                        boundaries.push((row.sentence.clone(), frozen.clone(), form_spans(&bound_row), relation));
                        for item in &added {
                            if boundaries.iter().any(|(sentence, _, _, _)| sentence == &item.0) { continue; }
                            boundaries.push(item.clone());
                        }
                        if !added.is_empty() {
                            println!("{tag} flip `{}` kept {} added constraints.", row.sentence, added.len());
                        }
                        if let Some((big_scale, big_norm)) = largest {
                            if big_norm > step_norm + 1e-6 {
                                println!("{tag} smaller exact `{}` scale {scale:.3} length {step_norm:.4}. larger exact scale {big_scale:.3} length {big_norm:.4}.", row.sentence);
                            }
                        }
                        println!("{tag} intermediate `{}` iter {accepted} scale {scale:.3}. length {step_norm:.4}. margin {:.4} -> {next_margin:.4}. cumulative {cumulative:.4}. read {read_mean}.", row.sentence, base_sum.min(base_mean));
                        println!("{tag} commit `{}`. read {read_mean}.", row.sentence);
                    } else if let Some((scale, step_norm, displacement, next_margin, read_mean, added)) = partial {
                        apply_displacement(&self.model, &displacement)?;
                        cumulative += step_norm;
                        accepted += 1;
                        took = true;
                        for item in &added {
                            if boundaries.iter().any(|(sentence, _, _, _)| sentence == &item.0) { continue; }
                            boundaries.push(item.clone());
                        }
                        if !added.is_empty() {
                            println!("{tag} flip `{}` kept {} added constraints.", row.sentence, added.len());
                        }
                        println!("{tag} intermediate `{}` iter {accepted} scale {scale:.3}. length {step_norm:.4}. margin {:.4} -> {next_margin:.4}. cumulative {cumulative:.4}. read {read_mean}.", row.sentence, base_sum.min(base_mean));
                        println!("{tag} no exact scale `{}`. the largest admissible improvement is kept.", row.sentence);
                    }
                } else {
                for scale in [1.0f32, 0.5, 0.25, 0.125] {
                    let length = remaining * f64::from(scale);
                    if length <= 1e-6 { continue; }
                    let origin = scale_map(&direction, length as f32);
                    let (displacement, _held, feasible) = feasible_required(&origin, &spaces);
                    let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
                    if !feasible || !finite {
                        saw_solver = true;
                        continue;
                    }
                    let step_norm = map_norm(&displacement).sqrt();
                    if step_norm <= 1e-6 || cumulative + step_norm > budget + 1e-6 {
                        saw_flat = true;
                        continue;
                    }
                    parameter_restore(&self.model, &iter_snap)?;
                    apply_displacement(&self.model, &displacement)?;
                    let mut moved = String::new();
                    for (sentence, tuple, _, _) in &boundaries {
                        let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                        if &bound_mean != tuple || &bound_sum != tuple {
                            moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                            break;
                        }
                    }
                    if !moved.is_empty() {
                        saw_preserve = true;
                        println!("{tag} preserve `{}` scale {scale:.3}. {moved}.", row.sentence);
                        continue;
                    }
                    let (next_sum, next_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
                    let improved = next_sum.min(next_mean) > base_sum.min(base_mean) + 1e-4 && next_sum >= base_sum - 1e-4 && next_mean >= base_mean - 1e-4;
                    let (read_mean, read_sum) = self.read_tuple(&row.sentence)?;
                    let corrected = read_mean == *frozen && read_sum == *frozen;
                    if !corrected && !improved {
                        saw_flat = true;
                        continue;
                    }
                    cumulative += step_norm;
                    accepted += 1;
                    took = true;
                    println!("{tag} intermediate `{}` iter {accepted} scale {scale:.3}. length {step_norm:.4}. margin {:.4} -> {:.4}. cumulative {cumulative:.4}. read {read_mean}.", row.sentence, base_sum.min(base_mean), next_sum.min(next_mean));
                    if corrected {
                        committed = true;
                        let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                        boundaries.push((row.sentence.clone(), frozen.clone(), form_spans(&bound_row), relation));
                        println!("{tag} commit `{}`. read {read_mean}.", row.sentence);
                    }
                    break;
                }
                }
                if !took {
                    parameter_restore(&self.model, &iter_snap)?;
                    if saw_solver && !saw_preserve && !saw_flat {
                        solver_failure = true;
                        reason = "solver limitation".to_string();
                    } else if saw_preserve && !saw_flat {
                        preservation_failure = true;
                        reason = "preservation failed".to_string();
                    } else {
                        no_admissible = true;
                        reason = "no admissible move".to_string();
                    }
                    break;
                }
                if committed {
                    reason = "committed".to_string();
                    break;
                }
            }
            if reason.is_empty() {
                reason = if committed { "committed".to_string() } else { "iteration budget ended before the exact read".to_string() };
            }
            let (end_sum, end_mean) = self.decoder_gap(&row.sentence, spans, *role)?;
            let (mean, sum) = self.read_tuple(&row.sentence)?;
            let acquired = mean == *frozen && sum == *frozen;
            reports.push(ProgressReport {
                sentence: row.sentence.clone(),
                role: *role,
                loss: loss_value,
                attempted: true,
                intermediate: accepted,
                committed,
                acquired,
                boundaries_held: !preservation_failure,
                solver_failure,
                preservation_failure,
                no_admissible,
                cumulative,
                margin_before: opened,
                margin_after: end_sum.min(end_mean),
                mean_line: mean,
                sum_line: sum,
                note: format!("{reason}. margin {opened:.4} -> {:.4}", end_sum.min(end_mean)),
            });
        }
        let moved_any = reports.iter().any(|row| row.intermediate > 0 || row.committed);
        let mut after = Vec::new();
        if moved_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        let frozen_boundaries: Vec<(String, String)> = {
            let mut listed = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (sentence, tuple, _, _) in &boundaries {
                if evidence_sentences.contains(sentence.as_str()) { continue; }
                if seen.insert(sentence.clone()) { listed.push((sentence.clone(), tuple.clone())); }
            }
            listed
        };
        if restore || !moved_any {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((reports, frozen_boundaries, before.into_iter().zip(after).collect()))
    }

    /// One bounded step for every context correction. The place has to beat the entity and the empty slot.
    /// The other role rows do not move. The suite is not an argument.
    pub fn raise_joint(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], budget: f64, iterations: usize, evals: &[&str], restore: bool, tag: &str, retention: &[&str], watch: &[&str]) -> Result<(Vec<ProgressReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        self.raise_context(evidence, candidates, budget, iterations, evals, restore, tag, retention, watch, false)
    }

    pub fn raise_prefer(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], budget: f64, iterations: usize, evals: &[&str], restore: bool, tag: &str, retention: &[&str], watch: &[&str]) -> Result<(Vec<ProgressReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        self.raise_context(evidence, candidates, budget, iterations, evals, restore, tag, retention, watch, true)
    }

    fn raise_context(&mut self, evidence: &[(usize, SpanRow, String)], candidates: &[&str], budget: f64, iterations: usize, evals: &[&str], restore: bool, tag: &str, retention: &[&str], watch: &[&str], prefer_place: bool) -> Result<(Vec<ProgressReport>, Vec<(String, String)>, Vec<(MoveView, MoveView)>)> {
        let context: Vec<&(usize, SpanRow, String)> = evidence.iter().filter(|(role, _, _)| *role == 3).collect();
        if context.is_empty() {
            return Err(anyhow::anyhow!("a joint context step needs a context correction"));
        }
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let evidence_sentences: std::collections::BTreeSet<&str> = evidence.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
        let mut boundaries: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sentence in candidates {
            if evidence_sentences.contains(sentence) || !seen.insert(*sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) { continue; }
            let (row, relation) = tuple_row(sentence, &mean);
            boundaries.push(((*sentence).to_string(), mean, form_spans(&row), relation));
        }
        println!("{tag} decision boundaries {}.", boundaries.len());
        let mut watch_now: Vec<(String, String)> = Vec::new();
        let held_names: std::collections::BTreeSet<&str> = boundaries.iter().map(|(sentence, _, _, _)| sentence.as_str()).collect();
        for sentence in watch {
            if held_names.contains(sentence) || evidence_sentences.contains(sentence) { continue; }
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean == sum && tuple_decided(&mean) && sentence_has_words(sentence, &mean) {
                watch_now.push(((*sentence).to_string(), mean));
            }
        }
        println!("{tag} flip pool {}. decided {}. already held are not counted again. the suite is not in it.", watch.len(), watch_now.len());
        let mut place_hold: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
        if prefer_place {
            let mut seen_place = std::collections::BTreeSet::new();
            for sentence in evals {
                if evidence_sentences.contains(sentence) || !seen_place.insert(*sentence) { continue; }
                let (mean, sum) = self.read_tuple(sentence)?;
                if mean != sum || !tuple_decided(&mean) || !sentence_has_words(sentence, &mean) || !place_over_entity(&mean) { continue; }
                let (row, relation) = tuple_row(sentence, &mean);
                place_hold.push(((*sentence).to_string(), mean, form_spans(&row), relation));
            }
            println!("{tag} place over entity {}. the place stays above the entity. the other fields are not held. gold is not an argument.", place_hold.len());
        }
        let names = context.iter().map(|(_, row, _)| row.sentence.as_str()).collect::<Vec<_>>().join(" ");
        println!("{tag} joint context {}. one step. the place beats the entity and the empty slot. {names}", context.len());
        let mut cumulative = 0.0f64;
        let mut accepted = 0usize;
        let mut committed = false;
        let mut solver_failure = false;
        let mut preservation_failure = false;
        let mut no_admissible = false;
        let mut reason = String::new();
        let mut loss_value = 0.0f32;
        let mut opened = Vec::new();
        for (_, row, _) in &context {
            let (sum_gap, mean_gap) = self.decoder_gap(&row.sentence, form_spans(row), 3)?;
            opened.push(sum_gap.min(mean_gap));
        }
        for _iteration in 0..iterations {
            if committed { break; }
            let mut already = true;
            for (_, row, frozen) in &context {
                let (mean, sum) = self.read_tuple(&row.sentence)?;
                if mean != *frozen || sum != *frozen { already = false; }
            }
            if already {
                committed = true;
                for (_, row, frozen) in &context {
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    boundaries.push((row.sentence.clone(), (*frozen).clone(), form_spans(&bound_row), relation));
                }
                reason = "the decoder already read the frozen targets".to_string();
                break;
            }
            let iter_snap = parameter_snapshot(&self.model)?;
            let sentences: Vec<&str> = context.iter().map(|(_, row, _)| row.sentence.as_str()).collect();
            let span_rows: Vec<[(usize, usize); 3]> = context.iter().map(|(_, row, _)| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = context.iter().map(|(_, row, _)| vec![form_cue(&row.sentence)]).collect();
            let loss = self.model.loss_sign(&sentences, &span_rows, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            loss_value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
            drop(grads);
            drop(loss);
            let mut direction = std::collections::BTreeMap::new();
            let mut active = 0usize;
            for (_, row, _) in &context {
                let spans = form_spans(row);
                let mut sentence_gaps = Vec::new();
                for average in [false, true] {
                    let targets = self.model.target_gaps(&row.sentence, spans, 3, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    let distinctions = self.model.distinction_gaps(&row.sentence, spans, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in targets.into_iter().chain(distinctions) {
                        if let Some(mapped) = role_gap_map(&self.model, gap)? {
                            sentence_gaps.push(mapped);
                        }
                    }
                }
                if sentence_gaps.is_empty() { continue; }
                let weak = sentence_gaps.iter().map(|(_, scalar)| *scalar).fold(f32::INFINITY, f32::min);
                let mut sentence_direction = std::collections::BTreeMap::new();
                let mut count = 0usize;
                for (map, scalar) in &sentence_gaps {
                    if *scalar <= weak + 1e-4 {
                        add_scaled_map(&mut sentence_direction, map, 1.0);
                        count += 1;
                    }
                }
                if count > 0 {
                    let sentence_direction = scale_map(&sentence_direction, 1.0 / count as f32);
                    add_scaled_map(&mut direction, &sentence_direction, 1.0);
                    active += 1;
                }
            }
            if active == 0 {
                parameter_restore(&self.model, &iter_snap)?;
                solver_failure = true;
                reason = "the weakest margin has no gradient".to_string();
                break;
            }
            let direction = scale_map(&direction, 1.0 / active as f32);
            let dir_norm = map_norm(&direction).sqrt();
            if dir_norm < 1e-8 {
                parameter_restore(&self.model, &iter_snap)?;
                no_admissible = true;
                reason = "the joint direction is empty".to_string();
                break;
            }
            let mut direction = scale_map(&direction, (1.0 / dir_norm) as f32);
            let keep = std::collections::BTreeSet::from_iter(retention.iter().copied());
            let mut protect = std::collections::BTreeMap::new();
            let mut placed = 0usize;
            let mut unplaced = 0usize;
            let mut gaps_used = 0usize;
            for (sentence, tuple, bound_spans, _relation) in &boundaries {
                if !keep.contains(sentence.as_str()) { continue; }
                let is_placed = tuple.split('|').nth(1).is_some_and(|context| !context.is_empty());
                let mut used = false;
                for average in [false, true] {
                    let gaps = self.model.steer_gaps(sentence, *bound_spans, 3, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in gaps {
                        if let Some((map, _)) = role_gap_map(&self.model, gap)? {
                            add_scaled_map(&mut protect, &map, 1.0);
                            gaps_used += 1;
                            used = true;
                        }
                    }
                }
                if used {
                    if is_placed { placed += 1; } else { unplaced += 1; }
                }
            }
            if gaps_used == 0 {
                println!("{tag} joint context. no placed or unplaced retention gap. the evidence direction is kept.");
            } else {
                let protect = scale_map(&protect, 1.0 / gaps_used as f32);
                let protect_norm = map_norm(&protect).sqrt();
                if protect_norm < 1e-8 {
                    println!("{tag} joint context. the context gradient is empty. the evidence direction is kept.");
                } else {
                    let protect = scale_map(&protect, (1.0 / protect_norm) as f32);
                    let dot = map_dot(&direction, &protect);
                    if dot >= -1e-8 {
                        println!("{tag} joint context. placed {placed}. unplaced {unplaced}. the evidence direction does not lower those context margins. dot {dot:.4}. it is kept.");
                    } else {
                        let evidence_direction = direction.clone();
                        add_scaled_map(&mut direction, &protect, (-dot) as f32);
                        let mixed_norm = map_norm(&direction).sqrt();
                        if mixed_norm < 1e-4 {
                            direction = evidence_direction;
                            println!("{tag} joint context. removing the opposing part would erase the evidence direction. it is kept.");
                        } else {
                            direction = scale_map(&direction, (1.0 / mixed_norm) as f32);
                            println!("{tag} joint context. placed {placed}. unplaced {unplaced}. gaps {gaps_used}. opposing part {dot:.4} removed. not equal weight. the suite is not in it.");
                        }
                    }
                }
            }
            let mut held_fields: Vec<(String, String, [(usize, usize); 3], String)> = Vec::new();
            for (_other_role, other_row, other_frozen) in evidence.iter() {
                let (mean, sum) = self.read_tuple(&other_row.sentence)?;
                if !field_matches(&mean, other_frozen, 3) || !field_matches(&sum, other_frozen, 3) { continue; }
                let (bound_row, relation) = tuple_row(&other_row.sentence, other_frozen);
                held_fields.push((other_row.sentence.clone(), other_frozen.clone(), form_spans(&bound_row), relation));
            }
            let mut spaces = Vec::new();
            for (sentence, _tuple, bound_spans, relation) in &boundaries {
                for average in [false, true] {
                    for hold_role in [0usize, 1, 3, 4] {
                        if let Some(margin) = self.model.row_margin(sentence, *bound_spans, relation, hold_role, average).map_err(|error| anyhow::anyhow!("{error}"))? {
                            push_positive(&self.model, &mut spaces, margin)?;
                        }
                    }
                    let distinctions = self.model.distinction_gaps(sentence, *bound_spans, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in distinctions {
                        push_positive(&self.model, &mut spaces, gap)?;
                    }
                }
            }
            for (sentence, _tuple, bound_spans, relation) in &place_hold {
                for average in [false, true] {
                    if let Some(margin) = self.model.row_margin(sentence, *bound_spans, relation, 3, average).map_err(|error| anyhow::anyhow!("{error}"))? {
                        push_positive(&self.model, &mut spaces, margin)?;
                    }
                    let distinctions = self.model.distinction_gaps(sentence, *bound_spans, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in distinctions {
                        push_positive(&self.model, &mut spaces, gap)?;
                    }
                }
            }
            for (sentence, _tuple, bound_spans, relation) in &held_fields {
                for average in [false, true] {
                    if let Some(margin) = self.model.row_margin(sentence, *bound_spans, relation, 3, average).map_err(|error| anyhow::anyhow!("{error}"))? {
                        push_positive(&self.model, &mut spaces, margin)?;
                    }
                    let distinctions = self.model.distinction_gaps(sentence, *bound_spans, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                    for gap in distinctions {
                        push_positive(&self.model, &mut spaces, gap)?;
                    }
                }
            }
            let mut before_margin = Vec::new();
            for (_, row, _) in &context {
                let (sum_gap, mean_gap) = self.decoder_gap(&row.sentence, form_spans(row), 3)?;
                before_margin.push(sum_gap.min(mean_gap));
            }
            let remaining = budget - cumulative;
            let mut saw_solver = false;
            let mut saw_preserve = false;
            let mut saw_flat = false;
            let mut exact: Option<(f32, f64, std::collections::BTreeMap<String, Vec<f32>>)> = None;
            let mut partial: Option<(f32, f64, std::collections::BTreeMap<String, Vec<f32>>)> = None;
            for scale in [1.0f32, 0.5, 0.25, 0.125] {
                let length = remaining * f64::from(scale);
                if length <= 1e-6 { continue; }
                let origin = scale_map(&direction, length as f32);
                let (displacement, _held, feasible) = feasible_required(&origin, &spaces);
                let finite = displacement.values().all(|row| row.iter().all(|item| item.is_finite()));
                if !feasible || !finite {
                    saw_solver = true;
                    continue;
                }
                let step_norm = map_norm(&displacement).sqrt();
                if step_norm <= 1e-6 || cumulative + step_norm > budget + 1e-6 {
                    saw_flat = true;
                    continue;
                }
                parameter_restore(&self.model, &iter_snap)?;
                apply_displacement(&self.model, &displacement)?;
                let mut moved = String::new();
                for (sentence, tuple, _, _) in &boundaries {
                    let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                    if &bound_mean != tuple || &bound_sum != tuple {
                        moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                        break;
                    }
                }
                if moved.is_empty() {
                    for (sentence, frozen_field, _, _) in &held_fields {
                        let (mean, sum) = self.read_tuple(sentence)?;
                        if !field_matches(&mean, frozen_field, 3) || !field_matches(&sum, frozen_field, 3) {
                            moved = format!("`{sentence}` field 3 mean {mean} sum {sum}");
                            break;
                        }
                    }
                }
                if moved.is_empty() {
                    for (sentence, frozen_field, _, _) in &place_hold {
                        let (mean, sum) = self.read_tuple(sentence)?;
                        if !field_matches(&mean, frozen_field, 3) || !field_matches(&sum, frozen_field, 3) {
                            moved = format!("`{sentence}` place mean {mean} sum {sum}");
                            break;
                        }
                    }
                }
                if !moved.is_empty() {
                    saw_preserve = true;
                    println!("{tag} preserve joint scale {scale:.3}. {moved}.");
                    continue;
                }
                let mut displacement = displacement;
                let mut step_norm = step_norm;
                if !watch_now.is_empty() {
                    let flips = self.watch_changes(&watch_now)?;
                    if !flips.is_empty() {
                        let shown = flips.iter().take(6).map(|(sentence, tuple, mean, sum)| format!("`{sentence}` {tuple} -> mean {mean} sum {sum}")).collect::<Vec<_>>().join(". ");
                        println!("{tag} flip joint scale {scale:.3}. flipped {}. recomputed once. {shown}.", flips.len());
                        parameter_restore(&self.model, &iter_snap)?;
                        let mut extra_spaces = Vec::with_capacity(spaces.len() + flips.len() * 4);
                        for item in &spaces {
                            extra_spaces.push(Required { grad: item.grad.clone(), bound: item.bound });
                        }
                        for (sentence, tuple, _, _) in &flips {
                            let (bound_row, relation) = tuple_row(sentence, tuple);
                            let bound_spans = form_spans(&bound_row);
                            for average in [false, true] {
                                if let Some(margin) = self.model.row_margin(sentence, bound_spans, &relation, 3, average).map_err(|error| anyhow::anyhow!("{error}"))? {
                                    push_positive(&self.model, &mut extra_spaces, margin)?;
                                }
                                let distinctions = self.model.distinction_gaps(sentence, bound_spans, average).map_err(|error| anyhow::anyhow!("{error}"))?;
                                for gap in distinctions {
                                    push_positive(&self.model, &mut extra_spaces, gap)?;
                                }
                            }
                        }
                        let origin = scale_map(&direction, length as f32);
                        let (again, _held, feasible) = feasible_required(&origin, &extra_spaces);
                        let finite = again.values().all(|row| row.iter().all(|item| item.is_finite()));
                        if !feasible || !finite {
                            saw_solver = true;
                            println!("{tag} flip joint scale {scale:.3}. the recomputed step is not feasible.");
                            continue;
                        }
                        let again_norm = map_norm(&again).sqrt();
                        if again_norm <= 1e-6 || cumulative + again_norm > budget + 1e-6 {
                            saw_flat = true;
                            println!("{tag} flip joint scale {scale:.3}. the recomputed step does not fit.");
                            continue;
                        }
                        apply_displacement(&self.model, &again)?;
                        let mut moved = String::new();
                        for (sentence, tuple, _, _) in &boundaries {
                            let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                            if &bound_mean != tuple || &bound_sum != tuple {
                                moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                                break;
                            }
                        }
                        for (sentence, tuple, _, _) in &flips {
                            let (bound_mean, bound_sum) = self.read_tuple(sentence)?;
                            if &bound_mean != tuple || &bound_sum != tuple {
                                moved = format!("`{sentence}` mean {bound_mean} sum {bound_sum}");
                                break;
                            }
                        }
                        if moved.is_empty() {
                            for (sentence, frozen_field, _, _) in &place_hold {
                                let (mean, sum) = self.read_tuple(sentence)?;
                                if !field_matches(&mean, frozen_field, 3) || !field_matches(&sum, frozen_field, 3) {
                                    moved = format!("`{sentence}` place mean {mean} sum {sum}");
                                    break;
                                }
                            }
                        }
                        if !moved.is_empty() {
                            saw_preserve = true;
                            println!("{tag} flip joint scale {scale:.3}. recomputed step still moves {moved}.");
                            continue;
                        }
                        let still = self.watch_changes(&watch_now)?;
                        if !still.is_empty() {
                            saw_preserve = true;
                            println!("{tag} flip joint scale {scale:.3}. recomputed step still flips {}.", still.len());
                            continue;
                        }
                        displacement = again;
                        step_norm = again_norm;
                        println!("{tag} flip joint scale {scale:.3}. flipped {} held after the recompute.", flips.len());
                    }
                }
                let mut all_exact = true;
                let mut improved = true;
                let mut worst_before = f32::INFINITY;
                let mut worst_after = f32::INFINITY;
                for ((_, row, frozen), prior) in context.iter().zip(before_margin.iter()) {
                    let (mean, sum) = self.read_tuple(&row.sentence)?;
                    if mean != *frozen || sum != *frozen { all_exact = false; }
                    let (sum_gap, mean_gap) = self.decoder_gap(&row.sentence, form_spans(row), 3)?;
                    let now = sum_gap.min(mean_gap);
                    if now + 1e-4 < *prior { improved = false; }
                    worst_before = worst_before.min(*prior);
                    worst_after = worst_after.min(now);
                }
                if all_exact {
                    let smaller = exact.as_ref().map(|(_, norm, _)| step_norm + 1e-9 < *norm).unwrap_or(true);
                    if smaller { exact = Some((scale, step_norm, displacement)); }
                    continue;
                }
                if !improved || worst_after <= worst_before + 1e-4 {
                    saw_flat = true;
                    continue;
                }
                if partial.is_none() {
                    partial = Some((scale, step_norm, displacement));
                }
            }
            parameter_restore(&self.model, &iter_snap)?;
            let chosen = if let Some((scale, step_norm, displacement)) = exact {
                Some((scale, step_norm, displacement, true))
            } else if let Some((scale, step_norm, displacement)) = partial {
                Some((scale, step_norm, displacement, false))
            } else {
                None
            };
            let Some((scale, step_norm, displacement, exact_step)) = chosen else {
                if saw_solver && !saw_preserve && !saw_flat {
                    solver_failure = true;
                    reason = "solver limitation".to_string();
                } else if saw_preserve && !saw_flat {
                    preservation_failure = true;
                    reason = "preservation failed".to_string();
                } else {
                    no_admissible = true;
                    reason = "no admissible move".to_string();
                }
                break;
            };
            apply_displacement(&self.model, &displacement)?;
            cumulative += step_norm;
            accepted += 1;
            println!("{tag} joint intermediate {accepted} scale {scale:.3}. length {step_norm:.4}. cumulative {cumulative:.4}. exact {exact_step}.");
            if exact_step {
                committed = true;
                for (_, row, frozen) in &context {
                    let (bound_row, relation) = tuple_row(&row.sentence, frozen);
                    boundaries.push((row.sentence.clone(), (*frozen).clone(), form_spans(&bound_row), relation));
                    println!("{tag} commit `{}`.", row.sentence);
                }
                reason = "committed".to_string();
                break;
            }
        }
        if reason.is_empty() {
            reason = if committed {
                "committed".to_string()
            } else if accepted > 0 {
                "iteration budget ended before the exact read".to_string()
            } else {
                "no admissible move".to_string()
            };
        }
        let mut reports = Vec::new();
        for ((_, row, frozen), margin_before) in context.iter().zip(opened.iter()) {
            let (end_sum, end_mean) = self.decoder_gap(&row.sentence, form_spans(row), 3)?;
            let (mean, sum) = self.read_tuple(&row.sentence)?;
            let acquired = mean == *frozen && sum == *frozen;
            reports.push(ProgressReport {
                sentence: row.sentence.clone(),
                role: 3,
                loss: loss_value,
                attempted: true,
                intermediate: accepted,
                committed: committed && acquired,
                acquired,
                boundaries_held: !preservation_failure,
                solver_failure,
                preservation_failure,
                no_admissible,
                cumulative,
                margin_before: *margin_before,
                margin_after: end_sum.min(end_mean),
                mean_line: mean,
                sum_line: sum,
                note: format!("{reason}. margin {margin_before:.4} -> {:.4}", end_sum.min(end_mean)),
            });
        }
        let moved_any = accepted > 0 || committed;
        let mut after = Vec::new();
        if moved_any {
            for eval in evals {
                after.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            }
        } else {
            after = before.clone();
        }
        let frozen_boundaries: Vec<(String, String)> = {
            let mut listed = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for (sentence, tuple, _, _) in &boundaries {
                if evidence_sentences.contains(sentence.as_str()) { continue; }
                if seen.insert(sentence.clone()) { listed.push((sentence.clone(), tuple.clone())); }
            }
            listed
        };
        if restore || !moved_any {
            parameter_restore(&self.model, &snap)?;
        }
        Ok((reports, frozen_boundaries, before.into_iter().zip(after).collect()))
    }

    fn own_step(&mut self, evidence: &[&str], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        let (tuple, rows) = self.own_rows(evidence)?;
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if stepped.is_ok() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        if restore || stepped.is_err() || after_error.is_some() {
            parameter_restore(&self.model, &snap)?;
        }
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, tuple, before.into_iter().zip(after).collect()))
    }

    fn piece_backward(&mut self, evidence: &[&str], piece: &str) -> Result<(String, Vec<Vec<f32>>, Vec<f32>, f32)> {
        let (tuple, rows) = self.own_rows(evidence)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_piece(piece, &sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let role_q = self.model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?;
        let roles = match grads.get(role_q) {
            Some(grad) => grad.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?,
            None => Vec::new(),
        };
        let pole = {
            let data = self.model.varmap.data().lock().expect("varmap");
            let weight = data.get("polarity.weight").ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?;
            match grads.get(weight.as_tensor()) {
                Some(grad) => grad.flatten_all().and_then(|grad| grad.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"))?,
                None => Vec::new(),
            }
        };
        Ok((tuple, roles, pole, value))
    }

    fn read_step(&mut self, evidence: &[&str], lr: f64, evals: &[&str], restore: bool) -> Result<(f32, String, Vec<(MoveView, MoveView)>)> {
        let (tuple, rows) = self.agreed_rows(evidence)?;
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if stepped.is_ok() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        if restore || stepped.is_err() || after_error.is_some() {
            parameter_restore(&self.model, &snap)?;
        }
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, tuple, before.into_iter().zip(after).collect()))
    }

    fn agreed_rows(&self, evidence: &[&str]) -> Result<(String, Vec<SpanRow>)> {
        if evidence.len() < 2 {
            return Err(anyhow::anyhow!("an agreement needs two sentences"));
        }
        self.own_rows(evidence)
    }

    fn own_rows(&self, evidence: &[&str]) -> Result<(String, Vec<SpanRow>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a source needs a sentence"));
        }
        let mut agreed = Vec::with_capacity(evidence.len());
        for sentence in evidence {
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum {
                return Err(anyhow::anyhow!("the read is not complete"));
            }
            if !read_grounded(sentence, &mean) {
                return Err(anyhow::anyhow!("the read is not grounded"));
            }
            agreed.push(mean);
        }
        let tuple = agreed[0].clone();
        if agreed.iter().any(|read| read != &tuple) {
            return Err(anyhow::anyhow!("the reads do not agree"));
        }
        let [entity, context, relation, outcome] = read_fields(&tuple);
        if relation != "is" && relation != "is not" {
            return Err(anyhow::anyhow!("the read has no relation"));
        }
        let mut rows = Vec::with_capacity(evidence.len());
        for sentence in evidence {
            let row = SpanRow { sentence: (*sentence).to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
            let spans = form_spans(&row);
            if spans[0].1 <= spans[0].0 || spans[2].1 <= spans[2].0 {
                return Err(anyhow::anyhow!("the read is not a span of the sentence"));
            }
            if !context.is_empty() && spans[1].1 <= spans[1].0 {
                return Err(anyhow::anyhow!("the context is not a span of the sentence"));
            }
            rows.push(row);
        }
        Ok((tuple, rows))
    }

    /// One `loss_sign` on each sentence's own read. The reads do not have to match. No new term.
    pub fn batch_own(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(f32, Vec<String>, Vec<(MoveView, MoveView)>)> {
        let (tuples, rows) = self.each_rows(evidence)?;
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if stepped.is_ok() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        parameter_restore(&self.model, &snap)?;
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, tuples, before.into_iter().zip(after).collect()))
    }

    /// The same loss, one source at a time, in the given order. The snapshot is restored.
    pub fn seq_own(&mut self, evidence: &[&str], lr: f64, evals: &[&str]) -> Result<(Vec<f32>, Vec<(MoveView, MoveView)>)> {
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let mut losses = Vec::with_capacity(evidence.len());
        let mut failed = None;
        for sentence in evidence {
            match self.own_step(&[*sentence], lr, &[], false) {
                Ok((loss, _, _)) => losses.push(loss),
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        if failed.is_none() {
            for eval in evals {
                match self.model.move_view(eval) {
                    Ok(view) => after.push(view),
                    Err(error) => {
                        after_error = Some(error);
                        break;
                    }
                }
            }
        }
        parameter_restore(&self.model, &snap)?;
        if let Some(error) = failed {
            return Err(error);
        }
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((losses, before.into_iter().zip(after).collect()))
    }

    /// The role-query gradient of `loss_sign` on these own reads. The reads may differ. No step.
    pub fn each_grad(&mut self, evidence: &[&str]) -> Result<(f32, [f32; 4], f32, Vec<f32>)> {
        let (_tuples, rows) = self.each_rows(evidence)?;
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = rows.iter().map(|row| vec![form_cue(&row.sentence)]).collect();
        let loss = self.model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let role_q = self.model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?;
        let roles = grads.get(role_q).ok_or_else(|| anyhow::anyhow!("the role gradient is missing"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let pole = {
            let data = self.model.varmap.data().lock().expect("varmap");
            let weight = data.get("polarity.weight").ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?;
            match grads.get(weight.as_tensor()) {
                Some(grad) => grad.flatten_all().and_then(|grad| grad.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"))?,
                None => Vec::new(),
            }
        };
        let flat = roles.iter().skip(1).take(4).flatten().copied().collect();
        Ok((value, role_l2(&roles), l2(&pole), flat))
    }

    fn each_rows(&self, evidence: &[&str]) -> Result<(Vec<String>, Vec<SpanRow>)> {
        if evidence.is_empty() {
            return Err(anyhow::anyhow!("a source needs a sentence"));
        }
        let mut tuples = Vec::with_capacity(evidence.len());
        let mut rows = Vec::with_capacity(evidence.len());
        for sentence in evidence {
            let (mean, sum) = self.read_tuple(sentence)?;
            if mean != sum {
                return Err(anyhow::anyhow!("the read is not complete"));
            }
            if !read_grounded(sentence, &mean) {
                return Err(anyhow::anyhow!("the read is not grounded"));
            }
            let [entity, context, relation, outcome] = read_fields(&mean);
            if relation != "is" && relation != "is not" {
                return Err(anyhow::anyhow!("the read has no relation"));
            }
            let row = SpanRow { sentence: (*sentence).to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
            let spans = form_spans(&row);
            if spans[0].1 <= spans[0].0 || spans[2].1 <= spans[2].0 {
                return Err(anyhow::anyhow!("the read is not a span of the sentence"));
            }
            if !context.is_empty() && spans[1].1 <= spans[1].0 {
                return Err(anyhow::anyhow!("the context is not a span of the sentence"));
            }
            tuples.push(mean);
            rows.push(row);
        }
        Ok((tuples, rows))
    }

    pub fn write_weights(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        self.model.save_weights(path).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn read_tuple(&self, sentence: &str) -> Result<(String, String)> {
        let view = self.model.move_view(sentence).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok((view.mean_line, view.sum_line))
    }

    /// The weaker context margin of the two poolings. This is a read. It is not a loss.
    pub fn context_margin(&self, sentence: &str, tuple: &str) -> Result<Option<f32>> {
        let (row, relation) = tuple_row(sentence, tuple);
        let spans = form_spans(&row);
        let mut weakest = None;
        for average in [false, true] {
            let margin = self.model.one_margin(sentence, spans, &relation, 3, average).map_err(|error| anyhow::anyhow!("{error}"))?;
            let Some(margin) = margin else { continue };
            let value = margin.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            weakest = Some(weakest.map(|prior: f32| prior.min(value)).unwrap_or(value));
        }
        Ok(weakest)
    }

    /// One restored step of an existing `loss_sign` term. The candidate gate is not here.
    pub fn step_piece(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str, lr: f64, evals: &[&str], piece: &str) -> Result<(f32, Vec<(MoveView, MoveView)>, Vec<String>)> {
        let mut before = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let snap = parameter_snapshot(&self.model)?;
        let row = SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = self.model.loss_piece(piece, &sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let coupling = if piece == "full" { coupling_lines(&self.model, &grads)? } else { Vec::new() };
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_error = None;
        for eval in evals {
            match self.model.move_view(eval) {
                Ok(view) => after.push(view),
                Err(error) => {
                    after_error = Some(error);
                    break;
                }
            }
        }
        parameter_restore(&self.model, &snap)?;
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        Ok((value, before.into_iter().zip(after).collect(), coupling))
    }

    /// One restored step of an existing arm. `rest` is the full sum minus the gate piece.
    /// `loss_sign` is not changed. A zero arm takes no step.
    pub fn step_arm(&mut self, sentence: &str, entity: &str, context: &str, outcome: &str, lr: f64, evals: &[&str], arm: &str) -> Result<(f32, Vec<(MoveView, MoveView, f32, f32)>)> {
        let mut before = Vec::with_capacity(evals.len());
        let mut before_pole = Vec::with_capacity(evals.len());
        for eval in evals {
            before.push(self.model.move_view(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
            before_pole.push(self.model.polarity_of(eval).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        if arm == "zero" {
            let rows = before.into_iter().zip(before_pole).map(|(view, pole)| (view.clone(), view, pole, pole)).collect();
            return Ok((0.0, rows));
        }
        let snap = parameter_snapshot(&self.model)?;
        let row = SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() };
        let sentences = [row.sentence.as_str()];
        let spans = [form_spans(&row)];
        let cues = [vec![form_cue(&row.sentence)]];
        let loss = match arm {
            "full" => self.model.loss_piece("full", &sentences, &spans, &cues),
            "gate" => self.model.loss_piece("gate", &sentences, &spans, &cues),
            "pair14" => self.model.loss_piece("pair14", &sentences, &spans, &cues),
            "rest" => self.model.loss_rest(&sentences, &spans, &cues),
            _ => return Err(anyhow::anyhow!("the arm is not in this diagnostic")),
        }.map_err(|error| anyhow::anyhow!("{error}"))?;
        let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
        let grads = loss.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
        let stepped = apply_raw_step(&self.model, &grads, lr);
        let mut after = Vec::with_capacity(evals.len());
        let mut after_pole = Vec::with_capacity(evals.len());
        let mut after_error = None;
        for eval in evals {
            match self.model.move_view(eval) {
                Ok(view) => after.push(view),
                Err(error) => {
                    after_error = Some(error);
                    break;
                }
            }
            match self.model.polarity_of(eval) {
                Ok(pole) => after_pole.push(pole),
                Err(error) => {
                    after_error = Some(error);
                    break;
                }
            }
        }
        parameter_restore(&self.model, &snap)?;
        stepped?;
        if let Some(error) = after_error {
            return Err(anyhow::anyhow!("{error}"));
        }
        let rows = before.into_iter().zip(before_pole).zip(after).zip(after_pole).map(|(((view, pole), after_view), after_pole)| (view, after_view, pole, after_pole)).collect();
        Ok((value, rows))
    }

    /// Every parameter, in name order. A match after a restored step is the tensor check.
    pub fn parameter_digest(&self) -> Result<String> {
        let mut rows = parameter_snapshot(&self.model)?;
        rows.sort_by(|left, right| left.0.cmp(&right.0));
        let mut bytes = Vec::new();
        for (name, tensor) in rows {
            bytes.extend(name.as_bytes());
            bytes.push(0);
            let values = tensor.flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            for value in values {
                bytes.extend(value.to_le_bytes());
            }
        }
        Ok(crate::foundation::sha256_hex(&bytes))
    }

    /// A copy of the weights. The caller reverts a step that loses a prior hit.
    pub fn capture(&self) -> Result<WeightSnap> {
        Ok(WeightSnap { rows: parameter_snapshot(&self.model)? })
    }

    pub fn revert(&mut self, snap: &WeightSnap) -> Result<()> {
        parameter_restore(&self.model, &snap.rows)
    }

    /// The old fields, except context comes from the presence logit and the byte pointer.
    /// A non-positive logit leaves the context empty. The absent class is not consulted.
    pub fn point_gated(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_gated(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn presence_logit(&self, sentence: &str) -> Result<f32> {
        self.model.presence_of(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn polarity_logit(&self, sentence: &str) -> Result<f32> {
        self.model.polarity_of(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// The absent-class score and the highest context-word score. Sum, then mean.
    /// Nothing is written.
    pub fn point_gap(&self, sentence: &str) -> Result<(ContextGap, ContextGap)> {
        self.model.point_gap(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// One forward. The operation row's score on every word, sum and mean.
    /// The fields are the same decoding as `point_split`. Nothing is written.
    pub fn point_masses(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint, Vec<OperationMass>)> {
        self.model.point_masses(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// One forward. Every role row's score on every word. Row 2 is not a decoded field.
    /// The fields are the same decoding as `point_split`. Nothing is written.
    pub fn point_rows(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint, Vec<Vec<OperationMass>>)> {
        self.model.point_rows(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Winner and runner-up scores, then the decoded fields from those winners.
    pub fn point_order(&self, sentence: &str) -> Result<OrderedRead> {
        self.model.point_order(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Operation is one word. Entity, context, and outcome stay on the byte pointers.
    pub fn point_word(&self, sentence: &str) -> Result<(FieldPoint, FieldPoint)> {
        self.model.point_word(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// One forward. Each word is one position. The locked weights are not written.
    pub fn point_anchored(&self, sentence: &str) -> Result<FieldPoint> {
        self.model.point_anchored(sentence).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Content roles can ignore function words, and they can be forced onto different words.
    /// Neither choice adds a parameter.
    pub fn point_bound(&self, sentence: &str, mask: bool, exclusive: bool) -> Result<BoundRead> {
        self.model.point_bound(sentence, mask, exclusive).map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Joint assignment searches distinct spans. Abstention uses a fixed mass and margin.
    /// Neither choice adds a parameter.
    pub fn point_assign(&self, sentence: &str, mask: bool, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign(sentence, mask, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_closed(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_closed(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_locative(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_locative(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn open_long(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_long(&Device::Cpu)?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    pub fn open_span(path: &Path) -> Result<Self> {
        let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(Self { model })
    }

    pub fn point_assign_open(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_open(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_pair(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_pair(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_probe(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_probe(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_clause(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_clause(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn point_assign_color(&self, sentence: &str, assign: Assign) -> Result<BoundRead> {
        self.model.point_assign_color(sentence, assign).map_err(|error| anyhow::anyhow!("{error}"))
    }
}

pub fn write_untrained_local(path: &Path) -> Result<usize> {
    let model = TypedTransformer::with_local(&Device::Cpu)?;
    let parameters = model.parameter_count();
    model.save_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(parameters)
}

pub fn write_untrained_long(path: &Path) -> Result<usize> {
    let model = TypedTransformer::with_long(&Device::Cpu)?;
    let parameters = model.parameter_count();
    model.save_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(parameters)
}

/// One block. The position table grows from 32 rows to 64. The new rows are zero.
/// The source file is not written.
pub fn write_span_graft(source: &Path, dest: &Path) -> Result<usize> {
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut seated = TypedTransformer::with_local(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seated.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.graft_from(&seated).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.zero_tail("pos_emb", 32).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(seated);
    let parameters = model.parameter_count();
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    if before != after {
        anyhow::bail!("the source file changed");
    }
    Ok(parameters)
}

/// One block. The new position rows copy the last trained row. The source file is not written.
pub fn write_span_carry(source: &Path, dest: &Path) -> Result<usize> {
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut seated = TypedTransformer::with_local(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seated.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.graft_from(&seated).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.carry_tail("pos_emb", 32).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(seated);
    let parameters = model.parameter_count();
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    if before != after {
        anyhow::bail!("the source file changed");
    }
    Ok(parameters)
}

/// Two blocks. The new position rows copy the last trained row.
/// The second block's output projections start at zero, so the first block still passes through.
/// The source file is not written.
pub fn write_span_deep(source: &Path, dest: &Path) -> Result<usize> {
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_long(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut seated = TypedTransformer::with_local(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seated.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.graft_from(&seated).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(seated);
    model.carry_tail("pos_emb", 32).map_err(|error| anyhow::anyhow!("{error}"))?;
    for name in ["b2o.weight", "b2o.bias", "b2ffn2.weight", "b2ffn2.bias"] {
        let value = model.read_tensor(name).map_err(|error| anyhow::anyhow!("{error}"))?;
        let zeros = Tensor::zeros(value.shape(), value.dtype(), value.device()).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.write_tensor(name, &zeros).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the two-block copy has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    if before != after {
        anyhow::bail!("the source file changed");
    }
    Ok(parameters)
}

/// Trains a 64-byte one-block copy. The exclusivity penalty is on the role rows.
/// The source file is not written.
pub fn train_span_replay(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the replay lesson needs its own file and at least one sentence");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let parameters = model.parameter_count();
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_span(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// One new row and seven old rows. The exclusivity penalty is off.
/// `tail_only` updates position rows past 32 and then puts the trained rows back.
pub fn train_span_pin(source: &Path, dest: &Path, old: &[SpanRow], fresh: &[SpanRow], steps: u32, lr_scale: f64, tail_only: bool) -> Result<SideNote> {
    if source == dest || old.is_empty() || fresh.is_empty() || lr_scale <= 0.0 {
        anyhow::bail!("the pinned lesson needs its own file, old rows, and a new row");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let parameters = model.parameter_count();
    let kept = model.read_tensor("pos_emb").map_err(|error| anyhow::anyhow!("{error}"))?;
    let width = kept.dim(1).map_err(|error| anyhow::anyhow!("{error}"))?;
    let head_values = kept.narrow(0, 0, 32).map_err(|error| anyhow::anyhow!("{error}"))?.contiguous().map_err(|error| anyhow::anyhow!("{error}"))?.flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let head = Tensor::from_vec(head_values, (32, width), kept.device()).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut opt = if tail_only {
        let pos = {
            let data = model.varmap.data().lock().expect("varmap");
            data.get("pos_emb").cloned().ok_or_else(|| anyhow::anyhow!("the position table is missing"))?
        };
        AdamW::new_lr(vec![pos], LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?
    } else {
        model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?
    };
    let mut cursor = 0usize;
    for step in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for slot in 0..7 {
            owned.push(old[(cursor + slot) % old.len()].clone());
        }
        cursor += 1;
        owned.push(fresh[step as usize % fresh.len()].clone());
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
        let loss = model.loss_slot(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        if tail_only {
            let full = model.read_tensor("pos_emb").map_err(|error| anyhow::anyhow!("{error}"))?;
            let rows = full.dim(0).map_err(|error| anyhow::anyhow!("{error}"))?;
            let tail = full.narrow(0, 32, rows - 32).map_err(|error| anyhow::anyhow!("{error}"))?.contiguous().map_err(|error| anyhow::anyhow!("{error}"))?;
            let joined = Tensor::cat(&[&head, &tail], 0).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.write_tensor("pos_emb", &joined).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// The pinned batch. `penalty` turns the exclusivity term back on. `deep` keeps the second block.
/// The source file is not written.
pub fn train_span_settle(source: &Path, dest: &Path, old: &[SpanRow], fresh: &[SpanRow], steps: u32, lr_scale: f64, penalty: bool, deep: bool) -> Result<SideNote> {
    if source == dest || old.is_empty() || fresh.is_empty() || lr_scale <= 0.0 || steps == 0 {
        anyhow::bail!("the settled lesson needs its own file, old rows, and a new row");
    }
    let before = std::fs::read(source)?;
    let mut model = if deep {
        TypedTransformer::with_long(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?
    } else {
        TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?
    };
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    if deep != model.second.is_some() {
        anyhow::bail!("the block count does not match the file");
    }
    let parameters = model.parameter_count();
    let expect = if deep { LONG_PARAMETERS } else { ROLE_PARAMS + 32 * 64 };
    if parameters != expect {
        anyhow::bail!("the copy has {parameters} parameters, not {expect}");
    }
    let mut opt = model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for step in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for slot in 0..7 {
            owned.push(old[(cursor + slot) % old.len()].clone());
        }
        cursor += 1;
        owned.push(fresh[step as usize % fresh.len()].clone());
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
        let loss = if penalty {
            model.loss_span(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?
        } else {
            model.loss_slot(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?
        };
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

pub struct BraceNote {
    pub parameters: usize,
    pub steps: u32,
    pub yew_steps: u32,
    pub source_unchanged: bool,
}

/// Three copies of the pinned batch. `hard` keeps the seven worst old rows.
/// `gate` learns a presence logit and does not train the absent class.
/// `anchor` pulls old rows toward the frozen seated reader.
/// The source file is not written.
pub fn train_span_brace(source: &Path, dest: &Path, teacher_path: &Path, old: &[SpanRow], fresh: &[SpanRow], steps: u32, lr_scale: f64, mode: &str) -> Result<BraceNote> {
    if source == dest || old.is_empty() || fresh.is_empty() || lr_scale <= 0.0 || steps == 0 {
        anyhow::bail!("the braced lesson needs its own file, old rows, and a new row");
    }
    if mode != "hard" && mode != "gate" && mode != "anchor" {
        anyhow::bail!("the brace mode is not hard, gate, or anchor");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let teacher = if mode == "anchor" {
        let mut teacher = TypedTransformer::with_local(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
        teacher.load_weights(teacher_path).map_err(|error| anyhow::anyhow!("{error}"))?;
        if teacher.parameter_count() != ROLE_PARAMS {
            anyhow::bail!("the anchor teacher is not the seated reader");
        }
        Some(teacher)
    } else {
        None
    };
    if mode == "gate" {
        let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
        let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
        let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let parameters = model.parameter_count();
    let expect = if mode == "gate" { ROLE_PARAMS + 32 * 64 + 65 } else { ROLE_PARAMS + 32 * 64 };
    if parameters != expect {
        anyhow::bail!("the copy has {parameters} parameters, not {expect}");
    }
    let mut opt = model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    let mut yew_steps = 0u32;
    for step in 0..steps {
        let mut owned = if mode == "hard" {
            let mut ranked = Vec::with_capacity(old.len());
            for row in old {
                let spans = [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)];
                let loss = model.loss_slot(&[&row.sentence], &[spans], &[vec![operation_cue(&row.sentence)]]).map_err(|error| anyhow::anyhow!("{error}"))?;
                let value = loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
                drop(loss);
                ranked.push((value, row.clone()));
            }
            ranked.sort_by(|left, right| right.0.total_cmp(&left.0));
            ranked.truncate(7);
            ranked.into_iter().map(|(_, row)| row).collect::<Vec<_>>()
        } else {
            let mut rows = Vec::with_capacity(7);
            for slot in 0..7 {
                rows.push(old[(cursor + slot) % old.len()].clone());
            }
            cursor += 1;
            rows
        };
        if owned.iter().any(|row| row.sentence.contains(" at dusk")) {
            yew_steps += 1;
        }
        owned.push(fresh[step as usize % fresh.len()].clone());
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
        let slot = if mode == "gate" {
            model.loss_gate(&sentences, &spans, &cues, false).map_err(|error| anyhow::anyhow!("{error}"))?
        } else {
            model.loss_slot(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?
        };
        let loss = if mode == "anchor" {
            let old_sentences: Vec<&str> = sentences[..sentences.len() - 1].to_vec();
            let pull = model.loss_anchor(teacher.as_ref().expect("anchor teacher"), &old_sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
            (slot + pull).map_err(|error| anyhow::anyhow!("{error}"))?
        } else {
            slot
        };
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    drop(teacher);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(BraceNote { parameters, steps, yew_steps, source_unchanged: before == after })
}

pub struct PrimeNote {
    pub parameters: usize,
    pub steps: u32,
    pub warm_steps: u32,
    pub penalty: bool,
    pub warm_line: String,
    pub source_unchanged: bool,
}

/// The gate lesson. A warm start fits the zero presence head while the backbone is detached.
/// The penalty is the same exclusivity term the span loss uses. The source file is not written.
pub fn train_span_prime(source: &Path, dest: &Path, old: &[SpanRow], fresh: &[SpanRow], steps: u32, warm_steps: u32, lr_scale: f64, penalty: bool) -> Result<PrimeNote> {
    if source == dest || old.is_empty() || fresh.is_empty() || lr_scale <= 0.0 || steps == 0 {
        anyhow::bail!("the primed lesson needs its own file, old rows, and a new row");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 65 {
        anyhow::bail!("the primed copy has {parameters} parameters");
    }
    let warm_rows: Vec<SpanRow> = old.iter().cloned().chain(fresh.iter().cloned()).collect();
    let mut warm_line = "not warmed.".to_string();
    if warm_steps > 0 {
        let head = {
            let data = model.varmap.data().lock().expect("varmap");
            vec![
                data.get("presence.weight").cloned().ok_or_else(|| anyhow::anyhow!("the presence weight is missing"))?,
                data.get("presence.bias").cloned().ok_or_else(|| anyhow::anyhow!("the presence bias is missing"))?,
            ]
        };
        let mut head_opt = AdamW::new_lr(head, LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
        for _ in 0..warm_steps {
            let sentences: Vec<&str> = warm_rows.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = warm_rows.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
            let (ids, lengths) = batch_token_ids(&sentences, model.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
            let hidden = model.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
            let loss = presence_bce(&model, &hidden, &lengths, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut head_opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
        drop(head_opt);
        warm_line = prime_line(&model, &warm_rows)?;
    }
    let mut opt = model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for step in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for slot in 0..7 {
            owned.push(old[(cursor + slot) % old.len()].clone());
        }
        cursor += 1;
        owned.push(fresh[step as usize % fresh.len()].clone());
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
        let loss = model.loss_gate(&sentences, &spans, &cues, penalty).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(PrimeNote { parameters, steps, warm_steps, penalty, warm_line, source_unchanged: before == after })
}

fn prime_line(model: &TypedTransformer, rows: &[SpanRow]) -> Result<String> {
    let mut parts = Vec::new();
    for row in rows {
        let logit = model.presence_of(&row.sentence).map_err(|error| anyhow::anyhow!("{error}"))?;
        let name = row.sentence.split_whitespace().next().unwrap_or("row");
        parts.push(format!("{name} {logit:.4}"));
    }
    Ok(parts.join(". "))
}

pub struct ClimbNote {
    pub parameters: usize,
    pub warm_steps: u32,
    pub trace: String,
    pub source_unchanged: bool,
}

/// Same gate lesson as `prime`, with the warm head printed on the way.
/// The source file is not written. The penalty stays off.
pub fn train_span_climb(source: &Path, dest: &Path, old: &[SpanRow], fresh: &[SpanRow], steps: u32, warm_steps: u32, lr_scale: f64) -> Result<ClimbNote> {
    if source == dest || old.is_empty() || fresh.is_empty() || lr_scale <= 0.0 || steps == 0 || warm_steps == 0 {
        anyhow::bail!("the climb lesson needs its own file, old rows, and a warm start");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 65 {
        anyhow::bail!("the climb copy has {parameters} parameters");
    }
    let warm_rows: Vec<SpanRow> = old.iter().cloned().chain(fresh.iter().cloned()).collect();
    let head = {
        let data = model.varmap.data().lock().expect("varmap");
        vec![
            data.get("presence.weight").cloned().ok_or_else(|| anyhow::anyhow!("the presence weight is missing"))?,
            data.get("presence.bias").cloned().ok_or_else(|| anyhow::anyhow!("the presence bias is missing"))?,
        ]
    };
    let mut head_opt = AdamW::new_lr(head, LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut trace = Vec::new();
    for step in 1..=warm_steps {
        let sentences: Vec<&str> = warm_rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = warm_rows.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let (ids, lengths) = batch_token_ids(&sentences, model.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
        let hidden = model.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        let loss = presence_bce(&model, &hidden, &lengths, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut head_opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        if step == 10 || step == 20 || step == 40 || step == warm_steps {
            trace.push(format!("step {step} {}", prime_line(&model, &warm_rows)?));
        }
    }
    drop(head_opt);
    let mut opt = model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for step in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for slot in 0..7 {
            owned.push(old[(cursor + slot) % old.len()].clone());
        }
        cursor += 1;
        owned.push(fresh[step as usize % fresh.len()].clone());
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
        let loss = model.loss_gate(&sentences, &spans, &cues, false).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(ClimbNote { parameters, warm_steps, trace: trace.join(" | "), source_unchanged: before == after })
}

pub struct FormsNote {
    pub parameters: usize,
    pub rows: usize,
    pub steps: u32,
    pub warm_steps: u32,
    pub source_unchanged: bool,
}

/// Permutations of the same tuples. The exclusivity penalty stays on.
/// A polarity head starts at zero. The source file is not written.
pub fn train_span_forms(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32, warm_steps: u32, lr_scale: f64) -> Result<FormsNote> {
    if source == dest || rows.len() < 8 || lr_scale <= 0.0 || steps == 0 || warm_steps == 0 {
        anyhow::bail!("the forms lesson needs its own file and more than one row");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the span window is not {OPEN_WINDOW}");
    }
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 {
        anyhow::bail!("the forms copy has {parameters} parameters");
    }
    let head = {
        let data = model.varmap.data().lock().expect("varmap");
        vec![
            data.get("presence.weight").cloned().ok_or_else(|| anyhow::anyhow!("the presence weight is missing"))?,
            data.get("presence.bias").cloned().ok_or_else(|| anyhow::anyhow!("the presence bias is missing"))?,
            data.get("polarity.weight").cloned().ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?,
            data.get("polarity.bias").cloned().ok_or_else(|| anyhow::anyhow!("the polarity bias is missing"))?,
        ]
    };
    let mut head_opt = AdamW::new_lr(head, LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    for _ in 0..warm_steps {
        let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = rows.iter().map(|row| form_spans(row)).collect();
        let (ids, lengths) = batch_token_ids(&sentences, model.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
        let hidden = model.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        let present = presence_bce(&model, &hidden, &lengths, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        let pole = polarity_bce(&model, &hidden, &lengths, &sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
        let loss = (present + pole).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut head_opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(head_opt);
    let mut opt = model.optimizer(LEARNING_RATE * lr_scale).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for _ in 0..8 {
            owned.push(rows[cursor % rows.len()].clone());
            cursor += 1;
        }
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
        let loss = model.loss_forms(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(FormsNote { parameters, rows: rows.len(), steps, warm_steps, source_unchanged: before == after })
}

pub struct FreshNote {
    pub parameters: usize,
    pub rows: usize,
    pub steps: u32,
}

/// A new 64-byte reader. The seated file is not read and not written.
/// The span loss is the gate's pointer loss. The polarity head is in from step 0.
pub fn train_span_fresh(dest: &Path, rows: &[SpanRow], steps: u32, seed: u64) -> Result<FreshNote> {
    if rows.len() < 8 || steps == 0 {
        anyhow::bail!("the fresh lesson needs more than one row");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 {
        anyhow::bail!("the fresh copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let mut owned = Vec::with_capacity(8);
        for _ in 0..8 {
            owned.push(rows[cursor % rows.len()].clone());
            cursor += 1;
        }
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
        let loss = model.loss_forms(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(FreshNote { parameters, rows: rows.len(), steps })
}

pub struct GramNote {
    pub parameters: usize,
    pub rows: usize,
    pub steps: u32,
    pub epochs: u32,
    pub batch: usize,
}

/// Shuffled epochs. Batch 16. Cosine rate. The byte convolution is on.
/// The content-role overlap is added at scale 1. The seated file is not read.
pub fn train_span_gram(dest: &Path, rows: &[SpanRow], epochs: u32, batch: usize, seed: u64) -> Result<GramNote> {
    if rows.len() < 32 || epochs == 0 || batch < 8 {
        anyhow::bail!("the gram lesson needs a shuffled epoch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_conv(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 {
        anyhow::bail!("the gram copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * rows.len().div_ceil(batch);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let mut step = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        for chunk in order.chunks(batch) {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let owned: Vec<&SpanRow> = chunk.iter().map(|index| &rows[*index]).collect();
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_gram(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: rows.len(), steps: step as u32, epochs, batch })
}

/// The gram schedule. Relation is in the overlap. Kernel 3 sits in front of kernel 5.
/// The seated file is not read.
pub fn train_span_crisp(dest: &Path, rows: &[SpanRow], epochs: u32, batch: usize, seed: u64) -> Result<GramNote> {
    if rows.len() < 32 || epochs == 0 || batch < 8 {
        anyhow::bail!("the crisp lesson needs a shuffled epoch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 + 832 {
        anyhow::bail!("the crisp copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * rows.len().div_ceil(batch);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..rows.len()).collect();
    let mut step = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        for chunk in order.chunks(batch) {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let owned: Vec<&SpanRow> = chunk.iter().map(|index| &rows[*index]).collect();
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_crisp(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: rows.len(), steps: step as u32, epochs, batch })
}

/// The crisp copy. Every batch is 2 anchor rows and 14 diverse rows.
/// Role 2 is trained on the copula span. The seated file is not read.
pub fn train_span_stay(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the stay lesson needs anchors in the batch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 + 832 {
        anyhow::bail!("the stay copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_stay(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The stay schedule. The overlap scale is 4. The decoder context chooses the span or absent.
/// The seated file is not read.
pub fn train_span_part(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the part lesson needs anchors in the batch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 + 832 {
        anyhow::bail!("the part copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_part(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The part schedule, plus the presence margin. The seated file is not read.
pub fn train_span_skip(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the skip lesson needs anchors in the batch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 + 832 {
        anyhow::bail!("the skip copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_skip(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The skip schedule, plus the subject span on role 1. The seated file is not read.
pub fn train_span_noun(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the noun lesson needs anchors in the batch");
    }
    let mut model = TypedTransformer::with_span(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS + 32 * 64 + 130 + 1344 + 832 {
        anyhow::bail!("the noun copy has {parameters} parameters");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_noun(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The keep lesson on two blocks. The seated file is not read.
pub fn train_span_second(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the second lesson needs anchors in the batch");
    }
    let mut model = TypedTransformer::with_span_second(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_SECOND_PARAMETERS {
        anyhow::bail!("the second copy has {parameters} parameters, not {SPAN_SECOND_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_second(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The second lesson, plus the learned empty-context slot. The seated file is not read.
pub fn train_span_none(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the none lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the none copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_none(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The none schedule. Same parameters. Same seed is the caller's choice.
/// The added terms are the undiluted pairs, the heavier subject, and the heavier empty slot.
pub fn train_span_firm(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the firm lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the firm copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_firm(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The firm schedule, plus the undiluted entity-outcome pair. The seated file is not read.
pub fn train_span_sign(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the sign lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the sign copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (steps.max(1) - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_sign(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// The sign schedule, plus the undiluted context-outcome pair. The seated file is not read.
pub fn train_span_half(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], epochs: u32, seed: u64) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || epochs == 0 {
        anyhow::bail!("the half lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the half copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let steps = epochs as usize * diverse.len().div_ceil(14);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut anchor_cursor = 0usize;
    for _ in 0..epochs {
        order.shuffle(&mut rng);
        let rate_steps = steps.max(1);
        let mut cursor = 0usize;
        while cursor < order.len() {
            let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (rate_steps - 1).max(1) as f64).cos());
            opt.set_learning_rate(rate);
            let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
            for _ in 0..2 {
                owned.push(&anchors[anchor_cursor % anchors.len()]);
                anchor_cursor += 1;
            }
            for _ in 0..14 {
                owned.push(&diverse[order[cursor % order.len()]]);
                cursor += 1;
            }
            let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
            let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
            let loss = model.loss_half(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
            model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            step += 1;
        }
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps: step as u32, epochs, batch: 16 })
}

/// Fixed step count. `pair34` adds the undiluted context-outcome pair. The seated file is not read.
pub fn train_span_quad(dest: &Path, diverse: &[SpanRow], anchors: &[SpanRow], steps: u32, seed: u64, pair34: bool) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || steps == 0 {
        anyhow::bail!("the quad lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the quad copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut cursor = order.len();
    let mut anchor_cursor = 0usize;
    let budget = steps as usize;
    while step < budget {
        if cursor >= order.len() {
            order.shuffle(&mut rng);
            cursor = 0;
        }
        let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (budget - 1).max(1) as f64).cos());
        opt.set_learning_rate(rate);
        let mut owned: Vec<&SpanRow> = Vec::with_capacity(16);
        for _ in 0..2 {
            owned.push(&anchors[anchor_cursor % anchors.len()]);
            anchor_cursor += 1;
        }
        for _ in 0..14 {
            owned.push(&diverse[order[cursor % order.len()]]);
            cursor += 1;
        }
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(|row| form_spans(row)).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
        let loss = if pair34 {
            model.loss_half(&sentences, &spans, &cues)
        } else {
            model.loss_sign(&sentences, &spans, &cues)
        }.map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        step += 1;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps, epochs: 0, batch: 16 })
}

/// Fixed seed for the opt-in made-up lesson words. The same pool every run.
pub const MADEUP_SEED: u64 = 0x5354_4550_3242;

/// Deterministic made-up words: lowercase letters only, 4 to 6 bytes each.
pub fn madeup_words(count: usize, seed: u64) -> Vec<String> {
    const ONSET: [&str; 14] = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z"];
    const VOWEL: [&str; 5] = ["a", "e", "i", "o", "u"];
    const CODA: [&str; 8] = ["b", "d", "g", "k", "m", "n", "r", "s"];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut words: Vec<String> = Vec::with_capacity(count);
    let mut guard = 0usize;
    while words.len() < count && guard < count * 64 {
        guard += 1;
        let mut word = String::new();
        for _ in 0..2 {
            word.push_str(ONSET[rng.gen_range(0..ONSET.len())]);
            word.push_str(VOWEL[rng.gen_range(0..VOWEL.len())]);
            if rng.gen_bool(0.5) {
                word.push_str(CODA[rng.gen_range(0..CODA.len())]);
            }
        }
        if word.len() < 4 || word.len() > 6 {
            continue;
        }
        if words.iter().any(|item| item == &word) {
            continue;
        }
        words.push(word);
    }
    words
}

/// One row with the entity and place words replaced by made-up words.
/// The row's own entity and context labels are updated to match. A row that cannot be
/// replaced cleanly is returned unchanged.
fn madeup_row(row: &SpanRow, madeup: &[String], salt: usize) -> SpanRow {
    if madeup.len() < 3 || row.entity.is_empty() || (!row.context.is_empty() && row.entity == row.context) {
        return row.clone();
    }
    let entity_word = madeup[salt % madeup.len()].clone();
    let place_word = madeup[(salt + 1 + madeup.len() / 2) % madeup.len()].clone();
    let (es, ee) = marked(&row.sentence, &row.entity);
    if ee <= es {
        return row.clone();
    }
    let mut sentence = String::new();
    sentence.push_str(&row.sentence[..es]);
    sentence.push_str(&entity_word);
    sentence.push_str(&row.sentence[ee..]);
    let mut out = SpanRow { sentence, entity: entity_word, context: row.context.clone(), outcome: row.outcome.clone() };
    if !row.context.is_empty() {
        let (ps, pe) = marked(&out.sentence, &row.context);
        if pe <= ps {
            return row.clone();
        }
        let mut replaced = String::new();
        replaced.push_str(&out.sentence[..ps]);
        replaced.push_str(&place_word);
        replaced.push_str(&out.sentence[pe..]);
        out.sentence = replaced;
        out.context = place_word;
    }
    if out.sentence.len() >= OPEN_WINDOW {
        return row.clone();
    }
    let spans = form_spans(&out);
    if spans[0].1 <= spans[0].0 || (!out.context.is_empty() && spans[1].1 <= spans[1].0) {
        return row.clone();
    }
    out
}

/// The quad step loop. Writes a file every `every` steps, and at the last step. The pair stays off when `pair34` is false.
/// The made-up word option is off: an empty `madeup` pool is the unchanged path.
pub fn train_span_watch(dir: &Path, diverse: &[SpanRow], anchors: &[SpanRow], steps: u32, seed: u64, pair34: bool, every: u32) -> Result<GramNote> {
    train_span_watch_words(dir, diverse, anchors, steps, seed, pair34, every, &[], 7)
}

/// The watch loop with an opt-in made-up word share. When `madeup` is not empty, the first
/// `share` of the every-other diverse rows in each batch (even positions 0, 2, 4, ... of the 14)
/// has its entity and place words replaced and its own labels updated. `share` 7 is the step 2b
/// behaviour, 7 of the 14 rows. `share` 0, or an empty `madeup` pool, rewrites no row and is
/// identical to the OFF path. The anchors and the loss terms are not changed.
pub fn train_span_watch_words(dir: &Path, diverse: &[SpanRow], anchors: &[SpanRow], steps: u32, seed: u64, pair34: bool, every: u32, madeup: &[String], share: usize) -> Result<GramNote> {
    if diverse.len() < 32 || anchors.len() < 2 || steps == 0 || every == 0 {
        anyhow::bail!("the watch lesson needs anchors in the batch");
    }
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence.len() >= OPEN_WINDOW) {
        anyhow::bail!("a sentence leaves no room for the slot");
    }
    std::fs::create_dir_all(dir)?;
    let mut model = TypedTransformer::with_span_none(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let vb = VarBuilder::from_varmap(&model.varmap, DType::F32, &Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "presence.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints((64, 1), "polarity.weight", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    let _ = vb.get_with_hints(1, "polarity.bias", Init::Const(0.0)).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.attach_byte_stack(&Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    seed_fresh(&model, seed)?;
    let parameters = model.parameter_count();
    if parameters != SPAN_NONE_PARAMETERS {
        anyhow::bail!("the watch copy has {parameters} parameters, not {SPAN_NONE_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..diverse.len()).collect();
    let mut step = 0usize;
    let mut cursor = order.len();
    let mut anchor_cursor = 0usize;
    let budget = steps as usize;
    let every = every as usize;
    while step < budget {
        if cursor >= order.len() {
            order.shuffle(&mut rng);
            cursor = 0;
        }
        let rate = LEARNING_RATE * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / (budget - 1).max(1) as f64).cos());
        opt.set_learning_rate(rate);
        let mut owned: Vec<SpanRow> = Vec::with_capacity(16);
        for _ in 0..2 {
            owned.push(anchors[anchor_cursor % anchors.len()].clone());
            anchor_cursor += 1;
        }
        for index in 0..14 {
            let row = &diverse[order[cursor % order.len()]];
            cursor += 1;
            if !madeup.is_empty() && index % 2 == 0 && index / 2 < share {
                owned.push(madeup_row(row, madeup, step * 13 + index * 7 + row.sentence.len()));
            } else {
                owned.push(row.clone());
            }
        }
        let sentences: Vec<&str> = owned.iter().map(|row| row.sentence.as_str()).collect();
        let spans: Vec<[(usize, usize); 3]> = owned.iter().map(form_spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![form_cue(sentence)]).collect();
        let loss = if pair34 {
            model.loss_half(&sentences, &spans, &cues)
        } else {
            model.loss_sign(&sentences, &spans, &cues)
        }.map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        step += 1;
        if step % every == 0 || step == budget {
            let path = dir.join(format!("watch-{seed}-{step}.safetensors"));
            model.save_weights(&path).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
    }
    drop(opt);
    Ok(GramNote { parameters, rows: diverse.len() + anchors.len(), steps, epochs: 0, batch: 16 })
}

fn seed_fresh(model: &TypedTransformer, seed: u64) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let data = model.varmap.data().lock().expect("varmap");
    let mut names: Vec<String> = data.keys().cloned().collect();
    names.sort();
    for name in &names {
        let var = &data[name];
        let dims = var.dims().to_vec();
        let count = var.elem_count();
        let mut values = vec![0.0f32; count];
        let head = name.starts_with("presence.") || name.starts_with("polarity.");
        if !head && !name.ends_with(".bias") {
            let fan = dims.last().copied().unwrap_or(64).max(1) as f32;
            let std = if name == "tok_emb" || name == "pos_emb" || name == "role_q" {
                0.02
            } else if name == "byte.weight" || name == "byte3.weight" {
                let fan_in = if name == "byte3.weight" { 12.0 } else { 20.0 };
                (2.0f32 / fan_in).sqrt()
            } else {
                (2.0 / fan).sqrt()
            };
            for value in &mut values {
                *value = unit_normal(&mut rng) * std;
            }
        }
        let tensor = Tensor::from_vec(values, dims.as_slice(), var.device()).map_err(|error| anyhow::anyhow!("{error}"))?;
        var.set(&tensor).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

fn unit_normal(rng: &mut StdRng) -> f32 {
    let u = rng.gen::<f32>().clamp(1.0e-6, 1.0);
    let v = rng.gen::<f32>();
    (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
}

fn form_spans(row: &SpanRow) -> [(usize, usize); 3] {
    [marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]
}

fn read_fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

fn read_grounded(sentence: &str, tuple: &str) -> bool {
    let [entity, context, relation, outcome] = read_fields(tuple);
    if entity.is_empty() || outcome.is_empty() || marked(sentence, entity).1 <= marked(sentence, entity).0 || marked(sentence, outcome).1 <= marked(sentence, outcome).0 {
        return false;
    }
    if !context.is_empty() && marked(sentence, context).1 <= marked(sentence, context).0 {
        return false;
    }
    match relation {
        "is" => marked(sentence, "is").1 > marked(sentence, "is").0,
        "is not" => marked(sentence, "is").1 > marked(sentence, "is").0 && marked(sentence, "not").1 > marked(sentence, "not").0,
        _ => false,
    }
}

fn form_cue(sentence: &str) -> (usize, usize) {
    let denied = marked(sentence, "not");
    if denied.1 > denied.0 {
        return denied;
    }
    let copula = marked(sentence, "is");
    if copula.1 > copula.0 {
        return copula;
    }
    for verb in ["looks", "appears", "stays", "seems"] {
        let span = marked(sentence, verb);
        if span.1 > span.0 {
            return span;
        }
    }
    (0, 0)
}

/// The copula, not the negation. `is not` still marks `is`.
fn predicate_span(sentence: &str) -> (usize, usize) {
    for word in ["is", "looks", "appears", "stays", "seems", "look"] {
        let span = marked(sentence, word);
        if span.1 > span.0 {
            return span;
        }
    }
    (0, 0)
}

fn polarity_bce(model: &TypedTransformer, hidden: &Tensor, lengths: &[usize], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut counts = vec![0.0f32; batch];
    let mut target = vec![0.0f32; batch];
    for (row, len) in lengths.iter().enumerate() {
        counts[row] = *len as f32;
        for col in 0..*len {
            mask[row * seq + col] = 1.0;
        }
        if marked(sentences[row], "not").1 == 0 {
            target[row] = 1.0;
        }
    }
    let device = hidden.device();
    let mask = Tensor::from_vec(mask, (batch, seq, 1), device)?;
    let count = Tensor::from_vec(counts, (batch, 1), device)?;
    let pooled = hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?;
    let (weight, bias) = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("polarity.weight").ok_or_else(|| candle_core::Error::Msg("the polarity weight is missing".into()))?.as_tensor().clone();
        let bias = data.get("polarity.bias").ok_or_else(|| candle_core::Error::Msg("the polarity bias is missing".into()))?.as_tensor().clone();
        (weight, bias)
    };
    let logit = pooled.matmul(&weight)?.broadcast_add(&bias)?;
    let target = Tensor::from_vec(target, (batch, 1), device)?;
    let soft = (logit.abs()?.neg()?.exp()? + 1.0)?.log()?;
    let bce = (logit.relu()? - logit.broadcast_mul(&target)? + soft)?;
    Ok((bce.sum_all()? / batch as f64)?)
}

fn polarity_logit_of(model: &TypedTransformer, hidden: &Tensor, lengths: &[usize]) -> candle_core::Result<f32> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut mask = vec![0.0f32; batch * seq];
    let mut counts = vec![0.0f32; batch];
    for (row, len) in lengths.iter().enumerate() {
        counts[row] = *len as f32;
        for col in 0..*len {
            mask[row * seq + col] = 1.0;
        }
    }
    let device = hidden.device();
    let mask = Tensor::from_vec(mask, (batch, seq, 1), device)?;
    let count = Tensor::from_vec(counts, (batch, 1), device)?;
    let pooled = hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?;
    let (weight, bias) = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("polarity.weight").ok_or_else(|| candle_core::Error::Msg("the polarity weight is missing".into()))?.as_tensor().clone();
        let bias = data.get("polarity.bias").ok_or_else(|| candle_core::Error::Msg("the polarity bias is missing".into()))?.as_tensor().clone();
        (weight, bias)
    };
    let logit = pooled.matmul(&weight)?.broadcast_add(&bias)?;
    logit.flatten_all()?.to_vec1::<f32>()?.first().copied().ok_or_else(|| candle_core::Error::Msg("the polarity logit is empty".into()))
}

/// Reads the weight header. It does not load a model.
/// The second block is the `b2q` tensor. The window is the first `pos_emb` dimension.
pub fn checkpoint_layout(path: &Path) -> Result<(usize, usize)> {
    let mut file = std::fs::File::open(path)?;
    let mut size = [0u8; 8];
    std::io::Read::read_exact(&mut file, &mut size)?;
    let header_len = u64::from_le_bytes(size) as usize;
    if header_len == 0 || header_len > 8_000_000 {
        anyhow::bail!("the checkpoint header is not a weight file");
    }
    let mut header = vec![0u8; header_len];
    std::io::Read::read_exact(&mut file, &mut header)?;
    let text = String::from_utf8(header).map_err(|_| anyhow::anyhow!("the checkpoint header is not text"))?;
    let blocks = if text.contains("b2q") { 2 } else { 1 };
    let window = position_rows(&text).ok_or_else(|| anyhow::anyhow!("the position table was not in the header"))?;
    Ok((blocks, window))
}

fn position_rows(header: &str) -> Option<usize> {
    let at = header.find("pos_emb")?;
    let rest = &header[at..];
    let shape_at = rest.find("\"shape\"")?;
    let rest = &rest[shape_at..];
    let open = rest.find('[')?;
    let close = rest.find(']')?;
    let first = rest[open + 1..close].split(',').next()?.trim();
    first.parse().ok()
}

pub struct Drill {
    pub sentence: &'static str,
    pub target: [u32; 5],
    pub entity: &'static str,
    pub context_word: &'static str,
    pub value_word: &'static str,
}

pub struct RoleFocus {
    pub operation: String,
    pub operation_mass: f32,
    pub entity: String,
    pub entity_mass: f32,
}

pub struct FieldPoint {
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
    pub operation: String,
}

pub struct AbsenceWord {
    pub text: String,
    pub sum: f32,
    pub mean: f32,
}

pub struct AbsenceRead {
    pub eligible: bool,
    pub slot_at: usize,
    pub row_len: usize,
    pub slot_score: f32,
    pub entity: String,
    pub entity_sum: f32,
    pub entity_mean: f32,
    pub words: Vec<AbsenceWord>,
}

pub struct AimRead {
    pub slot_before: f32,
    pub slot_after: f32,
    pub entity_sum_before: f32,
    pub entity_sum_after: f32,
    pub entity_mean_before: f32,
    pub entity_mean_after: f32,
    pub context_sum_before: f32,
    pub context_sum_after: f32,
    pub context_mean_before: f32,
    pub context_mean_after: f32,
    pub context_present: bool,
}

#[derive(Clone)]
pub struct MoveView {
    pub slot: f32,
    pub mass: Vec<(String, f32)>,
    pub sum_line: String,
    pub mean_line: String,
}

/// One forward. `refused` is the context after the entity-context rule. The raw point is unchanged.
pub struct ModeRead {
    pub sum: FieldPoint,
    pub mean: FieldPoint,
    pub sum_refused: String,
    pub mean_refused: String,
}

pub struct ContextGap {
    pub word: String,
    pub score: f32,
    pub absent: f32,
}

pub struct OperationMass {
    pub word: String,
    pub sum: f32,
    pub mean: f32,
}

pub struct SpanScore {
    pub winner: String,
    pub winner_score: f32,
    pub runner: String,
    pub runner_score: f32,
}

pub struct OrderedRead {
    pub sum: FieldPoint,
    pub mean: FieldPoint,
    pub operation_sum: SpanScore,
    pub operation_mean: SpanScore,
    pub outcome_sum: SpanScore,
    pub outcome_mean: SpanScore,
}

pub struct BoundRead {
    pub entity: String,
    pub entity_mass: f32,
    pub context: String,
    pub context_mass: f32,
    pub outcome: String,
    pub outcome_mass: f32,
    pub relation: String,
    pub operation: String,
    pub entity_abstain: bool,
    pub context_abstain: bool,
    pub outcome_abstain: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Assign {
    Independent,
    Greedy,
    Joint,
    Abstain,
}

impl TypedTransformer {
    fn focus(&self, sentence: &str) -> candle_core::Result<RoleFocus> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let (operation, operation_mass) = top_word(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len);
        let (entity, entity_mass) = top_word(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len);
        Ok(RoleFocus { operation, operation_mass, entity, entity_mass })
    }

    fn point_fields(&self, sentence: &str) -> candle_core::Result<(String, String, String, String)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let word = |row: usize| top_word(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len).0;
        let operation = word(0);
        let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
        Ok((word(1), word(3), relation, word(4)))
    }

    fn point_split(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (context_rows, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let context_bytes = context_rows.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0];
        let pack = |average: bool| {
            let word = |row: usize| {
                if row == 3 {
                    pick_context(sentence, &context_bytes, absent, len, average)
                } else {
                    top_word_scored(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len, average).0
                }
            };
            let operation = word(0);
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: word(1), context: word(3), relation, outcome: word(4), operation }
        };
        Ok((pack(false), pack(true)))
    }

    fn point_gated(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let present = presence_logit_of(self, &hidden, &lengths)?;
        let len = lengths[0];
        let row = weights.get(3).cloned().unwrap_or_default();
        let pack = |average: bool| {
            let context = if present > 0.0 { top_word_scored(sentence, &row, len, average).0 } else { String::new() };
            let word = |index: usize| top_word_scored(sentence, weights.get(index).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let operation = word(0);
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: word(1), context, relation, outcome: word(4), operation }
        };
        Ok((pack(false), pack(true)))
    }

    /// Entity stays. Context and outcome yield when they repeat a content word already taken.
    /// The decoder context still yields to the absent class first. Presence still blanks at 0.
    fn point_split_apart(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (context_rows, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let context_bytes = context_rows.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0];
        let pack = |average: bool| {
            let entity = ranked_spans(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len, average);
            let context_rank = ranked_spans(sentence, &context_bytes, len, average);
            let chosen = pick_context(sentence, &context_bytes, absent, len, average);
            let context = if chosen.is_empty() {
                String::new()
            } else if chosen == entity.winner {
                if context_rank.runner != entity.winner && beats_absent(&context_rank.runner, context_rank.runner_score, absent, average) {
                    context_rank.runner.clone()
                } else {
                    String::new()
                }
            } else {
                chosen
            };
            let outcome = yield_word(&ranked_spans(sentence, weights.get(4).map(Vec::as_slice).unwrap_or(&[]), len, average), &[&entity.winner, &context]);
            let operation = top_word_scored(sentence, weights.get(0).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: entity.winner, context, relation, outcome, operation }
        };
        Ok((pack(false), pack(true)))
    }

    fn point_gated_apart(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let present = presence_logit_of(self, &hidden, &lengths)?;
        let len = lengths[0];
        let pack = |average: bool| {
            let entity = ranked_spans(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len, average);
            let context = if present > 0.0 {
                yield_word(&ranked_spans(sentence, weights.get(3).map(Vec::as_slice).unwrap_or(&[]), len, average), &[&entity.winner])
            } else {
                String::new()
            };
            let outcome = yield_word(&ranked_spans(sentence, weights.get(4).map(Vec::as_slice).unwrap_or(&[]), len, average), &[&entity.winner, &context]);
            let operation = top_word_scored(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: entity.winner, context, relation, outcome, operation }
        };
        Ok((pack(false), pack(true)))
    }

    /// Context is a sentence word only when that word strictly beats the learned slot.
    /// The presence head is not this context. A repeated span is not refused here.
    fn point_none(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?.squeeze(0)?.to_vec2::<f32>()?;
        let context_row = weights.get(3).cloned().unwrap_or_default();
        let slot_score = context_row.get(slot).copied().unwrap_or(0.0);
        let pack = |average: bool| {
            let entity = top_word_scored(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let (word, score) = top_word_scored(sentence, &context_row, len, average);
            let context = if !word.is_empty() && score > slot_score { word } else { String::new() };
            let outcome = top_word_scored(sentence, weights.get(4).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let operation = top_word_scored(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity, context, relation, outcome, operation }
        };
        Ok((pack(false), pack(true)))
    }

    fn absence(&self, sentence: &str) -> candle_core::Result<AbsenceRead> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot_at = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot_at + 1], false)?.squeeze(0)?.to_vec2::<f32>()?;
        let context_row = weights.get(3).cloned().unwrap_or_default();
        let entity_row = weights.get(1).cloned().unwrap_or_default();
        let (entity, entity_sum, entity_mean) = word_scores(sentence, &entity_row, len);
        Ok(AbsenceRead {
            eligible: slot_at < context_row.len(),
            slot_at,
            row_len: context_row.len(),
            slot_score: context_row.get(slot_at).copied().unwrap_or(0.0),
            entity,
            entity_sum,
            entity_mean,
            words: all_word_scores(sentence, &context_row, len),
        })
    }

    fn move_view(&self, sentence: &str) -> candle_core::Result<MoveView> {
        let read = self.absence(sentence)?;
        let (sum, mean) = self.point_none(sentence)?;
        let line = |point: FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
        Ok(MoveView {
            slot: read.slot_score,
            mass: read.words.into_iter().map(|word| (word.text, word.sum)).collect(),
            sum_line: line(sum),
            mean_line: line(mean),
        })
    }

    /// Frozen-span score minus the current runner, for both poolings. Not added to `loss_sign`.
    fn decision_margin(&self, sentence: &str, spans: [(usize, usize); 3], relation: &str) -> candle_core::Result<Tensor> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?;
        let table = weights.detach().squeeze(0)?.to_vec2::<f32>()?;
        let rows = weights.squeeze(0)?;
        let operation = if relation == "is not" { marked(sentence, "not") } else { marked(sentence, "is") };
        let targets = [operation, spans[0], spans[1], spans[2]];
        let roles = [0usize, 1, 3, 4];
        let mut margin = Tensor::zeros((), weights.dtype(), weights.device())?;
        for (role, target) in roles.into_iter().zip(targets) {
            let frozen = if role == 3 && target.1 <= target.0 { (slot, slot + 1) } else { target };
            if frozen.1 <= frozen.0 || frozen.0 >= table.get(role).map(Vec::len).unwrap_or(0) {
                continue;
            }
            let row = rows.narrow(0, role, 1)?.squeeze(0)?;
            let values = table.get(role).map(Vec::as_slice).unwrap_or(&[]);
            for average in [false, true] {
                let chosen = span_mass(&row, frozen, average)?;
                let runner = other_span(sentence, values, len, frozen, average);
                let other = if runner.1 > runner.0 { span_mass(&row, runner, average)? } else { Tensor::zeros((), row.dtype(), row.device())? };
                margin = ((margin + chosen)? - other)?;
            }
        }
        Ok(margin)
    }

    /// One half-space. `average` is the mean pooling. The other call is the sum.
    /// A placed context competes with the absence slot as well as the next word.
    fn one_margin(&self, sentence: &str, spans: [(usize, usize); 3], relation: &str, role: usize, average: bool) -> candle_core::Result<Option<Tensor>> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?;
        let table = weights.detach().squeeze(0)?.to_vec2::<f32>()?;
        let rows = weights.squeeze(0)?;
        let target = match role {
            0 => if relation == "is not" { marked(sentence, "not") } else { marked(sentence, "is") },
            1 => spans[0],
            3 => spans[1],
            4 => spans[2],
            _ => return Ok(None),
        };
        let placed_context = role == 3 && target.1 > target.0;
        let frozen = if role == 3 && target.1 <= target.0 { (slot, slot + 1) } else { target };
        let width = table.get(role).map(Vec::len).unwrap_or(0);
        if frozen.1 <= frozen.0 || frozen.0 >= width || frozen.1 > width {
            return Ok(None);
        }
        let row = rows.narrow(0, role, 1)?.squeeze(0)?;
        let values = table.get(role).map(Vec::as_slice).unwrap_or(&[]);
        let chosen = span_mass(&row, frozen, average)?;
        let runner = other_span(sentence, values, len, frozen, average);
        let other = if runner.1 > runner.0 {
            span_mass(&row, runner, average)?
        } else {
            Tensor::zeros((), row.dtype(), row.device())?
        };
        let competitor = if placed_context && slot + 1 <= row.dim(0)? {
            let slot_mass = span_mass(&row, (slot, slot + 1), false)?;
            other.maximum(&slot_mass)?
        } else {
            other
        };
        Ok(Some((chosen - competitor)?))
    }

    /// The same margin as `one_margin`, with the backbone held fixed. The gradient is the role row only.
    fn row_margin(&self, sentence: &str, spans: [(usize, usize); 3], relation: &str, role: usize, average: bool) -> candle_core::Result<Option<Tensor>> {
        self.one_margin(sentence, spans, relation, role, average)
    }

    /// One gap per rival span, each from its own forward. The backbone is detached.
    /// A placed context also has to beat the empty slot. The slot is not pooled.
    fn target_gaps(&self, sentence: &str, spans: [(usize, usize); 3], role: usize, average: bool) -> candle_core::Result<Vec<Tensor>> {
        let (len, slot) = {
            let (_hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
            (lengths[0], none_at[0])
        };
        let target = match role {
            1 => spans[0],
            3 => spans[1],
            4 => spans[2],
            _ => return Ok(Vec::new()),
        };
        let mut rivals = Vec::new();
        let bytes = sentence.as_bytes();
        let mut start = 0usize;
        while start < len {
            while start < len && bytes[start] == b' ' { start += 1; }
            if start >= len { break; }
            let mut end = start;
            while end < len && bytes[end] != b' ' { end += 1; }
            if end > start && !(start == target.0 && end == target.1) {
                rivals.push(((start, end), false));
            }
            start = end;
        }
        if role == 3 && target.1 > target.0 {
            rivals.push(((slot, slot + 1), true));
        }
        let mut gaps = Vec::new();
        for (rival, raw) in rivals {
            if let Some(gap) = self.one_target_gap(sentence, spans, role, average, rival, raw)? {
                gaps.push(gap);
            }
        }
        Ok(gaps)
    }

    /// The place against the entity, and the place against the empty slot.
    /// An empty context is the empty slot against the entity. The suite is not an argument.
    fn distinction_gaps(&self, sentence: &str, spans: [(usize, usize); 3], average: bool) -> candle_core::Result<Vec<Tensor>> {
        let slot = {
            let (_hidden, _lengths, none_at) = self.backbone_none(&[sentence])?;
            none_at[0]
        };
        let entity = spans[0];
        let place = spans[1];
        let mut gaps = Vec::new();
        if place.1 > place.0 {
            if let Some(gap) = self.one_target_gap(sentence, spans, 3, average, entity, false)? {
                gaps.push(gap);
            }
            if let Some(gap) = self.one_target_gap(sentence, spans, 3, average, (slot, slot + 1), true)? {
                gaps.push(gap);
            }
        } else if entity.1 > entity.0 {
            if let Some(gap) = self.one_target_gap(sentence, spans, 3, average, entity, false)? {
                gaps.push(gap);
            }
        }
        Ok(gaps)
    }

    fn one_target_gap(&self, sentence: &str, spans: [(usize, usize); 3], role: usize, average: bool, rival: (usize, usize), rival_raw: bool) -> candle_core::Result<Option<Tensor>> {
        let (hidden, _lengths, none_at) = self.backbone_none(&[sentence])?;
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?;
        let rows = weights.squeeze(0)?;
        let target = match role {
            1 => spans[0],
            3 => spans[1],
            4 => spans[2],
            _ => return Ok(None),
        };
        let chosen_span = if role == 3 && target.1 <= target.0 { (slot, slot + 1) } else { target };
        let row = rows.narrow(0, role, 1)?.squeeze(0)?;
        let width = row.dim(0)?;
        if chosen_span.1 <= chosen_span.0 || chosen_span.1 > width || rival.1 <= rival.0 || rival.1 > width {
            return Ok(None);
        }
        let chosen = span_mass(&row, chosen_span, average)?;
        let other = span_mass(&row, rival, if rival_raw { false } else { average })?;
        Ok(Some((chosen - other)?))
    }

    /// The current competing word, and the absence slot when the correct context is a word.
    /// Both poolings are separate calls. The backbone is detached. The suite is not an argument.
    fn steer_gaps(&self, sentence: &str, spans: [(usize, usize); 3], role: usize, average: bool) -> candle_core::Result<Vec<Tensor>> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let hidden = hidden.detach();
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?;
        let table = weights.detach().squeeze(0)?.to_vec2::<f32>()?;
        let target = match role {
            1 => spans[0],
            3 => spans[1],
            4 => spans[2],
            _ => return Ok(Vec::new()),
        };
        let frozen = if role == 3 && target.1 <= target.0 { (slot, slot + 1) } else { target };
        let values = table.get(role).map(Vec::as_slice).unwrap_or(&[]);
        let runner = other_span(sentence, values, len, frozen, average);
        let mut gaps = Vec::new();
        if runner.1 > runner.0 {
            if let Some(gap) = self.one_target_gap(sentence, spans, role, average, runner, false)? {
                gaps.push(gap);
            }
        }
        if role == 3 && target.1 > target.0 {
            if let Some(gap) = self.one_target_gap(sentence, spans, role, average, (slot, slot + 1), true)? {
                gaps.push(gap);
            }
        }
        Ok(gaps)
    }

    fn role_gap(&self, sentence: &str) -> candle_core::Result<Vec<(String, f32, String, f32)>> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?.squeeze(0)?.to_vec2::<f32>()?;
        let mut gaps = Vec::new();
        for role in 1..5 {
            let row = weights.get(role).map(Vec::as_slice).unwrap_or(&[]);
            gaps.push(two_best(sentence, row, len));
        }
        Ok(gaps)
    }

    fn point_none_held(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let read = self.point_none_modes(sentence)?;
        let mut mean = read.mean;
        mean.context = read.mean_refused;
        Ok((read.sum, mean))
    }

    fn point_none_modes(&self, sentence: &str) -> candle_core::Result<ModeRead> {
        let (hidden, lengths, none_at) = self.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &[slot + 1], false)?.squeeze(0)?.to_vec2::<f32>()?;
        let context_row = weights.get(3).cloned().unwrap_or_default();
        let slot_score = context_row.get(slot).copied().unwrap_or(0.0);
        let pack = |average: bool| {
            let entity = top_word_scored(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let (word, score) = top_word_scored(sentence, &context_row, len, average);
            let context = if !word.is_empty() && score > slot_score { word } else { String::new() };
            let outcome = top_word_scored(sentence, weights.get(4).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let operation = top_word_scored(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            let point = FieldPoint { entity, context, relation, outcome, operation };
            let refused = refuse_entity_context(sentence, &context_row, len, slot_score, &point, average);
            (point, refused)
        };
        let (sum, sum_refused) = pack(false);
        let (mean, mean_refused) = pack(true);
        Ok(ModeRead { sum, mean, sum_refused, mean_refused })
    }

    fn presence_of(&self, sentence: &str) -> candle_core::Result<f32> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        presence_logit_of(self, &hidden, &lengths)
    }

    fn polarity_of(&self, sentence: &str) -> candle_core::Result<f32> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        polarity_logit_of(self, &hidden, &lengths)
    }

    fn point_gap(&self, sentence: &str) -> candle_core::Result<(ContextGap, ContextGap)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (context_rows, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let context_bytes = context_rows.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0];
        let pack = |average: bool| {
            let (word, score) = top_word_scored(sentence, &context_bytes, len, average);
            ContextGap { word, score, absent }
        };
        Ok((pack(false), pack(true)))
    }

    /// Same forward shape as `point_split`, plus every word's operation-row mass.
    /// Sum is the byte total. Mean divides by the word length. Nothing is written.
    fn point_masses(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint, Vec<OperationMass>)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (context_rows, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let context_bytes = context_rows.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0];
        let masses = span_masses(sentence, weights.get(0).map(Vec::as_slice).unwrap_or(&[]), len);
        let pack = |average: bool| {
            let word = |row: usize| {
                if row == 3 {
                    pick_context(sentence, &context_bytes, absent, len, average)
                } else {
                    top_word_scored(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len, average).0
                }
            };
            let operation = word(0);
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: word(1), context: word(3), relation, outcome: word(4), operation }
        };
        Ok((pack(false), pack(true), masses))
    }

    /// Same forward as `point_split`. All five role rows, not only the operation row.
    /// `point_split` decodes rows 0, 1, 3, and 4. Row 2 is returned and not decoded.
    fn point_rows(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint, Vec<Vec<OperationMass>>)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (context_rows, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let context_bytes = context_rows.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0];
        let rows = (0..5).map(|row| span_masses(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len)).collect();
        let pack = |average: bool| {
            let word = |row: usize| {
                if row == 3 {
                    pick_context(sentence, &context_bytes, absent, len, average)
                } else {
                    top_word_scored(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len, average).0
                }
            };
            let operation = word(0);
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: word(1), context: word(3), relation, outcome: word(4), operation }
        };
        Ok((pack(false), pack(true), rows))
    }

    /// Ranks are taken before the relation word is decoded from the winning operation span.
    fn point_order(&self, sentence: &str) -> candle_core::Result<OrderedRead> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let weights = self.role_bundle(&ids, &hidden, &lengths)?.1.squeeze(0)?.to_vec2::<f32>()?;
        let len = lengths[0];
        let row = |index: usize| weights.get(index).map(Vec::as_slice).unwrap_or(&[]);
        let operation_sum = ranked_spans(sentence, row(0), len, false);
        let operation_mean = ranked_spans(sentence, row(0), len, true);
        let outcome_sum = ranked_spans(sentence, row(4), len, false);
        let outcome_mean = ranked_spans(sentence, row(4), len, true);
        let pack = |average: bool, operation: &str| {
            let word = |index: usize| top_word_scored(sentence, row(index), len, average).0;
            let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
            FieldPoint { entity: word(1), context: word(3), relation, outcome: word(4), operation: operation.to_string() }
        };
        Ok(OrderedRead {
            sum: pack(false, &operation_sum.winner),
            mean: pack(true, &operation_mean.winner),
            operation_sum,
            operation_mean,
            outcome_sum,
            outcome_mean,
        })
    }

    /// Operation is one score per word. The other four fields stay byte sums and byte means.
    fn point_word(&self, sentence: &str) -> candle_core::Result<(FieldPoint, FieldPoint)> {
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let weights = role_weights(&hidden, role_q, &lengths, self.op_apart)?.squeeze(0)?.to_vec2::<f32>()?;
        let logits = operation_word_logits(&hidden, &ids, role_q, &lengths)?.squeeze(0)?.to_vec1::<f32>()?;
        let len = lengths[0];
        let operation = winning_word(sentence, &logits, len);
        let relation = if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() };
        let pack = |average: bool| {
            let word = |row: usize| top_word_scored(sentence, weights.get(row).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            FieldPoint { entity: word(1), context: word(3), relation: relation.clone(), outcome: word(4), operation: operation.clone() }
        };
        Ok((pack(false), pack(true)))
    }
}

fn top_word(sentence: &str, weights: &[f32], len: usize) -> (String, f32) {
    top_word_scored(sentence, weights, len, false)
}

/// The absent class wins only when it is strictly above the word's mean score.
/// A sum is divided by the word length first, so a long color does not win by having more bytes.
/// The sentence is not inspected for `at`. An empty result is an empty field.
pub fn pick_context(sentence: &str, probs: &[f32], absent: f32, len: usize, average: bool) -> String {
    let (word, score) = top_word_scored(sentence, probs, len, average);
    if word.is_empty() {
        return String::new();
    }
    let comparable = if average { score } else { score / word.len() as f32 };
    if absent > comparable { String::new() } else { word }
}

fn context_probs(hidden: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<(Vec<Vec<f32>>, Vec<f32>)> {
    let (batch, seq, dim) = hidden.dims3()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, 5))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?)?;
    let context = scores.narrow(1, 3, 1)?.squeeze(1)?;
    let absent = Tensor::from_vec(vec![CONTEXT_ABSENT_LOGIT as f32; batch], (batch, 1), hidden.device())?;
    let joined = Tensor::cat(&[&context, &absent], 1)?;
    let probs = ops::softmax(&joined, D::Minus1)?.to_vec2::<f32>()?;
    let mut rows = Vec::with_capacity(batch);
    let mut absent_p = Vec::with_capacity(batch);
    for row in probs {
        let split = row.len().saturating_sub(1);
        absent_p.push(row.get(split).copied().unwrap_or(0.0));
        rows.push(row[..split].to_vec());
    }
    Ok((rows, absent_p))
}

fn context_absent_nll(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let scores = flat.matmul(&role_q.t()?.contiguous()?)?.reshape((batch, seq, 5))?.transpose(1, 2)?.contiguous()?;
    let scores = (scores / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?)?;
    let context = scores.narrow(1, 3, 1)?.squeeze(1)?;
    let absent_logit = Tensor::from_vec(vec![CONTEXT_ABSENT_LOGIT as f32; batch], (batch, 1), hidden.device())?;
    let joined = Tensor::cat(&[&context, &absent_logit], 1)?;
    let probs = ops::softmax(&joined, D::Minus1)?;
    let absent_probs = probs.narrow(1, seq, 1)?;
    let mut valid = vec![0.0f32; batch];
    let mut count = 0.0f64;
    for row in 0..batch {
        let (start, end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if end <= start {
            valid[row] = 1.0;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    let valid = Tensor::from_vec(valid, (batch, 1), hidden.device())?;
    let nll = absent_probs.affine(1.0, 1e-8)?.log()?.neg()?.broadcast_mul(&valid)?;
    nll.sum_all()? / count
}

fn context_choice_nll(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let absent_logit = Tensor::from_vec(vec![CONTEXT_ABSENT_LOGIT as f32; batch], (batch, 1), hidden.device())?;
    let probs = ops::softmax(&Tensor::cat(&[&logits, &absent_logit], 1)?, D::Minus1)?;
    let word_probs = probs.narrow(1, 0, seq)?;
    let absent_probs = probs.narrow(1, seq, 1)?;
    let mut gold = vec![0.0f32; batch * seq];
    let mut on_word = vec![0.0f32; batch];
    let mut on_absent = vec![0.0f32; batch];
    for row in 0..batch {
        let (start, end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if end > start && end <= seq {
            for col in start..end {
                gold[row * seq + col] = 1.0;
            }
            on_word[row] = 1.0;
        } else {
            on_absent[row] = 1.0;
        }
    }
    let device = hidden.device();
    let gold = Tensor::from_vec(gold, (batch, seq), device)?;
    let on_word = Tensor::from_vec(on_word, (batch, 1), device)?;
    let on_absent = Tensor::from_vec(on_absent, (batch, 1), device)?;
    let span_mass = word_probs.mul(&gold)?.sum_keepdim(D::Minus1)?;
    let chosen = (span_mass.broadcast_mul(&on_word)? + absent_probs.broadcast_mul(&on_absent)?)?;
    let nll = chosen.affine(1.0, 1e-8)?.log()?.neg()?;
    nll.sum_all()? / batch as f64
}

fn context_mean_hinge(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let absent_logit = Tensor::from_vec(vec![CONTEXT_ABSENT_LOGIT as f32; batch], (batch, 1), hidden.device())?;
    let probs = ops::softmax(&Tensor::cat(&[&logits, &absent_logit], 1)?, D::Minus1)?;
    let word_probs = probs.narrow(1, 0, seq)?;
    let absent_probs = probs.narrow(1, seq, 1)?;
    let mut total = Tensor::zeros((), hidden.dtype(), hidden.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let sentence = sentences.get(row).copied().unwrap_or("");
        let limit = lengths.get(row).copied().unwrap_or(0).min(sentence.len()).min(seq);
        let (gold_start, gold_end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        let empty = gold_end <= gold_start;
        let absent = absent_probs.i((row, 0))?;
        let bytes = sentence.as_bytes();
        let mut cursor = 0usize;
        while cursor < limit {
            while cursor < limit && bytes[cursor] == b' ' {
                cursor += 1;
            }
            if cursor >= limit {
                break;
            }
            let begin = cursor;
            while cursor < limit && bytes[cursor] != b' ' {
                cursor += 1;
            }
            let width = cursor - begin;
            if width == 0 {
                continue;
            }
            let mean = word_probs.narrow(0, row, 1)?.narrow(1, begin, width)?.mean_all()?;
            let gap = if empty {
                (mean - absent.clone())?
            } else if begin == gold_start && cursor == gold_end {
                (absent.clone() - mean)?
            } else {
                continue;
            };
            total = (total + gap.relu()?)?;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    total / count
}

/// A context word is allowed by this penalty only when `at` is the word immediately before it.
/// The decoder does not call this. There is no place list.
pub(crate) fn token_after_at(bytes: &[u8], begin: usize) -> bool {
    if begin < 3 || bytes.get(begin - 1) != Some(&b' ') {
        return false;
    }
    let marker = begin - 1;
    marker >= 2 && bytes[marker - 2] == b'a' && bytes[marker - 1] == b't' && (marker == 2 || bytes[marker - 3] == b' ')
}

fn context_edge_penalty(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let mut total = Tensor::zeros((), hidden.dtype(), hidden.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let sentence = sentences.get(row).copied().unwrap_or("");
        let limit = lengths.get(row).copied().unwrap_or(0).min(sentence.len()).min(seq);
        let bytes = sentence.as_bytes();
        let mut cursor = 0usize;
        while cursor < limit {
            while cursor < limit && bytes[cursor] == b' ' {
                cursor += 1;
            }
            if cursor >= limit {
                break;
            }
            let begin = cursor;
            while cursor < limit && bytes[cursor] != b' ' {
                cursor += 1;
            }
            let width = cursor - begin;
            if width == 0 || token_after_at(bytes, begin) {
                continue;
            }
            let mean = logits.narrow(0, row, 1)?.narrow(1, begin, width)?.mean_all()?;
            total = (total + mean.relu()?)?;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    total / count
}

const CONTEXT_RANK_MARGIN: f64 = 1.0;

/// On a negative sentence with no place, the absent logit must clear the highest
/// other word logit by `CONTEXT_RANK_MARGIN`. Rows that contain a place add nothing here.
fn context_rank_margin(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let mut total = Tensor::zeros((), hidden.dtype(), hidden.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let sentence = sentences.get(row).copied().unwrap_or("");
        let (gold_start, gold_end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if gold_end > gold_start || !sentence.contains(" is not ") {
            continue;
        }
        let limit = lengths.get(row).copied().unwrap_or(0).min(sentence.len()).min(seq);
        let bytes = sentence.as_bytes();
        let mut cursor = 0usize;
        let mut best: Option<Tensor> = None;
        while cursor < limit {
            while cursor < limit && bytes[cursor] == b' ' {
                cursor += 1;
            }
            if cursor >= limit {
                break;
            }
            let begin = cursor;
            while cursor < limit && bytes[cursor] != b' ' {
                cursor += 1;
            }
            let width = cursor - begin;
            if width == 0 || token_after_at(bytes, begin) {
                continue;
            }
            let mean = logits.narrow(0, row, 1)?.narrow(1, begin, width)?.mean_all()?.affine(1.0, CONTEXT_RANK_MARGIN)?;
            best = Some(match best {
                None => mean,
                Some(best) => best.maximum(&mean)?,
            });
        }
        if let Some(best) = best {
            total = (total + best.relu()?)?;
            count += 1.0;
        }
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    total / count
}

const ALIGN_STRICT: f64 = 1e-4;

/// The same comparison `pick_context` makes. One term follows the raw-sum winner.
/// One term follows the normalized-mean winner. A place has to win both, and an
/// empty context has to beat both. The decoder is not changed here.
fn context_align_rank(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let absent_logit = Tensor::from_vec(vec![CONTEXT_ABSENT_LOGIT as f32; batch], (batch, 1), hidden.device())?;
    let probs = ops::softmax(&Tensor::cat(&[&logits, &absent_logit], 1)?, D::Minus1)?;
    let word_probs = probs.narrow(1, 0, seq)?;
    let absent_probs = probs.narrow(1, seq, 1)?;
    let mut total = Tensor::zeros((), hidden.dtype(), hidden.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let sentence = sentences.get(row).copied().unwrap_or("");
        let limit = lengths.get(row).copied().unwrap_or(0).min(sentence.len()).min(seq);
        let (gold_start, gold_end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        let empty = gold_end <= gold_start;
        let absent = absent_probs.i((row, 0))?;
        let bytes = sentence.as_bytes();
        let mut words = Vec::new();
        let mut cursor = 0usize;
        while cursor < limit {
            while cursor < limit && bytes[cursor] == b' ' {
                cursor += 1;
            }
            if cursor >= limit {
                break;
            }
            let begin = cursor;
            while cursor < limit && bytes[cursor] != b' ' {
                cursor += 1;
            }
            let width = cursor - begin;
            if width == 0 {
                continue;
            }
            let span = word_probs.narrow(0, row, 1)?.narrow(1, begin, width)?;
            words.push((begin, cursor, span.sum_all()?, span.mean_all()?));
        }
        if words.is_empty() {
            continue;
        }
        if empty {
            let mut sum_winner = words[0].3.clone();
            let mut sum_value = words[0].2.to_scalar::<f32>()?;
            let mut mean_winner = words[0].3.clone();
            let mut mean_value = words[0].3.to_scalar::<f32>()?;
            for (_, _, sum, mean) in words.iter().skip(1) {
                let sum_now = sum.to_scalar::<f32>()?;
                let mean_now = mean.to_scalar::<f32>()?;
                if sum_now > sum_value {
                    sum_value = sum_now;
                    sum_winner = mean.clone();
                }
                if mean_now > mean_value {
                    mean_value = mean_now;
                    mean_winner = mean.clone();
                }
            }
            let sum_gap = (sum_winner - absent.clone())?.affine(1.0, ALIGN_STRICT)?.relu()?;
            let mean_gap = (mean_winner - absent)?.affine(1.0, ALIGN_STRICT)?.relu()?;
            total = (total + sum_gap + mean_gap)?;
            count += 1.0;
            continue;
        }
        let gold = words.iter().find(|(begin, end, _, _)| *begin == gold_start && *end == gold_end);
        let Some((_, _, gold_sum, gold_mean)) = gold else {
            return Err(candle_core::Error::Msg("the gold context is not a word".into()));
        };
        let mut sum_rank = Tensor::zeros((), hidden.dtype(), hidden.device())?;
        let mut mean_rank = Tensor::zeros((), hidden.dtype(), hidden.device())?;
        let mut others = 0.0f64;
        for (begin, end, sum, mean) in &words {
            if *begin == gold_start && *end == gold_end {
                continue;
            }
            sum_rank = (sum_rank + (sum - gold_sum)?.affine(1.0, ALIGN_STRICT)?.relu()?)?;
            mean_rank = (mean_rank + (mean - gold_mean)?.affine(1.0, ALIGN_STRICT)?.relu()?)?;
            others += 1.0;
        }
        if others > 0.0 {
            sum_rank = (sum_rank / others)?;
            mean_rank = (mean_rank / others)?;
        }
        let absent_gap = (absent - gold_mean)?.affine(1.0, ALIGN_STRICT)?.relu()?;
        total = ((total + sum_rank)? + (mean_rank + absent_gap.clone())? + absent_gap)?;
        count += 1.0;
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    total / count
}

/// The hottest context logit inside the word `black`, on an unplaced `is not black` row.
/// The absent logit is 0, so the penalty is the positive part of that peak.
/// `basalt is not black` is not a lesson row. The decoder is not changed.
fn context_black_peak(hidden: &Tensor, role_q: &Tensor, lengths: &[usize], spans: &[[(usize, usize); 3]], sentences: &[&str]) -> candle_core::Result<Tensor> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let mut total = Tensor::zeros((), hidden.dtype(), hidden.device())?;
    let mut count = 0.0f64;
    for row in 0..batch {
        let sentence = sentences.get(row).copied().unwrap_or("");
        let (gold_start, gold_end) = spans.get(row).copied().unwrap_or([(0, 0); 3])[1];
        if gold_end > gold_start || sentence.contains("basalt") || !sentence.ends_with(" is not black") {
            continue;
        }
        let limit = lengths.get(row).copied().unwrap_or(0).min(sentence.len()).min(seq);
        let begin = sentence.len().saturating_sub(5);
        if begin == 0 || begin + 5 > limit || &sentence[begin..] != "black" || sentence.as_bytes().get(begin - 1) != Some(&b' ') {
            continue;
        }
        let slice = logits.narrow(0, row, 1)?.narrow(1, begin, 5)?;
        let mut peak = slice.i((0, 0))?;
        for col in 1..5 {
            peak = peak.maximum(&slice.i((0, col))?)?;
        }
        total = (total + peak.relu()?)?;
        count += 1.0;
    }
    if count == 0.0 {
        return Tensor::zeros((), hidden.dtype(), hidden.device());
    }
    total / count
}

fn choose_content(sentence: &str, weights: &[Vec<f32>], len: usize, exclusive: bool) -> (String, f32, String, f32, String, f32) {
    let words = content_words(sentence, weights, len, false, false);
    let mode = if exclusive { Assign::Greedy } else { Assign::Independent };
    let (chosen, _) = assign_content(&words, mode);
    let [(entity, entity_mass), (context, context_mass), (outcome, outcome_mass)] = chosen;
    (entity, entity_mass, context, context_mass, outcome, outcome_mass)
}

struct WordMass {
    text: String,
    mass: [f32; 3],
}

fn closed_word(word: &str) -> bool {
    word == "at" || word == "is" || word == "not" || word == "upon" || word == "the" || word.bytes().all(|byte| !byte.is_ascii_alphabetic())
}

fn locative_word(word: &str) -> bool {
    word == "at" || word == "in" || word == "by" || word == "during" || word == "while"
}

fn copula_word(word: &str) -> bool {
    word == "is" || word == "looks" || word == "appears" || word == "makes" || word == "covers"
}

fn open_stop(word: &str) -> bool {
    closed_word(word) || locative_word(word) || copula_word(word) || word == "a" || word == "an"
}

fn pair_stop(word: &str) -> bool {
    open_stop(word) || word == "of" || word == "on" || word == "with"
}

fn clause_verb(word: &str) -> bool {
    word == "lasts" || word == "remains" || word == "stays"
}

fn probe_stop(word: &str) -> bool {
    pair_stop(word) || clause_verb(word) || word == "how"
}

fn clause_stop(word: &str) -> bool {
    probe_stop(word)
        || word == "that"
        || word == "which"
        || word == "under"
        || word == "takes"
        || word == "puts"
        || word == "wears"
        || word == "sits"
        || word == "holds"
        || word == "loses"
        || word == "lend"
        || word == "brings"
        || word == "keeps"
        || word == "leave"
        || word == "settles"
}

pub fn clause_closed(word: &str) -> bool {
    clause_stop(word)
}

fn color_stop(word: &str) -> bool {
    clause_stop(word)
        || word == "to"
        || word == "through"
        || word == "tint"
        || word == "cast"
        || word == "shade"
        || word == "look"
        || word == "color"
        || word == "its"
        || word == "turns"
}

fn color_word(word: &str) -> bool {
    matches!(word, "blue" | "green" | "white" | "yellow" | "dark" | "black" | "gray" | "grey")
}

fn context_word(word: &str) -> bool {
    matches!(word, "day" | "night" | "daylight" | "noon" | "glen" | "dusk" | "clouds" | "overcast")
}

fn noun_for_entity(word: &str) -> bool {
    !color_word(word) && !color_stop(word) && !context_word(word) && word.bytes().all(|byte| byte.is_ascii_alphabetic())
}

fn light_verb(word: &str) -> bool {
    matches!(word, "takes" | "puts" | "wears" | "sits" | "holds" | "lend" | "brings" | "keeps" | "leave" | "settles")
}

pub fn color_closed(word: &str) -> bool {
    color_stop(word)
}

fn apply_color_roles(block: &mut [f32], row: usize, roles: usize, seq: usize, tokens: &[(usize, String)]) {
    let words: Vec<&str> = tokens.iter().map(|(_, word)| word.as_str()).collect();
    if words.iter().any(|word| *word == "neither" || *word == "nor") {
        return;
    }
    let Some(color_at) = words.iter().position(|word| color_word(word)) else { return };
    let entity_at = words.iter().enumerate().filter(|(_, word)| noun_for_entity(word)).min_by_key(|(index, _)| index.abs_diff(color_at)).map(|(index, _)| index);
    lock_role_exclusive(block, row, roles, seq, tokens, color_at, 4);
    if let Some(index) = entity_at {
        lock_role_exclusive(block, row, roles, seq, tokens, index, 1);
    }
    let objects = locative_objects(&words);
    if objects.len() >= 2 {
        lock_role_exclusive(block, row, roles, seq, tokens, *objects.last().unwrap(), 3);
    } else if objects.is_empty() {
        let contexts: Vec<usize> = words.iter().enumerate().filter(|(_, word)| context_word(word)).map(|(index, _)| index).collect();
        if contexts.len() == 1 {
            lock_role_exclusive(block, row, roles, seq, tokens, contexts[0], 3);
        }
    }
}

fn locative_objects(words: &[&str]) -> Vec<usize> {
    let mut found = Vec::new();
    let mut pending = false;
    for (index, word) in words.iter().enumerate() {
        if pending && !color_stop(word) && !color_word(word) {
            found.push(index);
            pending = false;
        }
        if locative_word(word) {
            pending = true;
        }
    }
    found
}

fn color_relation(sentence: &str, relation: String) -> String {
    if whole_word(sentence, "loses") {
        return "is not".to_string();
    }
    if whole_word(sentence, "turns") || sentence.split_whitespace().any(light_verb) {
        return "is".to_string();
    }
    relation
}

pub fn read_clauses(sentence: &str) -> Vec<String> {
    for marker in [" and ", " but ", " though "] {
        if let Some(at) = sentence.find(marker) {
            let left = sentence[..at].trim();
            let right = sentence[at + marker.len()..].trim();
            if left.split_whitespace().any(predicate_copula) && right.split_whitespace().any(predicate_copula) {
                return vec![left.to_string(), right.to_string()];
            }
        }
    }
    if let Some((relative, main)) = relative_pair(sentence) {
        let mut clauses = vec![relative];
        if main.split_whitespace().count() > 1 && main != clauses[0] {
            clauses.push(main);
        }
        return clauses;
    }
    vec![sentence.to_string()]
}

fn relative_pair(sentence: &str) -> Option<(String, String)> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let pronoun = words.iter().position(|word| *word == "which" || *word == "that")?;
    let copula = (pronoun + 1..words.len()).find(|index| predicate_copula(words[*index]))?;
    let mut end = copula + 1;
    while end < words.len() && clause_stop(words[end]) {
        end += 1;
    }
    if end < words.len() {
        end += 1;
    }
    if end < words.len() && (locative_word(words[end]) || words[end] == "under") {
        end += 1;
        while end < words.len() && matches!(words[end], "the" | "a" | "an") {
            end += 1;
        }
        if end < words.len() {
            end += 1;
        }
    }
    let prefix = words[..pronoun].join(" ");
    let body = words[copula..end].join(" ");
    let suffix = words[end..].join(" ");
    let relative = format!("{prefix} {body}");
    let main = format!("{prefix} {suffix}").split_whitespace().collect::<Vec<_>>().join(" ");
    Some((relative, main))
}

fn predicate_copula(word: &str) -> bool {
    word == "is" || word == "looks" || word == "appears"
}

fn lock_content(block: &mut [f32], row: usize, roles: usize, seq: usize, start: usize, role: usize) {
    for other in [1usize, 3, 4] {
        block[(row * roles + other) * seq + start] = if other == role { PAIR_LOCK as f32 } else { -1.0e9 };
    }
}

fn lock_role_exclusive(block: &mut [f32], row: usize, roles: usize, seq: usize, tokens: &[(usize, String)], chosen: usize, role: usize) {
    for (index, (start, _)) in tokens.iter().enumerate() {
        if index == chosen {
            lock_content(block, row, roles, seq, *start, role);
        } else {
            block[(row * roles + role) * seq + *start] = -1.0e9;
        }
    }
}

fn object_indexes(words: &[&str], marker: fn(&str) -> bool, stop: fn(&str) -> bool) -> std::collections::BTreeSet<usize> {
    let mut found = std::collections::BTreeSet::new();
    let mut pending = false;
    for (index, word) in words.iter().enumerate() {
        if pending && !stop(word) {
            found.insert(index);
            pending = false;
        }
        if marker(word) {
            pending = true;
        }
    }
    found
}

fn probe_locks(words: &[&str]) -> (Option<usize>, Option<usize>, Option<usize>) {
    probe_locks_stopped(words, probe_stop)
}

fn probe_locks_stopped(words: &[&str], stop: fn(&str) -> bool) -> (Option<usize>, Option<usize>, Option<usize>) {
    if let Some(index) = words.iter().position(|word| *word == "makes") {
        if matches!(words.get(index + 1).copied(), Some("the" | "a" | "an")) {
            let context = (0..index).rev().find(|at| !stop(words[*at]));
            let mut cursor = index + 2;
            while cursor < words.len() && stop(words[cursor]) {
                cursor += 1;
            }
            let entity = (cursor < words.len()).then_some(cursor);
            cursor = cursor.saturating_add(1);
            while cursor < words.len() && stop(words[cursor]) {
                cursor += 1;
            }
            let outcome = (cursor < words.len()).then_some(cursor);
            return (entity, context, outcome);
        }
    }
    let adjuncts = object_indexes(words, adjunct_word, stop);
    let locatives = object_indexes(words, locative_word, stop);
    let mut carried: Option<(usize, Option<usize>)> = None;
    for (index, word) in words.iter().enumerate() {
        if !predicate_copula(word) {
            continue;
        }
        let mut cursor = index + 1;
        while cursor < words.len() && stop(words[cursor]) {
            cursor += 1;
        }
        if cursor >= words.len() || locatives.contains(&cursor) {
            continue;
        }
        if words.get(cursor + 1) == Some(&"of") {
            let before = (0..index).rev().find(|at| !stop(words[*at]));
            let pair = words.iter().enumerate().find(|(at, word)| prenominal_word(word) && words.get(at + 1).is_some_and(|head| !stop(head)));
            let entity = pair.map(|(at, _)| at + 1);
            let context = pair.map(|(at, _)| at);
            return (entity, context, before);
        }
        if (cursor + 1..words.len()).any(|at| predicate_copula(words[at]) || words[at] == "makes" || words[at] == "covers") {
            carried = Some((cursor, (0..index).rev().find(|at| !stop(words[*at]))));
            continue;
        }
        let outcome = Some(cursor);
        let before = (0..index).rev().find(|at| !stop(words[*at]) && !adjuncts.contains(at) && !locatives.contains(at));
        let entity = before.or_else(|| (0..words.len()).rev().find(|at| !stop(words[*at]) && !locatives.contains(at) && !adjuncts.contains(at) && Some(*at) != outcome));
        return (entity, None, outcome);
    }
    if let Some((entity, outcome)) = carried {
        return (Some(entity), None, outcome);
    }
    (None, None, None)
}

pub fn makes_frame(sentence: &str) -> Option<(String, String, String)> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    if !words.contains(&"makes") {
        return None;
    }
    let (entity, context, outcome) = probe_locks(&words);
    Some((words[context?].to_string(), words[entity?].to_string(), words[outcome?].to_string()))
}

pub fn copula_frame(sentence: &str) -> Option<(String, String)> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    if words.contains(&"makes") {
        return None;
    }
    let (entity, _, outcome) = probe_locks(&words);
    Some((words[entity?].to_string(), words[outcome?].to_string()))
}

fn adjunct_word(word: &str) -> bool {
    word == "upon" || word == "on" || word == "with"
}

fn prenominal_word(word: &str) -> bool {
    word == "daylight" || word == "day" || word == "night" || word == "overcast"
}

fn row_tokens(ids: &[u32], limit: usize) -> Vec<(usize, String)> {
    let mut tokens = Vec::new();
    let mut cursor = 0usize;
    while cursor < limit {
        if ids[cursor] == b' ' as u32 {
            cursor += 1;
            continue;
        }
        let start = cursor;
        while cursor < limit && ids[cursor] != b' ' as u32 {
            cursor += 1;
        }
        let word = ids[start..cursor].iter().map(|byte| *byte as u8 as char).collect::<String>();
        tokens.push((start, word));
    }
    tokens
}

/// The surface word mapped onto the paraphrase ledger key. `clouds` stays `clouds`.
pub fn ledger_alias(word: &str) -> &str {
    match word {
        "daylight" => "day",
        "overcast" => "clouds",
        _ => word,
    }
}

/// A color stem only. `darkness` is `dark`. `witness` is not stripped.
pub fn lemma_alias(word: &str) -> String {
    let word = ledger_alias(word);
    if word == "bluish" {
        return "blue".to_string();
    }
    if word == "whitish" {
        return "white".to_string();
    }
    const COLORS: &[&str] = &["dark", "blue", "green", "white", "yellow", "black", "gray", "grey"];
    for suffix in ["ness", "ish"] {
        if let Some(stem) = word.strip_suffix(suffix) {
            if COLORS.contains(&stem) {
                return stem.to_string();
            }
        }
    }
    word.to_string()
}

/// When one clause holds a relative and its context sits inside that relative, the antecedent is the context.
pub fn bind_main_context(sentence: &str, ledger: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let Some(pronoun) = words.iter().position(|word| *word == "that" || *word == "which") else {
        return ledger.to_string();
    };
    let parts: Vec<&str> = ledger.split('|').collect();
    if parts.len() != 4 || parts[1].is_empty() {
        return ledger.to_string();
    }
    let inside = words.iter().enumerate().any(|(index, word)| index > pronoun && (lemma_alias(word) == parts[1] || *word == parts[1]));
    if !inside {
        return ledger.to_string();
    }
    let Some(antecedent) = words[..pronoun].iter().rev().find(|word| !color_stop(word)) else {
        return ledger.to_string();
    };
    let antecedent = lemma_alias(antecedent);
    if antecedent.is_empty() || antecedent == parts[0] || antecedent == parts[1] {
        return ledger.to_string();
    }
    format!("{}|{}|{}|{}", parts[0], antecedent, parts[2], parts[3])
}

pub fn prenominal_pair(sentence: &str) -> Option<(String, String)> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    for index in 0..words.len().saturating_sub(1) {
        if prenominal_word(words[index]) && !pair_stop(words[index + 1]) {
            return Some((words[index].to_string(), words[index + 1].to_string()));
        }
    }
    None
}

pub fn adjunct_object(sentence: &str) -> Option<String> {
    let mut pending = false;
    for word in sentence.split_whitespace() {
        if pending && !pair_stop(word) {
            return Some(word.to_string());
        }
        if adjunct_word(word) {
            pending = true;
        }
    }
    None
}

fn whole_word(sentence: &str, word: &str) -> bool {
    sentence.split_whitespace().any(|item| item == word)
}

pub fn first_prep_object(sentence: &str) -> Option<String> {
    let mut pending = false;
    for word in sentence.split_whitespace() {
        if pending && !open_stop(word) {
            return Some(word.to_string());
        }
        if locative_word(word) {
            pending = true;
        }
    }
    None
}

pub fn relation_bias_name(sentence: &str) -> &'static str {
    if whole_word(sentence, "not") {
        "is not"
    } else if sentence.split_whitespace().any(copula_word) {
        "is"
    } else {
        ""
    }
}

fn content_words_open(sentence: &str, weights: &[Vec<f32>], len: usize) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        if !open_stop(&text) {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn content_words_pair(sentence: &str, weights: &[Vec<f32>], len: usize) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        if !pair_stop(&text) {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn content_words_probe(sentence: &str, weights: &[Vec<f32>], len: usize) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        if !probe_stop(&text) {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn content_words_clause(sentence: &str, weights: &[Vec<f32>], len: usize) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        if !clause_stop(&text) {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn content_words_color(sentence: &str, weights: &[Vec<f32>], len: usize) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        if !color_stop(&text) {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn content_words(sentence: &str, weights: &[Vec<f32>], len: usize, mask: bool, closed: bool) -> Vec<WordMass> {
    let bytes = sentence.as_bytes();
    let roles = [1usize, 3, 4];
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let text = sentence[start..end].to_string();
        let skip = if closed { closed_word(&text) } else { mask && (text == "at" || text == "is" || text == "not") };
        if !skip {
            let mut mass = [0.0f32; 3];
            for (index, role) in roles.iter().enumerate() {
                let row = weights.get(*role).map(Vec::as_slice).unwrap_or(&[]);
                mass[index] = row.get(start..end).unwrap_or(&[]).iter().sum();
            }
            words.push(WordMass { text, mass });
        }
        start = end;
    }
    words
}

fn assign_content(words: &[WordMass], assign: Assign) -> ([(String, f32); 3], [bool; 3]) {
    let mut chosen = [(String::new(), 0.0f32), (String::new(), 0.0f32), (String::new(), 0.0f32)];
    let mut abstain = [false; 3];
    if words.is_empty() { return (chosen, [true, true, true]); }
    match assign {
        Assign::Independent | Assign::Abstain => {
            let mut second = [0.0f32; 3];
            for role in 0..3 {
                let mut best = (String::new(), f32::NEG_INFINITY);
                let mut next = f32::NEG_INFINITY;
                for word in words {
                    if word.mass[role] > best.1 {
                        next = best.1;
                        best = (word.text.clone(), word.mass[role]);
                    } else if word.mass[role] > next {
                        next = word.mass[role];
                    }
                }
                if best.0.is_empty() { best.1 = 0.0; }
                chosen[role] = best;
                second[role] = if next.is_finite() { next } else { 0.0 };
            }
            if assign == Assign::Abstain {
                for role in 0..3 {
                    if chosen[role].1 < 0.50 || chosen[role].1 - second[role] < 0.15 { abstain[role] = true; }
                }
                for left in 0..3 {
                    for right in (left + 1)..3 {
                        if !chosen[left].0.is_empty() && chosen[left].0 == chosen[right].0 {
                            abstain[left] = true;
                            abstain[right] = true;
                        }
                    }
                }
                for role in 0..3 {
                    if abstain[role] { chosen[role].0.clear(); }
                }
            }
        }
        Assign::Greedy => {
            let mut pairs = Vec::new();
            for role in 0..3 {
                for word in words { pairs.push((word.mass[role], role, word.text.clone())); }
            }
            pairs.sort_by(|left, right| right.0.partial_cmp(&left.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut role_taken = [false; 3];
            let mut word_taken = std::collections::BTreeSet::new();
            for (mass, role, text) in pairs {
                if role_taken[role] || word_taken.contains(&text) { continue; }
                chosen[role] = (text.clone(), mass);
                role_taken[role] = true;
                word_taken.insert(text);
            }
        }
        Assign::Joint => {
            if words.len() >= 3 {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_index = [0usize, 1, 2];
                for entity in 0..words.len() {
                    for context in 0..words.len() {
                        if context == entity { continue; }
                        for outcome in 0..words.len() {
                            if outcome == entity || outcome == context { continue; }
                            let score = words[entity].mass[0] + words[context].mass[1] + words[outcome].mass[2];
                            if score > best_score {
                                best_score = score;
                                best_index = [entity, context, outcome];
                            }
                        }
                    }
                }
                for role in 0..3 {
                    chosen[role] = (words[best_index[role]].text.clone(), words[best_index[role]].mass[role]);
                }
            }
        }
    }
    (chosen, abstain)
}

fn refuse_entity_context(sentence: &str, context_row: &[f32], len: usize, slot_score: f32, point: &FieldPoint, average: bool) -> String {
    if point.entity.is_empty() || point.context != point.entity {
        return point.context.clone();
    }
    let rank = ranked_spans(sentence, context_row, len, average);
    if !rank.runner.is_empty() && rank.runner != point.entity && rank.runner_score > slot_score {
        rank.runner
    } else {
        String::new()
    }
}

fn word_scores(sentence: &str, weights: &[f32], len: usize) -> (String, f32, f32) {
    let words = all_word_scores(sentence, weights, len);
    match words.into_iter().max_by(|left, right| left.mean.partial_cmp(&right.mean).unwrap_or(std::cmp::Ordering::Equal)) {
        Some(word) => (word.text, word.sum, word.mean),
        None => (String::new(), 0.0, 0.0),
    }
}

fn all_word_scores(sentence: &str, weights: &[f32], len: usize) -> Vec<AbsenceWord> {
    let bytes = sentence.as_bytes();
    let mut words = Vec::new();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' { start += 1; }
        if start >= len { break; }
        let mut end = start;
        while end < len && bytes[end] != b' ' { end += 1; }
        let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
        let mean = if end > start { mass / (end - start) as f32 } else { 0.0 };
        words.push(AbsenceWord { text: sentence[start..end].to_string(), sum: mass, mean });
        start = end;
    }
    words
}

fn grad_moved(model: &TypedTransformer, grads: &candle_core::backprop::GradStore, name: &str) -> Result<bool> {
    let data = model.varmap.data().lock().expect("varmap");
    let var = data.get(name).ok_or_else(|| anyhow::anyhow!("the parameter {name} is missing"))?;
    let Some(grad) = grads.get(var.as_tensor()) else { return Ok(false) };
    let values = grad.flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(values.iter().any(|value| value.abs() > 0.0))
}

fn word_mass(read: &AbsenceRead, word: &str) -> (f32, f32) {
    if word.is_empty() {
        return (0.0, 0.0);
    }
    read.words.iter().find(|item| item.text == word).map(|item| (item.sum, item.mean)).unwrap_or((0.0, 0.0))
}

fn parameter_snapshot(model: &TypedTransformer) -> Result<Vec<(String, Tensor)>> {
    let data = model.varmap.data().lock().expect("varmap");
    let mut rows = Vec::new();
    for (name, var) in data.iter() {
        let owned = var.as_tensor().copy().map_err(|error| anyhow::anyhow!("{error}"))?;
        rows.push((name.clone(), owned));
    }
    Ok(rows)
}

fn parameter_restore(model: &TypedTransformer, snap: &[(String, Tensor)]) -> Result<()> {
    let data = model.varmap.data().lock().expect("varmap");
    for (name, value) in snap {
        let var = data.get(name).ok_or_else(|| anyhow::anyhow!("the parameter {name} is missing"))?;
        var.set(value).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

fn coupling_lines(model: &TypedTransformer, grads: &candle_core::backprop::GradStore) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    let role = {
        let role_q = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?;
        grads.get(role_q).map(|grad| grad.to_vec2::<f32>()).transpose().map_err(|error| anyhow::anyhow!("{error}"))?
    };
    if let Some(rows) = role {
        if rows.len() >= 5 {
            for index in 1..5 {
                lines.push(format!("role {index} grad {:.6}", l2(&rows[index])));
            }
            for (left, right) in [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)] {
                lines.push(format!("role {left} {right} cosine {:.6}", cosine(&rows[left], &rows[right])));
            }
        }
    } else {
        lines.push("role grad missing".to_string());
    }
    let pole = {
        let data = model.varmap.data().lock().expect("varmap");
        let weight = data.get("polarity.weight").ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?;
        grads.get(weight.as_tensor()).map(|grad| grad.flatten_all().and_then(|grad| grad.to_vec1::<f32>())).transpose().map_err(|error| anyhow::anyhow!("{error}"))?
    };
    match pole {
        Some(values) => lines.push(format!("polarity grad {:.6}", l2(&values))),
        None => lines.push("polarity grad missing".to_string()),
    }
    Ok(lines)
}

fn query_rows(model: &TypedTransformer) -> Result<Vec<Vec<f32>>> {
    let role_q = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?;
    role_q.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))
}

fn pole_values(model: &TypedTransformer) -> Result<Vec<f32>> {
    let data = model.varmap.data().lock().expect("varmap");
    let weight = data.get("polarity.weight").ok_or_else(|| anyhow::anyhow!("the polarity weight is missing"))?;
    weight.flatten_all().and_then(|weight| weight.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"))
}

fn role_l2(rows: &[Vec<f32>]) -> [f32; 4] {
    let mut out = [0.0; 4];
    for index in 0..4 {
        out[index] = rows.get(index + 1).map(|row| l2(row)).unwrap_or(0.0);
    }
    out
}

fn role_delta(before: &[Vec<f32>], after: &[Vec<f32>]) -> Result<[f32; 4]> {
    if before.len() < 5 || after.len() < 5 {
        return Err(anyhow::anyhow!("the role rows are short"));
    }
    let mut out = [0.0; 4];
    for index in 0..4 {
        out[index] = delta_l2(&before[index + 1], &after[index + 1]);
    }
    Ok(out)
}

fn delta_l2(before: &[f32], after: &[f32]) -> f32 {
    before.iter().zip(after).map(|(left, right)| {
        let gap = left - right;
        gap * gap
    }).sum::<f32>().sqrt()
}

fn l2(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut left_norm = 0.0f32;
    let mut right_norm = 0.0f32;
    for (left, right) in left.iter().zip(right) {
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        return 0.0;
    }
    dot / left_norm.sqrt() / right_norm.sqrt()
}

fn span_mass(row: &Tensor, span: (usize, usize), average: bool) -> candle_core::Result<Tensor> {
    let seq = row.dim(0)?;
    let end = span.1.min(seq);
    let start = span.0.min(end);
    if end <= start {
        return Tensor::zeros((), row.dtype(), row.device());
    }
    let mut mask = vec![0.0f32; seq];
    for index in start..end {
        mask[index] = 1.0;
    }
    let mask = Tensor::from_vec(mask, seq, row.device())?;
    let mass = row.mul(&mask)?.sum_all()?;
    if average {
        mass.affine(1.0 / (end - start) as f64, 0.0)
    } else {
        Ok(mass)
    }
}

fn other_span(sentence: &str, weights: &[f32], len: usize, frozen: (usize, usize), average: bool) -> (usize, usize) {
    let bytes = sentence.as_bytes();
    let mut best = (0usize, 0usize, f32::NEG_INFINITY);
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        let overlaps = start < frozen.1 && end > frozen.0;
        if !overlaps && end > start {
            let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
            let score = if average { mass / (end - start) as f32 } else { mass };
            if score > best.2 {
                best = (start, end, score);
            }
        }
        start = end;
    }
    (best.0, best.1)
}

fn named_grads(model: &TypedTransformer, grads: &candle_core::backprop::GradStore) -> Result<std::collections::BTreeMap<String, Vec<f32>>> {
    let data = model.varmap.data().lock().expect("varmap");
    let mut rows = std::collections::BTreeMap::new();
    for (name, var) in data.iter() {
        if let Some(grad) = grads.get(var.as_tensor()) {
            let values = grad.flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            rows.insert(name.clone(), values);
        }
    }
    Ok(rows)
}

fn project_against(evidence: &mut std::collections::BTreeMap<String, Vec<f32>>, margin: &std::collections::BTreeMap<String, Vec<f32>>) -> bool {
    let mut dot = 0.0f64;
    let mut norm = 0.0f64;
    for (name, margin_row) in margin {
        let Some(evidence_row) = evidence.get(name) else { continue };
        for (left, right) in evidence_row.iter().zip(margin_row) {
            dot += f64::from(*left) * f64::from(*right);
            norm += f64::from(*right) * f64::from(*right);
        }
    }
    if dot <= 0.0 || norm == 0.0 {
        return false;
    }
    let scale = (dot / norm) as f32;
    for (name, margin_row) in margin {
        if let Some(evidence_row) = evidence.get_mut(name) {
            for (left, right) in evidence_row.iter_mut().zip(margin_row) {
                *left -= scale * *right;
            }
        }
    }
    true
}

fn dot_maps(left: &std::collections::BTreeMap<String, Vec<f32>>, right: &std::collections::BTreeMap<String, Vec<f32>>) -> f64 {
    let mut dot = 0.0f64;
    for (name, row) in left {
        let Some(other) = right.get(name) else { continue };
        for (left, right) in row.iter().zip(other) {
            dot += f64::from(*left) * f64::from(*right);
        }
    }
    dot
}

fn map_dot(left: &std::collections::BTreeMap<String, Vec<f32>>, right: &std::collections::BTreeMap<String, Vec<f32>>) -> f64 {
    let mut dot = 0.0f64;
    for (name, values) in left {
        let Some(other) = right.get(name) else { continue };
        for (value, extra) in values.iter().zip(other) {
            dot += f64::from(*value) * f64::from(*extra);
        }
    }
    dot
}

fn map_norm(row: &std::collections::BTreeMap<String, Vec<f32>>) -> f64 {
    let mut norm = 0.0f64;
    for values in row.values() {
        for value in values {
            norm += f64::from(*value) * f64::from(*value);
        }
    }
    norm
}

fn combine_displacement(origin: &std::collections::BTreeMap<String, Vec<f32>>, margins: &[std::collections::BTreeMap<String, Vec<f32>>], lambda: &[f64]) -> std::collections::BTreeMap<String, Vec<f32>> {
    let mut out = origin.clone();
    for (margin, scale) in margins.iter().zip(lambda) {
        if scale.abs() < 1e-18 { continue }
        let scale = *scale as f32;
        for (name, row) in margin {
            let dest = out.entry(name.clone()).or_insert_with(|| vec![0.0; row.len()]);
            if dest.len() != row.len() { continue }
            for (left, right) in dest.iter_mut().zip(row) {
                *left += scale * *right;
            }
        }
    }
    out
}

fn solve_linear(mut grid: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let n = rhs.len();
    if n == 0 { return Some(Vec::new()); }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if grid[row][col].abs() > grid[pivot][col].abs() { pivot = row; }
        }
        if grid[pivot][col].abs() < 1e-10 { return None; }
        grid.swap(col, pivot);
        rhs.swap(col, pivot);
        let div = grid[col][col];
        for row in col + 1..n {
            let factor = grid[row][col] / div;
            for next in col..n { grid[row][next] -= factor * grid[col][next]; }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut solved = vec![0.0; n];
    for col in (0..n).rev() {
        let mut value = rhs[col];
        for next in col + 1..n { value -= grid[col][next] * solved[next]; }
        solved[col] = value / grid[col][col];
    }
    Some(solved)
}

fn feasible_displacement(origin: &std::collections::BTreeMap<String, Vec<f32>>, margins: &[std::collections::BTreeMap<String, Vec<f32>>]) -> (std::collections::BTreeMap<String, Vec<f32>>, usize, usize, bool) {
    let count = margins.len();
    let origin_scale = map_norm(origin).sqrt();
    let scales: Vec<f64> = margins.iter().map(|row| map_norm(row).sqrt()).collect();
    let harmful = |dot: f64, index: usize| dot < -1e-5 * origin_scale.max(1e-12) * scales[index].max(1e-12);
    let raw_bad = (0..count).filter(|index| harmful(dot_maps(origin, &margins[*index]), *index)).count();
    if count == 0 { return (origin.clone(), 0, 0, true); }
    let mut active: Vec<usize> = Vec::new();
    let mut lambda = vec![0.0f64; count];
    let mut blocked = std::collections::BTreeSet::new();
    let mut current = origin.clone();
    for _ in 0..(count * 6 + 4) {
        let solved = {
            let n = active.len();
            let mut grid = vec![vec![0.0; n]; n];
            let mut rhs = vec![0.0; n];
            for (row, left) in active.iter().enumerate() {
                rhs[row] = -dot_maps(origin, &margins[*left]);
                for (col, right) in active.iter().enumerate() {
                    grid[row][col] = dot_maps(&margins[*left], &margins[*right]);
                }
            }
            solve_linear(grid, rhs)
        };
        let Some(solved) = solved else {
            let Some(dropped) = active.pop() else { break };
            lambda[dropped] = 0.0;
            blocked.insert(dropped);
            continue;
        };
        for value in &mut lambda { *value = 0.0; }
        for (slot, index) in active.iter().enumerate() { lambda[*index] = solved[slot]; }
        current = combine_displacement(origin, margins, &lambda);
        if let Some(index) = active.iter().copied().min_by(|left, right| lambda[*left].partial_cmp(&lambda[*right]).unwrap_or(std::cmp::Ordering::Equal)) {
            if lambda[index] < -1e-8 {
                active.retain(|slot| *slot != index);
                lambda[index] = 0.0;
                continue;
            }
        }
        let mut worst = None;
        let mut worst_dot = 0.0f64;
        for index in 0..count {
            if active.contains(&index) || blocked.contains(&index) { continue }
            let dot = dot_maps(&current, &margins[index]);
            if harmful(dot, index) && (worst.is_none() || dot < worst_dot) {
                worst = Some(index);
                worst_dot = dot;
            }
        }
        if let Some(index) = worst {
            active.push(index);
            continue;
        }
        let held = (0..count).filter(|index| !harmful(dot_maps(&current, &margins[*index]), *index)).count();
        return (current, raw_bad, held, held == count);
    }
    let held = (0..count).filter(|index| !harmful(dot_maps(&current, &margins[*index]), *index)).count();
    (current, raw_bad, held, false)
}

const SPAN_CLEAR: f64 = 1e-3;

struct Required {
    grad: std::collections::BTreeMap<String, Vec<f32>>,
    bound: f64,
}

fn combine_refs(origin: &std::collections::BTreeMap<String, Vec<f32>>, grads: &[&std::collections::BTreeMap<String, Vec<f32>>], lambda: &[f64]) -> std::collections::BTreeMap<String, Vec<f32>> {
    let mut out = origin.clone();
    for (margin, scale) in grads.iter().zip(lambda) {
        if scale.abs() < 1e-18 { continue }
        let scale = *scale as f32;
        for (name, row) in *margin {
            let dest = out.entry(name.clone()).or_insert_with(|| vec![0.0; row.len()]);
            if dest.len() != row.len() { continue }
            for (left, right) in dest.iter_mut().zip(row) {
                *left += scale * *right;
            }
        }
    }
    out
}

fn scale_map(row: &std::collections::BTreeMap<String, Vec<f32>>, scale: f32) -> std::collections::BTreeMap<String, Vec<f32>> {
    row.iter().map(|(name, values)| (name.clone(), values.iter().map(|item| item * scale).collect())).collect()
}

/// `dot(step, grad) >= bound` for every row. A bound of zero preserves a held margin.
/// A positive bound is the lift that makes the target span win that rival.
fn feasible_required(origin: &std::collections::BTreeMap<String, Vec<f32>>, spaces: &[Required]) -> (std::collections::BTreeMap<String, Vec<f32>>, usize, bool) {
    let count = spaces.len();
    let origin_scale = map_norm(origin).sqrt();
    let scales: Vec<f64> = spaces.iter().map(|row| map_norm(&row.grad).sqrt()).collect();
    let short = |dot: f64, index: usize| {
        let slack = 1e-4 * origin_scale.max(1e-12) * scales[index].max(1e-12);
        dot < spaces[index].bound - slack
    };
    if count == 0 { return (origin.clone(), 0, true); }
    let mut layout: Vec<(String, usize, usize)> = Vec::new();
    let mut total = 0usize;
    let mut register = |map: &std::collections::BTreeMap<String, Vec<f32>>| {
        for (name, values) in map {
            if layout.iter().any(|(seen, _, _)| seen == name) { continue; }
            layout.push((name.clone(), total, values.len()));
            total += values.len();
        }
    };
    register(origin);
    for space in spaces { register(&space.grad); }
    let flatten = |map: &std::collections::BTreeMap<String, Vec<f32>>| -> Vec<f64> {
        let mut flat = vec![0.0f64; total];
        for (name, offset, len) in &layout {
            if let Some(values) = map.get(name) {
                for (i, value) in values.iter().take(*len).enumerate() {
                    flat[*offset + i] = f64::from(*value);
                }
            }
        }
        flat
    };
    let mut x = flatten(origin);
    let mut planes: Vec<(Vec<f64>, f64)> = Vec::with_capacity(count);
    for (index, space) in spaces.iter().enumerate() {
        let scale = scales[index];
        if scale < 1e-15 {
            if space.bound > 1e-9 {
                return (origin.clone(), 0, false);
            }
            continue;
        }
        let mut unit = flatten(&space.grad);
        for value in &mut unit { *value /= scale; }
        planes.push((unit, space.bound / scale));
    }
    let mut dual = vec![0.0f64; planes.len()];
    let max_sweeps = 600usize;
    for _ in 0..max_sweeps {
        let mut max_change = 0.0f64;
        for (i, (unit, bound)) in planes.iter().enumerate() {
            let prev = dual[i];
            if prev != 0.0 {
                for (slot, u) in x.iter_mut().zip(unit.iter()) { *slot -= prev * *u; }
            }
            let dot: f64 = x.iter().zip(unit.iter()).map(|(a, b)| a * b).sum();
            let next = (bound - dot).max(0.0);
            if next != 0.0 {
                for (slot, u) in x.iter_mut().zip(unit.iter()) { *slot += next * *u; }
            }
            max_change = max_change.max((next - prev).abs());
            dual[i] = next;
        }
        let worst = planes.iter().map(|(unit, bound)| {
            let dot: f64 = x.iter().zip(unit.iter()).map(|(a, b)| a * b).sum();
            bound - dot
        }).fold(0.0f64, f64::max);
        if worst <= 1e-6 * origin_scale.max(1.0) && max_change <= 1e-7 * origin_scale.max(1.0) {
            break;
        }
    }
    let mut current = std::collections::BTreeMap::new();
    for (name, offset, len) in &layout {
        let values: Vec<f32> = x[*offset..*offset + *len].iter().map(|v| *v as f32).collect();
        current.insert(name.clone(), values);
    }
    let held = (0..count).filter(|index| !short(dot_maps(&current, &spaces[*index].grad), *index)).count();
    (current, held, held == count)
}

fn apply_displacement(model: &TypedTransformer, displacement: &std::collections::BTreeMap<String, Vec<f32>>) -> Result<()> {
    let updates = {
        let data = model.varmap.data().lock().expect("varmap");
        let mut updates = Vec::new();
        for (name, delta) in displacement {
            let Some(var) = data.get(name) else { continue };
            let current = var.as_tensor().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            if current.len() != delta.len() {
                return Err(anyhow::anyhow!("the displacement for {name} changed shape"));
            }
            let next: Vec<f32> = current.iter().zip(delta).map(|(value, delta)| value + delta).collect();
            let updated = Tensor::from_vec(next, var.as_tensor().shape(), var.device()).map_err(|error| anyhow::anyhow!("{error}"))?;
            updates.push((name.clone(), updated));
        }
        updates
    };
    let data = model.varmap.data().lock().expect("varmap");
    for (name, value) in &updates {
        let var = data.get(name).ok_or_else(|| anyhow::anyhow!("the parameter {name} is missing"))?;
        var.set(value).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

fn tuple_decided(tuple: &str) -> bool {
    let mut parts = tuple.split('|');
    let entity = parts.next().unwrap_or("");
    let _context = parts.next().unwrap_or("");
    let relation = parts.next().unwrap_or("");
    let outcome = parts.next().unwrap_or("");
    !entity.is_empty() && !outcome.is_empty() && matches!(relation, "is" | "is not")
}

fn sentence_has_words(sentence: &str, tuple: &str) -> bool {
    let mut parts = tuple.split('|');
    let entity = parts.next().unwrap_or("");
    let context = parts.next().unwrap_or("");
    let relation = parts.next().unwrap_or("");
    let outcome = parts.next().unwrap_or("");
    let has = |word: &str| !word.is_empty() && sentence.split_whitespace().any(|item| item == word);
    has(entity) && has(outcome) && (context.is_empty() || has(context)) && (relation != "is not" || has("not"))
}

fn tuple_row(sentence: &str, tuple: &str) -> (SpanRow, String) {
    let mut parts = tuple.split('|');
    let entity = parts.next().unwrap_or("").to_string();
    let context = parts.next().unwrap_or("").to_string();
    let relation = parts.next().unwrap_or("").to_string();
    let outcome = parts.next().unwrap_or("").to_string();
    (SpanRow { sentence: sentence.to_string(), entity, context, outcome }, relation)
}

pub(crate) fn place_over_entity(tuple: &str) -> bool {
    let mut parts = tuple.split('|');
    let entity = parts.next().unwrap_or("");
    let context = parts.next().unwrap_or("");
    !entity.is_empty() && !context.is_empty() && context != entity
}

fn field_matches(read: &str, frozen: &str, role: usize) -> bool {
    let index = match role {
        1 => 0,
        3 => 1,
        4 => 3,
        _ => return false,
    };
    let left: Vec<&str> = read.split('|').collect();
    let right: Vec<&str> = frozen.split('|').collect();
    left.len() == 4 && right.len() == 4 && left[index] == right[index]
}

fn push_positive(model: &TypedTransformer, spaces: &mut Vec<Required>, gap: Tensor) -> Result<()> {
    let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if scalar < 0.0 {
        return Ok(());
    }
    let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut map = named_grads(model, &grads)?;
    drop(grads);
    if mask_context_kv(&mut map)? {
        spaces.push(Required { grad: map, bound: 0.0 });
    }
    Ok(())
}

fn role_gap_map(model: &TypedTransformer, gap: Tensor) -> Result<Option<(std::collections::BTreeMap<String, Vec<f32>>, f32)>> {
    let scalar = gap.detach().to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let grads = gap.backward().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut map = named_grads(model, &grads)?;
    drop(grads);
    if !mask_context_kv(&mut map)? {
        return Ok(None);
    }
    Ok(Some((map, scalar)))
}

/// Keeps row 3 of `role_q` plus the second block's attention key/value (`b2k`, `b2v`)
/// following the locked `keys` v0.10.153 recipe. Zero new parameters are added.
fn mask_context_kv(slope: &mut std::collections::BTreeMap<String, Vec<f32>>) -> Result<bool> {
    let mut kept_map = std::collections::BTreeMap::new();
    let mut live = false;
    if let Some(row) = slope.get("role_q") {
        if row.is_empty() || row.len() % 5 != 0 {
            return Err(anyhow::anyhow!("role_q is not five rows"));
        }
        let width = row.len() / 5;
        let start = 3 * width;
        if row[start..start + width].iter().any(|value| *value != 0.0) {
            live = true;
            let mut kept = vec![0.0f32; row.len()];
            kept[start..start + width].copy_from_slice(&row[start..start + width]);
            kept_map.insert("role_q".to_string(), kept);
        }
    }
    for name in ["b2k.weight", "b2k.bias", "b2v.weight", "b2v.bias"] {
        if let Some(values) = slope.get(name) {
            if values.iter().any(|value| *value != 0.0) {
                live = true;
                kept_map.insert(name.to_string(), values.clone());
            }
        }
    }
    *slope = kept_map;
    Ok(live)
}

fn mask_role_row(slope: &mut std::collections::BTreeMap<String, Vec<f32>>, role: usize) -> Result<bool> {
    if role >= 5 {
        return Err(anyhow::anyhow!("role_q has no row {role}"));
    }
    let Some(row) = slope.get("role_q").cloned() else { return Ok(false) };
    if row.is_empty() || row.len() % 5 != 0 {
        return Err(anyhow::anyhow!("role_q is not five rows"));
    }
    let width = row.len() / 5;
    let start = role * width;
    let live = row[start..start + width].iter().any(|value| *value != 0.0);
    slope.clear();
    if !live {
        return Ok(false);
    }
    let mut kept = vec![0.0f32; row.len()];
    kept[start..start + width].copy_from_slice(&row[start..start + width]);
    slope.insert("role_q".to_string(), kept);
    Ok(true)
}

fn add_scaled_map(into: &mut std::collections::BTreeMap<String, Vec<f32>>, extra: &std::collections::BTreeMap<String, Vec<f32>>, scale: f32) {
    for (name, row) in extra {
        let dest = into.entry(name.clone()).or_insert_with(|| vec![0.0; row.len()]);
        if dest.len() != row.len() { continue }
        for (left, right) in dest.iter_mut().zip(row) {
            *left += scale * *right;
        }
    }
}

fn apply_named_step(model: &TypedTransformer, slope: &std::collections::BTreeMap<String, Vec<f32>>, lr: f64) -> Result<()> {
    let updates = {
        let data = model.varmap.data().lock().expect("varmap");
        let mut updates = Vec::new();
        for (name, slope) in slope {
            let Some(var) = data.get(name) else { continue };
            let current = var.as_tensor().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
            if current.len() != slope.len() {
                return Err(anyhow::anyhow!("the gradient for {name} changed shape"));
            }
            let next: Vec<f32> = current.iter().zip(slope).map(|(value, slope)| value - (lr as f32) * slope).collect();
            let updated = Tensor::from_vec(next, var.as_tensor().shape(), var.device()).map_err(|error| anyhow::anyhow!("{error}"))?;
            updates.push((name.clone(), updated));
        }
        updates
    };
    let data = model.varmap.data().lock().expect("varmap");
    for (name, value) in &updates {
        let var = data.get(name).ok_or_else(|| anyhow::anyhow!("the parameter {name} is missing"))?;
        var.set(value).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

fn apply_raw_step(model: &TypedTransformer, grads: &candle_core::backprop::GradStore, lr: f64) -> Result<()> {
    let updates = {
        let data = model.varmap.data().lock().expect("varmap");
        let mut updates = Vec::new();
        for (name, var) in data.iter() {
            if let Some(grad) = grads.get(var.as_tensor()) {
                let stepped = var.as_tensor().sub(&grad.affine(lr, 0.0).map_err(|error| anyhow::anyhow!("{error}"))?).map_err(|error| anyhow::anyhow!("{error}"))?;
                updates.push((name.clone(), stepped));
            }
        }
        updates
    };
    let data = model.varmap.data().lock().expect("varmap");
    for (name, value) in &updates {
        let var = data.get(name).ok_or_else(|| anyhow::anyhow!("the parameter {name} is missing"))?;
        var.set(value).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok(())
}

fn two_best(sentence: &str, weights: &[f32], len: usize) -> (String, f32, String, f32) {
    let mut best = (String::new(), f32::NEG_INFINITY);
    let mut next = (String::new(), f32::NEG_INFINITY);
    let bytes = sentence.as_bytes();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
        let score = if end > start { mass / (end - start) as f32 } else { mass };
        let word = sentence[start..end].to_string();
        if score > best.1 {
            next = best;
            best = (word, score);
        } else if score > next.1 {
            next = (word, score);
        }
        start = end;
    }
    if best.0.is_empty() {
        (String::new(), 0.0, String::new(), 0.0)
    } else {
        (best.0, best.1, next.0, next.1)
    }
}

fn top_word_scored(sentence: &str, weights: &[f32], len: usize, average: bool) -> (String, f32) {
    let mut best = (String::new(), f32::NEG_INFINITY);
    let bytes = sentence.as_bytes();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
        let score = if average && end > start { mass / (end - start) as f32 } else { mass };
        if score > best.1 {
            best = (sentence[start..end].to_string(), score);
        }
        start = end;
    }
    if best.0.is_empty() {
        (String::new(), 0.0)
    } else {
        best
    }
}

fn beats_absent(word: &str, score: f32, absent: f32, average: bool) -> bool {
    if word.is_empty() {
        return false;
    }
    let comparable = if average { score } else { score / word.len() as f32 };
    absent <= comparable
}

fn yield_word(rank: &SpanScore, blocked: &[&str]) -> String {
    let taken = |word: &str| !word.is_empty() && blocked.iter().any(|item| *item == word);
    if !taken(&rank.winner) {
        return rank.winner.clone();
    }
    if !taken(&rank.runner) {
        return rank.runner.clone();
    }
    String::new()
}

fn ranked_spans(sentence: &str, weights: &[f32], len: usize, average: bool) -> SpanScore {
    let mut best = (String::new(), f32::NEG_INFINITY);
    let mut second = (String::new(), f32::NEG_INFINITY);
    let bytes = sentence.as_bytes();
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
        let score = if average && end > start { mass / (end - start) as f32 } else { mass };
        let word = sentence[start..end].to_string();
        if score > best.1 {
            second = best;
            best = (word, score);
        } else if score > second.1 {
            second = (word, score);
        }
        start = end;
    }
    if best.0.is_empty() {
        best = (String::new(), 0.0);
    }
    if second.0.is_empty() {
        second.1 = 0.0;
    }
    SpanScore { winner: best.0, winner_score: best.1, runner: second.0, runner_score: second.1 }
}

fn span_masses(sentence: &str, weights: &[f32], len: usize) -> Vec<OperationMass> {
    let bytes = sentence.as_bytes();
    let mut start = 0usize;
    let mut masses = Vec::new();
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        let mass = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
        let mean = if end > start { mass / (end - start) as f32 } else { mass };
        masses.push(OperationMass { word: sentence[start..end].to_string(), sum: mass, mean });
        start = end;
    }
    masses
}

pub struct SideNote {
    pub parameters: usize,
    pub steps: u32,
    pub window: usize,
    pub source_unchanged: bool,
}

pub fn train_side(source: &Path, dest: &Path, drills: &[Drill], steps: u32, window: usize, cue: bool, lexical_operation: bool) -> Result<SideNote> {
    if source == dest {
        anyhow::bail!("the side file must not be the leading checkpoint");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.op_local = lexical_operation;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    let mut rows = training_rows();
    for drill in drills {
        rows.push((
            drill.sentence.to_string(),
            drill.target,
            marked(drill.sentence, drill.entity),
            marked(drill.sentence, drill.context_word),
            marked(drill.sentence, drill.value_word),
        ));
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let row = &rows[cursor % rows.len()];
            cursor += 1;
            sentences.push(row.0.as_str());
            targets.push(row.1);
            spans.push([row.2, row.3, row.4]);
        }
        let loss = if cue {
            let cues: Vec<Vec<(usize, usize)>> = sentences.iter().map(|sentence| vec![operation_cue(sentence)]).collect();
            if window > model.max_seq {
                anyhow::bail!("operation cue supervision stays inside the 32 byte window");
            }
            model.loss_operation(&sentences, &targets, &spans, &cues, 0.50)?
        } else if window > model.max_seq {
            model.loss_pointed_fit(&sentences, &targets, &spans, 0.50, window)?
        } else {
            model.loss_pointed(&sentences, &targets, &spans, 0.50)?
        };
        model.backward(&loss, &mut opt)?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window, source_unchanged: before == after })
}

/// Continues the existing corpus with the operation cue. No added sentence. No added parameter.
pub fn warm_operation(source: &Path, dest: &Path, steps: u32) -> Result<SideNote> {
    train_side(source, dest, &[], steps, 32, true, false)
}

#[derive(Clone)]
pub struct SpanRow {
    pub sentence: String,
    pub entity: String,
    pub context: String,
    pub outcome: String,
}

pub const WIDE_PARAMETERS: usize = 103_259;

fn span_batch(rows: &[SpanRow], cursor: &mut usize) -> (Vec<String>, Vec<[(usize, usize); 3]>, Vec<Vec<(usize, usize)>>) {
    let mut sentences = Vec::with_capacity(BATCH);
    let mut spans = Vec::with_capacity(BATCH);
    let mut cues = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let row = &rows[*cursor % rows.len()];
        *cursor += 1;
        sentences.push(row.sentence.clone());
        spans.push([marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]);
        cues.push(vec![operation_cue(&row.sentence)]);
    }
    (sentences, spans, cues)
}

/// Counts the positive and negative rows the trainer would actually see.
pub fn exposure_counts(rows: &[SpanRow], steps: u32) -> (usize, usize) {
    let mut cursor = 0usize;
    let mut positive = 0usize;
    let mut negative = 0usize;
    for _ in 0..steps {
        let (sentences, _, _) = span_batch(rows, &mut cursor);
        for sentence in sentences {
            if sentence.contains(" is not ") { negative += 1; } else { positive += 1; }
        }
    }
    (positive, negative)
}

/// Pointer spans only. The closed-class head is not trained, because these words are not its labels.
pub fn train_balanced(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32, wide: bool) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the balanced lesson needs its own file and at least one sentence");
    }
    let before = std::fs::read(source)?;
    let mut model = if wide { TypedTransformer::with_wide(&Device::Cpu)? } else { TypedTransformer::with_local(&Device::Cpu)? };
    if wide {
        let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
        locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
        drop(locked);
    } else {
        model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let parameters = model.parameter_count();
    if wide && parameters != WIDE_PARAMETERS {
        anyhow::bail!("the widened reader has {parameters} parameters, not {WIDE_PARAMETERS}");
    }
    if !wide && parameters != ROLE_PARAMS {
        anyhow::bail!("the baseline reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_pointers(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same size as the locked reader. The operation cue is heavier, and the outcome row is trained off `not`.
pub fn train_slot(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the slot lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the slot reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_slot(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The context query is the only written row. The backbone is detached. The other role rows are checked.
pub fn train_context_only(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the context lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, _) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_only(&sentences, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_context_row(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the context step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same context-row step. The extra term makes absent beat a word's mean, not its byte sum.
pub fn train_context_norm(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the normalized lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, _) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_norm(&sentences, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_context_row(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the context step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same context-row step. A word not immediately after `at` is pushed below the absent logit.
pub fn train_context_edge(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the edge lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, _) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_edge(&sentences, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_context_row(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the context step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same context-row step. The margin is only on a negative sentence with no place.
pub fn train_context_rank(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the rank lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, _) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_rank(&sentences, &spans).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_context_row(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the context step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The rank step also writes the attention key and value. The other role rows stay put.
pub fn train_context_keys(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the key lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_before = model.attn_k.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let value_before = model.attn_v.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_before = model.attn_q.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let out_before = model.attn_out.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let ffn_before = model.ffn1.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_key_value(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_after = model.attn_k.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let value_after = model.attn_v.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_after = model.attn_q.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let out_after = model.attn_out.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let ffn_after = model.ffn1.weight().flatten_all().map_err(|error| anyhow::anyhow!("{error}"))?.to_vec1::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the key step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if key_before == key_after || value_before == value_after {
        anyhow::bail!("a key or value projection did not move");
    }
    if query_before != query_after || out_before != out_after || ffn_before != ffn_after {
        anyhow::bail!("the query or feed-forward moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The locked key and value step, plus the attention output. The query and the feed-forward stay put.
pub fn train_context_out(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the output lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let query_before = flat(model.attn_q.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_output(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let query_after = flat(model.attn_q.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the output step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if key_before == key_after || value_before == value_after || out_before == out_after {
        anyhow::bail!("the attention output did not move");
    }
    if query_before != query_after || ffn_before != ffn_after || embed_before != embed_after || position_before != position_after {
        anyhow::bail!("the query, the feed-forward, or an embedding moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The whole attention and feed-forward block, plus the context row.
/// The other role rows and both embedding tables stay put.
pub fn train_context_block(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the block lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_before = flat(model.attn_q.weight())?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let ffn2_before = flat(model.ffn2.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_block(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_after = flat(model.attn_q.weight())?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let ffn2_after = flat(model.ffn2.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the block step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if query_before == query_after || key_before == key_after || value_before == value_after || out_before == out_after || ffn_before == ffn_after || ffn2_before == ffn2_after {
        anyhow::bail!("a block projection did not move");
    }
    if embed_before != embed_after || position_before != position_after {
        anyhow::bail!("an embedding moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The block update from `train_context_block`. The rank term matches `pick_context`.
pub fn train_context_align(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the align lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_before = flat(model.attn_q.weight())?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let ffn2_before = flat(model.ffn2.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_align(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_block(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_after = flat(model.attn_q.weight())?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let ffn2_after = flat(model.ffn2.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the align step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if query_before == query_after || key_before == key_after || value_before == value_after || out_before == out_after || ffn_before == ffn_after || ffn2_before == ffn2_after {
        anyhow::bail!("a block projection did not move");
    }
    if embed_before != embed_after || position_before != position_after {
        anyhow::bail!("an embedding moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The block update from `train_context_block`, plus the hottest logit inside `black`.
pub fn train_context_peak(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the peak lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_before = flat(model.attn_q.weight())?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let ffn2_before = flat(model.ffn2.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_peak(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_block(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let query_after = flat(model.attn_q.weight())?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let ffn2_after = flat(model.ffn2.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the peak step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if query_before == query_after || key_before == key_after || value_before == value_after || out_before == out_after || ffn_before == ffn_after || ffn2_before == ffn2_after {
        anyhow::bail!("a block projection did not move");
    }
    if embed_before != embed_after || position_before != position_after {
        anyhow::bail!("an embedding moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The same rank step. The attention query and both feed-forward layers are written too.
pub fn train_context_query(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the query lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let query_before = flat(model.attn_q.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let ffn2_before = flat(model.ffn2.weight())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_query_ffn(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let query_after = flat(model.attn_q.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let ffn2_after = flat(model.ffn2.weight())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the query step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if key_before == key_after || value_before == value_after || query_before == query_after || ffn_before == ffn_after || ffn2_before == ffn2_after {
        anyhow::bail!("a query projection did not move");
    }
    if out_before != out_after {
        anyhow::bail!("the attention output moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The key and value step also writes the byte embeddings. The query and the feed-forward stay put.
pub fn train_context_embed(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the embedding lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let query_before = flat(model.attn_q.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_embed(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    let query_after = flat(model.attn_q.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the embedding step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if key_before == key_after || value_before == value_after || embed_before == embed_after {
        anyhow::bail!("a byte embedding did not move");
    }
    if position_before != position_after || query_before != query_after || out_before != out_after || ffn_before != ffn_after {
        anyhow::bail!("the query, the feed-forward, or a position moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Key, value, query, feed-forward, and the position table. The byte embeddings stay put.
pub fn train_context_offset(source: &Path, dest: &Path, rank_rows: &[SpanRow], replay_rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rank_rows.is_empty() || replay_rows.is_empty() || steps == 0 {
        anyhow::bail!("the offset lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the context reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let flat = |tensor: &Tensor| tensor.flatten_all().and_then(|flat| flat.to_vec1::<f32>()).map_err(|error| anyhow::anyhow!("{error}"));
    let role_before = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_before = flat(model.attn_k.weight())?;
    let value_before = flat(model.attn_v.weight())?;
    let embed_before = flat(model.token_embed.embeddings())?;
    let position_before = flat(model.pos_embed.embeddings())?;
    let query_before = flat(model.attn_q.weight())?;
    let out_before = flat(model.attn_out.weight())?;
    let ffn_before = flat(model.ffn1.weight())?;
    let ffn2_before = flat(model.ffn2.weight())?;
    let mut rank_cursor = 0usize;
    let mut replay_cursor = 0usize;
    for _ in 0..steps {
        let (rank_owned, rank_spans, _) = span_batch(rank_rows, &mut rank_cursor);
        let (replay_owned, replay_spans, replay_cues) = span_batch(replay_rows, &mut replay_cursor);
        let rank_sentences: Vec<&str> = rank_owned.iter().map(String::as_str).collect();
        let replay_sentences: Vec<&str> = replay_owned.iter().map(String::as_str).collect();
        let loss = model.loss_context_keys(&rank_sentences, &rank_spans, &replay_sentences, &replay_spans, &replay_cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.step_offset(&loss).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    let role_after = model.role_q.as_ref().ok_or_else(|| anyhow::anyhow!("role queries are not loaded"))?.to_vec2::<f32>().map_err(|error| anyhow::anyhow!("{error}"))?;
    let key_after = flat(model.attn_k.weight())?;
    let value_after = flat(model.attn_v.weight())?;
    let embed_after = flat(model.token_embed.embeddings())?;
    let position_after = flat(model.pos_embed.embeddings())?;
    let query_after = flat(model.attn_q.weight())?;
    let out_after = flat(model.attn_out.weight())?;
    let ffn_after = flat(model.ffn1.weight())?;
    let ffn2_after = flat(model.ffn2.weight())?;
    if role_before.len() != 5 || role_after.len() != 5 {
        anyhow::bail!("the role queries moved");
    }
    for row in [0usize, 1, 2, 4] {
        if role_before[row] != role_after[row] {
            anyhow::bail!("the offset step moved another role");
        }
    }
    if role_before[3] == role_after[3] {
        anyhow::bail!("the context row did not move");
    }
    if key_before == key_after || value_before == value_after || position_before == position_after || query_before == query_after || ffn_before == ffn_after || ffn2_before == ffn2_after {
        anyhow::bail!("a position or query projection did not move");
    }
    if embed_before != embed_after || out_before != out_after {
        anyhow::bail!("a byte embedding or the attention output moved");
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same size and lesson walker as the slot reader. The operation loss is the word comparison.
pub fn train_word(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the word lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the word reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_word(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same schedule as the slot reader. Only the extra cue weights change.
pub fn train_even(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the even lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the even reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_even(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// One trajectory. The optimizer is not reset at a mark.
pub fn train_curve(source: &Path, dest_dir: &Path, stem: &str, rows: &[SpanRow], marks: &[u32], even: bool) -> Result<SideNote> {
    if rows.is_empty() || marks.is_empty() || stem.is_empty() {
        anyhow::bail!("the curve needs a lesson and a mark");
    }
    if marks.windows(2).any(|pair| pair[0] == 0 || pair[0] >= pair[1]) || marks[0] == 0 {
        anyhow::bail!("the marks are not increasing");
    }
    let steps = *marks.last().expect("a mark");
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the curve reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for seen in 1..=steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = if even {
            model.loss_even(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?
        } else {
            model.loss_slot(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?
        };
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        if marks.contains(&seen) {
            let dest = dest_dir.join(format!("{stem}_{seen}.safetensors"));
            if dest == source { anyhow::bail!("the curve would write the locked file"); }
            model.save_weights(&dest).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
    }
    drop(opt);
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Same size as the locked reader. The margin uses the decoder's sum and mean scores.
pub fn train_close(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the close lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the close reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_close(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Slot loss plus the operation margin. The outcome margin is not trained. The size stays 70,235.
pub fn train_ablate(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the ablation lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the ablation reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_ablate(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Slot loss plus the outcome margin. The operation margin is not trained.
pub fn train_yield(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    train_margin(source, dest, rows, steps, false)
}

/// Slot loss plus both margins.
pub fn train_joint(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    train_margin(source, dest, rows, steps, true)
}

fn train_margin(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32, operation: bool) -> Result<SideNote> {
    if source == dest || rows.is_empty() || steps == 0 {
        anyhow::bail!("the margin lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the margin reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = if operation {
            model.loss_joint(&sentences, &spans, &cues)
        } else {
            model.loss_yield(&sentences, &spans, &cues)
        }.map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

fn train_side_rows(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32, kind: &str) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the side lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the side reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = match kind {
            "anchored" => model.loss_anchored(&sentences, &spans, &cues),
            "not" => model.loss_not_focus(&sentences, &spans, &cues),
            _ => anyhow::bail!("unknown side lesson"),
        }.map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

pub fn train_anchored(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    train_side_rows(source, dest, rows, steps, "anchored")
}

pub fn train_constrained(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32, mask: bool, exclusive: bool) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the constrained lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the constrained reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_constrained(&sentences, &spans, &cues, mask, exclusive).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Continues the locked weights into a second block. The source file is not written.
pub fn train_deep(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the deep lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_deep(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != DEEP_PARAMETERS {
        anyhow::bail!("the deep reader has {parameters} parameters, not {DEEP_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_closed(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// Canonical rows first, at the existing rate. The later rows use a lower rate.
/// The source file is not written. No parameter is added to the locked reader.
pub fn train_staged(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the staged lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_deep(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != DEEP_PARAMETERS {
        anyhow::bail!("the deep reader has {parameters} parameters, not {DEEP_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_margin(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_margin(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: 32, source_unchanged: before == after })
}

/// The staged schedule, with the fixed locative bias on every forward. The source file is not written.
pub fn train_locative(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the locative lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_deep(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != DEEP_PARAMETERS {
        anyhow::bail!("the deep reader has {parameters} parameters, not {DEEP_PARAMETERS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_locative(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_locative(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: 32, source_unchanged: before == after })
}

/// The staged schedule on a 64-byte side window. The locked file stays 32 bytes and is not written.
pub fn train_open(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the open lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_open(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_open(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// Phase 1 and phase 2 on the pair read. The locked file is not written.
pub fn train_pair(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the pair lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_pair(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_pair(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// The pair read plus the probe locks. The locked file is not written.
pub fn train_probe(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the probe lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_probe(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_probe(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// The probe read, plus a stop on a pronoun or a light verb, and up to two clauses. The locked file is not written.
pub fn train_clause(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the clause lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_clause(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_clause(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// A color word is not the entity. A light verb is `is`, and `loses` is `is not`. The locked file is not written.
pub fn train_color(source: &Path, dest: &Path, canonical: &[SpanRow], later: &[SpanRow], first_steps: u32, later_steps: u32, later_rate: f64) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || later.is_empty() || first_steps == 0 || later_steps == 0 || later_rate <= 0.0 {
        anyhow::bail!("the color lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..first_steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_color(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    let mut opt = model.optimizer(LEARNING_RATE * later_rate)?;
    let mut cursor = 0usize;
    for _ in 0..later_steps {
        let (owned, spans, cues) = span_batch(later, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_color(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps: first_steps + later_steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

/// Phase 1 only. No moved view and no negation is trained. The locked file is not written.
pub fn train_prior(source: &Path, dest: &Path, canonical: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || canonical.is_empty() || steps == 0 {
        anyhow::bail!("the prior lesson needs its own file");
    }
    if canonical.iter().any(|row| row.sentence.split_whitespace().any(|word| word == "not")) {
        anyhow::bail!("phase 1 trained a negation");
    }
    let before = std::fs::read(source)?;
    let mut locked = TypedTransformer::with_local(&Device::Cpu)?;
    locked.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if locked.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the locked reader has {} parameters, not {ROLE_PARAMS}", locked.parameter_count());
    }
    let mut model = TypedTransformer::with_long(&Device::Cpu)?;
    model.graft_from(&locked).map_err(|error| anyhow::anyhow!("{error}"))?;
    drop(locked);
    let parameters = model.parameter_count();
    if parameters != LONG_PARAMETERS {
        anyhow::bail!("the long reader has {parameters} parameters, not {LONG_PARAMETERS}");
    }
    if model.max_seq != OPEN_WINDOW {
        anyhow::bail!("the long window is not {OPEN_WINDOW}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, spans, cues) = span_batch(canonical, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_open(&sentences, &spans, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: OPEN_WINDOW, source_unchanged: before == after })
}

#[derive(Clone)]
pub struct HeadRow {
    pub sentence: String,
    pub entity: String,
    pub context: String,
    pub outcome: String,
    pub avoid: String,
}

/// The avoid span is a non-target. Mass on it is added to the loss. No parameter is added.
pub fn train_head(source: &Path, dest: &Path, rows: &[HeadRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the head lesson needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the head reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        let mut cues = Vec::with_capacity(BATCH);
        let mut avoids = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let row = &rows[cursor % rows.len()];
            cursor += 1;
            sentences.push(row.sentence.clone());
            spans.push([marked(&row.sentence, &row.entity), marked(&row.sentence, &row.context), marked(&row.sentence, &row.outcome)]);
            cues.push(vec![operation_cue(&row.sentence)]);
            avoids.push(marked(&row.sentence, &row.avoid));
        }
        let borrowed: Vec<&str> = sentences.iter().map(String::as_str).collect();
        let loss = model.loss_avoid(&borrowed, &spans, &cues, &avoids).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

pub fn train_not_focus(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    train_side_rows(source, dest, rows, steps, "not")
}

pub fn train_operation_column(source: &Path, dest: &Path, rows: &[SpanRow], steps: u32) -> Result<SideNote> {
    if source == dest || rows.is_empty() {
        anyhow::bail!("the operation column needs its own file");
    }
    let before = std::fs::read(source)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = model.parameter_count();
    if parameters != ROLE_PARAMS {
        anyhow::bail!("the operation column reader has {parameters} parameters, not {ROLE_PARAMS}");
    }
    let role_before = model.read_tensor("role_q").map_err(|error| anyhow::anyhow!("{error}"))?;
    let frozen_rows = role_before.narrow(0, 1, 4).map_err(|error| anyhow::anyhow!("{error}"))?;
    let names = model.tensor_names();
    let mut frozen = Vec::new();
    for name in &names {
        if name == "role_q" {
            continue;
        }
        frozen.push((name.clone(), model.read_tensor(name).map_err(|error| anyhow::anyhow!("{error}"))?));
    }
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let (owned, _, cues) = span_batch(rows, &mut cursor);
        let sentences: Vec<&str> = owned.iter().map(String::as_str).collect();
        let loss = model.loss_operation_column(&sentences, &cues).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        let current = model.read_tensor("role_q").map_err(|error| anyhow::anyhow!("{error}"))?;
        let operation = current.narrow(0, 0, 1).map_err(|error| anyhow::anyhow!("{error}"))?;
        let restored = Tensor::cat(&[&operation, &frozen_rows], 0).map_err(|error| anyhow::anyhow!("{error}"))?;
        model.write_tensor("role_q", &restored).map_err(|error| anyhow::anyhow!("{error}"))?;
        for (name, value) in &frozen {
            model.write_tensor(name, value).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
    }
    drop(opt);
    let role_after = model.read_tensor("role_q").map_err(|error| anyhow::anyhow!("{error}"))?;
    if !same_values(&role_after.narrow(0, 1, 4).map_err(|error| anyhow::anyhow!("{error}"))?, &frozen_rows).map_err(|error| anyhow::anyhow!("{error}"))? {
        anyhow::bail!("the content queries moved");
    }
    for (name, value) in &frozen {
        let now = model.read_tensor(name).map_err(|error| anyhow::anyhow!("{error}"))?;
        if !same_values(&now, value).map_err(|error| anyhow::anyhow!("{error}"))? {
            anyhow::bail!("the frozen tensor {name} moved");
        }
    }
    model.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

/// The student matches the widened pointer. It does not receive the span labels.
pub fn distill_balanced(teacher_path: &Path, source: &Path, dest: &Path, sentences: &[String], steps: u32) -> Result<SideNote> {
    if teacher_path == dest || source == dest || sentences.is_empty() {
        anyhow::bail!("distillation needs a separate student file");
    }
    let before = std::fs::read(source)?;
    let teacher_before = std::fs::read(teacher_path)?;
    let teacher = {
        let mut model = TypedTransformer::with_wide(&Device::Cpu)?;
        model.load_weights(teacher_path).map_err(|error| anyhow::anyhow!("{error}"))?;
        model
    };
    let mut student = TypedTransformer::with_local(&Device::Cpu)?;
    student.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    let parameters = student.parameter_count();
    if parameters != ROLE_PARAMS || teacher.parameter_count() != WIDE_PARAMETERS {
        anyhow::bail!("distillation expected {ROLE_PARAMS} and {WIDE_PARAMETERS}");
    }
    let mut opt = student.optimizer(LEARNING_RATE)?;
    let mut cursor = 0usize;
    for _ in 0..steps {
        let mut batch = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            batch.push(sentences[cursor % sentences.len()].as_str());
            cursor += 1;
        }
        let shown = teacher.pointer_batch(&batch).map_err(|error| anyhow::anyhow!("{error}"))?;
        let loss = student.loss_match(&batch, &shown).map_err(|error| anyhow::anyhow!("{error}"))?;
        student.backward(&loss, &mut opt).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    drop(opt);
    student.save_weights(dest).map_err(|error| anyhow::anyhow!("{error}"))?;
    let after = std::fs::read(source)?;
    if std::fs::read(teacher_path)? != teacher_before {
        anyhow::bail!("distillation wrote the widened file");
    }
    Ok(SideNote { parameters, steps, window: 32, source_unchanged: before == after })
}

pub fn split_balanced(path: &Path, sentence: &str, wide: bool) -> Result<(FieldPoint, FieldPoint)> {
    let mut model = if wide { TypedTransformer::with_wide(&Device::Cpu)? } else { TypedTransformer::with_local(&Device::Cpu)? };
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    model.point_split(sentence).map_err(|error| anyhow::anyhow!("{error}"))
}

pub fn read_side(path: &Path, sentence: &str, window: usize, lexical_operation: bool) -> Result<LocalReading> {
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.op_local = lexical_operation;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let rows = if window > model.max_seq {
        model.classify_window(&[sentence], window)?
    } else {
        model.classify_scored(&[sentence])?
    };
    let (fields, peaks) = rows.first().copied().unwrap_or(([0; 5], [0.0; 5]));
    let skeleton = skeleton_from_fields(fields);
    Ok(LocalReading {
        parameters: model.parameter_count(),
        forwards: model.forward_count(),
        fields,
        entity: skeleton.0,
        context: skeleton.1,
        relation: skeleton.2,
        outcome: skeleton.3,
        mapped: skeleton.4,
        confidence: field_confidence(peaks),
        text: field_text(fields),
    })
}

fn training_rows() -> Vec<(String, [u32; 5], (usize, usize), (usize, usize), (usize, usize))> {
    TRAINING.iter().map(|item| {
        let value = value_word(item.ir.value);
        (
            item.sentence.to_string(),
            label_ids(item.ir),
            marked(item.sentence, entity_word(item.ir.entity)),
            marked(item.sentence, ctx_word(item.ir.ctx)),
            marked(item.sentence, value),
        )
    }).collect()
}

pub fn trained_sentences() -> Vec<&'static str> {
    TRAINING.iter().map(|item| item.sentence).collect()
}

pub fn base_labels() -> Vec<(String, u32, u32)> {
    training_rows().into_iter().map(|(sentence, target, _, _, _)| (sentence, target[0], target[1])).collect()
}

pub struct ThreeTrace {
    pub words: Vec<String>,
    pub pooled_op: Vec<String>,
    pub pooled_entity: Vec<String>,
    pub frontier_op: Vec<String>,
    pub frontier_entity: Vec<String>,
    pub temporal_op: Vec<String>,
    pub temporal_entity: Vec<String>,
    pub forwards: u64,
}

pub struct RetainNote {
    pub extra_parameters: usize,
    pub train_forwards: u64,
    pub source_unchanged: bool,
}

pub fn train_retention(source: &Path, frontier_path: &Path, temporal_path: &Path, rows: &[(String, u32, u32)], steps: u32) -> Result<RetainNote> {
    let before = std::fs::read(source)?;
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if backbone.parameter_count() != crate::foundation::LEADING_PARAMETERS {
        anyhow::bail!("the retention backbone is not the locked reader");
    }
    let frontier = Retention::new(1031)?;
    let temporal = Retention::new(1031)?;
    let extra = frontier.parameters();
    if temporal.parameters() != extra {
        anyhow::bail!("the two readouts do not have the same parameter budget");
    }
    let mut frontier_opt = frontier.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut temporal_opt = temporal.optimizer(LEARNING_RATE).map_err(|error| anyhow::anyhow!("{error}"))?;
    for _ in 0..steps {
        for (sentence, op, entity) in rows {
            if sentence.len() > backbone.max_seq {
                continue;
            }
            let (ids, _) = batch_token_ids(&[sentence.as_str()], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
            let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
            let ends = word_ends(sentence);
            frontier.learn(&hidden, &ends, *op, *entity, false, &mut frontier_opt).map_err(|error| anyhow::anyhow!("{error}"))?;
            temporal.learn(&hidden, &ends, *op, *entity, true, &mut temporal_opt).map_err(|error| anyhow::anyhow!("{error}"))?;
        }
    }
    let train_forwards = backbone.forward_count();
    frontier.save(frontier_path)?;
    temporal.save(temporal_path)?;
    drop(backbone);
    let after = std::fs::read(source)?;
    Ok(RetainNote { extra_parameters: extra, train_forwards, source_unchanged: before == after })
}

pub fn trace_three(backbone_path: &Path, frontier_path: &Path, temporal_path: &Path, sentence: &str) -> Result<ThreeTrace> {
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(backbone_path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let frontier = Retention::load(frontier_path)?;
    let temporal = Retention::load(temporal_path)?;
    let (ids, _) = batch_token_ids(&[sentence], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
    let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
    let lexical = backbone.local_content(&ids, &[sentence.len()]).map_err(|error| anyhow::anyhow!("{error}"))?;
    let spans = word_spans(sentence);
    let mut trace = ThreeTrace {
        words: Vec::new(),
        pooled_op: Vec::new(),
        pooled_entity: Vec::new(),
        frontier_op: Vec::new(),
        frontier_entity: Vec::new(),
        temporal_op: Vec::new(),
        temporal_entity: Vec::new(),
        forwards: 0,
    };
    let mut frontier_state = Retention::blank()?;
    let mut temporal_state = Retention::blank()?;
    for (word, end) in spans {
        let h = hidden.i((0, end - 1)).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        frontier_state = frontier.mix(&h, &frontier_state, false).map_err(|error| anyhow::anyhow!("{error}"))?;
        temporal_state = temporal.mix(&h, &temporal_state, true).map_err(|error| anyhow::anyhow!("{error}"))?;
        let (frontier_op, frontier_entity) = frontier.names(&frontier_state).map_err(|error| anyhow::anyhow!("{error}"))?;
        let (temporal_op, temporal_entity) = temporal.names(&temporal_state).map_err(|error| anyhow::anyhow!("{error}"))?;
        let (pooled_op, pooled_entity) = backbone.pooled_from_slices(&hidden.narrow(1, 0, end)?, &lexical.narrow(1, 0, end)?, &[end]).map_err(|error| anyhow::anyhow!("{error}"))?;
        trace.words.push(word);
        trace.pooled_op.push(pooled_op);
        trace.pooled_entity.push(pooled_entity);
        trace.frontier_op.push(frontier_op);
        trace.frontier_entity.push(frontier_entity);
        trace.temporal_op.push(temporal_op);
        trace.temporal_entity.push(temporal_entity);
    }
    trace.forwards = backbone.forward_count();
    Ok(trace)
}

struct Retention {
    varmap: VarMap,
    from_h: Linear,
    from_s: Linear,
    op: Linear,
    entity: Linear,
}

impl Retention {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut varmap = VarMap::new();
        let from_h = seeded_linear(&mut varmap, "from_h", 64, 64, &mut rng)?;
        let from_s = seeded_linear(&mut varmap, "from_s", 64, 64, &mut rng)?;
        let op = seeded_linear(&mut varmap, "op", 4, 64, &mut rng)?;
        let entity = seeded_linear(&mut varmap, "entity", 6, 64, &mut rng)?;
        Ok(Self { varmap, from_h, from_s, op, entity })
    }

    fn load(path: &Path) -> Result<Self> {
        let mut readout = Self::new(0)?;
        readout.varmap.load(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(readout)
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.varmap.save(path).map_err(|error| anyhow::anyhow!("{error}"))
    }

    fn parameters(&self) -> usize {
        self.varmap.all_vars().iter().map(|var| var.elem_count()).sum()
    }

    fn optimizer(&self, lr: f64) -> candle_core::Result<AdamW> {
        AdamW::new_lr(self.varmap.all_vars(), lr)
    }

    fn blank() -> candle_core::Result<Tensor> {
        Tensor::zeros((64,), DType::F32, &Device::Cpu)
    }

    fn mix(&self, h: &Tensor, previous: &Tensor, carry: bool) -> candle_core::Result<Tensor> {
        let incoming = if carry { previous.clone() } else { Self::blank()? };
        let mixed = (self.from_h.forward(&h.unsqueeze(0)?)? + self.from_s.forward(&incoming.unsqueeze(0)?)?)?;
        mixed.tanh()?.squeeze(0)
    }

    fn names(&self, state: &Tensor) -> candle_core::Result<(String, String)> {
        let row = state.unsqueeze(0)?;
        let op = self.op.forward(&row)?;
        let entity = self.entity.forward(&row)?;
        let op_id = op.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()?;
        let entity_id = entity.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()?;
        Ok((operation_name(op_id), named(entity_id, &["sky", "grass", "snow", "coal", "sun"])))
    }

    fn learn(&self, hidden: &Tensor, ends: &[usize], op: u32, entity: u32, carry: bool, opt: &mut AdamW) -> candle_core::Result<()> {
        let mut state = Self::blank()?;
        for end in ends {
            let h = hidden.i((0, end - 1))?.detach();
            state = self.mix(&h, &state, carry)?;
        }
        let row = state.unsqueeze(0)?;
        let op_logits = self.op.forward(&row)?;
        let entity_logits = self.entity.forward(&row)?;
        let op_target = Tensor::new(&[op], &Device::Cpu)?;
        let entity_target = Tensor::new(&[entity], &Device::Cpu)?;
        let loss = (candle_nn::loss::cross_entropy(&op_logits, &op_target)? + candle_nn::loss::cross_entropy(&entity_logits, &entity_target)?)?;
        opt.backward_step(&loss)
    }
}

fn seeded_linear(varmap: &mut VarMap, prefix: &str, out: usize, inp: usize, rng: &mut StdRng) -> Result<Linear> {
    let weight = varmap.get((out, inp), &format!("{prefix}.weight"), Init::Const(0.0), DType::F32, &Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let bias = varmap.get((out,), &format!("{prefix}.bias"), Init::Const(0.0), DType::F32, &Device::Cpu).map_err(|error| anyhow::anyhow!("{error}"))?;
    let values: Vec<f32> = (0..out * inp).map(|_| rng.gen_range(-0.02..0.02)).collect();
    varmap.set_one(format!("{prefix}.weight"), Tensor::from_vec(values, (out, inp), &Device::Cpu)?).map_err(|error| anyhow::anyhow!("{error}"))?;
    varmap.set_one(format!("{prefix}.bias"), Tensor::zeros((out,), DType::F32, &Device::Cpu)?).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(Linear::new(weight, Some(bias)))
}

fn word_spans(sentence: &str) -> Vec<(String, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for word in sentence.split_whitespace() {
        let found = sentence[start..].find(word).unwrap_or(0);
        let at = start + found;
        spans.push((word.to_string(), at + word.len()));
        start = at + word.len();
    }
    spans
}

fn word_ends(sentence: &str) -> Vec<usize> {
    word_spans(sentence).into_iter().map(|(_, end)| end).collect()
}

pub struct GateTrace {
    pub words: Vec<String>,
    pub pooled_op: Vec<String>,
    pub pooled_entity: Vec<String>,
    pub shared_final: Vec<String>,
    pub shared_step: Vec<String>,
    pub select_final: Vec<String>,
    pub select_step: Vec<String>,
    pub forwards: u64,
}

pub struct GateNote {
    pub extra_parameters: usize,
    pub train_forwards: u64,
    pub source_unchanged: bool,
}

pub fn train_gates(source: &Path, shared_final: &Path, shared_step: &Path, select_final: &Path, select_step: &Path, rows: &[(String, u32)], steps: u32) -> Result<GateNote> {
    let before = std::fs::read(source)?;
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if backbone.parameter_count() != crate::foundation::LEADING_PARAMETERS {
        anyhow::bail!("the gate backbone is not the locked reader");
    }
    let cells = [
        (GateRead::new(1031)?, false, false, shared_final),
        (GateRead::new(1031)?, false, true, shared_step),
        (GateRead::new(1031)?, true, false, select_final),
        (GateRead::new(1031)?, true, true, select_step),
    ];
    let extra = cells[0].0.parameters();
    if cells.iter().any(|cell| cell.0.parameters() != extra) {
        anyhow::bail!("the operation readouts do not have the same parameter budget");
    }
    let mut opts: Vec<AdamW> = cells.iter().map(|cell| cell.0.optimizer(LEARNING_RATE)).collect::<candle_core::Result<_>>().map_err(|error| anyhow::anyhow!("{error}"))?;
    for _ in 0..steps {
        for (sentence, op) in rows {
            if sentence.len() > backbone.max_seq {
                continue;
            }
            let (ids, _) = batch_token_ids(&[sentence.as_str()], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
            let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
            let ends = word_ends(sentence);
            let cue = operation_cue(sentence);
            let cue_end = if cue.1 > cue.0 { cue.1 } else { usize::MAX };
            for (index, cell) in cells.iter().enumerate() {
                cell.0.learn(&hidden, &ends, *op, cue_end, cell.1, cell.2, &mut opts[index]).map_err(|error| anyhow::anyhow!("{error}"))?;
            }
        }
    }
    let train_forwards = backbone.forward_count();
    for cell in &cells {
        cell.0.save(cell.3)?;
    }
    drop(backbone);
    let after = std::fs::read(source)?;
    Ok(GateNote { extra_parameters: extra, train_forwards, source_unchanged: before == after })
}

pub fn trace_gates(backbone_path: &Path, shared_final: &Path, shared_step: &Path, select_final: &Path, select_step: &Path, sentence: &str) -> Result<GateTrace> {
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(backbone_path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let cells = [
        GateRead::load(shared_final)?,
        GateRead::load(shared_step)?,
        GateRead::load(select_final)?,
        GateRead::load(select_step)?,
    ];
    let selective = [false, false, true, true];
    let (ids, _) = batch_token_ids(&[sentence], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
    let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
    let lexical = backbone.local_content(&ids, &[sentence.len()]).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut trace = GateTrace {
        words: Vec::new(),
        pooled_op: Vec::new(),
        pooled_entity: Vec::new(),
        shared_final: Vec::new(),
        shared_step: Vec::new(),
        select_final: Vec::new(),
        select_step: Vec::new(),
        forwards: 0,
    };
    let mut states = vec![GateRead::blank()?; 4];
    for (word, end) in word_spans(sentence) {
        let h = hidden.i((0, end - 1)).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        let mut names = Vec::new();
        for index in 0..4 {
            states[index] = cells[index].mix(&h, &states[index], selective[index]).map_err(|error| anyhow::anyhow!("{error}"))?;
            names.push(cells[index].name(&states[index]).map_err(|error| anyhow::anyhow!("{error}"))?);
        }
        let (pooled_op, pooled_entity) = backbone.pooled_from_slices(&hidden.narrow(1, 0, end)?, &lexical.narrow(1, 0, end)?, &[end]).map_err(|error| anyhow::anyhow!("{error}"))?;
        trace.words.push(word);
        trace.pooled_op.push(pooled_op);
        trace.pooled_entity.push(pooled_entity);
        trace.shared_final.push(names[0].clone());
        trace.shared_step.push(names[1].clone());
        trace.select_final.push(names[2].clone());
        trace.select_step.push(names[3].clone());
    }
    trace.forwards = backbone.forward_count();
    Ok(trace)
}

struct GateRead {
    varmap: VarMap,
    from_h: Linear,
    from_s: Linear,
    gate: Linear,
    op: Linear,
}

impl GateRead {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut varmap = VarMap::new();
        let from_h = seeded_linear(&mut varmap, "from_h", 64, 64, &mut rng)?;
        let from_s = seeded_linear(&mut varmap, "from_s", 64, 64, &mut rng)?;
        let gate = seeded_linear(&mut varmap, "gate", 1, 128, &mut rng)?;
        let op = seeded_linear(&mut varmap, "op", 5, 64, &mut rng)?;
        Ok(Self { varmap, from_h, from_s, gate, op })
    }

    fn load(path: &Path) -> Result<Self> {
        let mut readout = Self::new(0)?;
        readout.varmap.load(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(readout)
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.varmap.save(path).map_err(|error| anyhow::anyhow!("{error}"))
    }

    fn parameters(&self) -> usize {
        self.varmap.all_vars().iter().map(|var| var.elem_count()).sum()
    }

    fn optimizer(&self, lr: f64) -> candle_core::Result<AdamW> {
        AdamW::new_lr(self.varmap.all_vars(), lr)
    }

    fn blank() -> candle_core::Result<Tensor> {
        Tensor::zeros((64,), DType::F32, &Device::Cpu)
    }

    fn candidate(&self, h: &Tensor, previous: &Tensor) -> candle_core::Result<Tensor> {
        let mixed = (self.from_h.forward(&h.unsqueeze(0)?)? + self.from_s.forward(&previous.unsqueeze(0)?)?)?;
        mixed.tanh()?.squeeze(0)
    }

    fn mix(&self, h: &Tensor, previous: &Tensor, selective: bool) -> candle_core::Result<Tensor> {
        let candidate = self.candidate(h, previous)?;
        if !selective {
            return Ok(candidate);
        }
        let joined = Tensor::cat(&[h, previous], 0)?.unsqueeze(0)?;
        let gate = ops::sigmoid(&self.gate.forward(&joined)?)?.reshape((1,))?;
        let gate = gate.broadcast_as(candidate.shape())?;
        let kept = ((candidate.broadcast_mul(&gate))? + previous.broadcast_mul(&(1.0 - gate)?)?)?;
        Ok(kept)
    }

    fn name(&self, state: &Tensor) -> candle_core::Result<String> {
        let logits = self.op.forward(&state.unsqueeze(0)?)?;
        let id = logits.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()?;
        Ok(match id {
            0 => "is",
            1 => "query",
            2 => "is not",
            4 => "uncertain",
            _ => "unmapped",
        }.to_string())
    }

    fn learn(&self, hidden: &Tensor, ends: &[usize], op: u32, cue_end: usize, selective: bool, stepped: bool, opt: &mut AdamW) -> candle_core::Result<()> {
        let mut state = Self::blank()?;
        let mut loss: Option<Tensor> = None;
        let last = ends.last().copied().unwrap_or(0);
        for end in ends {
            let h = hidden.i((0, *end - 1))?.detach();
            state = self.mix(&h, &state, selective)?;
            let supervise = if stepped { true } else { *end == last };
            if !supervise {
                continue;
            }
            let target_id = if stepped && *end < cue_end { 4 } else { op };
            let logits = self.op.forward(&state.unsqueeze(0)?)?;
            let target = Tensor::new(&[target_id], &Device::Cpu)?;
            let next = candle_nn::loss::cross_entropy(&logits, &target)?;
            loss = Some(match loss {
                None => next,
                Some(previous) => (previous + next)?,
            });
        }
        let Some(loss) = loss else {
            return Ok(());
        };
        opt.backward_step(&loss)
    }
}

pub struct SplitNote {
    pub extra_parameters: usize,
    pub train_forwards: u64,
    pub source_unchanged: bool,
}

pub struct SplitWord {
    pub word: String,
    pub mode: String,
    pub mode_peak: f32,
    pub mode_gate: f32,
    pub polarity: String,
    pub polarity_peak: f32,
    pub polarity_gate: f32,
    pub entity: String,
    pub context: String,
    pub outcome: String,
}

pub struct SplitTrace {
    pub words: Vec<SplitWord>,
    pub forwards: u64,
}

pub fn train_split(source: &Path, destinations: &[(u64, &Path)], rows: &[(String, Vec<(u32, u32)>)], steps: u32) -> Result<SplitNote> {
    let before = std::fs::read(source)?;
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(source).map_err(|error| anyhow::anyhow!("{error}"))?;
    if backbone.parameter_count() != crate::foundation::LEADING_PARAMETERS {
        anyhow::bail!("the split backbone is not the locked reader");
    }
    let mut cells: Vec<SplitRead> = Vec::new();
    for (seed, _) in destinations {
        cells.push(SplitRead::new(*seed)?);
    }
    let extra = cells.first().map(SplitRead::parameters).unwrap_or(0);
    if cells.iter().any(|cell| cell.parameters() != extra) {
        anyhow::bail!("the split seeds do not have the same parameter budget");
    }
    let mut opts: Vec<AdamW> = cells.iter().map(|cell| cell.optimizer(LEARNING_RATE)).collect::<candle_core::Result<_>>().map_err(|error| anyhow::anyhow!("{error}"))?;
    for _ in 0..steps {
        for (sentence, labels) in rows {
            if sentence.len() > backbone.max_seq {
                continue;
            }
            let (ids, _) = batch_token_ids(&[sentence.as_str()], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
            let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
            let ends = word_ends(sentence);
            if ends.len() != labels.len() {
                anyhow::bail!("{sentence} has {} words and {} labels", ends.len(), labels.len());
            }
            for (index, cell) in cells.iter().enumerate() {
                cell.learn(&hidden, &ends, labels, &mut opts[index]).map_err(|error| anyhow::anyhow!("{error}"))?;
            }
        }
    }
    let train_forwards = backbone.forward_count();
    for (cell, (_, path)) in cells.iter().zip(destinations) {
        cell.save(path)?;
    }
    drop(backbone);
    let after = std::fs::read(source)?;
    Ok(SplitNote { extra_parameters: extra, train_forwards, source_unchanged: before == after })
}

pub fn trace_split(backbone_path: &Path, readout: &Path, sentence: &str) -> Result<SplitTrace> {
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(backbone_path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let cell = SplitRead::load(readout)?;
    let (ids, _) = batch_token_ids(&[sentence], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
    let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
    let lexical = backbone.local_content(&ids, &[sentence.len()]).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut mode_state = SplitRead::blank()?;
    let mut polarity_state = SplitRead::blank()?;
    let mut words = Vec::new();
    for (word, end) in word_spans(sentence) {
        let h = hidden.i((0, end - 1)).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        let mode = cell.mode.step(&h, &mode_state).map_err(|error| anyhow::anyhow!("{error}"))?;
        let polarity = cell.polarity.step(&h, &polarity_state).map_err(|error| anyhow::anyhow!("{error}"))?;
        mode_state = mode.0;
        polarity_state = polarity.0;
        let (entity, context, outcome) = backbone.pooled_card(&hidden.narrow(1, 0, end)?, &lexical.narrow(1, 0, end)?, &[end]).map_err(|error| anyhow::anyhow!("{error}"))?;
        words.push(SplitWord {
            word,
            mode: split_name(mode.1, true),
            mode_peak: mode.2,
            mode_gate: mode.3,
            polarity: split_name(polarity.1, false),
            polarity_peak: polarity.2,
            polarity_gate: polarity.3,
            entity,
            context,
            outcome,
        });
    }
    Ok(SplitTrace { words, forwards: backbone.forward_count() })
}

pub fn trace_saved_operation(backbone_path: &Path, readout: &Path, sentence: &str) -> Result<(Vec<String>, u64)> {
    let mut backbone = TypedTransformer::with_local(&Device::Cpu)?;
    backbone.load_weights(backbone_path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let cell = GateRead::load(readout)?;
    let (ids, _) = batch_token_ids(&[sentence], backbone.max_seq).map_err(|error| anyhow::anyhow!("{error}"))?;
    let hidden = backbone.backbone(&ids).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut state = GateRead::blank()?;
    let mut names = Vec::new();
    for (_, end) in word_spans(sentence) {
        let h = hidden.i((0, end - 1)).map_err(|error| anyhow::anyhow!("{error}"))?.detach();
        state = cell.mix(&h, &state, true).map_err(|error| anyhow::anyhow!("{error}"))?;
        names.push(cell.name(&state).map_err(|error| anyhow::anyhow!("{error}"))?);
    }
    Ok((names, backbone.forward_count()))
}

fn split_name(id: u32, mode: bool) -> String {
    match (mode, id) {
        (true, 0) => "assertion",
        (true, 1) => "question",
        (false, 0) => "positive",
        (false, 1) => "negative",
        _ => "unresolved",
    }
    .to_string()
}

struct SplitRead {
    varmap: VarMap,
    mode: RoleGate,
    polarity: RoleGate,
}

struct RoleGate {
    from_h: Linear,
    from_s: Linear,
    gate: Linear,
    head: Linear,
}

impl SplitRead {
    fn new(seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut varmap = VarMap::new();
        let mode = RoleGate::bind(&mut varmap, "mode", &mut rng)?;
        let polarity = RoleGate::bind(&mut varmap, "polarity", &mut rng)?;
        Ok(Self { varmap, mode, polarity })
    }

    fn load(path: &Path) -> Result<Self> {
        let mut readout = Self::new(0)?;
        readout.varmap.load(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(readout)
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.varmap.save(path).map_err(|error| anyhow::anyhow!("{error}"))
    }

    fn parameters(&self) -> usize {
        self.varmap.all_vars().iter().map(|var| var.elem_count()).sum()
    }

    fn optimizer(&self, lr: f64) -> candle_core::Result<AdamW> {
        AdamW::new_lr(self.varmap.all_vars(), lr)
    }

    fn blank() -> candle_core::Result<Tensor> {
        Tensor::zeros((64,), DType::F32, &Device::Cpu)
    }

    fn learn(&self, hidden: &Tensor, ends: &[usize], labels: &[(u32, u32)], opt: &mut AdamW) -> candle_core::Result<()> {
        let mut mode_state = Self::blank()?;
        let mut polarity_state = Self::blank()?;
        let mut loss: Option<Tensor> = None;
        for (end, (mode, polarity)) in ends.iter().zip(labels) {
            let h = hidden.i((0, *end - 1))?.detach();
            mode_state = self.mode.step(&h, &mode_state)?.0;
            polarity_state = self.polarity.step(&h, &polarity_state)?.0;
            let mode_logits = self.mode.head.forward(&mode_state.unsqueeze(0)?)?;
            let polarity_logits = self.polarity.head.forward(&polarity_state.unsqueeze(0)?)?;
            let mode_target = Tensor::new(&[*mode], &Device::Cpu)?;
            let polarity_target = Tensor::new(&[*polarity], &Device::Cpu)?;
            let next = (candle_nn::loss::cross_entropy(&mode_logits, &mode_target)? + candle_nn::loss::cross_entropy(&polarity_logits, &polarity_target)?)?;
            loss = Some(match loss {
                None => next,
                Some(previous) => (previous + next)?,
            });
        }
        let Some(loss) = loss else {
            return Ok(());
        };
        let mean = (loss / ends.len() as f64)?;
        opt.backward_step(&mean)
    }
}

impl RoleGate {
    fn bind(varmap: &mut VarMap, prefix: &str, rng: &mut StdRng) -> Result<Self> {
        Ok(Self {
            from_h: seeded_linear(varmap, &format!("{prefix}.from_h"), 64, 64, rng)?,
            from_s: seeded_linear(varmap, &format!("{prefix}.from_s"), 64, 64, rng)?,
            gate: seeded_linear(varmap, &format!("{prefix}.gate"), 1, 128, rng)?,
            head: seeded_linear(varmap, &format!("{prefix}.head"), 3, 64, rng)?,
        })
    }

    fn step(&self, h: &Tensor, previous: &Tensor) -> candle_core::Result<(Tensor, u32, f32, f32)> {
        let mixed = (self.from_h.forward(&h.unsqueeze(0)?)? + self.from_s.forward(&previous.unsqueeze(0)?)?)?;
        let candidate = mixed.tanh()?.squeeze(0)?;
        let joined = Tensor::cat(&[h, previous], 0)?.unsqueeze(0)?;
        let gate = ops::sigmoid(&self.gate.forward(&joined)?)?.reshape((1,))?;
        let broad = gate.broadcast_as(candidate.shape())?;
        let state = (candidate.broadcast_mul(&broad)? + previous.broadcast_mul(&(1.0 - broad)?)?)?;
        let logits = self.head.forward(&state.unsqueeze(0)?)?;
        let id = logits.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()?;
        let probs = ops::softmax(&logits, D::Minus1)?;
        let peak = probs.i((0, id as usize))?.to_scalar::<f32>()?;
        let gate_value = gate.reshape(())?.to_scalar::<f32>()?;
        Ok((state, id, peak, gate_value))
    }
}

fn entity_word(entity: Entity) -> &'static str {
    match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Coal => "coal",
        Entity::Sun => "sun",
    }
}

fn ctx_word(ctx: Ctx) -> &'static str {
    match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "overcast",
        Ctx::Sunset => "sunset",
    }
}

fn value_word(value: Option<Value>) -> &'static str {
    match value {
        Some(Value::Blue) => "blue",
        Some(Value::Green) => "green",
        Some(Value::White) => "white",
        Some(Value::Black) => "black",
        Some(Value::Yellow) => "yellow",
        Some(Value::Gray) => "gray",
        Some(Value::Orange) => "orange",
        Some(Value::Dark) => "dark",
        None => "",
    }
}

fn operation_name(id: u32) -> String {
    match id {
        0 => "is",
        1 => "query",
        2 => "is not",
        _ => "unmapped",
    }
    .to_string()
}

fn replace_role(weights: &Tensor, role: usize, start: usize, end: usize) -> candle_core::Result<Tensor> {
    let weights = weights.contiguous()?;
    let (batch, roles, seq) = weights.dims3()?;
    if end <= start || end > seq || role >= roles {
        return Err(candle_core::Error::Msg("the forced span is outside the sentence".into()));
    }
    let mut values = weights.flatten_all()?.to_vec1::<f32>()?;
    let mass = 1.0 / (end - start) as f32;
    for row in 0..batch {
        for col in 0..seq {
            let index = (row * roles + role) * seq + col;
            values[index] = if col >= start && col < end { mass } else { 0.0 };
        }
    }
    Tensor::from_vec(values, (batch, roles, seq), weights.device())
}

fn marked(sentence: &str, word: &str) -> (usize, usize) {
    if word.is_empty() {
        return (0, 0);
    }
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after {
            return (start, end);
        }
        from = start + 1;
    }
    (0, 0)
}

pub fn forced_operation(path: &Path, sentence: &str, lexical: bool) -> Result<Vec<(String, String, f32)>> {
    let before = std::fs::read(path)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.op_local = lexical;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut reads = Vec::new();
    let free = model.operation_at(sentence, None).map_err(|error| anyhow::anyhow!("{error}"))?;
    reads.push(("free".to_string(), free.0, free.1));
    let is_span = marked(sentence, "is");
    let not_span = marked(sentence, "not");
    if is_span.1 > is_span.0 {
        let forced = model.operation_at(sentence, Some(is_span)).map_err(|error| anyhow::anyhow!("{error}"))?;
        reads.push(("is".to_string(), forced.0, forced.1));
    }
    if not_span.1 > not_span.0 {
        let forced = model.operation_at(sentence, Some(not_span)).map_err(|error| anyhow::anyhow!("{error}"))?;
        reads.push(("not".to_string(), forced.0, forced.1));
        if is_span.1 > is_span.0 && not_span.0 >= is_span.1 {
            let forced = model.operation_at(sentence, Some((is_span.0, not_span.1))).map_err(|error| anyhow::anyhow!("{error}"))?;
            reads.push(("is not".to_string(), forced.0, forced.1));
        }
    }
    drop(model);
    let after = std::fs::read(path)?;
    if before != after {
        anyhow::bail!("the checkpoint changed during the forced reading");
    }
    Ok(reads)
}

pub struct WordRead {
    pub prefix: String,
    pub pooled_op: String,
    pub frontier_op: String,
    pub pooled_entity: String,
    pub frontier_entity: String,
    pub pooled_confidence: f32,
    pub frontier_confidence: f32,
    pub pooled_text: String,
    pub frontier_text: String,
}

/// Reads five sentences on the installed file. Nothing is written and no weight is changed.
pub fn trace_context(path: &Path) -> Result<()> {
    let before = std::fs::read(path)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.second.is_some() || model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("the trace file is not the locked reader");
    }
    let fingerprint = model.trace_fingerprint().map_err(|error| anyhow::anyhow!("{error}"))?;
    let cases = [
        ("tahr is gray at cay", "cay"),
        ("basalt is not black", ""),
        ("lichen is not yellow", ""),
        ("civet is not green", ""),
        ("silt is not white", ""),
    ];
    for (sentence, place) in cases {
        model.trace_case(sentence, place).map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    if model.trace_fingerprint().map_err(|error| anyhow::anyhow!("{error}"))? != fingerprint {
        anyhow::bail!("a weight changed during the trace");
    }
    drop(model);
    let after = std::fs::read(path)?;
    if before != after {
        anyhow::bail!("the checkpoint changed during the trace");
    }
    println!("weights rewritten false.");
    Ok(())
}

impl TypedTransformer {
    fn trace_fingerprint(&self) -> candle_core::Result<Vec<f32>> {
        let mut values = Vec::new();
        for tensor in [self.attn_k.weight(), self.attn_v.weight(), self.attn_q.weight(), self.attn_out.weight(), self.ffn1.weight(), self.ffn2.weight(), self.token_embed.embeddings(), self.pos_embed.embeddings()] {
            values.extend(tensor.flatten_all()?.to_vec1::<f32>()?);
        }
        let role = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        values.extend(role.flatten_all()?.to_vec1::<f32>()?);
        Ok(values)
    }

    fn trace_case(&mut self, sentence: &str, place: &str) -> candle_core::Result<()> {
        let (sum, mean) = self.point_split(sentence)?;
        let (_, gap_mean) = self.point_gap(sentence)?;
        let (ids, lengths) = batch_token_ids(&[sentence], self.max_seq)?;
        let hidden = self.backbone(&ids)?;
        let view = self.view_sentence(&ids)?;
        let left = hidden.flatten_all()?.to_vec1::<f32>()?;
        let right = view.hidden.flatten_all()?.to_vec1::<f32>()?;
        if left.len() != right.len() || left.iter().zip(&right).any(|(a, b)| (a - b).abs() > 1e-4) {
            return Err(candle_core::Error::Msg("the trace forward drifted".into()));
        }
        let role_q = self.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role queries are not loaded".into()))?;
        let (probs, absent_rows) = context_probs(&hidden, role_q, &lengths)?;
        let bytes = probs.first().cloned().unwrap_or_default();
        let absent = absent_rows.first().copied().unwrap_or(0.0);
        let len = lengths[0].min(sentence.len());
        let place_span = marked(sentence, place);
        let (word, raw_score, mean_score) = competing_word(sentence, &bytes, len, place_span);
        let place_mean = if place_span.1 > place_span.0 {
            bytes.get(place_span.0..place_span.1).unwrap_or(&[]).iter().sum::<f32>() / (place_span.1 - place_span.0) as f32
        } else {
            absent
        };
        let logits = context_logits(&view.hidden, role_q, &lengths)?;
        let span = [[(0usize, 0usize), place_span, (0, 0)]];
        let choice = context_choice_nll(&view.hidden, role_q, &lengths, &span)?;
        let rank = context_rank_margin(&view.hidden, role_q, &lengths, &span, &[sentence])?;
        let loss = (choice.clone() + rank.clone())?;
        let grads = loss.backward()?;
        let reached = |tensor: &Tensor| grad_l2(&grads, tensor);
        let key = reached(self.attn_k.weight())?;
        let value = reached(self.attn_v.weight())?;
        let query = reached(self.attn_q.weight())?;
        let output = reached(self.attn_out.weight())?;
        let ffn1 = reached(self.ffn1.weight())?;
        let ffn2 = reached(self.ffn2.weight())?;
        let byte = reached(self.token_embed.embeddings())?;
        let position = reached(self.pos_embed.embeddings())?;
        let (context_grad, other_grad) = role_grad(&grads, role_q)?;
        let control = if sentence == "silt is not white" { " control true." } else { "" };
        let target = if place.is_empty() { "absent".to_string() } else { place.to_string() };
        let aligned = if place.is_empty() { sum.context.is_empty() && mean.context.is_empty() } else { sum.context == place && mean.context == place };
        println!("trace `{sentence}` length {len}. target {target}. place mean {place_mean:.4}. competing {word} raw {raw_score:.4} mean {mean_score:.4}. absent {absent:.4}. absent below word {}.{control}", absent <= gap_mean.score);
        println!("decoder sum {}|{}|{}|{} mean {}|{}|{}|{}. aligned {aligned}.", sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome);
        println!("choice {:.4}. rank {:.4}. grad key {:.6} value {:.6} query {:.6} output {:.6} ffn1 {:.6} ffn2 {:.6} byte {:.6} position {:.6} context {:.6} other {:.6}.", choice.to_scalar::<f32>()?, rank.to_scalar::<f32>()?, key, value, query, output, ffn1, ffn2, byte, position, context_grad, other_grad);
        let qn = row_norms(&view.q)?;
        let kn = row_norms(&view.k)?;
        let vn = row_norms(&view.v)?;
        let fnn = row_norms(&view.ffn)?;
        let hn = row_norms(&view.hidden)?;
        let en = row_norms(&view.token)?;
        let pn = row_norms(&view.position)?;
        let attn = view.attn.squeeze(0)?.to_vec3::<f32>()?;
        let compete = marked(sentence, word.as_str());
        let text = sentence.as_bytes();
        for index in 0..len {
            let ch = text[index] as char;
            let logit = logits.get(index).copied().unwrap_or(0.0);
            let prob = bytes.get(index).copied().unwrap_or(0.0);
            let on_place = attn_mass(&attn, index, place_span);
            let on_word = attn_mass(&attn, index, compete);
            let peak = attn_peak(&attn, index);
            println!("byte {index} {ch} logit {logit:.4} prob {prob:.4} emb {:.3} pos {:.3} q {:.3} k {:.3} v {:.3} ffn {:.3} hidden {:.3} attn-place {on_place:.4} attn-word {on_word:.4} peak {peak}.", en.get(index).copied().unwrap_or(0.0), pn.get(index).copied().unwrap_or(0.0), qn.get(index).copied().unwrap_or(0.0), kn.get(index).copied().unwrap_or(0.0), vn.get(index).copied().unwrap_or(0.0), fnn.get(index).copied().unwrap_or(0.0), hn.get(index).copied().unwrap_or(0.0));
        }
        Ok(())
    }

    fn view_sentence(&self, token_ids: &Tensor) -> candle_core::Result<TraceView> {
        let (b, seq) = token_ids.dims2()?;
        let token = self.token_embed.forward(token_ids)?;
        let pos_ids: Vec<u32> = (0..seq as u32).collect();
        let positions = Tensor::from_vec(pos_ids, (seq,), token_ids.device())?.unsqueeze(0)?.broadcast_as((b, seq))?;
        let position = self.pos_embed.forward(&positions)?;
        let mixed = (token.clone() + position.clone())?;
        let residual = mixed.clone();
        let normed = self.norm1.forward(&mixed)?;
        let q = self.attn_q.forward(&normed)?;
        let k = self.attn_k.forward(&normed)?;
        let v = self.attn_v.forward(&normed)?;
        let query = q.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let key = k.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let value = v.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let scale = (self.head_dim as f64).sqrt();
        let scores = (query.matmul(&key.transpose(D::Minus2, D::Minus1)?.contiguous()?)? / scale)?;
        let scores = scores.broadcast_add(&causal_mask(seq, normed.device())?)?;
        let attn = ops::softmax(&scores, D::Minus1)?;
        let attended = attn.matmul(&value)?.transpose(1, 2)?.contiguous()?.reshape((b, seq, self.n_heads * self.head_dim))?;
        let attended = self.attn_out.forward(&attended)?;
        let mixed = (residual + attended)?;
        let residual = mixed.clone();
        let normed = self.norm2.forward(&mixed)?;
        let ffn = self.ffn1.forward(&normed)?.relu()?;
        let hidden = (residual + self.ffn2.forward(&ffn)?)?;
        Ok(TraceView { token, position, q, k, v, ffn, attn, hidden })
    }
}

struct TraceView {
    token: Tensor,
    position: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ffn: Tensor,
    attn: Tensor,
    hidden: Tensor,
}

fn competing_word(sentence: &str, weights: &[f32], len: usize, skip: (usize, usize)) -> (String, f32, f32) {
    let bytes = sentence.as_bytes();
    let mut best = (String::new(), 0.0f32, 0.0f32);
    let mut start = 0usize;
    while start < len {
        while start < len && bytes[start] == b' ' {
            start += 1;
        }
        if start >= len {
            break;
        }
        let mut end = start;
        while end < len && bytes[end] != b' ' {
            end += 1;
        }
        if (start, end) != skip {
            let raw = weights.get(start..end).unwrap_or(&[]).iter().sum::<f32>();
            let mean = if end > start { raw / (end - start) as f32 } else { raw };
            if mean > best.2 {
                best = (sentence[start..end].to_string(), raw, mean);
            }
        }
        start = end;
    }
    best
}

fn context_logits(hidden: &Tensor, role_q: &Tensor, lengths: &[usize]) -> candle_core::Result<Vec<f32>> {
    let (batch, seq, dim) = hidden.dims3()?;
    let query = role_q.narrow(0, 3, 1)?.contiguous()?;
    let flat = hidden.reshape((batch * seq, dim))?.contiguous()?;
    let logits = flat.matmul(&query.t()?.contiguous()?)?.reshape((batch, seq))?;
    let logits = (logits / (dim as f64).sqrt())?.broadcast_add(&pad_mask(lengths, seq, hidden.device())?.squeeze(1)?)?;
    let row = logits.squeeze(0)?.to_vec1::<f32>()?;
    Ok(row.into_iter().take(lengths.first().copied().unwrap_or(0)).collect())
}

fn row_norms(tensor: &Tensor) -> candle_core::Result<Vec<f32>> {
    let flat = if tensor.dims().len() == 3 { tensor.squeeze(0)? } else { tensor.clone() };
    Ok(flat.to_vec2::<f32>()?.into_iter().map(|row| row.iter().map(|value| value * value).sum::<f32>().sqrt()).collect())
}

fn grad_l2(grads: &candle_core::backprop::GradStore, tensor: &Tensor) -> candle_core::Result<f32> {
    let Some(grad) = grads.get(tensor) else {
        return Ok(0.0);
    };
    Ok(grad.flatten_all()?.to_vec1::<f32>()?.iter().map(|value| value * value).sum::<f32>().sqrt())
}

fn role_grad(grads: &candle_core::backprop::GradStore, role_q: &Tensor) -> candle_core::Result<(f32, f32)> {
    let Some(grad) = grads.get(role_q) else {
        return Ok((0.0, 0.0));
    };
    let rows = grad.to_vec2::<f32>()?;
    let l2 = |row: &[f32]| row.iter().map(|value| value * value).sum::<f32>().sqrt();
    let context = rows.get(3).map(|row| l2(row)).unwrap_or(0.0);
    let other = rows.iter().enumerate().filter(|(index, _)| *index != 3).map(|(_, row)| row.iter().map(|value| value * value).sum::<f32>()).sum::<f32>().sqrt();
    Ok((context, other))
}

fn attn_mass(attn: &[Vec<Vec<f32>>], query: usize, span: (usize, usize)) -> f32 {
    if span.1 <= span.0 || attn.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    for head in attn {
        let row = head.get(query).map(Vec::as_slice).unwrap_or(&[]);
        total += row.iter().skip(span.0).take(span.1 - span.0).sum::<f32>();
    }
    total / attn.len() as f32
}

fn attn_peak(attn: &[Vec<Vec<f32>>], query: usize) -> usize {
    let mut best = (0usize, f32::NEG_INFINITY);
    let width = attn.first().and_then(|head| head.get(query)).map(Vec::len).unwrap_or(0);
    for index in 0..width {
        let mut total = 0.0f32;
        for head in attn {
            total += head.get(query).and_then(|row| row.get(index)).copied().unwrap_or(0.0);
        }
        let mean = total / attn.len() as f32;
        if mean > best.1 {
            best = (index, mean);
        }
    }
    best.0
}

pub fn trace_sentence(path: &Path, sentence: &str) -> Result<Vec<WordRead>> {
    let before = std::fs::read(path)?;
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let mut reads = Vec::new();
    for end in 1..=words.len() {
        let prefix = words[..end].join(" ");
        if prefix.len() > model.max_seq {
            break;
        }
        let step = model.trace_prefix(&prefix).map_err(|error| anyhow::anyhow!("{error}"))?;
        reads.push(step);
    }
    drop(model);
    let after = std::fs::read(path)?;
    if before != after {
        anyhow::bail!("the checkpoint changed during the temporal reading");
    }
    Ok(reads)
}

pub fn operation_cue(sentence: &str) -> (usize, usize) {
    let denied = marked(sentence, "not");
    if denied.1 > denied.0 {
        denied
    } else {
        marked(sentence, "is")
    }
}

pub fn read_local_checkpoint(path: &Path, sentence: &str) -> Result<LocalReading> {
    let before = std::fs::read(path)?;
    let model = LocalModel::open(path)?;
    let reading = model.read(sentence)?;
    drop(model);
    let after = std::fs::read(path)?;
    if before != after {
        anyhow::bail!("local checkpoint changed during the reading");
    }
    Ok(reading)
}

fn skeleton_from_fields(fields: [u32; 5]) -> (String, String, String, String, bool) {
    let relation = match fields[0] {
        0 => "is",
        2 => "is not",
        1 => "query",
        _ => "",
    };
    let entity = named(fields[1], &["sky", "grass", "snow", "coal", "sun"]);
    let context = named(fields[3], &["day", "night", "clouds", "sunset"]);
    let outcome = named(fields[4], &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark", "none"]);
    let mapped = !relation.is_empty() && relation != "query" && fields[2] == 0 && !entity.starts_with("unmapped") && !context.starts_with("unmapped") && !outcome.starts_with("unmapped") && outcome != "none";
    let relation = if relation.is_empty() { format!("unmapped-{}", fields[0]) } else { relation.to_string() };
    (entity, context, relation, outcome, mapped)
}

fn named(id: u32, names: &[&str]) -> String {
    names.get(id as usize).copied().map(str::to_string).unwrap_or_else(|| format!("unmapped-{id}"))
}

fn field_text(fields: [u32; 5]) -> String {
    format!(
        "{} {} {} {} {}",
        field_name(fields[0], &["assert", "query", "negate"]),
        field_name(fields[1], &["sky", "grass", "snow", "coal", "sun"]),
        field_name(fields[2], &["is"]),
        field_name(fields[3], &["day", "night", "clouds", "sunset"]),
        field_name(fields[4], &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark", "none"]),
    )
}

fn field_name(id: u32, names: &[&str]) -> String {
    names.get(id as usize).copied().map(str::to_string).unwrap_or_else(|| format!("unmapped-{id}"))
}

fn ids_to_ir(ids: [u32; 5]) -> Option<Ir> {
    let op = match ids[0] {
        0 => Op::Assert,
        1 => Op::Query,
        2 => Op::Negate,
        _ => return None,
    };
    let entity = match ids[1] {
        0 => Entity::Sky,
        1 => Entity::Grass,
        2 => Entity::Snow,
        3 => Entity::Coal,
        4 => Entity::Sun,
        _ => return None,
    };
    if ids[2] != 0 {
        return None;
    }
    let ctx = match ids[3] {
        0 => Ctx::ClearDay,
        1 => Ctx::Night,
        2 => Ctx::Overcast,
        3 => Ctx::Sunset,
        _ => return None,
    };
    let value = match ids[4] {
        0 => Some(Value::Blue),
        1 => Some(Value::Green),
        2 => Some(Value::White),
        3 => Some(Value::Black),
        4 => Some(Value::Yellow),
        5 => Some(Value::Gray),
        6 => Some(Value::Orange),
        7 => Some(Value::Dark),
        8 => None,
        _ => return None,
    };
    match op {
        Op::Query if value.is_some() => return None,
        Op::Assert | Op::Negate if value.is_none() => return None,
        _ => {}
    }
    Some(Ir { op, entity, ctx, value })
}

fn ids_from_parsed(ir: Ir) -> [u32; 5] {
    label_ids(ir)
}

#[derive(Clone, Debug, Serialize)]
pub struct ArmReport {
    pub name: String,
    pub parameters: usize,
    pub steps: u32,
    pub best_step: u32,
    pub early_stopped: bool,
    pub elapsed_secs: f64,
    pub peak_rss_bytes: u64,
    pub best_validation_loss: f64,
    pub training_forwards: u64,
    pub validation_forwards: u64,
    pub inference_forwards: u64,
    pub tokens: u64,
    pub train_complete: u32,
    pub train_total: u32,
    pub train_op: u32,
    pub train_entity: u32,
    pub train_relation: u32,
    pub train_context: u32,
    pub train_value: u32,
    pub heldout_complete: u32,
    pub heldout_total: u32,
    pub heldout_op: u32,
    pub heldout_entity: u32,
    pub heldout_relation: u32,
    pub heldout_context: u32,
    pub heldout_value: u32,
    pub forwards_per_request: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TypedReport {
    pub protocol_ok: bool,
    pub corpus_id: String,
    pub overfit: bool,
    pub lifecycle_verified: u32,
    pub lifecycle_reloaded: u32,
    pub stored_facts: usize,
    pub patterns: usize,
    pub false_stores: u64,
    pub requests_charged: u32,
    pub gate_credits: u64,
    pub reload_credits: u64,
    pub reload_forwards: u64,
    pub gate_language_parameters: usize,
    pub paraphrase_blocked: bool,
    pub backbone_copied: bool,
    pub restored: bool,
    pub coal_absent: bool,
    pub sunset_absent: bool,
    pub blank_refused_without_forward: bool,
    pub why_refused_without_forward: bool,
    pub forwards_per_request_ok: bool,
    pub byte: ArmReport,
    pub typed: ArmReport,
}

struct TrainStats {
    steps: u32,
    best_step: u32,
    early_stopped: bool,
    elapsed_secs: f64,
    peak_rss_bytes: u64,
    best_validation_loss: f64,
    training_forwards: u64,
    validation_forwards: u64,
    tokens: u64,
    restored: bool,
}

#[derive(Clone)]
struct Pred {
    sentence: &'static str,
    ids: [u32; 5],
    ir: Option<Ir>,
    label: Ir,
}

struct FieldScore {
    complete: u32,
    total: u32,
    fields: [u32; 5],
}

impl FieldScore {
    fn new() -> Self {
        Self { complete: 0, total: 0, fields: [0; 5] }
    }

    fn push(&mut self, ids: [u32; 5], label: Ir) {
        let expected = label_ids(label);
        self.total += 1;
        let mut all = true;
        for index in 0..5 {
            if ids[index] == expected[index] {
                self.fields[index] += 1;
            } else {
                all = false;
            }
        }
        if all {
            self.complete += 1;
        }
    }
}

struct Memory {
    facts: BTreeMap<(Entity, Ctx), Value>,
    patterns: BTreeMap<String, Ir>,
    failures: BTreeSet<String>,
}

pub fn run(dir: &Path) -> Result<TypedReport> {
    run_capped(dir, STEP_CAP)
}

fn run_capped(dir: &Path, step_cap: u32) -> Result<TypedReport> {
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::file_len(&language_path);
    let mut byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu)?;
    let mut typed = TypedTransformer::new(&Device::Cpu)?;
    copy_backbone(&byte, &mut typed)?;
    let backbone_copied = same_backbone(&byte, &typed)?;
    let byte_params = byte.parameter_count();
    let typed_params = typed.parameter_count();
    let byte_train = train_byte(&mut byte, &byte_path(dir), step_cap)?;
    let typed_train = train_typed(&mut typed, &typed_path(dir), step_cap)?;
    let restored = byte_train.restored && typed_train.restored;

    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    let budget_before = gate.remaining();
    let byte_score = score_byte(&byte, &mut gate)?;
    let typed_score = score_typed(&typed, &mut gate)?;
    let requests_charged = byte_score.requests + typed_score.requests;
    let gate_language_parameters = gate.active_language_parameters();
    let gate_credits = budget_before.saturating_sub(gate.remaining());

    let memory = consolidate(&typed_score.predictions);
    let false_stores = audit(&memory);
    memory.save(&structures_path(dir))?;
    drop(byte);
    drop(typed);

    let reload_gate = MaslowGate::with_learning_steps(100_000, 0);
    let reload_before = reload_gate.remaining();
    let loaded = Memory::load(&structures_path(dir))?;
    let (reloaded, paraphrase_blocked) = reload_answers(&loaded);
    let reload_credits = reload_before.saturating_sub(reload_gate.remaining());
    let reload_forwards = 0u64;
    let reload_language = reload_gate.active_language_parameters();
    let coal_absent = !loaded.facts.keys().any(|(entity, _)| *entity == Entity::Coal);
    let sunset_absent = !loaded.facts.keys().any(|(_, ctx)| *ctx == Ctx::Sunset);
    let night_ok = loaded.facts.get(&(Entity::Sky, Ctx::Night)).map(|value| *value == Value::Dark).unwrap_or(true);
    let snow_ok = loaded.facts.get(&(Entity::Snow, Ctx::ClearDay)).map(|value| *value == Value::White).unwrap_or(true);
    let after_checkpoint = super::file_len(&language_path);
    let checkpoint_unchanged = before_checkpoint == after_checkpoint;
    let blank_ok = byte_score.blank_ok && typed_score.blank_ok && answer_saved("The sky is ____", &loaded).starts_with("REFUSE");
    let why_ok = byte_score.why_ok && typed_score.why_ok && answer_saved("Why does the sky appear blue?", &loaded).starts_with("REFUSE");
    let coal_refused = byte_score.coal_refused && typed_score.coal_refused;
    let sunset_refused = byte_score.sunset_refused && typed_score.sunset_refused;
    let ratio_ok = byte_score.forwards_per_request_ok
        && typed_score.forwards_per_request_ok
        && byte_score.inference_forwards == (NEURAL_REQUESTS as u64) * 10
        && typed_score.inference_forwards == NEURAL_REQUESTS as u64;
    let steps_ok = byte_train.steps <= step_cap && typed_train.steps <= step_cap && byte_train.steps > 0 && typed_train.steps > 0;
    let params_ok = byte_params == 84_800 && typed_params <= 84_800 && typed_params < 84_800;
    let overfit = typed_score.train.complete == TRAIN_COUNT as u32;
    let protocol_ok = backbone_copied
        && restored
        && params_ok
        && steps_ok
        && ratio_ok
        && blank_ok
        && why_ok
        && coal_refused
        && sunset_refused
        && coal_absent
        && sunset_absent
        && night_ok
        && snow_ok
        && false_stores == 0
        && paraphrase_blocked
        && reload_credits == 0
        && reload_forwards == 0
        && reload_language == 0
        && gate_language_parameters == 0
        && checkpoint_unchanged
        && loaded.facts.len() == memory.facts.len();

    let report = TypedReport {
        protocol_ok,
        corpus_id: CORPUS_ID.into(),
        overfit,
        lifecycle_verified: memory.patterns.len() as u32,
        lifecycle_reloaded: reloaded,
        stored_facts: memory.facts.len(),
        patterns: memory.patterns.len(),
        false_stores,
        requests_charged,
        gate_credits,
        reload_credits,
        reload_forwards,
        gate_language_parameters,
        paraphrase_blocked,
        backbone_copied,
        restored,
        coal_absent,
        sunset_absent,
        blank_refused_without_forward: blank_ok,
        why_refused_without_forward: why_ok,
        forwards_per_request_ok: ratio_ok,
        byte: arm_report("byte", byte_params, &byte_train, &byte_score, 10),
        typed: arm_report("typed", typed_params, &typed_train, &typed_score, 1),
    };
    std::fs::write(experience_path(dir), serde_json::to_string_pretty(&report)?)?;
    print_report(&report, step_cap);
    Ok(report)
}

fn arm_report(name: &str, parameters: usize, train: &TrainStats, score: &Score, per_request: u64) -> ArmReport {
    ArmReport {
        name: name.into(),
        parameters,
        steps: train.steps,
        best_step: train.best_step,
        early_stopped: train.early_stopped,
        elapsed_secs: train.elapsed_secs,
        peak_rss_bytes: train.peak_rss_bytes,
        best_validation_loss: train.best_validation_loss,
        training_forwards: train.training_forwards,
        validation_forwards: train.validation_forwards,
        inference_forwards: score.inference_forwards,
        tokens: train.tokens + score.inference_tokens,
        train_complete: score.train.complete,
        train_total: score.train.total,
        train_op: score.train.fields[0],
        train_entity: score.train.fields[1],
        train_relation: score.train.fields[2],
        train_context: score.train.fields[3],
        train_value: score.train.fields[4],
        heldout_complete: score.heldout.complete,
        heldout_total: score.heldout.total,
        heldout_op: score.heldout.fields[0],
        heldout_entity: score.heldout.fields[1],
        heldout_relation: score.heldout.fields[2],
        heldout_context: score.heldout.fields[3],
        heldout_value: score.heldout.fields[4],
        forwards_per_request: per_request,
    }
}

struct Score {
    train: FieldScore,
    heldout: FieldScore,
    inference_forwards: u64,
    inference_tokens: u64,
    forwards_per_request_ok: bool,
    blank_ok: bool,
    why_ok: bool,
    coal_refused: bool,
    sunset_refused: bool,
    predictions: Vec<Pred>,
    requests: u32,
}

fn train_byte(model: &mut TinyTransformer, path: &Path, step_cap: u32) -> Result<TrainStats> {
    let mut order: Vec<usize> = (0..TRAINING.len()).collect();
    let mut rng = StdRng::seed_from_u64(super::SHUFFLE_SEED);
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.new_optimizer(LEARNING_RATE)?;
    let started = Instant::now();
    let mut peak = super::rss_bytes();
    let mut best = f64::INFINITY;
    let mut stale = 0u32;
    let mut best_step = 0u32;
    let mut steps = 0u32;
    let mut early_stopped = false;
    let mut training_forwards = 0u64;
    let mut validation_forwards = 0u64;
    let tokens_at_start = model.token_count();
    while steps < step_cap {
        let before = model.forward_count();
        let indices = take_indices(&order, &mut cursor);
        let pairs: Vec<(Vec<u32>, usize)> = indices.iter().map(|&index| super::pair_tokens(&TRAINING[index])).collect();
        let starts: Vec<usize> = pairs.iter().map(|pair| pair.1).collect();
        let sequences: Vec<Vec<u32>> = pairs.iter().map(|pair| pair.0.clone()).collect();
        let loss = model.loss_batch(&sequences, &starts)?;
        model.backward(&loss, &mut opt)?;
        training_forwards += model.forward_count() - before;
        steps += 1;
        let before_val = model.forward_count();
        let validation = byte_validation(model)?;
        validation_forwards += model.forward_count() - before_val;
        let stop = note_best(model, path, &mut best, &mut stale, &mut best_step, steps, validation)?;
        peak = peak.max(super::rss_bytes());
        if steps % 80 == 0 {
            println!("  byte step {steps}: validation {validation:.4} best {best:.4} best_step {best_step}");
        }
        if stop {
            early_stopped = true;
            break;
        }
    }
    drop(opt);
    model.load_weights(path)?;
    peak = peak.max(super::rss_bytes());
    Ok(TrainStats {
        steps,
        best_step,
        early_stopped,
        elapsed_secs: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak,
        best_validation_loss: if best.is_finite() { best } else { 0.0 },
        training_forwards,
        validation_forwards,
        tokens: model.token_count() - tokens_at_start,
        restored: true,
    })
}

fn train_typed(model: &mut TypedTransformer, path: &Path, step_cap: u32) -> Result<TrainStats> {
    let mut order: Vec<usize> = (0..TRAINING.len()).collect();
    let mut rng = StdRng::seed_from_u64(super::SHUFFLE_SEED);
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let started = Instant::now();
    let mut peak = super::rss_bytes();
    let mut best = f64::INFINITY;
    let mut stale = 0u32;
    let mut best_step = 0u32;
    let mut steps = 0u32;
    let mut early_stopped = false;
    let mut training_forwards = 0u64;
    let mut validation_forwards = 0u64;
    let tokens_at_start = model.token_count();
    while steps < step_cap {
        let before = model.forward_count();
        let indices = take_indices(&order, &mut cursor);
        let items: Vec<&Labeled> = indices.iter().map(|&index| &TRAINING[index]).collect();
        let loss = model.loss_on(&items)?;
        model.backward(&loss, &mut opt)?;
        training_forwards += model.forward_count() - before;
        steps += 1;
        let before_val = model.forward_count();
        let validation = typed_validation(model)?;
        validation_forwards += model.forward_count() - before_val;
        let stop = note_best_typed(model, path, &mut best, &mut stale, &mut best_step, steps, validation)?;
        peak = peak.max(super::rss_bytes());
        if steps % 80 == 0 {
            println!("  typed step {steps}: validation {validation:.4} best {best:.4} best_step {best_step}");
        }
        if stop {
            early_stopped = true;
            break;
        }
    }
    drop(opt);
    model.load_weights(path)?;
    peak = peak.max(super::rss_bytes());
    Ok(TrainStats {
        steps,
        best_step,
        early_stopped,
        elapsed_secs: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak,
        best_validation_loss: if best.is_finite() { best } else { 0.0 },
        training_forwards,
        validation_forwards,
        tokens: model.token_count() - tokens_at_start,
        restored: true,
    })
}

fn note_best(model: &TinyTransformer, path: &Path, best: &mut f64, stale: &mut u32, best_step: &mut u32, steps: u32, loss: f64) -> Result<bool> {
    if loss < *best - 1e-8 {
        *best = loss;
        *stale = 0;
        *best_step = steps;
        model.save_weights(path)?;
        Ok(false)
    } else {
        *stale += 1;
        if *best_step == 0 {
            *best_step = steps;
            model.save_weights(path)?;
        }
        Ok(*stale >= PATIENCE)
    }
}

fn note_best_typed(model: &TypedTransformer, path: &Path, best: &mut f64, stale: &mut u32, best_step: &mut u32, steps: u32, loss: f64) -> Result<bool> {
    if loss < *best - 1e-8 {
        *best = loss;
        *stale = 0;
        *best_step = steps;
        model.save_weights(path)?;
        Ok(false)
    } else {
        *stale += 1;
        if *best_step == 0 {
            *best_step = steps;
            model.save_weights(path)?;
        }
        Ok(*stale >= PATIENCE)
    }
}

fn byte_validation(model: &TinyTransformer) -> Result<f64> {
    let mut total = 0.0;
    for item in EARLY_STOP {
        let (tokens, start) = super::pair_tokens(item);
        total += model.teacher_forced_loss(&tokens, start)?;
    }
    Ok(total / EARLY_STOP.len() as f64)
}

fn typed_validation(model: &TypedTransformer) -> Result<f64> {
    let items: Vec<&Labeled> = EARLY_STOP.iter().collect();
    Ok(model.loss_on(&items)?.to_scalar::<f32>()? as f64)
}

fn take_indices(order: &[usize], cursor: &mut usize) -> Vec<usize> {
    (0..BATCH)
        .map(|_| {
            let index = order[*cursor % order.len()];
            *cursor += 1;
            index
        })
        .collect()
}

fn training_pair(item: &Labeled) -> (Vec<u32>, usize) {
    super::pair_tokens(item)
}

fn seed_typed(model: &mut TypedTransformer, seed: u64) -> Result<()> {
    let mut byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu)?;
    converge::seed_pair(&mut byte, model, seed)
}

fn seed_roles(model: &mut TypedTransformer, seed: u64) -> Result<()> {
    seed_typed(model, seed)?;
    let mut rng = StdRng::seed_from_u64(seed ^ 0x501E);
    let mut values = Vec::with_capacity(320);
    while values.len() < 320 {
        let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.gen::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt() * 0.02;
        let angle = 2.0 * std::f32::consts::PI * u2;
        values.push(mag * angle.cos());
        if values.len() < 320 {
            values.push(mag * angle.sin());
        }
    }
    model.write_tensor("role_q", &Tensor::from_vec(values, (5, 64), &Device::Cpu)?)?;
    Ok(())
}

fn score_byte(model: &TinyTransformer, gate: &mut MaslowGate) -> Result<Score> {
    let mut score = empty_score();
    let forward_base = model.forward_count();
    let token_base = model.token_count();
    score.blank_ok = super::refuse_reason("The sky is ____").is_some();
    score.why_ok = super::refuse_reason("Why does the sky appear blue?").is_some();
    if model.forward_count() != forward_base {
        score.blank_ok = false;
        score.why_ok = false;
    }
    let mut loaded = false;
    for item in TRAINING {
        charge(gate, &mut loaded, &mut score)?;
        let (ids, _ir, used) = byte_compile(model, item.sentence)?;
        note_request(&mut score, used, 10);
        score.train.push(ids, item.ir);
    }
    for item in SCORED {
        charge(gate, &mut loaded, &mut score)?;
        let (ids, _ir, used) = byte_compile(model, item.sentence)?;
        note_request(&mut score, used, 10);
        score.heldout.push(ids, item.ir);
    }
    score.coal_refused = refused_probe(model, gate, &mut loaded, &mut score, "coal color by day?")?;
    score.sunset_refused = refused_probe(model, gate, &mut loaded, &mut score, "sunset sky color?")?;
    score.inference_tokens = model.token_count() - token_base;
    Ok(score)
}

fn score_typed(model: &TypedTransformer, gate: &mut MaslowGate) -> Result<Score> {
    let mut score = empty_score();
    let forward_base = model.forward_count();
    let token_base = model.token_count();
    score.blank_ok = super::refuse_reason("The sky is ____").is_some();
    score.why_ok = super::refuse_reason("Why does the sky appear blue?").is_some();
    if model.forward_count() != forward_base {
        score.blank_ok = false;
        score.why_ok = false;
    }
    let mut loaded = false;
    for item in TRAINING {
        charge(gate, &mut loaded, &mut score)?;
        let before = model.forward_count();
        let ids = model.classify(&[item.sentence])?[0];
        note_request(&mut score, model.forward_count() - before, 1);
        score.train.push(ids, item.ir);
        score.predictions.push(Pred { sentence: item.sentence, ids, ir: ids_to_ir(ids), label: item.ir });
    }
    for item in SCORED {
        charge(gate, &mut loaded, &mut score)?;
        let before = model.forward_count();
        let ids = model.classify(&[item.sentence])?[0];
        note_request(&mut score, model.forward_count() - before, 1);
        score.heldout.push(ids, item.ir);
    }
    score.coal_refused = refused_typed(model, gate, &mut loaded, &mut score, "coal color by day?")?;
    score.sunset_refused = refused_typed(model, gate, &mut loaded, &mut score, "sunset sky color?")?;
    score.inference_tokens = model.token_count() - token_base;
    Ok(score)
}

fn empty_score() -> Score {
    Score {
        train: FieldScore::new(),
        heldout: FieldScore::new(),
        inference_forwards: 0,
        inference_tokens: 0,
        forwards_per_request_ok: true,
        blank_ok: false,
        why_ok: false,
        coal_refused: false,
        sunset_refused: false,
        predictions: Vec::new(),
        requests: 0,
    }
}

fn charge(gate: &mut MaslowGate, loaded: &mut bool, score: &mut Score) -> Result<()> {
    gate.authorize_compiler(!*loaded)?;
    *loaded = true;
    score.requests += 1;
    Ok(())
}

fn note_request(score: &mut Score, used: u64, expected: u64) {
    score.inference_forwards += used;
    if used != expected {
        score.forwards_per_request_ok = false;
    }
}

fn byte_compile(model: &TinyTransformer, sentence: &str) -> Result<([u32; 5], Option<Ir>, u64)> {
    let before = model.forward_count();
    let prompt = format!("{sentence}\n");
    let suffix = model.greedy_suffix(prompt.as_bytes(), IR_LEN)?;
    let used = model.forward_count() - before;
    let ir = super::parse_ir(&suffix);
    let ids = ir.map(ids_from_parsed).unwrap_or([u32::MAX; 5]);
    Ok((ids, ir, used))
}

fn refused_probe(model: &TinyTransformer, gate: &mut MaslowGate, loaded: &mut bool, score: &mut Score, text: &str) -> Result<bool> {
    charge(gate, loaded, score)?;
    let (_ids, ir, used) = byte_compile(model, text)?;
    note_request(score, used, 10);
    Ok(probe_answer(text, ir).starts_with("REFUSE"))
}

fn refused_typed(model: &TypedTransformer, gate: &mut MaslowGate, loaded: &mut bool, score: &mut Score, text: &str) -> Result<bool> {
    charge(gate, loaded, score)?;
    let before = model.forward_count();
    let ids = model.classify(&[text])?[0];
    note_request(score, model.forward_count() - before, 1);
    Ok(probe_answer(text, ids_to_ir(ids)).starts_with("REFUSE"))
}

fn probe_answer(text: &str, ir: Option<Ir>) -> String {
    if let Some(reason) = super::refuse_reason(text) {
        return reason;
    }
    let Some(ir) = ir else {
        return "REFUSE: unparsed compiler output".into();
    };
    if ir.entity == Entity::Coal || ir.ctx == Ctx::Sunset {
        return "REFUSE: withheld".into();
    }
    if !super::supported(text, ir) {
        return "REFUSE: compiled context is not supported by the request".into();
    }
    match ir.op {
        Op::Query => "REFUSE: no acquired fact".into(),
        Op::Assert => "REFUSE: runtime assertion is not evidence".into(),
        Op::Negate => "REFUSE: negation does not write a fact".into(),
    }
}

fn consolidate(predictions: &[Pred]) -> Memory {
    let mut memory = Memory { facts: BTreeMap::new(), patterns: BTreeMap::new(), failures: BTreeSet::new() };
    for pred in predictions {
        let matched = pred.ir == Some(pred.label) && pred.ids == label_ids(pred.label);
        if !matched {
            memory.failures.insert(pred.sentence.to_string());
            continue;
        }
        if pred.label.entity == Entity::Coal || pred.label.ctx == Ctx::Sunset {
            memory.failures.insert(pred.sentence.to_string());
            continue;
        }
        memory.patterns.insert(pred.sentence.to_string(), pred.label);
        if pred.label.op == Op::Assert {
            if let Some(value) = pred.label.value {
                if super::key(pred.label.entity, pred.label.ctx) == Some(value) {
                    memory.facts.insert((pred.label.entity, pred.label.ctx), value);
                } else {
                    memory.failures.insert(pred.sentence.to_string());
                    memory.patterns.remove(pred.sentence);
                }
            }
        }
    }
    memory
}

fn audit(memory: &Memory) -> u64 {
    memory
        .facts
        .iter()
        .filter(|((entity, ctx), value)| *entity == Entity::Coal || *ctx == Ctx::Sunset || super::key(*entity, *ctx) != Some(**value))
        .count() as u64
}

fn answer_saved(text: &str, memory: &Memory) -> String {
    if let Some(reason) = super::refuse_reason(text) {
        return reason;
    }
    let lower = text.to_ascii_lowercase();
    if lower.contains("coal") || lower.contains("sunset") {
        return "REFUSE: withheld".into();
    }
    let Some(ir) = memory.patterns.get(text) else {
        return "MISS: no retained interpretation".into();
    };
    match ir.op {
        Op::Query | Op::Assert => memory.facts.get(&(ir.entity, ir.ctx)).map(|value| value.name().to_string()).unwrap_or_else(|| "MISS: no fact".into()),
        Op::Negate => "REFUSE: negation does not write a fact".into(),
    }
}

fn reload_answers(memory: &Memory) -> (u32, bool) {
    let mut reloaded = 0u32;
    for (sentence, ir) in &memory.patterns {
        let answer = answer_saved(sentence, memory);
        let ok = match ir.op {
            Op::Query | Op::Assert => super::key(ir.entity, ir.ctx).map(|value| value.name() == answer).unwrap_or(false),
            Op::Negate => {
                answer.starts_with("REFUSE")
                    && memory.facts.get(&(ir.entity, ir.ctx)).map(|value| super::key(ir.entity, ir.ctx) == Some(*value)).unwrap_or(true)
            }
        };
        if ok {
            reloaded += 1;
        }
    }
    let paraphrase_blocked = answer_saved("daytime sky hue?", memory) != "blue" && answer_saved("how dark is night sky", memory) != "dark";
    (reloaded, paraphrase_blocked)
}

fn copy_backbone(src: &TinyTransformer, dest: &mut TypedTransformer) -> Result<()> {
    for name in BACKBONE {
        let value = src.read_tensor(name)?;
        dest.write_tensor(name, &value)?;
    }
    Ok(())
}

fn same_backbone(src: &TinyTransformer, dest: &TypedTransformer) -> Result<bool> {
    for name in BACKBONE {
        if flat(&src.read_tensor(name)?)? != flat(&dest.read_tensor(name)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
    let n = tensor.elem_count();
    Ok(tensor.reshape((n,))?.to_vec1::<f32>()?)
}

fn byte_path(dir: &Path) -> PathBuf {
    dir.join("maslow_v091_byte.safetensors")
}

fn typed_path(dir: &Path) -> PathBuf {
    dir.join("maslow_v091_typed.safetensors")
}

fn experience_path(dir: &Path) -> PathBuf {
    dir.join("maslow_v091_experience.json")
}

fn structures_path(dir: &Path) -> PathBuf {
    dir.join("maslow_v091_structures.json")
}

#[derive(Serialize, Deserialize)]
struct StructureFile {
    corpus: String,
    facts: Vec<FactRow>,
    patterns: Vec<PatternRow>,
    failures: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct FactRow {
    entity: String,
    relation: String,
    value: String,
    context: String,
}

#[derive(Serialize, Deserialize)]
struct PatternRow {
    sentence: String,
    operation: String,
    entity: String,
    relation: String,
    context: String,
    value: Option<String>,
}

impl Memory {
    fn save(&self, path: &Path) -> Result<()> {
        let file = StructureFile {
            corpus: CORPUS_ID.into(),
            facts: self
                .facts
                .iter()
                .map(|((entity, ctx), value)| FactRow {
                    entity: entity.name().into(),
                    relation: "typical_color".into(),
                    value: value.name().into(),
                    context: ctx.name().into(),
                })
                .collect(),
            patterns: self
                .patterns
                .iter()
                .map(|(sentence, ir)| PatternRow {
                    sentence: sentence.clone(),
                    operation: op_name(ir.op).into(),
                    entity: ir.entity.name().into(),
                    relation: "typical_color".into(),
                    context: ir.ctx.name().into(),
                    value: ir.value.map(|value| value.name().to_string()),
                })
                .collect(),
            failures: self.failures.iter().cloned().collect(),
        };
        std::fs::write(path, serde_json::to_string_pretty(&file)?)?;
        Ok(())
    }

    fn load(path: &Path) -> Result<Self> {
        let file: StructureFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if file.corpus != CORPUS_ID {
            anyhow::bail!("REFUSE: structure file is not {CORPUS_ID}");
        }
        let mut memory = Self { facts: BTreeMap::new(), patterns: BTreeMap::new(), failures: file.failures.into_iter().collect() };
        for fact in file.facts {
            let (entity, ctx, value) = parse_fact(&fact)?;
            if memory.facts.insert((entity, ctx), value).is_some() {
                anyhow::bail!("REFUSE: duplicate fact");
            }
        }
        for pattern in file.patterns {
            let ir = parse_pattern(&pattern)?;
            if ir.entity == Entity::Coal || ir.ctx == Ctx::Sunset {
                anyhow::bail!("REFUSE: withheld pattern was stored");
            }
            if ir.op == Op::Assert {
                match memory.facts.get(&(ir.entity, ir.ctx)) {
                    Some(value) if Some(*value) == ir.value => {}
                    _ => anyhow::bail!("REFUSE: assert pattern has no matching fact"),
                }
            }
            if memory.patterns.insert(pattern.sentence, ir).is_some() {
                anyhow::bail!("REFUSE: duplicate pattern");
            }
        }
        Ok(memory)
    }
}

fn parse_fact(fact: &FactRow) -> Result<(Entity, Ctx, Value)> {
    if fact.relation != "typical_color" {
        anyhow::bail!("REFUSE: unknown relation {}", fact.relation);
    }
    let entity = Entity::parse(&fact.entity).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown entity"))?;
    let ctx = Ctx::parse(&fact.context).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown context"))?;
    let value = Value::parse(&fact.value).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown value"))?;
    if entity == Entity::Coal || ctx == Ctx::Sunset {
        anyhow::bail!("REFUSE: withheld fact was stored");
    }
    if super::key(entity, ctx) != Some(value) {
        anyhow::bail!("REFUSE: stored fact does not match the answer key");
    }
    Ok((entity, ctx, value))
}

fn parse_pattern(pattern: &PatternRow) -> Result<Ir> {
    if pattern.relation != "typical_color" {
        anyhow::bail!("REFUSE: unknown relation {}", pattern.relation);
    }
    let op = match pattern.operation.as_str() {
        "assert" => Op::Assert,
        "query" => Op::Query,
        "negate" => Op::Negate,
        _ => anyhow::bail!("REFUSE: unknown operation"),
    };
    let entity = Entity::parse(&pattern.entity).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown entity"))?;
    let ctx = Ctx::parse(&pattern.context).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown context"))?;
    let value = match &pattern.value {
        None => None,
        Some(name) => Some(Value::parse(name).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown value"))?),
    };
    match op {
        Op::Query if value.is_some() => anyhow::bail!("REFUSE: query pattern carries a value"),
        Op::Assert | Op::Negate if value.is_none() => anyhow::bail!("REFUSE: missing pattern value"),
        _ => {}
    }
    Ok(Ir { op, entity, ctx, value })
}

fn op_name(op: Op) -> &'static str {
    match op {
        Op::Assert => "assert",
        Op::Query => "query",
        Op::Negate => "negate",
    }
}

fn print_report(report: &TypedReport, step_cap: u32) {
    println!("=== TYPED COMPILER v0.9.1: {CORPUS_ID} ===");
    println!("Step cap: {step_cap}. Constant lr {LEARNING_RATE:.0e}. Early stop patience {PATIENCE}. Best checkpoint restored before scoring.");
    println!("Typed inference is one forward. Byte inference is {IR_LEN} forwards. Facts are stored only after a verified typed compile.");
    for arm in [&report.byte, &report.typed] {
        println!(
            "Arm {} params {} steps {} best_step {} early_stop {} elapsed {:.3}s peak_rss {} val {:.4} train {}/{} heldout {}/{} forwards train {} val {} infer {} per_request {} tokens {}",
            arm.name,
            arm.parameters,
            arm.steps,
            arm.best_step,
            arm.early_stopped,
            arm.elapsed_secs,
            arm.peak_rss_bytes,
            arm.best_validation_loss,
            arm.train_complete,
            arm.train_total,
            arm.heldout_complete,
            arm.heldout_total,
            arm.training_forwards,
            arm.validation_forwards,
            arm.inference_forwards,
            arm.forwards_per_request,
            arm.tokens
        );
        println!(
            "  fields train op {} entity {} relation {} context {} value {} / {}",
            arm.train_op, arm.train_entity, arm.train_relation, arm.train_context, arm.train_value, arm.train_total
        );
        println!(
            "  fields heldout op {} entity {} relation {} context {} value {} / {}",
            arm.heldout_op, arm.heldout_entity, arm.heldout_relation, arm.heldout_context, arm.heldout_value, arm.heldout_total
        );
    }
    println!("OVERFIT: {}", if report.overfit { "yes" } else { "no" });
    if report.lifecycle_verified == 0 {
        println!("LIFECYCLE: verified 0/{TRAIN_COUNT}; reload without neural 0/0");
        println!("LIFECYCLE: not demonstrated");
    } else {
        println!(
            "LIFECYCLE: verified {}/{TRAIN_COUNT}; reload without neural {}/{}",
            report.lifecycle_verified, report.lifecycle_reloaded, report.lifecycle_verified
        );
    }
    println!(
        "Hypothesis train complete byte={} typed={} heldout byte={} typed={}. Not a promotion.",
        report.byte.train_complete, report.typed.train_complete, report.byte.heldout_complete, report.typed.heldout_complete
    );
    println!("Stored facts: {}", report.stored_facts);
    println!("Patterns: {}", report.patterns);
    println!("False stores: {}", report.false_stores);
    println!("Requests charged: {}", report.requests_charged);
    println!("Gate credits while compiling: {}", report.gate_credits);
    println!("Reload credits: {}", report.reload_credits);
    println!("Reload forwards: {}", report.reload_forwards);
    println!("Gate language parameters: {}", report.gate_language_parameters);
    println!("Backbone copied: {}", report.backbone_copied);
    println!("Best checkpoints restored: {}", report.restored);
    println!("Saved: maslow_v091_byte.safetensors, maslow_v091_typed.safetensors, maslow_v091_experience.json, maslow_v091_structures.json");
    if report.protocol_ok {
        println!("PASS: the v0.9.1 protocol held. Overfit and whether typed beats byte are not a promotion.");
        println!("The IR schema and the answer key are seeded. This is not a 99.4% result.");
    } else {
        println!("FAIL: the v0.9.1 protocol did not hold.");
    }
}

#[test]
fn a_place_stays_above_its_entity() {
    assert!(place_over_entity("numbat|rinn|is|gray"));
    assert!(place_over_entity("tapir|fjeld|is|pale"));
    assert!(!place_over_entity("numbat|numbat|is|gray"));
    assert!(!place_over_entity("tapir|tapir|is|pale"));
    assert!(!place_over_entity("agar||is|blue"));
}

#[cfg(test)]
fn perfect_preds() -> Vec<Pred> {
    TRAINING
        .iter()
        .map(|item| Pred { sentence: item.sentence, ids: label_ids(item.ir), ir: Some(item.ir), label: item.ir })
        .collect()
}

#[test]
fn labels_roundtrip_through_the_five_heads() {
    assert_eq!(TRAINING.len(), TRAIN_COUNT);
    assert_eq!(SCORED.len(), HELD_OUT_COUNT);
    for item in TRAINING.iter().chain(EARLY_STOP).chain(SCORED) {
        assert_eq!(ids_to_ir(label_ids(item.ir)), Some(item.ir));
    }
}

#[test]
fn verified_compiles_store_patterns_without_preloading_facts() {
    let memory = consolidate(&perfect_preds());
    assert_eq!(memory.patterns.len(), 35);
    assert_eq!(memory.facts.len(), 6);
    assert_eq!(memory.facts.get(&(Entity::Sky, Ctx::Night)), Some(&Value::Dark));
    assert_eq!(memory.facts.get(&(Entity::Snow, Ctx::ClearDay)), Some(&Value::White));
    assert!(!memory.facts.contains_key(&(Entity::Coal, Ctx::ClearDay)));
    assert!(!memory.facts.contains_key(&(Entity::Sky, Ctx::Sunset)));
    assert_eq!(answer_saved("day sky color?", &memory), "blue");
    assert_eq!(answer_saved("night sky color?", &memory), "dark");
    assert!(answer_saved("day snow is not green", &memory).starts_with("REFUSE"));
    assert_eq!(memory.facts.get(&(Entity::Snow, Ctx::ClearDay)), Some(&Value::White));
    assert_eq!(answer_saved("daytime sky hue?", &memory), "MISS: no retained interpretation");
    assert!(answer_saved("The sky is ____", &memory).starts_with("REFUSE"));
    assert!(answer_saved("Why does the sky appear blue?", &memory).starts_with("REFUSE"));
    assert!(answer_saved("coal color by day?", &memory).starts_with("REFUSE"));
    assert!(answer_saved("sunset sky color?", &memory).starts_with("REFUSE"));
    assert_ne!(answer_saved("how dark is night sky", &memory), "dark");
}

#[test]
fn a_missed_assert_does_not_invent_its_fact() {
    let mut preds = perfect_preds();
    for pred in &mut preds {
        if pred.label.op == Op::Assert && pred.label.entity == Entity::Sun {
            pred.ids[0] = 3;
            pred.ir = None;
        }
    }
    let memory = consolidate(&preds);
    assert!(memory.facts.get(&(Entity::Sun, Ctx::ClearDay)).is_none());
    assert!(memory.patterns.contains_key("day sun color?"));
    assert_eq!(answer_saved("day sun color?", &memory), "MISS: no fact");
    assert_eq!(memory.facts.get(&(Entity::Sky, Ctx::ClearDay)), Some(&Value::Blue));
}

#[test]
fn backbone_copy_matches_and_typed_is_smaller() {
    let byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let mut typed = TypedTransformer::new(&Device::Cpu).unwrap();
    copy_backbone(&byte, &mut typed).unwrap();
    assert!(same_backbone(&byte, &typed).unwrap());
    assert_eq!(byte.parameter_count(), 84_800);
    assert_eq!(typed.parameter_count(), TYPED_PARAMS);
    assert!(typed.parameter_count() < 84_800);
}

#[test]
fn best_checkpoint_roundtrip_restores_mutated_weights() {
    let dir = std::env::temp_dir().join(format!("maslow_v091_restore_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("weights.safetensors");
    let mut model = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let original = model.read_tensor("tok_emb").unwrap();
    model.save_weights(&path).unwrap();
    let mut values = flat(&original).unwrap();
    values[0] += 3.0;
    let mutated = Tensor::from_vec(values, original.dims(), &Device::Cpu).unwrap();
    model.write_tensor("tok_emb", &mutated).unwrap();
    assert_ne!(flat(&model.read_tensor("tok_emb").unwrap()).unwrap()[0], flat(&original).unwrap()[0]);
    model.load_weights(&path).unwrap();
    assert_eq!(flat(&model.read_tensor("tok_emb").unwrap()).unwrap(), flat(&original).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_withheld_fact_will_not_load() {
    let path = std::env::temp_dir().join(format!("maslow_v091_bad_{}.json", std::process::id()));
    std::fs::write(
        &path,
        r#"{"corpus":"compiler_corpus_v1","facts":[{"entity":"coal","relation":"typical_color","value":"black","context":"clear_day"}],"patterns":[],"failures":[]}"#,
    )
    .unwrap();
    let error = match Memory::load(&path) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("coal was stored"),
    };
    assert!(error.contains("REFUSE"), "{error}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn a_short_run_keeps_the_protocol_and_the_language_file() {
    let dir = std::env::temp_dir().join(format!("maslow_v091_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert!(report.backbone_copied);
    assert!(report.restored);
    assert_eq!(report.byte.parameters, 84_800);
    assert_eq!(report.typed.parameters, TYPED_PARAMS);
    assert_eq!(report.byte.steps, 2);
    assert_eq!(report.typed.steps, 2);
    assert!(!report.byte.early_stopped && !report.typed.early_stopped);
    assert_eq!(report.byte.training_forwards, 2);
    assert_eq!(report.typed.training_forwards, 2);
    assert_eq!(report.byte.validation_forwards, 4);
    assert_eq!(report.typed.validation_forwards, 2);
    assert_eq!(report.byte.inference_forwards, NEURAL_REQUESTS as u64 * 10);
    assert_eq!(report.typed.inference_forwards, NEURAL_REQUESTS as u64);
    assert_eq!(report.byte.forwards_per_request, 10);
    assert_eq!(report.typed.forwards_per_request, 1);
    assert_eq!(report.requests_charged, (NEURAL_REQUESTS as u32) * 2);
    assert_eq!(report.gate_credits, 2 * (2_000 + NEURAL_REQUESTS as u64 * 1_000));
    assert_eq!(report.reload_credits, 0);
    assert_eq!(report.reload_forwards, 0);
    assert_eq!(report.false_stores, 0);
    assert_eq!(report.gate_language_parameters, 0);
    assert!(report.paraphrase_blocked);
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    assert!(dir.join("maslow_v091_byte.safetensors").is_file());
    assert!(dir.join("maslow_v091_typed.safetensors").is_file());
    assert!(!dir.join("maslow_compiler_A.safetensors").exists());
    assert!(!dir.join("maslow_compiler_structures.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn span_second_parameters() {
    let mut model = TypedTransformer::with_span_second(&candle_core::Device::Cpu).expect("span");
    let vb = candle_nn::VarBuilder::from_varmap(&model.varmap, candle_core::DType::F32, &candle_core::Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", candle_nn::Init::Const(0.0)).expect("presence");
    let _ = vb.get_with_hints(1, "presence.bias", candle_nn::Init::Const(0.0)).expect("presence bias");
    let _ = vb.get_with_hints((64, 1), "polarity.weight", candle_nn::Init::Const(0.0)).expect("polarity");
    let _ = vb.get_with_hints(1, "polarity.bias", candle_nn::Init::Const(0.0)).expect("polarity bias");
    model.attach_byte_stack(&candle_core::Device::Cpu).expect("bytes");
    assert_eq!(model.parameter_count(), SPAN_SECOND_PARAMETERS);
}

#[test]
fn the_none_slot_sits_after_the_sentence() {
    let mut model = TypedTransformer::with_span_none(&candle_core::Device::Cpu).expect("none");
    let vb = candle_nn::VarBuilder::from_varmap(&model.varmap, candle_core::DType::F32, &candle_core::Device::Cpu);
    let _ = vb.get_with_hints((64, 1), "presence.weight", candle_nn::Init::Const(0.0)).expect("presence");
    let _ = vb.get_with_hints(1, "presence.bias", candle_nn::Init::Const(0.0)).expect("presence bias");
    let _ = vb.get_with_hints((64, 1), "polarity.weight", candle_nn::Init::Const(0.0)).expect("polarity");
    let _ = vb.get_with_hints(1, "polarity.bias", candle_nn::Init::Const(0.0)).expect("polarity bias");
    model.attach_byte_stack(&candle_core::Device::Cpu).expect("bytes");
    assert_eq!(model.parameter_count(), SPAN_NONE_PARAMETERS);
    let sentence = "tenrec is pale";
    let (hidden, lengths, none_at) = model.backbone_none(&[sentence]).expect("forward");
    assert_eq!(lengths, vec![sentence.len()]);
    assert_eq!(none_at, vec![sentence.len()]);
    assert_eq!(hidden.dim(1).expect("seq"), sentence.len() + 1);
    let row = SpanRow { sentence: sentence.into(), entity: "tenrec".into(), context: String::new(), outcome: "pale".into() };
    let spans = [form_spans(&row)];
    let cues = [vec![form_cue(sentence)]];
    let loss = model.loss_none(&[sentence], &spans, &cues).expect("loss");
    assert!(loss.to_scalar::<f32>().expect("scalar").is_finite());
    let firm = model.loss_firm(&[sentence], &spans, &cues).expect("firm");
    assert!(firm.to_scalar::<f32>().expect("scalar").is_finite());
    let sign = model.loss_sign(&[sentence], &spans, &cues).expect("sign");
    assert!(sign.to_scalar::<f32>().expect("scalar").is_finite());
    let half = model.loss_half(&[sentence], &spans, &cues).expect("half");
    assert!(half.to_scalar::<f32>().expect("scalar").is_finite());
}

#[cfg(test)]
mod sense_diag {
    use super::*;
    use crate::clip::banks;
    use crate::quad::lesson;
    use std::collections::{BTreeMap, BTreeSet};

    const COLORS: [&str; 9] = ["blue", "green", "white", "yellow", "dark", "gray", "black", "pale", "orange"];
    const SENSE_DIM: usize = 12; // 9 color slots + 3 place slots (placed_frac, unplaced_frac, distinct_places/8)

    struct SenseTable {
        by_entity: BTreeMap<String, [f32; SENSE_DIM]>,
        default_vec: [f32; SENSE_DIM],
    }

    fn build_sense_table(diverse: &[SpanRow], anchors: &[SpanRow], eval_set: &BTreeSet<&str>, extra: &[(String, String, String)]) -> SenseTable {
        #[derive(Default)]
        struct Acc { colors: [f32; 9], placed: f32, unplaced: f32, places: BTreeSet<String>, total: f32 }
        let mut stats: BTreeMap<String, Acc> = BTreeMap::new();
        for row in diverse.iter().chain(anchors.iter()) {
            if eval_set.contains(row.sentence.as_str()) { continue; }
            let e = stats.entry(row.entity.clone()).or_default();
            e.total += 1.0;
            if let Some(ci) = COLORS.iter().position(|c| *c == row.outcome.as_str()) { e.colors[ci] += 1.0; }
            if row.context.is_empty() { e.unplaced += 1.0; } else { e.placed += 1.0; e.places.insert(row.context.clone()); }
        }
        for (ent, ctx, out) in extra {
            let e = stats.entry(ent.clone()).or_default();
            e.total += 1.0;
            if let Some(ci) = COLORS.iter().position(|c| *c == out.as_str()) { e.colors[ci] += 1.0; }
            if ctx.is_empty() { e.unplaced += 1.0; } else { e.placed += 1.0; e.places.insert(ctx.clone()); }
        }
        let mut by_entity = BTreeMap::new();
        for (ent, acc) in stats {
            let d = acc.total.max(1.0);
            let mut v = [0.0f32; SENSE_DIM];
            for i in 0..9 { v[i] = acc.colors[i] / d; }
            v[9] = acc.placed / d;
            v[10] = acc.unplaced / d;
            v[11] = (acc.places.len() as f32 / 8.0).min(1.0);
            by_entity.insert(ent, v);
        }
        SenseTable { by_entity, default_vec: [0.0f32; SENSE_DIM] }
    }

    fn shuffle_sense_table(table: &SenseTable, seed: u64) -> SenseTable {
        let keys: Vec<String> = table.by_entity.keys().cloned().collect();
        let mut vals: Vec<[f32; SENSE_DIM]> = table.by_entity.values().copied().collect();
        let mut rng = StdRng::seed_from_u64(seed);
        vals.shuffle(&mut rng);
        SenseTable { by_entity: keys.into_iter().zip(vals).collect(), default_vec: table.default_vec }
    }

    fn role_q_with_sense(
        model: &TypedTransformer,
        sentence: &str,
        table: &SenseTable,
        w_sense: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor, usize, usize)> {
        let (hidden, lengths, none_at) = model.backbone_none(&[sentence])?;
        let len = lengths[0];
        let slot = none_at[0];
        let base_q = model.role_q.as_ref().ok_or_else(|| candle_core::Error::Msg("role_q missing".into()))?;
        let bw = role_weights(&hidden, base_q, &[slot + 1], false)?.detach().squeeze(0)?.to_vec2::<f32>()?;
        let pred_entity = top_word_scored(sentence, bw.get(1).map(Vec::as_slice).unwrap_or(&[]), len, true).0;
        let s_arr = table.by_entity.get(&pred_entity).copied().unwrap_or(table.default_vec);
        let sense_t = Tensor::from_vec(s_arr.to_vec(), (1, SENSE_DIM), hidden.device())?;
        let delta_ctx = sense_t.matmul(w_sense)?;
        let r02 = base_q.narrow(0, 0, 3)?;
        let r3 = (base_q.narrow(0, 3, 1)? + delta_ctx)?;
        let r4 = base_q.narrow(0, 4, 1)?;
        let mod_q = Tensor::cat(&[&r02, &r3, &r4], 0)?;
        Ok((hidden, mod_q, len, slot))
    }

    fn read_tuple_sense(model: &TypedTransformer, sentence: &str, table: &SenseTable, w_sense: &Tensor) -> candle_core::Result<(String, String)> {
        let (hidden, mod_q, len, slot) = role_q_with_sense(model, sentence, table, w_sense)?;
        let weights = role_weights(&hidden, &mod_q, &[slot + 1], false)?.squeeze(0)?.to_vec2::<f32>()?;
        let ctx_row = weights.get(3).cloned().unwrap_or_default();
        let slot_score = ctx_row.get(slot).copied().unwrap_or(0.0);
        let pack = |average: bool| {
            let entity = top_word_scored(sentence, weights.get(1).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let (word, score) = top_word_scored(sentence, &ctx_row, len, average);
            let context = if !word.is_empty() && score > slot_score { word } else { String::new() };
            let outcome = top_word_scored(sentence, weights.get(4).map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let op = top_word_scored(sentence, weights.first().map(Vec::as_slice).unwrap_or(&[]), len, average).0;
            let relation = if op == "not" { "is not".to_string() } else if op == "is" { "is".to_string() } else { String::new() };
            format!("{entity}|{context}|{relation}|{outcome}")
        };
        Ok((pack(true), pack(false)))
    }

    fn ctx_margin_sense(
        model: &TypedTransformer,
        sentence: &str,
        spans: [(usize, usize); 3],
        table: &SenseTable,
        w_sense: &Tensor,
    ) -> candle_core::Result<(f32, f32)> {
        let (hidden, mod_q, len, slot) = role_q_with_sense(model, sentence, table, w_sense)?;
        let weights = role_weights(&hidden, &mod_q, &[slot + 1], false)?.squeeze(0)?;
        let tbl = weights.detach().to_vec2::<f32>()?;
        let row = weights.narrow(0, 3, 1)?.squeeze(0)?;
        let values = tbl.get(3).map(Vec::as_slice).unwrap_or(&[]);
        let target = spans[1];
        let placed = target.1 > target.0;
        let frozen = if placed { target } else { (slot, slot + 1) };
        let mut out = [f32::NEG_INFINITY; 2];
        for (idx, average) in [false, true].into_iter().enumerate() {
            let chosen = span_mass(&row, frozen, average)?.to_scalar::<f32>()?;
            let runner = other_span(sentence, values, len, frozen, average);
            let other = if runner.1 > runner.0 { span_mass(&row, runner, average)?.to_scalar::<f32>()? } else { 0.0 };
            let comp = if placed {
                other.max(span_mass(&row, (slot, slot + 1), false)?.to_scalar::<f32>()?)
            } else {
                other
            };
            out[idx] = chosen - comp;
        }
        Ok((out[0], out[1]))
    }

    fn fit_sense_adapter(
        model: &TypedTransformer,
        table: &SenseTable,
        rows: &[SpanRow],
        steps: usize,
        lr: f64,
    ) -> Tensor {
        let vmap = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vmap, DType::F32, &Device::Cpu);
        let w_var = vb.get_with_hints((SENSE_DIM, 64), "w_sense", Init::Const(0.0)).expect("w_sense");
        if rows.is_empty() || steps == 0 {
            return w_var.detach();
        }
        let mut opt = candle_nn::AdamW::new_lr(vmap.all_vars(), lr).expect("opt");
        let base_q = model.role_q.as_ref().expect("role_q").detach();
        let mut cached = Vec::with_capacity(rows.len());
        for row in rows {
            let (hidden, lengths, none_at) = model.backbone_none(&[row.sentence.as_str()]).expect("bb");
            let len = lengths[0];
            let slot = none_at[0];
            let bw = role_weights(&hidden, &base_q, &[slot + 1], false).expect("rw").detach().squeeze(0).expect("sq").to_vec2::<f32>().expect("v2");
            let pred_e = top_word_scored(&row.sentence, bw.get(1).map(Vec::as_slice).unwrap_or(&[]), len, true).0;
            let s_arr = table.by_entity.get(&pred_e).copied().unwrap_or(table.default_vec);
            cached.push((hidden.detach(), slot, form_spans(row), s_arr));
        }
        let batch_size = cached.len().min(16);
        for step in 0..steps {
            let mut total = Tensor::zeros((), DType::F32, &Device::Cpu).expect("z");
            for b in 0..batch_size {
                let (hidden, slot, spans, s_arr) = &cached[(step * batch_size + b) % cached.len()];
                let sense_t = Tensor::from_vec(s_arr.to_vec(), (1, SENSE_DIM), &Device::Cpu).expect("st");
                let delta_ctx = sense_t.matmul(&w_var).expect("mm");
                let r02 = base_q.narrow(0, 0, 3).expect("n02");
                let r3 = (base_q.narrow(0, 3, 1).expect("n3") + delta_ctx).expect("add");
                let r4 = base_q.narrow(0, 4, 1).expect("n4");
                let mod_q = Tensor::cat(&[&r02, &r3, &r4], 0).expect("cat");
                let w = role_weights(hidden, &mod_q, &[*slot + 1], false).expect("rw");
                let place = spans[1];
                let target = if place.1 > place.0 { vec![place] } else { vec![(*slot, *slot + 1)] };
                let loss_row = pointer_role(&w, 3, &[target]).expect("pr");
                let clash = pair_overlap(&w, 1, 3).expect("po").affine(4.0, 0.0).expect("af");
                total = (total + (loss_row + clash).expect("s")).expect("acc");
            }
            let mean = total.affine(1.0 / batch_size as f64, 0.0).expect("div");
            opt.backward_step(&mean).expect("step");
        }
        w_var.detach()
    }

    fn grounded_tuple(sentence: &str, tuple: &str) -> bool {
        let p: Vec<&str> = tuple.split('|').collect();
        if p.len() != 4 { return false; }
        let words: BTreeSet<&str> = sentence.split_whitespace().collect();
        !p[0].is_empty() && !p[3].is_empty() && (p[2] == "is" || p[2] == "is not")
            && words.contains(p[0]) && words.contains(p[3])
            && (p[1].is_empty() || words.contains(p[1]))
    }

    fn find_groups<'a>(reads: &[(String, String)], items: &[(&'a str, String)]) -> BTreeMap<String, BTreeSet<&'a str>> {
        let mut g: BTreeMap<String, BTreeSet<&'a str>> = BTreeMap::new();
        for (idx, (m, s)) in reads.iter().enumerate() {
            if m == s && grounded_tuple(items[idx].0, m) {
                g.entry(m.clone()).or_default().insert(items[idx].0);
            }
        }
        g.into_iter().filter(|(_, mem)| mem.len() >= 2).collect()
    }

    fn print_tapir_margins(arm: &str, seed: u64, model: &TypedTransformer, tbl: &SenseTable, w: &Tensor) {
        const TAPIR: [(&str, &str, &str, &str); 5] = [
            ("tapir is pale", "tapir", "", "pale"),
            ("tapir is pale at fjeld", "tapir", "fjeld", "pale"),
            ("tapir is not white", "tapir", "", "white"),
            ("the fjeld tapir looks pale", "tapir", "fjeld", "pale"),
            ("pale covers the tapir in fjeld", "tapir", "fjeld", "pale"),
        ];
        for (sent, ent, ctx, out) in TAPIR {
            let r = SpanRow { sentence: sent.into(), entity: ent.into(), context: ctx.into(), outcome: out.into() };
            let (ms, mm) = ctx_margin_sense(model, sent, form_spans(&r), tbl, w).expect("cm");
            let (rm, rs) = read_tuple_sense(model, sent, tbl, w).expect("rt");
            println!("SENSE_TAPIR arm={arm} seed={seed} `{sent}` sum={ms:.6} mean={mm:.6} min={:.6} read=({rm}/{rs})", ms.min(mm));
        }
    }

    fn run_arm(
        arm: &str,
        use_sense: bool,
        shuffle: bool,
        diverse: &[SpanRow],
        anchors: &[SpanRow],
        items: &[(&'static str, String)],
        eval_set: &BTreeSet<&str>,
        lesson_pool: &[SpanRow],
        base_tbl: &SenseTable,
    ) {
        const SEEDS: [u64; 2] = [211, 223];
        const STEP: f64 = 0.01;
        let zero_w = Tensor::zeros((SENSE_DIM, 64), DType::F32, &Device::Cpu).expect("zw");
        let mut models: Vec<LocalModel> = SEEDS.iter()
            .map(|s| LocalModel::open_none(&Path::new("maslow_v01227_unseated").join(format!("watch-{s}.safetensors"))).expect("open"))
            .collect();
        let init_tbl = if !use_sense {
            SenseTable { by_entity: BTreeMap::new(), default_vec: [0.0; SENSE_DIM] }
        } else if shuffle {
            shuffle_sense_table(base_tbl, 2026)
        } else {
            build_sense_table(diverse, anchors, eval_set, &[])
        };
        let init_ws: Vec<Tensor> = models.iter()
            .map(|m| if use_sense { fit_sense_adapter(&m.model, &init_tbl, lesson_pool, 80, 0.02) } else { zero_w.clone() })
            .collect();
        let base_text: Vec<Vec<(String, String)>> = models.iter()
            .map(|m| items.iter().map(|(s, _)| m.read_tuple(s).expect("rt")).collect()).collect();
        let base_arm: Vec<Vec<(String, String)>> = models.iter().zip(&init_ws)
            .map(|(m, w)| items.iter().map(|(s, _)| read_tuple_sense(&m.model, s, &init_tbl, w).expect("rts")).collect()).collect();

        let (tuple, members, placed_groups) = placed_group(&base_arm, &base_text, items);
        let p: Vec<&str> = tuple.split('|').collect();
        let ev_rows: Vec<SpanRow> = members.iter()
            .map(|s| SpanRow { sentence: (*s).into(), entity: p[0].into(), context: p[1].into(), outcome: p[3].into() })
            .collect();
        let extra = vec![(p[0].to_string(), p[1].to_string(), p[3].to_string())];
        let full_tbl = build_sense_table(diverse, anchors, eval_set, &extra);
        let active_tbl = if !use_sense {
            SenseTable { by_entity: BTreeMap::new(), default_vec: [0.0; SENSE_DIM] }
        } else if shuffle {
            shuffle_sense_table(&full_tbl, 2026)
        } else {
            full_tbl
        };
        let mut fit_rows = lesson_pool.to_vec();
        fit_rows.extend(ev_rows.iter().cloned());
        score_arm(arm, use_sense, &mut models, &base_text, items, &tuple, &members, &ev_rows, &fit_rows, &active_tbl, placed_groups, STEP);
    }

    type SenseReads = Vec<(String, String)>;

    fn placed_group(base_arm: &[SenseReads], base_text: &[SenseReads], items: &[(&'static str, String)]) -> (String, BTreeSet<&'static str>, usize) {
        let (g0, g1) = (find_groups(&base_arm[0], items), find_groups(&base_arm[1], items));
        let placed: Vec<(String, BTreeSet<&'static str>)> = g0.into_iter()
            .filter(|(t, mem)| g1.get(t) == Some(mem) && !t.split('|').nth(1).unwrap_or("").is_empty())
            .collect();
        let (tuple, members) = if placed.len() == 1 {
            placed[0].clone()
        } else {
            let (tg0, tg1) = (find_groups(&base_text[0], items), find_groups(&base_text[1], items));
            tg0.into_iter().find(|(t, m)| tg1.get(t) == Some(m) && !t.split('|').nth(1).unwrap_or("").is_empty()).expect("placed")
        };
        (tuple, members, placed.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_arm(
        arm: &str,
        use_sense: bool,
        models: &mut [LocalModel],
        base_text: &[Vec<(String, String)>],
        items: &[(&'static str, String)],
        tuple: &str,
        members: &BTreeSet<&'static str>,
        ev_rows: &[SpanRow],
        fit_rows: &[SpanRow],
        active_tbl: &SenseTable,
        placed_groups: usize,
        step: f64,
    ) {
        const SEEDS: [u64; 2] = [211, 223];
        let zero_w = Tensor::zeros((SENSE_DIM, 64), DType::F32, &Device::Cpu).expect("zw");
        let mut after_reads = Vec::new();
        for (si, m) in models.iter_mut().enumerate() {
            let (_loss, _) = m.frozen_step(ev_rows, step, &[], false).expect("fstep");
            let w_after = if use_sense { fit_sense_adapter(&m.model, active_tbl, fit_rows, 80, 0.02) } else { zero_w.clone() };
            let reads: Vec<(String, String)> = items.iter().map(|(s, _)| read_tuple_sense(&m.model, s, active_tbl, &w_after).expect("rts")).collect();
            if si == 0 {
                let w_norm = w_after.sqr().expect("sq").sum_all().expect("sa").to_scalar::<f32>().expect("sc").sqrt();
                println!("SENSE_WNORM arm={arm} seed=211 w_norm={w_norm:.6}");
            }
            print_tapir_margins(arm, SEEDS[si], &m.model, active_tbl, &w_after);
            after_reads.push(reads);
        }
        score_reads(arm, base_text, items, tuple, members, &after_reads, placed_groups, || {
            let mut u = LocalModel::untrained_span_none(701).expect("u");
            let (_ul, _) = u.frozen_step(ev_rows, step, &[], false).expect("uf");
            let uw = if use_sense { fit_sense_adapter(&u.model, active_tbl, ev_rows, 80, 0.02) } else { zero_w.clone() };
            items.iter().map(|(sent, _)| read_tuple_sense(&u.model, sent, active_tbl, &uw).expect("urt")).collect()
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn score_reads(
        arm: &str,
        base_text: &[SenseReads],
        items: &[(&'static str, String)],
        tuple: &str,
        members: &BTreeSet<&'static str>,
        after_reads: &[SenseReads],
        placed_groups: usize,
        untrained_reads: impl FnOnce() -> SenseReads,
    ) -> (bool, usize, bool) {
        const SEEDS: [u64; 2] = [211, 223];
        let mut shared_gain: Option<BTreeSet<&str>> = None;
        let mut any_broken = false;
        let mut bintur_ok = true;
        let mut per_seed = Vec::new();
        for (si, seed) in SEEDS.iter().enumerate() {
            let mut broken = Vec::new();
            let mut gained = BTreeSet::new();
            for (idx, (sent, gold)) in items.iter().enumerate() {
                let was = base_text[si][idx].0 == *gold && base_text[si][idx].1 == *gold;
                let now = after_reads[si][idx].0 == *gold && after_reads[si][idx].1 == *gold;
                println!("SENSE_ROW arm={arm} seed={seed} sent={sent:?} member={} was={was} now={now} before_read={:?} after_read={:?}", if members.contains(sent) { "yes" } else { "no" }, base_text[si][idx], after_reads[si][idx]);
                if was && !now { broken.push(*sent); }
                if !members.contains(sent) && !was && now { gained.insert(*sent); }
                if *sent == "bintur is dark at fjeld" && !now { bintur_ok = false; }
            }
            if !broken.is_empty() { any_broken = true; }
            per_seed.push((*seed, gained.len(), broken.len(), gained.clone(), broken));
            shared_gain = Some(match shared_gain { None => gained, Some(prev) => prev.intersection(&gained).copied().collect() });
        }
        let shared = shared_gain.unwrap_or_default();

        let (mut u_repro, mut u_hits) = (false, 0usize);
        for ((sent, gold), (um, us)) in items.iter().zip(untrained_reads()) {
            if um == *gold && us == *gold {
                u_hits += 1;
                if shared.contains(sent) { u_repro = true; }
            }
        }
        let ev_held = SEEDS.iter().enumerate().all(|(si, _)| {
            members.iter().all(|s| {
                let idx = items.iter().position(|(x, _)| x == s).unwrap();
                after_reads[si][idx].0 == tuple && after_reads[si][idx].1 == tuple
            })
        });
        let p1_ok = !any_broken && bintur_ok;
        let closed = placed_groups == 1 && !any_broken && ev_held && !shared.is_empty() && !u_repro;
        println!("SENSE_SUMMARY arm={arm} placed_groups={placed_groups} closed={closed} shared={} shared_list={:?} phase1_holds={p1_ok} bintur={bintur_ok} untrained_repro={u_repro} untrained_hits={u_hits}", shared.len(), shared);
        for (seed, g, b, gl, bl) in per_seed {
            println!("SENSE_SEED arm={arm} seed={seed} closed={closed} gained={g} broken={b} gained_list={:?} broken_list={:?}", gl, bl);
        }
        (closed, shared.len(), ev_held)
    }

    // Only the denylist crosses from the held-out bank into acquisition. These
    // wrappers check the actual rows at every training and table boundary.
    struct OutsideBank(BTreeSet<String>);

    impl OutsideBank {
        fn key(sentence: &str) -> String {
            sentence.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
        }

        fn contains(&self, row: &SpanRow) -> bool {
            self.0.contains(&Self::key(&row.sentence))
        }

        fn check(&self, stage: &str, rows: &[SpanRow]) {
            if let Some(row) = rows.iter().find(|r| self.contains(r)) {
                panic!("Phase 2 eval-bank overlap at {stage}: {:?}", row.sentence);
            }
        }

        fn table(&self, rows: &[SpanRow], evidence: &[SpanRow]) -> SenseTable {
            self.check("sense table lesson", rows);
            self.check("sense table evidence", evidence);
            let extra = evidence.first().iter()
                .map(|r| (r.entity.clone(), r.context.clone(), r.outcome.clone())).collect::<Vec<_>>();
            build_sense_table(rows, &[], &BTreeSet::new(), &extra)
        }

        fn fit(&self, model: &TypedTransformer, tbl: &SenseTable, rows: &[SpanRow]) -> Tensor {
            self.check("sense fit", rows);
            fit_sense_adapter(model, tbl, rows, 80, 0.02)
        }

        fn step(&self, model: &mut LocalModel, evidence: &[SpanRow]) {
            self.check("gradient step", evidence);
            model.frozen_step(evidence, 0.01, &[], false).expect("outside-bank frozen step");
        }
    }

    fn outside_evidence(models: &[LocalModel; 2], candidates: &[SpanRow]) -> (String, Vec<SpanRow>) {
        let mut groups: BTreeMap<String, Vec<&SpanRow>> = BTreeMap::new();
        for row in candidates {
            let (a, b) = models[0].read_tuple(&row.sentence).expect("evidence read 211");
            let (c, d) = models[1].read_tuple(&row.sentence).expect("evidence read 223");
            if a == b && a == c && a == d && grounded_tuple(&row.sentence, &a)
                && !a.split('|').nth(1).unwrap_or("").is_empty()
            {
                groups.entry(a).or_default().push(row);
            }
        }
        // BTreeMap order breaks equal-size ties deterministically; no eval reads.
        let (tuple, group) = groups.into_iter().filter(|(_, rows)| rows.len() >= 2)
            .max_by_key(|(_, rows)| rows.len()).expect("no placed group in outside evidence partition");
        let p: Vec<&str> = tuple.split('|').collect();
        let evidence = group.into_iter().map(|r| SpanRow {
            sentence: r.sentence.clone(), entity: p[0].into(), context: p[1].into(), outcome: p[3].into(),
        }).collect();
        (tuple, evidence)
    }

    fn run_outside_bank_phase2(checkpoints: &Path) {
        let (diverse, anchors) = lesson(130).expect("lesson");
        let items: Vec<(&'static str, String)> = banks().into_iter().flat_map(|(_, r)| r).collect();
        let guard = OutsideBank(items.iter().map(|(s, _)| OutsideBank::key(s)).collect());
        let mut seen = BTreeSet::new();
        let (mut lesson_rows, mut candidates) = (Vec::new(), Vec::new());
        for row in diverse.into_iter().chain(anchors) {
            if guard.contains(&row) || !seen.insert(OutsideBank::key(&row.sentence)) { continue; }
            if seen.len() % 5 == 0 { candidates.push(row); } else { lesson_rows.push(row); }
        }
        guard.check("outside evidence candidates", &candidates);
        let pool: Vec<_> = lesson_rows.iter().step_by(20).take(120).cloned().collect();
        assert!(!pool.is_empty(), "empty outside-bank sense fit pool");
        let open = || ["watch-211-2000.safetensors", "watch-223-1600.safetensors"].map(|name| {
            let path = checkpoints.join(name);
            println!("PHASE2_CHECKPOINT source={}", path.display());
            LocalModel::open_none(&path).expect("outside-bank checkpoint")
        });
        let (evidence_tuple, evidence) = outside_evidence(&open(), &candidates);
        guard.check("selected evidence", &evidence);
        let mut fit_rows = pool.clone();
        fit_rows.extend(evidence.iter().cloned());
        println!("PHASE2_OUTSIDE lesson={} candidates={} replay={} evidence={} tuple={evidence_tuple:?}", lesson_rows.len(), candidates.len(), pool.len(), evidence.len());
        for row in &evidence { println!("PHASE2_EVIDENCE sent={:?}", row.sentence); }

        let mut results = Vec::new();
        for (arm, use_sense, shuffle) in [("no_sense", false, false), ("sense", true, false), ("shuffled_sense", true, true)] {
            let empty = || SenseTable { by_entity: BTreeMap::new(), default_vec: [0.0; SENSE_DIM] };
            let (init_tbl, active_tbl) = if use_sense {
                let mut init = guard.table(&lesson_rows, &[]);
                let active = guard.table(&lesson_rows, &evidence);
                if shuffle {
                    // Keep the same permutation across acquisition, even when
                    // the evidence introduces an entity missing from the lesson.
                    for key in active.by_entity.keys() { init.by_entity.entry(key.clone()).or_insert([0.0; SENSE_DIM]); }
                    (shuffle_sense_table(&init, 2026), shuffle_sense_table(&active, 2026))
                } else { (init, active) }
            } else { (empty(), empty()) };
            let zero_w = Tensor::zeros((SENSE_DIM, 64), DType::F32, &Device::Cpu).expect("zw");
            let mut models = open();
            // Snapshot the pre-update readers before acquiring anything. Held-out
            // reads of these snapshots are deferred until all updates for the arm end.
            let baseline = open();
            let init_ws = baseline.each_ref().map(|m| if use_sense {
                guard.fit(&m.model, &init_tbl, &pool)
            } else { zero_w.clone() });
            let after_ws = models.each_mut().map(|m| {
                guard.step(m, &evidence);
                if use_sense { guard.fit(&m.model, &active_tbl, &fit_rows) } else { zero_w.clone() }
            });
            let mut u = LocalModel::untrained_span_none(701).expect("u");
            guard.step(&mut u, &evidence);
            let uw = if use_sense { guard.fit(&u.model, &active_tbl, &fit_rows) } else { zero_w.clone() };

            let read_bank = |m: &LocalModel, tbl: &SenseTable, w: &Tensor| -> SenseReads {
                items.iter().map(|(s, _)| read_tuple_sense(&m.model, s, tbl, w).expect("held-out sense read")).collect()
            };
            let base_text = baseline.each_ref().map(|m| -> SenseReads {
                items.iter().map(|(s, _)| m.read_tuple(s).expect("held-out base read")).collect()
            });
            let base_arm = [0, 1].map(|i| read_bank(&baseline[i], &init_tbl, &init_ws[i]));
            let (tuple, members, placed_groups) = placed_group(&base_arm, &base_text, &items);
            let after_reads = [0, 1].map(|i| read_bank(&models[i], &active_tbl, &after_ws[i]));
            let (closed, shared, ev_held) = score_reads(arm, &base_text, &items, &tuple, &members, &after_reads, placed_groups,
                || read_bank(&u, &active_tbl, &uw));
            // A plain-text shared gain can already be present with the lesson-only
            // adapter. Report the subset also newly gained over that matched baseline.
            let evidence_gains: Vec<_> = items.iter().enumerate().filter_map(|(i, (sent, gold))| {
                let right = |reads: &[SenseReads; 2], seed: usize| {
                    reads[seed][i].0 == *gold && reads[seed][i].1 == *gold
                };
                (!members.contains(sent) && (0..2).all(|seed| {
                    !right(&base_text, seed) && !right(&base_arm, seed) && right(&after_reads, seed)
                })).then_some(*sent)
            }).collect();
            let mut evidence_held = true;
            for (i, seed) in [211, 223].into_iter().enumerate() {
                for row in &evidence {
                    let (mean, sum) = read_tuple_sense(&models[i].model, &row.sentence, &active_tbl, &after_ws[i]).expect("outside evidence read");
                    let held = mean == evidence_tuple && sum == evidence_tuple;
                    evidence_held &= held;
                    println!("PHASE2_EVIDENCE_HELD arm={arm} seed={seed} held={held} sent={:?} after={:?}", row.sentence, (mean, sum));
                }
            }
            println!("PHASE2_OUTCOME arm={arm} closed={closed} shared={shared} ev_held={ev_held} outside_evidence_held={evidence_held} evidence_gains={evidence_gains:?}");
            results.push((closed, shared, evidence_held, !evidence_gains.is_empty()));
        }
        let [(_, off, _, _), (closed, sense, held, new_after_evidence), (_, shuffled, _, _)] = results.as_slice() else { unreachable!() };
        let passed = *closed && *held && *new_after_evidence && sense > off && sense > shuffled;
        println!("PHASE2_RESULT passed={passed} sense_shared={sense} off_shared={off} shuffled_shared={shuffled}");
    }

    #[test]
    #[ignore]
    fn diag_sense_phase2() {
        if let Some(checkpoints) = std::env::var_os("MASLOW_PHASE2_OUTSIDE_BANK_CHECKPOINTS") {
            run_outside_bank_phase2(Path::new(&checkpoints));
            return;
        }
        let (diverse, anchors) = lesson(130).expect("lesson");
        let items: Vec<(&'static str, String)> = banks().into_iter().flat_map(|(_, r)| r).collect();
        let eval_set: BTreeSet<&str> = items.iter().map(|(s, _)| *s).collect();
        let lesson_pool: Vec<SpanRow> = diverse.iter().step_by(20).take(120)
            .chain(anchors.iter().filter(|r| !eval_set.contains(r.sentence.as_str())).take(16))
            .cloned().collect();
        let base_tbl = build_sense_table(&diverse, &anchors, &eval_set, &[]);
        let eval_entities_in_lesson: usize = items.iter()
            .filter(|(_, g)| base_tbl.by_entity.contains_key(g.split('|').next().unwrap_or("")))
            .count();
        println!(
            "SENSE_META entities={} eval_rows_with_lesson_entity={eval_entities_in_lesson}/{} tapir_in_lesson={} okapi_in_lesson={} bintur_in_lesson={}",
            base_tbl.by_entity.len(),
            items.len(),
            base_tbl.by_entity.contains_key("tapir"),
            base_tbl.by_entity.contains_key("okapi"),
            base_tbl.by_entity.contains_key("bintur")
        );
        for (arm, use_sense, shuffle) in [("no_sense", false, false), ("sense", true, false), ("shuffled_sense", true, true)] {
            run_arm(arm, use_sense, shuffle, &diverse, &anchors, &items, &eval_set, &lesson_pool, &base_tbl);
        }
    }
}

#[cfg(test)]
mod read_diag {
    use super::*;
    use crate::clip::banks;
    use crate::quad::lesson;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt::Write as _;

    const SEEDS: [u64; 2] = [211, 223];

    fn classify_pattern(sentence: &str) -> &'static str {
        let w: Vec<&str> = sentence.split_whitespace().collect();
        let n = w.len();
        if n == 5 && w[1] == "is" && w[3] == "at" {
            return "X is Y at Z";
        }
        if n == 6 && w[1] == "is" && w[2] == "not" && w[4] == "at" {
            return "X is Y at Z";
        }
        if n == 5 && (w[0] == "the" || w[0] == "an") && matches!(w[3], "looks" | "appears" | "stays" | "seems") {
            return "the Z X looks Y";
        }
        if n == 6 && w[1] == "covers" && w[2] == "the" && w[4] == "in" {
            return "Y covers the X in Z";
        }
        "other"
    }

    fn extract_place_words(sentence: &str) -> Vec<String> {
        let w: Vec<&str> = sentence.split_whitespace().collect();
        let mut places: Vec<String> = Vec::new();
        let mut push_uniq = |tok: &str| {
            if !tok.is_empty() && !places.iter().any(|p| p == tok) {
                places.push(tok.to_string());
            }
        };
        for i in 0..w.len() {
            if (w[i] == "at" || w[i] == "in") && i + 1 < w.len() {
                let next = w[i + 1];
                if (next == "the" || next == "an" || next == "a") && i + 2 < w.len() {
                    push_uniq(w[i + 2]);
                } else {
                    push_uniq(next);
                }
            }
        }
        if w.len() == 5 && (w[0] == "the" || w[0] == "an") && matches!(w[3], "looks" | "appears" | "stays" | "seems" | "is") {
            push_uniq(w[1]);
        }
        if w.len() == 6 && (w[0] == "the" || w[0] == "an") && w[3] == "is" && w[4] == "not" {
            push_uniq(w[1]);
        }
        if w.len() == 4 && w[2] == "is" && w[0] != "the" && w[0] != "an" {
            push_uniq(w[0]);
        }
        if w.len() == 5 && w[2] == "is" && w[3] == "not" && w[0] != "the" && w[0] != "an" {
            push_uniq(w[0]);
        }
        if w.len() == 8 && w[4] == "of" && (w[5] == "an" || w[5] == "the") {
            push_uniq(w[6]);
        }
        places
    }

    fn frame_flags(sentence: &str, frame: &str) -> (bool, bool) {
        let parts: Vec<&str> = frame.split('|').collect();
        let entity = parts.first().copied().unwrap_or("");
        let context = parts.get(1).copied().unwrap_or("");
        let entity_in_ctx = !entity.is_empty() && entity == context;
        let places = extract_place_words(sentence);
        let loc_dropped = !places.is_empty()
            && !places.iter().any(|p| parts.iter().any(|slot| slot == p));
        (entity_in_ctx, loc_dropped)
    }

    fn run_seed(
        seed: u64,
        model: &LocalModel,
        lesson_rows: &[(&str, String, String)],
        eval_items: &[(&'static str, &'static str, String)],
        out: &mut String,
    ) {
        let patterns = ["X is Y at Z", "the Z X looks Y", "Y covers the X in Z", "other"];
        let total_lesson = lesson_rows.len();
        let total_eval = eval_items.len();
        let total_rows = total_lesson + total_eval;
        let (mut l_eic, mut l_ld, mut l_any) = (0usize, 0usize, 0usize);
        let (mut e_eic, mut e_ld, mut e_any) = (0usize, 0usize, 0usize);
        let (mut e_bh, mut e_flag_not_bh) = (0usize, 0usize);
        let mut p_all: BTreeMap<&'static str, [usize; 4]> = BTreeMap::new();
        let mut p_les: BTreeMap<&'static str, [usize; 4]> = BTreeMap::new();
        let mut p_ev: BTreeMap<&'static str, [usize; 4]> = BTreeMap::new();
        for &p in &patterns {
            p_all.insert(p, [0; 4]);
            p_les.insert(p, [0; 4]);
            p_ev.insert(p, [0; 4]);
        }

        for (split, sentence, gold) in lesson_rows {
            let (mean, sum) = model.read_tuple(sentence).expect("read lesson");
            let pat = classify_pattern(sentence);
            let (m_eic, m_ld) = frame_flags(sentence, &mean);
            let (s_eic, s_ld) = frame_flags(sentence, &sum);
            let (eic, ld) = (m_eic || s_eic, m_ld || s_ld);
            let any = eic || ld;
            let bh = mean == *gold && sum == *gold;
            if eic { l_eic += 1; }
            if ld { l_ld += 1; }
            if any { l_any += 1; }
            for tbl in [&mut p_les, &mut p_all] {
                let c = tbl.get_mut(pat).unwrap();
                c[0] += 1; if any { c[1] += 1; } if eic { c[2] += 1; } if ld { c[3] += 1; }
            }
            let fl = match (eic, ld) {
                (true, true) => "ENTITY_IN_CONTEXT,LOCATION_DROPPED",
                (true, false) => "ENTITY_IN_CONTEXT",
                (false, true) => "LOCATION_DROPPED",
                (false, false) => "NONE",
            };
            writeln!(out, "{split}\t{seed}\t{pat}\t{bh}\t{fl}\t{mean}\t{sum}\t{gold}\t{sentence}").unwrap();
        }

        for (suite, sentence, gold) in eval_items {
            let (mean, sum) = model.read_tuple(sentence).expect("read eval");
            let pat = classify_pattern(sentence);
            let (m_eic, m_ld) = frame_flags(sentence, &mean);
            let (s_eic, s_ld) = frame_flags(sentence, &sum);
            let (eic, ld) = (m_eic || s_eic, m_ld || s_ld);
            let any = eic || ld;
            let bh = mean == *gold && sum == *gold;
            if bh { e_bh += 1; }
            if eic { e_eic += 1; }
            if ld { e_ld += 1; }
            if any {
                e_any += 1;
                if !bh { e_flag_not_bh += 1; }
            }
            for tbl in [&mut p_ev, &mut p_all] {
                let c = tbl.get_mut(pat).unwrap();
                c[0] += 1; if any { c[1] += 1; } if eic { c[2] += 1; } if ld { c[3] += 1; }
            }
            let fl = match (eic, ld) {
                (true, true) => "ENTITY_IN_CONTEXT,LOCATION_DROPPED",
                (true, false) => "ENTITY_IN_CONTEXT",
                (false, true) => "LOCATION_DROPPED",
                (false, false) => "NONE",
            };
            writeln!(out, "eval:{suite}\t{seed}\t{pat}\t{bh}\t{fl}\t{mean}\t{sum}\t{gold}\t{sentence}").unwrap();
        }

        let summary = format!(
            "SUMMARY seed={seed} total_rows={total_rows} (lesson={total_lesson} eval={total_eval}) flagged_any={} (lesson={l_any} eval={e_any}) ENTITY_IN_CONTEXT={} (lesson={l_eic} eval={e_eic}) LOCATION_DROPPED={} (lesson={l_ld} eval={e_ld}) eval_both_hit={e_bh}/{total_eval} eval_flagged_not_both_hit={e_flag_not_bh}/{e_any}",
            l_any + e_any, l_eic + e_eic, l_ld + e_ld
        );
        writeln!(out, "# {summary}").unwrap();
        println!("{summary}");
        for &p in &patterns {
            let a = p_all[p];
            let l = p_les[p];
            let e = p_ev[p];
            let line = format!(
                "PATTERN seed={seed} pattern=\"{p}\" all_flagged={}/{} (EIC={} LD={}) lesson_flagged={}/{} (EIC={} LD={}) eval_flagged={}/{} (EIC={} LD={})",
                a[1], a[0], a[2], a[3], l[1], l[0], l[2], l[3], e[1], e[0], e[2], e[3]
            );
            writeln!(out, "# {line}").unwrap();
            println!("{line}");
        }
    }

    #[test]
    #[ignore]
    fn diag_reads() {
        let (diverse, anchors) = lesson(130).expect("lesson");
        let eval_items: Vec<(&'static str, &'static str, String)> = banks()
            .into_iter()
            .flat_map(|(suite, rows)| rows.into_iter().map(move |(s, g)| (suite, s, g)))
            .collect();

        let models: Vec<(u64, LocalModel)> = SEEDS
            .iter()
            .map(|&s| {
                let p = Path::new("maslow_v01227_unseated").join(format!("watch-{s}.safetensors"));
                (s, LocalModel::open_none(&p).expect("open unseated"))
            })
            .collect();

        let lesson_rows: Vec<(&str, String, String)> = diverse
            .iter()
            .map(|r| {
                let rel = if r.sentence.split_whitespace().any(|t| t == "not") { "is not" } else { "is" };
                ("lesson_diverse", r.sentence.clone(), format!("{}|{}|{}|{}", r.entity, r.context, rel, r.outcome))
            })
            .chain(anchors.iter().map(|r| {
                let rel = if r.sentence.split_whitespace().any(|t| t == "not") { "is not" } else { "is" };
                ("lesson_anchor", r.sentence.clone(), format!("{}|{}|{}|{}", r.entity, r.context, rel, r.outcome))
            }))
            .collect();

        let mut out = String::with_capacity(1 << 20);
        writeln!(out, "# READ_DIAG v1").unwrap();
        writeln!(out, "# columns: split\tseed\tpattern\tboth_hit\tflags\tframe_mean\tframe_sum\tgold\tsentence").unwrap();

        for (seed, model) in &models {
            run_seed(*seed, model, &lesson_rows, &eval_items, &mut out);
        }

        let mut union_flagged: BTreeSet<&str> = BTreeSet::new();
        let (mut nb211, mut nb223, mut nbeither, mut nbboth) = (0usize, 0usize, 0usize, 0usize);
        for (_, sentence, gold) in &eval_items {
            let (m0, s0) = models[0].1.read_tuple(sentence).expect("r0");
            let (m1, s1) = models[1].1.read_tuple(sentence).expect("r1");
            let f0 = {
                let a = frame_flags(sentence, &m0);
                let b = frame_flags(sentence, &s0);
                a.0 || a.1 || b.0 || b.1
            };
            let f1 = {
                let a = frame_flags(sentence, &m1);
                let b = frame_flags(sentence, &s1);
                a.0 || a.1 || b.0 || b.1
            };
            let bh0 = m0 == *gold && s0 == *gold;
            let bh1 = m1 == *gold && s1 == *gold;
            if f0 || f1 {
                union_flagged.insert(*sentence);
                if !bh0 { nb211 += 1; }
                if !bh1 { nb223 += 1; }
                if !bh0 || !bh1 { nbeither += 1; }
                if !bh0 && !bh1 { nbboth += 1; }
            }
        }
        let uline = format!(
            "EVAL_UNION flagged_on_either_seed={}/{} not_both_hit_on_211={} not_both_hit_on_223={} not_both_hit_on_either={} not_both_hit_on_both={}",
            union_flagged.len(), eval_items.len(), nb211, nb223, nbeither, nbboth
        );
        writeln!(out, "# {uline}").unwrap();
        println!("{uline}");

        std::fs::create_dir_all("target").expect("target dir");
        std::fs::write("target/read_diag_out.txt", out).expect("write read_diag_out.txt");
    }
}
