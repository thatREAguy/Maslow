// Language specialist
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D, IndexOp};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;

pub const CORPUS_ID: &str = "sky_corpus_v1";

/// Held-out sentences. None of these are copies of the training corpus.
pub const VALIDATION_TEXTS: &[&str] = &[
    "The sky is blue.",
    "Nora plays soccer.",
    "The doctor reads.",
    "Reagan likes animals.",
    "Cold water sits.",
];

#[derive(Clone, Copy, Debug)]
pub enum LrStrategy {
    Constant,
    Reduce,
    Increase,
    Hybrid,
}

pub(crate) struct TinyTransformer {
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
    lm_head: Linear,
    varmap: VarMap,
    n_heads: usize,
    head_dim: usize,
    max_seq: usize,
    forwards: std::cell::Cell<u64>,
    tokens: std::cell::Cell<u64>,
}

impl TinyTransformer {
    pub(crate) fn new(d_model: usize, vocab: usize, max_seq: usize, n_heads: usize, device: &Device) -> CandleResult<Self> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let head_dim = d_model / n_heads;
        let norm_weight = Tensor::ones(d_model, DType::F32, device)?;
        let norm_bias = Tensor::zeros(d_model, DType::F32, device)?;

        let tok_emb_weights = vb.get_with_hints(
            (vocab, d_model),
            "tok_emb",
            Init::Randn { mean: 0.0, stdev: 0.02 },
        )?;
        let pos_emb_weights = vb.get_with_hints(
            (max_seq, d_model),
            "pos_emb",
            Init::Randn { mean: 0.0, stdev: 0.02 },
        )?;

        Ok(Self {
            token_embed: Embedding::new(tok_emb_weights, d_model),
            pos_embed: Embedding::new(pos_emb_weights, d_model),
            attn_q: linear(d_model, d_model, vb.pp("q"))?,
            attn_k: linear(d_model, d_model, vb.pp("k"))?,
            attn_v: linear(d_model, d_model, vb.pp("v"))?,
            attn_out: linear(d_model, d_model, vb.pp("o"))?,
            ffn1: linear(d_model, d_model * 4, vb.pp("ffn1"))?,
            ffn2: linear(d_model * 4, d_model, vb.pp("ffn2"))?,
            norm1: LayerNorm::new(norm_weight.clone(), norm_bias.clone(), 1e-5),
            norm2: LayerNorm::new(norm_weight, norm_bias, 1e-5),
            lm_head: linear(d_model, vocab, vb.pp("lm_head"))?,
            varmap,
            n_heads,
            head_dim,
            max_seq,
            forwards: std::cell::Cell::new(0),
            tokens: std::cell::Cell::new(0),
        })
    }

    pub(crate) fn parameter_count(&self) -> usize {
        self.varmap.all_vars().iter().map(|var| var.elem_count()).sum()
    }

    pub(crate) fn forward_count(&self) -> u64 {
        self.forwards.get()
    }

    pub(crate) fn token_count(&self) -> u64 {
        self.tokens.get()
    }

    pub(crate) fn read_tensor(&self, name: &str) -> CandleResult<Tensor> {
        let data = self.varmap.data().lock().expect("varmap");
        let Some(var) = data.get(name) else {
            candle_core::bail!("missing tensor {name}");
        };
        var.as_tensor().copy()
    }

    #[cfg(test)]
    pub(crate) fn write_tensor(&mut self, name: &str, value: &Tensor) -> CandleResult<()> {
        self.varmap.set_one(name, value)
    }

    fn causal_mask(seq: usize, device: &Device) -> CandleResult<Tensor> {
        let mut mask = vec![0.0f32; seq * seq];
        for i in 0..seq {
            for j in (i + 1)..seq {
                mask[i * seq + j] = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(mask, (1, 1, seq, seq), device)
    }

    pub(crate) fn forward(&self, token_ids: &Tensor) -> CandleResult<Tensor> {
        let (b, seq) = token_ids.dims2()?;
        self.forwards.set(self.forwards.get() + 1);
        self.tokens.set(self.tokens.get() + (b * seq) as u64);
        let tok_emb = self.token_embed.forward(token_ids)?;
        let positions = Tensor::arange(0u32, seq as u32, token_ids.device())?.unsqueeze(0)?.broadcast_as((b, seq))?;
        let pos_emb = self.pos_embed.forward(&positions)?;
        let mut x = (tok_emb + pos_emb)?;

        let residual = x.clone();
        x = self.norm1.forward(&x)?;

        let q = self.attn_q.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let k = self.attn_k.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let v = self.attn_v.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;

        let scale = (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)? / scale)?;
        let mask = Self::causal_mask(seq, token_ids.device())?;
        let scores = scores.broadcast_add(&mask)?;
        let attn = ops::softmax(&scores, D::Minus1)?;
        let attn_out = attn.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, seq, self.n_heads * self.head_dim))?;
        let attn_out = self.attn_out.forward(&attn_out)?;
        x = (residual + attn_out)?;

        let residual = x.clone();
        x = self.norm2.forward(&x)?;
        let ffn = self.ffn1.forward(&x)?;
        let ffn = ffn.relu()?;
        let ffn = self.ffn2.forward(&ffn)?;
        x = (residual + ffn)?;

        self.lm_head.forward(&x)?.contiguous()
    }

    pub(crate) fn flat_logits(&self, input_bytes: &[u8]) -> CandleResult<Vec<f32>> {
        if input_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let seq = input_bytes.len().min(self.max_seq);
        let bytes: Vec<u32> = input_bytes.iter().take(seq).map(|&b| b as u32).collect();
        let ids = Tensor::new(&bytes[..], &Device::Cpu)?.unsqueeze(0)?;
        let logits = self.forward(&ids)?;
        let n = logits.elem_count();
        logits.reshape((n,))?.to_vec1::<f32>()
    }

    pub(crate) fn new_optimizer(&self, lr: f64) -> CandleResult<AdamW> {
        AdamW::new_lr(self.varmap.all_vars(), lr)
    }

    /// Next-byte loss. `target_start` is the first token index included in the target.
    pub(crate) fn loss_tokens(&self, tokens: &[u32], target_start: usize) -> CandleResult<Tensor> {
        if tokens.len() < 2 || target_start == 0 || target_start >= tokens.len() {
            candle_core::bail!("empty loss span");
        }
        let device = Device::Cpu;
        let input = Tensor::new(&tokens[..tokens.len() - 1], &device)?.unsqueeze(0)?;
        let logits = self.forward(&input)?;
        let span = tokens.len() - target_start;
        let sliced = logits.narrow(1, target_start - 1, span)?.squeeze(0)?;
        let target = Tensor::new(&tokens[target_start..], &device)?;
        candle_nn::loss::cross_entropy(&sliced, &target)
    }

    pub(crate) fn loss_batch(&self, sequences: &[Vec<u32>], target_starts: &[usize]) -> CandleResult<Tensor> {
        if sequences.is_empty() {
            candle_core::bail!("empty batch");
        }
        let device = Device::Cpu;
        let batch = sequences.len();
        let input_len = sequences.iter().map(|seq| seq.len().saturating_sub(1)).max().unwrap_or(0);
        if input_len == 0 {
            candle_core::bail!("empty batch");
        }
        let mut ids = vec![0u32; batch * input_len];
        for (row, seq) in sequences.iter().enumerate() {
            let n = seq.len().saturating_sub(1);
            ids[row * input_len..row * input_len + n].copy_from_slice(&seq[..n]);
        }
        let input = Tensor::new(&ids[..], &device)?.reshape((batch, input_len))?;
        let logits = self.forward(&input)?;
        let mut total: Option<Tensor> = None;
        let mut count = 0u32;
        for (row, seq) in sequences.iter().enumerate() {
            let start = target_starts[row];
            if seq.len() < 2 || start == 0 || start >= seq.len() {
                continue;
            }
            let span = seq.len() - start;
            let sliced = logits
                .narrow(0, row, 1)?
                .narrow(1, start - 1, span)?
                .squeeze(0)?;
            let target = Tensor::new(&seq[start..], &device)?;
            let loss = candle_nn::loss::cross_entropy(&sliced, &target)?;
            total = Some(match total {
                None => loss,
                Some(previous) => (previous + loss)?,
            });
            count += 1;
        }
        let Some(total) = total else {
            candle_core::bail!("empty batch loss");
        };
        total / count as f64
    }

    pub(crate) fn backward(&mut self, loss: &Tensor, opt: &mut AdamW) -> CandleResult<()> {
        opt.backward_step(loss)
    }

    pub(crate) fn next_byte_loss(&self, text: &str) -> CandleResult<f64> {
        let mut tokens: Vec<u32> = text.bytes().map(|byte| byte as u32).collect();
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        if tokens.len() > self.max_seq {
            tokens.truncate(self.max_seq);
        }
        Ok(self.loss_tokens(&tokens, 1)?.to_scalar::<f32>()? as f64)
    }

    pub(crate) fn teacher_forced_loss(&self, tokens: &[u32], target_start: usize) -> CandleResult<f64> {
        Ok(self.loss_tokens(tokens, target_start)?.to_scalar::<f32>()? as f64)
    }

    pub(crate) fn greedy_suffix(&self, prefix: &[u8], extra: usize) -> CandleResult<Vec<u8>> {
        let mut current = prefix.to_vec();
        for _ in 0..extra {
            if current.len() >= self.max_seq {
                break;
            }
            current.push(self.predict_next_byte_greedy(&current)?);
        }
        Ok(current[prefix.len()..].to_vec())
    }

    pub(crate) fn train_with_strategy(&mut self, text: &str, epochs: usize, steps_per_epoch: usize, strategy: LrStrategy) -> CandleResult<(Vec<f64>, Vec<f64>)> {
        let device = Device::Cpu;
        let mut losses = Vec::new();
        let mut epoch_avgs = Vec::new();
        let mut lr = 1e-3;
        let mut opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;

        let bytes: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        if bytes.len() < 2 { return Ok((losses, epoch_avgs)); }

        let window = 24.min(bytes.len());
        let window_count = bytes.len().saturating_sub(window).max(1);
        let mut best_loss = f64::MAX;
        let mut plateau_count = 0;
        let mut intervention_done = false;

        for epoch in 0..epochs {
            println!("--- Epoch {}/{} | Strategy {:?} | lr={:.1e}", epoch + 1, epochs, strategy, lr);
            let mut epoch_loss_sum = 0.0;
            let mut epoch_steps = 0;

            for step in 0..steps_per_epoch {
                let start = (epoch * steps_per_epoch + step) % window_count;
                let end = (start + window).min(bytes.len());
                if end - start < 2 { continue; }
                let input_ids = Tensor::new(&bytes[start..end-1], &device)?.unsqueeze(0)?;
                let target = Tensor::new(&bytes[start+1..end], &device)?;

                let logits = self.forward(&input_ids)?;
                let loss = candle_nn::loss::cross_entropy(&logits.squeeze(0)?, &target)?;
                let loss_val = loss.to_scalar::<f32>()? as f64;
                losses.push(loss_val);
                epoch_loss_sum += loss_val;
                epoch_steps += 1;
                opt.backward_step(&loss)?;

                if step % 100 == 0 {
                    println!("  epoch {} step {:4}: loss = {:.4}", epoch + 1, step, loss_val);
                }

                if loss_val < best_loss - 0.01 {
                    best_loss = loss_val;
                    plateau_count = 0;
                } else {
                    plateau_count += 1;
                }

                if plateau_count > 80 && !intervention_done && epoch > 0 {
                    match strategy {
                        LrStrategy::Constant => {
                            println!("  Plateau detected. Constant strategy: no LR change.");
                        }
                        LrStrategy::Reduce => {
                            lr *= 0.5;
                            println!("  Plateau detected. REDUCING LR to {:.6}", lr);
                            opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;
                        }
                        LrStrategy::Increase => {
                            lr *= 2.0;
                            if lr > 5e-3 { lr = 5e-3; }
                            println!("  Plateau detected. INCREASING LR to {:.6}", lr);
                            opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;
                        }
                        LrStrategy::Hybrid => {
                            if lr < 0.0015 {
                                lr *= 2.0;
                                println!("  Plateau detected. Hybrid INCREASING LR to {:.6}", lr);
                            } else {
                                lr *= 0.5;
                                println!("  Plateau detected. Hybrid REDUCING LR to {:.6}", lr);
                            }
                            opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;
                        }
                    }
                    intervention_done = true;
                    plateau_count = 0;
                }
            }
            if epoch_steps > 0 {
                epoch_avgs.push(epoch_loss_sum / epoch_steps as f64);
            }
        }
        Ok((losses, epoch_avgs))
    }

    pub(crate) fn predict_next_byte_greedy(&self, input_bytes: &[u8]) -> CandleResult<u8> {
        if input_bytes.is_empty() { return Ok(b' '); }
        let seq = input_bytes.len().min(self.max_seq);
        let bytes: Vec<u32> = input_bytes.iter().take(seq).map(|&b| b as u32).collect();
        let ids = Tensor::new(&bytes[..], &Device::Cpu)?.unsqueeze(0)?;
        let logits = self.forward(&ids)?;
        let last_logits = logits.i((0, seq - 1))?;
        let next = last_logits.argmax(D::Minus1)?.to_scalar::<u32>()? as u8;
        Ok(next)
    }

    pub(crate) fn generate_bytes(&self, prompt: &str, max_new: usize, _temperature: f32) -> CandleResult<String> {
        let mut current = prompt.as_bytes().to_vec();
        for _ in 0..max_new {
            let next = self.predict_next_byte_greedy(&current)?;
            current.push(next);
            if current.len() > self.max_seq { break; }
        }
        Ok(String::from_utf8_lossy(&current).into_owned())
    }

    pub(crate) fn save_weights(&self, path: &Path) -> CandleResult<()> {
        self.varmap.save(path)
    }

    pub(crate) fn load_weights(&mut self, path: &Path) -> CandleResult<()> {
        self.varmap.load(path)
    }
}

pub struct LanguageSpecialist {
    model: TinyTransformer,
}

impl LanguageSpecialist {
    pub(crate) fn new() -> Result<Self> {
        let device = Device::Cpu;
        let model = TinyTransformer::new(64, 256, 32, 4, &device)?;
        Ok(Self { model })
    }

    pub(crate) fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }

    /// One forward pass. Returns loss, next-byte accuracy, and prediction count.
    pub(crate) fn probe(&self, text: &str) -> Result<(f64, f64, usize)> {
        let raw = text.as_bytes();
        let seq = raw.len().min(self.model.max_seq);
        if seq < 2 {
            return Ok((0.0, 0.0, 0));
        }
        let bytes: Vec<u32> = raw.iter().take(seq).map(|&b| b as u32).collect();
        let device = Device::Cpu;
        let input_ids = Tensor::new(&bytes[..bytes.len() - 1], &device)?.unsqueeze(0)?;
        let target = Tensor::new(&bytes[1..], &device)?;
        let logits = self.model.forward(&input_ids)?;
        let flat = logits.squeeze(0)?;
        let loss = candle_nn::loss::cross_entropy(&flat, &target)?;
        let loss_val = loss.to_scalar::<f32>()? as f64;
        let predicted = flat.argmax(D::Minus1)?.to_vec1::<u32>()?;
        let mut correct = 0usize;
        for (pred, actual) in predicted.iter().zip(bytes[1..].iter()) {
            if pred == actual {
                correct += 1;
            }
        }
        let n = bytes.len() - 1;
        let accuracy = if n == 0 { 0.0 } else { correct as f64 / n as f64 };
        Ok((loss_val, accuracy, n))
    }

    pub(crate) fn probe_validation(&self) -> Result<(f64, f64, usize)> {
        let mut loss_weighted = 0.0;
        let mut correct = 0.0;
        let mut total = 0usize;
        for text in VALIDATION_TEXTS {
            let (loss, accuracy, n) = self.probe(text)?;
            if n == 0 {
                continue;
            }
            loss_weighted += loss * n as f64;
            correct += accuracy * n as f64;
            total += n;
        }
        if total == 0 {
            return Ok((0.0, 0.0, 0));
        }
        Ok((loss_weighted / total as f64, correct / total as f64, total))
    }

    pub(crate) fn train_with_strategy_report(&mut self, strategy: LrStrategy) -> Result<(f64, f64, f64)> {
        println!("\n=== Strategy {:?} ===", strategy);
        let train_corpus = "Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The library has many books. The doctor helps people. The lawyer studies the law. Modular design is important for systems.";
        let (losses, epoch_avgs) = self.model.train_with_strategy(train_corpus, 8, 120, strategy)?;
        let initial = losses.first().copied().unwrap_or(0.0);
        let final_loss = losses.last().copied().unwrap_or(0.0);
        if losses.len() >= 2 {
            println!("Final: first={:.4}, last={:.4}, steps={}", initial, final_loss, losses.len());
        }
        println!("Epoch averages: {:?}", epoch_avgs.iter().map(|l| format!("{:.3}", l)).collect::<Vec<_>>());

        let (validation_loss, accuracy, predictions) = self.probe_validation()?;
        println!(
            "Held-out validation across {} sentences ({} predictions): loss={:.4} accuracy={:.1}%",
            VALIDATION_TEXTS.len(), predictions, validation_loss, 100.0 * accuracy
        );

        let generated = self.model.generate_bytes("The sky is", 20, 0.7)?;
        println!("Generation: {}", generated);

        Ok((initial, final_loss, accuracy))
    }

    pub(crate) fn save_weights(&self, path: &Path) -> Result<()> {
        self.model.save_weights(path)?;
        Ok(())
    }

    pub(crate) fn load_weights(&mut self, path: &Path) -> Result<()> {
        self.model.load_weights(path)?;
        Ok(())
    }

    pub(crate) fn flat_logits(&self, input: &str) -> Result<Vec<f32>> {
        Ok(self.model.flat_logits(input.as_bytes())?)
    }
}

impl Specialist for LanguageSpecialist {
    fn name(&self) -> &str { "language_memory" }
    fn level(&self) -> u8 { 3 }

    fn run(&self, input: &str) -> Result<String> {
        let next = self.model.predict_next_byte_greedy(input.as_bytes())?;
        Ok(format!(
            "Byte-level transformer: '{}' → next-byte {:?}",
            input, next as char
        ))
    }
}
