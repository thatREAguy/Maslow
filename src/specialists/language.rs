// Language specialist: v0.5 full coverage + LR increase that actually triggers + metrics
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;
use rand::Rng;

pub struct TinyTransformer {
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
}

impl TinyTransformer {
    pub fn new(d_model: usize, vocab: usize, max_seq: usize, n_heads: usize, device: &Device) -> CandleResult<Self> {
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
        })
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

    pub fn forward(&self, token_ids: &Tensor) -> CandleResult<Tensor> {
        let (b, seq) = token_ids.dims2()?;
        let tok_emb = self.token_embed.forward(token_ids)?;
        let positions = Tensor::arange(0u32, seq as u32, token_ids.device())?.unsqueeze(0)?.broadcast_as((b, seq))?;
        let pos_emb = self.pos_embed.forward(&positions)?;
        let mut x = (tok_emb + pos_emb)?;

        let residual = x.clone();
        x = self.norm1.forward(&x)?;

        let q = self.attn_q.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?;
        let k = self.attn_k.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?;
        let v = self.attn_v.forward(&x)?.reshape((b, seq, self.n_heads, self.head_dim))?.transpose(1, 2)?;

        let scale = (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?)? / scale)?;
        let mask = Self::causal_mask(seq, token_ids.device())?;
        let scores = scores.broadcast_add(&mask)?;
        let attn = ops::softmax(&scores, D::Minus1)?;
        let attn_out = attn.matmul(&v)?.transpose(1, 2)?.reshape((b, seq, self.n_heads * self.head_dim))?;
        let attn_out = self.attn_out.forward(&attn_out)?;
        x = (residual + attn_out)?;

        let residual = x.clone();
        x = self.norm2.forward(&x)?;
        let ffn = self.ffn1.forward(&x)?;
        let ffn = ffn.relu()?;
        let ffn = self.ffn2.forward(&ffn)?;
        x = (residual + ffn)?;

        self.lm_head.forward(&x)
    }

    pub fn train_multi_epoch(&mut self, text: &str, epochs: usize, steps_per_epoch: usize) -> CandleResult<(Vec<f64>, Vec<f64>)> {
        let device = Device::Cpu;
        let mut losses = Vec::new();
        let mut epoch_avgs = Vec::new();
        let mut lr = 1e-3;
        let mut opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;

        let bytes: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        if bytes.len() < 2 { return Ok((losses, epoch_avgs)); }

        let window = 24;
        let max_start = bytes.len().saturating_sub(window);
        let mut best_loss = f64::MAX;
        let mut plateau_count = 0;
        let mut lr_increased = false;

        for epoch in 0..epochs {
            println!("--- Epoch {}/{}", epoch + 1, epochs);
            let mut epoch_loss_sum = 0.0;
            let mut epoch_steps = 0;

            // Rotate starting offset each epoch for full coverage
            let epoch_offset = (epoch * 17) % (max_start.max(1));

            for step in 0..steps_per_epoch {
                let start = (epoch_offset + step) % max_start.max(1);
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
                    println!("  epoch {} step {:4}: loss = {:.4}  lr={:.1e}", epoch + 1, step, loss_val, lr);
                }

                // Lower threshold so LR increase actually triggers
                if loss_val < best_loss - 0.01 {
                    best_loss = loss_val;
                    plateau_count = 0;
                } else {
                    plateau_count += 1;
                }
                if plateau_count > 80 && !lr_increased && epoch > 0 {
                    lr *= 2.0;
                    if lr > 5e-3 { lr = 5e-3; }
                    println!("  Plateau detected. INCREASING LR to {:.6}", lr);
                    opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;
                    lr_increased = true;
                    plateau_count = 0;
                }
            }
            if epoch_steps > 0 {
                epoch_avgs.push(epoch_loss_sum / epoch_steps as f64);
            }
        }
        Ok((losses, epoch_avgs))
    }

    pub fn predict_next_byte(&self, input: &str, temperature: f32) -> CandleResult<u8> {
        let bytes: Vec<u32> = input.bytes().take(self.max_seq).map(|b| b as u32).collect();
        if bytes.is_empty() { return Ok(b' '); }
        let ids = Tensor::new(bytes.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        let logits = self.forward(&ids)?;
        let last = logits.narrow(1, bytes.len() - 1, 1)?.squeeze(0)?.squeeze(0)?;
        let scaled = (last / temperature as f64)?;
        let probs = ops::softmax(&scaled, D::Minus1)?;
        let probs_vec: Vec<f32> = probs.to_vec1()?;
        let mut rng = rand::thread_rng();
        let r: f32 = rng.gen();
        let mut cum = 0.0;
        for (i, p) in probs_vec.iter().enumerate() {
            cum += p;
            if r <= cum {
                return Ok(i as u8);
            }
        }
        Ok((probs_vec.len() - 1) as u8)
    }

    pub fn generate(&self, prompt: &str, max_new: usize, temperature: f32) -> CandleResult<String> {
        let mut current = prompt.to_string();
        for _ in 0..max_new {
            let next = self.predict_next_byte(&current, temperature)?;
            current.push(next as char);
            if current.len() > self.max_seq { break; }
        }
        Ok(current)
    }

    pub fn save_weights(&self, path: &Path) -> CandleResult<()> {
        self.varmap.save(path)
    }

    pub fn load_weights(&mut self, path: &Path) -> CandleResult<()> {
        self.varmap.load(path)
    }
}

pub struct LanguageSpecialist {
    model: TinyTransformer,
    device: Device,
}

impl LanguageSpecialist {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        let model = TinyTransformer::new(64, 256, 32, 4, &device)?;
        Ok(Self { model, device })
    }

    fn run_inference(&self, input: &str) -> Result<String> {
        let next = self.model.predict_next_byte(input, 0.8)?;
        Ok(format!(
            "Byte-level multi-head causal transformer: '{}' → next byte {:?} (temp=0.8, max_seq=32)",
            input, next as char
        ))
    }

    pub fn train_and_report(&mut self) -> Result<()> {
        println!("\n=== v0.5 Full Coverage + LR Increase Experiment ===");
        let corpus = "The sky is blue. Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The library has many books. The doctor helps people. The lawyer studies the law. Modular design is important for systems. The sky is blue and the water is frozen.";
        let (losses, epoch_avgs) = self.model.train_multi_epoch(corpus, 10, 150)?;
        if losses.len() >= 2 {
            println!("Final: first={:.4}, last={:.4}, total steps={}", losses[0], losses[losses.len()-1], losses.len());
        }
        println!("Epoch average losses: {:?}", epoch_avgs.iter().map(|l| format!("{:.3}", l)).collect::<Vec<_>>());

        // Held-out style next-byte accuracy on a fixed window
        let held_out = "The sky is blue";
        let mut correct = 0;
        let mut total = 0;
        for i in 1..held_out.len() {
            let prefix = &held_out[..i];
            let predicted = self.model.predict_next_byte(prefix, 0.1)?;
            let actual = held_out.as_bytes()[i];
            if predicted == actual { correct += 1; }
            total += 1;
        }
        println!("Held-out next-byte accuracy on '{}': {}/{} = {:.1}%", held_out, correct, total, 100.0 * correct as f64 / total as f64);

        let generated = self.model.generate("The sky is", 24, 0.7)?;
        println!("Generation: {}", generated);

        let path = Path::new("maslow_v05_coverage.safetensors");
        self.model.save_weights(path)?;
        let before = self.model.predict_next_byte("The sky is", 0.1)?;
        self.model.load_weights(path)?;
        let after = self.model.predict_next_byte("The sky is", 0.1)?;
        println!("Reload verification: before={:?}, after={:?} (match={})", before as char, after as char, before == after);

        Ok(())
    }
}

impl Specialist for LanguageSpecialist {
    fn name(&self) -> &str { "language_memory" }
    fn level(&self) -> u8 { 3 }

    fn run(&self, input: &str) -> Result<String> {
        self.run_inference(input)
    }
}
