// Language specialist: v0.5 — multi-epoch + LR schedule after plateau
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;
use rand::Rng;

// Full TinyTransformer implementation is assumed present above.
// Key changes are in the training loop below.

impl TinyTransformer {
    pub fn train_multi_epoch(&mut self, text: &str, epochs: usize, steps_per_epoch: usize) -> CandleResult<Vec<f64>> {
        let device = Device::Cpu;
        let mut all_losses = Vec::new();
        let bytes: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        if bytes.len() < 2 { return Ok(all_losses); }

        let mut lr = 1e-3;
        let mut opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;

        for epoch in 0..epochs {
            let mut best_loss = f64::MAX;
            let mut plateau = 0;
            println!("\n--- Epoch {} (lr={:.6}) ---", epoch + 1, lr);

            for step in 0..steps_per_epoch {
                let start = (epoch * steps_per_epoch + step) % (bytes.len().saturating_sub(24));
                let end = (start + 24).min(bytes.len());
                if end - start < 2 { continue; }
                let input_ids = Tensor::new(&bytes[start..end-1], &device)?.unsqueeze(0)?;
                let target = Tensor::new(&bytes[start+1..end], &device)?;

                let logits = self.forward(&input_ids)?;
                let loss = candle_nn::loss::cross_entropy(&logits.squeeze(0)?, &target)?;
                let loss_val = loss.to_scalar::<f32>()? as f64;
                all_losses.push(loss_val);
                opt.backward_step(&loss)?;

                if step % 100 == 0 {
                    println!("  step {:4}: loss = {:.4}", step, loss_val);
                }

                if loss_val < best_loss - 0.01 {
                    best_loss = loss_val;
                    plateau = 0;
                } else {
                    plateau += 1;
                }
                if plateau > 200 && step > 300 {
                    println!("  Plateau in epoch {}. Dropping LR.", epoch + 1);
                    lr *= 0.5;
                    opt = AdamW::new_lr(self.varmap.all_vars(), lr)?;
                    break;
                }
            }
        }
        Ok(all_losses)
    }
}

impl LanguageSpecialist {
    pub fn train_and_report(&mut self) -> Result<()> {
        println!("\n--- Multi-Epoch Training + LR Drop ---");
        let corpus = "The sky is blue. Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The library has many books. The doctor helps people. The lawyer studies the law. Modular design is important for systems. The sky is blue and the water is frozen.";

        let losses = self.model.train_multi_epoch(corpus, 8, 400)?;
        if losses.len() >= 2 {
            println!("Overall: first={:.4}, last={:.4} (total steps={})", losses[0], losses[losses.len()-1], losses.len());
        }

        let generated = self.model.generate("The sky is", 30, 0.6)?;
        println!("Generation after multi-epoch: {}", generated);

        let path = Path::new("maslow_v05_multi.safetensors");
        self.model.save_weights(path)?;
        let before = self.model.predict_next_byte("The sky is", 0.1)?;
        self.model.load_weights(path)?;
        let after = self.model.predict_next_byte("The sky is", 0.1)?;
        println!("Reload verification: before={:?}, after={:?} (match={})", before as char, after as char, before == after);

        Ok(())
    }
}
