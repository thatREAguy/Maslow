// Language specialist: v0.5 increments — generation + deeper training
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;

// ... (keep the existing TinyTransformer struct and methods, then add below)

impl TinyTransformer {
    /// Short autoregressive generation
    pub fn generate(&self, prompt: &str, n_bytes: usize) -> CandleResult<String> {
        let mut result = prompt.to_string();
        for _ in 0..n_bytes {
            let next = self.predict_next_byte(&result)?;
            result.push(next as char);
            if result.len() >= self.max_seq { break; }
        }
        Ok(result)
    }
}

impl LanguageSpecialist {
    pub fn train_and_report(&mut self) -> Result<()> {
        println!("\n--- Real-text Next-byte Learning (deeper) ---");
        let corpus = "The sky is blue. Water is frozen. The dog chased the cat. Maslow learns from real text samples over multiple sentences.";
        let losses = self.model.train_on_text(corpus, 12)?;
        if losses.len() >= 2 {
            println!("Loss: first={:.4}, last={:.4}", losses[0], losses[losses.len()-1]);
        }

        // Autoregressive generation
        let generated = self.model.generate("The sky is", 6)?;
        println!("Generated: {}", generated);

        // Persistence
        let path = Path::new("maslow_v05.safetensors");
        self.model.save_weights(path)?;
        println!("Weights saved.");

        Ok(())
    }
}
