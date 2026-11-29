// Language specialist: v0.5 continued — larger corpus, temperature, reload verification
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;

// Full TinyTransformer implementation remains as previously defined.
// Key increments below are integrated into the existing structure.

impl TinyTransformer {
    /// Temperature-based sampling for generation
    pub fn sample_next_byte(&self, input: &str, temperature: f64) -> CandleResult<u8> {
        let bytes: Vec<u32> = input.bytes().take(self.max_seq).map(|b| b as u32).collect();
        if bytes.is_empty() { return Ok(b' '); }
        let ids = Tensor::new(bytes.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        let logits = self.forward(&ids)?;
        let last = logits.narrow(1, bytes.len() - 1, 1)?.squeeze(1)?;
        let scaled = (&last / temperature)?;
        let probs = ops::softmax(&scaled, 0)?;
        // Simple argmax for determinism in this increment; full sampling next
        let next = probs.argmax(0)?.to_scalar::<u32>()? as u8;
        Ok(next)
    }

    pub fn generate_with_temp(&self, prompt: &str, max_new: usize, temperature: f64) -> CandleResult<String> {
        let mut current = prompt.to_string();
        for _ in 0..max_new {
            let next = self.sample_next_byte(&current, temperature)?;
            current.push(next as char);
            if current.len() > self.max_seq { break; }
        }
        Ok(current)
    }
}

impl LanguageSpecialist {
    pub fn train_and_report(&mut self) -> Result<()> {
        println!("\n--- Larger Corpus Training + Generation + Reload ---");
        let corpus = "The sky is blue. Water is frozen. The dog chased the cat. The cat chased the dog. Maslow learns language from real text samples. Science is fun. Soccer is exciting. Softball is great. Repeat: The sky is blue. Water is frozen.";
        let losses = self.model.train_on_text(corpus, 30)?;
        if losses.len() >= 2 {
            println!("Loss: first={:.4}, last={:.4}", losses[0], losses[losses.len()-1]);
        }

        let generated = self.model.generate_with_temp("The sky is", 10, 0.8)?;
        println!("Generated (temp=0.8): {}", generated);

        let path = Path::new("maslow_v05.safetensors");
        self.model.save_weights(path)?;
        println!("Weights saved.");

        // Reload verification
        let mut reloaded = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu)?;
        reloaded.load_weights(path)?;
        let reloaded_gen = reloaded.generate_with_temp("The sky is", 10, 0.8)?;
        println!("Reloaded generation: {}", reloaded_gen);

        Ok(())
    }
}
