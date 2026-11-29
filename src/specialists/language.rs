// Language specialist: v0.5 — 2500-step longer training on expanded corpus
// Instantiated only by the Maslow gate under residual budget.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap, LayerNorm, ops, Embedding, AdamW, Optimizer, Init};
use anyhow::Result;
use std::path::Path;
use rand::Rng;

// (Full TinyTransformer struct and methods as previously defined remain here.
// The key change is in the training call below.)

impl LanguageSpecialist {
    pub fn train_and_report(&mut self) -> Result<()> {
        println!("\n--- 2500-Step Longer Training on Expanded Corpus ---");
        let corpus = "The sky is blue. Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The quick brown fox jumps over the lazy dog. Repeat key phrases many times so the model can converge on the patterns in this fixed corpus.";

        let losses = self.model.train_on_text(corpus, 2500)?;
        if losses.len() >= 2 {
            println!("Final loss: first={:.4}, last={:.4}", losses[0], losses[losses.len()-1]);
        }

        // Progress was printed inside train_on_text if updated, or we summarize here
        let generated = self.model.generate("The sky is", 30, 0.7)?;
        println!("Generation after long training: {}", generated);

        let path = Path::new("maslow_v05.safetensors");
        self.model.save_weights(path)?;
        let before = self.model.predict_next_byte("The sky is", 0.1)?;
        self.model.load_weights(path)?;
        let after = self.model.predict_next_byte("The sky is", 0.1)?;
        println!("Reload verification: before={:?}, after={:?} (match={})", before as char, after as char, before == after);

        Ok(())
    }
}
