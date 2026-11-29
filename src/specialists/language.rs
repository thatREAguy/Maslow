//! Candle language specialist — tiny transformer-style module (v0.1)
//! Constructed only when the Maslow gate selects it.

use super::Specialist;
use candle_core::{Device, DType, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder, LayerNorm};
use anyhow::Result;

pub struct LanguageSpecialist {
    embed: Linear,
    norm: LayerNorm,
    attn_proj: Linear,
    proj: Linear,
    device: Device,
}

impl LanguageSpecialist {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);
        // Tiny config: dim 64
        let embed = linear(256, 64, vb.pp("embed"))?;
        let norm = LayerNorm::new(64, 1e-5, vb.pp("norm"))?;
        let attn_proj = linear(64, 64, vb.pp("attn"))?;
        let proj = linear(64, 256, vb.pp("proj"))?;
        Ok(Self { embed, norm, attn_proj, proj, device })
    }

    fn forward(&self, input: &str) -> Result<String> {
        let tokens: Vec<f32> = input.bytes().take(32).map(|b| b as f32).collect();
        if tokens.is_empty() {
            return Ok("Language: empty".into());
        }
        let t = Tensor::from_vec(tokens, (1, tokens.len()), &self.device)?;
        let x = self.embed.forward(&t)?;
        let x = self.norm.forward(&x)?;
        let x = self.attn_proj.forward(&x)?;
        let logits = self.proj.forward(&x)?;
        let mean = logits.mean_all()?.to_scalar::<f32>()?;
        Ok(format!(
            "Candle language (tiny transformer): {} tokens, logit mean {:.4}",
            tokens.len(),
            mean
        ))
    }
}

impl Specialist for LanguageSpecialist {
    fn name(&self) -> &str { "language_memory" }
    fn level(&self) -> u8 { 3 }
    fn run(&self, input: &str) -> Result<String> {
        self.forward(input)
    }
}
