//! Language specialist: True custom tiny transformer (v0.2)
//! Built from scratch in Candle. Constructed only by the gate.

use super::Specialist;
use candle_core::{Device, DType, Tensor, Result as CandleResult};
use candle_nn::{linear, Linear, Module, VarBuilder};
use anyhow::Result;

pub struct TinyTransformer {
    embed: Linear,
    attn_q: Linear,
    attn_k: Linear,
    attn_v: Linear,
    attn_out: Linear,
    ffn1: Linear,
    ffn2: Linear,
    lm_head: Linear,
}

impl TinyTransformer {
    pub fn new(d_model: usize, device: &Device) -> CandleResult<Self> {
        let vb = VarBuilder::zeros(DType::F32, device);
        Ok(Self {
            embed: linear(d_model, d_model, vb.pp("embed"))?,
            attn_q: linear(d_model, d_model, vb.pp("attn_q"))?,
            attn_k: linear(d_model, d_model, vb.pp("attn_k"))?,
            attn_v: linear(d_model, d_model, vb.pp("attn_v"))?,
            attn_out: linear(d_model, d_model, vb.pp("attn_out"))?,
            ffn1: linear(d_model, d_model * 4, vb.pp("ffn1"))?,
            ffn2: linear(d_model * 4, d_model, vb.pp("ffn2"))?,
            lm_head: linear(d_model, d_model, vb.pp("lm_head"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let x = self.embed.forward(x)?;
        let residual = x.clone();

        // Attention (QKV projections + scaled dot-product)
        let q = self.attn_q.forward(&x)?;
        let k = self.attn_k.forward(&x)?;
        let v = self.attn_v.forward(&x)?;
        let scale = (x.dim(2)? as f64).sqrt();
        let scores = q.matmul(&k.transpose(candle_core::D::Minus1)?)? / scale;
        let attn = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
        let attn_out = attn.matmul(&v)?;
        let attn_out = self.attn_out.forward(&attn_out)?;
        let x = (residual + attn_out)?;

        // FFN
        let residual = x.clone();
        let ffn = self.ffn1.forward(&x)?.relu()?;
        let ffn = self.ffn2.forward(&ffn)?;
        let x = (residual + ffn)?;

        self.lm_head.forward(&x)
    }
}

pub struct LanguageSpecialist {
    model: TinyTransformer,
    device: Device,
}

impl LanguageSpecialist {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        let model = TinyTransformer::new(64, &device)?;
        Ok(Self { model, device })
    }

    fn run_inference(&self, input: &str) -> Result<String> {
        let seq = input.len().min(8).max(1);
        let ids = Tensor::arange(0u32, seq as u32, &self.device)?.to_dtype(DType::F32)?;
        let x = ids.unsqueeze(0)?.unsqueeze(2)?.broadcast_as((1, seq, 64))?;
        let logits = self.model.forward(&x)?;
        let mean = logits.mean_all()?.to_scalar::<f32>()?;
        Ok(format!(
            "Built TinyTransformer (language, d=64): seq={}, logit mean {:.4}",
            seq, mean
        ))
    }
}

impl Specialist for LanguageSpecialist {
    fn name(&self) -> &str { "language_memory" }
    fn level(&self) -> u8 { 3 }
    fn run(&self, input: &str) -> Result<String> {
        self.run_inference(input)
    }
}
