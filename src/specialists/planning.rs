// Planning specialist: Minimal Candle path for v0.1
// Loaded only when selected by the Maslow gate

use super::Specialist;
use candle_core::{Device, Tensor};
use anyhow::Result;

pub struct PlanningSpecialist;

impl PlanningSpecialist {
    pub fn new() -> Self { Self }

    fn minimal_forward(&self, input: &str) -> Result<String> {
        let device = Device::Cpu;
        let _x = Tensor::new(&[input.len() as f32], &device)?;
        Ok(format!("Candle planning specialist: 3-step plan for '{}'", input))
    }
}

impl Specialist for PlanningSpecialist {
    fn name(&self) -> &str { "planning" }
    fn level(&self) -> u8 { 4 }
    fn run(&self, input: &str) -> Result<String> {
        self.minimal_forward(input)
    }
}
