// Candle-based modular specialists
// Tiny quantized transformers loaded only when selected by the gate

pub mod language;

pub trait Specialist {
    fn name(&self) -> &str;
    fn level(&self) -> u8;
    fn run(&self, input: &str) -> anyhow::Result<String>;
}
