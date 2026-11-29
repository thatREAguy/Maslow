// Candle-based modular specialists
// Tiny transformers loaded only when selected by the Maslow gate

pub mod language;
pub mod planning;

pub trait Specialist {
    fn name(&self) -> &str;
    fn level(&self) -> u8;
    fn run(&self, input: &str) -> anyhow::Result<String>;
}
