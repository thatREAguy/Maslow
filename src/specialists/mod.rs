// Candle-based modular specialists
// Tiny quantized transformers loaded only when selected by the gate

pub mod language;
pub mod planning;

pub trait Specialist {
    fn name(&self) -> &str;
    fn level(&self) -> u8;
    fn run(&self, input: &str) -> anyhow::Result<String>;
}

pub use language::LanguageSpecialist;
pub use planning::PlanningSpecialist;
