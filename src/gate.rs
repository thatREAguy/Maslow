// Budget-aware Maslow hierarchical gate
// Selects and activates only the required specialists under residual budget constraints

use crate::specialists::{
    language::LanguageSpecialist,
    planning::PlanningSpecialist,
    Specialist,
};

pub struct MaslowGate {
    remaining_budget: u64,
}

impl MaslowGate {
    pub fn new(budget: u64) -> Self {
        Self { remaining_budget: budget }
    }

    pub fn remaining(&self) -> u64 {
        self.remaining_budget
    }

    pub fn attempt(&mut self, task: &str, required_levels: &[u8]) -> anyhow::Result<String> {
        let mut outputs = Vec::new();
        let mut cost = 0u64;

        if required_levels.contains(&3) && self.remaining_budget > cost + 15_000 {
            let lang = LanguageSpecialist::new()?;
            outputs.push(lang.run(task)?);
            cost += 15_000;
        }
        if required_levels.contains(&4) && self.remaining_budget > cost + 12_000 {
            let plan = PlanningSpecialist::new()?;
            outputs.push(plan.run(task)?);
            cost += 12_000;
        }

        if outputs.is_empty() {
            return Ok(format!("REFUSE or degraded: insufficient budget (remaining {}). Core only.", self.remaining_budget));
        }

        self.remaining_budget = self.remaining_budget.saturating_sub(cost);
        Ok(format!("Activated under budget. Remaining: {}. Results: {:?}", self.remaining_budget, outputs))
    }
}
