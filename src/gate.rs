//! Maslow Gate v0.5.2 — persistent specialist ownership + hierarchical prerequisites
//! Critical fixes: retain trained weights, enforce lower-before-higher, exact budget, failure accounting

use crate::specialists::{
    language::LanguageSpecialist,
    planning::PlanningSpecialist,
    Specialist,
};
use anyhow::Result;

pub struct MaslowGate {
    inference_budget: u64,
    core_reserve: u64,
    language: Option<LanguageSpecialist>,
    planning: Option<PlanningSpecialist>,
}

impl MaslowGate {
    pub fn new(budget: u64) -> Self {
        Self {
            inference_budget: budget,
            core_reserve: 1_000,
            language: None,
            planning: None,
        }
    }

    pub fn remaining(&self) -> u64 {
        self.inference_budget
    }

    /// Ensure language specialist exists (lazy, retained).
    fn ensure_language(&mut self) -> Result<()> {
        if self.language.is_none() {
            self.language = Some(LanguageSpecialist::new()?);
        }
        Ok(())
    }

    /// Ensure planning specialist exists (lazy, retained).
    fn ensure_planning(&mut self) -> Result<()> {
        if self.planning.is_none() {
            self.planning = Some(PlanningSpecialist::new());
        }
        Ok(())
    }

    pub fn attempt(&mut self, task: &str, required_levels: &[u8]) -> Result<String> {
        let wants_language = required_levels.contains(&3);
        let wants_planning = required_levels.contains(&4);

        // Hierarchical prerequisite: planning requires language to be eligible
        if wants_planning && !wants_language {
            return Ok("REFUSE: planning requires language prerequisite (hierarchy violation).".into());
        }

        let lang_cost = 15_000u64;
        let plan_cost = 12_000u64;
        let mut reserved = 0u64;
        let mut activated = Vec::new();

        // Reserve and activate language first if requested
        if wants_language {
            if self.inference_budget >= reserved + lang_cost + self.core_reserve {
                reserved += lang_cost;
                self.ensure_language()?;
                if let Some(lang) = &self.language {
                    activated.push(lang.run(task)?);
                }
            } else {
                return Ok(format!(
                    "REFUSE: insufficient budget for language (need {}, remaining {}).",
                    lang_cost, self.inference_budget
                ));
            }
        }

        // Planning only if language was requested and successfully reserved
        if wants_planning && wants_language && reserved >= lang_cost {
            if self.inference_budget >= reserved + plan_cost + self.core_reserve {
                reserved += plan_cost;
                self.ensure_planning()?;
                if let Some(plan) = &self.planning {
                    activated.push(plan.run(task)?);
                }
            } else {
                // Language activated, planning degraded
                self.inference_budget = self.inference_budget.saturating_sub(reserved);
                return Ok(format!(
                    "DEGRADED: language activated, planning skipped (budget). Remaining: {}. Results: {:?}",
                    self.inference_budget, activated
                ));
            }
        }

        if activated.is_empty() {
            return Ok(format!(
                "REFUSE: no specialists activated (remaining {}).",
                self.inference_budget
            ));
        }

        // Deduct only after successful activation
        self.inference_budget = self.inference_budget.saturating_sub(reserved);
        Ok(format!(
            "Activated. Remaining: {}. Results: {:?}",
            self.inference_budget, activated
        ))
    }
}
