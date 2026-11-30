//! Maslow Gate v0.5.3 — persistent specialist ownership + training + restart persistence

use crate::specialists::{
    language::{LanguageSpecialist, LrStrategy},
    planning::PlanningSpecialist,
    Specialist,
};
use anyhow::Result;
use std::path::Path;

pub struct MaslowGate {
    inference_budget: u64,
    learning_steps_remaining: u64,
    core_reserve: u64,
    language: Option<LanguageSpecialist>,
    planning: Option<PlanningSpecialist>,
    extreme_outcomes: Vec<String>,
}

impl MaslowGate {
    pub fn new(budget: u64) -> Self {
        Self::with_learning_steps(budget, 0)
    }

    pub fn with_learning_steps(budget: u64, learning_steps: u64) -> Self {
        Self {
            inference_budget: budget,
            learning_steps_remaining: learning_steps,
            core_reserve: 1_000,
            language: None,
            planning: None,
            extreme_outcomes: Vec::new(),
        }
    }

    pub fn remaining(&self) -> u64 {
        self.inference_budget
    }

    pub fn remaining_learning_steps(&self) -> u64 {
        self.learning_steps_remaining
    }

    fn ensure_language(&mut self) -> Result<()> {
        if self.language.is_none() {
            self.language = Some(LanguageSpecialist::new()?);
        }
        Ok(())
    }

    fn ensure_planning(&mut self) -> Result<()> {
        if self.planning.is_none() {
            self.planning = Some(PlanningSpecialist::new());
        }
        Ok(())
    }

    pub fn train_language(&mut self, strategy: LrStrategy) -> Result<()> {
        const TRAINING_STEPS: u64 = 960;
        let lang = self.language.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Language specialist must be activated before training.")
        })?;
        if self.learning_steps_remaining < TRAINING_STEPS {
            anyhow::bail!(
                "Insufficient learning budget: need {}, remaining {}.",
                TRAINING_STEPS,
                self.learning_steps_remaining
            );
        }
        self.learning_steps_remaining -= TRAINING_STEPS;
        lang.train_with_strategy_report(strategy)
    }

    /// Save retained language specialist weights for restart persistence.
    pub fn save_language_weights(&self, path: &Path) -> Result<()> {
        if let Some(lang) = &self.language {
            lang.save_weights(path)?;
            Ok(())
        } else {
            anyhow::bail!("No language specialist to save.")
        }
    }

    /// Load weights into the retained language specialist (creates it if needed).
    pub fn load_language_weights(&mut self, path: &Path) -> Result<()> {
        self.ensure_language()?;
        if let Some(lang) = &mut self.language {
            lang.load_weights(path)?;
        }
        Ok(())
    }

    /// Full output logits of the retained language specialist. No training.
    pub fn language_logits(&self, input: &str) -> Result<Vec<f32>> {
        let lang = self.language.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No language specialist loaded.")
        })?;
        lang.flat_logits(input)
    }

    /// Snap an extreme outcome (massive success or failure) for reconstructive memory.
    pub fn snap_extreme(&mut self, outcome: &str) {
        self.extreme_outcomes.push(outcome.to_string());
    }

    pub fn extreme_outcomes(&self) -> &[String] {
        &self.extreme_outcomes
    }

    pub fn attempt(&mut self, task: &str, required_levels: &[u8]) -> Result<String> {
        let wants_language = required_levels.contains(&3);
        let wants_planning = required_levels.contains(&4);

        if wants_planning && !wants_language {
            return Ok("REFUSE: planning requires language prerequisite (hierarchy violation).".into());
        }

        let lang_cost = 15_000u64;
        let plan_cost = 12_000u64;
        let mut activated = Vec::new();

        if wants_language {
            if self.inference_budget.saturating_sub(self.core_reserve) >= lang_cost {
                self.inference_budget -= lang_cost;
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

        if wants_planning && wants_language {
            if self.inference_budget.saturating_sub(self.core_reserve) >= plan_cost {
                self.inference_budget -= plan_cost;
                self.ensure_planning()?;
                if let Some(plan) = &self.planning {
                    activated.push(plan.run(task)?);
                }
            } else {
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

        Ok(format!(
            "Activated. Remaining: {}. Results: {:?}",
            self.inference_budget, activated
        ))
    }
}
