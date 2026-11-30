//! Maslow Gate — persistent specialists, measured experience, safe checkpoint restore

use crate::specialists::{
    language::{LanguageSpecialist, LrStrategy},
    planning::PlanningSpecialist,
    Specialist,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtremeOutcome {
    pub task_type: String,
    pub success: bool,
    pub initial_loss: Option<f64>,
    pub final_loss: Option<f64>,
    pub elapsed_ms: u64,
    pub inference_credits_used: u64,
    pub learning_steps_used: u64,
}

pub struct MaslowGate {
    inference_budget: u64,
    learning_steps_remaining: u64,
    core_reserve: u64,
    language: Option<LanguageSpecialist>,
    planning: Option<PlanningSpecialist>,
    extreme_outcomes: Vec<ExtremeOutcome>,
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

    pub fn extreme_outcomes(&self) -> &[ExtremeOutcome] {
        &self.extreme_outcomes
    }

    /// Further learning is allowed only when the last measured training outcome improved.
    pub fn evidence_allows_further_learning(&self) -> bool {
        match self.extreme_outcomes.last() {
            Some(outcome) if outcome.task_type == "language_training" => outcome.success,
            _ => true,
        }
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

    pub fn train_language(&mut self, strategy: LrStrategy) -> Result<ExtremeOutcome> {
        const TRAINING_STEPS: u64 = 960;
        if !self.evidence_allows_further_learning() {
            anyhow::bail!("Learning refused: last measured outcome did not improve.");
        }
        if self.language.is_none() {
            anyhow::bail!("Language specialist must be activated before training.");
        }
        if self.learning_steps_remaining < TRAINING_STEPS {
            anyhow::bail!(
                "Insufficient learning budget: need {}, remaining {}.",
                TRAINING_STEPS,
                self.learning_steps_remaining
            );
        }
        self.learning_steps_remaining -= TRAINING_STEPS;
        let started = Instant::now();
        let (initial, final_loss) = self
            .language
            .as_mut()
            .unwrap()
            .train_with_strategy_report(strategy)?;
        let outcome = ExtremeOutcome {
            task_type: "language_training".to_string(),
            success: final_loss < initial,
            initial_loss: Some(initial),
            final_loss: Some(final_loss),
            elapsed_ms: started.elapsed().as_millis() as u64,
            inference_credits_used: 0,
            learning_steps_used: TRAINING_STEPS,
        };
        self.extreme_outcomes.push(outcome.clone());
        Ok(outcome)
    }

    pub fn save_experience(&self, path: &Path) -> Result<()> {
        let file = std::fs::File::create(path)?;
        serde_json::to_writer_pretty(file, &self.extreme_outcomes)?;
        Ok(())
    }

    pub fn load_experience(&mut self, path: &Path) -> Result<()> {
        let file = std::fs::File::open(path)?;
        self.extreme_outcomes = serde_json::from_reader(file)?;
        Ok(())
    }

    pub fn save_language_weights(&self, path: &Path) -> Result<()> {
        if let Some(lang) = &self.language {
            lang.save_weights(path)?;
            Ok(())
        } else {
            anyhow::bail!("No language specialist to save.")
        }
    }

    /// Load a checkpoint. On failure, the specialist's previous weights are restored.
    pub fn load_language_weights(&mut self, path: &Path) -> Result<()> {
        self.ensure_language()?;
        let backup = std::env::temp_dir().join(format!(
            "maslow_weight_backup_{}.safetensors",
            std::process::id()
        ));
        if let Some(lang) = &self.language {
            lang.save_weights(&backup)?;
        }
        let loaded = self
            .language
            .as_mut()
            .expect("language specialist exists")
            .load_weights(path);
        if let Err(error) = loaded {
            let message = error.to_string();
            if let Some(lang) = &mut self.language {
                if let Err(restore) = lang.load_weights(&backup) {
                    let _ = std::fs::remove_file(&backup);
                    anyhow::bail!(
                        "checkpoint load failed ({message}); restore also failed: {restore}"
                    );
                }
            }
            let _ = std::fs::remove_file(&backup);
            anyhow::bail!("{message}");
        }
        let _ = std::fs::remove_file(&backup);
        Ok(())
    }

    pub fn language_logits(&self, input: &str) -> Result<Vec<f32>> {
        let lang = self.language.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No language specialist loaded.")
        })?;
        lang.flat_logits(input)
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
