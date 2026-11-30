//! Maslow Gate — experience-guided allocation and staged checkpoint loads

use crate::specialists::{
    language::{self, LanguageSpecialist, LrStrategy},
    planning::PlanningSpecialist,
    Specialist,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

const CHECKPOINT_LOAD_COST: u64 = 2_000;
const LOGIT_PROBE_COST: u64 = 1_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtremeOutcome {
    pub task_type: String,
    #[serde(default)]
    pub corpus_id: String,
    #[serde(default)]
    pub strategy: String,
    pub success: bool,
    pub initial_loss: Option<f64>,
    pub final_loss: Option<f64>,
    #[serde(default)]
    pub held_out_accuracy: Option<f64>,
    #[serde(default)]
    pub validation_loss_before: Option<f64>,
    #[serde(default)]
    pub validation_loss_after: Option<f64>,
    #[serde(default)]
    pub accuracy_before: Option<f64>,
    #[serde(default)]
    pub accuracy_after: Option<f64>,
    #[serde(default)]
    pub improvement_per_step: Option<f64>,
    pub elapsed_ms: u64,
    pub inference_credits_used: u64,
    pub learning_steps_used: u64,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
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

    fn charge(&mut self, cost: u64, action: &str) -> Result<()> {
        let available = self.inference_budget.saturating_sub(self.core_reserve);
        if available < cost {
            anyhow::bail!(
                "REFUSE: insufficient inference budget for {action} (need {cost}, remaining {}, reserve {}).",
                self.inference_budget,
                self.core_reserve
            );
        }
        self.inference_budget -= cost;
        Ok(())
    }

    /// Experience rule only. Does not spend a budget.
    pub fn assess_experience(&self, strategy: &str, corpus_id: &str) -> Result<()> {
        let Some(last) = self.extreme_outcomes.iter().rev().find(|outcome| {
            outcome.task_type == "language_training" && outcome.corpus_id == corpus_id
        }) else {
            return Ok(());
        };

        if !last.success {
            if last.strategy == strategy {
                anyhow::bail!(
                    "REFUSE: previous training failed for strategy {strategy} on corpus {corpus_id}. initial_loss={:?} final_loss={:?}. The same strategy will not be repeated.",
                    last.initial_loss,
                    last.final_loss
                );
            }
            return Ok(());
        }

        let accuracy_after = last.accuracy_after.or(last.held_out_accuracy);
        let accuracy_improved = match (last.accuracy_before, accuracy_after) {
            (Some(before), Some(after)) => after > before,
            _ => false,
        };
        let validation_improved = match (last.validation_loss_before, last.validation_loss_after) {
            (Some(before), Some(after)) => after < before - 1e-6,
            _ => false,
        };
        if accuracy_improved || validation_improved {
            return Ok(());
        }
        anyhow::bail!(
            "REFUSE: training loss improved but validation stagnated on corpus {corpus_id} strategy {}. accuracy_before={:?} accuracy_after={:?} validation_loss_before={:?} validation_loss_after={:?} improvement_per_step={:?}.",
            last.strategy,
            last.accuracy_before,
            accuracy_after,
            last.validation_loss_before,
            last.validation_loss_after,
            last.improvement_per_step
        )
    }

    /// Read-only decision. A refusal does not spend learning steps.
    pub fn learning_decision(&self, requested_steps: u64, strategy: &str, corpus_id: &str) -> Result<()> {
        self.assess_experience(strategy, corpus_id)?;
        if self.learning_steps_remaining < requested_steps {
            anyhow::bail!(
                "REFUSE: insufficient learning budget: need {requested_steps}, remaining {}.",
                self.learning_steps_remaining
            );
        }
        Ok(())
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
        let strategy_name = format!("{strategy:?}");
        self.learning_decision(TRAINING_STEPS, &strategy_name, language::CORPUS_ID)?;
        if self.language.is_none() {
            anyhow::bail!("Language specialist must be activated before training.");
        }
        let (validation_before, accuracy_before) = self
            .language
            .as_ref()
            .unwrap()
            .probe(language::VALIDATION_TEXT)?;
        self.learning_steps_remaining -= TRAINING_STEPS;
        let started = Instant::now();
        let (initial, final_loss, _) = self
            .language
            .as_mut()
            .unwrap()
            .train_with_strategy_report(strategy)?;
        let (validation_after, accuracy_after) = self
            .language
            .as_ref()
            .unwrap()
            .probe(language::VALIDATION_TEXT)?;
        let outcome = ExtremeOutcome {
            task_type: "language_training".to_string(),
            corpus_id: language::CORPUS_ID.to_string(),
            strategy: strategy_name,
            success: final_loss < initial,
            initial_loss: Some(initial),
            final_loss: Some(final_loss),
            held_out_accuracy: Some(accuracy_after),
            validation_loss_before: Some(validation_before),
            validation_loss_after: Some(validation_after),
            accuracy_before: Some(accuracy_before),
            accuracy_after: Some(accuracy_after),
            improvement_per_step: Some((validation_before - validation_after) / TRAINING_STEPS as f64),
            elapsed_ms: started.elapsed().as_millis() as u64,
            inference_credits_used: 0,
            learning_steps_used: TRAINING_STEPS,
            checkpoint_id: None,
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

    pub fn save_language_weights(&mut self, path: &Path) -> Result<()> {
        if self.language.is_none() {
            anyhow::bail!("No language specialist to save.");
        }
        self.language.as_ref().unwrap().save_weights(path)?;
        let id = file_id(path)?;
        if let Some(last) = self
            .extreme_outcomes
            .iter_mut()
            .rev()
            .find(|outcome| outcome.task_type == "language_training")
        {
            last.checkpoint_id = Some(id);
        }
        Ok(())
    }

    /// Spend the load cost, then commit only if the file matches experience and parses.
    pub fn load_language_weights(&mut self, path: &Path) -> Result<()> {
        self.charge(CHECKPOINT_LOAD_COST, "checkpoint load")?;
        if let Some(expected) = self
            .extreme_outcomes
            .iter()
            .rev()
            .find_map(|outcome| outcome.checkpoint_id.clone())
        {
            let actual = file_id(path)?;
            if actual != expected {
                anyhow::bail!(
                    "REFUSE: checkpoint id {actual} does not match experience id {expected}."
                );
            }
        }
        let mut staged = LanguageSpecialist::new()?;
        staged.load_weights(path)?;
        self.language = Some(staged);
        Ok(())
    }

    pub fn language_logits(&mut self, input: &str) -> Result<Vec<f32>> {
        self.charge(LOGIT_PROBE_COST, "logit probe")?;
        let lang = self.language.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No language specialist loaded.")
        })?;
        lang.flat_logits(input)
    }

    #[cfg(test)]
    fn apply_language_weights_direct(&mut self, path: &Path) -> Result<()> {
        self.ensure_language()?;
        self.language
            .as_mut()
            .expect("language specialist exists")
            .load_weights(path)
    }

    /// Test-only. Restores the backup if the direct write or the body fails.
    #[cfg(test)]
    pub(crate) fn with_direct_apply<T>(
        &mut self,
        incoming: &Path,
        body: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let backup: PathBuf = std::env::temp_dir().join(format!(
            "maslow_apply_backup_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        self.save_language_weights(&backup)?;
        if let Err(error) = self.apply_language_weights_direct(incoming) {
            let restored = self.apply_language_weights_direct(&backup);
            let _ = std::fs::remove_file(&backup);
            if let Err(restore) = restored {
                anyhow::bail!("direct apply failed ({error}); restore also failed: {restore}");
            }
            return Err(error);
        }
        let body_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(self)));
        let restored = self.apply_language_weights_direct(&backup);
        let _ = std::fs::remove_file(&backup);
        restored?;
        match body_result {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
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

fn file_id(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in &bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(format!("{hash:016x}:{}", bytes.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::specialists::language::LanguageSpecialist;

    fn mismatches(left: &[f32], right: &[f32]) -> usize {
        left.iter()
            .zip(right)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    }

    #[test]
    fn restore_trained_weights_when_direct_apply_returns_an_error() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        gate.attempt("The sky is", &[3])?;
        let original = std::env::temp_dir().join(format!(
            "maslow_original_{}.safetensors",
            std::process::id()
        ));
        let other = std::env::temp_dir().join(format!(
            "maslow_other_{}.safetensors",
            std::process::id()
        ));
        gate.save_language_weights(&original)?;
        LanguageSpecialist::new()?.save_weights(&other)?;
        gate.load_language_weights(&original)?;
        let before = gate.language_logits("The sky is")?;
        let interrupted = gate.with_direct_apply(&other, |gate| {
            let mid = gate.language_logits("The sky is")?;
            assert!(
                mismatches(&before, &mid) > 0,
                "direct apply did not change the live tensor"
            );
            anyhow::bail!("interrupted after the write");
        });
        assert!(interrupted.is_err(), "the interrupted body should return an error");
        let after = gate.language_logits("The sky is")?;
        assert_eq!(mismatches(&before, &after), 0);
        let _ = std::fs::remove_file(&original);
        let _ = std::fs::remove_file(&other);
        Ok(())
    }
}
