//! Maslow Gate — experience-guided allocation and transactional checkpoints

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
const TRAINING_STEPS: u64 = 960;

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
    #[serde(default)]
    pub validation_predictions: Option<u64>,
    pub elapsed_ms: u64,
    pub inference_credits_used: u64,
    pub learning_steps_used: u64,
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

pub struct MaslowGate {
    inference_budget: u64,
    learning_steps_remaining: u64,
    core_reserve: u64,
    language: Option<LanguageSpecialist>,
    planning: Option<PlanningSpecialist>,
    extreme_outcomes: Vec<ExtremeOutcome>,
    loaded_checkpoint_id: Option<String>,
    fail_training: bool,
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
            loaded_checkpoint_id: None,
            fail_training: false,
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

    #[cfg(test)]
    pub(crate) fn fail_next_training(&mut self) {
        self.fail_training = true;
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

    /// The latest attempt of this strategy on this corpus. A failed strategy stays refused
    /// even if a later, different strategy succeeded.
    pub fn assess_experience(&self, strategy: &str, corpus_id: &str) -> Result<()> {
        let Some(last) = self.extreme_outcomes.iter().rev().find(|outcome| {
            outcome.task_type == "language_training"
                && outcome.corpus_id == corpus_id
                && outcome.strategy == strategy
        }) else {
            return Ok(());
        };

        if !last.success {
            anyhow::bail!(
                "REFUSE: previous training failed for strategy {strategy} on corpus {corpus_id}. initial_loss={:?} final_loss={:?} note={:?}. The same strategy will not be repeated.",
                last.initial_loss,
                last.final_loss,
                last.note
            );
        }
        if !validation_moved(last) {
            anyhow::bail!(
                "REFUSE: training loss improved but validation stagnated on corpus {corpus_id} strategy {}. accuracy_before={:?} accuracy_after={:?} validation_loss_before={:?} validation_loss_after={:?} improvement_per_step={:?}.",
                last.strategy,
                last.accuracy_before,
                last.accuracy_after.or(last.held_out_accuracy),
                last.validation_loss_before,
                last.validation_loss_after,
                last.improvement_per_step
            );
        }
        Ok(())
    }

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

    fn write_weights(&self, path: &Path) -> Result<()> {
        let lang = self.language.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No language specialist to save.")
        })?;
        lang.save_weights(path)?;
        Ok(())
    }

    fn restore_weights(&mut self, path: &Path) -> Result<()> {
        let lang = self.language.as_mut().ok_or_else(|| {
            anyhow::anyhow!("No language specialist to restore.")
        })?;
        lang.load_weights(path)?;
        Ok(())
    }

    /// Success means the validation set improved. A failed or non-improving attempt
    /// restores the pre-cycle weights and still records the spent steps.
    pub fn train_language(&mut self, strategy: LrStrategy) -> Result<ExtremeOutcome> {
        let strategy_name = format!("{strategy:?}");
        self.learning_decision(TRAINING_STEPS, &strategy_name, language::CORPUS_ID)?;
        if self.language.is_none() {
            anyhow::bail!("Language specialist must be activated before training.");
        }
        let backup = std::env::temp_dir().join(format!(
            "maslow_cycle_backup_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        self.write_weights(&backup)?;
        let (validation_before, accuracy_before, predictions) = self
            .language
            .as_ref()
            .unwrap()
            .probe_validation()?;
        let inference_before = self.inference_budget;
        self.learning_steps_remaining -= TRAINING_STEPS;
        let started = Instant::now();
        let interrupted = self.fail_training;
        self.fail_training = false;
        let trained = if interrupted {
            Err(anyhow::anyhow!("interrupted training"))
        } else {
            self.language
                .as_mut()
                .unwrap()
                .train_with_strategy_report(strategy)
        };
        let elapsed_ms = started.elapsed().as_millis() as u64;

        let outcome = match trained {
            Err(error) => {
                self.restore_weights(&backup)?;
                ExtremeOutcome {
                    task_type: "language_training".to_string(),
                    corpus_id: language::CORPUS_ID.to_string(),
                    strategy: strategy_name,
                    success: false,
                    initial_loss: None,
                    final_loss: None,
                    held_out_accuracy: None,
                    validation_loss_before: Some(validation_before),
                    validation_loss_after: None,
                    accuracy_before: Some(accuracy_before),
                    accuracy_after: None,
                    improvement_per_step: None,
                    validation_predictions: Some(predictions as u64),
                    elapsed_ms,
                    inference_credits_used: inference_before.saturating_sub(self.inference_budget),
                    learning_steps_used: TRAINING_STEPS,
                    checkpoint_id: self.loaded_checkpoint_id.clone(),
                    note: Some(error.to_string()),
                }
            }
            Ok((initial, final_loss, _)) => {
                let (validation_after, accuracy_after, predictions_after) = self
                    .language
                    .as_ref()
                    .unwrap()
                    .probe_validation()?;
                let improved = validation_after < validation_before - 1e-6
                    || accuracy_after > accuracy_before;
                if !improved {
                    self.restore_weights(&backup)?;
                }
                ExtremeOutcome {
                    task_type: "language_training".to_string(),
                    corpus_id: language::CORPUS_ID.to_string(),
                    strategy: strategy_name,
                    success: improved,
                    initial_loss: Some(initial),
                    final_loss: Some(final_loss),
                    held_out_accuracy: Some(accuracy_after),
                    validation_loss_before: Some(validation_before),
                    validation_loss_after: Some(validation_after),
                    accuracy_before: Some(accuracy_before),
                    accuracy_after: Some(accuracy_after),
                    improvement_per_step: Some(
                        (validation_before - validation_after) / TRAINING_STEPS as f64,
                    ),
                    validation_predictions: Some(predictions_after as u64),
                    elapsed_ms,
                    inference_credits_used: inference_before.saturating_sub(self.inference_budget),
                    learning_steps_used: TRAINING_STEPS,
                    checkpoint_id: if improved {
                        None
                    } else {
                        self.loaded_checkpoint_id.clone()
                    },
                    note: if improved {
                        None
                    } else {
                        Some("validation did not improve; checkpoint preserved".to_string())
                    },
                }
            }
        };
        let _ = std::fs::remove_file(&backup);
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
        let records: Vec<ExtremeOutcome> = serde_json::from_reader(file)?;
        let loaded = self.loaded_checkpoint_id.clone();
        if let Some(loaded) = loaded {
            if let Some(expected) = records.iter().rev().find_map(|outcome| outcome.checkpoint_id.clone()) {
                if loaded != expected {
                    self.language = None;
                    self.loaded_checkpoint_id = None;
                    anyhow::bail!(
                        "REFUSE: loaded checkpoint {loaded} does not match experience id {expected}. Specialist unloaded."
                    );
                }
            }
        }
        self.extreme_outcomes = records;
        Ok(())
    }

    pub fn save_language_weights(&mut self, path: &Path) -> Result<()> {
        self.write_weights(path)?;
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

    /// Write the weights and the experience record together. If the experience
    /// replace fails, the previous weights file is put back.
    pub fn commit_checkpoint(&mut self, weights: &Path, experience: &Path) -> Result<()> {
        let weights_tmp = sibling(weights, ".tmp");
        let experience_tmp = sibling(experience, ".tmp");
        self.write_weights(&weights_tmp)?;
        let id = file_id(&weights_tmp)?;
        if let Some(last) = self.extreme_outcomes.iter_mut().rev().find(|outcome| {
            outcome.task_type == "language_training"
        }) {
            last.checkpoint_id = Some(id.clone());
        }
        {
            let file = std::fs::File::create(&experience_tmp)?;
            serde_json::to_writer_pretty(file, &self.extreme_outcomes)?;
        }
        let weights_bak = stage_replace(&weights_tmp, weights)?;
        if let Err(error) = stage_replace(&experience_tmp, experience) {
            if let Some(bak) = weights_bak {
                let _ = std::fs::remove_file(weights);
                let _ = std::fs::rename(&bak, weights);
            }
            return Err(error);
        }
        if let Some(bak) = weights_bak {
            let _ = std::fs::remove_file(bak);
        }
        let experience_bak = sibling(experience, ".bak");
        let _ = std::fs::remove_file(experience_bak);
        self.loaded_checkpoint_id = Some(id);
        Ok(())
    }

    /// Record the new experience without replacing the weights file.
    pub fn record_experience_keeping_checkpoint(&mut self, experience: &Path) -> Result<()> {
        if let Some(last) = self.extreme_outcomes.iter_mut().rev().find(|outcome| {
            outcome.task_type == "language_training" && outcome.checkpoint_id.is_none()
        }) {
            last.checkpoint_id = self.loaded_checkpoint_id.clone();
        }
        let tmp = sibling(experience, ".tmp");
        {
            let file = std::fs::File::create(&tmp)?;
            serde_json::to_writer_pretty(file, &self.extreme_outcomes)?;
        }
        let bak = stage_replace(&tmp, experience)?;
        if let Some(bak) = bak {
            let _ = std::fs::remove_file(bak);
        }
        Ok(())
    }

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
        let id = file_id(path)?;
        self.language = Some(staged);
        self.loaded_checkpoint_id = Some(id);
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

    #[cfg(test)]
    pub(crate) fn with_direct_apply(
        &mut self,
        incoming: &Path,
        body: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let backup = std::env::temp_dir().join(format!(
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

fn validation_moved(outcome: &ExtremeOutcome) -> bool {
    let accuracy_after = outcome.accuracy_after.or(outcome.held_out_accuracy);
    let accuracy_improved = matches!(
        (outcome.accuracy_before, accuracy_after),
        (Some(before), Some(after)) if after > before
    );
    let loss_improved = matches!(
        (outcome.validation_loss_before, outcome.validation_loss_after),
        (Some(before), Some(after)) if after < before - 1e-6
    );
    accuracy_improved || loss_improved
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

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

/// Move `tmp` onto `dest`. Returns the backup of the previous `dest`, if there was one.
fn stage_replace(tmp: &Path, dest: &Path) -> Result<Option<PathBuf>> {
    if dest.exists() {
        let bak = sibling(dest, ".bak");
        let _ = std::fs::remove_file(&bak);
        std::fs::rename(dest, &bak)?;
        if let Err(error) = std::fs::rename(tmp, dest) {
            let _ = std::fs::rename(&bak, dest);
            return Err(error.into());
        }
        Ok(Some(bak))
    } else {
        std::fs::rename(tmp, dest)?;
        Ok(None)
    }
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

    #[test]
    fn record_failure_and_restore_weights_when_training_is_interrupted() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 960);
        gate.attempt("The sky is", &[3])?;
        let before = gate.language_logits("The sky is")?;
        gate.fail_next_training();
        let outcome = gate.train_language(LrStrategy::Constant)?;
        assert!(!outcome.success);
        assert_eq!(outcome.note.as_deref(), Some("interrupted training"));
        assert_eq!(outcome.learning_steps_used, 960);
        assert_eq!(gate.remaining_learning_steps(), 0);
        let after = gate.language_logits("The sky is")?;
        assert_eq!(mismatches(&before, &after), 0);
        Ok(())
    }
}
