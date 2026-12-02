//! Maslow Gate — eligibility before allocation, then unload.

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
const LANGUAGE_ACTIVATION_COST: u64 = 15_000;
const PLANNING_ACTIVATION_COST: u64 = 12_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialistPhase {
    Dormant,
    Eligible,
    Loading,
    Active,
    Learning,
    Persisting,
    Unloading,
}

impl std::fmt::Display for SpecialistPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Dormant => "dormant",
            Self::Eligible => "eligible",
            Self::Loading => "loading",
            Self::Active => "active",
            Self::Learning => "learning",
            Self::Persisting => "persisting",
            Self::Unloading => "unloading",
        };
        f.write_str(name)
    }
}

/// Metadata only. Neural weights stay out of this record.
#[derive(Clone, Debug)]
pub struct SpecialistMeta {
    pub name: &'static str,
    pub level: u8,
    pub prerequisites: &'static [u8],
    pub checkpoint: Option<PathBuf>,
    pub parameter_estimate: usize,
    pub activation_cost: u64,
    pub phase: SpecialistPhase,
}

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
    /// Training-set accuracy. Not used to authorize another attempt.
    #[serde(default)]
    pub train_accuracy_before: Option<f64>,
    #[serde(default)]
    pub train_accuracy_after: Option<f64>,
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
    fail_next_language: bool,
    language_constructions: u64,
    language_restores: u64,
    language_forwards: u64,
    peak_language_parameters: usize,
    language_meta: SpecialistMeta,
    planning_meta: SpecialistMeta,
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
            fail_next_language: false,
            language_constructions: 0,
            language_restores: 0,
            language_forwards: 0,
            peak_language_parameters: 0,
            language_meta: SpecialistMeta {
                name: "language",
                level: 3,
                prerequisites: &[],
                checkpoint: None,
                parameter_estimate: 0,
                activation_cost: LANGUAGE_ACTIVATION_COST,
                phase: SpecialistPhase::Dormant,
            },
            planning_meta: SpecialistMeta {
                name: "planning",
                level: 4,
                prerequisites: &[3],
                checkpoint: None,
                parameter_estimate: 0,
                activation_cost: PLANNING_ACTIVATION_COST,
                phase: SpecialistPhase::Dormant,
            },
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

    pub fn registry(&self) -> [&SpecialistMeta; 2] {
        [&self.language_meta, &self.planning_meta]
    }

    pub fn language_phase(&self) -> SpecialistPhase {
        self.language_meta.phase
    }

    pub fn active_language_parameters(&self) -> usize {
        if let Some(lang) = &self.language {
            return lang.parameter_count();
        }
        if self.language_meta.phase == SpecialistPhase::Active {
            self.language_meta.parameter_estimate
        } else {
            0
        }
    }

    pub fn active_weight_bytes(&self) -> usize {
        self.active_language_parameters() * std::mem::size_of::<f32>()
    }

    /// Experience stays on the gate. The registry only names which records belong to a specialist.
    pub fn experience_for<'a>(&'a self, name: &str) -> Vec<&'a ExtremeOutcome> {
        let task = match name {
            "language" => "language_training",
            _ => return Vec::new(),
        };
        self.extreme_outcomes.iter().filter(|outcome| outcome.task_type == task).collect()
    }

    /// Construct language and keep it. This is a fresh specialist, not a checkpoint reload.
    pub fn spawn_language(&mut self) -> Result<()> {
        if self.language.is_some() {
            self.language_meta.phase = SpecialistPhase::Active;
            return Ok(());
        }
        if self.inference_budget.saturating_sub(self.core_reserve) < LANGUAGE_ACTIVATION_COST {
            anyhow::bail!(
                "REFUSE: insufficient budget for language (need {}, remaining {}).",
                LANGUAGE_ACTIVATION_COST, self.inference_budget
            );
        }
        self.language_meta.phase = SpecialistPhase::Eligible;
        self.inference_budget -= LANGUAGE_ACTIVATION_COST;
        self.language_meta.phase = SpecialistPhase::Loading;
        if let Err(error) = self.ensure_language() {
            self.language_meta.phase = SpecialistPhase::Dormant;
            return Err(error);
        }
        self.language_constructions += 1;
        self.language_meta.parameter_estimate = self.active_language_parameters();
        self.language_meta.phase = SpecialistPhase::Active;
        Ok(())
    }

    /// Reload the registered checkpoint when one exists. Construct a new specialist only if it does not.
    fn activate_language(&mut self) -> Result<()> {
        if self.language.is_some() {
            self.language_meta.phase = SpecialistPhase::Active;
            return Ok(());
        }
        self.language_meta.phase = SpecialistPhase::Eligible;
        if let Some(path) = self.language_meta.checkpoint.clone() {
            self.load_language_weights(&path)?;
            return Ok(());
        }
        self.spawn_language()
    }

    pub fn run_language(&mut self, task: &str) -> Result<String> {
        if self.language.is_none() {
            anyhow::bail!("REFUSE: language specialist is dormant.");
        }
        self.charge(LOGIT_PROBE_COST, "language forward")?;
        self.language.as_ref().expect("language is active").run(task)
    }

    /// Drop the live specialist. The checkpoint path in the registry is kept.
    pub fn release_language(&mut self) {
        self.language_meta.phase = SpecialistPhase::Unloading;
        self.planning_meta.phase = SpecialistPhase::Unloading;
        self.language = None;
        self.planning = None;
        self.language_meta.phase = SpecialistPhase::Dormant;
        self.planning_meta.phase = SpecialistPhase::Dormant;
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

    /// Authorize the registered language checkpoint for one unresolved sentence.
    /// A missing checkpoint is a refusal. This does not construct a fresh model.
    pub fn authorize_reader(&mut self) -> Result<()> {
        if self.language_phase() != SpecialistPhase::Dormant {
            anyhow::bail!("REFUSE: language specialist is not dormant");
        }
        let Some(path) = self.language_meta.checkpoint.clone() else {
            anyhow::bail!("REFUSE: no trained specialist is registered");
        };
        self.load_language_weights(&path)
    }

    pub fn register_language_checkpoint(&mut self, path: &Path) -> Result<()> {
        if !path.is_file() {
            anyhow::bail!("REFUSE: no trained specialist is registered");
        }
        self.language_meta.checkpoint = Some(path.to_path_buf());
        self.language_meta.activation_cost = CHECKPOINT_LOAD_COST;
        Ok(())
    }

    pub fn language_constructions(&self) -> u64 {
        self.language_constructions
    }

    pub fn language_forwards(&self) -> u64 {
        self.language_forwards
    }

    pub fn peak_language_parameters(&self) -> usize {
        self.peak_language_parameters
    }

    pub fn peak_weight_bytes(&self) -> usize {
        self.peak_language_parameters * std::mem::size_of::<f32>()
    }

    /// The next language attempt loads, then fails before the forward. `attempt` still unloads.
    pub fn fail_next_language(&mut self) {
        self.fail_next_language = true;
    }

    pub fn language_restores(&self) -> u64 {
        self.language_restores
    }

    /// Authorize the seeded arithmetic executor. This does not load a neural specialist.
    pub fn authorize_executor(&mut self) -> Result<()> {
        if self.active_language_parameters() != 0 {
            anyhow::bail!("REFUSE: language specialist is resident; executor authorization refused.");
        }
        self.charge(50, "arithmetic executor")
    }

    /// Authorize one compiler read. This does not construct the sky-corpus language specialist.
    pub fn authorize_compiler(&mut self, checkpoint_load: bool) -> Result<()> {
        if self.active_language_parameters() != 0 {
            anyhow::bail!("REFUSE: language specialist is resident; compiler authorization refused.");
        }
        if checkpoint_load {
            self.charge(CHECKPOINT_LOAD_COST, "compiler checkpoint")?;
        }
        self.charge(LOGIT_PROBE_COST, "compiler forward")
    }

    fn language_request_cost(&self) -> u64 {
        if self.language.is_some() {
            LOGIT_PROBE_COST
        } else {
            self.language_meta.activation_cost + LOGIT_PROBE_COST
        }
    }

    fn remember_language_checkpoint(&mut self, path: &Path) {
        self.language_meta.checkpoint = Some(path.to_path_buf());
        self.language_meta.activation_cost = CHECKPOINT_LOAD_COST;
        let live = self.active_language_parameters();
        if live > 0 {
            self.language_meta.parameter_estimate = live;
        }
    }

    fn forget_language_checkpoint(&mut self) {
        self.language = None;
        self.loaded_checkpoint_id = None;
        self.language_meta.checkpoint = None;
        self.language_meta.parameter_estimate = 0;
        self.language_meta.activation_cost = LANGUAGE_ACTIVATION_COST;
        self.language_meta.phase = SpecialistPhase::Dormant;
    }

    /// A failed lesson is recorded and its steps stay spent. It does not forbid another lesson.
    /// A successful lesson whose validation did not move is not repeated.
    /// Acting on a checkpoint still requires a successful commitment.
    pub fn assess_experience(&self, strategy: &str, corpus_id: &str) -> Result<()> {
        let Some(last) = self.extreme_outcomes.iter().rev().find(|outcome| {
            outcome.corpus_id == corpus_id
                && outcome.strategy == strategy
                && matches!(outcome.task_type.as_str(), "language_training" | "reader_training")
        }) else {
            return Ok(());
        };

        if last.success && validation_claimed(last) && !validation_moved(last) {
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

    pub fn train_language(&mut self, strategy: LrStrategy) -> Result<ExtremeOutcome> {
        let strategy_name = format!("{strategy:?}");
        self.learning_decision(TRAINING_STEPS, &strategy_name, language::CORPUS_ID)?;
        if self.language.is_none() {
            anyhow::bail!("Language specialist must be activated before training.");
        }
        self.language_meta.phase = SpecialistPhase::Learning;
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
                    train_accuracy_before: None,
                    train_accuracy_after: None,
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
                    train_accuracy_before: None,
                    train_accuracy_after: None,
                }
            }
        };
        let _ = std::fs::remove_file(&backup);
        self.extreme_outcomes.push(outcome.clone());
        self.language_meta.phase = SpecialistPhase::Active;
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
                    self.forget_language_checkpoint();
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
        self.remember_language_checkpoint(path);
        Ok(())
    }

    pub fn commit_checkpoint(&mut self, weights: &Path, experience: &Path) -> Result<()> {
        self.language_meta.phase = SpecialistPhase::Persisting;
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
            self.language_meta.phase = SpecialistPhase::Active;
            return Err(error);
        }
        if let Some(bak) = weights_bak {
            let _ = std::fs::remove_file(bak);
        }
        let experience_bak = sibling(experience, ".bak");
        let _ = std::fs::remove_file(experience_bak);
        self.loaded_checkpoint_id = Some(id);
        self.remember_language_checkpoint(weights);
        self.language_meta.phase = SpecialistPhase::Active;
        Ok(())
    }

    /// Commit a checkpoint that was already written and validated.
    /// The final path is replaced only together with its experience record.
    /// A failure rolls the previous checkpoint back. This does not construct a specialist.
    pub fn commit_acquired(&mut self, weights_tmp: &Path, weights: &Path, experience: &Path, mut outcome: ExtremeOutcome) -> Result<()> {
        self.language_meta.phase = SpecialistPhase::Persisting;
        let id = match file_id(weights_tmp) {
            Ok(id) => id,
            Err(error) => {
                self.language_meta.phase = SpecialistPhase::Dormant;
                return Err(error);
            }
        };
        outcome.checkpoint_id = Some(id.clone());
        self.extreme_outcomes.push(outcome);
        let experience_tmp = sibling(experience, ".tmp");
        if let Err(error) = (|| -> Result<()> {
            let file = std::fs::File::create(&experience_tmp)?;
            serde_json::to_writer_pretty(file, &self.extreme_outcomes)?;
            Ok(())
        })() {
            self.extreme_outcomes.pop();
            self.language_meta.phase = SpecialistPhase::Dormant;
            let _ = std::fs::remove_file(&experience_tmp);
            return Err(error);
        }
        let weights_bak = match stage_replace(weights_tmp, weights) {
            Ok(bak) => bak,
            Err(error) => {
                self.extreme_outcomes.pop();
                self.language_meta.phase = SpecialistPhase::Dormant;
                let _ = std::fs::remove_file(&experience_tmp);
                return Err(error);
            }
        };
        if let Err(error) = stage_replace(&experience_tmp, experience) {
            if let Some(bak) = &weights_bak {
                let _ = std::fs::remove_file(weights);
                let _ = std::fs::rename(bak, weights);
            }
            self.extreme_outcomes.pop();
            self.language_meta.phase = SpecialistPhase::Dormant;
            return Err(error);
        }
        if let Some(bak) = weights_bak {
            let _ = std::fs::remove_file(bak);
        }
        let _ = std::fs::remove_file(sibling(experience, ".bak"));
        self.loaded_checkpoint_id = Some(id);
        self.remember_language_checkpoint(weights);
        self.language_meta.parameter_estimate = 0;
        self.language_meta.phase = SpecialistPhase::Dormant;
        Ok(())
    }

    /// Inference uses the latest successful checkpoint for this task and corpus.
    /// A later failed attempt does not hide that checkpoint. It only blocks another try.
    /// This reads the checkpoint bytes to identify them. Structural recall must not call it.
    pub fn matching_commitment(&self, path: &Path, task: &str, corpus: &str) -> Result<()> {
        let Some(outcome) = self.extreme_outcomes.iter().rev().find(|outcome| {
            outcome.task_type == task && outcome.corpus_id == corpus && outcome.success && outcome.checkpoint_id.is_some()
        }) else {
            anyhow::bail!("REFUSE: training has no committed checkpoint");
        };
        if !outcome.success {
            anyhow::bail!("REFUSE: the committed training did not succeed");
        }
        let Some(expected) = outcome.checkpoint_id.as_deref() else {
            anyhow::bail!("REFUSE: the committed training has no checkpoint id");
        };
        let actual = file_id(path)?;
        if actual != expected {
            anyhow::bail!("REFUSE: checkpoint id {actual} does not match experience id {expected}.");
        }
        Ok(())
    }

    /// Count one authorized restore. This does not construct a language specialist.
    pub fn begin_reader(&mut self, path: &Path, parameters: usize) -> Result<()> {
        if self.language.is_some() {
            anyhow::bail!("REFUSE: a language specialist is already resident");
        }
        if self.language_meta.phase != SpecialistPhase::Dormant {
            anyhow::bail!("REFUSE: language specialist is not dormant");
        }
        self.language_meta.phase = SpecialistPhase::Loading;
        if let Err(error) = self.charge(CHECKPOINT_LOAD_COST, "reader checkpoint") {
            self.language_meta.phase = SpecialistPhase::Dormant;
            return Err(error);
        }
        self.language_restores += 1;
        self.language_meta.parameter_estimate = parameters;
        self.remember_language_checkpoint(path);
        self.language_meta.phase = SpecialistPhase::Active;
        Ok(())
    }

    /// One local reading is a checkpoint load plus two backbone passes.
    /// This does not allocate a model and does not open a file.
    pub fn authorize_local_reader(&self) -> Result<()> {
        if self.language.is_some() || self.language_meta.phase != SpecialistPhase::Dormant {
            anyhow::bail!("REFUSE: language specialist is not dormant");
        }
        let cost = CHECKPOINT_LOAD_COST + 2 * LOGIT_PROBE_COST;
        let available = self.inference_budget.saturating_sub(self.core_reserve);
        if available < cost {
            anyhow::bail!(
                "REFUSE: insufficient inference budget for local reader (need {cost}, remaining {}, reserve {}).",
                self.inference_budget,
                self.core_reserve
            );
        }
        Ok(())
    }

    /// One reader load plus one forward must fit before any checkpoint byte is read.
    /// This does not allocate a model and does not open a file.
    pub fn authorize_reader_budget(&self) -> Result<()> {
        if self.language.is_some() || self.language_meta.phase != SpecialistPhase::Dormant {
            anyhow::bail!("REFUSE: language specialist is not dormant");
        }
        let cost = CHECKPOINT_LOAD_COST + LOGIT_PROBE_COST;
        let available = self.inference_budget.saturating_sub(self.core_reserve);
        if available < cost {
            anyhow::bail!(
                "REFUSE: insufficient inference budget for reader (need {cost}, remaining {}, reserve {}).",
                self.inference_budget,
                self.core_reserve
            );
        }
        Ok(())
    }

    /// The load was already authorized. This charges the forward, not a second identity check.
    pub fn charge_reader_forward(&mut self) -> Result<()> {
        if self.language_meta.phase != SpecialistPhase::Active {
            anyhow::bail!("REFUSE: reader forward was not authorized");
        }
        self.charge(LOGIT_PROBE_COST, "reader forward")
    }

    /// Spend steps that `learning_decision` already allowed.
    /// A failed attempt spends the steps it actually ran. It does not keep weights.
    pub fn spend_learning_steps(&mut self, used: u64) -> Result<()> {
        if self.learning_steps_remaining < used {
            anyhow::bail!(
                "REFUSE: insufficient learning budget: need {used}, remaining {}.",
                self.learning_steps_remaining
            );
        }
        self.learning_steps_remaining -= used;
        Ok(())
    }

    /// Keep a failed reader attempt in the experience file and spend its steps.
    /// The accepted checkpoint, if one already exists, is not replaced.
    pub fn record_failed_reader(&mut self, experience: &Path, outcome: ExtremeOutcome) -> Result<()> {
        if outcome.success || outcome.checkpoint_id.is_some() {
            anyhow::bail!("REFUSE: a failed training record cannot keep a checkpoint");
        }
        if outcome.task_type != "reader_training" {
            anyhow::bail!("REFUSE: a failed reader record must name the reader");
        }
        let used = outcome.learning_steps_used;
        self.spend_learning_steps(used)?;
        self.extreme_outcomes.push(outcome);
        let tmp = sibling(experience, ".tmp");
        if let Err(error) = (|| -> Result<()> {
            let file = std::fs::File::create(&tmp)?;
            serde_json::to_writer_pretty(file, &self.extreme_outcomes)?;
            Ok(())
        })() {
            self.extreme_outcomes.pop();
            self.learning_steps_remaining += used;
            let _ = std::fs::remove_file(&tmp);
            return Err(error);
        }
        if let Err(error) = stage_replace(&tmp, experience) {
            self.extreme_outcomes.pop();
            self.learning_steps_remaining += used;
            return Err(error);
        }
        let _ = std::fs::remove_file(sibling(experience, ".bak"));
        Ok(())
    }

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
        self.language_meta.phase = SpecialistPhase::Loading;
        self.charge(CHECKPOINT_LOAD_COST, "checkpoint load")?;
        if let Some(expected) = self
            .extreme_outcomes
            .iter()
            .rev()
            .find_map(|outcome| outcome.checkpoint_id.clone())
        {
            let actual = match file_id(path) {
                Ok(id) => id,
                Err(error) => {
                    self.restore_phase_after_failed_load();
                    return Err(error);
                }
            };
            if actual != expected {
                self.restore_phase_after_failed_load();
                anyhow::bail!(
                    "REFUSE: checkpoint id {actual} does not match experience id {expected}."
                );
            }
        }
        let mut staged = match LanguageSpecialist::new() {
            Ok(specialist) => specialist,
            Err(error) => {
                self.restore_phase_after_failed_load();
                return Err(error);
            }
        };
        if let Err(error) = staged.load_weights(path) {
            self.restore_phase_after_failed_load();
            return Err(error);
        }
        let id = match file_id(path) {
            Ok(id) => id,
            Err(error) => {
                self.restore_phase_after_failed_load();
                return Err(error);
            }
        };
        self.language = Some(staged);
        self.loaded_checkpoint_id = Some(id);
        self.language_restores += 1;
        self.remember_language_checkpoint(path);
        self.language_meta.phase = SpecialistPhase::Active;
        Ok(())
    }

    fn restore_phase_after_failed_load(&mut self) {
        self.language_meta.phase = if self.language.is_some() {
            SpecialistPhase::Active
        } else {
            SpecialistPhase::Dormant
        };
    }

    pub fn language_logits(&mut self, input: &str) -> Result<Vec<f32>> {
        if self.language.is_none() {
            anyhow::bail!("REFUSE: language specialist is dormant.");
        }
        self.charge(LOGIT_PROBE_COST, "logit probe")?;
        let lang = self.language.as_ref().expect("language is active");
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
        let result = self.attempt_held(task, required_levels);
        self.release_language();
        result
    }

    fn attempt_held(&mut self, task: &str, required_levels: &[u8]) -> Result<String> {
        let wants_language = required_levels.contains(&3);
        let wants_planning = required_levels.contains(&4);

        if wants_planning && !wants_language {
            return Ok("REFUSE: planning requires language prerequisite (hierarchy violation).".into());
        }

        let mut activated = Vec::new();

        if wants_language {
            let cost = self.language_request_cost();
            if self.inference_budget.saturating_sub(self.core_reserve) < cost {
                self.language_meta.phase = SpecialistPhase::Dormant;
                return Ok(format!(
                    "REFUSE: insufficient budget for language (need {}, remaining {}).",
                    cost, self.inference_budget
                ));
            }
            self.activate_language()?;
            let live = self.active_language_parameters();
            if live > self.peak_language_parameters {
                self.peak_language_parameters = live;
            }
            if self.fail_next_language {
                self.fail_next_language = false;
                anyhow::bail!("language forward failed");
            }
            self.charge(LOGIT_PROBE_COST, "language forward")?;
            if let Some(lang) = &self.language {
                activated.push(lang.run(task)?);
                self.language_forwards += 1;
            }
        }

        if wants_planning && wants_language {
            self.planning_meta.phase = SpecialistPhase::Eligible;
            if self.inference_budget.saturating_sub(self.core_reserve) >= PLANNING_ACTIVATION_COST {
                self.inference_budget -= PLANNING_ACTIVATION_COST;
                self.planning_meta.phase = SpecialistPhase::Loading;
                self.ensure_planning()?;
                self.planning_meta.phase = SpecialistPhase::Active;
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

fn validation_claimed(outcome: &ExtremeOutcome) -> bool {
    (outcome.accuracy_before.is_some() && outcome.accuracy_after.is_some())
        || (outcome.validation_loss_before.is_some() && outcome.validation_loss_after.is_some())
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

/// Active-parameter residual. A charge that does not fit is refused.
/// The count is never allowed to wrap below zero.
#[derive(Clone, Debug)]
pub struct ActiveResidual {
    cap: usize,
    active: usize,
    peak: usize,
    refused: u64,
    negative: bool,
}

impl ActiveResidual {
    pub fn new(cap: usize) -> Self {
        Self { cap, active: 0, peak: 0, refused: 0, negative: false }
    }

    pub fn charge(&mut self, parameters: usize) -> bool {
        if self.active.saturating_add(parameters) > self.cap {
            self.refused += 1;
            return false;
        }
        self.active += parameters;
        if self.active > self.peak {
            self.peak = self.active;
        }
        true
    }

    pub fn release(&mut self, parameters: usize) {
        if parameters > self.active {
            self.negative = true;
            self.active = 0;
            return;
        }
        self.active -= parameters;
    }

    pub fn active(&self) -> usize {
        self.active
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn went_negative(&self) -> bool {
        self.negative
    }
}

#[cfg(test)]
fn next_byte(logits: &[f32], seq: usize) -> u8 {
    let start = (seq - 1) * 256;
    let row = &logits[start..start + 256];
    let mut best_index = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (index, value) in row.iter().enumerate() {
        if *value > best {
            best = *value;
            best_index = index;
        }
    }
    best_index as u8
}

#[cfg(test)]
fn byte_from_attempt(message: &str) -> Option<u8> {
    let rest = message.rsplit("next-byte ").next()?;
    let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    digits.parse().ok()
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
        gate.spawn_language()?;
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
            assert!(mismatches(&before, &mid) > 0, "direct apply did not change the live tensor");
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
        gate.spawn_language()?;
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

    #[test]
    fn attempt_releases_the_specialist() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        let message = gate.attempt("The sky is", &[3])?;
        assert!(message.contains("Activated"), "{message}");
        assert_eq!(gate.active_language_parameters(), 0);
        assert_eq!(gate.language_phase(), SpecialistPhase::Dormant);
        let refused = gate.language_logits("The sky is").unwrap_err().to_string();
        assert!(refused.contains("dormant"), "{refused}");
        Ok(())
    }

    #[test]
    fn unloading_drops_parameters_and_reload_matches() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        gate.spawn_language()?;
        let params = gate.active_language_parameters();
        assert_eq!(params, 84_800, "live varmap parameter count");
        let path = std::env::temp_dir().join(format!("maslow_dormant_{}.safetensors", std::process::id()));
        gate.save_language_weights(&path)?;
        let before = gate.language_logits("The sky is")?;
        gate.release_language();
        assert_eq!(gate.active_language_parameters(), 0);
        assert_eq!(gate.active_weight_bytes(), 0);
        assert_eq!(gate.language_phase(), SpecialistPhase::Dormant);
        assert_eq!(gate.registry()[0].parameter_estimate, params);
        gate.load_language_weights(&path)?;
        assert_eq!(gate.active_language_parameters(), params);
        let after = gate.language_logits("The sky is")?;
        assert_eq!(mismatches(&before, &after), 0);
        gate.release_language();
        assert_eq!(gate.active_language_parameters(), 0);
        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn attempt_reloads_the_registered_checkpoint() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        gate.spawn_language()?;
        let path = std::env::temp_dir().join(format!("maslow_attempt_{}.safetensors", std::process::id()));
        gate.save_language_weights(&path)?;
        let before = gate.language_logits("The sky is")?;
        let expected = next_byte(&before, "The sky is".len());
        gate.release_language();
        assert_eq!(gate.active_language_parameters(), 0);
        assert!(gate.registry()[0].checkpoint.is_some());
        assert_eq!(gate.registry()[1].phase, SpecialistPhase::Dormant);
        let message = gate.attempt("The sky is", &[3])?;
        assert_eq!(
            byte_from_attempt(&message),
            Some(expected),
            "ordinary request did not use the checkpoint: {message}"
        );
        assert_eq!(gate.active_language_parameters(), 0);
        assert_eq!(gate.registry()[1].phase, SpecialistPhase::Dormant);
        gate.activate_language()?;
        let after = gate.language_logits("The sky is")?;
        assert_eq!(mismatches(&before, &after), 0);
        gate.release_language();
        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_nonprinting_byte_is_compared_as_a_number() {
        let byte = 0x8du8;
        let old_inner = format!("Byte-level transformer: 'The sky is' → next-byte {:?}", byte as char);
        let old_message = format!("Activated. Remaining: 81000. Results: {:?}", vec![old_inner]);
        let needle = format!("{:?}", byte as char);
        assert!(!old_message.contains(&needle), "double Debug hides {needle}: {old_message}");
        let inner = format!("Byte-level transformer: 'The sky is' → next-byte {byte}");
        let message = format!("Activated. Remaining: 81000. Results: {:?}", vec![inner]);
        assert_eq!(byte_from_attempt(&message), Some(byte));
    }

    #[test]
    fn repeated_forwards_are_charged() -> Result<()> {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        gate.spawn_language()?;
        let before = gate.remaining();
        gate.run_language("The sky is")?;
        gate.run_language("The sky is")?;
        assert_eq!(gate.remaining(), before - 2_000);
        Ok(())
    }
}
