use maslow::gate::{ExtremeOutcome, MaslowGate, SpecialistPhase};
use maslow::specialists::language::CORPUS_ID;
use std::sync::atomic::{AtomicU64, Ordering};

static FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(label: &str) -> std::path::PathBuf {
    let n = FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("maslow_{label}_{}_{n}.tmp", std::process::id()))
}

fn record(
    success: bool,
    strategy: &str,
    accuracy_before: Option<f64>,
    accuracy_after: Option<f64>,
    validation_before: Option<f64>,
    validation_after: Option<f64>,
) -> ExtremeOutcome {
    ExtremeOutcome {
        task_type: "language_training".into(),
        corpus_id: CORPUS_ID.into(),
        strategy: strategy.into(),
        success,
        initial_loss: Some(if success { 4.0 } else { 1.0 }),
        final_loss: Some(if success { 2.0 } else { 3.0 }),
        held_out_accuracy: accuracy_after,
        validation_loss_before: validation_before,
        validation_loss_after: validation_after,
        accuracy_before,
        accuracy_after,
        improvement_per_step: match (validation_before, validation_after) {
            (Some(before), Some(after)) => Some((before - after) / 960.0),
            _ => None,
        },
        validation_predictions: Some(83),
        elapsed_ms: 10,
        inference_credits_used: 0,
        learning_steps_used: 960,
        checkpoint_id: None,
        note: None,
        train_accuracy_before: None,
        train_accuracy_after: None,
    }
}

fn load_records(gate: &mut MaslowGate, records: &[ExtremeOutcome]) {
    let path = temp_path("experience");
    serde_json::to_writer_pretty(std::fs::File::create(&path).unwrap(), records).unwrap();
    gate.load_experience(&path).unwrap();
    let _ = std::fs::remove_file(path);
}

fn decision(gate: &MaslowGate, strategy: &str) -> Result<(), String> {
    let before = gate.remaining_learning_steps();
    let decision = gate
        .learning_decision(960, strategy, CORPUS_ID)
        .map_err(|error| error.to_string());
    assert_eq!(
        gate.remaining_learning_steps(),
        before,
        "a decision must not spend learning steps"
    );
    decision
}

#[test]
fn authorize_when_no_experience_and_budget_remains() {
    let gate = MaslowGate::with_learning_steps(50_000, 960);
    assert!(decision(&gate, "Constant").is_ok());
}

#[test]
fn authorize_when_validation_improved() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[record(true, "Constant", Some(0.07), Some(0.21), Some(3.0), Some(2.4))],
    );
    assert!(
        decision(&gate, "Constant").is_ok(),
        "a measured validation improvement must authorize another run"
    );
}

#[test]
fn refuse_when_training_loss_improves_but_validation_stagnates() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[record(true, "Constant", Some(0.21), Some(0.21), Some(2.5), Some(2.5))],
    );
    let error = decision(&gate, "Constant").unwrap_err();
    assert!(error.contains("validation stagnated"), "{error}");
}

#[test]
fn refuse_same_strategy_when_previous_training_failed() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[record(false, "Constant", Some(0.1), Some(0.1), Some(3.0), Some(3.2))],
    );
    let error = decision(&gate, "Constant").unwrap_err();
    assert!(error.contains("previous training failed"), "{error}");
}

#[test]
fn authorize_different_strategy_when_previous_training_failed() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[record(false, "Constant", Some(0.1), Some(0.1), Some(3.0), Some(3.2))],
    );
    assert!(
        decision(&gate, "Increase").is_ok(),
        "a failed strategy may be replaced, not repeated"
    );
}

#[test]
fn refuse_failed_strategy_after_a_later_strategy_succeeded() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[
            record(false, "Constant", Some(0.1), Some(0.1), Some(3.0), Some(3.2)),
            record(true, "Increase", Some(0.1), Some(0.4), Some(3.0), Some(2.0)),
        ],
    );
    let error = decision(&gate, "Constant").unwrap_err();
    assert!(error.contains("previous training failed"), "{error}");
    assert!(decision(&gate, "Increase").is_ok());
}

#[test]
fn refused_learning_leaves_the_specialist_dormant() {
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    load_records(
        &mut gate,
        &[record(false, "Constant", Some(0.1), Some(0.1), Some(3.0), Some(3.2))],
    );
    assert!(decision(&gate, "Constant").is_err());
    assert_eq!(gate.active_language_parameters(), 0);
    assert_eq!(gate.language_phase(), SpecialistPhase::Dormant);
}

#[test]
fn refuse_when_learning_budget_is_insufficient() {
    let gate = MaslowGate::with_learning_steps(50_000, 0);
    let error = decision(&gate, "Constant").unwrap_err();
    assert!(error.contains("insufficient learning budget"), "{error}");
}

#[test]
fn reject_when_checkpoint_and_experience_ids_disagree() {
    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    gate.spawn_language().unwrap();
    let weights = temp_path("weights");
    gate.save_language_weights(&weights).unwrap();
    let mut stale = record(true, "Constant", Some(0.1), Some(0.2), Some(3.0), Some(2.0));
    stale.checkpoint_id = Some("deadbeef:1".into());
    load_records(&mut gate, &[stale]);
    let before = gate.language_logits("The sky is").unwrap();
    let error = gate.load_language_weights(&weights).unwrap_err().to_string();
    assert!(error.contains("does not match"), "{error}");
    let after = gate.language_logits("The sky is").unwrap();
    assert_eq!(before.len(), after.len());
    assert!(before.iter().zip(&after).all(|(a, b)| a.to_bits() == b.to_bits()));
    let _ = std::fs::remove_file(weights);
}

#[test]
fn unload_specialist_when_later_experience_disagrees() {
    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    gate.spawn_language().unwrap();
    let weights = temp_path("weights");
    gate.save_language_weights(&weights).unwrap();
    gate.load_language_weights(&weights).unwrap();
    let mut stale = record(true, "Constant", Some(0.1), Some(0.2), Some(3.0), Some(2.0));
    stale.checkpoint_id = Some("deadbeef:1".into());
    let path = temp_path("experience");
    serde_json::to_writer_pretty(std::fs::File::create(&path).unwrap(), &[stale]).unwrap();
    let error = gate.load_experience(&path).unwrap_err().to_string();
    assert!(error.contains("Specialist unloaded"), "{error}");
    let probe = gate.language_logits("The sky is").unwrap_err().to_string();
    assert!(probe.contains("dormant"), "{probe}");
    let _ = std::fs::remove_file(weights);
    let _ = std::fs::remove_file(path);
}

#[test]
fn commit_writes_a_checkpoint_that_matches_experience() {
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    gate.spawn_language().unwrap();
    load_records(
        &mut gate,
        &[record(true, "Constant", Some(0.1), Some(0.2), Some(3.0), Some(2.0))],
    );
    let weights = temp_path("weights");
    let experience = temp_path("experience");
    gate.commit_checkpoint(&weights, &experience).unwrap();
    let mut fresh = MaslowGate::with_learning_steps(50_000, 0);
    fresh.load_experience(&experience).unwrap();
    fresh.load_language_weights(&weights).unwrap();
    assert!(fresh.extreme_outcomes().last().unwrap().checkpoint_id.is_some());
    let _ = std::fs::remove_file(weights);
    let _ = std::fs::remove_file(experience);
}

#[test]
fn preserve_live_specialist_when_staged_load_fails() {
    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    gate.spawn_language().unwrap();
    let before = gate.language_logits("The sky is").unwrap();
    let budget_after_probe = gate.remaining();
    let bad = temp_path("truncated");
    std::fs::write(&bad, b"this is not a safetensors file").unwrap();
    let error = gate.load_language_weights(&bad).unwrap_err().to_string();
    assert!(!error.contains("insufficient inference budget"), "{error}");
    assert!(gate.remaining() < budget_after_probe, "a failed load must still cost");
    let after = gate.language_logits("The sky is").unwrap();
    assert!(before.iter().zip(&after).all(|(a, b)| a.to_bits() == b.to_bits()));
    let _ = std::fs::remove_file(bad);
}
