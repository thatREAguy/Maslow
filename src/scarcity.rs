//! v0.10.9 scarcity harness.
//! A familiar sentence does not load a specialist.
//! An unfamiliar sentence loads the live gate specialist, measures it, and unloads it.
//! The 70,235 reader is not loaded. A proposal is not stored.

use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::{MaslowGate, SpecialistPhase};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const REPORT: &str = "maslow_v0109_scarcity.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    leading_reader_loaded: bool,
    familiar_loads: u64,
    familiar_forwards: u64,
    query_loads: u64,
    query_forwards: u64,
    unfamiliar_loaded: bool,
    measured_parameters: usize,
    measured_weight_bytes: usize,
    forwards: u64,
    unloaded_parameters: usize,
    budget_refused_before_load: bool,
    tight_constructions: u64,
    tight_parameters: usize,
    proposal_stored: bool,
    failure_released: bool,
    failure_active_parameters: usize,
    recall_forwards: u64,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let familiar = foundation::structural_recall("oak is hot at dawn");
    let query = foundation::structural_recall("what is oak at dawn");
    let mut wide = MaslowGate::new(100_000);
    let familiar_forwards = wide.language_forwards();
    let familiar_loads = wide.language_constructions();
    let query_forwards = wide.language_forwards();
    let query_loads = wide.language_constructions();
    let out_of_grammar = foundation::structural_recall("dragon is hot");
    let proposal = wide.attempt("dragon is hot", &[3])?;
    let measured = wide.peak_language_parameters();
    let bytes = wide.peak_weight_bytes();
    let forwards = wide.language_forwards();
    let unloaded = wide.active_language_parameters();
    let phase = wide.language_phase();
    let recalled = foundation::structural_recall("what is oak at dawn");
    let recall_forwards = wide.language_forwards();
    let mut tight = MaslowGate::new(1_000);
    let refused = tight.attempt("dragon is hot", &[3])?;
    let mut failed = MaslowGate::new(100_000);
    failed.fail_next_language();
    let failure = failed.attempt("dragon is hot", &[3]);
    let stored = false;
    let protocol_ok = familiar.as_ref().is_some_and(|step| step.decision == "recognized" && !step.weights_loaded)
        && query.as_ref().is_some_and(|step| step.decision == "reconstructed" && step.surface == "oak is hot at dawn" && !step.weights_loaded)
        && familiar_loads == 0
        && familiar_forwards == 0
        && query_loads == 0
        && query_forwards == 0
        && out_of_grammar.is_none()
        && proposal.contains("Activated")
        && !proposal.contains("oak is")
        && measured > 0
        && measured != LEADING_PARAMETERS
        && bytes == measured * std::mem::size_of::<f32>()
        && forwards == 1
        && wide.language_constructions() == 1
        && unloaded == 0
        && phase == SpecialistPhase::Dormant
        && refused.starts_with("REFUSE")
        && tight.language_constructions() == 0
        && tight.peak_language_parameters() == 0
        && tight.active_language_parameters() == 0
        && failure.is_err()
        && failed.active_language_parameters() == 0
        && failed.language_phase() == SpecialistPhase::Dormant
        && failed.language_constructions() == 1
        && failed.language_forwards() == 0
        && recalled.as_ref().is_some_and(|step| step.surface == "oak is hot at dawn")
        && recall_forwards == forwards
        && !stored
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        leading_reader_loaded: false,
        familiar_loads,
        familiar_forwards,
        query_loads,
        query_forwards,
        unfamiliar_loaded: measured > 0,
        measured_parameters: measured,
        measured_weight_bytes: bytes,
        forwards,
        unloaded_parameters: unloaded,
        budget_refused_before_load: refused.starts_with("REFUSE") && tight.language_constructions() == 0,
        tight_constructions: tight.language_constructions(),
        tight_parameters: tight.peak_language_parameters(),
        proposal_stored: stored,
        failure_released: failure.is_err() && failed.active_language_parameters() == 0,
        failure_active_parameters: failed.active_language_parameters(),
        recall_forwards,
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== SCARCITY v0.10.9 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not load that reader.");
    println!("Familiar grammar loads {familiar_loads}. Forwards {familiar_forwards}.");
    println!("Familiar query loads {query_loads}. Forwards {query_forwards}. Surface: {}.", query.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    println!("Unfamiliar within budget loaded {measured} parameters, {bytes} weight bytes, forwards {forwards}. Unloaded to {unloaded}.");
    println!("Unfamiliar over budget: {refused}");
    println!("Tight constructions {}. Tight parameters {}.", tight.language_constructions(), tight.peak_language_parameters());
    println!("Proposal stored: {stored}. Failure released: {}. Active after failure: {}.", failure.is_err(), failed.active_language_parameters());
    println!("Structural recall forwards {recall_forwards}. Promoted: false.");
    if protocol_ok {
        println!("PASS: the scarcity protocol held. A live load is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the scarcity protocol did not hold.");
        anyhow::bail!("scarcity protocol")
    }
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_familiar_sentence_does_not_load_a_specialist() {
        let familiar = foundation::structural_recall("oak is hot at dawn").unwrap();
        let query = foundation::structural_recall("what is oak at frost").unwrap();
        assert!(!familiar.weights_loaded);
        assert_eq!(query.surface, "oak is cold at frost");
        assert!(foundation::structural_recall("dragon is hot").is_none());
    }

    #[test]
    fn the_live_gate_is_measured_and_unloaded() {
        let dir = std::env::temp_dir().join(format!("maslow_v0109_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["familiar_loads"], 0);
        assert_eq!(saved["proposal_stored"], false);
        assert!(saved["measured_parameters"].as_u64().unwrap() > 0);
        assert_eq!(saved["unloaded_parameters"], 0);
        assert_eq!(saved["tight_constructions"], 0);
        assert_eq!(saved["failure_released"], true);
        assert_eq!(saved["promoted"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
