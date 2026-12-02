//! v0.10.13 acquisition.
//! One session takes a structural fact and, when a local checkpoint is already there, one in-domain reading.
//! The reading stays unverified. Restart answers from the ledger and does not load the checkpoint again.

use crate::compiler::read_local_checkpoint;
use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

const REPORT: &str = "maslow_v0113_acquire.json";
const LEDGER: &str = "maslow_v0113_ledger.json";
const SENTENCE: &str = "day sky is blue";
const CANDIDATES: [&str; 3] = [
    "maslow_v0947_00910001_val.safetensors",
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
];
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    checkpoint: String,
    interpreted: bool,
    parameters: usize,
    forwards: u64,
    reading: String,
    reading_scored: bool,
    proposal_said: bool,
    reloaded_conflict: String,
    reloaded_without_checkpoint: bool,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut session = foundation::Session::open();
    let denial = session.admit_evidence("oak is not hot at dawn");
    let repeated = session.admit_evidence("oak is not hot at dawn");
    let query_admitted = session.admit_evidence("what is oak at dawn");
    let structural = session.ask("what is oak at dawn");
    let checkpoint = find_checkpoint(dir);
    let mut parameters = 0usize;
    let mut forwards = 0u64;
    let mut reading = String::new();
    let mut bytes_held = true;
    if let Some(path) = &checkpoint {
        let original = std::fs::read(path)?;
        match read_local_checkpoint(path, SENTENCE) {
            Ok(found) => {
                parameters = found.parameters;
                forwards = found.forwards;
                reading = found.text;
                bytes_held = std::fs::read(path).ok().as_ref() == Some(&original);
                let _ = session.admit_proposal("sky", "day", "read", &reading, SENTENCE);
            }
            Err(_) => {
                bytes_held = std::fs::read(path).ok().as_ref() == Some(&original);
            }
        }
    }
    let sky = session.ask("what is sky");
    let path = dir.join(LEDGER);
    session.save(&path)?;
    let mut restored = foundation::Session::load(&path)?;
    let conflict_again = restored.ask("what is oak at dawn");
    let sky_again = restored.ask("what is sky");
    let conflict = structural.as_ref().map(|step| step.conflict.clone()).unwrap_or_default();
    let interpreted = checkpoint.is_some()
        && parameters == LEADING_PARAMETERS
        && forwards == 2
        && !reading.is_empty()
        && session.standing("sky", "day", "read", &reading) == Some("unverified")
        && sky.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty() && !step.weights_loaded);
    let structural_ok = denial
        && !repeated
        && !query_admitted
        && structural.as_ref().is_some_and(|step| step.decision == "refused" && step.conflict == "hot denied" && !step.weights_loaded)
        && conflict_again.as_ref().is_some_and(|step| step.conflict == "hot denied" && !step.weights_loaded)
        && sky_again.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty() && !step.weights_loaded)
        && restored.standing("oak", "dawn", "is", "hot") == Some("contradicted")
        && restored.standing("oak", "dawn", "is not", "hot") == Some("contradicted")
        && bytes_held
        && before == watched(dir)
        && foundation::structural_recall(SENTENCE).is_none();
    let protocol_ok = structural_ok && (checkpoint.is_none() || interpreted);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        checkpoint: checkpoint.as_ref().and_then(|path| path.file_name()).and_then(|name| name.to_str()).unwrap_or("absent").to_string(),
        interpreted,
        parameters,
        forwards,
        reading: reading.clone(),
        reading_scored: false,
        proposal_said: !sky.as_ref().is_some_and(|step| step.surface.is_empty()),
        reloaded_conflict: conflict.clone(),
        reloaded_without_checkpoint: conflict_again.is_some() && sky_again.is_some(),
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== ACQUIRE v0.10.13 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not replace that file.");
    println!("what is oak at dawn -> refused, conflict {conflict}");
    println!("Checkpoint present: {}. Parameters {parameters}. Forwards {forwards}. Reading: {reading}.", checkpoint.is_some());
    if interpreted {
        println!("In-domain sentence: {SENTENCE}. Local checkpoint loaded {parameters} parameters. Backbone passes {forwards}: the sentence, then its words.");
        println!("Reading stored unverified: {reading}. what is sky -> refused, said nothing. The reading was not scored.");
    } else if checkpoint.is_some() {
        println!("A local checkpoint was present but the reading did not meet the protocol.");
    } else {
        println!("No local checkpoint in this directory. No sentence was interpreted. A fresh specialist was not substituted.");
    }
    println!("Reloaded conflict: {conflict}. Checkpoint not loaded on reload.");
    println!("Promoted: false.");
    if protocol_ok {
        println!("PASS: the acquisition protocol held. A reading is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the acquisition protocol did not hold.");
        anyhow::bail!("acquisition protocol")
    }
}

fn find_checkpoint(dir: &Path) -> Option<PathBuf> {
    CANDIDATES.iter().map(|name| dir.join(name)).find(|path| path.is_file())
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_local_reading_stays_unverified_after_restart() {
        let dir = std::env::temp_dir().join(format!("maslow_v0113_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
        let parameters = crate::compiler::write_untrained_local(&checkpoint).unwrap();
        assert_eq!(parameters, LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        run(&dir).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["interpreted"], true);
        assert_eq!(saved["parameters"], LEADING_PARAMETERS as u64);
        assert_eq!(saved["forwards"], 2);
        assert_eq!(saved["reading_scored"], false);
        assert_eq!(saved["proposal_said"], false);
        assert_eq!(saved["reloaded_conflict"], "hot denied");
        assert_eq!(saved["promoted"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
