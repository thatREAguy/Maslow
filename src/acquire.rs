//! v0.10.14 acquisition.
//! The local checkpoint is loaded only after the gate allows it.
//! The five fields become the skeleton. Restart is a second process.

use crate::compiler::LocalModel;
use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

const REPORT: &str = "maslow_v0114_acquire.json";
const LEDGER: &str = "maslow_v0114_ledger.json";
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
    gate_refused_before_open: bool,
    parameters: usize,
    forwards: u64,
    active_after_release: usize,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    mapped: bool,
    reading_scored: bool,
    open_before: String,
    open_after: String,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut session = foundation::Session::open();
    let denial = session.admit_evidence("oak is not hot at dawn");
    let once = session.admit_evidence("oak is open at dawn");
    let open_before = session.standing("oak", "dawn", "is", "open").unwrap_or("").to_string();
    let twice = session.admit_evidence("oak is hot and open at dawn");
    let open_after = session.standing("oak", "dawn", "is", "open").unwrap_or("").to_string();
    let shown = session.ask("what is oak at dawn");
    let checkpoint = find_checkpoint(dir);
    let tight = MaslowGate::new(1_000);
    let gate_refused_before_open = checkpoint.is_some() && tight.authorize_local_reader().is_err() && tight.active_language_parameters() == 0;
    let mut parameters = 0usize;
    let mut forwards = 0u64;
    let mut active_after_release = 0usize;
    let mut entity = String::new();
    let mut context = String::new();
    let mut relation = String::new();
    let mut outcome = String::new();
    let mut mapped = false;
    let mut bytes_held = true;
    if let Some(path) = &checkpoint {
        let original = std::fs::read(path)?;
        let mut gate = MaslowGate::new(100_000);
        gate.authorize_local_reader()?;
        let model = LocalModel::open(path)?;
        parameters = model.parameters();
        gate.begin_reader(path, parameters)?;
        let reading = model.read(SENTENCE)?;
        let resident = gate.active_language_parameters() == parameters;
        forwards = reading.forwards;
        entity = reading.entity;
        context = reading.context;
        relation = reading.relation;
        outcome = reading.outcome;
        mapped = reading.mapped;
        drop(model);
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        gate.release_language();
        active_after_release = gate.active_language_parameters();
        bytes_held = resident && std::fs::read(path).ok().as_ref() == Some(&original);
        let _ = session.admit_proposal(&entity, &context, &relation, &outcome, SENTENCE);
    }
    let asked = if entity.is_empty() { None } else { session.ask(&format!("what is {entity} at {context}")) };
    session.save(&dir.join(LEDGER))?;
    let reading_unverified = !entity.is_empty() && session.standing(&entity, &context, &relation, &outcome) == Some("unverified");
    let protocol_ok = denial
        && once
        && twice
        && open_before == "unverified"
        && open_after == "consistent"
        && shown.as_ref().is_some_and(|step| step.surface == "oak is open at dawn" && step.conflict == "hot denied" && !step.weights_loaded)
        && (checkpoint.is_none() || (gate_refused_before_open && parameters == LEADING_PARAMETERS && forwards == 2 && active_after_release == 0 && reading_unverified && asked.as_ref().is_some_and(|step| step.surface.is_empty() && !step.weights_loaded)))
        && bytes_held
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        gate_refused_before_open,
        parameters,
        forwards,
        active_after_release,
        entity: entity.clone(),
        context: context.clone(),
        relation: relation.clone(),
        outcome: outcome.clone(),
        mapped,
        reading_scored: false,
        open_before: open_before.clone(),
        open_after: open_after.clone(),
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== ACQUIRE v0.10.14 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not replace that file.");
    println!("One observation of open: {open_before}. Second compatible observation: {open_after}.");
    println!("what is oak at dawn -> {}", shown.as_ref().map(|step| format!("{} conflict {}", step.surface, step.conflict)).unwrap_or_default());
    if checkpoint.is_some() {
        println!("Tight gate refused before open: {gate_refused_before_open}.");
        println!("Skeleton from fields: {entity} {relation} {outcome} at {context}. Mapped: {mapped}. Parameters {parameters}. Backbone passes {forwards}. Active after release {active_after_release}.");
        println!("what is {entity} at {context} -> refused. The reading was not scored.");
    } else {
        println!("No local checkpoint in this directory. The gate did not open a model.");
    }
    println!("Ledger written. Promoted: false.");
    if protocol_ok {
        println!("PASS: the acquisition protocol held. A reading is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the acquisition protocol did not hold.");
        anyhow::bail!("acquisition protocol")
    }
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(LEDGER);
    if !path.is_file() {
        anyhow::bail!("no ledger to reload");
    }
    let mut session = foundation::Session::load(&path)?;
    let oak = session.ask("what is oak at dawn");
    let open = session.standing("oak", "dawn", "is", "open").unwrap_or("");
    let hot = session.standing("oak", "dawn", "is", "hot").unwrap_or("");
    let denied = session.standing("oak", "dawn", "is not", "hot").unwrap_or("");
    println!("=== ACQUIRE RELOAD v0.10.14 ===");
    println!("Checkpoint loaded: false. This process does not open a model.");
    println!("what is oak at dawn -> {} conflict {}", oak.as_ref().map(|step| step.surface.as_str()).unwrap_or(""), oak.as_ref().map(|step| step.conflict.as_str()).unwrap_or(""));
    println!("open {open}. hot {hot}. hot denied {denied}.");
    let ok = oak.as_ref().is_some_and(|step| step.surface == "oak is open at dawn" && step.conflict == "hot denied" && !step.weights_loaded)
        && open == "consistent"
        && hot == "contradicted"
        && denied == "contradicted";
    if ok {
        println!("PASS: the reloaded ledger answered without the checkpoint.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the reloaded ledger did not hold.");
        anyhow::bail!("acquire reload")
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
    fn two_observations_promote_and_the_gate_holds_the_reader() {
        let dir = std::env::temp_dir().join(format!("maslow_v0114_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        run(&dir).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["gate_refused_before_open"], true);
        assert_eq!(saved["parameters"], LEADING_PARAMETERS as u64);
        assert_eq!(saved["active_after_release"], 0);
        assert_eq!(saved["open_before"], "unverified");
        assert_eq!(saved["open_after"], "consistent");
        assert_eq!(saved["reading_scored"], false);
        assert_eq!(saved["promoted"], false);
        assert_ne!(saved["relation"], "read");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
