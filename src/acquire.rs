//! v0.10.15 acquisition.
//! A second copy of the same claim is not a second source.
//! An unmapped reading does not enter the ledger.
//! A mapped reading stays unverified until a different source confirms it.

use crate::compiler::LocalModel;
use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

const REPORT: &str = "maslow_v0115_acquire.json";
const LEDGER: &str = "maslow_v0115_ledger.json";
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
    duplicate_claim: bool,
    open_before: String,
    open_after: String,
    mapped: bool,
    neural_admitted: bool,
    neural_before: String,
    neural_after: String,
    neural_surface: String,
    active_after_release: usize,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut session = foundation::Session::open();
    let denial = session.admit_evidence("oak is not hot at dawn");
    let once = session.admit_evidence("oak is open at dawn");
    let duplicate = session.admit_evidence("oak  is open at dawn");
    let open_before = session.standing("oak", "dawn", "is", "open").unwrap_or("").to_string();
    let witnessed = session.confirm("oak", "dawn", "is", "open", "witness");
    let open_after = session.standing("oak", "dawn", "is", "open").unwrap_or("").to_string();
    let shown = session.ask("what is oak at dawn");
    let checkpoint = find_checkpoint(dir);
    let tight = MaslowGate::new(1_000);
    let gate_refused_before_open = checkpoint.is_some() && tight.authorize_local_reader().is_err() && tight.active_language_parameters() == 0;
    let mut mapped = false;
    let mut neural_admitted = false;
    let mut neural_before = String::new();
    let mut neural_after = String::new();
    let mut neural_surface = String::new();
    let mut active_after_release = 0usize;
    let mut bytes_held = true;
    if let Some(path) = &checkpoint {
        let original = std::fs::read(path)?;
        let mut gate = MaslowGate::new(100_000);
        gate.authorize_local_reader()?;
        let model = LocalModel::open(path)?;
        let parameters = model.parameters();
        gate.begin_reader(path, parameters)?;
        let reading = model.read(SENTENCE)?;
        let resident = gate.active_language_parameters() == parameters && reading.forwards == 2;
        drop(model);
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        gate.release_language();
        active_after_release = gate.active_language_parameters();
        bytes_held = resident && parameters == LEADING_PARAMETERS && std::fs::read(path).ok().as_ref() == Some(&original);
        mapped = reading.mapped;
        if mapped {
            neural_admitted = session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome);
            neural_before = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("").to_string();
            let _ = session.confirm(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "witness");
            neural_after = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("").to_string();
            neural_surface = session.ask(&format!("what is {} at {}", reading.entity, reading.context)).map(|step| step.surface).unwrap_or_default();
        } else {
            neural_admitted = session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome);
        }
    }
    session.save(&dir.join(LEDGER))?;
    let neural_ok = if mapped {
        neural_admitted && neural_before == "unverified" && neural_after == "consistent" && !neural_surface.is_empty()
    } else {
        !neural_admitted
    };
    let protocol_ok = denial
        && once
        && !duplicate
        && witnessed
        && open_before == "unverified"
        && open_after == "consistent"
        && shown.as_ref().is_some_and(|step| step.surface == "oak is open at dawn" && step.conflict == "hot denied" && !step.weights_loaded)
        && (checkpoint.is_none() || (gate_refused_before_open && active_after_release == 0 && bytes_held && neural_ok))
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        gate_refused_before_open,
        duplicate_claim: duplicate,
        open_before: open_before.clone(),
        open_after: open_after.clone(),
        mapped,
        neural_admitted,
        neural_before: neural_before.clone(),
        neural_after: neural_after.clone(),
        neural_surface: neural_surface.clone(),
        active_after_release,
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== ACQUIRE v0.10.15 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not replace that file.");
    println!("Same claim with extra space counted: {duplicate}. Open before a second source: {open_before}. After witness: {open_after}.");
    println!("what is oak at dawn -> {}", shown.as_ref().map(|step| format!("{} conflict {}", step.surface, step.conflict)).unwrap_or_default());
    if checkpoint.is_some() {
        println!("Tight gate refused before open: {gate_refused_before_open}. Active after release {active_after_release}.");
        if mapped {
            println!("Mapped neural claim before witness: {neural_before}. After a different source: {neural_after}. Said: {neural_surface}.");
        } else {
            println!("Unmapped reading refused. It was not written to the ledger.");
        }
    } else {
        println!("No local checkpoint in this directory. The gate did not open a model.");
    }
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

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(LEDGER);
    if !path.is_file() {
        anyhow::bail!("no ledger to reload");
    }
    let mut session = foundation::Session::load(&path)?;
    let oak = session.ask("what is oak at dawn");
    let neural = session.verified_neural().unwrap_or_default();
    let neural_step = if neural.is_empty() {
        None
    } else {
        let words: Vec<&str> = neural.split_whitespace().collect();
        let query = match words.as_slice() {
            [entity, "is", _outcome, "at", context] => format!("what is {entity} at {context}"),
            [entity, "is", "not", _outcome, "at", context] => format!("what is {entity} at {context}"),
            _ => String::new(),
        };
        if query.is_empty() { None } else { session.ask(&query) }
    };
    println!("=== ACQUIRE RELOAD v0.10.15 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("what is oak at dawn -> {} conflict {}", oak.as_ref().map(|step| step.surface.as_str()).unwrap_or(""), oak.as_ref().map(|step| step.conflict.as_str()).unwrap_or(""));
    if neural.is_empty() {
        println!("Neural fact: absent.");
    } else {
        println!("Neural fact -> {}", neural_step.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    }
    let ok = oak.as_ref().is_some_and(|step| step.surface == "oak is open at dawn" && step.conflict == "hot denied" && !step.weights_loaded)
        && (neural.is_empty() || neural_step.as_ref().is_some_and(|step| step.surface == neural && !step.weights_loaded));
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
    fn a_duplicate_claim_does_not_verify_and_an_unmapped_reading_is_refused() {
        let dir = std::env::temp_dir().join(format!("maslow_v0115_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["duplicate_claim"], false);
        assert_eq!(saved["open_before"], "unverified");
        assert_eq!(saved["open_after"], "consistent");
        assert_eq!(saved["active_after_release"], 0);
        if saved["mapped"] == false {
            assert_eq!(saved["neural_admitted"], false);
        }
        assert_eq!(saved["promoted"], false);
        let mut direct = foundation::Session::open();
        assert!(direct.admit_neural("sky", "day", "is", "blue"));
        assert_eq!(direct.standing("sky", "day", "is", "blue"), Some("unverified"));
        assert!(!direct.confirm("sky", "day", "is", "blue", "neural"));
        assert!(direct.confirm("sky", "day", "is", "blue", "witness"));
        assert_eq!(direct.standing("sky", "day", "is", "blue"), Some("consistent"));
        assert_eq!(direct.ask("what is sky at day").unwrap().surface, "sky is blue at day");
        assert!(!direct.admit_neural("unmapped-9", "day", "is", "blue"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
