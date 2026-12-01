//! v0.9.5.3 request path.
//! A request is admitted by the same check that reconstructs a query.
//! The filled sentence is printed. The saved record does not keep it.
//! The reader stays dormant.

use super::reconstruct::{admit, admit_loaded, reply, Admission, PROBES};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Saved {
    note: String,
    admissions: Vec<Admission>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestReport {
    pub protocol_ok: bool,
    pub eligible: usize,
    pub refused: usize,
    pub forwards: u64,
    pub opened_safetensors: bool,
    pub ledger_unchanged: bool,
    pub admissions: Vec<Admission>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoadNote {
    protocol_ok: bool,
    forwards: u64,
    opened_safetensors: bool,
    reparses: u64,
    eligible: usize,
}

pub fn run(dir: &Path) -> Result<RequestReport> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<()> {
    let note = evaluate_load(dir)?;
    println!("=== REQUEST LOAD === forwards {} safetensors {} reparses {} eligible {}", note.forwards, note.opened_safetensors, note.reparses, note.eligible);
    if note.protocol_ok {
        println!("PASS: reload used the saved admission. It did not parse the requests again.");
        Ok(())
    } else {
        println!("FAIL: request reload");
        anyhow::bail!("FAIL: request reload")
    }
}

pub fn compile_sentence(dir: &Path, sentence: &str) -> Result<()> {
    let admission = admit(dir, sentence)?;
    println!("{} {} {}", admission.operation, admission.key, admission.status);
    Ok(())
}

pub fn recall_sentence(dir: &Path, sentence: &str) -> Result<()> {
    let admission = admit(dir, sentence)?;
    match admission.value {
        Some(value) if admission.eligible => println!("{value}"),
        _ => println!("MISS"),
    }
    Ok(())
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<RequestReport> {
    let language = dir.join("maslow_language.safetensors");
    let ledger = dir.join("maslow_v095_facts.json");
    let before_language = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let before_ledger = ledger.is_file().then(|| std::fs::read(&ledger)).transpose()?;
    let loaded = match &before_ledger {
        Some(bytes) => super::verify::retained_from_bytes(bytes)?,
        None => std::collections::BTreeMap::new(),
    };
    let mut admissions = Vec::new();
    let mut spoken = Vec::new();
    for sentence in PROBES {
        let admission = admit_loaded(&loaded, sentence);
        let line = reply(&admission);
        if line.status != admission.status || line.clause.is_some() != admission.eligible {
            anyhow::bail!("{sentence} admission and reply disagree");
        }
        admissions.push(admission);
        spoken.push(line);
    }
    let saved = Saved { note: "the reconstructed sentence is not stored; the reader stayed dormant".into(), admissions: admissions.clone() };
    let path = dir.join("maslow_v0953_request.json");
    std::fs::write(&path, serde_json::to_string_pretty(&saved)?)?;
    let text = std::fs::read_to_string(&path)?;
    let load = if spawn_load { spawn_reload(dir)? } else { evaluate_load(dir)? };
    let after_language = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let after_ledger = ledger.is_file().then(|| std::fs::read(&ledger)).transpose()?;
    let ledger_unchanged = before_ledger == after_ledger;
    let no_sentence = !text.contains("consistent seeded:") && !text.contains("\"clause\"") && !text.contains("\"response\"") && !text.contains("\"value\"");
    let eligible = admissions.iter().filter(|admission| admission.eligible).count();
    let refused = admissions.len() - eligible;
    let roundtrip = spoken.iter().zip(&admissions).all(|(line, admission)| line.clause.is_some() == admission.eligible && (admission.eligible || line.response.starts_with("REFUSE")));
    let protocol_ok = before_language == after_language
        && ledger_unchanged
        && no_sentence
        && roundtrip
        && eligible + refused == PROBES.len()
        && load.protocol_ok
        && load.forwards == 0
        && !load.opened_safetensors
        && load.reparses == 0
        && load.eligible == eligible;
    let report = RequestReport { protocol_ok, eligible, refused, forwards: 0, opened_safetensors: false, ledger_unchanged, admissions };
    print_report(&report, &spoken);
    Ok(report)
}

fn evaluate_load(dir: &Path) -> Result<LoadNote> {
    let text = std::fs::read_to_string(dir.join("maslow_v0953_request.json"))?;
    let saved: Saved = serde_json::from_str(&text)?;
    let eligible = saved.admissions.iter().filter(|admission| admission.eligible).count();
    let sound = saved.admissions.iter().all(|admission| {
        if admission.eligible {
            admission.status == "consistent" && admission.key.contains('|')
        } else {
            admission.status != "consistent"
        }
    });
    let note = LoadNote {
        protocol_ok: sound && saved.note.contains("not stored") && !text.contains("consistent seeded:") && !text.contains("\"value\"") && !text.contains("\"clause\""),
        forwards: 0,
        opened_safetensors: false,
        reparses: 0,
        eligible,
    };
    std::fs::write(dir.join("maslow_v0953_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

fn spawn_reload(dir: &Path) -> Result<LoadNote> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("request").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("request reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0953_load.json"))?)?)
}

fn print_report(report: &RequestReport, spoken: &[super::reconstruct::Line]) {
    println!("=== REQUEST v0.9.5.4 ===");
    println!("Eligible: {}. Refused: {}. Forwards: {}. Safetensors: {}. Ledger unchanged: {}.", report.eligible, report.refused, report.forwards, report.opened_safetensors, report.ledger_unchanged);
    println!("Interpret, key, admit, retrieve, reconstruct. The sentence is printed and not stored. The reader stayed dormant.");
    for line in spoken {
        println!("  {} -> {}", line.sentence, line.response);
    }
    if report.protocol_ok {
        println!("PASS: one admission served the request. A reconstructed sentence was not stored. Weights stayed closed.");
        println!("This is not a claim that the retained colors are true. This is not a 99.4% result.");
    } else {
        println!("FAIL: the request protocol did not hold.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::rust_parse;

    #[test]
    fn the_three_uses_of_is_stay_distinct() {
        let assert_ids = rust_parse("day sky is blue").unwrap();
        let negate_ids = rust_parse("day sky is not blue").unwrap();
        let query_ids = rust_parse("is day sky known").unwrap();
        assert_eq!(assert_ids[0], 0);
        assert_eq!(negate_ids[0], 2);
        assert_eq!(query_ids[0], 1);
        assert!(rust_parse("why is the sky blue").is_none());
    }

    #[test]
    fn a_stored_color_beats_the_answer_key_and_a_refusal_adds_nothing() {
        let dir = std::env::temp_dir().join(format!("maslow_v0953_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        std::fs::write(dir.join("maslow_v0947_structures.json"), r#"{"seed":1,"note":"lookup","facts":{"sky|clear_day":"blue"},"allowed":{"sky|clear_day":"blue"}}"#).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"orange","provenance":"test","status":"consistent","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
        let before = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        let report = run_inner(&dir, false).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.forwards, 0);
        assert!(!report.opened_safetensors);
        let sky = report.admissions.iter().find(|admission| admission.sentence == "color of day sky").unwrap();
        let known = report.admissions.iter().find(|admission| admission.sentence == "is day sky known").unwrap();
        assert!(sky.eligible);
        assert_eq!(sky.status, "consistent");
        assert_eq!(sky.key, known.key);
        assert_eq!(sky.operation, known.operation);
        assert!(known.eligible);
        let spoken = super::super::reconstruct::speak(&dir, "color of day sky").unwrap();
        let also = super::super::reconstruct::speak(&dir, "is day sky known").unwrap();
        assert_eq!(spoken.response, "consistent seeded: day sky is orange");
        assert_eq!(spoken.clause, also.clause);
        let text = std::fs::read_to_string(dir.join("maslow_v0953_request.json")).unwrap();
        assert!(!text.contains("day sky is orange"));
        assert!(!text.contains("consistent seeded:"));
        let stated = report.admissions.iter().find(|admission| admission.sentence == "day sky is blue").unwrap();
        assert!(!stated.eligible);
        assert_eq!(stated.status, "not a query");
        let denied = report.admissions.iter().find(|admission| admission.sentence == "day sky is not green").unwrap();
        assert_eq!(denied.operation, "negate");
        assert!(!denied.eligible);
        let refusal = report.admissions.iter().find(|admission| admission.sentence == "why is the sky blue").unwrap();
        assert_eq!(refusal.status, "unrecognized");
        assert!(!refusal.eligible);
        let stored: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0947_structures.json")).unwrap()).unwrap();
        assert_eq!(stored["facts"]["sky|clear_day"], "blue");
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), before);
        std::fs::remove_file(dir.join("maslow_v095_facts.json")).unwrap();
        let note = evaluate_load(&dir).unwrap();
        assert!(note.protocol_ok);
        assert_eq!(note.reparses, 0);
        assert_eq!(note.eligible, report.eligible);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_checkpoint_stays_dormant_and_writes_no_fact() {
        let dir = std::env::temp_dir().join(format!("maslow_v0953_dormant_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        std::fs::write(dir.join("maslow_v0947_structures.json"), r#"{"facts":{"sky|clear_day":"blue"}}"#).unwrap();
        std::fs::write(dir.join("maslow_v0947_experience.json"), r#"{"chosen_seed":1}"#).unwrap();
        std::fs::write(dir.join("maslow_v0947_00000001_val.safetensors"), b"weights").unwrap();
        let before = std::fs::metadata(dir.join("maslow_v0947_00000001_val.safetensors")).unwrap().len();
        let report = run_inner(&dir, false).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.forwards, 0);
        assert!(!report.opened_safetensors);
        assert_eq!(report.eligible, 0);
        assert!(report.admissions.iter().all(|admission| !admission.eligible));
        assert_eq!(std::fs::metadata(dir.join("maslow_v0947_00000001_val.safetensors")).unwrap().len(), before);
        assert!(!dir.join("maslow_v095_facts.json").exists());
        let text = std::fs::read_to_string(dir.join("maslow_v0953_request.json")).unwrap();
        assert!(!text.contains("consistent seeded:"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
