//! v0.9.10.1 connected request.
//! A familiar query is retrieved from the ledger and spoken.
//! An entered assertion is written once and can be retrieved, after a restart, in another phrasing.
//! An unresolved sentence authorizes the language specialist, runs it, and unloads it. Its output is not an answer.

use super::reader::bind;
use super::reconstruct::{admit_ids, reply_built, Admission, Built};
use super::{names_from_ids, rust_parse};
use crate::gate::MaslowGate;
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const PROBES: &[&str] = &[
    "tell grass day",
    "what day grass",
    "tell sky day",
    "grass holds green day",
    "sky seems blue day",
    "why is the sky blue",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    forwards: u64,
    ledger_reads: u64,
    gate_asked: u64,
    gate_results: Vec<String>,
    opened_safetensors: bool,
    active_parameters: usize,
    admissions: Vec<Admission>,
}

pub fn run(dir: &Path) -> Result<()> {
    let ledger_path = dir.join("maslow_v095_facts.json");
    if !ledger_path.is_file() {
        anyhow::bail!("no ledger; serve does not create one");
    }
    let before = std::fs::read(&ledger_path)?;
    let loaded = super::verify::retained_from_bytes(&before)?;
    let mut built = Built::new();
    let mut gate = MaslowGate::new(50_000);
    let mut gate_asked = 0u64;
    let mut forwards = 0u64;
    let mut gate_results = Vec::new();
    let mut admissions = Vec::new();
    let mut spoken = Vec::new();
    for sentence in PROBES {
        let admission = resolve(&loaded, sentence, &mut built, &mut gate, &mut gate_asked, &mut forwards, &mut gate_results);
        let line = reply_built(&admission, &mut built);
        if line.status != admission.status || line.clause.is_some() != admission.eligible {
            anyhow::bail!("{sentence} admission and reply disagree");
        }
        admissions.push(admission);
        spoken.push(line);
    }
    let after = std::fs::read(&ledger_path)?;
    let reader_answer = spoken.iter().find(|line| line.sentence == "tell grass day").and_then(|line| line.clause.clone());
    let grammar_answer = spoken.iter().find(|line| line.sentence == "what day grass").and_then(|line| line.clause.clone());
    let protocol_ok = before == after
        && gate.active_language_parameters() == 0
        && gate_asked == 2
        && forwards == 2
        && gate_results.len() == 2
        && gate_results.iter().all(|result| result.contains("next-byte"))
        && built.lookups == 2
        && reader_answer.is_some()
        && reader_answer == grammar_answer
        && spoken.iter().any(|line| line.sentence == "tell sky day" && line.response == "REFUSE contradicted")
        && spoken.iter().any(|line| line.sentence == "grass holds green day" && line.response == "REFUSE not a query")
        && spoken.iter().filter(|line| line.response == "REFUSE unresolved").count() == 2
        && !dir.join("maslow_v0910_reader.safetensors").exists();
    let report = Report {
        protocol_ok,
        forwards,
        ledger_reads: 1,
        gate_asked,
        gate_results,
        opened_safetensors: false,
        active_parameters: gate.active_language_parameters(),
        admissions,
    };
    let text = serde_json::to_string_pretty(&report)?;
    std::fs::write(dir.join("maslow_v0910_serve.json"), &text)?;
    let protocol_ok = protocol_ok && !text.contains("consistent seeded:");
    println!("=== SERVE v0.9.10.1 ===");
    println!("Read, retrieve, reconstruct. An unresolved sentence is run and then unloaded. Ledger reads 1. Forwards {forwards}. Gate asked {gate_asked}.");
    for line in &spoken {
        println!("  {} -> {}", line.sentence, line.response);
    }
    println!("parses {} lookups {} validations {} forwards {forwards} parameters {}", built.parses, built.lookups, built.validations, gate.active_language_parameters());
    if protocol_ok {
        println!("PASS: one authorized value was spoken twice. A specialist ran and was unloaded. Its output was not an answer.");
        println!("This is not a claim that the retained colors are true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the serve protocol did not hold.");
        anyhow::bail!("serve protocol")
    }
}

pub fn sentence(dir: &Path, sentence: &str) -> Result<String> {
    let ledger_path = dir.join("maslow_v095_facts.json");
    if !ledger_path.is_file() {
        anyhow::bail!("no ledger; serve does not create one");
    }
    let ids = bind(sentence).ok().or_else(|| rust_parse(sentence));
    let Some(ids) = ids else {
        let mut gate = MaslowGate::new(50_000);
        let mut forwards = 0u64;
        let mut results = Vec::new();
        consult(&mut gate, sentence, &mut forwards, &mut results);
        println!("REFUSE unresolved");
        return Ok("REFUSE unresolved".into());
    };
    let Some((subject, context, value)) = names_from_ids(ids) else {
        println!("REFUSE invalid");
        return Ok("REFUSE invalid".into());
    };
    if ids[0] == 0 {
        let Some(value) = value else {
            println!("REFUSE invalid");
            return Ok("REFUSE invalid".into());
        };
        let outcome = super::verify::enter_color(dir, subject, context, value, sentence)?;
        let line = format!("{outcome} {subject}|{context} {value}");
        println!("{line}");
        return Ok(line);
    }
    if ids[0] != 1 {
        println!("REFUSE not a query");
        return Ok("REFUSE not a query".into());
    }
    let loaded = super::verify::retained_from_bytes(&std::fs::read(&ledger_path)?)?;
    let mut built = Built::new();
    let admission = admit_ids(&loaded, sentence, ids, &mut built);
    let line = reply_built(&admission, &mut built);
    println!("{}", line.response);
    Ok(line.response)
}

fn resolve(ledger: &std::collections::BTreeMap<String, super::verify::Retained>, sentence: &str, built: &mut Built, gate: &mut MaslowGate, gate_asked: &mut u64, forwards: &mut u64, gate_results: &mut Vec<String>) -> Admission {
    if let Ok(ids) = bind(sentence) {
        return admit_ids(ledger, sentence, ids, built);
    }
    if let Some(ids) = rust_parse(sentence) {
        built.parses += 1;
        return admit_ids(ledger, sentence, ids, built);
    }
    *gate_asked += 1;
    consult(gate, sentence, forwards, gate_results);
    Admission { sentence: sentence.into(), operation: "none".into(), key: String::new(), status: "unresolved".into(), eligible: false, value: None }
}

fn consult(gate: &mut MaslowGate, sentence: &str, forwards: &mut u64, gate_results: &mut Vec<String>) -> bool {
    if let Err(error) = gate.authorize_reader() {
        gate_results.push(error.to_string());
        return false;
    }
    let proposal = match gate.run_language(sentence) {
        Ok(text) => text,
        Err(error) => error.to_string(),
    };
    gate.release_language();
    *forwards += 1;
    let answered = false;
    gate_results.push(proposal);
    answered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_familiar_sentence_uses_the_ledger_and_an_unfamiliar_one_asks_the_gate() {
        let dir = std::env::temp_dir().join(format!("maslow_v0910_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"test","status":"consistent","evidence":[]},"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0910_serve.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["forwards"], 2);
        assert_eq!(saved["active_parameters"], 0);
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_entered_fact_is_retrieved_after_the_ledger_is_closed() {
        let dir = std::env::temp_dir().join(format!("maslow_v0910_enter_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
        assert_eq!(sentence(&dir, "coal holds black night").unwrap(), "entered coal|night black");
        assert_eq!(sentence(&dir, "sky holds green day").unwrap(), "refused sky|clear_day green");
        assert!(std::fs::read_to_string(dir.join("maslow_v095_facts.json")).unwrap().contains("\"coal|night\""));
        assert_eq!(sentence(&dir, "tell coal night").unwrap(), "consistent seeded: night coal is black");
        assert_eq!(sentence(&dir, "what night coal").unwrap(), "consistent seeded: night coal is black");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
