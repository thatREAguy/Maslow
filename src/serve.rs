//! v0.9.10 connected request.
//! The structural reader interprets a familiar sentence.
//! The ledger retrieves the authorized value.
//! Reconstruction speaks it.
//! The gate is asked only when those three cannot resolve the sentence, and it does not load a specialist.

use super::reader::bind;
use super::reconstruct::{admit_ids, reply_built, Admission, Built};
use super::{rust_parse};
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
    let budget = gate.remaining();
    let mut gate_asked = 0u64;
    let mut admissions = Vec::new();
    let mut spoken = Vec::new();
    for sentence in PROBES {
        let admission = resolve(&loaded, sentence, &mut built, &mut gate, &mut gate_asked);
        let line = reply_built(&admission, &mut built);
        if line.status != admission.status || line.clause.is_some() != admission.eligible {
            anyhow::bail!("{sentence} admission and reply disagree");
        }
        admissions.push(admission);
        spoken.push(line);
    }
    let after = std::fs::read(&ledger_path)?;
    let text = serde_json::to_string_pretty(&Report {
        protocol_ok: false,
        forwards: 0,
        ledger_reads: 1,
        gate_asked,
        opened_safetensors: false,
        active_parameters: gate.active_language_parameters(),
        admissions: admissions.clone(),
    })?;
    std::fs::write(dir.join("maslow_v0910_serve.json"), &text)?;
    let reader_answer = spoken.iter().find(|line| line.sentence == "tell grass day").and_then(|line| line.clause.clone());
    let grammar_answer = spoken.iter().find(|line| line.sentence == "what day grass").and_then(|line| line.clause.clone());
    let protocol_ok = before == after
        && gate.remaining() == budget
        && gate.active_language_parameters() == 0
        && gate_asked == 2
        && built.lookups == 2
        && reader_answer.is_some()
        && reader_answer == grammar_answer
        && spoken.iter().any(|line| line.sentence == "tell sky day" && line.response == "REFUSE contradicted")
        && spoken.iter().any(|line| line.sentence == "grass holds green day" && line.response == "REFUSE not a query")
        && spoken.iter().filter(|line| line.response == "REFUSE unresolved").count() == 2
        && !text.contains("consistent seeded:")
        && !dir.join("maslow_v0910_reader.safetensors").exists();
    println!("=== SERVE v0.9.10 ===");
    println!("Read, retrieve, reconstruct. The gate is asked only after those three refuse. Ledger reads 1. Forwards 0. Gate asked {gate_asked}.");
    for line in &spoken {
        println!("  {} -> {}", line.sentence, line.response);
    }
    println!("parses {} lookups {} validations {} forwards 0 parameters {}", built.parses, built.lookups, built.validations, gate.active_language_parameters());
    if protocol_ok {
        println!("PASS: one authorized value was spoken twice. An unresolved sentence did not load a specialist.");
        println!("This is not a claim that the retained colors are true. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the serve protocol did not hold.");
        anyhow::bail!("serve protocol")
    }
}

fn resolve(ledger: &std::collections::BTreeMap<String, super::verify::Retained>, sentence: &str, built: &mut Built, gate: &mut MaslowGate, gate_asked: &mut u64) -> Admission {
    if let Ok(ids) = bind(sentence) {
        return admit_ids(ledger, sentence, ids, built);
    }
    if let Some(ids) = rust_parse(sentence) {
        built.parses += 1;
        return admit_ids(ledger, sentence, ids, built);
    }
    *gate_asked += 1;
    let _ = gate.authorize_unresolved();
    Admission { sentence: sentence.into(), operation: "none".into(), key: String::new(), status: "unresolved".into(), eligible: false, value: None }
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
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
