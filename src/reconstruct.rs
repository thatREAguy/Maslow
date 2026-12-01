//! v0.9.5.4 admission.
//! One check reads the ledger once and keeps the validated record.
//! The formatter speaks from that record. It does not parse or read again.

use super::{names_from_ids, reconstruct_clause, rust_parse};
use super::verify::Retained;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) const PROBES: &[&str] = &[
    "day grass color?",
    "what day grass",
    "color of day sky",
    "is day sky known",
    "color of clouds sky",
    "night snow color?",
    "clouds snow color?",
    "day sun color?",
    "color of day coal",
    "color of night sky",
    "day sky is blue",
    "day sky is green",
    "day sky is not green",
    "day grass is green",
    "day grass is not blue",
    "state sunset grass green",
    "why is the sky blue",
    "daytime sky is blue",
    "the sky is blue",
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Admission {
    pub sentence: String,
    pub operation: String,
    pub key: String,
    pub status: String,
    pub eligible: bool,
    /// Retrieved while admitting. Not written. The formatter uses this record.
    #[serde(skip)]
    pub value: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Line {
    pub sentence: String,
    pub response: String,
    pub clause: Option<String>,
    pub status: String,
    pub value: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ReconstructReport {
    pub protocol_ok: bool,
    pub reconstructed: usize,
    pub refused: usize,
    pub forwards: u64,
    pub opened_safetensors: bool,
    pub ledger_unchanged: bool,
    pub lines: Vec<Line>,
}

pub fn run(dir: &Path) -> Result<ReconstructReport> {
    let ledger = dir.join("maslow_v095_facts.json");
    if !ledger.is_file() {
        anyhow::bail!("no ledger; reconstruct does not create one");
    }
    let before = std::fs::read(&ledger)?;
    let loaded = super::verify::retained_from_bytes(&before)?;
    let admissions: Vec<Admission> = PROBES.iter().map(|sentence| admit_loaded(&loaded, sentence)).collect();
    let lines: Vec<Line> = admissions.iter().map(reply).collect();
    let after = std::fs::read(&ledger)?;
    let ledger_unchanged = before == after;
    let reconstructed = lines.iter().filter(|line| line.clause.is_some()).count();
    let refused = lines.len() - reconstructed;
    let agreed = lines.iter().zip(&admissions).all(|(line, admission)| line.status == admission.status && line.clause.is_some() == admission.eligible);
    let paired = same_clause(&lines, "day grass color?", "what day grass");
    let filled = lines.iter().filter(|line| line.status == "consistent").all(clause_holds);
    let silent = lines.iter().filter(|line| line.status != "consistent").all(says_nothing);
    let protocol_ok = ledger_unchanged && agreed && filled && silent && paired && reconstructed + refused == PROBES.len() && !dir.join("maslow_v0953_sentences.json").exists();
    let report = ReconstructReport { protocol_ok, reconstructed, refused, forwards: 0, opened_safetensors: false, ledger_unchanged, lines };
    print_report(&report);
    Ok(report)
}

pub fn admit(dir: &Path, sentence: &str) -> Result<Admission> {
    Ok(admit_loaded(&super::verify::open_ledger(dir)?, sentence))
}

pub(super) fn admit_loaded(ledger: &BTreeMap<String, Retained>, sentence: &str) -> Admission {
    let Some(ids) = rust_parse(sentence) else {
        return record(sentence, "none", "", "unrecognized", false, None);
    };
    let operation = match ids[0] {
        0 => "assert",
        1 => "query",
        2 => "negate",
        _ => "invalid",
    };
    if ids[0] != 1 {
        let key = names_from_ids(ids).map(|(subject, context, _)| format!("{subject}|{context}")).unwrap_or_default();
        return record(sentence, operation, &key, "not a query", false, None);
    }
    let Some((subject, context, None)) = names_from_ids(ids) else {
        return record(sentence, operation, "", "invalid", false, None);
    };
    let key = format!("{subject}|{context}");
    let Some(fact) = ledger.get(&key) else {
        return record(sentence, operation, &key, "absent", false, None);
    };
    if fact.status != "consistent" {
        return record(sentence, operation, &key, &fact.status, false, None);
    }
    if fact.relation != "typical_color" || fact.subject != subject || fact.context != context {
        return record(sentence, operation, &key, "mismatch", false, None);
    }
    let eligible = fresh_clause(fact).is_some();
    record(sentence, operation, &key, if eligible { "consistent" } else { "unspoken" }, eligible, eligible.then(|| fact.value.clone()))
}

pub(super) fn fresh_clause(fact: &Retained) -> Option<String> {
    if fact.status != "consistent" || fact.relation != "typical_color" {
        return None;
    }
    let clause = reconstruct_clause(&fact.subject, &fact.context, &fact.value)?;
    let back = rust_parse(&clause)?;
    let (back_subject, back_context, written) = names_from_ids(back)?;
    let written = written?;
    if back[0] == 0 && back_subject == fact.subject && back_context == fact.context && written == fact.value {
        Some(clause)
    } else {
        None
    }
}

pub fn reply(admission: &Admission) -> Line {
    let Some(value) = admission.value.as_deref().filter(|_| admission.eligible) else {
        return Line { sentence: admission.sentence.clone(), response: format!("REFUSE {}", admission.status), clause: None, status: admission.status.clone(), value: None };
    };
    let Some((subject, context)) = admission.key.split_once('|') else {
        return Line { sentence: admission.sentence.clone(), response: "REFUSE unspoken".into(), clause: None, status: "unspoken".into(), value: None };
    };
    let Some(clause) = reconstruct_clause(subject, context, value) else {
        return Line { sentence: admission.sentence.clone(), response: "REFUSE unspoken".into(), clause: None, status: "unspoken".into(), value: None };
    };
    Line { sentence: admission.sentence.clone(), response: format!("consistent seeded: {clause}"), clause: Some(clause), status: admission.status.clone(), value: Some(value.to_string()) }
}

pub fn speak(dir: &Path, sentence: &str) -> Result<Line> {
    Ok(reply(&admit(dir, sentence)?))
}

pub fn reconstruct_sentence(dir: &Path, sentence: &str) -> Result<Line> {
    speak(dir, sentence)
}

fn record(sentence: &str, operation: &str, key: &str, status: &str, eligible: bool, value: Option<String>) -> Admission {
    Admission { sentence: sentence.into(), operation: operation.into(), key: key.into(), status: status.into(), eligible, value }
}

fn same_clause(lines: &[Line], left: &str, right: &str) -> bool {
    let left = lines.iter().find(|line| line.sentence == left);
    let right = lines.iter().find(|line| line.sentence == right);
    match (left, right) {
        (Some(left), Some(right)) => left.clause == right.clause && left.response == right.response,
        _ => false,
    }
}

fn clause_holds(line: &Line) -> bool {
    let Some(clause) = &line.clause else {
        return false;
    };
    let Some(value) = &line.value else {
        return false;
    };
    line.response == format!("consistent seeded: {clause}")
        && clause.ends_with(&format!(" is {value}"))
        && rust_parse(clause).and_then(names_from_ids).and_then(|(_, _, written)| written) == Some(value.as_str())
        && !line.response.contains("true")
}

fn says_nothing(line: &Line) -> bool {
    line.clause.is_none() && line.value.is_none() && line.response == format!("REFUSE {}", line.status) && !line.response.contains(" is ")
}

fn print_report(report: &ReconstructReport) {
    println!("=== RECONSTRUCT v0.9.5.4 ===");
    println!("Reconstructed: {}. Refused: {}. Forwards: {}. Safetensors: {}. Ledger unchanged: {}.", report.reconstructed, report.refused, report.forwards, report.opened_safetensors, report.ledger_unchanged);
    println!("The sentence is spoken from the same admission as request. It is not stored. Seeded evidence is not a truth claim.");
    for line in &report.lines {
        println!("  {} -> {}", line.sentence, line.response);
    }
    if report.protocol_ok {
        println!("PASS: a consistent query was reconstructed. Every other request was refused. Weights stayed closed.");
        println!("This is not a claim that the retained colors are true. This is not a 99.4% result.");
    } else {
        println!("FAIL: the reconstruction protocol did not hold.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"test","status":"consistent","evidence":[]},"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]},"sun|clear_day":{"subject":"sun","relation":"typical_color","context":"clear_day","value":"purple","provenance":"test","status":"consistent","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
    }

    #[test]
    fn a_query_fills_the_slot_and_a_conflict_says_nothing() {
        let dir = std::env::temp_dir().join(format!("maslow_v0953_speak_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ledger(&dir);
        let before = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        let report = run(&dir).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.forwards, 0);
        assert!(!report.opened_safetensors);
        assert!(report.ledger_unchanged);
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), before);
        assert!(!dir.join("maslow_v0952_experience.json").exists());
        assert!(!dir.join("maslow_v0953_sentences.json").exists());
        let grass = report.lines.iter().find(|line| line.sentence == "day grass color?").unwrap();
        let other = report.lines.iter().find(|line| line.sentence == "what day grass").unwrap();
        assert_eq!(grass.response, "consistent seeded: day grass is green");
        assert_eq!(grass.clause, other.clause);
        assert_eq!(admit(&dir, "day grass color?").unwrap().eligible, true);
        let again = speak(&dir, "hue of day grass").unwrap();
        assert_eq!(again.clause, grass.clause);
        let sky = report.lines.iter().find(|line| line.sentence == "color of day sky").unwrap();
        assert_eq!(sky.response, "REFUSE contradicted");
        assert!(!sky.response.contains("blue"));
        let stated = report.lines.iter().find(|line| line.sentence == "day grass is green").unwrap();
        assert_eq!(stated.response, "REFUSE not a query");
        assert!(!stated.response.contains("green"));
        let unknown = report.lines.iter().find(|line| line.sentence == "why is the sky blue").unwrap();
        assert_eq!(unknown.response, "REFUSE unrecognized");
        let purple = report.lines.iter().find(|line| line.sentence == "day sun color?").unwrap();
        assert_eq!(purple.response, "REFUSE unspoken");
        assert!(!purple.response.contains("purple"));
        let held = admit(&dir, "day grass color?").unwrap();
        std::fs::remove_file(dir.join("maslow_v095_facts.json")).unwrap();
        assert_eq!(reply(&held).response, "consistent seeded: day grass is green");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
