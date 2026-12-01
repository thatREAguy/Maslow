//! v0.9.5.7 request path. The v0.9.5 series ends here.
//! Reload reads a saved key, takes the current value, and calls reconstruct_clause.
//! It does not parse the saved sentence and it does not parse the clause again.

use super::reconstruct::{admit, admit_loaded, reply_built, Admission, Built, PROBES};
use super::reconstruct_clause;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    parses: u64,
    lookups: u64,
    validations: u64,
    forwards: u64,
    opened_safetensors: bool,
    reconstructed: usize,
    served: usize,
    stale: usize,
    unspoken: usize,
    invalid: usize,
    #[serde(skip)]
    answers: Vec<String>,
}

pub fn run(dir: &Path) -> Result<RequestReport> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<()> {
    let note = evaluate_load(dir)?;
    println!("=== REQUEST LOAD === parses {} lookups {} validations {} forwards {} reconstructed {} served {} stale {} unspoken {} invalid {}", note.parses, note.lookups, note.validations, note.forwards, note.reconstructed, note.served, note.stale, note.unspoken, note.invalid);
    for answer in &note.answers {
        println!("  {answer}");
    }
    if note.protocol_ok {
        println!("PASS: the restarted process returned one sentence per key. The saved sentence was not parsed. Inconsistent evidence was not called unspoken.");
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
    let mut built = Built::new();
    let mut admissions = Vec::new();
    let mut spoken = Vec::new();
    for sentence in PROBES {
        let admission = admit_loaded(&loaded, sentence, &mut built);
        let line = reply_built(&admission, &mut built);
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
    let expected = share(&admissions, &loaded).answers;
    let (load, shown) = if spawn_load { spawn_reload(dir)? } else { let load = evaluate_load(dir)?; let shown = load.answers.clone(); (load, shown) };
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
        && load.parses == 0
        && load.stale == 0
        && load.unspoken == 0
        && load.invalid == 0
        && load.served == eligible
        && load.lookups == load.reconstructed as u64
        && load.validations == load.reconstructed as u64
        && load.reconstructed == expected.len()
        && shown == expected;
    let report = RequestReport { protocol_ok, eligible, refused, forwards: 0, opened_safetensors: false, ledger_unchanged, admissions };
    print_report(&report, &spoken, &built);
    Ok(report)
}

fn evaluate_load(dir: &Path) -> Result<LoadNote> {
    let text = std::fs::read_to_string(dir.join("maslow_v0953_request.json"))?;
    let saved: Saved = serde_json::from_str(&text)?;
    let sound = saved.admissions.iter().all(|admission| {
        if admission.eligible {
            admission.status == "consistent" && admission.key.contains('|')
        } else {
            admission.status != "consistent"
        }
    });
    let ledger = super::verify::open_ledger(dir)?;
    let shared = share(&saved.admissions, &ledger);
    let note = LoadNote {
        protocol_ok: sound && saved.note.contains("not stored") && !text.contains("consistent seeded:") && !text.contains("\"value\"") && !text.contains("\"clause\"") && shared.parses == 0 && shared.forwards == 0 && shared.lookups == (shared.reconstructed + shared.stale + shared.unspoken + shared.invalid) as u64 && shared.validations == (shared.reconstructed + shared.unspoken) as u64,
        parses: shared.parses,
        lookups: shared.lookups,
        validations: shared.validations,
        forwards: shared.forwards,
        opened_safetensors: false,
        reconstructed: shared.reconstructed,
        served: shared.served,
        stale: shared.stale,
        unspoken: shared.unspoken,
        invalid: shared.invalid,
        answers: shared.answers,
    };
    std::fs::write(dir.join("maslow_v0953_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

struct Shared {
    parses: u64,
    lookups: u64,
    validations: u64,
    forwards: u64,
    reconstructed: usize,
    served: usize,
    stale: usize,
    unspoken: usize,
    invalid: usize,
    answers: Vec<String>,
}

fn share(admissions: &[Admission], ledger: &BTreeMap<String, super::verify::Retained>) -> Shared {
    let mut seen: BTreeMap<String, &'static str> = BTreeMap::new();
    let mut answers = Vec::new();
    let mut lookups = 0u64;
    let mut validations = 0u64;
    let mut reconstructed = 0usize;
    let mut served = 0usize;
    let mut stale = 0usize;
    let mut unspoken = 0usize;
    let mut invalid = 0usize;
    for admission in admissions.iter().filter(|admission| admission.eligible) {
        if let Some(kind) = seen.get(&admission.key) {
            if *kind == "reconstructed" {
                served += 1;
            }
            continue;
        }
        lookups += 1;
        let kind = match ledger.get(&admission.key) {
            Some(fact) if fact.status == "consistent" && structure_matches(fact, &admission.key) => {
                validations += 1;
                match reconstruct_clause(&fact.subject, &fact.context, &fact.value) {
                    Some(clause) => {
                        reconstructed += 1;
                        served += 1;
                        answers.push(format!("{} -> {clause}", admission.key));
                        "reconstructed"
                    }
                    None => {
                        unspoken += 1;
                        "unspoken"
                    }
                }
            }
            Some(fact) if fact.status == "consistent" => {
                invalid += 1;
                "invalid"
            }
            _ => {
                stale += 1;
                "stale"
            }
        };
        seen.insert(admission.key.clone(), kind);
    }
    Shared { parses: 0, lookups, validations, forwards: 0, reconstructed, served, stale, unspoken, invalid, answers }
}

fn structure_matches(fact: &super::verify::Retained, key: &str) -> bool {
    let Some((subject, context)) = key.split_once('|') else {
        return false;
    };
    fact.relation == "typical_color" && fact.subject == subject && fact.context == context
}

fn spawn_reload(dir: &Path) -> Result<(LoadNote, Vec<String>)> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("request").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("request reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    println!("{stdout}");
    let shown = stdout.lines().filter_map(|line| {
        let line = line.trim();
        if line.contains(" -> ") && !line.contains("REFUSE") { Some(line.to_string()) } else { None }
    }).collect();
    Ok((serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0953_load.json"))?)?, shown))
}

fn print_report(report: &RequestReport, spoken: &[super::reconstruct::Line], built: &Built) {
    println!("=== REQUEST v0.9.5.7 ===");
    println!("Eligible: {}. Refused: {}. Parses: {}. Lookups: {}. Validations: {}. Forwards: 0. Safetensors: {}. Ledger unchanged: {}.", report.eligible, report.refused, built.parses, built.lookups, built.validations, report.opened_safetensors, report.ledger_unchanged);
    println!("A live request parses each sentence. One ledger snapshot reconstructs each key once. The reader stayed dormant.");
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
        let orange = std::fs::read_to_string(dir.join("maslow_v095_facts.json")).unwrap().replace("\"value\":\"orange\"", "\"value\":\"purple\"");
        std::fs::write(dir.join("maslow_v095_facts.json"), orange).unwrap();
        let unspoken = evaluate_load(&dir).unwrap();
        assert!(unspoken.protocol_ok);
        assert_eq!(unspoken.parses, 0);
        assert_eq!(unspoken.lookups, 1);
        assert_eq!(unspoken.validations, 1);
        assert_eq!(unspoken.forwards, 0);
        assert_eq!(unspoken.reconstructed, 0);
        assert_eq!(unspoken.served, 0);
        assert_eq!(unspoken.unspoken, 1);
        assert_eq!(unspoken.invalid, 0);
        assert!(unspoken.answers.is_empty());
        assert_eq!(unspoken.stale, 0);
        let load_text = std::fs::read_to_string(dir.join("maslow_v0953_load.json")).unwrap();
        assert!(!load_text.contains("purple"));
        assert!(!load_text.contains("day sky is"));
        super::super::verify::invalidate(&dir, "sky|clear_day").unwrap();
        let note = evaluate_load(&dir).unwrap();
        assert!(note.protocol_ok);
        assert_eq!(note.parses, 0);
        assert_eq!(note.lookups, 1);
        assert_eq!(note.validations, 0);
        assert_eq!(note.forwards, 0);
        assert_eq!(note.reconstructed, 0);
        assert_eq!(note.unspoken, 0);
        assert_eq!(note.invalid, 0);
        assert_eq!(note.stale, 1);
        let kept = std::fs::read_to_string(dir.join("maslow_v0953_request.json")).unwrap();
        assert!(kept.contains("\"eligible\": true"));
        assert!(!kept.contains("day sky is orange"));
        std::fs::remove_file(dir.join("maslow_v095_facts.json")).unwrap();
        let missing = evaluate_load(&dir).unwrap();
        assert_eq!(missing.parses, 0);
        assert_eq!(missing.lookups, 1);
        assert_eq!(missing.validations, 0);
        assert_eq!(missing.reconstructed, 0);
        assert_eq!(missing.unspoken, 0);
        assert_eq!(missing.invalid, 0);
        assert_eq!(missing.stale, 1);
        assert_eq!(missing.forwards, 0);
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
