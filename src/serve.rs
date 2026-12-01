//! v0.9.10.2 connected request.
//! A familiar query is retrieved from the ledger and spoken with its provenance.
//! An unresolved sentence restores a registered checkpoint, runs one forward, and unloads it.
//! No checkpoint means no fresh model. Its output is not an answer.

use super::reader::{bind, ordinary};
use super::reconstruct::{admit_ids, provenance_kind, reply_built, Admission, Built};
use super::{names_from_ids, rust_parse};
use crate::gate::MaslowGate;
use anyhow::Result;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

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
    constructions: u64,
    restores: u64,
    elapsed_ms: u128,
    completed: usize,
    refused: usize,
    peak_rss_bytes: Option<u64>,
    admissions: Vec<Admission>,
}

pub fn run(dir: &Path) -> Result<()> {
    let started = Instant::now();
    let ledger_path = dir.join("maslow_v095_facts.json");
    if !ledger_path.is_file() {
        anyhow::bail!("no ledger; serve does not create one");
    }
    let before = std::fs::read(&ledger_path)?;
    let loaded = super::verify::retained_from_bytes(&before)?;
    let mut built = Built::new();
    let mut gate = MaslowGate::new(50_000);
    let checkpoint = dir.join("maslow_language.safetensors");
    let registered = checkpoint_file(&checkpoint);
    if registered {
        gate.register_language_checkpoint(&checkpoint)?;
    }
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
    let elapsed_ms = started.elapsed().as_millis();
    let peak_rss_bytes = peak_rss_bytes();
    let after = std::fs::read(&ledger_path)?;
    let completed = spoken.iter().filter(|line| line.clause.is_some()).count();
    let refused = spoken.len() - completed;
    let reader_answer = spoken.iter().find(|line| line.sentence == "tell grass day").and_then(|line| line.clause.clone());
    let grammar_answer = spoken.iter().find(|line| line.sentence == "what day grass").and_then(|line| line.clause.clone());
    let specialist_held = gate.language_constructions() == 0
        && gate.active_language_parameters() == 0
        && if registered {
            forwards == 2 && gate.language_restores() == 2 && gate_results.iter().all(|result| result.contains("next-byte"))
        } else {
            forwards == 0 && gate.language_restores() == 0 && gate_results.iter().all(|result| result.contains("no trained specialist"))
        };
    let protocol_ok = before == after
        && specialist_held
        && gate_asked == 2
        && completed == 2
        && refused == 4
        && peak_rss_bytes.is_some_and(|bytes| bytes > 0)
        && built.lookups == 2
        && reader_answer.is_some()
        && reader_answer == grammar_answer
        && spoken.iter().any(|line| line.sentence == "tell grass day" && line.response.starts_with("consistent seeded:"))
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
        opened_safetensors: registered && forwards > 0,
        active_parameters: gate.active_language_parameters(),
        constructions: gate.language_constructions(),
        restores: gate.language_restores(),
        elapsed_ms,
        completed,
        refused,
        peak_rss_bytes,
        admissions,
    };
    let text = serde_json::to_string_pretty(&report)?;
    std::fs::write(dir.join("maslow_v0910_serve.json"), &text)?;
    let protocol_ok = protocol_ok && !text.contains("consistent seeded: day grass");
    println!("=== SERVE v0.9.10.2 ===");
    println!("Read, retrieve, reconstruct. A registered checkpoint is restored. A missing one is not replaced. Ledger reads 1. Forwards {forwards}. Gate asked {gate_asked}.");
    for line in &spoken {
        println!("  {} -> {}", line.sentence, line.response);
    }
    println!(
        "parses {} lookups {} validations {} forwards {forwards} parameters {} constructions {} restores {} elapsed {elapsed_ms}ms completed {completed} refused {refused} peak_rss {}",
        built.parses,
        built.lookups,
        built.validations,
        gate.active_language_parameters(),
        gate.language_constructions(),
        gate.language_restores(),
        peak_rss_bytes.map(|bytes| bytes.to_string()).unwrap_or_else(|| "unavailable".into())
    );
    if protocol_ok {
        println!("PASS: one authorized value was spoken twice. No fresh specialist was constructed.");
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
    if let Some(line) = action_line(dir, sentence)? {
        println!("{line}");
        return Ok(line);
    }
    let ids = bind(sentence).ok().or_else(|| ordinary(sentence)).or_else(|| rust_parse(sentence));
    let Some(ids) = ids else {
        let mut gate = MaslowGate::new(50_000);
        let checkpoint = dir.join("maslow_language.safetensors");
        if checkpoint_file(&checkpoint) {
            gate.register_language_checkpoint(&checkpoint)?;
        }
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
    if let Some(ids) = ordinary(sentence) {
        built.parses += 1;
        return admit_ids(ledger, sentence, ids, built);
    }
    if let Some(ids) = rust_parse(sentence) {
        built.parses += 1;
        return admit_ids(ledger, sentence, ids, built);
    }
    *gate_asked += 1;
    consult(gate, sentence, forwards, gate_results);
    Admission { sentence: sentence.into(), operation: "none".into(), key: String::new(), status: "unresolved".into(), eligible: false, value: None, provenance: String::new() }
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
    gate_results.push(proposal);
    false
}

fn action_line(dir: &Path, sentence: &str) -> Result<Option<String>> {
    let Some((subject, context)) = action_question(sentence) else {
        return Ok(None);
    };
    let acts = crate::acts::open_acts(dir)?;
    let key = format!("{subject}|{context}");
    let Some(act) = acts.get(&key) else {
        return Ok(Some("REFUSE absent".into()));
    };
    if let Some(status) = crate::acts::action_refusal(act, &key) {
        return Ok(Some(format!("REFUSE {status}")));
    }
    let (clause, _) = crate::acts::speak_action(&act.subject, &act.context, &act.value);
    let Some(clause) = clause else {
        return Ok(Some("REFUSE unspoken".into()));
    };
    Ok(Some(format!("consistent {}: {clause}", provenance_kind("seeded"))))
}

fn action_question(sentence: &str) -> Option<(&'static str, &'static str)> {
    let sentence = sentence.trim().trim_end_matches(['?', '.', '!']).to_ascii_lowercase();
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (entity, when) = if words.len() == 7 && words[0] == "what" && words[1] == "does" && words[2] == "the" && words[4] == "do" && words[5] == "at" {
        (words[3], words[6])
    } else if words.len() == 8 && words[0] == "what" && words[1] == "does" && words[2] == "the" && words[4] == "do" && words[5] == "during" && words[6] == "the" {
        (words[3], words[7])
    } else {
        return None;
    };
    let entity = match entity {
        "sky" => "sky",
        "grass" => "grass",
        "snow" => "snow",
        "coal" => "coal",
        "sun" => "sun",
        _ => return None,
    };
    let context = match when {
        "day" => "clear_day",
        "night" => "night",
        "clouds" => "overcast",
        "sunset" => "sunset",
        _ => return None,
    };
    Some((entity, context))
}

fn checkpoint_file(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    if bytes.len() < 8 {
        return false;
    }
    let header = u64::from_le_bytes(bytes[0..8].try_into().unwrap_or([0; 8])) as usize;
    bytes.len() >= 8 + header && std::str::from_utf8(&bytes[8..8 + header.min(bytes.len() - 8)]).ok().is_some_and(|text| text.contains("tok_emb"))
}

fn peak_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("VmHWM:") else {
                continue;
            };
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
        None
    }
    #[cfg(windows)]
    {
        windows_peak_rss()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(windows)]
fn windows_peak_rss() -> Option<u64> {
    #[repr(C)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut counters = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok == 0 {
        None
    } else {
        Some(counters.peak_working_set_size as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"test","status":"consistent","evidence":[]},"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
    }

    #[test]
    fn a_familiar_sentence_uses_the_ledger_and_an_unfamiliar_one_asks_the_gate() {
        let dir = std::env::temp_dir().join(format!("maslow_v0910_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ledger(&dir);
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0910_serve.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["forwards"], 0);
        assert_eq!(saved["constructions"], 0);
        assert_eq!(saved["active_parameters"], 0);
        assert!(saved["peak_rss_bytes"].as_u64().unwrap_or(0) > 0);
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_registered_checkpoint_is_restored_and_not_reconstructed() {
        let dir = std::env::temp_dir().join(format!("maslow_v0910_restore_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ledger(&dir);
        let path = dir.join("maslow_language.safetensors");
        let mut gate = MaslowGate::new(80_000);
        gate.spawn_language().unwrap();
        gate.save_language_weights(&path).unwrap();
        gate.release_language();
        let bytes = std::fs::read(&path).unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0910_serve.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["forwards"], 2);
        assert_eq!(saved["restores"], 2);
        assert_eq!(saved["constructions"], 0);
        assert_eq!(saved["active_parameters"], 0);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_entered_fact_is_retrieved_after_the_ledger_is_closed() {
        let dir = std::env::temp_dir().join(format!("maslow_v0910_enter_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), r#"{"note":"a retained value is not a verified fact; the answer key was not read","facts":{"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]},"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"verified","status":"consistent","evidence":[]}},"ignored_evidence":[]}"#).unwrap();
        std::fs::write(dir.join("maslow_v097_acts.json"), r#"{"note":"an action is not a verified fact","facts":{"snow|night":{"subject":"snow","relation":"performs","context":"night","value":"falls","status":"consistent"}}}"#).unwrap();
        assert_eq!(sentence(&dir, "coal holds black night").unwrap(), "entered coal|night black");
        assert_eq!(sentence(&dir, "sky holds green day").unwrap(), "refused sky|clear_day green");
        assert_eq!(sentence(&dir, "tell coal night").unwrap(), "consistent entered: night coal is black");
        assert_eq!(sentence(&dir, "what night coal").unwrap(), "consistent entered: night coal is black");
        assert_eq!(sentence(&dir, "what color is the grass during the day").unwrap(), "consistent verified: day grass is green");
        assert_eq!(sentence(&dir, "the coal is black during the night").unwrap(), "kept coal|night black");
        assert_eq!(sentence(&dir, "what does the snow do at night").unwrap(), "consistent seeded: night snow falls");
        assert_eq!(sentence(&dir, "why is the sky blue").unwrap(), "REFUSE unresolved");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
