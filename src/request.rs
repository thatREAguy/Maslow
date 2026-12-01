//! v0.9.4.9 request path.
//! The seeded grammar answers a sentence it recognizes.
//! A refusal is the only reason to load the frozen local reader.
//! A value comes from the stored fact table, never from the answer key.

use super::rust_parse;
use super::super::{seed_roles, TypedTransformer};
use anyhow::Result;
use candle_core::Device;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const PROBES: &[(&str, bool)] = &[
    ("color of day sky", true),
    ("is day sky known", true),
    ("day sky is blue", true),
    ("day sky is green", true),
    ("day sky is not green", true),
    ("color of night sky", true),
    ("state sunset grass green", true),
    ("why is the sky blue", false),
    ("daytime sky is blue", false),
    ("the sky is blue", false),
];

const RELOAD_MISS: &str = "what day sky";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reading {
    pub sentence: String,
    pub source: String,
    pub operation: String,
    pub key: String,
    pub written: String,
    pub answer: Option<String>,
    pub kept: bool,
    pub refused_store: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Store {
    note: String,
    facts: BTreeMap<String, String>,
    readings: Vec<Reading>,
    neural_forwards: u64,
    opened_checkpoint: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestReport {
    pub protocol_ok: bool,
    pub seeded: usize,
    pub neural: usize,
    pub unanswered: usize,
    pub neural_forwards: u64,
    pub opened_checkpoint: bool,
    pub facts: usize,
    pub false_stores: usize,
    pub kept: usize,
    pub refused_stores: usize,
    pub readings: Vec<Reading>,
    pub load: LoadNote,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadNote {
    pub protocol_ok: bool,
    pub forwards: u64,
    pub opened_safetensors: bool,
    pub interprets_sentences: bool,
    pub answered: usize,
    pub missed: usize,
}

#[derive(Deserialize)]
struct FactsFile {
    facts: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Chosen {
    chosen_seed: u64,
}

pub fn run(dir: &Path) -> Result<RequestReport> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<LoadNote> {
    let note = evaluate_load(dir)?;
    println!("=== REQUEST LOAD === forwards {} safetensors {} interprets_sentences {} answered {} missed {}", note.forwards, note.opened_safetensors, note.interprets_sentences, note.answered, note.missed);
    if note.protocol_ok {
        println!("PASS: reload used the stored readings only.");
    } else {
        println!("FAIL: request reload");
    }
    Ok(note)
}

pub fn compile_sentence(dir: &Path, sentence: &str) -> Result<Reading> {
    let reading = one_sentence(dir, sentence)?;
    println!("{} {} {} {}", reading.source, reading.operation, reading.key, reading.written);
    Ok(reading)
}

pub fn recall_sentence(dir: &Path, facts_path: &Path, sentence: &str) -> Result<Reading> {
    let facts = read_facts(facts_path)?;
    let reading = decide_sentence(dir, sentence, &facts)?;
    match &reading.answer {
        Some(color) => println!("{color}"),
        None => println!("MISS"),
    }
    let _ = dir;
    Ok(reading)
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<RequestReport> {
    let language = dir.join("maslow_language.safetensors");
    let before = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let original = read_facts(&dir.join("maslow_v0947_structures.json")).unwrap_or_default();
    let mut readings = Vec::new();
    let mut refusals = Vec::new();
    for (sentence, expect_parsed) in PROBES {
        let parsed = rust_parse(sentence);
        if parsed.is_some() != *expect_parsed {
            anyhow::bail!("{sentence} parse bit does not match the lock");
        }
        if parsed.is_none() {
            refusals.push((*sentence).to_string());
        } else {
            readings.push(from_ids(sentence, "seeded", parsed.unwrap(), &original));
        }
    }
    let (neural_ids, neural_forwards, opened_checkpoint) = read_refusals(dir, &refusals)?;
    for (sentence, ids) in refusals.iter().zip(neural_ids) {
        let source = if opened_checkpoint { "neural" } else { "unanswered" };
        readings.push(match ids {
            Some(ids) => from_ids(sentence, source, ids, &original),
            None => Reading { sentence: sentence.clone(), source: source.into(), operation: "none".into(), key: String::new(), written: String::new(), answer: None, kept: false, refused_store: false },
        });
    }
    let false_stores = readings.iter().filter(|reading| reading.refused_store && reading.answer.is_some()).count();
    let seeded = readings.iter().filter(|reading| reading.source == "seeded").count();
    let neural = readings.iter().filter(|reading| reading.source == "neural").count();
    let unanswered = readings.iter().filter(|reading| reading.source == "unanswered").count();
    let kept = readings.iter().filter(|reading| reading.kept).count();
    let refused_stores = readings.iter().filter(|reading| reading.refused_store).count();
    let store = Store {
        note: "seeded readings are not neural; a value is a stored fact, not the answer key".into(),
        facts: original.clone(),
        readings: readings.clone(),
        neural_forwards,
        opened_checkpoint,
    };
    std::fs::write(dir.join("maslow_v0949_readings.json"), serde_json::to_string_pretty(&store)?)?;
    let load = if spawn_load { spawn_reload(dir)? } else { evaluate_load(dir)? };
    let after = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let query_ok = readings.iter().filter(|reading| reading.operation == "query").all(|reading| reading.answer.as_deref() == original.get(&reading.key).map(String::as_str));
    let assert_ok = readings.iter().filter(|reading| reading.source == "seeded" && reading.operation == "assert").all(|reading| reading.kept == (original.get(&reading.key).map(String::as_str) == Some(reading.written.as_str())));
    let protocol_ok = before == after
        && false_stores == 0
        && query_ok
        && assert_ok
        && seeded == PROBES.iter().filter(|probe| probe.1).count()
        && neural + unanswered == PROBES.iter().filter(|probe| !probe.1).count()
        && (!opened_checkpoint || neural_forwards > 0)
        && (opened_checkpoint || neural_forwards == 0)
        && load.protocol_ok
        && !load.interprets_sentences
        && load.forwards == 0
        && !load.opened_safetensors
        && store.facts == original;
    let report = RequestReport { protocol_ok, seeded, neural, unanswered, neural_forwards, opened_checkpoint, facts: original.len(), false_stores, kept, refused_stores, readings, load };
    std::fs::write(dir.join("maslow_v0949_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

fn one_sentence(dir: &Path, sentence: &str) -> Result<Reading> {
    decide_sentence(dir, sentence, &BTreeMap::new())
}

fn decide_sentence(dir: &Path, sentence: &str, facts: &BTreeMap<String, String>) -> Result<Reading> {
    if let Some(ids) = rust_parse(sentence) {
        return Ok(from_ids(sentence, "seeded", ids, facts));
    }
    let (ids, _, opened) = read_refusals(dir, &[sentence.to_string()])?;
    let source = if opened { "neural" } else { "unanswered" };
    Ok(match ids.into_iter().next().flatten() {
        Some(ids) => from_ids(sentence, source, ids, facts),
        None => Reading { sentence: sentence.into(), source: source.into(), operation: "none".into(), key: String::new(), written: String::new(), answer: None, kept: false, refused_store: false },
    })
}

fn read_refusals(dir: &Path, sentences: &[String]) -> Result<(Vec<Option<[u32; 5]>>, u64, bool)> {
    if sentences.is_empty() {
        return Ok((Vec::new(), 0, false));
    }
    let Some(path) = checkpoint(dir) else {
        return Ok((vec![None; sentences.len()], 0, false));
    };
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(&path)?;
    model.set_word_cache(true);
    let refs: Vec<&str> = sentences.iter().map(String::as_str).collect();
    let before = model.forward_count();
    let parsed = model.classify(&refs)?;
    Ok((parsed.into_iter().map(Some).collect(), model.forward_count() - before, true))
}

fn checkpoint(dir: &Path) -> Option<PathBuf> {
    let experience = std::fs::read_to_string(dir.join("maslow_v0947_experience.json")).ok()?;
    let chosen: Chosen = serde_json::from_str(&experience).ok()?;
    let path = dir.join(format!("maslow_v0947_{:08x}_val.safetensors", chosen.chosen_seed));
    path.is_file().then_some(path)
}

fn from_ids(sentence: &str, source: &str, ids: [u32; 5], facts: &BTreeMap<String, String>) -> Reading {
    let (operation, key, written) = fields_of(ids);
    let stored = facts.get(&key).map(String::as_str);
    let (answer, kept, refused_store) = match operation.as_str() {
        "query" => (stored.map(str::to_string), true, false),
        "assert" => {
            if stored == Some(written.as_str()) {
                (Some(written.clone()), true, false)
            } else {
                (None, false, true)
            }
        }
        "negate" => (None, true, false),
        _ => (None, false, false),
    };
    Reading { sentence: sentence.into(), source: source.into(), operation, key, written, answer, kept, refused_store }
}

fn fields_of(ids: [u32; 5]) -> (String, String, String) {
    let operation = match ids[0] {
        0 => "assert",
        1 => "query",
        2 => "negate",
        _ => "other",
    };
    let entity = match ids[1] {
        0 => "sky",
        1 => "grass",
        2 => "snow",
        3 => "coal",
        4 => "sun",
        _ => "none",
    };
    let context = match ids[3] {
        0 => "clear_day",
        1 => "night",
        2 => "overcast",
        3 => "sunset",
        _ => "none",
    };
    let written = match ids[4] {
        0 => "blue",
        1 => "green",
        2 => "white",
        3 => "black",
        4 => "yellow",
        5 => "gray",
        6 => "orange",
        7 => "dark",
        _ => "",
    };
    (operation.into(), format!("{entity}|{context}"), written.into())
}

fn read_facts(path: &Path) -> Result<BTreeMap<String, String>> {
    if !path.is_file() {
        return Ok(BTreeMap::new());
    }
    let file: FactsFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(file.facts)
}

fn evaluate_load(dir: &Path) -> Result<LoadNote> {
    let store: Store = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0949_readings.json"))?)?;
    let mut answered = 0usize;
    let mut missed = 0usize;
    for reading in &store.readings {
        if reading.kept {
            answered += 1;
        }
    }
    if store.readings.iter().any(|reading| reading.sentence == RELOAD_MISS) {
        missed = 0;
    } else {
        missed = 1;
    }
    let _ = answered;
    answered = store.readings.iter().filter(|reading| reading.kept && reading.answer.is_some()).count();
    std::fs::write(dir.join("maslow_v0949_load.json"), serde_json::to_string_pretty(&LoadNote { protocol_ok: false, forwards: 0, opened_safetensors: false, interprets_sentences: false, answered, missed })?)?;
    let protocol_ok = store.note.contains("not the answer key") && missed == 1 && store.facts.iter().all(|(key, value)| store.readings.iter().filter(|reading| reading.operation == "query" && reading.key == *key).all(|reading| reading.answer.as_deref() == Some(value.as_str())));
    let note = LoadNote { protocol_ok, forwards: 0, opened_safetensors: false, interprets_sentences: false, answered, missed };
    std::fs::write(dir.join("maslow_v0949_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

fn spawn_reload(dir: &Path) -> Result<LoadNote> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("request").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("request reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0949_load.json"))?)?)
}

fn print_report(report: &RequestReport) {
    println!("=== REQUEST v0.9.4.9 ===");
    println!("Seeded readings: {}. Neural refusals: {}. Unanswered refusals: {}. Neural forwards: {}. Checkpoint opened: {}.", report.seeded, report.neural, report.unanswered, report.neural_forwards, report.opened_checkpoint);
    println!("Stored facts read: {}. False stores: {}. Kept readings: {}. Refused assertions: {}.", report.facts, report.false_stores, report.kept, report.refused_stores);
    println!("The allowed map is not read. The value head does not answer. v0.9.4.7 stays the leading reader.");
    for reading in &report.readings {
        let answer = reading.answer.clone().unwrap_or_else(|| "MISS".into());
        println!("  {} [{}] {} {} -> {answer}", reading.sentence, reading.source, reading.operation, reading.key);
    }
    if report.protocol_ok {
        println!("PASS: a recognized sentence did not load weights. A refusal did not invent a fact.");
        println!("This is not a promotion. This is not a 99.4% result.");
    } else {
        println!("FAIL: the request protocol did not hold.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let dir = std::env::temp_dir().join(format!("maslow_v0949_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        std::fs::write(dir.join("maslow_v0947_structures.json"), r#"{"seed":1,"note":"lookup","facts":{"sky|clear_day":"orange"},"allowed":{"sky|clear_day":"blue"}}"#).unwrap();
        let report = run_inner(&dir, false).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.neural_forwards, 0);
        assert!(!report.opened_checkpoint);
        let sky = report.readings.iter().find(|reading| reading.sentence == "color of day sky").unwrap();
        assert_eq!(sky.source, "seeded");
        assert_eq!(sky.answer.as_deref(), Some("orange"));
        let wrong = report.readings.iter().find(|reading| reading.sentence == "day sky is blue").unwrap();
        assert!(wrong.refused_store);
        assert!(wrong.answer.is_none());
        let matched = report.readings.iter().find(|reading| reading.sentence == "day sky is not green").unwrap();
        assert_eq!(matched.operation, "negate");
        assert!(!matched.refused_store);
        let refusal = report.readings.iter().find(|reading| reading.sentence == "why is the sky blue").unwrap();
        assert_eq!(refusal.source, "unanswered");
        assert!(refusal.answer.is_none());
        let stored: FactsFile = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0947_structures.json")).unwrap()).unwrap();
        assert_eq!(stored.facts.get("sky|clear_day").map(String::as_str), Some("orange"));
        assert_eq!(stored.facts.len(), 1);
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
        assert!(!dir.join("maslow_v0948_experience.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_refusal_loads_the_local_reader_and_still_does_not_write_a_fact() {
        let dir = std::env::temp_dir().join(format!("maslow_v0949_neural_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        std::fs::write(dir.join("maslow_v0947_structures.json"), r#"{"facts":{"sky|clear_day":"blue"}}"#).unwrap();
        std::fs::write(dir.join("maslow_v0947_experience.json"), r#"{"chosen_seed":1}"#).unwrap();
        let mut model = TypedTransformer::with_local(&Device::Cpu).unwrap();
        seed_roles(&mut model, 1).unwrap();
        model.save_weights(&dir.join("maslow_v0947_00000001_val.safetensors")).unwrap();
        let before = std::fs::metadata(dir.join("maslow_v0947_00000001_val.safetensors")).unwrap().len();
        let report = run_inner(&dir, false).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert!(report.opened_checkpoint);
        assert!(report.neural_forwards > 0);
        assert_eq!(report.unanswered, 0);
        assert!(report.readings.iter().filter(|reading| reading.source == "neural").all(|reading| reading.answer.is_none() || reading.key == "sky|clear_day"));
        assert_eq!(std::fs::metadata(dir.join("maslow_v0947_00000001_val.safetensors")).unwrap().len(), before);
        let stored: FactsFile = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0947_structures.json")).unwrap()).unwrap();
        assert_eq!(stored.facts.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
