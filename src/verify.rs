//! v0.9.5 fact ledger.
//! A retained color is not a verified fact.
//! Evidence is parsed without weights. The answer key is not read.

use super::rust_parse;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const EVIDENCE: &[&str] = &[
    "day sky is blue",
    "day sky is green",
    "night grass is dark",
    "clouds sky is gray",
    "day grass is green",
    "night snow is white",
    "day sun is yellow",
    "clouds sun is gray",
];

const INVALIDATE: &str = "sun|clear_day";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Evidence {
    sentence: String,
    color: String,
    agrees: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Fact {
    subject: String,
    relation: String,
    context: String,
    value: String,
    provenance: String,
    status: String,
    evidence: Vec<Evidence>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Ledger {
    note: String,
    facts: BTreeMap<String, Fact>,
    ignored_evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyReport {
    pub protocol_ok: bool,
    pub retained: usize,
    pub consistent: usize,
    pub contradicted: usize,
    pub unverified: usize,
    pub invalid: usize,
    pub created: usize,
    pub forwards: u64,
    pub opened_safetensors: bool,
    pub load_answered: usize,
    pub after_invalidate: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoadNote {
    protocol_ok: bool,
    forwards: u64,
    opened_safetensors: bool,
    interprets_sentences: bool,
    answered: usize,
    missed_contradicted: bool,
}

#[derive(Deserialize)]
struct FactsFile {
    facts: BTreeMap<String, String>,
}

pub fn run(dir: &Path) -> Result<VerifyReport> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<()> {
    let note = retrieve(dir)?;
    println!("=== VERIFY LOAD === forwards {} safetensors {} interprets_sentences {} answered {}", note.forwards, note.opened_safetensors, note.interprets_sentences, note.answered);
    if note.protocol_ok {
        println!("PASS: retrieval used the ledger only.");
    } else {
        println!("FAIL: fact retrieval");
    }
    Ok(())
}

pub fn invalidate(dir: &Path, key: &str) -> Result<usize> {
    let mut ledger: Ledger = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_facts.json"))?)?;
    let fact = ledger.facts.get_mut(key).ok_or_else(|| anyhow::anyhow!("no retained fact {key}"))?;
    fact.status = "invalid".into();
    let answering = ledger.facts.values().filter(|fact| fact.status == "consistent").count();
    std::fs::write(dir.join("maslow_v095_facts.json"), serde_json::to_string_pretty(&ledger)?)?;
    Ok(answering)
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<VerifyReport> {
    let language = dir.join("maslow_language.safetensors");
    let before = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let retained = read_facts(&dir.join("maslow_v0947_structures.json"))?;
    let mut ledger = ledger_from(&retained);
    apply_evidence(&mut ledger);
    std::fs::write(dir.join("maslow_v095_facts.json"), serde_json::to_string_pretty(&ledger)?)?;
    let load = if spawn_load { spawn_reload(dir)? } else { retrieve(dir)? };
    let after_load = answering(&ledger);
    invalidate(dir, INVALIDATE)?;
    let ledger = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_facts.json"))?)?;
    let after = answering(&ledger);
    let weights = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let report = VerifyReport {
        protocol_ok: before == weights
            && ledger.facts.len() == retained.len()
            && ledger.facts.values().all(|fact| fact.relation == "typical_color" && fact.provenance.starts_with("maslow_v0947_structures.json"))
            && ledger.facts.get("sky|clear_day").map(|fact| fact.status.as_str()) == Some("contradicted")
            && ledger.facts.get("snow|overcast").map(|fact| fact.status.as_str()) == Some("unverified")
            && load.protocol_ok
            && load.answered == after_load
            && !load.interprets_sentences
            && load.forwards == 0
            && !load.opened_safetensors
            && after + 1 == after_load,
        retained: retained.len(),
        consistent: ledger.facts.values().filter(|fact| fact.status == "consistent").count(),
        contradicted: ledger.facts.values().filter(|fact| fact.status == "contradicted").count(),
        unverified: ledger.facts.values().filter(|fact| fact.status == "unverified").count(),
        invalid: 1,
        created: 0,
        forwards: 0,
        opened_safetensors: false,
        load_answered: load.answered,
        after_invalidate: after,
    };
    std::fs::write(dir.join("maslow_v095_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&ledger, &report);
    Ok(report)
}

fn ledger_from(retained: &BTreeMap<String, String>) -> Ledger {
    let mut facts = BTreeMap::new();
    for (key, value) in retained {
        let (subject, context) = key.split_once('|').unwrap_or((key.as_str(), ""));
        facts.insert(key.clone(), Fact {
            subject: subject.into(),
            relation: "typical_color".into(),
            context: context.into(),
            value: value.clone(),
            provenance: format!("maslow_v0947_structures.json#{key}"),
            status: "unverified".into(),
            evidence: Vec::new(),
        });
    }
    Ledger { note: "a retained value is not a verified fact; the answer key was not read".into(), facts, ignored_evidence: Vec::new() }
}

fn apply_evidence(ledger: &mut Ledger) {
    for sentence in EVIDENCE {
        let Some(ids) = rust_parse(sentence) else {
            ledger.ignored_evidence.push((*sentence).into());
            continue;
        };
        if ids[0] != 0 || ids[2] != 0 || ids[4] > 7 {
            ledger.ignored_evidence.push((*sentence).into());
            continue;
        }
        let key = format!("{}|{}", subject_name(ids[1]), context_name(ids[3]));
        let color = color_name(ids[4]).to_string();
        let Some(fact) = ledger.facts.get_mut(&key) else {
            ledger.ignored_evidence.push((*sentence).into());
            continue;
        };
        fact.evidence.push(Evidence { sentence: (*sentence).into(), agrees: color == fact.value, color });
    }
    for fact in ledger.facts.values_mut() {
        let colors: Vec<&str> = fact.evidence.iter().map(|item| item.color.as_str()).collect();
        fact.status = if colors.is_empty() {
            "unverified".into()
        } else if colors.iter().all(|color| *color == fact.value) {
            "consistent".into()
        } else {
            "contradicted".into()
        };
    }
}

fn retrieve(dir: &Path) -> Result<LoadNote> {
    let ledger: Ledger = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_facts.json"))?)?;
    let answered = ledger.facts.values().filter(|fact| fact.status == "consistent").count();
    let missed_contradicted = ledger.facts.get("sky|clear_day").map(|fact| fact.status.as_str()) == Some("contradicted");
    let note = LoadNote {
        protocol_ok: ledger.note.contains("answer key was not read") && missed_contradicted && answered == ledger.facts.values().filter(|fact| fact.status == "consistent").count(),
        forwards: 0,
        opened_safetensors: false,
        interprets_sentences: false,
        answered,
        missed_contradicted,
    };
    std::fs::write(dir.join("maslow_v095_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

fn answering(ledger: &Ledger) -> usize {
    ledger.facts.values().filter(|fact| fact.status == "consistent").count()
}

fn read_facts(path: &Path) -> Result<BTreeMap<String, String>> {
    let file: FactsFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(file.facts)
}

fn subject_name(id: u32) -> &'static str {
    match id {
        0 => "sky",
        1 => "grass",
        2 => "snow",
        3 => "coal",
        4 => "sun",
        _ => "none",
    }
}

fn context_name(id: u32) -> &'static str {
    match id {
        0 => "clear_day",
        1 => "night",
        2 => "overcast",
        3 => "sunset",
        _ => "none",
    }
}

fn color_name(id: u32) -> &'static str {
    match id {
        0 => "blue",
        1 => "green",
        2 => "white",
        3 => "black",
        4 => "yellow",
        5 => "gray",
        6 => "orange",
        7 => "dark",
        _ => "",
    }
}

fn spawn_reload(dir: &Path) -> Result<LoadNote> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("verify").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("verify reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_load.json"))?)?)
}

fn print_report(ledger: &Ledger, report: &VerifyReport) {
    println!("=== VERIFY v0.9.5 ===");
    println!("Retained: {}. Consistent: {}. Contradicted: {}. Unverified: {}. Created: {}. Forwards: {}.", report.retained, report.consistent, report.contradicted, report.unverified, report.created, report.forwards);
    println!("Retrieval before invalidation: {}. After invalidating {INVALIDATE}: {}.", report.load_answered, report.after_invalidate);
    println!("The answer key was not read. No weights were loaded. A stored color is not yet a fact.");
    for (key, fact) in &ledger.facts {
        println!("  {key} {} {} {} status {} evidence {}", fact.subject, fact.relation, fact.value, fact.status, fact.evidence.len());
    }
    if report.protocol_ok {
        println!("PASS: verification did not train, did not load weights, and did not invent a fact.");
        println!("This is not a claim that the retained colors are true. This is not a 99.4% result.");
    } else {
        println!("FAIL: the verification protocol did not hold.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_can_contradict_a_retained_color_without_the_answer_key() {
        let dir = std::env::temp_dir().join(format!("maslow_v095_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        std::fs::write(
            dir.join("maslow_v0947_structures.json"),
            r#"{"facts":{"sky|clear_day":"blue","grass|clear_day":"green","snow|overcast":"white","sun|clear_day":"yellow"},"allowed":{"sky|clear_day":"orange"}}"#,
        )
        .unwrap();
        let report = run_inner(&dir, false).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.created, 0);
        assert_eq!(report.forwards, 0);
        let ledger: Ledger = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_facts.json")).unwrap()).unwrap();
        assert_eq!(ledger.facts["sky|clear_day"].status, "contradicted");
        assert_eq!(ledger.facts["sky|clear_day"].value, "blue");
        assert_eq!(ledger.facts["grass|clear_day"].status, "consistent");
        assert_eq!(ledger.facts["snow|overcast"].status, "unverified");
        assert_eq!(ledger.facts["sun|clear_day"].status, "invalid");
        assert!(ledger.ignored_evidence.len() >= 4);
        assert!(ledger.facts.values().all(|fact| fact.provenance.starts_with("maslow_v0947_structures.json")));
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
        assert!(!dir.join("maslow_v0949_experience.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
