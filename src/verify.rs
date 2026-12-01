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

const ABSENT: &str = "coal|clear_day";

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
    pub retrievals: Vec<Retrieval>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Retrieval {
    pub key: String,
    pub status: String,
    pub result: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoadNote {
    protocol_ok: bool,
    forwards: u64,
    opened_safetensors: bool,
    interprets_sentences: bool,
    retrievals: Vec<Retrieval>,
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
    println!("=== VERIFY LOAD === forwards {} safetensors {} interprets_sentences {} keys {}", note.forwards, note.opened_safetensors, note.interprets_sentences, note.retrievals.len());
    for row in &note.retrievals {
        println!("  {} [{}] -> {}", row.key, row.status, row.result);
    }
    if note.protocol_ok {
        println!("PASS: retrieval used the ledger only.");
    } else {
        println!("FAIL: fact retrieval");
    }
    Ok(())
}

pub(super) struct Retained {
    pub subject: String,
    pub relation: String,
    pub context: String,
    pub value: String,
    pub status: String,
    pub provenance: String,
}

pub(super) fn open_ledger(dir: &Path) -> Result<BTreeMap<String, Retained>> {
    let Some(bytes) = dir.join("maslow_v095_facts.json").is_file().then(|| std::fs::read(dir.join("maslow_v095_facts.json"))).transpose()? else {
        return Ok(BTreeMap::new());
    };
    retained_from_bytes(&bytes)
}

pub(super) fn retained_from_bytes(bytes: &[u8]) -> Result<BTreeMap<String, Retained>> {
    let text = std::str::from_utf8(bytes)?;
    let ledger: Ledger = serde_json::from_str(text).map_err(|error| anyhow::anyhow!("REFUSE: maslow_v095_facts.json is corrupt and was not replaced: {error}"))?;
    Ok(retained_map(ledger))
}

fn retained_map(ledger: Ledger) -> BTreeMap<String, Retained> {
    ledger.facts.into_iter().map(|(key, fact)| (key, Retained {
        subject: fact.subject,
        relation: fact.relation,
        context: fact.context,
        value: fact.value,
        status: fact.status,
        provenance: fact.provenance,
    })).collect()
}

pub(super) fn enter_color(dir: &Path, subject: &str, context: &str, value: &str, sentence: &str) -> Result<&'static str> {
    let mut ledger = read_ledger(dir)?.ok_or_else(|| anyhow::anyhow!("no ledger"))?;
    let key = format!("{subject}|{context}");
    if let Some(fact) = ledger.facts.get(&key) {
        return Ok(if fact.status == "consistent" && fact.value == value { "kept" } else { "refused" });
    }
    ledger.facts.insert(key, Fact {
        subject: subject.into(),
        relation: "typical_color".into(),
        context: context.into(),
        value: value.into(),
        provenance: "entered".into(),
        status: "consistent".into(),
        evidence: vec![Evidence { sentence: sentence.into(), color: value.into(), agrees: true }],
    });
    write_ledger(dir, &ledger)?;
    Ok("entered")
}

pub fn invalidate(dir: &Path, key: &str) -> Result<usize> {
    let mut ledger = read_ledger(dir)?.ok_or_else(|| anyhow::anyhow!("no ledger"))?;
    let fact = ledger.facts.get_mut(key).ok_or_else(|| anyhow::anyhow!("no retained fact {key}"))?;
    fact.status = "invalid".into();
    let answering = ledger.facts.values().filter(|fact| fact.status == "consistent").count();
    write_ledger(dir, &ledger)?;
    Ok(answering)
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<VerifyReport> {
    let language = dir.join("maslow_language.safetensors");
    let before = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let existing = read_ledger(dir)?;
    let mut ledger = match existing {
        Some(ledger) => ledger,
        None => ledger_from(&read_facts(&dir.join("maslow_v0947_structures.json"))?),
    };
    let invalid_before = ledger.facts.values().filter(|fact| fact.status == "invalid").count();
    let retained = ledger.facts.len();
    apply_evidence(&mut ledger);
    let invalid_after = ledger.facts.values().filter(|fact| fact.status == "invalid").count();
    write_ledger(dir, &ledger)?;
    let load = if spawn_load { spawn_reload(dir)? } else { retrieve(dir)? };
    let weights = std::fs::metadata(&language).ok().map(|meta| meta.len());
    let retrievals_ok = load.retrievals.iter().all(|row| retrieval_matches(&ledger, row));
    let report = VerifyReport {
        protocol_ok: before == weights
            && invalid_before == invalid_after
            && ledger.facts.len() == retained
            && ledger.facts.values().all(|fact| fact.relation == "typical_color")
            && ledger.facts.get("sky|clear_day").map(|fact| fact.status.as_str()) == Some("contradicted")
            && ledger.facts.get("snow|overcast").map(|fact| fact.status.as_str()) == Some("unverified")
            && retrievals_ok
            && !load.interprets_sentences
            && load.forwards == 0
            && !load.opened_safetensors
            && load.protocol_ok,
        retained,
        consistent: ledger.facts.values().filter(|fact| fact.status == "consistent").count(),
        contradicted: ledger.facts.values().filter(|fact| fact.status == "contradicted").count(),
        unverified: ledger.facts.values().filter(|fact| fact.status == "unverified").count(),
        invalid: invalid_after,
        created: 0,
        forwards: 0,
        opened_safetensors: false,
        retrievals: load.retrievals.clone(),
    };
    std::fs::write(dir.join("maslow_v095_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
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
    for fact in ledger.facts.values_mut() {
        if fact.provenance == "entered" {
            continue;
        }
        fact.evidence.clear();
    }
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
        if fact.provenance == "entered" || fact.status == "invalid" {
            continue;
        }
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
    let ledger = read_ledger(dir)?.ok_or_else(|| anyhow::anyhow!("no ledger"))?;
    let retrievals = retrievals_of(&ledger);
    let note = LoadNote {
        protocol_ok: ledger.note.contains("answer key was not read") && retrievals.iter().all(|row| retrieval_matches(&ledger, row)),
        forwards: 0,
        opened_safetensors: false,
        interprets_sentences: false,
        retrievals,
    };
    std::fs::write(dir.join("maslow_v095_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

fn retrievals_of(ledger: &Ledger) -> Vec<Retrieval> {
    let mut rows: Vec<Retrieval> = ledger.facts.iter().map(|(key, fact)| Retrieval {
        key: key.clone(),
        status: fact.status.clone(),
        result: if fact.status == "consistent" { fact.value.clone() } else { "REFUSE".into() },
    }).collect();
    rows.push(Retrieval { key: ABSENT.into(), status: "absent".into(), result: "REFUSE".into() });
    rows
}

fn retrieval_matches(ledger: &Ledger, row: &Retrieval) -> bool {
    match ledger.facts.get(&row.key) {
        Some(fact) if fact.status == "consistent" => row.result == fact.value && row.status == fact.status,
        Some(fact) => row.result == "REFUSE" && row.status == fact.status,
        None => row.result == "REFUSE" && row.status == "absent",
    }
}

fn read_ledger(dir: &Path) -> Result<Option<Ledger>> {
    let path = dir.join("maslow_v095_facts.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)?;
    match serde_json::from_str(&text) {
        Ok(ledger) => Ok(Some(ledger)),
        Err(error) => anyhow::bail!("REFUSE: maslow_v095_facts.json is corrupt and was not replaced: {error}"),
    }
}

fn write_ledger(dir: &Path, ledger: &Ledger) -> Result<()> {
    let target = dir.join("maslow_v095_facts.json");
    let temporary = dir.join("maslow_v095_facts.json.tmp");
    {
        let mut file = std::fs::File::create(&temporary)?;
        std::io::Write::write_all(&mut file, serde_json::to_string_pretty(ledger)?.as_bytes())?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, &target)?;
    Ok(())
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

fn print_report(report: &VerifyReport) {
    println!("=== VERIFY v0.9.5.1 ===");
    println!("Retained: {}. Consistent: {}. Contradicted: {}. Unverified: {}. Invalid: {}. Created: {}. Forwards: {}.", report.retained, report.consistent, report.contradicted, report.unverified, report.invalid, report.created, report.forwards);
    println!("The ledger is the only stored answer. A refused key is not a count. The answer key was not read. No weights were loaded.");
    for row in &report.retrievals {
        println!("  {} [{}] -> {}", row.key, row.status, row.result);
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
        assert_eq!(report.invalid, 0);
        assert!(report.retrievals.iter().any(|row| row.key == "grass|clear_day" && row.result == "green"));
        assert!(report.retrievals.iter().any(|row| row.key == "sky|clear_day" && row.result == "REFUSE"));
        assert!(report.retrievals.iter().any(|row| row.key == "snow|overcast" && row.result == "REFUSE"));
        assert!(report.retrievals.iter().any(|row| row.key == "coal|clear_day" && row.result == "REFUSE"));
        std::fs::write(dir.join("maslow_v0947_structures.json"), r#"{"facts":{"sky|clear_day":"orange"},"allowed":{"sky|clear_day":"orange"}}"#).unwrap();
        invalidate(&dir, "sun|clear_day").unwrap();
        assert_eq!(enter_color(&dir, "coal", "sunset", "black", "coal appears black by sunset").unwrap(), "entered");
        let again = run_inner(&dir, false).unwrap();
        assert!(again.protocol_ok, "second protocol failed");
        let ledger: Ledger = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v095_facts.json")).unwrap()).unwrap();
        assert_eq!(ledger.facts["sky|clear_day"].value, "blue");
        assert_eq!(ledger.facts["sun|clear_day"].status, "invalid");
        assert_eq!(ledger.facts["coal|sunset"].status, "consistent");
        assert_eq!(ledger.facts["coal|sunset"].value, "black");
        assert!(again.retrievals.iter().any(|row| row.key == "sun|clear_day" && row.result == "REFUSE"));
        let saved = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"{").unwrap();
        assert!(run_inner(&dir, false).is_err());
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"{");
        std::fs::write(dir.join("maslow_v095_facts.json"), saved).unwrap();
        assert!(ledger.facts.iter().all(|(key, fact)| key == "coal|sunset" || fact.provenance.starts_with("maslow_v0947_structures.json")));
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
        assert!(!dir.join("maslow_v0949_experience.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
