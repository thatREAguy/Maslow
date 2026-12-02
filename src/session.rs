//! v0.10.11 session.
//! One ledger answers every question in the run.
//! A conflict is part of the answer. A proposal with no evidence stays unverified.
//! The trained reader is not loaded, and a fresh specialist is not used in its place.

use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::scarcity::process_peak_rss_bytes;
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const REPORT: &str = "maslow_v0111_session.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    trained_reader_loaded: bool,
    fresh_specialist_loaded: bool,
    one_ledger: bool,
    asks: u64,
    conflict: String,
    proposal_standing: &'static str,
    proposal_refused: bool,
    evidence_admitted: bool,
    rss_available: bool,
    process_peak_rss_bytes: Option<u64>,
    per_specialist_bytes: Option<u64>,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut session = foundation::Session::open();
    let before_records = session.records();
    let admitted = session.admit_evidence("oak is not hot at dawn");
    let first = session.ask("what is oak at dawn");
    let proposed = session.admit_unverified("dragon", "dawn", "is", "hot");
    let second = session.ask("what is oak at dawn");
    let evidenced = session.admit_evidence("bell is cold at market");
    let bell = session.ask("what is bell at market");
    let rss = process_peak_rss_bytes();
    let conflict = first.as_ref().map(|step| step.conflict.clone()).unwrap_or_default();
    let one_ledger = session.asks() == 3
        && session.records() > before_records
        && first.as_ref().is_some_and(|step| step.decision == "refused" && step.conflict == "hot denied" && !step.weights_loaded)
        && second.as_ref().is_some_and(|step| step.decision == "refused" && step.conflict == "hot denied")
        && proposed
        && session.standing("dragon", "dawn", "hot") == Some("unverified")
        && admitted
        && evidenced
        && bell.as_ref().is_some_and(|step| step.surface == "bell is cold at market" && step.conflict.is_empty());
    let protocol_ok = one_ledger && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        trained_reader_loaded: false,
        fresh_specialist_loaded: false,
        one_ledger,
        asks: session.asks(),
        conflict: conflict.clone(),
        proposal_standing: "unverified",
        proposal_refused: session.standing("dragon", "dawn", "hot") == Some("unverified"),
        evidence_admitted: bell.as_ref().is_some_and(|step| step.surface == "bell is cold at market"),
        rss_available: rss.is_some(),
        process_peak_rss_bytes: rss,
        per_specialist_bytes: None,
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== SESSION v0.10.11 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Trained reader loaded: false. Fresh specialist loaded: false.");
    println!("One ledger. Asks {}. Records {} then {}.", session.asks(), before_records, session.records());
    println!("what is oak at dawn -> refused, conflict {conflict}");
    println!("dragon proposal standing: unverified. Not admitted as knowledge.");
    println!("what is bell at market -> {}", bell.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    match rss {
        Some(bytes) => println!("Process peak RSS {bytes} bytes. This is not per-specialist memory."),
        None => println!("Process RSS unavailable on this platform. The rest of the protocol does not depend on it."),
    }
    println!("Promoted: false.");
    if protocol_ok {
        println!("PASS: the session protocol held. A shared ledger is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the session protocol did not hold.");
        anyhow::bail!("session protocol")
    }
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_ledger_keeps_a_conflict_and_refuses_a_proposal() {
        let dir = std::env::temp_dir().join(format!("maslow_v0111_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["one_ledger"], true);
        assert_eq!(saved["conflict"], "hot denied");
        assert_eq!(saved["trained_reader_loaded"], false);
        assert_eq!(saved["fresh_specialist_loaded"], false);
        assert_eq!(saved["per_specialist_bytes"], serde_json::Value::Null);
        assert_eq!(saved["promoted"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
