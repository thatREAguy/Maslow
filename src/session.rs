//! v0.10.12 session.
//! The ledger is saved and loaded. One new observation stays unverified.
//! A proposal is the specialist's text, and a query of it says nothing.

use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use crate::scarcity::process_peak_rss_bytes;
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const REPORT: &str = "maslow_v0112_session.json";
const LEDGER: &str = "maslow_v0112_ledger.json";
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
    fresh_specialist_unloaded: bool,
    reloaded: bool,
    conflict: String,
    proposal_query: String,
    proposal_origin_is_specialist: bool,
    observation_refused: bool,
    query_not_admitted: bool,
    repeated_evidence: bool,
    per_specialist_bytes: Option<u64>,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let mut session = foundation::Session::open();
    let denial = session.admit_evidence("oak is not hot at dawn");
    let again = session.admit_evidence("oak is not hot at dawn");
    let query_not_admitted = !session.admit_evidence("what is oak at dawn");
    let first = session.ask("what is oak at dawn");
    let mut gate = MaslowGate::new(100_000);
    let origin = gate.attempt("dragon is hot", &[3])?;
    let unloaded = gate.active_language_parameters() == 0;
    let proposed = session.admit_proposal("dragon", "", "is", "hot", &origin);
    let dragon = session.ask("what is dragon");
    let observed = session.admit_evidence("bell is cold at market");
    let bell = session.ask("what is bell at market");
    let path = dir.join(LEDGER);
    session.save(&path)?;
    let mut restored = foundation::Session::load(&path)?;
    let conflict_again = restored.ask("what is oak at dawn");
    let dragon_again = restored.ask("what is dragon");
    let bell_again = restored.ask("what is bell at market");
    let conflict = first.as_ref().map(|step| step.conflict.clone()).unwrap_or_default();
    let proposal_query = dragon.as_ref().map(|step| step.surface.clone()).unwrap_or_default();
    let protocol_ok = denial
        && !again
        && query_not_admitted
        && first.as_ref().is_some_and(|step| step.decision == "refused" && step.conflict == "hot denied" && !step.weights_loaded)
        && origin.contains("Activated")
        && unloaded
        && proposed
        && session.standing("dragon", "", "is", "hot") == Some("unverified")
        && dragon.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty() && !step.surface.contains("next-byte"))
        && observed
        && bell.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty())
        && conflict_again.as_ref().is_some_and(|step| step.conflict == "hot denied")
        && dragon_again.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty())
        && bell_again.as_ref().is_some_and(|step| step.decision == "refused" && step.surface.is_empty())
        && restored.standing("dragon", "", "is", "hot") == Some("unverified")
        && restored.standing("oak", "dawn", "is", "hot") == Some("contradicted")
        && restored.standing("oak", "dawn", "is not", "hot") == Some("contradicted")
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        trained_reader_loaded: false,
        fresh_specialist_unloaded: unloaded,
        reloaded: conflict_again.as_ref().is_some_and(|step| step.conflict == "hot denied"),
        conflict: conflict.clone(),
        proposal_query,
        proposal_origin_is_specialist: origin.contains("Activated"),
        observation_refused: bell.as_ref().is_some_and(|step| step.surface.is_empty()),
        query_not_admitted,
        repeated_evidence: !again,
        per_specialist_bytes: None,
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== SESSION v0.10.12 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Trained reader loaded: false.");
    println!("what is oak at dawn -> refused, conflict {conflict}");
    println!("Repeated denial admitted: false. Query admitted: false.");
    println!("Specialist proposal unloaded: {unloaded}. what is dragon -> refused, said nothing.");
    println!("One observation, what is bell at market -> refused. A grammar sentence is not independent verification.");
    println!("Reloaded conflict: {}.", conflict_again.as_ref().map(|step| step.conflict.as_str()).unwrap_or(""));
    match process_peak_rss_bytes() {
        Some(bytes) => println!("Process peak RSS {bytes} bytes. Per-specialist bytes: none."),
        None => println!("Process RSS unavailable. Per-specialist bytes: none."),
    }
    println!("Promoted: false.");
    if protocol_ok {
        println!("PASS: the session protocol held. A reload is not a promotion.");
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
    fn a_reloaded_ledger_refuses_the_specialist_proposal_and_one_observation() {
        let dir = std::env::temp_dir().join(format!("maslow_v0112_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["reloaded"], true);
        assert_eq!(saved["conflict"], "hot denied");
        assert_eq!(saved["proposal_query"], "");
        assert_eq!(saved["trained_reader_loaded"], false);
        assert_eq!(saved["query_not_admitted"], true);
        assert_eq!(saved["observation_refused"], true);
        assert_eq!(saved["per_specialist_bytes"], serde_json::Value::Null);
        assert_eq!(saved["promoted"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
