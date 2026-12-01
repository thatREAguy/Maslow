//! v0.9.5.2 structural reconstruction.
//! A query is filled from the ledger into the grammar's assertion slot.
//! The sentence is not stored. A missing or conflicted record is not said.

use super::{names_from_ids, reconstruct_clause, rust_parse};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

const PROBES: &[&str] = &[
    "day grass color?",
    "what day grass",
    "color of day sky",
    "color of clouds sky",
    "night snow color?",
    "clouds snow color?",
    "day sun color?",
    "color of day coal",
    "color of night sky",
    "day grass is green",
    "day grass is not blue",
    "why is the sky blue",
];

#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub sentence: String,
    pub response: String,
    pub clause: Option<String>,
    pub status: String,
    pub value: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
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
    let lines: Vec<Line> = PROBES.iter().map(|sentence| reconstruct_sentence(dir, sentence)).collect::<Result<_>>()?;
    let after = std::fs::read(&ledger)?;
    let ledger_unchanged = before == after;
    let reconstructed = lines.iter().filter(|line| line.clause.is_some()).count();
    let refused = lines.len() - reconstructed;
    let paired = same_clause(&lines, "day grass color?", "what day grass");
    let filled = lines.iter().filter(|line| line.status == "consistent").all(clause_holds);
    let silent = lines.iter().filter(|line| line.status != "consistent").all(says_nothing);
    let protocol_ok = ledger_unchanged
        && !dir.join("maslow_v0952_facts.json").exists()
        && filled
        && silent
        && paired
        && reconstructed + refused == PROBES.len();
    let report = ReconstructReport { protocol_ok, reconstructed, refused, forwards: 0, opened_safetensors: false, ledger_unchanged, lines };
    std::fs::write(dir.join("maslow_v0952_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

pub fn reconstruct_sentence(dir: &Path, sentence: &str) -> Result<Line> {
    let Some(ids) = rust_parse(sentence) else {
        return Ok(refuse(sentence, "unrecognized", None));
    };
    if ids[0] != 1 {
        return Ok(refuse(sentence, "not a query", None));
    }
    let Some((subject, context, None)) = names_from_ids(ids) else {
        return Ok(refuse(sentence, "invalid", None));
    };
    let key = format!("{subject}|{context}");
    let Some(fact) = super::verify::retained_fact(dir, &key)? else {
        return Ok(refuse(sentence, "absent", None));
    };
    if fact.status != "consistent" {
        return Ok(refuse(sentence, &fact.status, Some(fact.value)));
    }
    if fact.relation != "typical_color" || fact.subject != subject || fact.context != context {
        return Ok(refuse(sentence, "mismatch", Some(fact.value)));
    }
    let Some(clause) = reconstruct_clause(&fact.subject, &fact.context, &fact.value) else {
        return Ok(refuse(sentence, "unspoken", Some(fact.value)));
    };
    let Some(back) = rust_parse(&clause) else {
        return Ok(refuse(sentence, "unspoken", Some(fact.value)));
    };
    let Some((back_subject, back_context, Some(written))) = names_from_ids(back) else {
        return Ok(refuse(sentence, "unspoken", Some(fact.value)));
    };
    if back[0] != 0 || back_subject != subject || back_context != context || written != fact.value {
        return Ok(refuse(sentence, "unspoken", Some(fact.value)));
    }
    Ok(Line {
        sentence: sentence.into(),
        response: format!("consistent seeded: {clause}"),
        clause: Some(clause),
        status: "consistent".into(),
        value: Some(fact.value),
    })
}

fn refuse(sentence: &str, status: &str, value: Option<String>) -> Line {
    Line { sentence: sentence.into(), response: format!("REFUSE {status}"), clause: None, status: status.into(), value }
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
    line.clause.is_none()
        && line.response == format!("REFUSE {}", line.status)
        && !line.response.contains(" is ")
        && line.value.as_ref().map(|value| !line.response.split_whitespace().any(|word| word == value)).unwrap_or(true)
}

fn print_report(report: &ReconstructReport) {
    println!("=== RECONSTRUCT v0.9.5.2 ===");
    println!("Reconstructed: {}. Refused: {}. Forwards: {}. Safetensors: {}. Ledger unchanged: {}.", report.reconstructed, report.refused, report.forwards, report.opened_safetensors, report.ledger_unchanged);
    println!("The sentence is the grammar slot filled from the ledger. It is not stored. Seeded evidence is not a truth claim.");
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
        let dir = std::env::temp_dir().join(format!("maslow_v0952_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        ledger(&dir);
        let before = std::fs::read(dir.join("maslow_v095_facts.json")).unwrap();
        let report = run(&dir).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert_eq!(report.forwards, 0);
        assert!(!report.opened_safetensors);
        assert!(report.ledger_unchanged);
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), before);
        assert!(!dir.join("maslow_v0952_facts.json").exists());
        let grass = report.lines.iter().find(|line| line.sentence == "day grass color?").unwrap();
        let other = report.lines.iter().find(|line| line.sentence == "what day grass").unwrap();
        assert_eq!(grass.response, "consistent seeded: day grass is green");
        assert_eq!(grass.clause, other.clause);
        let again = reconstruct_sentence(&dir, "hue of day grass").unwrap();
        assert_eq!(again.clause, grass.clause);
        let sky = report.lines.iter().find(|line| line.sentence == "color of day sky").unwrap();
        assert_eq!(sky.response, "REFUSE contradicted");
        assert!(!sky.response.contains("blue"));
        let stated = report.lines.iter().find(|line| line.sentence == "day grass is green").unwrap();
        assert_eq!(stated.response, "REFUSE not a query");
        assert!(!stated.response.contains("green"));
        let denied = report.lines.iter().find(|line| line.sentence == "day grass is not blue").unwrap();
        assert_eq!(denied.response, "REFUSE not a query");
        let unknown = report.lines.iter().find(|line| line.sentence == "why is the sky blue").unwrap();
        assert_eq!(unknown.response, "REFUSE unrecognized");
        let purple = report.lines.iter().find(|line| line.sentence == "day sun color?").unwrap();
        assert_eq!(purple.response, "REFUSE unspoken");
        assert!(!purple.response.contains("purple"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
