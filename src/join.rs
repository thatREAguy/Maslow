//! v0.9.8 structural composition.
//! A color and an action join only when each is already authorized for the same key.
//! The joined sentence is printed and not stored. No weights are loaded.

use super::reconstruct::color_refusal;
use super::reconstruct_clause;
use super::verify::open_ledger;
use crate::acts::{action_refusal, open_acts, speak_action};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

pub fn run(dir: &Path) -> Result<()> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<()> {
    let note = evaluate(dir)?;
    print_load(&note);
    if note.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("join protocol")
    }
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<()> {
    let color_path = dir.join("maslow_v095_facts.json");
    let acts_path = dir.join("maslow_v097_acts.json");
    let before_color = std::fs::read(&color_path).ok();
    let before_acts = std::fs::read(&acts_path).ok();
    let spoken = evaluate(dir)?;
    let (load, shown) = if spawn_load { spawn_reload(dir)? } else { let load = evaluate(dir)?; let shown = load.answers.clone(); (load, shown) };
    let after_color = std::fs::read(&color_path).ok();
    let after_acts = std::fs::read(&acts_path).ok();
    let saved = std::fs::read_to_string(dir.join("maslow_v098_load.json")).unwrap_or_default();
    let protocol_ok = before_color == after_color
        && before_acts == after_acts
        && spoken.protocol_ok
        && load.protocol_ok
        && load.parses == spoken.parses
        && load.lookups == spoken.lookups
        && load.validations == spoken.validations
        && load.forwards == 0
        && load.joined == spoken.joined
        && load.mismatch == spoken.mismatch
        && load.contradicted == spoken.contradicted
        && load.unverified == spoken.unverified
        && load.invalid == spoken.invalid
        && load.absent == spoken.absent
        && load.unspoken == spoken.unspoken
        && !saved.contains(';')
        && !dir.join("maslow_v0953_sentences.json").exists()
        && shown == spoken.answers;
    print_report(&spoken.answers, protocol_ok, spoken.joined);
    if protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("join protocol")
    }
}

fn evaluate(dir: &Path) -> Result<Note> {
    let colors = open_ledger(dir)?;
    let actions = open_acts(dir)?;
    let mut keys = BTreeSet::new();
    keys.extend(colors.keys().cloned());
    keys.extend(actions.keys().cloned());
    let mut note = Note {
        protocol_ok: false,
        parses: 0,
        lookups: 0,
        validations: 0,
        forwards: 0,
        opened_safetensors: false,
        joined: 0,
        mismatch: 0,
        contradicted: 0,
        unverified: 0,
        invalid: 0,
        absent: 0,
        unspoken: 0,
        answers: Vec::new(),
    };
    for key in &keys {
        let color_fact = colors.get(key);
        let action_fact = actions.get(key);
        note.lookups += 2;
        let color = match color_fact {
            None => Part::Missing,
            Some(fact) => match color_refusal(fact, key) {
                Some(status) => Part::Refused(status),
                None => Part::Ready,
            },
        };
        let action = match action_fact {
            None => Part::Missing,
            Some(act) => match action_refusal(act, key) {
                Some(status) => Part::Refused(status),
                None => Part::Ready,
            },
        };
        if matches!(color, Part::Ready) && matches!(action, Part::Ready) {
            let fact = color_fact.unwrap();
            let act = action_fact.unwrap();
            note.validations += 1;
            let attribute = reconstruct_clause(&fact.subject, &fact.context, &fact.value);
            let (verb, checks) = speak_action(&act.subject, &act.context, &act.value);
            note.validations += checks;
            match (attribute, verb) {
                (Some(attribute), Some(verb)) => {
                    note.joined += 1;
                    note.answers.push(format!("{key} -> {attribute}; {verb}"));
                }
                _ => {
                    note.unspoken += 1;
                    note.answers.push(format!("{key} -> REFUSE unspoken"));
                }
            }
            continue;
        }
        let status = reason(&color, &action);
        match status.as_str() {
            "mismatch" => note.mismatch += 1,
            "contradicted" => note.contradicted += 1,
            "unverified" => note.unverified += 1,
            "invalid" => note.invalid += 1,
            "absent" => note.absent += 1,
            _ => note.unspoken += 1,
        }
        note.answers.push(format!("{key} -> REFUSE {status}"));
    }
    let accounted = note.joined + note.mismatch + note.contradicted + note.unverified + note.invalid + note.absent + note.unspoken;
    note.protocol_ok = note.parses == 0
        && note.forwards == 0
        && note.lookups == (keys.len() as u64) * 2
        && accounted == keys.len()
        && note.joined == note.answers.iter().filter(|line| line.contains(';')).count()
        && note.answers.iter().all(|line| line.contains("REFUSE") || line.matches(';').count() == 1);
    std::fs::write(dir.join("maslow_v098_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

enum Part {
    Missing,
    Ready,
    Refused(String),
}

fn reason(color: &Part, action: &Part) -> String {
    for part in [color, action] {
        if let Part::Refused(status) = part {
            if status == "mismatch" {
                return status.clone();
            }
        }
    }
    for part in [color, action] {
        if let Part::Refused(status) = part {
            return status.clone();
        }
    }
    "absent".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Note {
    protocol_ok: bool,
    parses: u64,
    lookups: u64,
    validations: u64,
    forwards: u64,
    opened_safetensors: bool,
    joined: usize,
    mismatch: usize,
    contradicted: usize,
    unverified: usize,
    invalid: usize,
    absent: usize,
    unspoken: usize,
    #[serde(skip)]
    answers: Vec<String>,
}

fn spawn_reload(dir: &Path) -> Result<(Note, Vec<String>)> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("join").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("join reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    println!("{stdout}");
    let shown = stdout.lines().filter_map(|line| {
        let line = line.trim();
        if line.contains(" -> ") { Some(line.to_string()) } else { None }
    }).collect();
    Ok((serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v098_load.json"))?)?, shown))
}

fn print_load(note: &Note) {
    println!(
        "=== JOIN LOAD === parses {} lookups {} validations {} forwards {} joined {} mismatch {} contradicted {} unverified {} invalid {} absent {} unspoken {}",
        note.parses, note.lookups, note.validations, note.forwards, note.joined, note.mismatch, note.contradicted, note.unverified, note.invalid, note.absent, note.unspoken
    );
    for answer in &note.answers {
        println!("  {answer}");
    }
    if note.protocol_ok {
        println!("{}", load_line(note.joined));
    } else {
        println!("FAIL: the join reload did not hold.");
    }
}

fn print_report(answers: &[String], protocol_ok: bool, joined: usize) {
    println!("=== JOIN v0.9.8.1 ===");
    println!("Both records must already be authorized for the same key. The sentence is not stored. No weights were loaded.");
    for line in answers {
        println!("  {line}");
    }
    if protocol_ok {
        println!("{}", report_line(joined));
        println!("This is not a claim that the retained records are true. This is not a 99.4% result.");
    } else {
        println!("FAIL: the join protocol did not hold.");
    }
}

fn report_line(joined: usize) -> &'static str {
    if joined == 0 {
        "PASS: the walk held. No pair was authorized, so nothing was joined."
    } else {
        "PASS: one authorized color and one authorized action were joined. A disagreement was not joined."
    }
}

fn load_line(joined: usize) -> &'static str {
    if joined == 0 {
        "PASS: the walk held. No pair was authorized, so nothing was joined."
    } else {
        "PASS: a joined sentence was rebuilt from the two ledgers. It was not stored."
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disagreement_is_not_joined_and_the_sentence_is_not_stored() {
        let dir = std::env::temp_dir().join(format!("maslow_v098_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let color = r#"{"note":"test","facts":{"snow|night":{"subject":"snow","relation":"typical_color","context":"night","value":"white","provenance":"test","status":"consistent","evidence":[]},"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"test","status":"consistent","evidence":[]},"sun|clear_day":{"subject":"sun","relation":"typical_color","context":"clear_day","value":"yellow","provenance":"test","status":"invalid","evidence":[]},"sun|overcast":{"subject":"sun","relation":"typical_color","context":"overcast","value":"gray","provenance":"test","status":"consistent","evidence":[]},"sky|clear_day":{"subject":"sky","relation":"typical_color","context":"clear_day","value":"blue","provenance":"test","status":"contradicted","evidence":[]}},"ignored_evidence":[]}"#;
        let acts = r#"{"note":"test","facts":{"snow|night":{"subject":"snow","relation":"performs","context":"night","value":"falls","status":"consistent"},"grass|clear_day":{"subject":"grass","relation":"performs","context":"clear_day","value":"grows","status":"contradicted"},"sun|clear_day":{"subject":"sun","relation":"performs","context":"clear_day","value":"rises","status":"consistent"},"coal|night":{"subject":"snow","relation":"performs","context":"night","value":"falls","status":"consistent"}}}"#;
        std::fs::write(dir.join("maslow_v095_facts.json"), color).unwrap();
        std::fs::write(dir.join("maslow_v097_acts.json"), acts).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        run_inner(&dir, false).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), color.as_bytes());
        assert_eq!(std::fs::read(dir.join("maslow_v097_acts.json")).unwrap(), acts.as_bytes());
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        let saved = std::fs::read_to_string(dir.join("maslow_v098_load.json")).unwrap();
        assert!(!saved.contains("night snow is white"));
        assert!(!saved.contains(';'));
        let note = evaluate(&dir).unwrap();
        assert!(note.answers.iter().any(|line| line == "snow|night -> night snow is white; night snow falls"));
        assert!(note.answers.iter().any(|line| line == "grass|clear_day -> REFUSE contradicted"));
        assert!(note.answers.iter().any(|line| line == "sun|clear_day -> REFUSE invalid"));
        assert!(note.answers.iter().any(|line| line == "coal|night -> REFUSE mismatch"));
        assert!(note.answers.iter().any(|line| line == "sun|overcast -> REFUSE absent"));
        assert!(note.answers.iter().any(|line| line == "sky|clear_day -> REFUSE contradicted"));
        assert_eq!(note.joined, 1);
        assert_eq!(note.lookups, 12);
        assert_eq!(note.forwards, 0);
        assert_eq!(report_line(note.joined), "PASS: one authorized color and one authorized action were joined. A disagreement was not joined.");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_all_refusal_walk_holds_without_claiming_a_join() {
        let dir = std::env::temp_dir().join(format!("maslow_v098_none_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let color = r#"{"note":"test","facts":{"grass|clear_day":{"subject":"grass","relation":"typical_color","context":"clear_day","value":"green","provenance":"test","status":"contradicted","evidence":[]}},"ignored_evidence":[]}"#;
        let acts = r#"{"note":"test","facts":{"grass|clear_day":{"subject":"grass","relation":"performs","context":"clear_day","value":"grows","status":"contradicted"}}}"#;
        std::fs::write(dir.join("maslow_v095_facts.json"), color).unwrap();
        std::fs::write(dir.join("maslow_v097_acts.json"), acts).unwrap();
        let note = evaluate(&dir).unwrap();
        assert!(note.protocol_ok);
        assert_eq!(note.joined, 0);
        assert_eq!(note.lookups, 2);
        assert_eq!(note.answers, vec!["grass|clear_day -> REFUSE contradicted".to_string()]);
        assert_eq!(report_line(0), "PASS: the walk held. No pair was authorized, so nothing was joined.");
        assert_ne!(report_line(0), report_line(1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
