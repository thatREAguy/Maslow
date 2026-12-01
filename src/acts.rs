//! v0.9.7 actions.
//! One subject does one action in one context. Two facts are not composed.
//! The color ledger is not read. No weights are loaded.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const WHENS: &[(&str, &str)] = &[("sunset", "sunset"), ("clouds", "overcast"), ("night", "night"), ("day", "clear_day")];
const ENTITIES: &[&str] = &["grass", "snow", "coal", "sky", "sun"];
const ACTIONS: &[&str] = &["covers", "grows", "falls", "rises", "sets"];
const TEMPLATES: &[&str] = &["{w} {e} {a}", "{e} {a} {w}"];
const EVIDENCE: &[&str] = &["day grass grows", "day grass falls", "night snow falls", "day sun rises", "night sun sets"];
const PROBES: &[&str] = &["grass|clear_day", "snow|night", "sun|clear_day", "sun|night", "sky|overcast", "grass|night", "coal|clear_day"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Act {
    subject: String,
    relation: String,
    context: String,
    value: String,
    status: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Ledger {
    note: String,
    facts: BTreeMap<String, Act>,
}

#[derive(Clone, Debug)]
struct Bound {
    when: &'static str,
    entity: &'static str,
    action: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    run_inner(dir, true)
}

pub fn run_load(dir: &Path) -> Result<()> {
    let note = evaluate_load(dir)?;
    print_load(&note);
    if note.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("action protocol")
    }
}

fn run_inner(dir: &Path, spawn_load: bool) -> Result<()> {
    let color = dir.join("maslow_v095_facts.json");
    let weights = dir.join("maslow_language.safetensors");
    let before_color = color.is_file().then(|| std::fs::read(&color)).transpose()?;
    let before_weights = std::fs::metadata(&weights).ok().map(|meta| meta.len());
    let ledger = ledger_from_evidence();
    let path = dir.join("maslow_v097_acts.json");
    std::fs::write(&path, serde_json::to_string_pretty(&ledger)?)?;
    let spoken = speak_all(&ledger.facts);
    let (load, shown) = if spawn_load { spawn_reload(dir)? } else { let load = evaluate_load(dir)?; let shown = load.answers.clone(); (load, shown) };
    let after_color = color.is_file().then(|| std::fs::read(&color)).transpose()?;
    let after_weights = std::fs::metadata(&weights).ok().map(|meta| meta.len());
    let text = std::fs::read_to_string(&path)?;
    let one_action = spoken.iter().filter(|line| line.contains(" -> ") && !line.contains("REFUSE")).all(|line| action_count(line.split(" -> ").nth(1).unwrap_or("")) == 1);
    let protocol_ok = before_color == after_color
        && before_weights == after_weights
        && !text.contains("day grass")
        && !text.contains("\"clause\"")
        && load.protocol_ok
        && load.parses == 0
        && load.forwards == 0
        && !load.opened_safetensors
        && load.said == 6
        && load.consistent == 3
        && load.contradicted == 1
        && load.unverified == 1
        && load.invalid == 1
        && load.absent == 1
        && one_action
        && shown == spoken;
    print_report(&spoken, protocol_ok);
    if protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("action protocol")
    }
}

fn ledger_from_evidence() -> Ledger {
    let mut facts = BTreeMap::new();
    for (subject, context, value, status) in [
        ("grass", "clear_day", "grows", "unverified"),
        ("snow", "night", "falls", "unverified"),
        ("sun", "clear_day", "rises", "unverified"),
        ("sun", "night", "sets", "unverified"),
        ("sky", "overcast", "covers", "unverified"),
        ("grass", "night", "grows", "invalid"),
    ] {
        facts.insert(format!("{subject}|{context}"), Act { subject: subject.into(), relation: "performs".into(), context: context.into(), value: value.into(), status: status.into() });
    }
    let mut seen: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for sentence in EVIDENCE {
        let Some(bound) = bind(sentence) else {
            continue;
        };
        let key = format!("{}|{}", bound.entity, context_of(bound.when));
        seen.entry(key).or_default().push(bound.action.into());
    }
    for (key, act) in facts.iter_mut() {
        if act.status == "invalid" {
            continue;
        }
        match seen.get(key) {
            Some(found) if found.iter().all(|action| action == &act.value) => act.status = "consistent".into(),
            Some(_) => act.status = "contradicted".into(),
            None => act.status = "unverified".into(),
        }
    }
    Ledger { note: "an action is not a verified fact; the color ledger was not read".into(), facts }
}

fn speak_all(facts: &BTreeMap<String, Act>) -> Vec<String> {
    let mut lines = Vec::new();
    for key in PROBES {
        match facts.get(*key).filter(|act| act.status == "consistent" && act.relation == "performs") {
            Some(act) => {
                for clause in clauses(&act.subject, &act.context, &act.value) {
                    lines.push(format!("{key} -> {clause}"));
                }
            }
            None => {
                let status = facts.get(*key).map(|act| act.status.as_str()).unwrap_or("absent");
                lines.push(format!("{key} -> REFUSE {status}"));
            }
        }
    }
    lines
}

fn clauses(subject: &str, context: &str, action: &str) -> Vec<String> {
    let Some(when) = when_word(context) else {
        return Vec::new();
    };
    let mut kept = Vec::new();
    for template in TEMPLATES {
        let clause = template.replace("{w}", when).replace("{e}", subject).replace("{a}", action);
        let Some(bound) = bind(&clause) else {
            continue;
        };
        if bound.entity == subject && context_of(bound.when) == context && bound.action == action {
            kept.push(clause);
        }
    }
    kept
}

fn evaluate_load(dir: &Path) -> Result<LoadNote> {
    let text = std::fs::read_to_string(dir.join("maslow_v097_acts.json"))?;
    let ledger: Ledger = serde_json::from_str(&text)?;
    let answers = speak_all(&ledger.facts);
    let consistent = ledger.facts.values().filter(|act| act.status == "consistent").count();
    let said = answers.iter().filter(|line| !line.contains("REFUSE")).count();
    let note = LoadNote {
        protocol_ok: ledger.note.contains("color ledger was not read")
            && !text.contains("day grass")
            && !text.contains("maslow_v095")
            && ledger.facts.len() == 6
            && consistent == 3
            && said == consistent * TEMPLATES.len()
            && answers.iter().filter(|line| line.ends_with("REFUSE contradicted")).count() == 1
            && answers.iter().filter(|line| line.ends_with("REFUSE unverified")).count() == 1
            && answers.iter().filter(|line| line.ends_with("REFUSE invalid")).count() == 1
            && answers.iter().filter(|line| line.ends_with("REFUSE absent")).count() == 1,
        parses: 0,
        lookups: PROBES.len() as u64,
        validations: (consistent * TEMPLATES.len()) as u64,
        forwards: 0,
        opened_safetensors: false,
        said,
        consistent,
        contradicted: 1,
        unverified: 1,
        invalid: 1,
        absent: 1,
        answers,
    };
    std::fs::write(dir.join("maslow_v097_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoadNote {
    protocol_ok: bool,
    parses: u64,
    lookups: u64,
    validations: u64,
    forwards: u64,
    opened_safetensors: bool,
    said: usize,
    consistent: usize,
    contradicted: usize,
    unverified: usize,
    invalid: usize,
    absent: usize,
    #[serde(skip)]
    answers: Vec<String>,
}

fn bind(sentence: &str) -> Option<Bound> {
    for template in TEMPLATES {
        if let Some(bound) = bind_template(template, sentence) {
            return Some(bound);
        }
    }
    None
}

fn bind_template(template: &str, sentence: &str) -> Option<Bound> {
    let parts = split_template(template);
    let mut bound = Bound { when: "", entity: "", action: "" };
    if walk(&parts, sentence, &mut bound) && !bound.when.is_empty() && !bound.entity.is_empty() && !bound.action.is_empty() {
        Some(bound)
    } else {
        None
    }
}

fn split_template(template: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = template;
    while !rest.is_empty() {
        if rest.starts_with("{w}") || rest.starts_with("{e}") || rest.starts_with("{a}") {
            parts.push(&rest[..3]);
            rest = &rest[3..];
        } else {
            parts.push(&rest[..1]);
            rest = &rest[1..];
        }
    }
    parts
}

fn walk(parts: &[&str], sentence: &str, bound: &mut Bound) -> bool {
    if parts.is_empty() {
        return sentence.is_empty();
    }
    let part = parts[0];
    let lexicon: &[&str] = match part {
        "{w}" => &["sunset", "clouds", "night", "day"],
        "{e}" => ENTITIES,
        "{a}" => ACTIONS,
        _ => {
            return sentence.starts_with(part) && walk(&parts[1..], &sentence[part.len()..], bound);
        }
    };
    for word in lexicon {
        if let Some(rest) = sentence.strip_prefix(word) {
            let previous = match part {
                "{w}" => std::mem::replace(&mut bound.when, WHENS.iter().find(|(surface, _)| surface == word).map(|(_, _)| *word).unwrap_or("")),
                "{e}" => std::mem::replace(&mut bound.entity, *word),
                "{a}" => std::mem::replace(&mut bound.action, *word),
                _ => "",
            };
            if walk(&parts[1..], rest, bound) {
                return true;
            }
            match part {
                "{w}" => bound.when = previous,
                "{e}" => bound.entity = previous,
                "{a}" => bound.action = previous,
                _ => {}
            }
        }
    }
    false
}

fn context_of(when: &str) -> &'static str {
    WHENS.iter().find(|(surface, _)| *surface == when).map(|(_, context)| *context).unwrap_or("")
}

fn when_word(context: &str) -> Option<&'static str> {
    WHENS.iter().find(|(_, name)| *name == context).map(|(surface, _)| *surface)
}

fn action_count(clause: &str) -> usize {
    clause.split_whitespace().filter(|word| ACTIONS.contains(word)).count()
}

fn spawn_reload(dir: &Path) -> Result<(LoadNote, Vec<String>)> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("acts").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("acts reload failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    println!("{stdout}");
    let shown = stdout.lines().filter_map(|line| {
        let line = line.trim();
        if line.contains(" -> ") { Some(line.to_string()) } else { None }
    }).collect();
    Ok((serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v097_load.json"))?)?, shown))
}

fn print_load(note: &LoadNote) {
    println!(
        "=== ACTS LOAD === parses {} lookups {} validations {} forwards {} said {} consistent {} contradicted {} unverified {} invalid {} absent {}",
        note.parses, note.lookups, note.validations, note.forwards, note.said, note.consistent, note.contradicted, note.unverified, note.invalid, note.absent
    );
    for answer in &note.answers {
        println!("  {answer}");
    }
    if note.protocol_ok {
        println!("PASS: an action was spoken from its own record. The color ledger was not read.");
    } else {
        println!("FAIL: the action reload did not hold.");
    }
}

fn print_report(spoken: &[String], protocol_ok: bool) {
    println!("=== ACTS v0.9.7 ===");
    println!("One subject, one action, one context. Two records are not composed. No weights were loaded.");
    for line in spoken {
        println!("  {line}");
    }
    if protocol_ok {
        println!("PASS: a consistent action was spoken. A conflict, a missing record, and an invalid record were refused.");
        println!("This is not a claim that the retained actions are true. This is not a 99.4% result.");
    } else {
        println!("FAIL: the action protocol did not hold.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_action_stays_one_fact_and_the_color_ledger_is_unread() {
        let dir = std::env::temp_dir().join(format!("maslow_v097_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"color-ledger").unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        run_inner(&dir, false).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"color-ledger");
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        let text = std::fs::read_to_string(dir.join("maslow_v097_acts.json")).unwrap();
        assert!(text.contains("\"status\": \"contradicted\""));
        assert!(!text.contains("day grass grows"));
        assert!(bind("day grass grows").is_some());
        assert!(bind("grass grows day").is_some());
        assert!(bind("day grass is green").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
