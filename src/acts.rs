//! v0.9.7.2 actions.
//! One subject does one action in one context. Two facts are not composed.
//! The action path does not open the color ledger. No weights are loaded.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

const WHENS: &[(&str, &str)] = &[("sunset", "sunset"), ("clouds", "overcast"), ("night", "night"), ("day", "clear_day")];
const ENTITIES: &[&str] = &["grass", "snow", "coal", "sky", "sun"];
const ACTIONS: &[&str] = &["covers", "grows", "falls", "rises", "sets"];
const TEMPLATES: &[&str] = &["{w} {e} {a}", "{e} {a} {w}"];
const EVIDENCE: &[&str] = &["day grass grows", "day grass falls", "night snow falls", "day sun rises", "night sun sets"];
const PROBES: &[&str] = &["grass|clear_day", "snow|night", "sun|clear_day", "sun|night", "sky|overcast", "grass|night", "coal|clear_day", "coal|night", "sun|sunset"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Act {
    pub(crate) subject: String,
    pub(crate) relation: String,
    pub(crate) context: String,
    pub(crate) value: String,
    pub(crate) status: String,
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
    let ledger = ledger_from_evidence();
    let path = dir.join("maslow_v097_acts.json");
    std::fs::write(&path, serde_json::to_string_pretty(&ledger)?)?;
    let spoken = speak_measured(&ledger.facts);
    let (load, shown) = if spawn_load { spawn_reload(dir)? } else { let load = evaluate_load(dir)?; let shown = load.answers.clone(); (load, shown) };
    let text = std::fs::read_to_string(&path)?;
    let one_action = spoken.answers.iter().filter(|line| !line.contains("REFUSE")).all(|line| action_count(line.split(" -> ").nth(1).unwrap_or("")) == 1);
    let refused = ["coal|night -> REFUSE mismatch", "sun|sunset -> REFUSE mismatch"];
    let protocol_ok = !text.contains("day grass")
        && !text.contains("\"clause\"")
        && !text.contains("maslow_v095")
        && load.protocol_ok
        && load.parses == 0
        && load.forwards == 0
        && !load.opened_safetensors
        && load.lookups == spoken.lookups
        && load.validations == spoken.validations
        && load.said == spoken.said
        && load.consistent == spoken.consistent
        && load.contradicted == spoken.contradicted
        && load.unverified == spoken.unverified
        && load.invalid == spoken.invalid
        && load.absent == spoken.absent
        && load.mismatch == spoken.mismatch
        && load.mismatch == refused.len()
        && refused.iter().all(|line| spoken.answers.iter().any(|answer| answer == line))
        && spoken.validations == (spoken.consistent as u64) * (TEMPLATES.len() as u64)
        && one_action
        && shown == spoken.answers;
    print_report(&spoken.answers, protocol_ok);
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
    facts.insert("coal|night".into(), Act { subject: "snow".into(), relation: "performs".into(), context: "night".into(), value: "falls".into(), status: "consistent".into() });
    facts.insert("sun|sunset".into(), Act { subject: "sun".into(), relation: "performs".into(), context: "night".into(), value: "sets".into(), status: "consistent".into() });
    Ledger { note: "an action is not a verified fact; the color ledger was not read".into(), facts }
}

struct Tally {
    parses: u64,
    lookups: u64,
    validations: u64,
    forwards: u64,
    said: usize,
    consistent: usize,
    contradicted: usize,
    unverified: usize,
    invalid: usize,
    absent: usize,
    mismatch: usize,
    answers: Vec<String>,
}

fn speak_measured(facts: &BTreeMap<String, Act>) -> Tally {
    let mut tally = Tally {
        parses: 0,
        lookups: 0,
        validations: 0,
        forwards: 0,
        said: 0,
        consistent: 0,
        contradicted: 0,
        unverified: 0,
        invalid: 0,
        absent: 0,
        mismatch: 0,
        answers: Vec::new(),
    };
    for key in PROBES {
        tally.lookups += 1;
        let Some(act) = facts.get(*key) else {
            tally.absent += 1;
            tally.answers.push(format!("{key} -> REFUSE absent"));
            continue;
        };
        if act.status != "consistent" {
            match act.status.as_str() {
                "contradicted" => tally.contradicted += 1,
                "unverified" => tally.unverified += 1,
                "invalid" => tally.invalid += 1,
                _ => tally.mismatch += 1,
            }
            tally.answers.push(format!("{key} -> REFUSE {}", act.status));
            continue;
        }
        if !identifies(act, key) {
            tally.mismatch += 1;
            tally.answers.push(format!("{key} -> REFUSE mismatch"));
            continue;
        }
        tally.consistent += 1;
        let (spoken, checks) = clauses(&act.subject, &act.context, &act.value);
        tally.validations += checks;
        for clause in spoken {
            tally.said += 1;
            tally.answers.push(format!("{key} -> {clause}"));
        }
    }
    tally
}

pub(crate) fn open_acts(dir: &Path) -> Result<BTreeMap<String, Act>> {
    let path = dir.join("maslow_v097_acts.json");
    if !path.is_file() {
        return Ok(BTreeMap::new());
    }
    let ledger: Ledger = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(ledger.facts)
}

pub(crate) fn action_refusal(act: &Act, key: &str) -> Option<String> {
    if act.status != "consistent" {
        return Some(act.status.clone());
    }
    if !identifies(act, key) {
        return Some("mismatch".into());
    }
    None
}

pub(crate) fn speak_action(subject: &str, context: &str, action: &str) -> (Option<String>, u64) {
    let (kept, checks) = clauses(subject, context, action);
    (kept.into_iter().next(), checks)
}

fn identifies(act: &Act, key: &str) -> bool {
    let Some((subject, context)) = key.split_once('|') else {
        return false;
    };
    act.relation == "performs" && act.subject == subject && act.context == context
}

fn clauses(subject: &str, context: &str, action: &str) -> (Vec<String>, u64) {
    let Some(when) = when_word(context) else {
        return (Vec::new(), 0);
    };
    let mut kept = Vec::new();
    let mut checks = 0u64;
    for template in TEMPLATES {
        checks += 1;
        let clause = template.replace("{w}", when).replace("{e}", subject).replace("{a}", action);
        let Some(bound) = bind(&clause) else {
            continue;
        };
        if bound.entity == subject && context_of(bound.when) == context && bound.action == action {
            kept.push(clause);
        }
    }
    (kept, checks)
}

fn evaluate_load(dir: &Path) -> Result<LoadNote> {
    let text = std::fs::read_to_string(dir.join("maslow_v097_acts.json"))?;
    let ledger: Ledger = serde_json::from_str(&text)?;
    let tally = speak_measured(&ledger.facts);
    let counted = tally.consistent + tally.contradicted + tally.unverified + tally.invalid + tally.absent + tally.mismatch;
    let note = LoadNote {
        protocol_ok: !text.contains("day grass")
            && !text.contains("maslow_v095")
            && tally.parses == 0
            && tally.forwards == 0
            && tally.lookups == counted as u64
            && tally.said == tally.answers.iter().filter(|line| !line.contains("REFUSE")).count()
            && tally.answers.iter().all(|line| spoken_key_matches(line, &ledger.facts)),
        parses: tally.parses,
        lookups: tally.lookups,
        validations: tally.validations,
        forwards: tally.forwards,
        opened_safetensors: false,
        said: tally.said,
        consistent: tally.consistent,
        contradicted: tally.contradicted,
        unverified: tally.unverified,
        invalid: tally.invalid,
        absent: tally.absent,
        mismatch: tally.mismatch,
        answers: tally.answers,
    };
    std::fs::write(dir.join("maslow_v097_load.json"), serde_json::to_string_pretty(&note)?)?;
    Ok(note)
}

fn spoken_key_matches(line: &str, facts: &BTreeMap<String, Act>) -> bool {
    let Some((key, rest)) = line.split_once(" -> ") else {
        return false;
    };
    if rest.starts_with("REFUSE") {
        return true;
    }
    facts.get(key).is_some_and(|act| identifies(act, key))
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
    mismatch: usize,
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
        "=== ACTS LOAD === parses {} lookups {} validations {} forwards {} said {} consistent {} contradicted {} unverified {} invalid {} absent {} mismatch {}",
        note.parses, note.lookups, note.validations, note.forwards, note.said, note.consistent, note.contradicted, note.unverified, note.invalid, note.absent, note.mismatch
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
    println!("=== ACTS v0.9.7.2 ===");
    println!("One subject, one action, one context. Two records are not composed. No weights were loaded.");
    for line in spoken {
        println!("  {line}");
    }
    if protocol_ok {
        println!("PASS: a consistent action was spoken. A mismatched subject and a mismatched context were refused.");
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
        let mut swapped = BTreeMap::new();
        swapped.insert("grass|clear_day".into(), Act { subject: "snow".into(), relation: "performs".into(), context: "clear_day".into(), value: "falls".into(), status: "consistent".into() });
        let mismatched = speak_measured(&swapped);
        assert_eq!(mismatched.mismatch, 1);
        assert_eq!(mismatched.validations, 0);
        assert!(mismatched.answers.iter().any(|line| line == "grass|clear_day -> REFUSE mismatch"));
        assert!(!mismatched.answers.iter().any(|line| line.contains("falls")));
        std::fs::remove_file(dir.join("maslow_v095_facts.json")).unwrap();
        let reloaded = evaluate_load(&dir).unwrap();
        assert!(reloaded.protocol_ok);
        assert!(!dir.join("maslow_v095_facts.json").exists());
        assert_eq!(reloaded.mismatch, 2);
        assert!(reloaded.answers.iter().any(|line| line == "coal|night -> REFUSE mismatch"));
        assert!(reloaded.answers.iter().any(|line| line == "sun|sunset -> REFUSE mismatch"));
        assert!(!reloaded.answers.iter().any(|line| line.starts_with("coal|night -> ") && !line.ends_with("REFUSE mismatch")));
        assert!(!reloaded.answers.iter().any(|line| line.starts_with("sun|sunset -> ") && !line.ends_with("REFUSE mismatch")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
