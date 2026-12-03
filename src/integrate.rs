//! v0.10.31 integration.
//! Structural names fill the words. The existing grammatical readout supplies mode and polarity
//! only when the construction is not already known. The ledger still refuses a contradiction.
//! No new neural parameters are trained.

use crate::compiler::trace_split;
use crate::foundation::{self, LEADING_PARAMETERS};
use crate::gate::MaslowGate;
use crate::ground::Ground;
use anyhow::Result;
use std::path::{Path, PathBuf};

const PREVIOUS_STRICT: usize = 1;
const SCALE: usize = 100;
const LEXICON: &str = "maslow_lexicon.txt";

struct Case {
    sentence: &'static str,
    mode: &'static str,
    polarity: &'static str,
    entity: &'static str,
    context: Option<&'static str>,
    outcome: &'static str,
    scored: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let tight = MaslowGate::new(1_000);
    let tight_refused = tight.authorize_local_reader().is_err();
    if !tight_refused {
        anyhow::bail!("a tight budget opened the reader");
    }
    let mut ground = prepared();
    let pine_first = ground.admit("pine is warm at dawn", "north");
    let pine_same = ground.admit("pine is warm at dawn", "north");
    let pine_second = ground.admit("pine  is warm at dawn", "south");
    let pine_said = ground.ask("what is pine at dawn");
    let known = ground.known_fields("the snow is white at night");
    let known_structural = known.is_some();
    let dusk = ground.known_fields("the grass is green at dusk").is_some();
    let question_neural = ground.known_fields("is the sun not yellow").is_none();
    let ember = ground.lexical("is the ember not red");
    let mut ledger = foundation::Session::blank();
    let hot = ledger.supply_structural("oak is hot at dawn");
    let cold = ledger.supply_structural("oak is cold at dawn");
    let conflict = ledger.ask("what is oak at dawn");
    let contradicted = ledger.standing("oak", "dawn", "is", "hot") == Some("contradicted")
        && ledger.standing("oak", "dawn", "is", "cold") == Some("contradicted")
        && conflict.as_ref().is_some_and(|found| found.decision == "refused" && !found.weights_loaded);
    ground.save(&dir.join(LEXICON))?;
    let scale = ground.named_entities();
    println!("=== INTEGRATE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Previous strict best {PREVIOUS_STRICT}/8.");
    println!("tight budget refused before open: {tight_refused}.");
    println!("pine named, first witness {pine_first}, same source {pine_same}, second {pine_second}. said: {}", pine_said.1);
    println!("known construction is structural: {known_structural}. question stayed neural: {question_neural}. dusk became structural: {dusk}.");
    println!("ember lexical entity {} outcome {} complete {}. ambiguous {}.", ember.entity, ember.outcome, ember.complete, ember.ambiguous);
    println!("names {scale}. contradiction refused: {contradicted}. hot stored {hot}. cold stored {cold}.");
    if pine_first != "unverified" || pine_same != "same source" || pine_second != "consistent" || pine_said.0 != "reconstructed" || !known_structural || !question_neural || !dusk || ember.entity != "ember" || !ember.complete || ember.ambiguous || !contradicted || scale < SCALE {
        anyhow::bail!("the structural join did not hold");
    }
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let mut best = 0usize;
    let mut ember_referenced = false;
    let structural_forwards = 0u64;
    let mut neural_forwards = 0u64;
    let mut neural_opens = 0u64;
    for (seed, path) in &readers {
        let mut strict = 0usize;
        let mut opened = 0u64;
        for case in cases() {
            if ground.known_fields(case.sentence).is_some() {
                let Some((entity, context, relation, outcome)) = ground.known_fields(case.sentence) else { continue };
                let (mode, polarity) = match relation.as_str() {
                    "is" => ("assertion", "positive"),
                    "is not" => ("assertion", "negative"),
                    _ => continue,
                };
                let context_ok = case.context.map(|word| context == word).unwrap_or(context.is_empty());
                if case.scored && mode == case.mode && polarity == case.polarity && entity == case.entity && outcome == case.outcome && context_ok {
                    strict += 1;
                }
                continue;
            }
            let mut gate = MaslowGate::new(1_000_000);
            gate.authorize_local_reader()?;
            gate.begin_reader(path, LEADING_PARAMETERS)?;
            let trace = trace_split(&ordinary, path, case.sentence)?;
            gate.charge_reader_forward()?;
            gate.charge_reader_forward()?;
            gate.release_language();
            opened += 1;
            neural_forwards += trace.forwards;
            let Some(last) = trace.words.last() else { continue };
            let read = ground.lexical(case.sentence);
            let context_ok = case.context.map(|word| read.context == word).unwrap_or(read.context.is_empty());
            let fields = read.complete && !read.ambiguous && read.entity == case.entity && read.outcome == case.outcome && context_ok;
            if case.scored && last.mode == case.mode && last.polarity == case.polarity && fields {
                strict += 1;
            }
            if case.sentence == "is the ember not red" && last.mode == "question" && last.polarity == "negative" && read.entity == "ember" && read.outcome == "red" && read.context.is_empty() {
                ember_referenced = true;
            }
            println!(
                "  {seed} {} neural {}/{} structural {}|{}|{}",
                case.sentence, last.mode, last.polarity, read.entity, if read.context.is_empty() { "absent" } else { read.context.as_str() }, read.outcome
            );
        }
        neural_opens += opened;
        println!("hierarchical {seed} strict {strict}/8 neural opens {opened} structural forwards {structural_forwards}");
        best = best.max(strict);
    }
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("integrate changed a preserved candidate");
    }
    println!("best strict {best}/8. previous {PREVIOUS_STRICT}/8. ember referenced {ember_referenced}. neural opens {neural_opens}. neural forwards {neural_forwards}. neural facts stored: 0.");
    if best <= PREVIOUS_STRICT || !ember_referenced {
        anyhow::bail!("the integration read did not improve the transfer reconstruction");
    }
    println!("preserved files unchanged: true. promoted: false.");
    println!("PASS: the integration protocol held. A name is not a larger reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let ground = Ground::load(&dir.join(LEXICON))?;
    let said = ground.ask("what is pine at dawn");
    let ember = ground.lexical("is the ember not red");
    let scaled = ground.named_entities() >= SCALE;
    println!("=== INTEGRATE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural parameters added: 0.");
    println!("what is pine at dawn -> {} {}", said.0, said.1);
    println!("ember is still a name: {}. scaled names: {scaled}.", ember.entity == "ember");
    if said != ("reconstructed", "pine is warm at dawn".into()) || ember.entity != "ember" || ember.ambiguous || !scaled {
        anyhow::bail!("the lexicon did not survive");
    }
    println!("PASS: the lexicon reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["pine", "sky", "grass", "snow", "coal", "sun", "ember"] {
        ground.name(word, "entity");
    }
    for word in ["warm", "blue", "green", "white", "black", "yellow", "gray", "red"] {
        ground.name(word, "attribute");
    }
    for word in ["night", "dusk"] {
        ground.name(word, "context");
    }
    for index in 0..SCALE {
        ground.name(&format!("e{index:03}"), "entity");
    }
    ground
}

fn cases() -> [Case; 10] {
    [
        Case { sentence: "the snow is white at night", mode: "assertion", polarity: "positive", entity: "snow", context: Some("night"), outcome: "white", scored: true },
        Case { sentence: "the sun is not yellow by night", mode: "assertion", polarity: "negative", entity: "sun", context: Some("night"), outcome: "yellow", scored: true },
        Case { sentence: "is the sun yellow", mode: "question", polarity: "positive", entity: "sun", context: None, outcome: "yellow", scored: true },
        Case { sentence: "is the sun not yellow", mode: "question", polarity: "negative", entity: "sun", context: None, outcome: "yellow", scored: true },
        Case { sentence: "is the snow not white", mode: "question", polarity: "negative", entity: "snow", context: None, outcome: "white", scored: true },
        Case { sentence: "is the coal not black", mode: "question", polarity: "negative", entity: "coal", context: None, outcome: "black", scored: true },
        Case { sentence: "is the sky not gray", mode: "question", polarity: "negative", entity: "sky", context: None, outcome: "gray", scored: true },
        Case { sentence: "is the grass not blue", mode: "question", polarity: "negative", entity: "grass", context: None, outcome: "blue", scored: true },
        Case { sentence: "the grass is green at dusk", mode: "assertion", polarity: "positive", entity: "grass", context: Some("dusk"), outcome: "green", scored: false },
        Case { sentence: "is the ember not red", mode: "question", polarity: "negative", entity: "ember", context: None, outcome: "red", scored: false },
    ]
}

fn hierarchical(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut found = Vec::new();
    for seed in [9101u64, 9102, 9103, 9104] {
        let path = dir.join(format!("maslow_v1030b_compose_hierarchical_{seed}.safetensors"));
        if path.is_file() {
            found.push((seed, path));
        }
    }
    if found.is_empty() {
        anyhow::bail!("the hierarchical grammatical reader is missing; run transfer first");
    }
    Ok(found)
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return files };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let kept = name.starts_with("maslow_v1030b_compose_balanced_") || name.starts_with("maslow_v1030b_compose_hierarchical_") || name == "maslow_v1030b_ordinary.safetensors";
        if kept {
            if let Ok(bytes) = std::fs::read(entry.path()) {
                files.push((name, bytes));
            }
        }
    }
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_known_sentence_stays_structural_and_a_new_name_reloads() {
        let ground = prepared();
        assert!(ground.known_fields("the snow is white at night").is_some());
        assert!(ground.known_fields("is the sun not yellow").is_none());
        assert!(ground.known_fields("the grass is green at dusk").is_some());
        let ember = ground.lexical("is the ember not red");
        assert_eq!(ember.entity, "ember");
        assert!(ember.context.is_empty());
        assert_eq!(ember.outcome, "red");
        assert!(ember.complete);
        assert!(!ember.ambiguous);
        assert!(ground.named_entities() >= SCALE);
        let dir = std::env::temp_dir().join(format!("maslow_integrate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut stored = prepared();
        assert_eq!(stored.admit("pine is warm at dawn", "north"), "unverified");
        assert_eq!(stored.admit("pine is warm at dawn", "south"), "consistent");
        stored.save(&dir.join(LEXICON)).unwrap();
        let loaded = Ground::load(&dir.join(LEXICON)).unwrap();
        assert_eq!(loaded.ask("what is pine at dawn"), ("reconstructed", "pine is warm at dawn".into()));
        assert_eq!(loaded.lexical("e099 is warm").entity, "e099");
        let mut ledger = foundation::Session::blank();
        assert!(ledger.supply_structural("oak is hot at dawn"));
        assert!(ledger.supply_structural("oak is cold at dawn"));
        assert_eq!(ledger.standing("oak", "dawn", "is", "hot"), Some("contradicted"));
        let asked = ledger.ask("what is oak at dawn").unwrap();
        assert_eq!(asked.decision, "refused");
        assert!(!asked.weights_loaded);
        let tight = MaslowGate::new(1_000);
        assert!(tight.authorize_local_reader().is_err());
    }
}
