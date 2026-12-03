//! v0.10.31 corrective feedback.
//! A wrong reading stays unresolved. A supplied correction can replace it.
//! The correction is not an independent witness. Exact replay does not open the reader.
//! An equivalent sentence that was not corrected is counted apart.

use crate::compiler::trace_split;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Ground, PathChoice};
use anyhow::Result;
use std::path::{Path, PathBuf};

const FILE: &str = "maslow_revise_lexicon.txt";
const OPEN_COST: u64 = 4_000;

pub(crate) struct Probe {
    pub(crate) sentence: String,
    pub(crate) mode: &'static str,
    pub(crate) polarity: &'static str,
    pub(crate) entity: String,
    pub(crate) context: String,
    pub(crate) relation: &'static str,
    pub(crate) outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
    let (paid, transfer) = split_probes();
    let mut ground = prepared();
    let structural = structural_still_holds(&mut ground);
    for probe in paid.iter().chain(transfer.iter()) {
        if ground.choose(&probe.sentence) != PathChoice::Neural || probe.sentence.len() > 32 {
            anyhow::bail!("{} was not an unfamiliar construction", probe.sentence);
        }
    }
    println!("=== REVISE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Corrections are supplied. They are not discovered.");
    println!("structural recall {} contradiction {} missing {}", structural.recall, structural.contradicted, structural.missing);
    if !structural.recall || !structural.contradicted || !structural.missing {
        anyhow::bail!("structural recall regressed");
    }
    let mut gate = MaslowGate::new(1_000 + OPEN_COST * paid.len() as u64);
    let budget_before = gate.remaining();
    let mut matched = 0usize;
    let mut opens = 0u64;
    let mut forwards = 0u64;
    for probe in &paid {
        gate.authorize_local_reader()?;
        gate.begin_reader(reader, LEADING_PARAMETERS)?;
        let trace = trace_split(&ordinary, reader, &probe.sentence)?;
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        gate.release_language();
        opens += 1;
        forwards += trace.forwards;
        let Some(last) = trace.words.last() else { anyhow::bail!("a reading had no words") };
        let read = ground.lexical(&probe.sentence);
        let relation = relation_of(&last.mode, &last.polarity);
        ground.propose_reading(&probe.sentence, &last.mode, &last.polarity, &read.entity, &read.context, relation, &read.outcome);
        if agreed(&ground, probe) {
            matched += 1;
        }
    }
    let budget_after = gate.remaining();
    let depleted = gate.authorize_local_reader().is_err();
    let uncorrected = paid.iter().filter(|probe| !agreed(&ground, probe) && ground.reading(&probe.sentence).is_some_and(|(standing, _, _)| standing == "consistent")).count();
    if opens != paid.len() as u64 || budget_after >= budget_before || !depleted || uncorrected != 0 {
        anyhow::bail!("the first pass did not hold");
    }
    let mut corrections = 0usize;
    for probe in &paid {
        if !agreed(&ground, probe) {
            if ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north") != "refused" {
                anyhow::bail!("an uncorrected reading was accepted");
            }
            if ground.correct_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome) != "corrected" {
                anyhow::bail!("the correction was not applied");
            }
            corrections += 1;
        }
        if ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north") == "refused" {
            anyhow::bail!("a supplied correction was refused");
        }
        if ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "south") != "consistent" {
            anyhow::bail!("a supplied correction was not retained");
        }
    }
    let mut replayed = 0usize;
    let second_opens = 0u64;
    for probe in &paid {
        if ground.choose(&probe.sentence) != PathChoice::Structural || !answered(&ground, probe) {
            anyhow::bail!("{} was not reconstructed", probe.sentence);
        }
        replayed += 1;
    }
    let transfer_neural = transfer.iter().filter(|probe| ground.choose(&probe.sentence) == PathChoice::Neural && ground.reading(&probe.sentence).is_none()).count();
    let transfer_structural = transfer.len() - transfer_neural;
    ground.save(&dir.join(FILE))?;
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("revise changed a preserved candidate");
    }
    let balance = balance_of(&paid);
    println!("seed {seed}. probes {} {}. first opens {opens} forwards {forwards}. grammar {matched}/100.", paid.len(), balance);
    println!("budget {budget_before} -> {budget_after}. next open refused before load: {depleted}. uncorrected consistent {uncorrected}.");
    println!("corrections supplied {corrections} retained {replayed}. replayed {replayed} second opens {second_opens}.");
    println!("transfer neural {transfer_neural}/{} structural {transfer_structural}. Equivalent sentences were not corrected.", transfer.len());
    println!("neural facts stored: 0. promoted: false.");
    println!("PASS: the revision protocol held. A correction is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let ground = Ground::load(&dir.join(FILE))?;
    let (paid, transfer) = split_probes();
    let replayed = paid.iter().filter(|probe| answered(&ground, probe) && ground.choose(&probe.sentence) == PathChoice::Structural).count();
    let revised = paid.iter().filter(|probe| ground.held(&probe.sentence).is_some_and(|held| held.proposed_mode != probe.mode || held.proposed_polarity != probe.polarity)).count();
    let kept = revised == 0 || paid.iter().filter(|probe| ground.held(&probe.sentence).is_some_and(|held| (held.proposed_mode != probe.mode || held.proposed_polarity != probe.polarity) && held.mode == probe.mode && held.polarity == probe.polarity)).count() == revised;
    let transfer_neural = ground.choose(&transfer[0].sentence) == PathChoice::Neural;
    let refused = ground.ask("what is v00000 at dawn");
    println!("=== REVISE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    println!("replayed {replayed}/100. revised readings kept {kept}. revised count {revised}.");
    println!("what is v00000 at dawn -> {} {}", refused.0, refused.1);
    println!("unseen equivalent still neural: {transfer_neural}.");
    if replayed != 100 || !kept || !transfer_neural || refused != ("refused", "contradicted".into()) {
        anyhow::bail!("the corrected lexicon did not survive");
    }
    println!("PASS: the corrected readings reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Structural {
    recall: bool,
    contradicted: bool,
    missing: bool,
}

fn structural_still_holds(ground: &mut Ground) -> Structural {
    ground.name("v00002", "entity");
    ground.name("v00000", "entity");
    ground.admit("v00002 is hot at dawn", "north");
    ground.admit("v00002 is hot at dawn", "south");
    ground.admit("v00000 is hot at dawn", "north");
    ground.admit("v00000 is hot at dawn", "south");
    ground.admit("v00000 is cold at dawn", "north");
    ground.admit("v00000 is cold at dawn", "south");
    Structural {
        recall: ground.ask("what is v00002 at dawn") == ("reconstructed", "v00002 is hot at dawn".into()),
        contradicted: ground.ask("what is v00000 at dawn") == ("refused", "contradicted".into()),
        missing: ground.choose("sun is hot at dawn") == PathChoice::Structural && ground.ask("what is sun at dawn").0 == "missing",
    }
}

fn agreed(ground: &Ground, probe: &Probe) -> bool {
    ground.held(&probe.sentence).is_some_and(|held| held.mode == probe.mode && held.polarity == probe.polarity && held.entity == probe.entity && held.context == probe.context && held.outcome == probe.outcome && held.relation == probe.relation)
}

fn answered(ground: &Ground, probe: &Probe) -> bool {
    ground.held(&probe.sentence).is_some_and(|held| held.standing == "consistent" && held.mode == probe.mode && held.polarity == probe.polarity && held.entity == probe.entity && held.context == probe.context && held.relation == probe.relation && held.outcome == probe.outcome)
}

fn relation_of(mode: &str, polarity: &str) -> &'static str {
    match (mode, polarity) {
        ("question", _) => "query",
        ("assertion", "negative") => "is not",
        ("assertion", _) => "is",
        _ => "read",
    }
}

fn balance_of(probes: &[Probe]) -> String {
    let question = probes.iter().filter(|probe| probe.mode == "question").count();
    let assertion = probes.iter().filter(|probe| probe.mode == "assertion").count();
    let positive = probes.iter().filter(|probe| probe.polarity == "positive").count();
    let negative = probes.iter().filter(|probe| probe.polarity == "negative").count();
    format!("question {question} assertion {assertion} positive {positive} negative {negative}")
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["sun", "sky", "coal", "snow", "pine", "lamp", "bell", "river"] {
        ground.name(word, "entity");
    }
    for word in ["red", "blue", "gray", "green", "white", "black"] {
        ground.name(word, "attribute");
    }
    ground.name("night", "context");
    ground
}

pub(crate) fn split_probes() -> (Vec<Probe>, Vec<Probe>) {
    let paid = fill(&["sun", "sky", "coal", "snow"], &["dawn", "night"], 25);
    let transfer = fill(&["pine", "lamp", "bell", "river"], &["frost", "storm"], 10);
    (paid, transfer)
}

fn fill(entities: &[&str], contexts: &[&str], each: usize) -> Vec<Probe> {
    let attributes = ["hot", "cold", "red", "blue", "gray", "green", "white"];
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for attribute in attributes {
        for context in contexts {
            for entity in entities {
                consider(&mut buckets[0], question(entity, attribute, "", false));
                consider(&mut buckets[0], question(entity, attribute, context, false));
                consider(&mut buckets[1], question(entity, attribute, "", true));
                consider(&mut buckets[1], question(entity, attribute, context, true));
                consider(&mut buckets[2], assertion(entity, attribute, context, false));
                consider(&mut buckets[2], other_assertion(entity, attribute, context, false));
                consider(&mut buckets[3], assertion(entity, attribute, context, true));
                consider(&mut buckets[3], other_assertion(entity, attribute, context, true));
            }
        }
    }
    let mut probes = Vec::new();
    for bucket in &mut buckets {
        bucket.truncate(each);
        probes.append(bucket);
    }
    probes
}

fn consider(bucket: &mut Vec<Probe>, probe: Probe) {
    if probe.sentence.len() <= 32 && bucket.iter().all(|kept| kept.sentence != probe.sentence) {
        bucket.push(probe);
    }
}

fn question(entity: &str, attribute: &str, context: &str, negative: bool) -> Probe {
    let sentence = if context.is_empty() {
        if negative { format!("is the {entity} not {attribute}") } else { format!("is the {entity} {attribute}") }
    } else if negative {
        format!("is {entity} not {attribute} at {context}")
    } else {
        format!("is {entity} {attribute} at {context}")
    };
    probe(sentence, "question", negative, entity, context, attribute)
}

fn assertion(entity: &str, attribute: &str, context: &str, negative: bool) -> Probe {
    let sentence = if negative { format!("{entity} at {context} is not {attribute}") } else { format!("{entity} at {context} is {attribute}") };
    probe(sentence, "assertion", negative, entity, context, attribute)
}

fn other_assertion(entity: &str, attribute: &str, context: &str, negative: bool) -> Probe {
    let sentence = if negative { format!("at {context} the {entity} is not {attribute}") } else { format!("at {context} the {entity} is {attribute}") };
    probe(sentence, "assertion", negative, entity, context, attribute)
}

fn probe(sentence: String, mode: &'static str, negative: bool, entity: &str, context: &str, attribute: &str) -> Probe {
    let polarity = if negative { "negative" } else { "positive" };
    Probe { sentence, mode, polarity, entity: entity.into(), context: context.into(), relation: relation_of(mode, polarity), outcome: attribute.into() }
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
    fn a_wrong_reading_stays_unresolved_until_the_correction() {
        let (paid, transfer) = split_probes();
        assert_eq!(paid.len(), 100);
        assert_eq!(paid.iter().filter(|probe| probe.mode == "question" && probe.polarity == "positive").count(), 25);
        assert_eq!(paid.iter().filter(|probe| probe.mode == "question" && probe.polarity == "negative").count(), 25);
        assert_eq!(paid.iter().filter(|probe| probe.mode == "assertion" && probe.polarity == "positive").count(), 25);
        assert_eq!(paid.iter().filter(|probe| probe.mode == "assertion" && probe.polarity == "negative").count(), 25);
        assert!(transfer.len() >= 40);
        let mut ground = prepared();
        assert!(paid.iter().chain(transfer.iter()).all(|probe| ground.choose(&probe.sentence) == PathChoice::Neural && probe.sentence.len() <= 32));
        assert!(paid.iter().all(|probe| transfer.iter().all(|other| other.sentence != probe.sentence)));
        let probe = &paid[0];
        assert_eq!(ground.propose_reading(&probe.sentence, "assertion", "positive", "sky", "", "is", "blue"), "unverified");
        assert_eq!(ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north"), "refused");
        assert_eq!(ground.reading(&probe.sentence).unwrap().0, "unverified");
        assert_eq!(ground.correct_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome), "corrected");
        assert_eq!(ground.reading(&probe.sentence).unwrap().0, "unverified");
        assert_eq!(ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "north"), "unverified");
        assert_eq!(ground.validate_reading(&probe.sentence, probe.mode, probe.polarity, &probe.entity, &probe.context, probe.relation, &probe.outcome, "south"), "consistent");
        assert!(answered(&ground, probe));
        assert_eq!(ground.choose(&transfer[0].sentence), PathChoice::Neural);
        let structural = structural_still_holds(&mut ground);
        assert!(structural.recall && structural.contradicted && structural.missing);
        let dir = std::env::temp_dir().join(format!("maslow_revise_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        ground.save(&dir.join("lexicon.txt")).unwrap();
        let loaded = Ground::load(&dir.join("lexicon.txt")).unwrap();
        assert!(answered(&loaded, probe));
        let held = loaded.held(&probe.sentence).unwrap();
        assert_eq!(held.proposed_mode, "assertion");
        assert_ne!(held.mode, held.proposed_mode);
    }
}
