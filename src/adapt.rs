//! v0.10.31 adaptive acquisition.
//! One budget pays for a held-out set. A harness confirmation can replay that reading
//! without the reader. An unknown word is held for a supplied category, not refused away.
//! The confirmation is not an independent witness and it does not read the answer key.

use crate::compiler::trace_split;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Ground, PathChoice};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

const FILE: &str = "maslow_adapt_lexicon.txt";
const PAID: usize = 100;
const OPEN_COST: u64 = 4_000;

struct Probe {
    sentence: String,
    form: u8,
    mode: &'static str,
    polarity: &'static str,
    entity: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
    let probes = probes();
    if probes.len() < PAID + 20 {
        anyhow::bail!("the held-out set has {} sentences", probes.len());
    }
    let paid = &probes[..PAID];
    let unpaid = &probes[PAID..PAID + 20];
    let mut ground = prepared();
    let index = index_facts(&mut ground)?;
    let missing = ground.choose("sun is hot at dawn") == PathChoice::Structural && ground.ask("what is sun at dawn").0 == "missing";
    let ambiguous = ground.choose("sun sky is hot") == PathChoice::Refuse;
    let clarified = ground.clarify("quark is hot at dawn") == "clarify" && ground.facts() == index.facts;
    let taught = ground.teach("quark", "entity") == "named";
    ground.admit("quark is hot at dawn", "north");
    ground.admit("quark is hot at dawn", "south");
    let learned = ground.choose("quark is hot at dawn") == PathChoice::Structural && ground.ask("what is quark at dawn") == ("reconstructed", "quark is hot at dawn".into());
    println!("=== ADAPT v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Names and confirmations are supplied. They are not discovered.");
    println!("index facts {} contradicted {} index us {} median ns {}", index.facts, index.contradicted, index.ask_us, index.median_ns);
    println!("missing stayed structural: {missing}. ambiguous refused: {ambiguous}. clarified {clarified}. taught {taught}. learned without the reader: {learned}.");
    if !index.contradicted || !missing || !ambiguous || !clarified || !taught || !learned {
        anyhow::bail!("the routes did not stay distinct");
    }
    for probe in paid.iter().chain(unpaid.iter()) {
        if ground.choose(&probe.sentence) != PathChoice::Neural || probe.sentence.len() > 32 {
            anyhow::bail!("{} was not a held-out question", probe.sentence);
        }
    }
    let mut gate = MaslowGate::new(1_000 + OPEN_COST * PAID as u64);
    let budget_before = gate.remaining();
    let mut matched = 0usize;
    let mut opens = 0u64;
    let mut forwards = 0u64;
    for probe in paid {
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
        ground.propose_reading(&probe.sentence, &last.mode, &last.polarity, &read.entity, &read.context, "query", &read.outcome);
        if last.mode == probe.mode && last.polarity == probe.polarity && read.entity == probe.entity && read.outcome == probe.outcome && read.context == probe.context {
            matched += 1;
        }
    }
    let budget_after = gate.remaining();
    let depleted = gate.authorize_local_reader().is_err();
    if opens != PAID as u64 || budget_after >= budget_before || !depleted {
        anyhow::bail!("the shared budget did not pay for the held-out set");
    }
    for probe in paid {
        ground.confirm_reading(&probe.sentence, "north");
        ground.confirm_reading(&probe.sentence, "south");
    }
    let mut replayed = 0usize;
    let mut replay_matched = 0usize;
    let second_opens = 0u64;
    for probe in paid {
        if ground.choose(&probe.sentence) != PathChoice::Structural {
            anyhow::bail!("{} still asked for the reader", probe.sentence);
        }
        let Some(("consistent", mode, polarity)) = ground.reading(&probe.sentence) else {
            anyhow::bail!("{} was not retained", probe.sentence);
        };
        replayed += 1;
        if mode == probe.mode && polarity == probe.polarity {
            replay_matched += 1;
        }
    }
    let unpaid_neural = unpaid.iter().filter(|probe| ground.choose(&probe.sentence) == PathChoice::Neural).count();
    let mut later = MaslowGate::new(1_000 + OPEN_COST);
    later.authorize_local_reader()?;
    later.begin_reader(reader, LEADING_PARAMETERS)?;
    let later_trace = trace_split(&ordinary, reader, &unpaid[0].sentence)?;
    later.charge_reader_forward()?;
    later.charge_reader_forward()?;
    later.release_language();
    let later_open = later_trace.forwards;
    ground.save(&dir.join(FILE))?;
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("adapt changed a preserved candidate");
    }
    println!("seed {seed}. held-out {PAID}. forms {}. first opens {opens} forwards {forwards}. grammar {matched}/{PAID}.", forms_used(paid));
    println!("budget {budget_before} -> {budget_after}. next open refused before load: {depleted}.");
    println!("replayed {replayed} second opens {second_opens}. retained grammar {replay_matched}/{PAID}. harness confirmed every reading. the answer key was not consulted.");
    println!("unconfirmed still neural {unpaid_neural}/20. one of them opened. forwards {later_open}. neural facts stored: 0.");
    println!("promoted: false.");
    println!("PASS: the adapt protocol held. A retained reading is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let ground = Ground::load(&dir.join(FILE))?;
    let quark = ground.ask("what is quark at dawn");
    let refused = ground.ask("what is v00000 at dawn");
    let probes = probes();
    let kept = ground.choose(&probes[0].sentence) == PathChoice::Structural;
    let open = ground.choose(&probes[PAID].sentence) == PathChoice::Neural;
    let reading = ground.reading(&probes[0].sentence).map(|(standing, _, _)| standing) == Some("consistent");
    println!("=== ADAPT RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    println!("what is quark at dawn -> {} {}", quark.0, quark.1);
    println!("what is v00000 at dawn -> {} {}", refused.0, refused.1);
    println!("retained question structural: {kept}. unconfirmed question neural: {open}. reading {reading}.");
    if quark != ("reconstructed", "quark is hot at dawn".into()) || refused != ("refused", "contradicted".into()) || !kept || !open || !reading {
        anyhow::bail!("the adaptive lexicon did not survive");
    }
    println!("PASS: the retained reading reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Index {
    facts: usize,
    contradicted: bool,
    ask_us: u128,
    median_ns: u128,
}

fn index_facts(ground: &mut Ground) -> Result<Index> {
    let started = Instant::now();
    for index in 0..10_000 {
        let entity = format!("v{index:05}");
        if ground.name(&entity, "entity") == "refused" {
            anyhow::bail!("{entity} was refused");
        }
        let outcome = if index % 2 == 0 { "hot" } else { "open" };
        let sentence = format!("{entity} is {outcome} at dawn");
        if index == 1 {
            ground.admit(&sentence, "north");
            continue;
        }
        ground.admit(&sentence, "north");
        ground.admit(&sentence, "south");
    }
    ground.admit("v00000 is cold at dawn", "north");
    ground.admit("v00000 is cold at dawn", "south");
    let mut samples = Vec::new();
    for index in 2..102 {
        let entity = format!("v{index:05}");
        let outcome = if index % 2 == 0 { "hot" } else { "open" };
        let one = Instant::now();
        let answer = ground.ask(&format!("what is {entity} at dawn"));
        samples.push(one.elapsed().as_nanos());
        if answer != ("reconstructed", format!("{entity} is {outcome} at dawn")) {
            anyhow::bail!("{entity} was not reconstructed");
        }
    }
    samples.sort_unstable();
    let contradicted = ground.ask("what is v00000 at dawn") == ("refused", "contradicted".into());
    Ok(Index { facts: ground.facts(), contradicted, ask_us: started.elapsed().as_micros(), median_ns: samples[samples.len() / 2] })
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["sun", "sky", "coal", "snow", "grass"] {
        ground.name(word, "entity");
    }
    for word in ["red", "blue", "gray", "green", "white", "black"] {
        ground.name(word, "attribute");
    }
    ground.name("night", "context");
    ground
}

fn probes() -> Vec<Probe> {
    let entities = ["sun", "sky", "coal", "snow", "grass"];
    let attributes = ["hot", "cold", "red", "blue", "gray", "green", "white", "black"];
    let contexts = ["dawn", "night", "frost"];
    let mut found = Vec::new();
    for (form, entity, attribute, context, negative) in forms(&entities, &attributes, &contexts) {
        let sentence = sentence(form, entity, attribute, context, negative);
        if sentence.len() > 32 || found.iter().any(|probe: &Probe| probe.sentence == sentence) {
            continue;
        }
        found.push(Probe {
            sentence,
            form,
            mode: "question",
            polarity: if negative { "negative" } else { "positive" },
            entity: entity.into(),
            context: if form == 0 || form == 3 { String::new() } else { context.into() },
            outcome: attribute.into(),
        });
    }
    found
}

fn forms<'a>(entities: &'a [&str], attributes: &'a [&str], contexts: &'a [&str]) -> Vec<(u8, &'a str, &'a str, &'a str, bool)> {
    let mut rows = Vec::new();
    for negative in [false, true] {
        for entity in entities {
            for attribute in attributes {
                for context in contexts {
                    for form in 0..4 {
                        rows.push((form, *entity, *attribute, *context, negative));
                    }
                }
            }
        }
    }
    rows
}

fn sentence(form: u8, entity: &str, attribute: &str, context: &str, negative: bool) -> String {
    let no = if negative { " not" } else { "" };
    match form {
        0 => format!("is the {entity}{no} {attribute}"),
        1 => format!("is {entity}{no} {attribute} at {context}"),
        2 => format!("is the {entity}{no} {attribute} at {context}"),
        _ => format!("is {entity}{no} {attribute}"),
    }
}

fn forms_used(probes: &[Probe]) -> usize {
    let mut forms = std::collections::BTreeSet::new();
    for probe in probes {
        forms.insert(probe.form);
    }
    forms.len()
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
    fn a_held_out_question_is_not_a_fact_until_it_is_confirmed() {
        let probes = probes();
        assert!(probes.len() >= PAID + 20);
        assert!(probes.iter().all(|probe| probe.sentence.len() <= 32));
        assert!(forms_used(&probes[..PAID]) >= 4);
        let mut ground = prepared();
        assert_eq!(ground.choose("sun is hot at dawn"), PathChoice::Structural);
        assert_eq!(ground.ask("what is sun at dawn").0, "missing");
        assert_eq!(ground.choose("quark is hot at dawn"), PathChoice::Clarify);
        assert_eq!(ground.clarify("quark is hot at dawn"), "clarify");
        assert_eq!(ground.facts(), 0);
        assert_eq!(ground.teach("quark", "entity"), "named");
        assert_eq!(ground.admit("quark is hot at dawn", "north"), "unverified");
        assert_eq!(ground.admit("quark is hot at dawn", "south"), "consistent");
        assert_eq!(ground.choose("quark is hot at dawn"), PathChoice::Structural);
        assert_eq!(ground.choose(&probes[0].sentence), PathChoice::Neural);
        assert_eq!(ground.propose_reading(&probes[0].sentence, "question", "positive", &probes[0].entity, &probes[0].context, "query", &probes[0].outcome), "unverified");
        assert_eq!(ground.confirm_reading(&probes[0].sentence, "reader"), "refused");
        assert_eq!(ground.choose(&probes[0].sentence), PathChoice::Neural);
        assert_eq!(ground.confirm_reading(&probes[0].sentence, "north"), "unverified");
        assert_eq!(ground.confirm_reading(&probes[0].sentence, "south"), "consistent");
        assert_eq!(ground.choose(&probes[0].sentence), PathChoice::Structural);
        assert_eq!(ground.facts(), 1);
        let dir = std::env::temp_dir().join(format!("maslow_adapt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        ground.save(&dir.join("lexicon.txt")).unwrap();
        let loaded = Ground::load(&dir.join("lexicon.txt")).unwrap();
        assert_eq!(loaded.choose(&probes[0].sentence), PathChoice::Structural);
        assert_eq!(loaded.ask("what is quark at dawn"), ("reconstructed", "quark is hot at dawn".into()));
        let mut gate = MaslowGate::new(1_000 + OPEN_COST);
        gate.authorize_local_reader().unwrap();
        gate.begin_reader(std::path::Path::new("unused"), 1).unwrap();
        gate.charge_reader_forward().unwrap();
        gate.charge_reader_forward().unwrap();
        gate.release_language();
        assert!(gate.authorize_local_reader().is_err());
    }
}
