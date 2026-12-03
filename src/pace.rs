//! v0.10.31 paced runtime.
//! Derived frames are kept as exposures change. They are not rebuilt for every sentence.
//! A neural route opens the existing reader only after the gate allows it.
//! A verified opposite is not called a contradiction. Nothing is promoted.

use crate::compiler::trace_split;
use crate::consolidate::Index;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Exposure, Ground};
use crate::measure;
use crate::unify::{self, Step};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

const FILE: &str = "maslow_pace_lexicon.txt";
const OPEN_COST: u64 = 4_000;
const SCALES: [usize; 3] = [100, 1_000, 10_000];

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
    let mut ground = prepared();
    let mut index = Index::from_ground(&ground);
    println!("=== PACE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Seed {seed}.");
    println!("The index is updated with each exposure. A query does not derive the frames again.");
    let mut planted = 0usize;
    let mut held = true;
    for scale in SCALES {
        let started = Instant::now();
        while planted < scale {
            plant(&mut ground, &mut index, planted);
            planted += 1;
        }
        let build_us = started.elapsed().as_micros();
        let rebuild_started = Instant::now();
        let rebuilt = Index::from_ground(&ground);
        let rebuild_us = rebuild_started.elapsed().as_micros();
        let matched = rebuilt.len() == index.len() && same_binding(&ground, &index, &rebuilt);
        let (median_ns, p95_ns, queries, structural) = time_queries(&ground, &index);
        if !matched || !structural {
            held = false;
        }
        println!(
            "{scale} exposures patterns {} full match {matched} build us {build_us} rebuild us {rebuild_us} query n {queries} median ns {median_ns} p95 ns {p95_ns} structural {structural}",
            index.len()
        );
    }
    let knowledge = knowledge(&ground, &index);
    let revoked = revocation_drops();
    println!(
        "affirmative {} negative {} missing {} contradicted {} revoked frame dropped {}",
        knowledge.affirmative, knowledge.negative, knowledge.missing, knowledge.contradicted, revoked
    );
    if !knowledge.held || !revoked {
        held = false;
    }
    let mut gate = MaslowGate::new(1_000 + OPEN_COST * SCALES.len() as u64);
    let mut opens = 0u64;
    let mut forwards = 0u64;
    let facts = ground.facts();
    for _ in SCALES {
        match open_reader(&mut gate, &ordinary, reader, "the lamp hot is")? {
            Opened::Read { forward_count, mode, polarity, active } => {
                opens += 1;
                forwards += forward_count;
                println!("neural the lamp hot is -> {mode}/{polarity} active after release {active}. stored: false.");
                if active != 0 {
                    held = false;
                }
            }
            Opened::Refused { loaded } => {
                println!("neural refused before load. model opened: {loaded}.");
                held = false;
            }
        }
    }
    let refused = match open_reader(&mut gate, &ordinary, reader, "the lamp hot is")? {
        Opened::Refused { loaded } => !loaded,
        Opened::Read { .. } => false,
    };
    if ground.facts() != facts || opens != SCALES.len() as u64 || !refused {
        held = false;
    }
    ground.save(&dir.join(FILE))?;
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("pace changed a preserved candidate");
    }
    let peak = measure::peak_rss_bytes().unwrap_or(0);
    println!("neural opens {opens} forwards {forwards}. next open refused before load: {refused}. neural facts stored: {}.", ground.facts() != facts);
    println!("peak rss {peak}. This is the process high-water mark, not the index.");
    println!("promoted: false.");
    if !held {
        anyhow::bail!("the paced runtime did not hold");
    }
    println!("PASS: the paced runtime held. A route is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the paced lexicon is missing; run pace first");
    }
    let ground = Ground::load(&path)?;
    let index = Index::from_ground(&ground);
    let knowledge = knowledge(&ground, &index);
    let replay = serve(&ground, &index, "is the p00000 not hot");
    println!("=== PACE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    println!(
        "affirmative {} negative {} missing {} contradicted {}.",
        knowledge.affirmative, knowledge.negative, knowledge.missing, knowledge.contradicted
    );
    println!("is the p00000 not hot -> {} {}.", replay.path, replay.decision);
    if !knowledge.held || replay.path != "reading" || replay.decision != "missing" {
        anyhow::bail!("the paced lexicon did not answer without the reader");
    }
    println!("PASS: the paced runtime reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Knowledge {
    affirmative: bool,
    negative: bool,
    missing: bool,
    contradicted: bool,
    held: bool,
}

fn knowledge(ground: &Ground, index: &Index) -> Knowledge {
    let affirmative = serve(ground, index, "v00002 is not hot at dawn");
    let negative = serve(ground, index, "lamp is shut at dawn");
    let missing = serve(ground, index, "what is v00002 at frost");
    let contradicted = serve(ground, index, "what is v00000 at dawn");
    let affirmative_held = affirmative.decision == "affirmative" && affirmative.surface == "v00002 is hot at dawn";
    let negative_held = negative.decision == "negative" && negative.surface == "lamp is not shut at dawn";
    let missing_held = missing.decision == "missing";
    let contradicted_held = contradicted.decision == "refused" && contradicted.surface == "contradicted";
    Knowledge {
        held: affirmative_held && negative_held && missing_held && contradicted_held,
        affirmative: affirmative_held,
        negative: negative_held,
        missing: missing_held,
        contradicted: contradicted_held,
    }
}

fn time_queries(ground: &Ground, index: &Index) -> (u64, u64, usize, bool) {
    let sentences = [
        "is the p00000 not hot",
        "is the zed not hot",
        "what is v00002 at dawn",
        "v00002 is not hot at dawn",
        "lamp is not shut at dawn",
        "lamp is shut at dawn",
        "what is v00000 at dawn",
        "what is v00002 at frost",
    ];
    let mut samples = Vec::new();
    let mut structural = true;
    for _ in 0..40 {
        for sentence in sentences {
            let started = Instant::now();
            let step = serve(ground, index, sentence);
            samples.push(started.elapsed().as_nanos() as u64);
            if step.path == "neural" {
                structural = false;
            }
        }
    }
    let once = [
        ("is the p00000 not hot", "reading", "missing"),
        ("is the zed not hot", "frame", "missing"),
        ("what is v00002 at dawn", "parser", "reconstructed"),
        ("v00002 is not hot at dawn", "parser", "affirmative"),
        ("lamp is not shut at dawn", "parser", "reconstructed"),
        ("lamp is shut at dawn", "parser", "negative"),
        ("what is v00000 at dawn", "parser", "refused"),
        ("what is v00002 at frost", "parser", "missing"),
    ];
    for (sentence, path, decision) in once {
        let step = serve(ground, index, sentence);
        if step.path != path || step.decision != decision {
            structural = false;
        }
    }
    samples.sort_unstable();
    let median = percentile(&samples, 0.50);
    let p95 = percentile(&samples, 0.95);
    (median, p95, samples.len(), structural)
}

fn percentile(samples: &[u64], portion: f64) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let rank = ((samples.len() - 1) as f64 * portion).round() as usize;
    samples[rank.min(samples.len() - 1)]
}

fn same_binding(ground: &Ground, kept: &Index, rebuilt: &Index) -> bool {
    let left = kept.apply(ground, "is the zed not hot");
    let right = rebuilt.apply(ground, "is the zed not hot");
    match (left, right) {
        (crate::consolidate::DerivedApply::One(one), crate::consolidate::DerivedApply::One(other)) => one.mode == other.mode && one.polarity == other.polarity && one.entity == other.entity && one.outcome == other.outcome,
        (crate::consolidate::DerivedApply::None, crate::consolidate::DerivedApply::None) => true,
        (crate::consolidate::DerivedApply::Many, crate::consolidate::DerivedApply::Many) => true,
        _ => false,
    }
}

fn serve(ground: &Ground, index: &Index, sentence: &str) -> Step {
    unify::serve_with(ground, index, sentence)
}

enum Opened {
    Read { forward_count: u64, mode: String, polarity: String, active: usize },
    Refused { loaded: bool },
}

fn open_reader(gate: &mut MaslowGate, ordinary: &Path, readout: &Path, sentence: &str) -> Result<Opened> {
    if gate.authorize_local_reader().is_err() {
        return Ok(Opened::Refused { loaded: false });
    }
    gate.begin_reader(readout, LEADING_PARAMETERS)?;
    let trace = match trace_split(ordinary, readout, sentence) {
        Ok(trace) => trace,
        Err(error) => {
            gate.release_language();
            return Err(error);
        }
    };
    if let Err(error) = gate.charge_reader_forward().and_then(|_| gate.charge_reader_forward()) {
        gate.release_language();
        return Err(error);
    }
    let last = trace.words.last();
    gate.release_language();
    Ok(Opened::Read {
        forward_count: trace.forwards,
        mode: last.map(|word| word.mode.clone()).unwrap_or_default(),
        polarity: last.map(|word| word.polarity.clone()).unwrap_or_default(),
        active: gate.active_language_parameters(),
    })
}

fn plant(ground: &mut Ground, index: &mut Index, index_at: usize) {
    let entity = format!("p{index_at:05}");
    let attributes = ["hot", "cold", "open", "shut"];
    let contexts = ["dawn", "frost"];
    let attribute = attributes[(index_at / 4) % attributes.len()];
    let context = contexts[(index_at / 8) % contexts.len()];
    ground.name(&entity, "entity");
    let (sentence, mode, polarity, context, relation) = match index_at % 4 {
        0 => (format!("is the {entity} not {attribute}"), "question", "negative", String::new(), "query"),
        1 => (format!("is the {entity} {attribute}"), "question", "positive", String::new(), "query"),
        2 => (format!("at {context} the {entity} is {attribute}"), "assertion", "positive", context.to_string(), "is"),
        _ => (format!("{entity} is not {attribute} at {context}"), "assertion", "negative", context.to_string(), "is not"),
    };
    ground.propose_reading(&sentence, mode, polarity, &entity, &context, relation, attribute);
    ground.validate_reading(&sentence, mode, polarity, &entity, &context, relation, attribute, "north");
    ground.validate_reading(&sentence, mode, polarity, &entity, &context, relation, attribute, "south");
    index.observe(&Exposure {
        sentence,
        mode: mode.into(),
        polarity: polarity.into(),
        entity,
        context,
        relation: relation.into(),
        outcome: attribute.into(),
    });
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    ground.name("zed", "entity");
    ground.name("v00002", "entity");
    ground.name("v00000", "entity");
    ground.admit("v00002 is hot at dawn", "north");
    ground.admit("v00002 is hot at dawn", "south");
    ground.admit("v00000 is hot at dawn", "north");
    ground.admit("v00000 is hot at dawn", "south");
    ground.admit("v00000 is cold at dawn", "north");
    ground.admit("v00000 is cold at dawn", "south");
    ground.admit("lamp is not shut at dawn", "north");
    ground.admit("lamp is not shut at dawn", "south");
    ground
}

fn revocation_drops() -> bool {
    let mut ground = Ground::new();
    for word in ["sky", "coal", "snow"] {
        ground.name(word, "entity");
    }
    for word in ["red", "blue", "black", "white"] {
        ground.name(word, "attribute");
    }
    for (entity, outcome) in [("sky", "blue"), ("coal", "black"), ("snow", "white")] {
        let sentence = format!("is the {entity} not {outcome}");
        ground.propose_reading(&sentence, "question", "negative", entity, "", "query", outcome);
        ground.validate_reading(&sentence, "question", "negative", entity, "", "query", outcome, "north");
        ground.validate_reading(&sentence, "question", "negative", entity, "", "query", outcome, "south");
    }
    let mut index = Index::from_ground(&ground);
    if !matches!(index.apply(&ground, "is the lamp not red"), crate::consolidate::DerivedApply::One(_)) {
        return false;
    }
    if ground.revoke_reading("is the sky not blue", "north") != "revoked" {
        return false;
    }
    index.sync(&ground);
    index.len() == Index::from_ground(&ground).len() && matches!(index.apply(&ground, "is the lamp not red"), crate::consolidate::DerivedApply::None)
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
    fn a_verified_opposite_is_not_a_contradiction_and_a_tight_gate_does_not_load() {
        let ground = prepared();
        let index = Index::from_ground(&ground);
        let knowledge = knowledge(&ground, &index);
        assert!(knowledge.held, "affirmative {} negative {} missing {} contradicted {}", knowledge.affirmative, knowledge.negative, knowledge.missing, knowledge.contradicted);
        let mut grown = prepared();
        let mut kept = Index::from_ground(&grown);
        for index_at in 0..12 {
            plant(&mut grown, &mut kept, index_at);
        }
        let rebuilt = Index::from_ground(&grown);
        assert_eq!(kept.len(), rebuilt.len());
        assert!(same_binding(&grown, &kept, &rebuilt));
        let replay = serve(&grown, &kept, "is the p00000 not hot");
        assert_eq!(replay.path, "reading");
        assert_eq!(replay.decision, "missing");
        let equivalent = serve(&grown, &kept, "is the zed not hot");
        assert_eq!(equivalent.path, "frame");
        assert_eq!(equivalent.decision, "missing");
        assert!(revocation_drops());
        let gate = MaslowGate::new(1_000);
        assert!(gate.authorize_local_reader().is_err());
        assert_eq!(gate.active_language_parameters(), 0);
    }
}
