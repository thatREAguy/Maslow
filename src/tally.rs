//! v0.10.31 role counters.
//! One grammatical pattern grows by exposures. Distinct roles are counted, not rescanned.
//! This command does not open the reader and does not join the acquisition loop.

use crate::consolidate::Index;
use crate::foundation::LEADING_PARAMETERS;
use crate::ground::{Exposure, Ground};
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

const BANDS: [usize; 3] = [100, 1_000, 10_000];

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    println!("=== TALLY v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Neural opens 0.");
    println!("One pattern. Counters replace the member scan. This is not the acquisition loop.");
    let repeated = repeated_entity_holds();
    println!("repeated entity held until its last exposure: {repeated}.");
    let mut ground = Ground::new();
    for word in ["hot", "cold", "open", "shut"] {
        ground.name(word, "attribute");
    }
    ground.name("lamp", "entity");
    let mut index = Index::from_ground(&ground);
    let mut planted = 0usize;
    let mut held = repeated;
    let mut previous = 0u128;
    for band in BANDS {
        let mut ledger_us = 0u128;
        let mut index_ns = 0u128;
        let added = band - planted;
        while planted < band {
            let started = Instant::now();
            let exposure = plant(&mut ground, planted);
            ledger_us += started.elapsed().as_micros();
            let started = Instant::now();
            index.observe(&exposure);
            index_ns += started.elapsed().as_nanos();
            planted += 1;
        }
        let rows_match = index.rows() == Index::from_ground(&ground).rows();
        let counters = index.counters_match();
        let per_ns = if added == 0 { 0 } else { index_ns / added as u128 };
        let ratio = if previous == 0 { 100 } else { per_ns.saturating_mul(100) / previous.max(1) };
        if !rows_match || !counters || index.len() != 1 {
            held = false;
        }
        if previous != 0 && ratio > 800 {
            held = false;
        }
        println!(
            "{band} exposures patterns {} added {added} ledger us {ledger_us} index ns {index_ns} index ns per exposure {per_ns} ratio pct {ratio} rows {rows_match} counters {counters}",
            index.len()
        );
        previous = per_ns;
    }
    let bound = matches!(index.apply(&ground, "is the lamp not hot"), crate::consolidate::DerivedApply::One(_));
    println!("unseen binding kept: {bound}. rows compared every signature and its support.");
    if !bound {
        held = false;
    }
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("tally changed a preserved file");
    }
    if !held {
        anyhow::bail!("the tally read did not hold");
    }
    println!("promoted: false.");
    println!("PASS: the tally protocol held. A counter is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn plant(ground: &mut Ground, index_at: usize) -> Exposure {
    let entity = format!("t{index_at:05}");
    let attributes = ["hot", "cold", "open", "shut"];
    let attribute = attributes[index_at % attributes.len()];
    ground.name(&entity, "entity");
    let sentence = format!("is the {entity} not {attribute}");
    let started_name = sentence.clone();
    ground.propose_reading(&started_name, "question", "negative", &entity, "", "query", attribute);
    ground.validate_reading(&started_name, "question", "negative", &entity, "", "query", attribute, "north");
    ground.validate_reading(&started_name, "question", "negative", &entity, "", "query", attribute, "south");
    Exposure {
        sentence: started_name,
        mode: "question".into(),
        polarity: "negative".into(),
        entity,
        context: String::new(),
        relation: "query".into(),
        outcome: attribute.into(),
    }
}

fn repeated_entity_holds() -> bool {
    let mut ground = Ground::new();
    for word in ["sky", "coal"] {
        ground.name(word, "entity");
    }
    for word in ["blue", "gray", "black", "white", "red"] {
        ground.name(word, "attribute");
    }
    ground.name("lamp", "entity");
    let samples = [
        ("is the sky not blue", "sky", "blue"),
        ("is the sky not gray", "sky", "gray"),
        ("is the coal not black", "coal", "black"),
        ("is the coal not white", "coal", "white"),
    ];
    let mut index = Index::from_ground(&ground);
    for (sentence, entity, outcome) in samples {
        ground.propose_reading(sentence, "question", "negative", entity, "", "query", outcome);
        ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "north");
        ground.validate_reading(sentence, "question", "negative", entity, "", "query", outcome, "south");
        let exposure = ground.consistent_exposures().into_iter().find(|item| item.sentence == sentence).unwrap();
        index.observe(&exposure);
    }
    if !index.counters_match() || !matches!(index.apply(&ground, "is the lamp not red"), crate::consolidate::DerivedApply::One(_)) {
        return false;
    }
    index.retract(samples[0].0);
    if !index.counters_match() || !matches!(index.apply(&ground, "is the lamp not red"), crate::consolidate::DerivedApply::One(_)) {
        return false;
    }
    index.retract(samples[1].0);
    index.counters_match() && matches!(index.apply(&ground, "is the lamp not red"), crate::consolidate::DerivedApply::None)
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
