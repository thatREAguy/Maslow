//! v0.10.229. A pair is admitted only when two given sentences already agree.
//! A model read is not trained on. The missed contradiction is not repaired.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SOURCE: &str = "quokka is not white";
const EVIDENCE: &str = "bintur is dark at fjeld";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const PROBES: [&str; 2] = ["bintur is pale at fjeld", "bintur is not dark at fjeld"];
const MISSED: &str = "bintur is not dark at fjeld";

struct Item {
    sentence: &'static str,
    gold: String,
}

struct Read {
    sentence: &'static str,
    mean: String,
    sum: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== ADMIT v0.10.229 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Nothing is written. No loss is taken.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("a pair is two different given sentences. a repeated sentence is excluded.");
    println!("agreement that appears only after the gold step is derived. it is excluded.");
    println!("a model read is not turned into a target. bank gold is not a loss.");
    println!("the missed contradiction is not repaired. context is not substituted.");
    println!("phase 2 is not closed.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let mut shared: Option<BTreeMap<String, BTreeSet<&str>>> = None;
    for (seed, step) in CHECKS {
        let unseated_path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        let pick_path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !unseated_path.is_file() { bail!("the unseated file for seed {seed} is not on disk. this command does not train") }
        if !pick_path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk") }
        let before = std::fs::read(&unseated_path)?;
        println!("admit {seed} file sha256 {}.", sha256_hex(&before));
        let unseated = LocalModel::open_none(&unseated_path)?;
        let pick = LocalModel::open_none(&pick_path)?;
        println!("admit {seed} digest {}. pick digest {}.", unseated.parameter_digest()?, pick.parameter_digest()?);
        let pick_reads = reads(&pick, &items)?;
        let unseated_reads = reads(&unseated, &items)?;
        let pick_groups = groups(&pick_reads);
        let later_groups = groups(&unseated_reads);
        let mut derived = 0usize;
        for (tuple, sentences) in &later_groups {
            let earlier = pick_groups.get(tuple).cloned().unwrap_or_default();
            for sentence in sentences {
                if !earlier.contains(sentence) {
                    derived += 1;
                    println!("admit {seed} derived `{sentence}` tuple `{tuple}`.");
                }
            }
        }
        let mut admitted: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
        let mut refused = 0usize;
        for (tuple, sentences) in &pick_groups {
            if sentences.len() < 2 { continue; }
            let conflicts = contradictions(&pick_reads, tuple);
            if conflicts.is_empty() {
                admitted.insert(tuple.clone(), sentences.clone());
                println!("admit {seed} pair `{tuple}`.");
                for sentence in sentences { println!("admit {seed} member `{sentence}`."); }
            } else {
                refused += 1;
                println!("admit {seed} refused `{tuple}`.");
                for sentence in conflicts { println!("admit {seed} refused by `{sentence}`."); }
            }
        }
        let stored = unseated.read_tuple(EVIDENCE)?;
        let stored_group = pick_groups.get(&stored.0).map(|set| set.len()).unwrap_or(0);
        println!("admit {seed} stored mean {}. sum {}. pick group {stored_group}. not admitted by itself.", stored.0, stored.1);
        for sentence in PROBES {
            let read = unseated.read_tuple(sentence)?;
            let detected = is_conflict(&stored.0, &read.0, &read.1);
            let missed = sentence == MISSED && !detected;
            println!("admit {seed} probe `{sentence}` mean {}. sum {}. conflict {detected}. missed {missed}. not repaired. written false.", read.0, read.1);
        }
        let mut both = 0usize;
        for item in &items {
            let read = unseated.read_tuple(item.sentence)?;
            if read.0 == item.gold && read.1 == item.gold { both += 1; }
        }
        let after = std::fs::read(&unseated_path)?;
        if after != before { bail!("the unseated file for seed {seed} changed") }
        println!("admit {seed} file sha256 after {}.", sha256_hex(&after));
        println!(
            "admit {seed} derived {derived}. refused {refused}. admitted {}. both-hits {both} of {}. update taken false.",
            admitted.len(),
            items.len()
        );
        shared = Some(match shared {
            None => admitted,
            Some(prior) => {
                let mut kept = BTreeMap::new();
                for (tuple, sentences) in &admitted {
                    if let Some(other) = prior.get(tuple) {
                        let both: BTreeSet<&str> = sentences.intersection(other).copied().collect();
                        if both.len() >= 2 { kept.insert(tuple.clone(), both); }
                    }
                }
                kept
            }
        });
    }
    let shared = shared.unwrap_or_default();
    println!("admit shared admitted {}.", shared.len());
    for (tuple, sentences) in &shared {
        println!("admit shared `{tuple}`.");
        for sentence in sentences { println!("admit shared member `{sentence}`."); }
    }
    println!("admit self-generated sentences 0. bank gold supplied false. update taken false.");
    println!("admit subsequent update false. preservation after an update not tested.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 2 closed false. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the admit read held. An agreement is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn reads(model: &LocalModel, items: &[Item]) -> Result<Vec<Read>> {
    let mut out = Vec::new();
    for item in items {
        let (mean, sum) = model.read_tuple(item.sentence)?;
        out.push(Read { sentence: item.sentence, mean, sum });
    }
    Ok(out)
}

fn groups(reads: &[Read]) -> BTreeMap<String, BTreeSet<&'static str>> {
    let mut grouped: BTreeMap<String, BTreeSet<&'static str>> = BTreeMap::new();
    for read in reads {
        if read.mean != read.sum || !grounded(read.sentence, &read.mean) { continue; }
        grouped.entry(read.mean.clone()).or_default().insert(read.sentence);
    }
    grouped
}

fn contradictions(reads: &[Read], tuple: &str) -> Vec<&'static str> {
    let mut found = Vec::new();
    for read in reads {
        if is_conflict(tuple, &read.mean, &read.sum) { found.push(read.sentence); }
    }
    found
}

fn is_conflict(stored: &str, mean: &str, sum: &str) -> bool {
    let left = fields(stored);
    let mean = fields(mean);
    let sum = fields(sum);
    mean[0] == left[0] && mean[1] == left[1] && sum[0] == left[0] && sum[1] == left[1] && (mean[2] != left[2] || mean[3] != left[3])
}

fn grounded(sentence: &str, tuple: &str) -> bool {
    let [entity, context, relation, outcome] = fields(tuple);
    if entity.is_empty() || outcome.is_empty() || !has_word(sentence, entity) || !has_word(sentence, outcome) { return false; }
    if !context.is_empty() && !has_word(sentence, context) { return false; }
    match relation {
        "is" => has_word(sentence, "is"),
        "is not" => has_word(sentence, "is") && has_word(sentence, "not"),
        _ => false,
    }
}

fn has_word(sentence: &str, word: &str) -> bool {
    sentence.split_whitespace().any(|token| token == word)
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

fn items() -> Result<Vec<Item>> {
    let (diverse, anchors) = lesson(130)?;
    let mut known = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        known.insert(row.sentence.clone());
    }
    if known.contains(SOURCE) || known.contains(EVIDENCE) { bail!("a held sentence is in the lesson") }
    for sentence in PROBES {
        if known.contains(sentence) { bail!("`{sentence}` is in the lesson") }
    }
    println!("admit source in the lesson false. evidence sentence in the lesson false. probes in the lesson false.");
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if !seen.insert(sentence) { bail!("`{sentence}` is already in the suite") }
            rows.push(Item { sentence, gold });
        }
    }
    if !rows.iter().any(|row| row.sentence == EVIDENCE) || !rows.iter().any(|row| row.sentence == SOURCE) {
        bail!("the suite does not contain the recorded sentences")
    }
    println!("admit scored sentences {}. self-generated sentences 0.", rows.len());
    Ok(rows)
}
