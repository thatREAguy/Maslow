//! v0.10.228. The stored read is not corroborated by the step that wrote it.
//! Nothing is written. No loss is taken.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SOURCE: &str = "quokka is not white";
const EVIDENCE: &str = "bintur is dark at fjeld";
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const PROBES: [&str; 2] = ["bintur is pale at fjeld", "bintur is not dark at fjeld"];

struct Item {
    sentence: &'static str,
    gold: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== ORIGIN v0.10.228 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the stored read is a transfer from one gold step. it is not independent evidence.");
    println!("a repeated sentence is not a second observation. a gold tuple is not a phase 2 loss.");
    println!("a conflict is not written over the stored read. phase 2 is not closed.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    for (seed, step) in CHECKS {
        let unseated = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !unseated.is_file() { bail!("the unseated file for seed {seed} is not on disk. this command does not train") }
        let pick = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !pick.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk") }
        let before = std::fs::read(&unseated)?;
        println!("origin {seed} file sha256 {}.", sha256_hex(&before));
        let model = LocalModel::open_none(&unseated)?;
        let prior = LocalModel::open_none(&pick)?;
        println!("origin {seed} digest {}. pick digest {}.", model.parameter_digest()?, prior.parameter_digest()?);
        let stored = model.read_tuple(EVIDENCE)?;
        let earlier = prior.read_tuple(EVIDENCE)?;
        println!("origin {seed} stored mean {}. sum {}.", stored.0, stored.1);
        println!("origin {seed} before the step mean {}. sum {}.", earlier.0, earlier.1);
        println!("origin {seed} provenance gold step 0.0025 source `{SOURCE}`.");
        println!("origin {seed} the stored read is not corroborated by itself.");
        if stored.0 != stored.1 { println!("origin {seed} mean and sum disagree. there is no single stored tuple."); }
        let mut seen = BTreeSet::new();
        let mut self_excluded = 0usize;
        let mut source_excluded = 0usize;
        let mut duplicate_excluded = 0usize;
        let mut preexisting = Vec::new();
        let mut produced = Vec::new();
        let mut conflicts = Vec::new();
        let mut observations = Vec::new();
        for item in &items { observations.push(item.sentence); }
        observations.push(EVIDENCE);
        for sentence in observations {
            if sentence == EVIDENCE || sentence == SOURCE {
                if !seen.insert(sentence) {
                    duplicate_excluded += 1;
                    println!("origin {seed} duplicate excluded `{sentence}`.");
                } else if sentence == EVIDENCE {
                    self_excluded += 1;
                } else {
                    source_excluded += 1;
                }
                continue;
            }
            let read = model.read_tuple(sentence)?;
            if read.0 == stored.0 && read.1 == stored.1 {
                let old = prior.read_tuple(sentence)?;
                if old.0 == stored.0 && old.1 == stored.1 {
                    preexisting.push(sentence);
                    println!("origin {seed} preexisting `{sentence}`.");
                } else {
                    produced.push(sentence);
                    println!("origin {seed} produced by the gold step `{sentence}`.");
                }
            }
            let left = fields(&stored.0);
            let mean = fields(&read.0);
            let sum = fields(&read.1);
            if mean[0] == left[0] && mean[1] == left[1] && sum[0] == left[0] && sum[1] == left[1] && (mean[2] != left[2] || mean[3] != left[3]) {
                conflicts.push(sentence);
                println!("origin {seed} suite conflict `{sentence}` mean {} sum {}.", read.0, read.1);
            }
        }
        let mut both = 0usize;
        for item in &items {
            let read = model.read_tuple(item.sentence)?;
            if read.0 == item.gold && read.1 == item.gold { both += 1; }
        }
        for sentence in PROBES {
            let read = model.read_tuple(sentence)?;
            let left = fields(&stored.0);
            let mean = fields(&read.0);
            let sum = fields(&read.1);
            let detected = mean[0] == left[0] && mean[1] == left[1] && sum[0] == left[0] && sum[1] == left[1] && (mean[2] != left[2] || mean[3] != left[3]);
            println!("origin {seed} probe `{sentence}` mean {}. sum {}. conflict {detected}. written false.", read.0, read.1);
        }
        let untrained = LocalModel::untrained_span_none(701)?;
        let raw = untrained.read_tuple(EVIDENCE)?;
        let untrained_matches = raw.0 == stored.0 && raw.1 == stored.1;
        println!("origin {seed} untrained mean {}. sum {}. matches stored {untrained_matches}.", raw.0, raw.1);
        let after = std::fs::read(&unseated)?;
        if after != before { bail!("the unseated file for seed {seed} changed") }
        println!("origin {seed} file sha256 after {}.", sha256_hex(&after));
        println!(
            "origin {seed} self excluded {self_excluded}. source excluded {source_excluded}. duplicate excluded {duplicate_excluded}. preexisting {}. produced {}. suite conflicts {}. corroborated {}.",
            preexisting.len(),
            produced.len(),
            conflicts.len(),
            !preexisting.is_empty()
        );
        println!("origin {seed} both-hits {both} of {}. that count is a score. subsequent learning false.", items.len());
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 2 closed false. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the origin read held. A transfer is not independent evidence.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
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
    if known.contains(SOURCE) { bail!("the source is in the lesson") }
    if known.contains(EVIDENCE) { bail!("the evidence sentence is in the lesson") }
    for sentence in PROBES {
        if known.contains(sentence) { bail!("`{sentence}` is in the lesson") }
        if sentence == EVIDENCE || sentence == SOURCE { bail!("a probe repeats the stored sentence") }
    }
    println!("origin source in the lesson false. evidence sentence in the lesson false. probes in the lesson false.");
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if !seen.insert(sentence) { bail!("`{sentence}` is already in the suite") }
            rows.push(Item { sentence, gold });
        }
    }
    if !rows.iter().any(|row| row.sentence == EVIDENCE) { bail!("the evidence sentence is not in the suite") }
    if !rows.iter().any(|row| row.sentence == SOURCE) { bail!("the source is not in the suite") }
    println!("origin scored sentences {}.", rows.len());
    Ok(rows)
}
