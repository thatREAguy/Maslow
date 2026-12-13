//! v0.10.219. Whether the same rows become both-hits on two seeds without a broken tuple.
//! The gold tuple is still supplied. Nothing is written. No programmed repair is applied.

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
const STEPS: [f64; 4] = [0.0005, 0.001, 0.002, 0.005];
const CHECKS: [(u64, u32); 3] = [(199, 3200), (211, 2000), (223, 1600)];

struct Item {
    kind: &'static str,
    sentence: &'static str,
    gold: String,
}

struct Arm {
    seed: u64,
    lr: f64,
    gained: BTreeSet<String>,
    sealed: BTreeSet<String>,
    broken: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== SAME v0.10.219 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the gold tuple is still supplied.");
    println!("the source is `{SOURCE}`. the source is not a transfer count.");
    println!("a hit is the mean tuple and the sum tuple. a programmed repair is not applied.");
    println!("steps 0.0005 0.001 0.002 0.005. these are not a training setting.");
    println!("a candidate is not a written memory. this is not autonomous acquisition.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut arms = Vec::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk. this command does not train") }
        let mut model = LocalModel::open_none(&path)?;
        let digest = model.parameter_digest()?;
        println!("same {seed} step {step} parameters {}. digest {digest}.", model.parameters());
        for lr in STEPS {
            let views = model.step_on(SOURCE, "quokka", "", "white", lr, &texts)?;
            let again = model.parameter_digest()?;
            if again != digest { bail!("seed {seed} was not restored at {lr}") }
            let mut gained = BTreeSet::new();
            let mut sealed_gained = BTreeSet::new();
            let mut broken = 0usize;
            let mut entity_lost = 0usize;
            let mut context_lost = 0usize;
            let mut outcome_lost = 0usize;
            let mut polarity_lost = 0usize;
            for (item, (before, after)) in items.iter().zip(views) {
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if item.kind == "source" {
                    println!("same {seed} {lr} source mean {} -> {}. sum {} -> {}. not a transfer count.", before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                    continue;
                }
                if before.mean_line == after.mean_line && before.sum_line == after.sum_line { continue; }
                if item.kind == "sealed" {
                    if !was && now { sealed_gained.insert(item.sentence.to_string()); }
                    println!("same {seed} {lr} sealed `{}` mean {} -> {}. sum {} -> {}. gold {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, item.gold);
                    continue;
                }
                if !was && now {
                    gained.insert(item.sentence.to_string());
                    println!("same {seed} {lr} gain `{}` mean {} -> {}. sum {} -> {}. gold {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, item.gold);
                    continue;
                }
                if was && !now {
                    broken += 1;
                    if after.mean_line == item.gold {
                        println!("same {seed} {lr} break `{}` sum broke. mean held. sum {} -> {}. gold {}.", item.sentence, before.sum_line, after.sum_line, item.gold);
                    } else {
                        let left = fields(&before.mean_line);
                        let right = fields(&after.mean_line);
                        let gold = fields(&item.gold);
                        if left[0] == gold[0] && right[0] != gold[0] { entity_lost += 1; }
                        if left[1] == gold[1] && right[1] != gold[1] { context_lost += 1; }
                        if left[3] == gold[3] && right[3] != gold[3] { outcome_lost += 1; }
                        if left[2] == gold[2] && right[2] != gold[2] { polarity_lost += 1; }
                        println!(
                            "same {seed} {lr} break `{}` entity {} -> {}. context {} -> {}. outcome {} -> {}. polarity {} -> {}. gold {}.",
                            item.sentence, left[0], right[0], left[1], right[1], left[3], right[3], left[2], right[2], item.gold
                        );
                    }
                    continue;
                }
                println!("same {seed} {lr} moved `{}` mean {} -> {}. sum {} -> {}. gold {}. not a both-hit change.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, item.gold);
            }
            println!(
                "same {seed} {lr} gained {}. broken {broken}. entity lost {entity_lost}. context lost {context_lost}. outcome lost {outcome_lost}. polarity lost {polarity_lost}. digest match true.",
                gained.len()
            );
            arms.push(Arm { seed, lr, gained, sealed: sealed_gained, broken });
        }
    }
    for lr in STEPS {
        let group: Vec<&Arm> = arms.iter().filter(|arm| arm.lr == lr).collect();
        let named = shared(group.iter().copied(), |arm| &arm.gained);
        let clean = shared(group.iter().copied().filter(|arm| arm.broken == 0), |arm| &arm.gained);
        let sealed = shared(group.iter().copied(), |arm| &arm.sealed);
        println!("same {lr} named on two seeds {}.", named.len());
        for sentence in &named { println!("same {lr} named `{sentence}`."); }
        let clean_seeds: Vec<u64> = group.iter().filter(|arm| arm.broken == 0).map(|arm| arm.seed).collect();
        println!("same {lr} clean seeds {}.", clean_seeds.len());
        for seed in clean_seeds { println!("same {lr} clean seed {seed}."); }
        println!("same {lr} clean shared {}.", clean.len());
        for sentence in &clean { println!("same {lr} clean shared `{sentence}`."); }
        println!("same {lr} sealed shared {}.", sealed.len());
        for sentence in &sealed { println!("same {lr} sealed shared `{sentence}`."); }
        println!("same {lr} candidate {}. written false. gold still supplied.", !clean.is_empty());
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the same read held. A shared name is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn shared<'a>(arms: impl Iterator<Item = &'a Arm>, field: impl Fn(&Arm) -> &BTreeSet<String>) -> Vec<String> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for arm in arms {
        for sentence in field(arm) {
            *counts.entry(sentence).or_insert(0) += 1;
        }
    }
    counts.into_iter().filter(|(_, count)| *count >= 2).map(|(sentence, _)| sentence.to_string()).collect()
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
    let mut rows = Vec::new();
    rows.push(Item { kind: "source", sentence: SOURCE, gold: "quokka||is not|white".to_string() });
    let mut suite = 0usize;
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if sentence == SOURCE { continue; }
            suite += 1;
            rows.push(Item { kind: "suite", sentence, gold });
        }
    }
    if suite != 69 { bail!("the transfer set is not 69") }
    let sealed = [
        ("nave is pale", "nave||is|pale"),
        ("pith is not white", "pith||is not|white"),
        ("nave is gray at unst", "nave|unst|is|gray"),
        ("pith is not blue at cloy", "pith|cloy|is not|blue"),
    ];
    for (sentence, gold) in sealed {
        if known.contains(sentence) { bail!("{sentence} is in the lesson") }
        if rows.iter().any(|row| row.sentence == sentence) { bail!("{sentence} is already an eval row") }
        rows.push(Item { kind: "sealed", sentence, gold: gold.to_string() });
    }
    Ok(rows)
}
