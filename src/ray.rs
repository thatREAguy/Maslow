//! v0.10.226. The open interval on one existing gradient. The loss is not changed.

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
const STEPS: [f64; 7] = [0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005];
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const WATCH: [&str; 2] = ["quokka is not white at carr", "bintur is dark at fjeld"];

struct Item {
    kind: &'static str,
    sentence: &'static str,
    gold: String,
}

struct Arm {
    lr: f64,
    gained: BTreeSet<String>,
    broken: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== RAY v0.10.226 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the gate is not removed. the gold tuple is still supplied.");
    println!("the source is `{SOURCE}`. seed 199 is not this pair. it is not stepped.");
    println!("a hit is the mean tuple and the sum tuple. a programmed repair is not applied.");
    println!("steps 0.002 0.0025 0.003 0.0035 0.004 0.0045 0.005. these are not a training setting.");
    println!("a candidate is not a written memory. this command does not close phase 1.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut arms = Vec::new();
    let mut first_break: BTreeMap<u64, f64> = BTreeMap::new();
    let mut first_watch: BTreeMap<(u64, &str), f64> = BTreeMap::new();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk. this command does not train") }
        let mut model = LocalModel::open_none(&path)?;
        let digest = model.parameter_digest()?;
        println!("ray {seed} step {step} parameters {}. digest {digest}.", model.parameters());
        for lr in STEPS {
            let views = model.step_on(SOURCE, "quokka", "", "white", lr, &texts)?;
            let again = model.parameter_digest()?;
            if again != digest { bail!("seed {seed} was not restored at {lr}") }
            let mut gained = BTreeSet::new();
            let mut broken = 0usize;
            for (item, (before, after)) in items.iter().zip(views) {
                let was = before.mean_line == item.gold && before.sum_line == item.gold;
                let now = after.mean_line == item.gold && after.sum_line == item.gold;
                if item.kind == "source" {
                    println!("ray {seed} {lr:.4} source mean {} -> {}. sum {} -> {}. not a transfer count.", before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                    continue;
                }
                if before.mean_line == after.mean_line && before.sum_line == after.sum_line { continue; }
                if !was && now {
                    gained.insert(item.sentence.to_string());
                    println!("ray {seed} {lr:.4} gain `{}`.", item.sentence);
                    continue;
                }
                if was && !now {
                    broken += 1;
                    println!("ray {seed} {lr:.4} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                    continue;
                }
                println!("ray {seed} {lr:.4} moved `{}` mean {} -> {}. sum {} -> {}. not a both-hit change.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line);
            }
            if broken > 0 { first_break.entry(seed).or_insert(lr); }
            for sentence in WATCH {
                if gained.contains(sentence) { first_watch.entry((seed, sentence)).or_insert(lr); }
            }
            println!("ray {seed} {lr:.4} gained {}. broken {broken}. digest match true.", gained.len());
            arms.push(Arm { lr, gained, broken });
        }
    }
    let mut meeting = None;
    for lr in STEPS {
        let group: Vec<&Arm> = arms.iter().filter(|arm| arm.lr == lr).collect();
        let named = shared(group.iter().copied(), |arm| &arm.gained);
        let clean = shared(group.iter().copied().filter(|arm| arm.broken == 0), |arm| &arm.gained);
        println!("ray {lr:.4} named on two seeds {}.", named.len());
        for sentence in &named { println!("ray {lr:.4} named `{sentence}`."); }
        println!("ray {lr:.4} clean shared {}.", clean.len());
        for sentence in &clean { println!("ray {lr:.4} clean shared `{sentence}`."); }
        let candidate = !clean.is_empty();
        if candidate && meeting.is_none() { meeting = Some(lr); }
        println!("ray {lr:.4} candidate {candidate}. written false.");
    }
    for (seed, _) in CHECKS {
        match first_break.get(&seed) {
            Some(lr) => println!("ray {seed} first break {lr:.4}."),
            None => println!("ray {seed} first break none."),
        }
        for sentence in WATCH {
            match first_watch.get(&(seed, sentence)) {
                Some(lr) => println!("ray {seed} first `{sentence}` {lr:.4}."),
                None => println!("ray {seed} first `{sentence}` none."),
            }
        }
    }
    let break_at = first_break.values().copied().min_by(|left, right| left.partial_cmp(right).unwrap());
    match (meeting, break_at) {
        (Some(gain), Some(broke)) if gain < broke => println!("ray order: clean shared at {gain:.4} is before a break at {broke:.4}. written false."),
        (Some(gain), None) => println!("ray order: clean shared at {gain:.4}. no break on this grid. written false."),
        (_, Some(broke)) => println!("ray order: a break at {broke:.4} is first. this source is not separated on this grid."),
        (None, None) => println!("ray order: no clean share and no break. this grid does not separate the source."),
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 1 closed false. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the ray read held. An interval is not a seated reader.");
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

fn items() -> Result<Vec<Item>> {
    let (diverse, anchors) = lesson(130)?;
    let mut known = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        known.insert(row.sentence.clone());
    }
    if known.contains(SOURCE) { bail!("the source is in the lesson") }
    println!("ray source in the lesson false.");
    let mut rows = Vec::new();
    rows.push(Item { kind: "source", sentence: SOURCE, gold: "quokka||is not|white".to_string() });
    let mut suite = 0usize;
    let mut seen = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if sentence == SOURCE { continue; }
            suite += 1;
            seen.insert(sentence);
            rows.push(Item { kind: "suite", sentence, gold });
        }
    }
    if suite != 69 { bail!("the transfer set is not 69") }
    for sentence in WATCH {
        if !seen.contains(sentence) { bail!("`{sentence}` is not in the suite") }
    }
    Ok(rows)
}
