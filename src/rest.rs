//! v0.10.218. The same restored step on three checkpoints.
//! The supervised row is not a transfer count. The sealed rows are not the seventy.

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
const STEPS: [f64; 2] = [0.0005, 0.005];
const CHECKS: [(u64, u32); 3] = [(199, 3200), (211, 2000), (223, 1600)];

struct Item {
    kind: &'static str,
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
    println!("=== REST v0.10.218 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. the source is `{SOURCE}`.");
    println!("the source is not a transfer count.");
    println!("a programmed rule is not applied.");
    println!("steps 0.0005 0.005. these are not a training setting.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk. this command does not train") }
        let mut model = LocalModel::open_none(&path)?;
        let digest = model.parameter_digest()?;
        println!("rest {seed} step {step} parameters {}. digest {digest}.", model.parameters());
        for lr in STEPS {
            let views = model.step_on(SOURCE, "quokka", "", "white", lr, &texts)?;
            let again = model.parameter_digest()?;
            if again != digest { bail!("seed {seed} was not restored at {lr}") }
            let mut transfer_before = 0usize;
            let mut transfer_after = 0usize;
            let mut gained = 0usize;
            let mut broken = 0usize;
            let mut sealed_before = 0usize;
            let mut sealed_after = 0usize;
            let mut sealed_gained = 0usize;
            let mut sealed_broken = 0usize;
            let mut held = 0usize;
            let mut context_lost = 0usize;
            let mut outcome_lost = 0usize;
            let mut polarity_lost = 0usize;
            for (item, (before, after)) in items.iter().zip(views) {
                let was = before.mean_line == item.gold;
                let now = after.mean_line == item.gold;
                if item.kind == "source" {
                    println!("rest {seed} {lr} source mean {} -> {}. not a transfer count.", before.mean_line, after.mean_line);
                    continue;
                }
                if item.kind == "sealed" {
                    if was { sealed_before += 1; }
                    if now { sealed_after += 1; }
                    if !was && now { sealed_gained += 1; }
                    if was && !now { sealed_broken += 1; }
                    if before.mean_line != after.mean_line {
                        println!("rest {seed} {lr} sealed `{}` mean {} -> {}. gold {}.", item.sentence, before.mean_line, after.mean_line, item.gold);
                    }
                    continue;
                }
                if was { transfer_before += 1; }
                if now { transfer_after += 1; }
                if !was && now { gained += 1; }
                if was && !now {
                    broken += 1;
                    let left = fields(&before.mean_line);
                    let right = fields(&after.mean_line);
                    let gold = fields(&item.gold);
                    if left[1] == gold[1] && right[1] != gold[1] { context_lost += 1; }
                    if left[3] == gold[3] && right[3] != gold[3] { outcome_lost += 1; }
                    if left[2] == gold[2] && right[2] != gold[2] { polarity_lost += 1; }
                    println!(
                        "rest {seed} {lr} break `{}` context {} -> {}. outcome {} -> {}. polarity {} -> {}. gold {}.",
                        item.sentence, left[1], right[1], left[3], right[3], left[2], right[2], item.gold
                    );
                } else if was && now {
                    held += 1;
                }
            }
            println!(
                "rest {seed} {lr} transfer mean {transfer_before} -> {transfer_after} of 69. gained {gained}. broken {broken}. held {held}."
            );
            println!(
                "rest {seed} {lr} sealed mean {sealed_before} -> {sealed_after} of 4. gained {sealed_gained}. broken {sealed_broken}."
            );
            println!(
                "rest {seed} {lr} context lost {context_lost}. outcome lost {outcome_lost}. polarity lost {polarity_lost}. digest match true."
            );
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the rest read held. A sealed row is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
        parts.next().unwrap_or(""),
    ]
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
