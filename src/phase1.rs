//! v0.10.222. Phase 1 begins. Other labeled sources. The quokka step is not repeated.
//! Each step is restored. Nothing is written. PEAK stays seated.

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
const STEPS: [f64; 2] = [0.001, 0.002];
const CHECKS: [(u64, u32); 3] = [(199, 3200), (211, 2000), (223, 1600)];

struct Source {
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    outcome: &'static str,
    gold: &'static str,
}

const SOURCES: [Source; 3] = [
    Source { sentence: "tenrec is pale", entity: "tenrec", context: "", outcome: "pale", gold: "tenrec||is|pale" },
    Source { sentence: "numbat is gray at rinn", entity: "numbat", context: "rinn", outcome: "gray", gold: "numbat|rinn|is|gray" },
    Source { sentence: "quoll is not blue at jebel", entity: "quoll", context: "jebel", outcome: "blue", gold: "quoll|jebel|is not|blue" },
];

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
    println!("=== PHASE1 v0.10.222 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("phase 1 is open. the loss is loss sign. the gold tuple is still supplied.");
    println!("the quokka source is not repeated. step 0.005 is not repeated.");
    println!("a hit is the mean tuple and the sum tuple. a programmed repair is not applied.");
    println!("steps 0.001 0.002. these are not a training setting.");
    println!("PEAK stays seated.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    let mut any_candidate = false;
    for source in SOURCES {
        println!("phase1 source `{}` gold {}.", source.sentence, source.gold);
        let mut arms = Vec::new();
        for (seed, step) in CHECKS {
            let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
            if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk. this command does not train") }
            let mut model = LocalModel::open_none(&path)?;
            let digest = model.parameter_digest()?;
            println!("phase1 {seed} step {step} parameters {}. digest {digest}.", model.parameters());
            for lr in STEPS {
                let views = model.step_on(source.sentence, source.entity, source.context, source.outcome, lr, &texts)?;
                let again = model.parameter_digest()?;
                if again != digest { bail!("seed {seed} was not restored at {lr}") }
                let mut gained = BTreeSet::new();
                let mut sealed_gained = BTreeSet::new();
                let mut broken = 0usize;
                let mut entity_lost = 0usize;
                let mut context_lost = 0usize;
                let mut outcome_lost = 0usize;
                let mut polarity_lost = 0usize;
                let mut other = 0usize;
                for (item, (before, after)) in items.iter().zip(&views) {
                    let was = before.mean_line == item.gold && before.sum_line == item.gold;
                    let now = after.mean_line == item.gold && after.sum_line == item.gold;
                    if item.sentence == source.sentence {
                        println!("phase1 {seed} {lr} source mean {} -> {}. sum {} -> {}. not a transfer count.", before.mean_line, after.mean_line, before.sum_line, after.sum_line);
                        continue;
                    }
                    if before.mean_line == after.mean_line && before.sum_line == after.sum_line { continue; }
                    if item.kind == "sealed" {
                        if !was && now { sealed_gained.insert(item.sentence.to_string()); }
                        println!("phase1 {seed} {lr} sealed `{}` mean {} -> {}. sum {} -> {}. gold {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, item.gold);
                        continue;
                    }
                    if !was && now {
                        gained.insert(item.sentence.to_string());
                        println!("phase1 {seed} {lr} gain `{}` mean {} -> {}. sum {} -> {}. gold {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line, item.gold);
                        continue;
                    }
                    if was && !now {
                        broken += 1;
                        if after.mean_line == item.gold {
                            println!("phase1 {seed} {lr} break `{}` sum broke. mean held. sum {} -> {}. gold {}.", item.sentence, before.sum_line, after.sum_line, item.gold);
                        } else {
                            let left = fields(&before.mean_line);
                            let right = fields(&after.mean_line);
                            let gold = fields(&item.gold);
                            if left[0] == gold[0] && right[0] != gold[0] { entity_lost += 1; }
                            if left[1] == gold[1] && right[1] != gold[1] { context_lost += 1; }
                            if left[3] == gold[3] && right[3] != gold[3] { outcome_lost += 1; }
                            if left[2] == gold[2] && right[2] != gold[2] { polarity_lost += 1; }
                            println!(
                                "phase1 {seed} {lr} break `{}` entity {} -> {}. context {} -> {}. outcome {} -> {}. polarity {} -> {}. gold {}.",
                                item.sentence, left[0], right[0], left[1], right[1], left[3], right[3], left[2], right[2], item.gold
                            );
                        }
                        continue;
                    }
                    other += 1;
                }
                println!(
                    "phase1 {seed} {lr} gained {}. broken {broken}. entity lost {entity_lost}. context lost {context_lost}. outcome lost {outcome_lost}. polarity lost {polarity_lost}. other moves {other}. digest match true.",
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
            let candidate = !clean.is_empty();
            if candidate { any_candidate = true; }
            println!("phase1 `{lr}` source `{}` named on two seeds {}.", source.sentence, named.len());
            for sentence in &named { println!("phase1 `{lr}` named `{sentence}`."); }
            println!("phase1 `{lr}` clean shared {}.", clean.len());
            for sentence in &clean { println!("phase1 `{lr}` clean shared `{sentence}`."); }
            let clean_seeds: Vec<u64> = group.iter().filter(|arm| arm.broken == 0).map(|arm| arm.seed).collect();
            println!("phase1 `{lr}` clean seeds {}.", clean_seeds.len());
            for seed in clean_seeds { println!("phase1 `{lr}` clean seed {seed}."); }
            println!("phase1 `{lr}` sealed shared {}. that line is not the candidate.", sealed.len());
            for sentence in &sealed { println!("phase1 `{lr}` sealed shared `{sentence}`."); }
            println!("phase1 `{lr}` source `{}` candidate {candidate}. written false.", source.sentence);
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 1 closed {any_candidate}. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the phase 1 read held. A candidate is not a seated reader.");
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
    let mut golds = BTreeMap::new();
    let mut rows = Vec::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            golds.insert(sentence, gold.clone());
            rows.push(Item { kind: "suite", sentence, gold });
        }
    }
    if rows.len() != 70 { bail!("the suite is not 70 sentences") }
    for source in SOURCES {
        match golds.get(source.sentence) {
            Some(gold) if gold == source.gold => {}
            Some(gold) => bail!("the source gold does not match the suite: {gold}"),
            None => bail!("the source is not in the suite"),
        }
        if known.contains(source.sentence) { bail!("{} is in the lesson", source.sentence) }
    }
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
