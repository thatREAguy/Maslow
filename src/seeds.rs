//! v0.10.215. The restored step on four structures and three recorded checkpoints.
//! A hit is both tuples. The loss is unchanged. A contrastive arm is not authorized.

use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEPS: [f64; 2] = [0.0005, 0.005];
const CHECKS: [(u64, u32); 3] = [(199, 3200), (211, 2000), (223, 1600)];

struct Source {
    kind: &'static str,
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    outcome: &'static str,
}

struct Eval {
    sentence: &'static str,
    gold: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== SEEDS v0.10.215 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. a contrastive arm is not authorized.");
    println!("a gold-free update is not this command.");
    println!("a programmed rule is not applied.");
    println!("a hit is the sum tuple and the mean tuple.");
    println!("steps 0.0005 0.005. these are not a training setting.");
    println!("checkpoints 199 at 3200. 211 at 2000. 223 at 1600.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let rows = evals();
    let texts: Vec<&str> = rows.iter().map(|row| row.sentence).collect();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk. this command does not train") }
        let mut model = LocalModel::open_none(&path)?;
        let slot = model.absence("tenrec is pale")?.slot_score;
        println!("seeds {seed} step {step} parameters {}. tenrec slot {slot:.6}.", model.parameters());
        for source in sources() {
            for lr in STEPS {
                let views = model.step_on(source.sentence, source.entity, source.context, source.outcome, lr, &texts)?;
                let mut direct_before = 0usize;
                let mut direct_after = 0usize;
                let mut other_before = 0usize;
                let mut other_after = 0usize;
                let mut unfamiliar_before = 0usize;
                let mut unfamiliar_after = 0usize;
                let mut kept_broken = 0usize;
                let mut polarity_lost = 0usize;
                let mut changed = 0usize;
                for (row, (before, after)) in rows.iter().zip(views) {
                    let tag = tag(source.sentence, row.sentence);
                    let both_before = before.mean_line == row.gold && before.sum_line == row.gold;
                    let both_after = after.mean_line == row.gold && after.sum_line == row.gold;
                    if before.mean_line != after.mean_line || before.sum_line != after.sum_line {
                        changed += 1;
                        println!(
                            "seeds {seed} {lr} {} {tag} `{}` mean {} -> {}. sum {} -> {}.",
                            source.kind, row.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line
                        );
                    }
                    match tag {
                        "direct" => {
                            if both_before { direct_before += 1; }
                            if both_after { direct_after += 1; }
                        }
                        "other" => {
                            if both_before { other_before += 1; }
                            if both_after { other_after += 1; }
                        }
                        "unfamiliar" => {
                            if both_before { unfamiliar_before += 1; }
                            if both_after { unfamiliar_after += 1; }
                        }
                        "kept" => {
                            if both_before && !both_after { kept_broken += 1; }
                        }
                        _ => {}
                    }
                    if relation(&before.mean_line) == relation(row.gold) && relation(&after.mean_line) != relation(row.gold) {
                        polarity_lost += 1;
                    }
                }
                println!(
                    "seeds {seed} {lr} {} direct both {direct_before} -> {direct_after}. other both {other_before} -> {other_after} of 3. unfamiliar both {unfamiliar_before} -> {unfamiliar_after} of 2. kept broken {kept_broken} of 3. polarity lost {polarity_lost}. changed {changed}.",
                    source.kind
                );
            }
        }
        let again = model.absence("tenrec is pale")?.slot_score;
        println!("seeds {seed} memory tenrec slot {again:.6}.");
        if (again - slot).abs() > 1e-5 { bail!("seed {seed} was not restored") }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the seeds read held. Another seed is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn relation(line: &str) -> &str {
    line.split('|').nth(2).unwrap_or("")
}

fn tag(source: &str, sentence: &str) -> &'static str {
    if source == sentence {
        "direct"
    } else if sentence.contains("qivex") {
        "unfamiliar"
    } else if sentence.contains("tahr") || sentence.contains("fern") || sentence.contains("cuscus") {
        "kept"
    } else {
        "other"
    }
}

fn sources() -> Vec<Source> {
    vec![
        Source { kind: "bare-aff", sentence: "tenrec is pale", entity: "tenrec", context: "", outcome: "pale" },
        Source { kind: "placed-aff", sentence: "numbat is gray at rinn", entity: "numbat", context: "rinn", outcome: "gray" },
        Source { kind: "bare-neg", sentence: "quokka is not white", entity: "quokka", context: "", outcome: "white" },
        Source { kind: "placed-neg", sentence: "quoll is not blue at jebel", entity: "quoll", context: "jebel", outcome: "blue" },
    ]
}

fn evals() -> Vec<Eval> {
    vec![
        Eval { sentence: "tenrec is pale", gold: "tenrec||is|pale" },
        Eval { sentence: "numbat is gray at rinn", gold: "numbat|rinn|is|gray" },
        Eval { sentence: "quokka is not white", gold: "quokka||is not|white" },
        Eval { sentence: "quoll is not blue at jebel", gold: "quoll|jebel|is not|blue" },
        Eval { sentence: "qivex is blue at zorp", gold: "qivex|zorp|is|blue" },
        Eval { sentence: "qivex is not blue", gold: "qivex||is not|blue" },
        Eval { sentence: "tahr is gray", gold: "tahr||is|gray" },
        Eval { sentence: "fern is green at noon", gold: "fern|noon|is|green" },
        Eval { sentence: "cuscus is not green at kame", gold: "cuscus|kame|is not|green" },
    ]
}
