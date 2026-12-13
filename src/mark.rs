//! v0.10.204. Rules on, and the clause-and-stem functions, on the files band already chose.
//! This command does not train. The two paths are not added together.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::LocalModel;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::UNTOUCHED;
use crate::route::{pipeline_fields, same_fields, SEAT_FILE};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEM_HASH: &str = "306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6";
const CHOSEN: [(u64, u32); 3] = [(199, 3200), (211, 2000), (223, 1600)];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== MARK v0.10.204 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. The band choice is already the unconstrained maximum.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("there is no file at step 200.");
    println!("a lower structural score is not a worse suite. seed 223 at step 4824 is fronted 6 of 6.");
    println!("rules on is a programmed rule.");
    println!("the stem line is not added to the reader line.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let banks = banks();
    for (seed, step) in CHOSEN {
        let path = weight(dir, seed, step);
        if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
        let model = LocalModel::open_none(&path)?;
        println!("mark seed {seed} step {step}.");
        for (label, rows) in &banks {
            let mut ruled = 0usize;
            let mut stemmed = 0usize;
            let mut stem_failed = false;
            for (sentence, gold) in rows {
                let read = model.point_none_modes(sentence)?;
                let positive = model.polarity_logit(sentence)? > 0.0;
                let relation = if read.mean.relation == "is not" { "is not" } else if positive { "is" } else { "is not" };
                if format!("{}|{}|{relation}|{}", read.mean.entity, read.mean_refused, read.mean.outcome) == *gold {
                    ruled += 1;
                }
                if !stem_failed {
                    match pipeline_fields(&model, sentence) {
                        Ok(got) if same_fields(&got, gold) => stemmed += 1,
                        Ok(_) => {}
                        Err(error) => {
                            println!("mark seed {seed} stem on this file failed: {error}");
                            stem_failed = true;
                        }
                    }
                }
            }
            let n = rows.len();
            println!("mark seed {seed} rules on {label} mean {ruled} of {n}. that line is a programmed rule.");
            if !stem_failed {
                println!("mark seed {seed} stem on this file {label} {stemmed} of {n}. that line is not the recorded 20 of 20.");
            }
        }
    }
    let stem_path = dir.join(SEAT_FILE);
    if !stem_path.is_file() {
        println!("the recorded clause-stem file is not on disk.");
    } else {
        let bytes = std::fs::read(&stem_path)?;
        let hash = sha256_hex(&bytes);
        println!("recorded clause-stem sha256 {hash}.");
        println!("recorded clause-stem hash matches {}.", hash == STEM_HASH);
        if hash == STEM_HASH {
            let model = LocalModel::open_matched(&stem_path)?;
            println!("recorded clause-stem parameters {}.", model.parameters());
            for (label, rows) in &banks {
                let mut hits = 0usize;
                for (sentence, gold) in rows {
                    let got = pipeline_fields(&model, sentence)?;
                    if same_fields(&got, gold) { hits += 1; }
                }
                println!("mark recorded clause-stem file {label} {} of {}. that line is not these checkpoints.", hits, rows.len());
            }
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the mark read held. A stem line is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn weight(dir: &Path, seed: u64, step: u32) -> PathBuf {
    dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"))
}

fn banks() -> Vec<(&'static str, Vec<(&'static str, String)>)> {
    vec![
        ("eight", ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))).collect()),
        ("fresh", FRESH.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("prior", PRIOR.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("reserved", RESERVED.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("fronted", FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("twenty", TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("untouched", UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
    ]
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}
