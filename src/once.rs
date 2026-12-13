//! v0.10.217. One restored bare-negative step, then the seventy sentences.
//! The lemma map is a programmed rule. It is not the pointer.

use crate::clip::{banks, lexical, overlap_blank};
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== ONCE v0.10.217 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. One raw step is restored. Step 0.005.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the source is quokka is not white. the loss is loss sign.");
    println!("four moved rows are not the fresh prior and reserved misses.");
    println!("the pointer is point none. the map is a programmed rule.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = dir.join("maslow_v01202_pick").join("watch-211").join("watch-211-2000.safetensors");
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    let slot = model.absence("tenrec is pale")?.slot_score;
    println!("once seed 211 step 2000 parameters {}. tenrec slot {slot:.6}.", model.parameters());
    let rows = banks();
    let mut texts = Vec::new();
    let mut golds = Vec::new();
    for (_label, bank) in &rows {
        for (sentence, gold) in bank {
            texts.push(*sentence);
            golds.push(gold.clone());
        }
    }
    if texts.len() != 70 { bail!("the suite is not 70 sentences") }
    let views = model.step_on("quokka is not white", "quokka", "", "white", 0.005, &texts)?;
    let mut mean_before = 0usize;
    let mut mean_after = 0usize;
    let mut sum_before = 0usize;
    let mut sum_after = 0usize;
    let mut map_before = 0usize;
    let mut map_after = 0usize;
    let mut gained = 0usize;
    let mut broken = 0usize;
    let mut bank_at = 0usize;
    for (label, bank) in &rows {
        let mut mean_b = 0usize;
        let mut mean_a = 0usize;
        let mut map_b = 0usize;
        let mut map_a = 0usize;
        for _ in bank {
            let sentence = texts[bank_at];
            let gold = &golds[bank_at];
            let (before, after) = &views[bank_at];
            bank_at += 1;
            let before_mean = before.mean_line == *gold;
            let after_mean = after.mean_line == *gold;
            let before_map = mapped(&before.mean_line, sentence) == *gold;
            let after_map = mapped(&after.mean_line, sentence) == *gold;
            if before_mean { mean_before += 1; mean_b += 1; }
            if after_mean { mean_after += 1; mean_a += 1; }
            if before.sum_line == *gold { sum_before += 1; }
            if after.sum_line == *gold { sum_after += 1; }
            if before_map { map_before += 1; map_b += 1; }
            if after_map { map_after += 1; map_a += 1; }
            if !before_mean && after_mean { gained += 1; }
            if before_mean && !after_mean { broken += 1; }
            if before.mean_line != after.mean_line {
                println!(
                    "once {label} `{sentence}` mean {} -> {}. map {} -> {}. gold {gold}.",
                    before.mean_line, after.mean_line, mapped(&before.mean_line, sentence), mapped(&after.mean_line, sentence)
                );
            }
        }
        println!("once {label} mean {mean_b} -> {mean_a} of {}. map {map_b} -> {map_a} of {}.", bank.len(), bank.len());
    }
    println!("once mean {mean_before} -> {mean_after} of 70. sum {sum_before} -> {sum_after} of 70.");
    println!("once map {map_before} -> {map_after} of 70. that line is a programmed rule.");
    println!("once mean gained {gained}. mean broken {broken}.");
    let again = model.absence("tenrec is pale")?.slot_score;
    println!("once memory tenrec slot {again:.6}.");
    if (again - slot).abs() > 1e-5 { bail!("the step was not restored") }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the once read held. One restored step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn mapped(line: &str, sentence: &str) -> String {
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() != 4 { return line.to_string(); }
    let clipped = overlap_blank(parts[0], parts[1], parts[2], parts[3]);
    lexical(&clipped, sentence)
}
