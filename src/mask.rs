//! v0.10.174. Three side readings. None replaces the seated decoder.
//! A class tag is not a reader. An operation mask is a rule. A split is not a wider window.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const WITHHELD: &str = "during daylight the sky is blue";
const OVER: &[&str] = &[
    "the sky looks blue while the day lasts",
    "green covers the grass in daylight",
    "the sun looks yellow during the day",
    "gray is the color of an overcast sky",
    "snow is not green during daylight",
    "white is how snow looks by daylight",
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01174_mask");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== MASK v0.10.174 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Side readings only. The byte reader is not replaced. Scale is not this command.");
    let read = spawn(&exe, &root, "mask-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "parameters 70235.",
        "class channel not a reader.",
        "bytes unchanged true.",
        "rule added true.",
        "seated decoder unchanged true.",
        "window unchanged true.",
        "serve not this command.",
        "second opened false.",
        "installed false.",
        "paraphrase benchmark closed false.",
        "PASS: the mask read held.",
    ] {
        if !read.contains(line) { bail!("mask read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "mask-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the mask reload held.") {
        bail!("mask reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the mask protocol held. A side rule is not a new reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_bytes = std::fs::read(&seated_path)?;
    let locked_bytes = std::fs::read(&locked_path)?;
    if sha256_hex(&seated_bytes) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_bytes) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    let (blocks, window) = checkpoint_layout(&seated_path)?;
    if blocks != 1 || window != WINDOW { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("class channel not a reader. bytes unchanged true.");
    println!("rule added true. seated decoder unchanged true.");
    println!("window unchanged true. serve not this command. second opened false.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let model = LocalModel::open_matched(&seated_path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    for sentence in [WITHHELD, "chert is gray", OVER[0]] {
        println!("class `{sentence}` {}.", tags(sentence));
    }
    let (neural_sum, neural_mean, masked_sum, masked_mean, changed) = score_eight(&model)?;
    println!("eight neural sum {neural_sum} of 8. mean {neural_mean} of 8.");
    println!("eight masked sum {masked_sum} of 8. mean {masked_mean} of 8.");
    println!("mask changed eight {changed}.");
    let (withheld_sum, withheld_mean, withheld_masked_sum, withheld_masked_mean, withheld_changed) = one(&model, WITHHELD)?;
    println!("withheld neural sum {withheld_sum}. mean {withheld_mean}.");
    println!("withheld masked sum {withheld_masked_sum}. mean {withheld_masked_mean}.");
    println!("mask changed withheld {}.", withheld_changed);
    let mut split_found = 0usize;
    let mut still_refused = 0usize;
    for sentence in OVER {
        if sentence.len() <= WINDOW { bail!("an over-window sentence fits") }
        let pieces = split_clause(sentence);
        if pieces.len() == 1 {
            still_refused += 1;
            println!("over `{sentence}` split false. refused true.");
            continue;
        }
        split_found += 1;
        println!("over `{sentence}` split true. pieces {}.", pieces.len());
        for piece in pieces {
            if piece.len() > WINDOW {
                still_refused += 1;
                println!("piece `{piece}` refused true.");
            } else {
                let (sum, mean) = fields_of(&model, &piece)?;
                println!("piece `{piece}` sum {sum}. mean {mean}. stitched false.");
            }
        }
    }
    drop(model);
    println!("over sentences {}. split found {split_found}. unsplit refused {still_refused}.", OVER.len());
    println!("installed false. paraphrase benchmark closed false. new result false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the mask read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the mask reload held.");
    Ok(())
}

fn score_eight(model: &LocalModel) -> Result<(usize, usize, usize, usize, usize)> {
    let mut neural_sum = 0usize;
    let mut neural_mean = 0usize;
    let mut masked_sum = 0usize;
    let mut masked_mean = 0usize;
    let mut changed = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (sum, mean, masked_s, masked_m, moved) = one(model, row.sentence)?;
        if same_fields(&sum, &gold) { neural_sum += 1; }
        if same_fields(&mean, &gold) { neural_mean += 1; }
        if same_fields(&masked_s, &gold) { masked_sum += 1; }
        if same_fields(&masked_m, &gold) { masked_mean += 1; }
        if moved { changed += 1; }
        if !same_fields(&sum, &gold) || !same_fields(&mean, &gold) {
            println!("eight `{row}` neural sum {sum} mean {mean}. masked sum {masked_s} mean {masked_m}.", row = row.sentence);
        }
    }
    Ok((neural_sum, neural_mean, masked_sum, masked_mean, changed))
}

fn one(model: &LocalModel, sentence: &str) -> Result<(String, String, String, String, bool)> {
    let (sum_point, mean_point, rows) = model.point_rows(sentence)?;
    let operation = rows.first().ok_or_else(|| anyhow::anyhow!("the operation row was missing"))?;
    let sum = pack(&sum_point);
    let mean = pack(&mean_point);
    let masked_sum = masked(&sum_point, operation, false);
    let masked_mean = masked(&mean_point, operation, true);
    let moved = masked_sum != sum || masked_mean != mean;
    Ok((sum, mean, masked_sum, masked_mean, moved))
}

fn masked(point: &crate::compiler::FieldPoint, operation: &[crate::compiler::OperationMass], average: bool) -> String {
    let closed = if point.operation == "is" || point.operation == "not" {
        point.operation.clone()
    } else {
        best_closed(operation, average)
    };
    let relation = if closed == "not" { "is not" } else if closed == "is" { "is" } else { "" };
    format!("{}|{}|{}|{}", point.entity, point.context, relation, point.outcome)
}

fn best_closed(operation: &[crate::compiler::OperationMass], average: bool) -> String {
    let mut best = String::new();
    let mut score = f32::NEG_INFINITY;
    for mass in operation {
        if mass.word != "is" && mass.word != "not" { continue; }
        let value = if average { mass.mean } else { mass.sum };
        if value > score {
            score = value;
            best = mass.word.clone();
        }
    }
    best
}

fn pack(point: &crate::compiler::FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn fields_of(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    Ok((pack(&sum), pack(&mean)))
}

fn tags(sentence: &str) -> String {
    sentence.split_whitespace().map(|word| format!("{word}:{}", tag(word))).collect::<Vec<_>>().join(" ")
}

fn tag(word: &str) -> &'static str {
    match word {
        "is" => "copula",
        "not" => "negation",
        "at" | "during" | "in" | "by" | "of" | "while" => "preposition",
        "the" | "a" | "an" => "determiner",
        "blue" | "green" | "white" | "black" | "yellow" | "gray" | "dark" | "pale" | "orange" => "color",
        _ => "other",
    }
}

fn split_clause(sentence: &str) -> Vec<String> {
    let mut parts = vec![sentence.to_string()];
    for mark in [" while ", " and ", " though ", ", "] {
        let mut next = Vec::new();
        for part in parts {
            if part.contains(mark) {
                next.extend(part.split(mark).map(|piece| piece.trim().to_string()).filter(|piece| !piece.is_empty()));
            } else {
                next.push(part);
            }
        }
        parts = next;
    }
    parts
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
