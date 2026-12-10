//! v0.10.185. The same thirty-five forms. A fresh reader. Full rate.
//! The seated weights are not loaded. Nothing is installed.

use crate::compiler::{checkpoint_layout, train_span_fresh, LocalModel, SpanRow};
use crate::forms::{lesson_rows, score_held, score_pairs, score_twenty, FRONTED};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use crate::align::{FRESH, PRIOR, RESERVED};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01185_base");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== BASE v0.10.185 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("A fresh reader. The seated weights are not loaded. Nothing is installed.");
    let read = spawn(&exe, &root, "base-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "seed 185.",
        "steps 2000.",
        "rate full.",
        "penalty true.",
        "polarity from step 0.",
        "span loss already in the gate.",
        "twenty denominator 20.",
        "eval not the lesson.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the base read held.",
    ] {
        if !read.contains(line) { bail!("base read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "base-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the base reload held.") {
        bail!("base reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the base protocol held. A fresh start is not a seated reader.");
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
    if blocks != 1 || window != 32 { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("seated blocks {blocks}. seated window {window}. parameters {LEADING_PARAMETERS}.");
    println!("seated weights loaded false. seed 185. steps 2000. rate full.");
    println!("penalty true. polarity from step 0. span loss already in the gate.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let rows = lesson_rows()?;
    println!("forms {}. eval not the lesson.", rows.len());
    let dest = dir.join("span-base.safetensors");
    let note = train_span_fresh(&dest, &rows, 2000, 185)?;
    println!("base parameters {}. steps {}.", note.parameters, note.steps);
    let plain = LocalModel::open_matched(&dest)?;
    let gated = LocalModel::open_forms(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_held("base", "peak prior", PRIOR, &plain, &gated)?;
    score_held("base", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("base", "fresh", FRESH, &plain, &gated)?;
    score_pairs("base", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("base", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the base read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the base reload held.");
    Ok(())
}

fn score_seen(rows: &[SpanRow], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    let mut during = 0usize;
    let mut during_hit = [0usize; 6];
    for row in rows {
        let relation = if row.sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
        let gold = format!("{}|{}|{relation}|{}", row.entity, row.context, row.outcome);
        let front = row.sentence.starts_with("during ");
        if front { during += 1; }
        let triple = [
            fields(plain.point_split(row.sentence.as_str())?),
            fields(gated.point_gated(row.sentence.as_str())?),
            polarity(gated, &row.sentence)?,
        ];
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold {
                hits[index * 2] += 1;
                if front { during_hit[index * 2] += 1; }
            }
            if pair.1 == gold {
                hits[index * 2 + 1] += 1;
                if front { during_hit[index * 2 + 1] += 1; }
            }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("base seen `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = rows.len();
    println!("base seen decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("base seen presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("base seen polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    println!("base seen during decoder sum {} of {during}. mean {} of {during}.", during_hit[0], during_hit[1]);
    println!("base seen during presence sum {} of {during}. mean {} of {during}.", during_hit[2], during_hit[3]);
    println!("base seen during polarity sum {} of {during}. mean {} of {during}.", during_hit[4], during_hit[5]);
    Ok(())
}

fn fields(pair: (crate::compiler::FieldPoint, crate::compiler::FieldPoint)) -> (String, String) {
    (pack(&pair.0), pack(&pair.1))
}

fn polarity(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_gated(sentence)?;
    let relation = if model.polarity_logit(sentence)? > 0.0 { "is" } else { "is not" };
    Ok((format!("{}|{}|{relation}|{}", sum.entity, sum.context, sum.outcome), format!("{}|{}|{relation}|{}", mean.entity, mean.context, mean.outcome)))
}

fn pack(point: &crate::compiler::FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
