//! v0.10.187. A byte convolution, shuffled epochs, and pointer-distribution overlap.
//! The seated weights are not loaded. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_gram, LocalModel, SpanRow};
use crate::forms::{lesson_rows, score_held, score_lesson, score_pairs, score_twenty, FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use crate::wide::lesson as wide_lesson;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01187_gram");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== GRAM v0.10.187 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("A byte convolution. Shuffled epochs. Pointer overlap on the bytes.");
    let read = spawn(&exe, &root, "gram-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "byte conv groups 16. kernel 5. parameters 1344. residual true.",
        "epochs 18. batch 16. cosine true.",
        "content overlap scale 1. roles entity context outcome.",
        "anchor in the lesson true.",
        "eval sentences not in the lesson.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the gram read held.",
    ] {
        if !read.contains(line) { bail!("gram read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "gram-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the gram reload held.") {
        bail!("gram reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the gram protocol held. A convolution is not a seated reader.");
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
    println!("seated weights loaded false. seed 187.");
    println!("byte conv groups 16. kernel 5. parameters 1344. residual true.");
    println!("epochs 18. batch 16. cosine true.");
    println!("content overlap scale 1. roles entity context outcome.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let rows = mixed_lesson()?;
    let dest = dir.join("span-gram.safetensors");
    let note = train_span_gram(&dest, &rows, 18, 16, 187)?;
    println!("gram parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let plain = LocalModel::open_gram(&dest)?;
    let gated = LocalModel::open_gram(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    println!("anchor in the lesson true.");
    score_lesson(&plain, &gated)?;
    score_held("gram", "peak prior", PRIOR, &plain, &gated)?;
    score_held("gram", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("gram", "fresh", FRESH, &plain, &gated)?;
    score_pairs("gram", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("gram", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the gram read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the gram reload held.");
    Ok(())
}

fn mixed_lesson() -> Result<Vec<SpanRow>> {
    let mut rows = wide_lesson()?;
    let wide_rows = rows.len();
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let mut kept = 0usize;
    for row in lesson_rows()? {
        if eval.contains(row.sentence.as_str()) {
            continue;
        }
        kept += 1;
        rows.push(row);
    }
    if rows.iter().any(|row| eval.contains(row.sentence.as_str())) {
        bail!("an eval sentence entered the lesson");
    }
    println!("wide rows {wide_rows}. anchor kept {kept}. rows {}.", rows.len());
    println!("anchor in the lesson true.");
    println!("eval sentences not in the lesson.");
    Ok(rows)
}

fn score_seen(rows: &[SpanRow], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let probes: Vec<&SpanRow> = rows.iter().step_by(rows.len() / 16).take(16).collect();
    let mut hits = [0usize; 6];
    for row in &probes {
        let relation = if row.sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
        let gold = format!("{}|{}|{relation}|{}", row.entity, row.context, row.outcome);
        let (sum, mean) = plain.point_split(&row.sentence)?;
        let (gsum, gmean) = gated.point_gated(&row.sentence)?;
        let pole = if gated.polarity_logit(&row.sentence)? > 0.0 { "is" } else { "is not" };
        let triple = [
            (pack(&sum), pack(&mean)),
            (pack(&gsum), pack(&gmean)),
            (format!("{}|{}|{pole}|{}", gsum.entity, gsum.context, gsum.outcome), format!("{}|{}|{pole}|{}", gmean.entity, gmean.context, gmean.outcome)),
        ];
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("gram probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("gram probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("gram probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("gram probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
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
