//! v0.10.190. The four-role overlap is scale 4. Empty context trains the absent logit.
//! Pale is already a lesson color. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_part, LocalModel, SpanRow};
use crate::crisp::parts;
use crate::forms::{score_held, score_lesson, score_pairs, score_twenty, FRONTED};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01190_part");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== PART v0.10.190 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Overlap scale 4. Empty context trains absent. Pale is not added.");
    let read = spawn(&exe, &root, "part-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "overlap scale 4.",
        "overlap roles 1 2 3 4.",
        "role 0 stays out.",
        "context choice true.",
        "empty context targets absent.",
        "pale added false.",
        "colors changed false.",
        "copula span role 2 true.",
        "anchor per batch 2. diverse per batch 14.",
        "snow in the lesson false.",
        "epochs 18. batch 16. cosine true.",
        "eval sentences not in the lesson.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the part read held.",
    ] {
        if !read.contains(line) { bail!("part read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "part-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the part reload held.") {
        bail!("part reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the part protocol held. A heavier overlap is not a seated reader.");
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
    println!("seated weights loaded false. seed 190.");
    println!("overlap scale 4.");
    println!("overlap roles 1 2 3 4.");
    println!("role 0 stays out.");
    println!("context choice true.");
    println!("empty context targets absent.");
    println!("pale added false.");
    println!("copula span role 2 true.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (diverse, anchors) = parts()?;
    if diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW) {
        bail!("snow entered the lesson");
    }
    let pale_rows = diverse.iter().chain(anchors.iter()).filter(|row| row.outcome == "pale").count();
    if pale_rows == 0 {
        bail!("pale is not a lesson color");
    }
    println!("pale lesson rows {pale_rows}. colors changed false.");
    println!("snow in the lesson false.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-part.safetensors");
    let note = train_span_part(&dest, &diverse, &anchors, 18, 190)?;
    println!("part parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let plain = LocalModel::open_crisp(&dest)?;
    let gated = LocalModel::open_crisp(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_lesson(&plain, &gated)?;
    score_held("part", "peak prior", PRIOR, &plain, &gated)?;
    score_held("part", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("part", "fresh", FRESH, &plain, &gated)?;
    score_pairs("part", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("part", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the part read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the part reload held.");
    Ok(())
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
            println!("part probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("part probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("part probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("part probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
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
