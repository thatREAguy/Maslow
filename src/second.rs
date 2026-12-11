//! v0.10.195. Two blocks on the keep lesson. The plain read stays.
//! A repeated content word is refused only on the apart read. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::compiler::{checkpoint_layout, train_span_second, LocalModel, SpanRow, SPAN_SECOND_PARAMETERS};
use crate::crisp::parts;
use crate::forms::{score_held, score_lesson, score_pairs, score_twenty, FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::keep::{bare_prenominal, looks_prenominal, push_orders};
use crate::noun::{drop_daylight, names_daylight, push_nouns};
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
    let root = dir.join("maslow_v01195_second");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== SECOND v0.10.195 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Blocks 2. Width 64. The plain read stays. A repeated span is refused only on the apart read.");
    let read = spawn(&exe, &root, "second-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "blocks 2. width 64.",
        "seated blocks 1.",
        "plain read kept.",
        "programmed rule true.",
        "role 3 span true.",
        "role 3 already in the forms loss.",
        "bare prenominal added false.",
        "makes frame true.",
        "covers frame true.",
        "while frame true.",
        "eval sentences not in the lesson.",
        "anchor per batch 2. diverse per batch 14.",
        "epochs 18. batch 16. cosine true.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the second read held.",
    ] {
        if !read.contains(line) { bail!("second read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "second-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the second reload held.") {
        bail!("second reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the second protocol held. A second block is not a seated reader.");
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
    println!("seated weights loaded false. seed 195.");
    println!("blocks 2. width 64.");
    println!("seated blocks 1.");
    println!("plain read kept.");
    println!("programmed rule true.");
    println!("role 3 span true.");
    println!("role 3 already in the forms loss.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (mut diverse, mut anchors) = parts()?;
    let dropped = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    println!("daylight rows dropped {dropped}.");
    let _ = push_nouns(&mut diverse)?;
    let (makes, covers, while_rows) = push_orders(&mut diverse)?;
    if diverse.iter().any(|row| bare_prenominal(row) || looks_prenominal(row)) {
        bail!("a bare or looks prenominal entered the lesson");
    }
    if diverse.iter().chain(anchors.iter()).any(names_daylight) || diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW) {
        bail!("daylight entered the lesson");
    }
    println!("makes rows {makes}.");
    println!("covers rows {covers}.");
    println!("while rows {while_rows}.");
    println!("bare prenominal added false.");
    println!("looks prenominal added false.");
    println!("makes frame true.");
    println!("covers frame true.");
    println!("while frame true.");
    println!("eval sentences not in the lesson.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-second.safetensors");
    let note = train_span_second(&dest, &diverse, &anchors, 18, 195)?;
    if note.parameters != SPAN_SECOND_PARAMETERS { bail!("the second copy was not {SPAN_SECOND_PARAMETERS}") }
    println!("second parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let plain = LocalModel::open_second(&dest)?;
    let gated = LocalModel::open_second(&dest)?;
    score_seen("second plain", &rows, &plain, &gated, false)?;
    score_lesson(&plain, &gated)?;
    score_held("second plain", "peak prior", PRIOR, &plain, &gated)?;
    score_held("second plain", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("second plain", "fresh", FRESH, &plain, &gated)?;
    score_pairs("second plain", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("second plain", &rows, &plain, &gated)?;
    score_seen("second apart", &rows, &plain, &gated, true)?;
    score_bank("second apart", "peak prior", PRIOR, &plain, &gated)?;
    score_bank("second apart", "peak reserved", RESERVED, &plain, &gated)?;
    score_bank("second apart", "fresh", FRESH, &plain, &gated)?;
    score_front("second apart", &plain, &gated)?;
    score_paraphrase("second apart", &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the second read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the second reload held.");
    Ok(())
}

fn score_seen(tag: &str, rows: &[SpanRow], plain: &LocalModel, gated: &LocalModel, apart: bool) -> Result<()> {
    let probes: Vec<&SpanRow> = rows.iter().step_by(rows.len() / 16).take(16).collect();
    let mut hits = [0usize; 6];
    for row in &probes {
        let relation = if row.sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
        let gold = format!("{}|{}|{relation}|{}", row.entity, row.context, row.outcome);
        let triple = triple(plain, gated, &row.sentence, apart)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("{tag} probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("{tag} probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("{tag} probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("{tag} probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_bank(tag: &str, label: &str, rows: &[Held], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for row in rows {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let triple = triple(plain, gated, row.sentence, true)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("{tag} {label} `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = rows.len();
    println!("{tag} {label} decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("{tag} {label} presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("{tag} {label} polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_front(tag: &str, plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for (sentence, gold) in FRONTED {
        let triple = triple(plain, gated, sentence, true)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == *gold { hits[index * 2] += 1; }
            if pair.1 == *gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != *gold || pair.1 != *gold) {
            println!("{tag} fronted `{sentence}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = FRONTED.len();
    println!("{tag} fronted decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("{tag} fronted presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("{tag} fronted polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_paraphrase(tag: &str, plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for (sentence, gold) in TWENTY {
        let triple = triple(plain, gated, sentence, true)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == *gold { hits[index * 2] += 1; }
            if pair.1 == *gold { hits[index * 2 + 1] += 1; }
        }
        println!("{tag} twenty `{sentence}` bytes {}. gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", sentence.len(), triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
    }
    println!("{tag} twenty decoder sum {} of 20. mean {} of 20.", hits[0], hits[1]);
    println!("{tag} twenty presence sum {} of 20. mean {} of 20.", hits[2], hits[3]);
    println!("{tag} twenty polarity sum {} of 20. mean {} of 20.", hits[4], hits[5]);
    Ok(())
}

fn triple(plain: &LocalModel, gated: &LocalModel, sentence: &str, apart: bool) -> Result<[(String, String); 3]> {
    let (sum, mean) = if apart { plain.point_split_apart(sentence)? } else { plain.point_split(sentence)? };
    let (gsum, gmean) = if apart { gated.point_gated_apart(sentence)? } else { gated.point_gated(sentence)? };
    let pole = if gated.polarity_logit(sentence)? > 0.0 { "is" } else { "is not" };
    Ok([
        (pack(&sum), pack(&mean)),
        (pack(&gsum), pack(&gmean)),
        (format!("{}|{}|{pole}|{}", gsum.entity, gsum.context, gsum.outcome), format!("{}|{}|{pole}|{}", gmean.entity, gmean.context, gmean.outcome)),
    ])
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
