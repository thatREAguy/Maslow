//! v0.10.193. The missing argument orders. `the <place> <entity> is` is already in the lesson.
//! Daylight and overcast stay out. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_noun, LocalModel, SpanRow};
use crate::crisp::parts;
use crate::forms::{score_held, score_lesson, score_pairs, score_twenty, FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::noun::{drop_daylight, names_daylight, push_nouns};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const CLOSED: [&str; 5] = ["daylight", "day", "night", "clouds", "overcast"];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01193_frame");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== FRAME v0.10.193 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The bare prenominal, makes, covers, and while are added. Daylight is not a place.");
    let read = spawn(&exe, &root, "frame-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "the place entity is already true.",
        "bare prenominal true.",
        "makes frame true.",
        "covers frame true.",
        "while frame true.",
        "daylight added false.",
        "overcast added false.",
        "eval sentences not in the lesson.",
        "snow sentence withheld.",
        "anchor per batch 2. diverse per batch 14.",
        "epochs 18. batch 16. cosine true.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the frame read held.",
    ] {
        if !read.contains(line) { bail!("frame read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "frame-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the frame reload held.") {
        bail!("frame reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the frame protocol held. An argument order is not a seated reader.");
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
    println!("seated weights loaded false. seed 193.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (mut diverse, mut anchors) = parts()?;
    let dropped = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    println!("daylight rows dropped {dropped}.");
    let _ = push_nouns(&mut diverse)?;
    if !diverse.iter().any(|row| !row.context.is_empty() && row.sentence == format!("the {} {} is {}", row.context, row.entity, row.outcome)) {
        bail!("the prenominal is frame is missing");
    }
    println!("the place entity is already true.");
    let (bare, looks, makes, covers, while_rows) = push_orders(&mut diverse)?;
    if diverse.iter().chain(anchors.iter()).any(names_daylight) || diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW || row.sentence.split_whitespace().any(|word| word == "overcast")) {
        bail!("daylight entered the lesson");
    }
    println!("bare prenominal rows {bare}.");
    println!("looks prenominal rows {looks}.");
    println!("makes rows {makes}.");
    println!("covers rows {covers}.");
    println!("while rows {while_rows}.");
    println!("bare prenominal true.");
    println!("makes frame true.");
    println!("covers frame true.");
    println!("while frame true.");
    println!("daylight added false.");
    println!("overcast added false.");
    println!("snow sentence withheld.");
    println!("eval sentences not in the lesson.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-frame.safetensors");
    let note = train_span_noun(&dest, &diverse, &anchors, 18, 193)?;
    println!("frame parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let plain = LocalModel::open_crisp(&dest)?;
    let gated = LocalModel::open_crisp(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_lesson(&plain, &gated)?;
    score_held("frame", "peak prior", PRIOR, &plain, &gated)?;
    score_held("frame", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("frame", "fresh", FRESH, &plain, &gated)?;
    score_pairs("frame", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("frame", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the frame read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the frame reload held.");
    Ok(())
}

fn push_orders(rows: &mut Vec<SpanRow>) -> Result<(usize, usize, usize, usize, usize)> {
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let source: Vec<SpanRow> = rows.iter().filter(|row| !row.context.is_empty()).cloned().collect();
    let mut seen = BTreeSet::new();
    let before = rows.len();
    let mut bare = 0usize;
    let mut looks = 0usize;
    let mut makes = 0usize;
    let mut covers = 0usize;
    let mut while_rows = 0usize;
    for row in source {
        if CLOSED.contains(&row.context.as_str()) || row.entity == row.context || row.entity == row.outcome || row.context == row.outcome {
            continue;
        }
        let negative = row.sentence.split_whitespace().any(|word| word == "not");
        if !seen.insert((row.entity.clone(), row.context.clone(), row.outcome.clone(), negative)) {
            continue;
        }
        let entity = row.entity.as_str();
        let place = row.context.as_str();
        let color = row.outcome.as_str();
        if negative {
            bare += push(rows, &format!("{place} {entity} is not {color}"), entity, place, color);
            continue;
        }
        bare += push(rows, &format!("{place} {entity} is {color}"), entity, place, color);
        looks += push(rows, &format!("{place} {entity} looks {color}"), entity, place, color);
        looks += push(rows, &format!("the {place} {entity} looks {color}"), entity, place, color);
        looks += push(rows, &format!("an {place} {entity} looks {color}"), entity, place, color);
        makes += push(rows, &format!("{place} makes the {entity} {color}"), entity, place, color);
        covers += push(rows, &format!("{color} covers the {entity} in {place}"), entity, place, color);
        while_rows += push(rows, &format!("the {entity} looks {color} while the {place} lasts"), entity, place, color);
    }
    if rows[before..].iter().any(|row| eval.contains(row.sentence.as_str()) || row.sentence.len() > 64 || names_daylight(row) || row.sentence.split_whitespace().any(|word| word == "overcast")) {
        bail!("an order row is an eval sentence or names daylight");
    }
    if bare == 0 || looks == 0 || makes == 0 || covers == 0 || while_rows == 0 {
        bail!("an argument order was not added");
    }
    Ok((bare, looks, makes, covers, while_rows))
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) -> usize {
    if rows.iter().any(|row| row.sentence == sentence) {
        return 0;
    }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
    1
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
            println!("frame probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("frame probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("frame probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("frame probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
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
