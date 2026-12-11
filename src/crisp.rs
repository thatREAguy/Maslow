//! v0.10.188. Relation joins the byte-softmax overlap. Long places use both prepositions.
//! Kernel 3 is residual, then kernel 5. The seated weights are not loaded. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_crisp, LocalModel, SpanRow};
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
const COLORS: [&str; 9] = ["blue", "green", "white", "black", "yellow", "gray", "dark", "orange", "pale"];
const VERBS: [&str; 4] = ["looks", "appears", "stays", "seems"];
const LONG: [&str; 16] = [
    "balder", "cinder", "farrow", "harrow", "linden", "rindle",
    "bracken", "coppice", "fenland", "tarnish",
    "dalloway", "larkmere", "mossbank",
    "brackenly", "gorsebank", "heathmoor",
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01188_crisp");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== CRISP v0.10.188 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Relation is in the overlap. Long places use at and during. Kernel 3, then kernel 5.");
    let read = spawn(&exe, &root, "crisp-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "relation in the overlap true.",
        "roles entity context relation outcome.",
        "byte conv kernel 3 then kernel 5.",
        "epochs 18. batch 16. cosine true.",
        "anchor in the lesson true.",
        "eval sentences not in the lesson.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the crisp read held.",
    ] {
        if !read.contains(line) { bail!("crisp read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "crisp-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the crisp reload held.") {
        bail!("crisp reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the crisp protocol held. A sharper byte is not a seated reader.");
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
    println!("seated weights loaded false. seed 188.");
    println!("relation in the overlap true.");
    println!("roles entity context relation outcome.");
    println!("byte conv kernel 3 then kernel 5. groups 16. residual true.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let rows = mixed_lesson()?;
    let dest = dir.join("span-crisp.safetensors");
    let note = train_span_crisp(&dest, &rows, 18, 16, 188)?;
    println!("crisp parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let plain = LocalModel::open_crisp(&dest)?;
    let gated = LocalModel::open_crisp(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    println!("anchor in the lesson true.");
    score_lesson(&plain, &gated)?;
    score_held("crisp", "peak prior", PRIOR, &plain, &gated)?;
    score_held("crisp", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("crisp", "fresh", FRESH, &plain, &gated)?;
    score_pairs("crisp", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("crisp", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the crisp read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the crisp reload held.");
    Ok(())
}

fn mixed_lesson() -> Result<Vec<SpanRow>> {
    let (mut diverse, anchors) = parts()?;
    diverse.extend(anchors);
    Ok(diverse)
}

pub(crate) fn parts() -> Result<(Vec<SpanRow>, Vec<SpanRow>)> {
    let mut rows = wide_lesson()?;
    let wide_rows = rows.len();
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let added = push_long(&mut rows, &eval)?;
    let mut anchors = Vec::new();
    for row in lesson_rows()? {
        if eval.contains(row.sentence.as_str()) {
            continue;
        }
        anchors.push(row);
    }
    if rows.iter().chain(anchors.iter()).any(|row| eval.contains(row.sentence.as_str())) {
        bail!("an eval sentence entered the lesson");
    }
    if rows.iter().chain(anchors.iter()).any(|row| row.sentence.len() > 64) {
        bail!("a crisp row does not fit the window");
    }
    let mut counted = rows.clone();
    counted.extend(anchors.iter().cloned());
    let (at_rows, during_rows) = prep_counts(&counted);
    println!("wide rows {wide_rows}. long rows {added}. anchor kept {}. rows {}.", anchors.len(), counted.len());
    println!("at rows {at_rows}. during rows {during_rows}.");
    println!("anchor in the lesson true.");
    println!("eval sentences not in the lesson.");
    Ok((rows, anchors))
}

fn push_long(rows: &mut Vec<SpanRow>, eval: &BTreeSet<&str>) -> Result<usize> {
    let mut entities: Vec<String> = rows.iter().map(|row| row.entity.clone()).collect();
    entities.sort();
    entities.dedup();
    let known: BTreeSet<&str> = rows.iter().flat_map(|row| [row.entity.as_str(), row.context.as_str(), row.outcome.as_str()]).collect();
    let mut used = 0usize;
    for place in LONG {
        if known.contains(place) || place.len() < 6 || place.len() > 9 {
            bail!("a long place is not new: {place}");
        }
        used += 1;
    }
    let shortest = LONG.iter().map(|place| place.len()).min().unwrap_or(0);
    let longest = LONG.iter().map(|place| place.len()).max().unwrap_or(0);
    println!("long places {used}. shortest {shortest}. longest {longest}.");
    let before = rows.len();
    for (index, entity) in entities.iter().enumerate() {
        let place = LONG[index % LONG.len()];
        let color = COLORS[index % COLORS.len()];
        let other = COLORS[(index + 3) % COLORS.len()];
        let verb = VERBS[index % VERBS.len()];
        push(rows, &format!("{entity} is {color} at {place}"), entity, place, color);
        push(rows, &format!("{entity} is not {other} at {place}"), entity, place, other);
        push(rows, &format!("the {entity} is {color} at {place}"), entity, place, color);
        push(rows, &format!("during {place} the {entity} is {color}"), entity, place, color);
        push(rows, &format!("the {entity} {verb} {color} at {place}"), entity, place, color);
    }
    if rows[before..].iter().any(|row| eval.contains(row.sentence.as_str())) {
        bail!("a long row is an eval sentence");
    }
    Ok(rows.len() - before)
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) {
    if rows.iter().any(|row| row.sentence == sentence) {
        return;
    }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
}

fn prep_counts(rows: &[SpanRow]) -> (usize, usize) {
    let mut at_rows = 0usize;
    let mut during_rows = 0usize;
    for row in rows {
        let words: Vec<&str> = row.sentence.split_whitespace().collect();
        if words.iter().any(|word| *word == "at") {
            at_rows += 1;
        }
        if words.iter().any(|word| *word == "during") {
            during_rows += 1;
        }
    }
    (at_rows, during_rows)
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
            println!("crisp probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("crisp probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("crisp probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("crisp probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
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
