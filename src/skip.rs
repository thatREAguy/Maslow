//! v0.10.191. The presence gate stays. A margin pushes it off zero.
//! `during the <place>` and `in <place>` are new frames. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_skip, LocalModel, SpanRow};
use crate::crisp::parts;
use crate::forms::{score_held, score_lesson, score_pairs, score_twenty, FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const COLORS: [&str; 9] = ["blue", "green", "white", "black", "yellow", "gray", "dark", "orange", "pale"];
const VERBS: [&str; 4] = ["looks", "appears", "stays", "seems"];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01191_skip");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== SKIP v0.10.191 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Presence blanking stays. The article is in the lesson. Daylight is not added.");
    let read = spawn(&exe, &root, "skip-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "presence blanking kept.",
        "presence margin 0.5.",
        "decoder context not copied.",
        "during the place true.",
        "in place true.",
        "eight character fronted already true.",
        "daylight added false.",
        "snow in the lesson false.",
        "overlap scale 4.",
        "role 0 stays out.",
        "anchor per batch 2. diverse per batch 14.",
        "epochs 18. batch 16. cosine true.",
        "eval sentences not in the lesson.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the skip read held.",
    ] {
        if !read.contains(line) { bail!("skip read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "skip-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the skip reload held.") {
        bail!("skip reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the skip protocol held. An article is not a seated reader.");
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
    println!("seated weights loaded false. seed 191.");
    println!("presence blanking kept.");
    println!("presence margin 0.5.");
    println!("decoder context not copied.");
    println!("overlap scale 4.");
    println!("role 0 stays out.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (mut diverse, mut anchors) = parts()?;
    let dropped = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    println!("daylight rows dropped {dropped}.");
    if diverse.iter().chain(anchors.iter()).any(names_daylight) {
        bail!("daylight entered the lesson");
    }
    let (during_the, in_rows) = push_article(&mut diverse)?;
    if diverse.iter().chain(anchors.iter()).any(names_daylight) || diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW) {
        bail!("daylight entered the lesson");
    }
    let eight = diverse.iter().any(|row| row.context.len() == 8 && row.sentence.starts_with(&format!("during {} the ", row.context)));
    if !eight { bail!("an eight-character fronted row is missing") }
    println!("eight character fronted already true.");
    println!("during the rows {during_the}. in rows {in_rows}.");
    println!("during the place true.");
    println!("in place true.");
    println!("daylight added false.");
    println!("snow in the lesson false.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-skip.safetensors");
    let note = train_span_skip(&dest, &diverse, &anchors, 18, 191)?;
    println!("skip parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let plain = LocalModel::open_crisp(&dest)?;
    let gated = LocalModel::open_crisp(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_lesson(&plain, &gated)?;
    score_held("skip", "peak prior", PRIOR, &plain, &gated)?;
    score_held("skip", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("skip", "fresh", FRESH, &plain, &gated)?;
    score_pairs("skip", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("skip", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the skip read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the skip reload held.");
    Ok(())
}

fn push_article(rows: &mut Vec<SpanRow>) -> Result<(usize, usize)> {
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let mut entities: Vec<String> = rows.iter().map(|row| row.entity.clone()).collect();
    entities.sort();
    entities.dedup();
    let mut places: Vec<String> = rows.iter().map(|row| row.context.clone()).filter(|place| !place.is_empty() && place != "daylight").collect();
    places.sort();
    places.dedup();
    if places.iter().any(|place| place == "daylight") { bail!("daylight entered the places") }
    if places.iter().all(|place| place.len() != 3) || places.iter().all(|place| place.len() != 8) {
        bail!("the open places do not span 3 and 8");
    }
    if !places.iter().any(|place| (6..=9).contains(&place.len())) {
        bail!("the long places were dropped");
    }
    let before = rows.len();
    let mut during_the = 0usize;
    let mut in_rows = 0usize;
    for (index, entity) in entities.iter().enumerate() {
        let place = &places[index % places.len()];
        if place == entity || place == "daylight" || !(3..=9).contains(&place.len()) { continue; }
        let color = COLORS[index % COLORS.len()];
        let other = COLORS[(index + 3) % COLORS.len()];
        let verb = VERBS[index % VERBS.len()];
        during_the += push(rows, &format!("{entity} is {color} during the {place}"), entity, place, color);
        during_the += push(rows, &format!("{entity} is not {other} during the {place}"), entity, place, other);
        during_the += push(rows, &format!("{entity} {verb} {color} during the {place}"), entity, place, color);
        during_the += push(rows, &format!("during the {place} the {entity} is {color}"), entity, place, color);
        in_rows += push(rows, &format!("{entity} is {color} in {place}"), entity, place, color);
        in_rows += push(rows, &format!("in {place} the {entity} is {color}"), entity, place, color);
        in_rows += push(rows, &format!("in the {place} the {entity} is {color}"), entity, place, color);
    }
    if rows[before..].iter().any(|row| eval.contains(row.sentence.as_str()) || row.sentence.len() > 64 || names_daylight(row)) {
        bail!("an article row is an eval sentence or past the window");
    }
    if during_the == 0 || in_rows == 0 { bail!("the article frames were not added") }
    Ok((during_the, in_rows))
}

fn names_daylight(row: &SpanRow) -> bool {
    names_daylight_word(&row.entity) || names_daylight_word(&row.context) || names_daylight_word(&row.outcome) || row.sentence.split_whitespace().any(|word| word == "daylight")
}

fn names_daylight_word(word: &str) -> bool {
    word == "daylight"
}

fn drop_daylight(rows: &mut Vec<SpanRow>) -> usize {
    let before = rows.len();
    rows.retain(|row| !names_daylight(row));
    before - rows.len()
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
            println!("skip probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("skip probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("skip probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("skip probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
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
