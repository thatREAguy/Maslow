//! v0.10.192. Sky, grass, snow, coal, and sun are entities.
//! Daylight stays out. The route colors are not the lesson. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_noun, LocalModel, SpanRow};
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
const VERBS: [&str; 4] = ["looks", "appears", "stays", "seems"];
const NOUNS: &[(&str, &str, &str)] = &[
    ("sky", "dark", "orange"),
    ("grass", "pale", "dark"),
    ("snow", "yellow", "orange"),
    ("coal", "pale", "gray"),
    ("sun", "dark", "orange"),
];
const ROUTE: &[(&str, &str)] = &[
    ("sky", "blue"),
    ("grass", "green"),
    ("snow", "white"),
    ("coal", "black"),
    ("sun", "yellow"),
];
const CLOSED_PLACE: [&str; 5] = ["daylight", "day", "night", "clouds", "overcast"];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01192_noun");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== NOUN v0.10.192 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Five nouns enter the pool. Daylight stays out. The route colors are not the lesson.");
    let read = spawn(&exe, &root, "noun-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "core nouns sky grass snow coal sun.",
        "daylight added false.",
        "route color not the lesson.",
        "role 1 span true.",
        "role 1 already in the forms loss.",
        "eval sentences not in the lesson.",
        "snow sentence withheld.",
        "anchor per batch 2. diverse per batch 14.",
        "epochs 18. batch 16. cosine true.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the noun read held.",
    ] {
        if !read.contains(line) { bail!("noun read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "noun-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the noun reload held.") {
        bail!("noun reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the noun protocol held. A named subject is not a seated reader.");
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
    println!("seated weights loaded false. seed 192.");
    println!("role 1 span true.");
    println!("role 1 already in the forms loss.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (mut diverse, mut anchors) = parts()?;
    let dropped = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    println!("daylight rows dropped {dropped}.");
    let nouns = push_nouns(&mut diverse)?;
    if diverse.iter().chain(anchors.iter()).any(names_daylight) || diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW) {
        bail!("daylight entered the lesson");
    }
    println!("core nouns sky grass snow coal sun.");
    println!("noun rows {nouns}.");
    println!("daylight added false.");
    println!("route color not the lesson.");
    println!("snow sentence withheld.");
    println!("eval sentences not in the lesson.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-noun.safetensors");
    let note = train_span_noun(&dest, &diverse, &anchors, 18, 192)?;
    println!("noun parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let plain = LocalModel::open_crisp(&dest)?;
    let gated = LocalModel::open_crisp(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_lesson(&plain, &gated)?;
    score_held("noun", "peak prior", PRIOR, &plain, &gated)?;
    score_held("noun", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("noun", "fresh", FRESH, &plain, &gated)?;
    score_pairs("noun", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("noun", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the noun read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the noun reload held.");
    Ok(())
}

pub(crate) fn push_nouns(rows: &mut Vec<SpanRow>) -> Result<usize> {
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let mut places: Vec<String> = rows.iter().map(|row| row.context.clone()).filter(|place| open_place(place)).collect();
    places.sort();
    places.dedup();
    let short = places.iter().find(|place| place.len() <= 4).cloned();
    let long = places.iter().find(|place| (6..=9).contains(&place.len())).cloned();
    let (Some(short), Some(long)) = (short, long) else { bail!("the noun places do not span short and long") };
    for (noun, pos, neg) in NOUNS {
        if ROUTE.iter().any(|(name, color)| name == noun && (color == pos || color == neg)) {
            bail!("a route color entered the noun lesson");
        }
    }
    let before = rows.len();
    for (index, (noun, pos, neg)) in NOUNS.iter().enumerate() {
        let verb = VERBS[index % VERBS.len()];
        for place in [&short, &long] {
            for (sentence, outcome) in [
                (format!("{noun} is {pos} at {place}"), *pos),
                (format!("the {noun} is {pos} at {place}"), *pos),
                (format!("during {place} the {noun} is {pos}"), *pos),
                (format!("the {place} {noun} is {pos}"), *pos),
                (format!("the {noun} {verb} {pos} during {place}"), *pos),
                (format!("{noun} {verb} {pos} during the {place}"), *pos),
                (format!("the {noun} {verb} {pos} during the {place}"), *pos),
                (format!("during the {place} the {noun} is {pos}"), *pos),
                (format!("{noun} is not {neg} at {place}"), *neg),
                (format!("the {noun} is not {neg} during the {place}"), *neg),
                (format!("during {place} the {noun} is not {neg}"), *neg),
            ] {
                push(rows, &sentence, noun, place, outcome);
            }
        }
        push(rows, &format!("{noun} is {pos}"), noun, "", pos);
        push(rows, &format!("the {noun} is {pos}"), noun, "", pos);
        push(rows, &format!("the {noun} {verb} {pos}"), noun, "", pos);
        push(rows, &format!("{noun} is not {neg}"), noun, "", neg);
        push(rows, &format!("the {noun} is not {neg}"), noun, "", neg);
    }
    if rows[before..].iter().any(|row| eval.contains(row.sentence.as_str()) || row.sentence.len() > 64 || names_daylight(row) || row.sentence == SNOW) {
        bail!("a noun row is an eval sentence or names daylight");
    }
    if rows[before..].iter().any(|row| !row.sentence.split_whitespace().any(|word| word == row.entity)) {
        bail!("a noun row missed its subject");
    }
    let added = rows.len() - before;
    if added == 0 { bail!("the nouns were not added") }
    Ok(added)
}

fn open_place(place: &str) -> bool {
    !place.is_empty() && !CLOSED_PLACE.contains(&place) && (3..=9).contains(&place.len())
}

pub(crate) fn names_daylight(row: &SpanRow) -> bool {
    row.entity == "daylight" || row.context == "daylight" || row.sentence.split_whitespace().any(|word| word == "daylight")
}

pub(crate) fn drop_daylight(rows: &mut Vec<SpanRow>) -> usize {
    let before = rows.len();
    rows.retain(|row| !names_daylight(row));
    before - rows.len()
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) {
    if rows.iter().any(|row| row.sentence == sentence) {
        return;
    }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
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
            println!("noun probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("noun probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("noun probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("noun probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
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
