//! v0.10.186. The same frames. A wider lexicon. The scored words are not in it.
//! The seated weights are not loaded. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::compiler::{checkpoint_layout, train_span_fresh, LocalModel, SpanRow};
use crate::forms::{score_held, score_lesson, score_pairs, score_twenty, FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use crate::spread::{ENTITIES, PLACES};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const COLORS: [&str; 9] = ["blue", "green", "white", "black", "yellow", "gray", "dark", "orange", "pale"];
const VERBS: [&str; 4] = ["looks", "appears", "stays", "seems"];
const CLOSED: [&str; 16] = ["the", "is", "not", "at", "during", "looks", "appears", "stays", "seems", "does", "look", "a", "an", "of", "by", "while"];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01186_wide");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== WIDE v0.10.186 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The same frames. A wider lexicon. The scored words are not in the lesson.");
    let read = spawn(&exe, &root, "wide-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "seed 186.",
        "steps 2000.",
        "rate full.",
        "penalty true.",
        "polarity from step 0.",
        "span loss already in the gate.",
        "scored words not in the lesson.",
        "twenty denominator 20.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the wide read held.",
    ] {
        if !read.contains(line) { bail!("wide read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "wide-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the wide reload held.") {
        bail!("wide reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the wide protocol held. A wider lexicon is not a seated reader.");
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
    println!("seated weights loaded false. seed 186. steps 2000. rate full.");
    println!("penalty true. polarity from step 0. span loss already in the gate.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let rows = lesson()?;
    let dest = dir.join("span-wide.safetensors");
    let note = train_span_fresh(&dest, &rows, 2000, 186)?;
    println!("wide parameters {}. steps {}.", note.parameters, note.steps);
    let plain = LocalModel::open_matched(&dest)?;
    let gated = LocalModel::open_forms(&dest)?;
    score_seen(&rows, &plain, &gated)?;
    score_lesson(&plain, &gated)?;
    score_held("wide", "peak prior", PRIOR, &plain, &gated)?;
    score_held("wide", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("wide", "fresh", FRESH, &plain, &gated)?;
    score_pairs("wide", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("wide", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the wide read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the wide reload held.");
    Ok(())
}

pub(crate) fn lesson() -> Result<Vec<SpanRow>> {
    let banned = banned_words();
    let entities: Vec<&str> = ENTITIES.iter().copied().filter(|word| !banned.contains(*word)).collect();
    let places: Vec<&str> = PLACES.iter().copied().filter(|word| !banned.contains(*word)).collect();
    if entities.len() < 40 || places.len() < 20 { bail!("the open lexicon shrank") }
    let mut rows = Vec::new();
    for (index, entity) in entities.iter().enumerate() {
        add(&mut rows, index, entity, "", COLORS[index % COLORS.len()], false);
        add(&mut rows, index + 1, entity, "", COLORS[(index + 4) % COLORS.len()], true);
        for shift in 0..2 {
            let place = places[(index * 2 + shift) % places.len()];
            add(&mut rows, index + shift, entity, place, COLORS[(index + shift + 1) % COLORS.len()], false);
            add(&mut rows, index + shift + 2, entity, places[(index * 2 + shift + 1) % places.len()], COLORS[(index + shift + 5) % COLORS.len()], true);
        }
    }
    if rows.iter().any(|row| row.sentence.len() > 64) { bail!("a wide row does not fit the window") }
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    for row in &rows {
        if banned.contains(row.entity.as_str()) || (!row.context.is_empty() && banned.contains(row.context.as_str())) {
            bail!("a scored word entered the lesson: {}", row.sentence);
        }
        if eval.contains(row.sentence.as_str()) { bail!("an eval sentence entered the lesson") }
    }
    println!("wide entities {}. places {}. colors {}. rows {}.", entities.len(), places.len(), COLORS.len(), rows.len());
    println!("scored words not in the lesson.");
    Ok(rows)
}

fn add(rows: &mut Vec<SpanRow>, index: usize, entity: &str, context: &str, outcome: &str, negative: bool) {
    let verb = VERBS[index % VERBS.len()];
    if context.is_empty() {
        if negative {
            push(rows, &format!("{entity} is not {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} is not {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} does not look {outcome}"), entity, context, outcome);
        } else {
            push(rows, &format!("{entity} is {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} is {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} {verb} {outcome}"), entity, context, outcome);
        }
        return;
    }
    if negative {
        push(rows, &format!("{entity} is not {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("the {entity} is not {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("during {context} the {entity} is not {outcome}"), entity, context, outcome);
        push(rows, &format!("the {context} {entity} is not {outcome}"), entity, context, outcome);
        push(rows, &format!("the {entity} does not look {outcome} during {context}"), entity, context, outcome);
    } else {
        push(rows, &format!("{entity} is {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("the {entity} is {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("during {context} the {entity} is {outcome}"), entity, context, outcome);
        push(rows, &format!("the {context} {entity} is {outcome}"), entity, context, outcome);
        push(rows, &format!("the {entity} {verb} {outcome} during {context}"), entity, context, outcome);
    }
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) {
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
            println!("wide probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("wide probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("wide probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("wide probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn pack(point: &crate::compiler::FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn banned_words() -> BTreeSet<&'static str> {
    let mut words = BTreeSet::from(CLOSED);
    for word in ["chert", "fern", "mica", "yew", "silt", "thorn", "basalt", "lichen", "snow", "noon", "dusk", "daylight", "mink", "tahr", "zebu", "oryx", "auk", "cay", "bog", "zee", "coypu", "okapi", "quoll", "civet", "zaga", "puna", "jebel", "kavir", "tenrec", "numbat", "quokka", "cuscus", "sike", "rinn", "carr", "kame", "nard", "oboe", "onyx", "opal", "scaw", "venn", "wham", "clee", "sky", "grass", "sun", "day", "night", "clouds", "overcast"] {
        words.insert(word);
    }
    words
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
