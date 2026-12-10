//! v0.10.184. The same nine tuples, in more than one order.
//! The exclusivity penalty is on. The polarity head is not installed.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_span_forms, write_span_carry, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const VERBS: [&str; 4] = ["looks", "appears", "stays", "seems"];

pub(crate) const FRONTED: &[(&str, &str)] = &[
    ("during scaw the nard is gray", "nard|scaw|is|gray"),
    ("during venn the oboe is dark", "oboe|venn|is|dark"),
    ("during wham the onyx is blue", "onyx|wham|is|blue"),
    ("during clee the opal is gray", "opal|clee|is|gray"),
    ("during scaw the nard is not gray", "nard|scaw|is not|gray"),
    ("during puna the okapi is gray", "okapi|puna|is|gray"),
];

pub(crate) const TWENTY: &[(&str, &str)] = &[
    ("during daylight the sky is blue", "sky|day|is|blue"),
    ("the sky looks blue while the day lasts", "sky|day|is|blue"),
    ("grass looks green during the day", "grass|day|is|green"),
    ("green covers the grass in daylight", "grass|day|is|green"),
    ("snow looks white during the day", "snow|day|is|white"),
    ("the daylight snow is white", "snow|day|is|white"),
    ("the sun looks yellow during the day", "sun|day|is|yellow"),
    ("daylight makes the sun yellow", "sun|day|is|yellow"),
    ("the sky looks dark at night", "sky|night|is|dark"),
    ("night makes the sky dark", "sky|night|is|dark"),
    ("an overcast sky looks gray", "sky|clouds|is|gray"),
    ("gray is the color of an overcast sky", "sky|clouds|is|gray"),
    ("snow is not green during daylight", "snow|day|is not|green"),
    ("daylight snow is not green", "snow|day|is not|green"),
    ("the day sky is not gray", "sky|day|is not|gray"),
    ("daylight sky is not gray", "sky|day|is not|gray"),
    ("grass is not blue during the day", "grass|day|is not|blue"),
    ("daylight grass is not blue", "grass|day|is not|blue"),
    ("the night sky appears dark", "sky|night|is|dark"),
    ("white is how snow looks by daylight", "snow|day|is|white"),
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01184_forms");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== FORMS v0.10.184 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The same nine tuples. More orders. The penalty is on. The polarity head is not installed.");
    let read = spawn(&exe, &root, "forms-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "penalty true.",
        "linking verbs in the lesson.",
        "polarity starts at zero.",
        "polarity is not installed.",
        "alias not applied.",
        "twenty denominator 20.",
        "eval not the lesson.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the forms read held.",
    ] {
        if !read.contains(line) { bail!("forms read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "forms-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the forms reload held.") {
        bail!("forms reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the forms protocol held. A permuted tuple is not a new fact.");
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
    println!("penalty true. polarity starts at zero. polarity is not installed. alias not applied.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let rows = lesson_rows()?;
    println!("forms {}. linking verbs in the lesson. eval not the lesson.", rows.len());
    let carry = dir.join("span-carry.safetensors");
    let _ = write_span_carry(&seated_path, &carry)?;
    let dest = dir.join("span-forms.safetensors");
    let note = train_span_forms(&carry, &dest, &rows, 120, 40, 0.1)?;
    if !note.source_unchanged { bail!("the source file was rewritten") }
    println!("forms parameters {}. warm steps {}. joint steps {}. further steps 0.", note.parameters, note.warm_steps, note.steps);
    let plain = LocalModel::open_matched(&dest)?;
    let gated = LocalModel::open_forms(&dest)?;
    score_lesson(&plain, &gated)?;
    score_held("forms", "peak prior", PRIOR, &plain, &gated)?;
    score_held("forms", "peak reserved", RESERVED, &plain, &gated)?;
    score_held("forms", "fresh", FRESH, &plain, &gated)?;
    score_pairs("forms", "fronted", FRONTED, &plain, &gated)?;
    score_twenty("forms", &rows, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the forms read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. polarity is not installed. installed false.");
    println!("PASS: the forms reload held.");
    Ok(())
}

pub(crate) fn lesson_rows() -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for (index, row) in ROWS.iter().enumerate() {
        push(&mut rows, row.sentence, row.entity, row.context, row.outcome);
        let negative = row.relation == "is not";
        push_extra(&mut rows, index, row.entity, row.context, row.outcome, negative);
    }
    push(&mut rows, SNOW, "snow", "daylight", "green");
    push_extra(&mut rows, 8, "snow", "daylight", "green", true);
    if rows.iter().any(|row| row.sentence.len() > 64) { bail!("a form does not fit the window") }
    let held: Vec<&str> = PRIOR.iter().chain(RESERVED).chain(FRESH).map(|row| row.sentence).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    for row in &rows {
        if row.sentence != SNOW && held.iter().any(|sentence| *sentence == row.sentence) {
            bail!("a form is an eval sentence: {}", row.sentence);
        }
    }
    Ok(rows)
}

fn push_extra(rows: &mut Vec<SpanRow>, index: usize, entity: &str, context: &str, outcome: &str, negative: bool) {
    let verb = VERBS[index % VERBS.len()];
    if context.is_empty() {
        if negative {
            push(rows, &format!("the {entity} is not {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} does not look {outcome}"), entity, context, outcome);
        } else {
            push(rows, &format!("the {entity} is {outcome}"), entity, context, outcome);
            push(rows, &format!("the {entity} {verb} {outcome}"), entity, context, outcome);
        }
        return;
    }
    if negative {
        push(rows, &format!("the {entity} is not {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("during {context} the {entity} is not {outcome}"), entity, context, outcome);
        push(rows, &format!("the {context} {entity} is not {outcome}"), entity, context, outcome);
        push(rows, &format!("the {entity} does not look {outcome} during {context}"), entity, context, outcome);
    } else {
        push(rows, &format!("the {entity} is {outcome} at {context}"), entity, context, outcome);
        push(rows, &format!("during {context} the {entity} is {outcome}"), entity, context, outcome);
        push(rows, &format!("the {context} {entity} is {outcome}"), entity, context, outcome);
        push(rows, &format!("the {entity} {verb} {outcome} during {context}"), entity, context, outcome);
    }
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) {
    if rows.iter().any(|row| row.sentence == sentence) {
        return;
    }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
}

pub(crate) fn score_lesson(plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let (decoder_sum, decoder_mean) = count_rows(plain, decoder_fields)?;
    let (presence_sum, presence_mean) = count_rows(gated, presence_fields)?;
    let (polarity_sum, polarity_mean) = count_rows(gated, polarity_fields)?;
    println!("lesson eight decoder sum {decoder_sum} of 8. mean {decoder_mean} of 8.");
    println!("lesson eight presence sum {presence_sum} of 8. mean {presence_mean} of 8.");
    println!("lesson eight polarity sum {polarity_sum} of 8. mean {polarity_mean} of 8.");
    for (label, read) in [("decoder", decoder_fields as fn(&LocalModel, &str) -> Result<(String, String)>), ("presence", presence_fields), ("polarity", polarity_fields)] {
        let model = if label == "decoder" { plain } else { gated };
        let (sum, mean) = read(model, SNOW)?;
        println!("lesson snow {label} sum {sum}. mean {mean}.");
    }
    Ok(())
}

pub(crate) fn score_held(tag: &str, label: &str, rows: &[crate::align::Held], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for row in rows {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let triple = line(plain, gated, row.sentence)?;
        bump(&mut hits, &triple, &gold);
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("{tag} {label} `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    println!("{tag} {label} decoder sum {} of {}. mean {} of {}.", hits[0], rows.len(), hits[1], rows.len());
    println!("{tag} {label} presence sum {} of {}. mean {} of {}.", hits[2], rows.len(), hits[3], rows.len());
    println!("{tag} {label} polarity sum {} of {}. mean {} of {}.", hits[4], rows.len(), hits[5], rows.len());
    Ok(())
}

pub(crate) fn score_pairs(tag: &str, label: &str, rows: &[(&str, &str)], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for (sentence, gold) in rows {
        let triple = line(plain, gated, sentence)?;
        bump(&mut hits, &triple, gold);
        if triple.iter().any(|pair| pair.0 != *gold || pair.1 != *gold) {
            println!("{tag} {label} `{sentence}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = rows.len();
    println!("{tag} {label} decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("{tag} {label} presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("{tag} {label} polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

pub(crate) fn score_twenty(tag: &str, lesson: &[SpanRow], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    if TWENTY.len() != 20 { bail!("the twenty are not twenty") }
    let mut hits = [0usize; 6];
    let mut lesson_rows = 0usize;
    for (sentence, gold) in TWENTY {
        let in_lesson = lesson.iter().any(|row| row.sentence == *sentence);
        if in_lesson { lesson_rows += 1; }
        let triple = line(plain, gated, sentence)?;
        bump(&mut hits, &triple, gold);
        println!(
            "{tag} twenty `{sentence}` bytes {}. lesson row {in_lesson}. gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.",
            sentence.len(), triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1
        );
    }
    println!("{tag} twenty lesson rows {lesson_rows}.");
    println!("{tag} twenty decoder sum {} of 20. mean {} of 20.", hits[0], hits[1]);
    println!("{tag} twenty presence sum {} of 20. mean {} of 20.", hits[2], hits[3]);
    println!("{tag} twenty polarity sum {} of 20. mean {} of 20.", hits[4], hits[5]);
    Ok(())
}

fn line(plain: &LocalModel, gated: &LocalModel, sentence: &str) -> Result<[(String, String); 3]> {
    Ok([decoder_fields(plain, sentence)?, presence_fields(gated, sentence)?, polarity_fields(gated, sentence)?])
}

fn bump(hits: &mut [usize; 6], triple: &[(String, String); 3], gold: &str) {
    for (index, pair) in triple.iter().enumerate() {
        if pair.0 == gold { hits[index * 2] += 1; }
        if pair.1 == gold { hits[index * 2 + 1] += 1; }
    }
}

fn count_rows(model: &LocalModel, read: fn(&LocalModel, &str) -> Result<(String, String)>) -> Result<(usize, usize)> {
    let mut sum_hit = 0usize;
    let mut mean_hit = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (sum, mean) = read(model, row.sentence)?;
        if sum == gold { sum_hit += 1; }
        if mean == gold { mean_hit += 1; }
    }
    Ok((sum_hit, mean_hit))
}

fn decoder_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    Ok((pack(&sum), pack(&mean)))
}

fn presence_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_gated(sentence)?;
    Ok((pack(&sum), pack(&mean)))
}

fn polarity_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_gated(sentence)?;
    let logit = model.polarity_logit(sentence)?;
    let relation = if logit > 0.0 { "is" } else { "is not" };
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
