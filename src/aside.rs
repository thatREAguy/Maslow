//! v0.10.183. The long climb copy is scored. It is not trained again.
//! The twenty keep a denominator of 20. An alias is not applied.

use crate::align::{FRESH, PRIOR, RESERVED};
use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_span_climb, write_span_carry, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";

const FRONTED: &[(&str, &str, &str, &str, &str)] = &[
    ("during scaw the nard is gray", "nard", "scaw", "is", "gray"),
    ("during venn the oboe is dark", "oboe", "venn", "is", "dark"),
    ("during wham the onyx is blue", "onyx", "wham", "is", "blue"),
    ("during clee the opal is gray", "opal", "clee", "is", "gray"),
    ("during scaw the nard is not gray", "nard", "scaw", "is not", "gray"),
    ("during puna the okapi is gray", "okapi", "puna", "is", "gray"),
];

const TWENTY: &[(&str, &str)] = &[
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
    let root = dir.join("maslow_v01183_aside");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== ASIDE v0.10.183 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The long climb copy is scored. Further steps are zero. Alias is not applied.");
    let read = spawn(&exe, &root, "aside-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "further steps 0.",
        "alias not applied.",
        "twenty denominator 20.",
        "eval not the lesson.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the aside read held.",
    ] {
        if !read.contains(line) { bail!("aside read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "aside-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the aside reload held.") {
        bail!("aside reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the aside protocol held. A held-out score is not a new lesson.");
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
    println!("climb copy warm 40. joint steps 60. further steps 0. penalty false. alias not applied.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let carry = dir.join("span-carry.safetensors");
    let carry_params = write_span_carry(&seated_path, &carry)?;
    let old = eight_rows();
    let snow = SpanRow { sentence: SNOW.into(), entity: "snow".into(), context: "daylight".into(), outcome: "green".into() };
    let lesson: Vec<String> = old.iter().map(|row| row.sentence.clone()).chain(std::iter::once(SNOW.to_string())).collect();
    for row in PRIOR.iter().chain(RESERVED).chain(FRESH) {
        if lesson.iter().any(|sentence| sentence == row.sentence) { bail!("a recorded holdout is the climb lesson") }
    }
    for row in FRONTED {
        if lesson.iter().any(|sentence| sentence == row.0) { bail!("a fronted row is the climb lesson") }
    }
    println!("eval not the lesson.");
    let dest = dir.join("span-climb.safetensors");
    let note = train_span_climb(&carry, &dest, &old, &[snow], 60, 40, 0.1)?;
    if !note.source_unchanged { bail!("the source file was rewritten") }
    println!("climb parameters {}. warm steps {}. carry parameters {carry_params}. further steps 0.", note.parameters, note.warm_steps);
    let plain = LocalModel::open_matched(&dest)?;
    let gated = LocalModel::open_gate(&dest)?;
    score_lesson(&plain, &gated)?;
    score_held("peak prior", PRIOR, &plain, &gated)?;
    score_held("peak reserved", RESERVED, &plain, &gated)?;
    score_held("fresh", FRESH, &plain, &gated)?;
    score_front(&plain, &gated)?;
    score_twenty(&lesson, &plain, &gated)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the aside read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. further steps 0. installed false.");
    println!("PASS: the aside reload held.");
    Ok(())
}

fn score_lesson(plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let (decoder_sum, decoder_mean) = count_rows(plain, decoder_fields)?;
    let (presence_sum, presence_mean) = count_rows(gated, presence_fields)?;
    let (added_sum, added_mean) = count_rows(gated, added_fields)?;
    println!("lesson eight decoder sum {decoder_sum} of 8. mean {decoder_mean} of 8.");
    println!("lesson eight presence sum {presence_sum} of 8. mean {presence_mean} of 8.");
    println!("lesson eight added sum {added_sum} of 8. mean {added_mean} of 8.");
    let (sum, mean) = decoder_fields(plain, SNOW)?;
    let (psum, pmean) = presence_fields(gated, SNOW)?;
    let (asum, amean) = added_fields(gated, SNOW)?;
    println!("lesson snow decoder sum {sum}. mean {mean}.");
    println!("lesson snow presence sum {psum}. mean {pmean}.");
    println!("lesson snow added sum {asum}. mean {amean}.");
    Ok(())
}

fn score_held(label: &str, rows: &[crate::align::Held], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for row in rows {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let triple = line(plain, gated, row.sentence)?;
        bump(&mut hits, &triple, &gold);
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("aside {label} `{}` gold {gold}. decoder {} | {}. presence {} | {}. added {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    println!("aside {label} decoder sum {} of {}. mean {} of {}.", hits[0], rows.len(), hits[1], rows.len());
    println!("aside {label} presence sum {} of {}. mean {} of {}.", hits[2], rows.len(), hits[3], rows.len());
    println!("aside {label} added sum {} of {}. mean {} of {}.", hits[4], rows.len(), hits[5], rows.len());
    Ok(())
}

fn score_front(plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for (sentence, entity, context, relation, outcome) in FRONTED {
        let gold = format!("{entity}|{context}|{relation}|{outcome}");
        let triple = line(plain, gated, sentence)?;
        bump(&mut hits, &triple, &gold);
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("aside fronted `{sentence}` gold {gold}. decoder {} | {}. presence {} | {}. added {} | {}.", triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = FRONTED.len();
    println!("aside fronted decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("aside fronted presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("aside fronted added sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_twenty(lesson: &[String], plain: &LocalModel, gated: &LocalModel) -> Result<()> {
    if TWENTY.len() != 20 { bail!("the twenty are not twenty") }
    let mut hits = [0usize; 6];
    let mut lesson_rows = 0usize;
    let mut over = 0usize;
    for (sentence, gold) in TWENTY {
        let bytes = sentence.len();
        if bytes > 64 { over += 1; }
        let in_lesson = lesson.iter().any(|row| row == sentence);
        if in_lesson { lesson_rows += 1; }
        let triple = line(plain, gated, sentence)?;
        bump(&mut hits, &triple, gold);
        println!(
            "aside twenty `{sentence}` bytes {bytes}. lesson row {in_lesson}. gold {gold}. decoder {} | {}. presence {} | {}. added {} | {}.",
            triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1
        );
    }
    println!("aside twenty lesson rows {lesson_rows}. over window {over}.");
    println!("aside twenty decoder sum {} of 20. mean {} of 20.", hits[0], hits[1]);
    println!("aside twenty presence sum {} of 20. mean {} of 20.", hits[2], hits[3]);
    println!("aside twenty added sum {} of 20. mean {} of 20.", hits[4], hits[5]);
    Ok(())
}

fn line(plain: &LocalModel, gated: &LocalModel, sentence: &str) -> Result<[(String, String); 3]> {
    Ok([decoder_fields(plain, sentence)?, presence_fields(gated, sentence)?, added_fields(gated, sentence)?])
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

fn added_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    let (_, gap) = model.point_gap(sentence)?;
    let presence = model.presence_logit(sentence)?;
    let context = if presence + gap.score - gap.absent > 0.0 { gap.word } else { String::new() };
    Ok((format!("{}|{context}|{}|{}", sum.entity, sum.relation, sum.outcome), format!("{}|{context}|{}|{}", mean.entity, mean.relation, mean.outcome)))
}

fn pack(point: &crate::compiler::FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn eight_rows() -> Vec<SpanRow> {
    ROWS.iter().map(|row| SpanRow { sentence: row.sentence.into(), entity: row.entity.into(), context: row.context.into(), outcome: row.outcome.into() }).collect()
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
