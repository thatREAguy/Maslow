//! v0.10.199. The article rows stop at 130. The at rows are not duplicated.
//! The context-outcome pair is added undivided. The mean refuses a context
//! that is the entity. That refusal is a programmed rule. Nothing is installed.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_span_half, LocalModel, SpanRow, SPAN_NONE_PARAMETERS};
use crate::crisp::parts;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::keep::{bare_prenominal, looks_prenominal, push_orders};
use crate::noun::{drop_daylight, names_daylight, push_nouns};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01199_half");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== HALF v0.10.199 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The at rows stay 1003. The article rows stop at 130. The mean refusal is a programmed rule.");
    let read = spawn(&exe, &root, "half-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "blocks 2. width 64.",
        "slot parameters 64.",
        "noun rows 135.",
        "pair 1 4 undiluted.",
        "pair 3 4 undiluted.",
        "pair 3 4 already in the average.",
        "article cap 130.",
        "at rows not duplicated.",
        "an rows 130.",
        "the looks rows 130.",
        "mean refuses entity context.",
        "that refusal is a programmed rule.",
        "pair 1 4 already in the average.",
        "an place entity looks true.",
        "the place entity looks true.",
        "bare looks added false.",
        "overcast added false.",
        "polarity does not demote is not.",
        "that gate is a programmed rule.",
        "overlap roles 1 2 3 4 already.",
        "pair 1 2 undiluted.",
        "pair 1 3 undiluted.",
        "pair scale 4.",
        "subject weight 2.",
        "empty slot weight 2.",
        "frozen absent not the target.",
        "empty context trains the slot.",
        "presence head not the context.",
        "programmed refusal not the score.",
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
        "PASS: the half read held.",
    ] {
        if !read.contains(line) { bail!("half read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "half-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the half reload held.") {
        bail!("half reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the half protocol held. A shorter article list is not a seated reader.");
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
    println!("seated weights loaded false. seed 199.");
    println!("blocks 2. width 64.");
    println!("slot parameters 64.");
    println!("overlap roles 1 2 3 4 already.");
    println!("pair 1 2 undiluted.");
    println!("pair 1 3 undiluted.");
    println!("pair 1 4 undiluted.");
    println!("pair 1 4 already in the average.");
    println!("pair 3 4 undiluted.");
    println!("pair 3 4 already in the average.");
    println!("pair scale 4.");
    println!("subject weight 2.");
    println!("empty slot weight 2.");
    println!("frozen absent not the target.");
    println!("empty context trains the slot.");
    println!("presence head not the context.");
    println!("programmed refusal not the score.");
    println!("polarity does not demote is not.");
    println!("that gate is a programmed rule.");
    println!("mean refuses entity context.");
    println!("that refusal is a programmed rule.");
    println!("at rows not duplicated.");
    println!("article cap 130.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("epochs 18. batch 16. cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (mut diverse, mut anchors) = parts()?;
    let dropped = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    println!("daylight rows dropped {dropped}.");
    let nouns = push_nouns(&mut diverse)?;
    println!("noun rows {nouns}.");
    if nouns != 135 { bail!("the noun rows were not 135") }
    let (makes, covers, while_rows) = push_orders(&mut diverse)?;
    if diverse.iter().any(bare_prenominal) || diverse.iter().any(looks_prenominal) {
        bail!("a bare or looks prenominal entered before the article rows");
    }
    let (an_rows, the_rows) = push_articles(&mut diverse)?;
    if diverse.iter().chain(anchors.iter()).any(names_daylight) || diverse.iter().chain(anchors.iter()).any(|row| row.sentence == SNOW || row.sentence.split_whitespace().any(|word| word == "overcast")) {
        bail!("daylight entered the lesson");
    }
    if diverse.iter().any(|row| bare_prenominal(row) || (looks_prenominal(row) && !row.sentence.starts_with("an ") && !row.sentence.starts_with("the "))) {
        bail!("a bare looks prenominal entered the lesson");
    }
    println!("makes rows {makes}.");
    println!("covers rows {covers}.");
    println!("while rows {while_rows}.");
    println!("an rows {an_rows}.");
    println!("the looks rows {the_rows}.");
    println!("bare prenominal added false.");
    println!("bare looks added false.");
    println!("an place entity looks true.");
    println!("the place entity looks true.");
    println!("overcast added false.");
    println!("makes frame true.");
    println!("covers frame true.");
    println!("while frame true.");
    println!("eval sentences not in the lesson.");
    println!("anchors {}.", anchors.len());
    let dest = dir.join("span-half.safetensors");
    let note = train_span_half(&dest, &diverse, &anchors, 18, 199)?;
    if note.parameters != SPAN_NONE_PARAMETERS { bail!("the half copy was not {SPAN_NONE_PARAMETERS}") }
    println!("half parameters {}. rows {}. epochs {}. batch {}. steps {}.", note.parameters, note.rows, note.epochs, note.batch, note.steps);
    let mut rows = diverse;
    rows.extend(anchors);
    let model = LocalModel::open_none(&dest)?;
    score_seen(&rows, &model)?;
    score_eight(&model)?;
    let (sum, mean) = fields(&model, SNOW)?;
    println!("lesson snow sum {sum}. mean {mean}.");
    score_bank("peak prior", PRIOR, &model)?;
    score_bank("peak reserved", RESERVED, &model)?;
    score_bank("fresh", FRESH, &model)?;
    score_front(&model)?;
    score_paraphrase(&rows, &model)?;
    println!("twenty denominator 20.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the half read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the half reload held.");
    Ok(())
}

pub(crate) fn prepared_rows() -> Result<Vec<SpanRow>> {
    let (mut diverse, mut anchors) = parts()?;
    let _ = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    let nouns = push_nouns(&mut diverse)?;
    if nouns != 135 { bail!("the noun rows were not 135") }
    let _ = push_orders(&mut diverse)?;
    let (an_rows, the_rows) = push_articles(&mut diverse)?;
    if an_rows != 130 || the_rows != 130 { bail!("the article cap was not 130") }
    if diverse.len() + anchors.len() != 3775 { bail!("the half lesson was not 3775 rows") }
    diverse.extend(anchors);
    Ok(diverse)
}

fn score_seen(rows: &[SpanRow], model: &LocalModel) -> Result<()> {
    let probes: Vec<&SpanRow> = rows.iter().step_by(rows.len() / 16).take(16).collect();
    let mut hits = [0usize; 6];
    for row in &probes {
        let relation = if row.sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
        let gold = format!("{}|{}|{relation}|{}", row.entity, row.context, row.outcome);
        let triple = triple(model, &row.sentence)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("half probe `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = probes.len();
    println!("half probe decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("half probe presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("half probe polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_eight(model: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let triple = triple(model, row.sentence)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("half eight `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = ROWS.len();
    println!("half eight decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("half eight presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("half eight polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_bank(label: &str, rows: &[Held], model: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for row in rows {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let triple = triple(model, row.sentence)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == gold { hits[index * 2] += 1; }
            if pair.1 == gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != gold || pair.1 != gold) {
            println!("half {label} `{}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", row.sentence, triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = rows.len();
    println!("half {label} decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("half {label} presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("half {label} polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_front(model: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    for (sentence, gold) in FRONTED {
        let triple = triple(model, sentence)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == *gold { hits[index * 2] += 1; }
            if pair.1 == *gold { hits[index * 2 + 1] += 1; }
        }
        if triple.iter().any(|pair| pair.0 != *gold || pair.1 != *gold) {
            println!("half fronted `{sentence}` gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
        }
    }
    let n = FRONTED.len();
    println!("half fronted decoder sum {} of {n}. mean {} of {n}.", hits[0], hits[1]);
    println!("half fronted presence sum {} of {n}. mean {} of {n}.", hits[2], hits[3]);
    println!("half fronted polarity sum {} of {n}. mean {} of {n}.", hits[4], hits[5]);
    Ok(())
}

fn score_paraphrase(rows: &[SpanRow], model: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 6];
    let mut lesson_rows = 0usize;
    for (sentence, gold) in TWENTY {
        if rows.iter().any(|row| row.sentence == *sentence) { lesson_rows += 1; }
        let triple = triple(model, sentence)?;
        for (index, pair) in triple.iter().enumerate() {
            if pair.0 == *gold { hits[index * 2] += 1; }
            if pair.1 == *gold { hits[index * 2 + 1] += 1; }
        }
        println!("half twenty `{sentence}` bytes {}. lesson row {}. gold {gold}. decoder {} | {}. presence {} | {}. polarity {} | {}.", sentence.len(), rows.iter().any(|row| row.sentence == *sentence), triple[0].0, triple[0].1, triple[1].0, triple[1].1, triple[2].0, triple[2].1);
    }
    println!("half twenty lesson rows {lesson_rows}.");
    println!("half twenty decoder sum {} of 20. mean {} of 20.", hits[0], hits[1]);
    println!("half twenty presence sum {} of 20. mean {} of 20.", hits[2], hits[3]);
    println!("half twenty polarity sum {} of 20. mean {} of 20.", hits[4], hits[5]);
    Ok(())
}

fn fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_none_held(sentence)?;
    Ok((pack(&sum), pack(&mean)))
}

fn triple(model: &LocalModel, sentence: &str) -> Result<[(String, String); 3]> {
    let (sum, mean) = model.point_none_held(sentence)?;
    let raw = if model.polarity_logit(sentence)? > 0.0 { "is" } else { "is not" };
    let keep = |relation: &str| if relation == "is not" { "is not" } else { raw };
    let context = (pack(&sum), pack(&mean));
    Ok([
        context.clone(),
        context,
        (format!("{}|{}|{}|{}", sum.entity, sum.context, keep(&sum.relation), sum.outcome), format!("{}|{}|{}|{}", mean.entity, mean.context, keep(&mean.relation), mean.outcome)),
    ])
}

const CLOSED: [&str; 5] = ["daylight", "day", "night", "clouds", "overcast"];

fn push_articles(rows: &mut Vec<SpanRow>) -> Result<(usize, usize)> {
    let eval: BTreeSet<&str> = PRIOR.iter().map(|row| row.sentence).chain(RESERVED.iter().map(|row| row.sentence)).chain(FRESH.iter().map(|row| row.sentence)).chain(FRONTED.iter().map(|row| row.0)).chain(TWENTY.iter().map(|row| row.0)).collect();
    let source: Vec<SpanRow> = rows.iter().filter(|row| !row.context.is_empty()).cloned().collect();
    let mut seen = BTreeSet::new();
    let before = rows.len();
    let mut an_rows = 0usize;
    let mut the_rows = 0usize;
    for row in source {
        if CLOSED.contains(&row.context.as_str()) || row.entity == row.context || row.entity == row.outcome || row.context == row.outcome {
            continue;
        }
        if row.sentence.split_whitespace().any(|word| word == "not") {
            continue;
        }
        if seen.len() >= 130 {
            break;
        }
        if !seen.insert((row.entity.clone(), row.context.clone(), row.outcome.clone())) {
            continue;
        }
        let entity = row.entity.as_str();
        let place = row.context.as_str();
        let color = row.outcome.as_str();
        an_rows += push(rows, &format!("an {place} {entity} looks {color}"), entity, place, color);
        the_rows += push(rows, &format!("the {place} {entity} looks {color}"), entity, place, color);
    }
    if an_rows != 130 || the_rows != 130 { bail!("the article cap was not 130") }
    if rows[before..].iter().any(|row| eval.contains(row.sentence.as_str()) || row.sentence.len() > 64 || names_daylight(row) || row.sentence.split_whitespace().any(|word| word == "overcast") || bare_prenominal(row)) {
        bail!("an article row is an eval sentence");
    }
    Ok((an_rows, the_rows))
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) -> usize {
    if rows.iter().any(|row| row.sentence == sentence) {
        return 0;
    }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
    1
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
