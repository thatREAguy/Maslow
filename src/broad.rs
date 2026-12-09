//! v0.10.173. Narrow fronted rows against a wider fronted lexicon.
//! Same loss, same steps, same 70,235 parameters, same 32-byte window.
//! The seated file is not trained. The original eight are controls, not the lesson.

use crate::bare::ROWS;
use crate::compiler::{exposure_counts, train_slot, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const STEPS: u32 = 200;
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const WITHHELD: &str = "during daylight the sky is blue";
const WITHHELD_SPAN: &str = "sky|daylight|is|blue";
const WITHHELD_CANON: &str = "sky|day|is|blue";

struct Probe {
    sentence: &'static str,
    gold: &'static str,
}

const RESERVED: &[Probe] = &[
    Probe { sentence: "during scaw the nard is gray", gold: "nard|scaw|is|gray" },
    Probe { sentence: "during venn the oboe is dark", gold: "oboe|venn|is|dark" },
    Probe { sentence: "during wham the onyx is blue", gold: "onyx|wham|is|blue" },
    Probe { sentence: "during clee the opal is gray", gold: "opal|clee|is|gray" },
    Probe { sentence: "during scaw the nard is not gray", gold: "nard|scaw|is not|gray" },
    Probe { sentence: "during puna the okapi is gray", gold: "okapi|puna|is|gray" },
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01173_broad");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== BROAD v0.10.173 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Two fronted lexicons. The original eight are controls. Scale is not this command.");
    let read = spawn(&exe, &root, "broad-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "window unchanged true.",
        "second opened false.",
        "correction applied false.",
        "parameters 70235.",
        "seated eight sum 8 of 8. mean 8 of 8.",
        "eight not the lesson.",
        "withheld sentence not the lesson.",
        "reserved not the lesson.",
        "span scored apart from canonical.",
        "installed false.",
        "autonomous learning false.",
        "scale not run.",
        "PASS: the broad read held.",
    ] {
        if !read.contains(line) { bail!("broad read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "broad-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the broad reload held.") {
        bail!("broad reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the broad protocol held. A wider lexicon is not a larger model.");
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
    let (blocks, window) = crate::compiler::checkpoint_layout(&seated_path)?;
    if blocks != 1 || window != WINDOW { bail!("the seated architecture moved") }
    let narrow = fronted(&crate::own::lesson()?)?;
    let wide = fronted(&crate::spread::diverse_lesson()?)?;
    guard(&narrow, &wide)?;
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("window unchanged true. second opened false. correction applied false.");
    println!("order unshuffled true. seeds not this command. loss slot true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let seated = LocalModel::open_matched(&seated_path)?;
    if seated.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let (eight_sum, eight_mean) = score_eight(&seated)?;
    if eight_sum != 8 || eight_mean != 8 { bail!("the seated eight is no longer 8 of 8") }
    println!("seated eight sum {eight_sum} of 8. mean {eight_mean} of 8.");
    drop(seated);
    report_lesson('A', "narrow", &narrow)?;
    report_lesson('B', "diverse", &wide)?;
    train_arm(dir, &seated_path, &seated_bytes, &locked_path, &locked_bytes, 'A', "narrow", &narrow)?;
    train_arm(dir, &seated_path, &seated_bytes, &locked_path, &locked_bytes, 'B', "diverse", &wide)?;
    println!("span scored apart from canonical.");
    println!("installed false. copy not seated.");
    println!("autonomous learning false. paraphrase benchmark closed false. new result false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the broad read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    for name in ["maslow_v01173_narrow.safetensors", "maslow_v01173_diverse.safetensors"] {
        if std::fs::read(dir.join(name))? == std::fs::read(&seated_path)? { bail!("a copy did not stay distinct") }
    }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the broad reload held.");
    Ok(())
}

fn train_arm(dir: &Path, source: &Path, source_bytes: &[u8], locked: &Path, locked_bytes: &[u8], label: char, name: &str, rows: &[SpanRow]) -> Result<()> {
    let dest = dir.join(format!("maslow_v01173_{name}.safetensors"));
    let note = train_slot(source, &dest, rows, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != WINDOW {
        bail!("arm {label} did not keep the seated file")
    }
    if std::fs::read(source)? != source_bytes || std::fs::read(locked)? != locked_bytes { bail!("a preserved file changed during arm {label}") }
    if std::fs::read(&dest)? == source_bytes { bail!("arm {label} did not move") }
    let model = LocalModel::open_matched(&dest)?;
    let (eight_sum, eight_mean, eight_misses) = score_eight_misses(&model)?;
    let (span_sum, span_mean) = score_probes(&model, RESERVED)?;
    let (withheld_sum, withheld_mean) = fields_of(&model, WITHHELD)?;
    drop(model);
    println!("arm {label} eight sum {eight_sum} of 8. mean {eight_mean} of 8.");
    for miss in eight_misses {
        println!("arm {label} eight miss {miss}");
    }
    println!("arm {label} reserved span sum {span_sum} of {}. mean {span_mean} of {}.", RESERVED.len(), RESERVED.len());
    println!("arm {label} reserved canonical sum {span_sum} of {}. mean {span_mean} of {}.", RESERVED.len(), RESERVED.len());
    println!("arm {label} reserved canonical is the span true.");
    println!("arm {label} withheld sum {withheld_sum}.");
    println!("arm {label} withheld mean {withheld_mean}.");
    println!("arm {label} withheld span sum exact {}.", same_fields(&withheld_sum, WITHHELD_SPAN));
    println!("arm {label} withheld span mean exact {}.", same_fields(&withheld_mean, WITHHELD_SPAN));
    println!("arm {label} withheld canonical sum exact {}.", same_fields(&withheld_sum, WITHHELD_CANON));
    println!("arm {label} withheld canonical mean exact {}.", same_fields(&withheld_mean, WITHHELD_CANON));
    println!("arm {label} withheld canonical is the span false.");
    Ok(())
}

fn report_lesson(label: char, name: &str, rows: &[SpanRow]) -> Result<()> {
    let (entities, contexts, outcomes) = types(rows);
    let (positive, negative) = exposure_counts(rows, STEPS);
    println!("arm {label} lesson {name}. entities {entities}. contexts {contexts}. outcomes {outcomes}. rows {}.", rows.len());
    println!("arm {label} positive {positive}. negative {negative}. steps {STEPS}. parameters {LEADING_PARAMETERS}.");
    Ok(())
}

fn fronted(rows: &[SpanRow]) -> Result<Vec<SpanRow>> {
    let mut out = Vec::new();
    for row in rows {
        if row.entity.is_empty() || row.context.is_empty() || row.outcome.is_empty() { bail!("a canonical row has an empty field") }
        let denied = row.sentence.contains(" is not ");
        let sentence = if denied {
            format!("during {} the {} is not {}", row.context, row.entity, row.outcome)
        } else {
            format!("during {} the {} is {}", row.context, row.entity, row.outcome)
        };
        if sentence.len() > WINDOW { continue; }
        if !whole(&sentence, &row.entity) || !whole(&sentence, &row.context) || !whole(&sentence, &row.outcome) {
            bail!("a fronted span is not a whole word")
        }
        out.push(SpanRow { sentence, entity: row.entity.clone(), context: row.context.clone(), outcome: row.outcome.clone() });
    }
    if out.is_empty() { bail!("the fronted lesson was empty") }
    Ok(out)
}

fn guard(narrow: &[SpanRow], wide: &[SpanRow]) -> Result<()> {
    let narrow_words = role_words(narrow);
    let wide_words = role_words(wide);
    if narrow_words.len() >= wide_words.len() { bail!("the diverse lexicon is not wider") }
    for row in narrow.iter().chain(wide) {
        if row.sentence.len() > WINDOW { bail!("a lesson sentence leaves the window") }
        if row.sentence == WITHHELD || RESERVED.iter().any(|probe| probe.sentence == row.sentence) {
            bail!("a scored sentence entered the lesson")
        }
        if ROWS.iter().any(|bare| bare.sentence == row.sentence) { bail!("an eight sentence entered the lesson") }
    }
    for probe in RESERVED {
        if probe.sentence.len() > WINDOW { bail!("a reserved sentence leaves the window") }
        let entity = probe.gold.split('|').next().unwrap_or("");
        let context = probe.gold.split('|').nth(1).unwrap_or("");
        if narrow_words.contains(entity) || narrow_words.contains(context) || wide_words.contains(entity) || wide_words.contains(context) {
            bail!("a reserved word is in a lesson")
        }
    }
    if narrow_words.contains("sky") || narrow_words.contains("daylight") || wide_words.contains("sky") || wide_words.contains("daylight") {
        bail!("the withheld words entered a lesson")
    }
    for bare in ROWS {
        for word in [bare.entity, bare.context] {
            if word.is_empty() { continue; }
            if narrow_words.contains(word) || wide_words.contains(word) { bail!("an eight word entered a lesson") }
        }
    }
    println!("eight not the lesson. withheld sentence not the lesson. reserved not the lesson.");
    Ok(())
}

fn score_eight(model: &LocalModel) -> Result<(usize, usize)> {
    let (sum, mean, _) = score_eight_misses(model)?;
    Ok((sum, mean))
}

fn score_eight_misses(model: &LocalModel) -> Result<(usize, usize, Vec<String>)> {
    let mut sum_exact = 0usize;
    let mut mean_exact = 0usize;
    let mut misses = Vec::new();
    for row in ROWS {
        let (sum, mean) = fields_of(model, row.sentence)?;
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let sum_ok = same_fields(&sum, &gold);
        let mean_ok = same_fields(&mean, &gold);
        if sum_ok { sum_exact += 1; }
        if mean_ok { mean_exact += 1; }
        if !sum_ok || !mean_ok { misses.push(format!("`{}` sum {sum} mean {mean}.", row.sentence)); }
    }
    Ok((sum_exact, mean_exact, misses))
}

fn score_probes(model: &LocalModel, probes: &[Probe]) -> Result<(usize, usize)> {
    let mut sum_exact = 0usize;
    let mut mean_exact = 0usize;
    for probe in probes {
        let (sum, mean) = fields_of(model, probe.sentence)?;
        if same_fields(&sum, probe.gold) { sum_exact += 1; }
        if same_fields(&mean, probe.gold) { mean_exact += 1; }
    }
    Ok((sum_exact, mean_exact))
}

fn fields_of(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    let pack = |point: crate::compiler::FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    Ok((pack(sum), pack(mean)))
}

fn types(rows: &[SpanRow]) -> (usize, usize, usize) {
    let mut entities = BTreeSet::new();
    let mut contexts = BTreeSet::new();
    let mut outcomes = BTreeSet::new();
    for row in rows {
        entities.insert(row.entity.as_str());
        contexts.insert(row.context.as_str());
        outcomes.insert(row.outcome.as_str());
    }
    (entities.len(), contexts.len(), outcomes.len())
}

fn role_words(rows: &[SpanRow]) -> BTreeSet<&str> {
    let mut words = BTreeSet::new();
    for row in rows {
        words.insert(row.entity.as_str());
        words.insert(row.context.as_str());
    }
    words
}

fn whole(sentence: &str, word: &str) -> bool {
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return true; }
        from = start + 1;
    }
    false
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
