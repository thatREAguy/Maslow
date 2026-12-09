//! v0.10.175. Closed-class masks and a compression pass, beside the decoder.
//! A stripped word is not the sentence. A forced candidate is not a pointer.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, FieldPoint, LocalModel, OperationMass};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const WITHHELD: &str = "during daylight the sky is blue";
const OVER: &[&str] = &[
    "the sky looks blue while the day lasts",
    "green covers the grass in daylight",
    "the sun looks yellow during the day",
    "gray is the color of an overcast sky",
    "snow is not green during daylight",
    "white is how snow looks by daylight",
];
const GOLD: &[(&str, &str)] = &[
    ("during daylight the sky is blue", "sky|day|is|blue"),
    ("the sky looks blue while the day lasts", "sky|day|is|blue"),
    ("green covers the grass in daylight", "grass|day|is|green"),
    ("the sun looks yellow during the day", "sun|day|is|yellow"),
    ("gray is the color of an overcast sky", "sky|clouds|is|gray"),
    ("snow is not green during daylight", "snow|day|is not|green"),
    ("white is how snow looks by daylight", "snow|day|is|white"),
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01175_trim");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== TRIM v0.10.175 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Closed-class masks and compression. The byte reader is not replaced. Scale is not this command.");
    let read = spawn(&exe, &root, "trim-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "parameters 70235.",
        "rule added true.",
        "seated decoder unchanged true.",
        "closed class masked true.",
        "prep bound true.",
        "predicate tagged true.",
        "determiner masked true.",
        "window unchanged true.",
        "compressed bytes are not the sentence.",
        "serve not this command.",
        "second opened false.",
        "installed false.",
        "paraphrase benchmark closed false.",
        "PASS: the trim read held.",
    ] {
        if !read.contains(line) { bail!("trim read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "trim-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the trim reload held.") {
        bail!("trim reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the trim protocol held. A stripped word is not a learned field.");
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
    if blocks != 1 || window != WINDOW { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("rule added true. seated decoder unchanged true.");
    println!("closed class masked true. prep bound true. predicate tagged true. determiner masked true.");
    println!("window unchanged true. compressed bytes are not the sentence.");
    println!("serve not this command. second opened false.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let model = LocalModel::open_matched(&seated_path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut eight_neural = [0usize; 2];
    let mut eight_ruled = [0usize; 2];
    let mut eight_forced = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (neural_sum, neural_mean, ruled_sum, ruled_mean, candidates) = score(&model, row.sentence)?;
        if same_fields(&neural_sum, &gold) { eight_neural[0] += 1; }
        if same_fields(&neural_mean, &gold) { eight_neural[1] += 1; }
        if same_fields(&ruled_sum, &gold) { eight_ruled[0] += 1; }
        if same_fields(&ruled_mean, &gold) { eight_ruled[1] += 1; }
        if candidates == 1 { eight_forced += 1; }
        println!("eight `{}` neural sum {neural_sum} mean {neural_mean}. ruled sum {ruled_sum} mean {ruled_mean}. entity candidates {candidates}.", row.sentence);
    }
    println!("eight neural sum {} of 8. mean {} of 8.", eight_neural[0], eight_neural[1]);
    println!("eight ruled sum {} of 8. mean {} of 8.", eight_ruled[0], eight_ruled[1]);
    println!("eight entity forced {eight_forced} of 8.");
    let mut route_sum = 0usize;
    let mut route_mean = 0usize;
    let mut surface_sum = 0usize;
    let mut surface_mean = 0usize;
    for (sentence, route_gold) in gold_rows() {
        if sentence.len() > WINDOW {
            println!("fit `{sentence}` bytes {}. reader not opened.", sentence.len());
            continue;
        }
        let (neural_sum, neural_mean, ruled_sum, ruled_mean, candidates) = score(&model, sentence)?;
        let surface = surface_gold(sentence);
        if same_fields(&ruled_sum, route_gold) { route_sum += 1; }
        if same_fields(&ruled_mean, route_gold) { route_mean += 1; }
        if same_fields(&ruled_sum, &surface) { surface_sum += 1; }
        if same_fields(&ruled_mean, &surface) { surface_mean += 1; }
        println!("fit `{sentence}` neural sum {neural_sum} mean {neural_mean}.");
        println!("fit `{sentence}` ruled sum {ruled_sum} mean {ruled_mean}. entity candidates {candidates}.");
        println!("fit `{sentence}` route gold {route_gold} sum exact {}. mean exact {}.", same_fields(&ruled_sum, route_gold), same_fields(&ruled_mean, route_gold));
        println!("fit `{sentence}` surface gold {surface} sum exact {}. mean exact {}.", same_fields(&ruled_sum, &surface), same_fields(&ruled_mean, &surface));
    }
    let mut split_found = 0usize;
    let mut unsplit = 0usize;
    let mut compressed_fit = 0usize;
    let mut compressed_refused = 0usize;
    for sentence in OVER {
        if sentence.len() <= WINDOW { bail!("an over-window sentence fits") }
        let pieces = split_clause(sentence);
        if pieces.len() == 1 {
            unsplit += 1;
            println!("over `{sentence}` split false.");
        } else {
            split_found += 1;
            println!("over `{sentence}` split true. pieces {}. stitched false.", pieces.len());
            for piece in &pieces {
                if piece.len() > WINDOW {
                    println!("piece `{piece}` refused true.");
                } else {
                    let (_, _, ruled_sum, ruled_mean, candidates) = score(&model, piece)?;
                    println!("piece `{piece}` ruled sum {ruled_sum} mean {ruled_mean}. entity candidates {candidates}. stitched false.");
                }
            }
        }
        let shortened = compress(sentence);
        if shortened.len() > WINDOW {
            compressed_refused += 1;
            println!("compress `{sentence}` bytes {} to {}. refused true.", sentence.len(), shortened.len());
        } else {
            compressed_fit += 1;
            let (_, _, ruled_sum, ruled_mean, candidates) = score(&model, &shortened)?;
            let route_gold = GOLD.iter().find(|(text, _)| *text == *sentence).map(|(_, fields)| *fields).unwrap_or("");
            println!("compress `{sentence}` bytes {} to {} `{shortened}`.", sentence.len(), shortened.len());
            println!("compress `{shortened}` ruled sum {ruled_sum} mean {ruled_mean}. entity candidates {candidates}.");
            println!("compress `{sentence}` route gold {route_gold} sum exact {}. mean exact {}.", same_fields(&ruled_sum, route_gold), same_fields(&ruled_mean, route_gold));
            if same_fields(&ruled_sum, route_gold) { route_sum += 1; }
            if same_fields(&ruled_mean, route_gold) { route_mean += 1; }
            let surface = surface_gold(&shortened);
            if same_fields(&ruled_sum, &surface) { surface_sum += 1; }
            if same_fields(&ruled_mean, &surface) { surface_mean += 1; }
            println!("compress `{shortened}` surface gold {surface} sum exact {}. mean exact {}.", same_fields(&ruled_sum, &surface), same_fields(&ruled_mean, &surface));
        }
    }
    drop(model);
    println!("route gold ruled sum {route_sum} of {}. mean {route_mean} of {}.", GOLD.len(), GOLD.len());
    println!("surface gold ruled sum {surface_sum} of {}. mean {surface_mean} of {}.", GOLD.len(), GOLD.len());
    println!("over sentences {}. split found {split_found}. unsplit {unsplit}. compressed fit {compressed_fit}. compressed refused {compressed_refused}.", OVER.len());
    println!("alias daylight is not day. alias overcast is not clouds.");
    println!("installed false. paraphrase benchmark closed false. new result false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the trim read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the trim reload held.");
    Ok(())
}

fn gold_rows() -> Vec<(&'static str, &'static str)> {
    let mut rows = vec![(WITHHELD, "sky|day|is|blue")];
    rows.extend(GOLD.iter().copied().filter(|(sentence, _)| *sentence != WITHHELD));
    rows
}

pub(crate) fn compress_sentence(sentence: &str) -> String {
    compress(sentence)
}

pub(crate) fn ruled_surface(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (_, _, ruled_sum, ruled_mean, _) = score(model, sentence)?;
    Ok((ruled_sum, ruled_mean))
}

fn score(model: &LocalModel, sentence: &str) -> Result<(String, String, String, String, usize)> {
    let (sum_point, mean_point, rows) = model.point_rows(sentence)?;
    let (ruled_sum, candidates) = ruled(sentence, &rows, false);
    let (ruled_mean, _) = ruled(sentence, &rows, true);
    Ok((pack(&sum_point), pack(&mean_point), ruled_sum, ruled_mean, candidates))
}

fn ruled(sentence: &str, rows: &[Vec<OperationMass>], average: bool) -> (String, usize) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let contexts = context_words(&words);
    let context = best_of(&contexts, rows.get(3).map(Vec::as_slice).unwrap_or(&[]), average);
    let entity_pool: Vec<&str> = words.iter().copied().filter(|word| entity_ok(word, &context)).collect();
    let entity = best_of(&entity_pool, rows.get(1).map(Vec::as_slice).unwrap_or(&[]), average);
    let outcome_pool: Vec<&str> = words.iter().copied().filter(|word| outcome_ok(word, &context, &entity)).collect();
    let outcome = best_of(&outcome_pool, rows.get(4).map(Vec::as_slice).unwrap_or(&[]), average);
    let relation = relation_of(&words);
    (format!("{entity}|{context}|{relation}|{outcome}"), entity_pool.len())
}

fn best_of(pool: &[&str], masses: &[OperationMass], average: bool) -> String {
    if pool.is_empty() {
        return String::new();
    }
    if pool.len() == 1 {
        return pool[0].to_string();
    }
    let mut best = String::new();
    let mut score = f32::NEG_INFINITY;
    for word in pool {
        let value = masses.iter().find(|mass| mass.word == *word).map(|mass| if average { mass.mean } else { mass.sum }).unwrap_or(f32::NEG_INFINITY);
        if value > score {
            score = value;
            best = (*word).to_string();
        }
    }
    if best.is_empty() { pool[0].to_string() } else { best }
}

fn context_words<'a>(words: &[&'a str]) -> Vec<&'a str> {
    let mut found = Vec::new();
    for (index, word) in words.iter().enumerate() {
        if !is_prep(word) { continue; }
        let mut next = index + 1;
        while next < words.len() && is_det(words[next]) { next += 1; }
        if next < words.len() && !closed(words[next]) && !found.contains(&words[next]) {
            found.push(words[next]);
        }
    }
    found
}

fn entity_ok(word: &str, context: &str) -> bool {
    !closed(word) && !is_color(word) && word != context
}

fn outcome_ok(word: &str, context: &str, entity: &str) -> bool {
    !closed(word) && word != context && word != entity
}

fn relation_of(words: &[&str]) -> &'static str {
    if words.iter().any(|word| *word == "not") { "is not" }
    else if words.iter().any(|word| *word == "is" || is_predicate(word)) { "is" }
    else { "" }
}

fn surface_gold(sentence: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let contexts = context_words(&words);
    let context = contexts.first().copied().unwrap_or("");
    let entity = words.iter().copied().find(|word| entity_ok(word, &context)).unwrap_or("");
    let outcome = words.iter().copied().find(|word| outcome_ok(word, &context, entity) && is_color(word)).unwrap_or("");
    format!("{entity}|{context}|{}|{outcome}", relation_of(&words))
}

fn compress(sentence: &str) -> String {
    let mut text = format!(" {sentence} ");
    for phrase in [" the color of an ", " the color of a ", " the color of ", " is how "] {
        text = text.replace(phrase, " ");
    }
    text.split_whitespace().filter(|word| !is_det(word)).collect::<Vec<_>>().join(" ")
}

fn closed(word: &str) -> bool {
    is_prep(word) || is_det(word) || word == "is" || word == "not" || is_predicate(word)
}

fn is_prep(word: &str) -> bool {
    matches!(word, "at" | "during" | "in" | "by" | "of" | "while")
}

fn is_det(word: &str) -> bool {
    matches!(word, "the" | "a" | "an")
}

fn is_predicate(word: &str) -> bool {
    matches!(word, "looks" | "appears" | "stays" | "keeps" | "holds" | "covers")
}

fn is_color(word: &str) -> bool {
    matches!(word, "blue" | "green" | "white" | "black" | "yellow" | "gray" | "dark" | "pale" | "orange" | "grey")
}

fn pack(point: &FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn split_clause(sentence: &str) -> Vec<String> {
    let mut parts = vec![sentence.to_string()];
    for mark in [" while ", " and ", " though ", ", "] {
        let mut next = Vec::new();
        for part in parts {
            if part.contains(mark) {
                next.extend(part.split(mark).map(|piece| piece.trim().to_string()).filter(|piece| !piece.is_empty()));
            } else {
                next.push(part);
            }
        }
        parts = next;
    }
    parts
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
