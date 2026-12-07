//! v0.10.139. The installed reader is not trained.
//! The mass suite is a regression check, not a generalization holdout.
//! A new holdout prints every role row. No sentence is selected. Step 4 is not closed.

use crate::ablate::FRESH;
use crate::budget::holdout;
use crate::compiler::{checkpoint_layout, trained_sentences};
use crate::cross::wide;
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{lesson, HELD};
use crate::paired::RESERVED;
use crate::route::{live_rows, seated, ServeMode, OWN_FILE};
use crate::spread::uses_content;
use anyhow::{bail, Result};
use std::path::Path;

const LEDGER: &str = "maslow_v01139_ledger.json";
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const ROLES: [&str; 5] = ["operation", "entity", "row2", "context", "outcome"];
const COLORS: [&str; 8] = ["white", "black", "blue", "green", "yellow", "gray", "dark", "orange"];

struct Recorded {
    sentence: &'static str,
    sum_operation: &'static str,
    mean_operation: &'static str,
    sum: &'static str,
    mean: &'static str,
}

const REGRESSION: &[Recorded] = &[
    Recorded { sentence: "addax is white at coulee", sum_operation: "white", mean_operation: "white", sum: "addax|coulee||white", mean: "addax|coulee||white" },
    Recorded { sentence: "bongo is green at playa", sum_operation: "green", mean_operation: "green", sum: "bongo|playa||green", mean: "bongo|playa||green" },
    Recorded { sentence: "duiker is orange at sabkha", sum_operation: "orange", mean_operation: "orange", sum: "duiker|sabkha||orange", mean: "duiker|sabkha||orange" },
    Recorded { sentence: "nilgai is yellow at jebel", sum_operation: "nilgai", mean_operation: "nilgai", sum: "nilgai|jebel||yellow", mean: "nilgai|jebel||yellow" },
    Recorded { sentence: "dibatag is not gray at veld", sum_operation: "is", mean_operation: "is", sum: "dibatag|veld|is|is", mean: "dibatag|veld|is|is" },
    Recorded { sentence: "blesbok is not dark at scarp", sum_operation: "blesbok", mean_operation: "is", sum: "blesbok|scarp||is", mean: "blesbok|scarp|is|is" },
    Recorded { sentence: "gemsbok is not orange at arroyo", sum_operation: "gemsbok", mean_operation: "is", sum: "gemsbok|at||arroyo", mean: "gemsbok|at|is|is" },
    Recorded { sentence: "nilgai is not yellow at jebel", sum_operation: "not", mean_operation: "not", sum: "nilgai|at|is not|jebel", mean: "nilgai|at|is not|jebel" },
    Recorded { sentence: "duiker is not orange at sabkha", sum_operation: "not", mean_operation: "not", sum: "duiker|at|is not|duiker", mean: "duiker|at|is not|duiker" },
    Recorded { sentence: "lechwe is not green at yardang", sum_operation: "not", mean_operation: "not", sum: "lechwe|yardang|is not|lechwe", mean: "lechwe|yardang|is not|lechwe" },
    Recorded { sentence: "hirola is not yellow at barchan", sum_operation: "not", mean_operation: "not", sum: "hirola|at|is not|yellow", mean: "hirola|at|is not|yellow" },
];

struct Item {
    cell: &'static str,
    entity: &'static str,
    color: &'static str,
    place: &'static str,
    negative: bool,
}

const HOLDOUT: &[Item] = &[
    Item { cell: "position-early", entity: "mara", color: "gray", place: "saltflat", negative: false },
    Item { cell: "position-early", entity: "dama", color: "gray", place: "mudflats", negative: false },
    Item { cell: "position-early", entity: "pudu", color: "gray", place: "lavaflow", negative: false },
    Item { cell: "position-early", entity: "anoa", color: "gray", place: "rockfall", negative: false },
    Item { cell: "position-late", entity: "mandrill", color: "gray", place: "maar", negative: false },
    Item { cell: "position-late", entity: "capybara", color: "gray", place: "sker", negative: false },
    Item { cell: "position-late", entity: "bushbaby", color: "gray", place: "kern", negative: false },
    Item { cell: "position-late", entity: "chipmunk", color: "gray", place: "coom", negative: false },
    Item { cell: "length-4", entity: "serow", color: "blue", place: "salar", negative: false },
    Item { cell: "length-4", entity: "takin", color: "dark", place: "chott", negative: false },
    Item { cell: "length-4", entity: "gayal", color: "blue", place: "takyr", negative: false },
    Item { cell: "length-4", entity: "chiru", color: "dark", place: "kavir", negative: false },
    Item { cell: "length-6", entity: "kiang", color: "orange", place: "dasht", negative: false },
    Item { cell: "length-6", entity: "potto", color: "yellow", place: "dambo", negative: false },
    Item { cell: "length-6", entity: "indri", color: "orange", place: "mbuga", negative: false },
    Item { cell: "length-6", entity: "loris", color: "yellow", place: "pahoe", negative: false },
    Item { cell: "polarity-is", entity: "dhole", color: "black", place: "qanat", negative: false },
    Item { cell: "polarity-not", entity: "dhole", color: "black", place: "qanat", negative: true },
    Item { cell: "polarity-is", entity: "zoril", color: "black", place: "hofuf", negative: false },
    Item { cell: "polarity-not", entity: "zoril", color: "black", place: "hofuf", negative: true },
    Item { cell: "polarity-is", entity: "ratel", color: "black", place: "tabuk", negative: false },
    Item { cell: "polarity-not", entity: "ratel", color: "black", place: "tabuk", negative: true },
    Item { cell: "polarity-is", entity: "coypu", color: "black", place: "aqaba", negative: false },
    Item { cell: "polarity-not", entity: "coypu", color: "black", place: "aqaba", negative: true },
];

const MASS_WORDS: &[&str] = &[
    "goral", "donga", "kulan", "esker", "urial", "ghyll", "tahr", "hamada", "nilgai", "jebel", "puku", "oxbow", "eland", "pingo", "duiker", "sabkha", "impala", "cuesta", "topi", "bajada", "beisa", "kopje", "lechwe", "yardang", "hirola", "barchan", "dibatag", "veld", "blesbok", "scarp", "gemsbok", "arroyo",
    "addax", "coulee", "bongo", "playa", "quoll", "voel", "hyrax", "shingle", "serval", "erg", "nyala", "nullah", "civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "ridge",
];

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01139_rows");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== ROWS v0.10.139 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Mass is a regression check. The holdout is new. No sentence is selected.");
    println!("route paraphrase not scored. the original twenty are not this measurement.");
    let read = spawn(&exe, &root, "rows-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("regression held true.")
        || !read.contains("holdout is not the mass suite.")
        || !read.contains("admitted 0.")
        || !read.contains("clash not applied.")
        || !read.contains("serve called false.")
        || !read.contains("suite is not a phase 1 sentence.")
        || !read.contains("no sentence selected.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the rows read held.")
    {
        bail!("rows read did not hold")
    }
    let reload = spawn(&exe, &root, "rows-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("admitted 0.")
        || !reload.contains("PASS: the rows reload held.")
    {
        bail!("rows reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("field rows recorded. phase 1 not closed. phase 2 not run. phase 3 not run. step 4 closed false.");
    println!("PASS: the rows protocol held. A distribution is not a selected sentence.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("mass suite is regression. mass suite is not the holdout.");
    let mut session = Session::blank();
    for row in REGRESSION {
        let turn = read_one(&mut session, &path, mode, "regression", "recorded", row.sentence)?;
        let sum_operation = winner(&turn.rows[0], false);
        let mean_operation = winner(&turn.rows[0], true);
        let operation_match = sum_operation == row.sum_operation && mean_operation == row.mean_operation;
        let fields_match = turn.sum == row.sum && turn.mean == row.mean;
        println!("regression `{sentence}` operation match {operation_match}. fields match {fields_match}.", sentence = row.sentence);
        if !operation_match || !fields_match {
            bail!("the mass regression moved");
        }
    }
    println!("regression held true. regression sentences {}.", REGRESSION.len());
    let mut cells: Vec<(&str, Tally)> = ["position-early", "position-late", "length-4", "length-6", "polarity-is", "polarity-not"].into_iter().map(|cell| (cell, Tally::default())).collect();
    let mut classes = [0usize; 32];
    let mut miss_length = [0usize; 2];
    let mut miss_byte = [0usize; 2];
    let mut miss_count = [0usize; 2];
    let mut hit_length = [0usize; 2];
    let mut hit_byte = [0usize; 2];
    let mut hit_count = [0usize; 2];
    for item in HOLDOUT {
        let sentence = item.sentence();
        let turn = read_one(&mut session, &path, mode, "holdout", item.cell, &sentence)?;
        let spans = word_spans(&sentence);
        println!("bytes {}.", spans.iter().map(|(word, start, len)| format!("{word} {start} {len}")).collect::<Vec<_>>().join(" "));
        let intended = [item.operation(), item.entity, "", item.place, item.color];
        let mut winners = Vec::new();
        for (index, role) in ROLES.iter().enumerate() {
            let sum_word = winner(&turn.rows[index], false);
            let mean_word = winner(&turn.rows[index], true);
            winners.push((sum_word.to_string(), mean_word.to_string()));
            if *role == "row2" {
                continue;
            }
            let sum_hit = sum_word == intended[index];
            let mean_hit = mean_word == intended[index];
            println!("hit {role} sum {sum_hit}. hit {role} mean {mean_hit}.");
            if let Some(tally) = cells.iter_mut().find(|entry| entry.0 == item.cell) {
                tally.1.add(index, sum_hit, mean_hit, &sentence, sum_word, mean_word);
            }
            note_class(&mut classes, index, false, class_of(sum_word));
            note_class(&mut classes, index, true, class_of(mean_word));
        }
        for (pooling, word) in [winners[0].0.as_str(), winners[0].1.as_str()].into_iter().enumerate() {
            let (start, len) = spans.iter().find(|span| span.0 == word).map(|span| (span.1, span.2)).unwrap_or((0, 0));
            let hit = word == item.operation();
            if hit {
                hit_count[pooling] += 1;
                hit_length[pooling] += len;
                hit_byte[pooling] += start;
            } else {
                miss_count[pooling] += 1;
                miss_length[pooling] += len;
                miss_byte[pooling] += start;
            }
        }
        println!("winner operation sum {} mean {}. winner entity sum {} mean {}. winner context sum {} mean {}. winner outcome sum {} mean {}. winner row2 sum {} mean {}.", winners[0].0, winners[0].1, winners[1].0, winners[1].1, winners[3].0, winners[3].1, winners[4].0, winners[4].1, winners[2].0, winners[2].1);
    }
    println!("holdout sentences {}.", HOLDOUT.len());
    for (cell, tally) in &cells {
        println!("cell {cell} sentences {}. operation hit sum {} mean {}. entity hit sum {} mean {}. context hit sum {} mean {}. outcome hit sum {} mean {}. negative mean relation is {}. negative sum relation is {}. relation empty sum {} mean {}.", tally.n, tally.op_sum, tally.op_mean, tally.ent_sum, tally.ent_mean, tally.ctx_sum, tally.ctx_mean, tally.out_sum, tally.out_mean, tally.mean_false_is, tally.sum_false_is, tally.sum_empty, tally.mean_empty);
    }
    for (role_index, role) in [0usize, 1, 3, 4].into_iter().zip(["operation", "entity", "context", "outcome"]) {
        for (mean, pooling) in [false, true].into_iter().zip(["sum", "mean"]) {
            let counts: Vec<String> = ["new", "color", "copula", "preposition"].iter().enumerate().map(|(class_index, name)| format!("{name} {}", classes[class_slot(role_index, mean, class_index)])).collect();
            println!("winner class {role} {pooling} {}.", counts.join(" "));
        }
    }
    println!("operation hit sum count {} length sum {} byte sum {}. operation miss sum count {} length sum {} byte sum {}.", hit_count[0], hit_length[0], hit_byte[0], miss_count[0], miss_length[0], miss_byte[0]);
    println!("operation hit mean count {} length sum {} byte sum {}. operation miss mean count {} length sum {} byte sum {}.", hit_count[1], hit_length[1], hit_byte[1], miss_count[1], miss_length[1], miss_byte[1]);
    println!("vocabulary class is the winner word. a frozen file does not change when a word is repeated. repetition is not a diversity treatment.");
    println!("holdout is not the mass suite. no sentence selected.");
    println!("admitted 0. clash not applied. serve called false.");
    println!("suite is not a phase 1 sentence. phase 1 not closed. phase 2 not run. phase 3 not run.");
    println!("reader released true. step 4 closed false.");
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the rows read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    if !session.neural_facts().is_empty() { bail!("a score stored a fact") }
    println!("admitted 0. clash not applied. reader opened false.");
    println!("phase 1 not closed. phase 2 not run. phase 3 not run.");
    println!("step 4 closed false.");
    println!("PASS: the rows reload held.");
    Ok(())
}

struct ReadTurn {
    sum: String,
    mean: String,
    rows: Vec<Vec<(String, f32, f32)>>,
}

fn read_one(session: &mut Session, path: &Path, mode: ServeMode, arm: &str, cell: &str, sentence: &str) -> Result<ReadTurn> {
    let turn = live_rows(session, path, mode, sentence)?;
    if turn.route != "neural" { bail!("the frame path answered `{sentence}`") }
    if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    if turn.rows.len() != 5 { bail!("a role row is missing") }
    let sum_operation = winner(&turn.rows[0], false);
    let mean_operation = winner(&turn.rows[0], true);
    let sum_relation = relation_of(sum_operation);
    let mean_relation = relation_of(mean_operation);
    let sum_entity = winner(&turn.rows[1], false);
    let mean_entity = winner(&turn.rows[1], true);
    let sum_context = winner(&turn.rows[3], false);
    let mean_context = winner(&turn.rows[3], true);
    let sum_outcome = winner(&turn.rows[4], false);
    let mean_outcome = winner(&turn.rows[4], true);
    let sum = format!("{sum_entity}|{sum_context}|{sum_relation}|{sum_outcome}");
    let mean = format!("{mean_entity}|{mean_context}|{mean_relation}|{mean_outcome}");
    if sum != turn.sum || mean != turn.mean { bail!("the row masses do not match the decoder") }
    println!("rows `{sentence}` arm {arm} cell {cell} sum {} mean {}.", turn.sum, turn.mean);
    for (index, role) in ROLES.iter().enumerate() {
        println!("role {role} sum {}.", scores(&turn.rows[index], false));
        println!("role {role} mean {}.", scores(&turn.rows[index], true));
    }
    println!("forwards {}.", turn.forwards);
    Ok(ReadTurn { sum, mean, rows: turn.rows })
}

#[derive(Default)]
struct Tally {
    n: usize,
    op_sum: usize,
    op_mean: usize,
    ent_sum: usize,
    ent_mean: usize,
    ctx_sum: usize,
    ctx_mean: usize,
    out_sum: usize,
    out_mean: usize,
    mean_false_is: usize,
    sum_false_is: usize,
    sum_empty: usize,
    mean_empty: usize,
}

impl Tally {
    fn add(&mut self, role: usize, sum_hit: bool, mean_hit: bool, sentence: &str, sum_word: &str, mean_word: &str) {
        if role == 0 {
            self.n += 1;
            if sum_hit { self.op_sum += 1; }
            if mean_hit { self.op_mean += 1; }
            if sentence.contains(" is not ") && sum_word == "is" { self.sum_false_is += 1; }
            if sentence.contains(" is not ") && mean_word == "is" { self.mean_false_is += 1; }
            if sum_word != "is" && sum_word != "not" { self.sum_empty += 1; }
            if mean_word != "is" && mean_word != "not" { self.mean_empty += 1; }
        } else if role == 1 {
            if sum_hit { self.ent_sum += 1; }
            if mean_hit { self.ent_mean += 1; }
        } else if role == 3 {
            if sum_hit { self.ctx_sum += 1; }
            if mean_hit { self.ctx_mean += 1; }
        } else if role == 4 {
            if sum_hit { self.out_sum += 1; }
            if mean_hit { self.out_mean += 1; }
        }
    }
}

fn note_class(classes: &mut [usize; 32], role: usize, mean: bool, class_index: usize) {
    classes[class_slot(role, mean, class_index)] += 1;
}

fn class_slot(role: usize, mean: bool, class_index: usize) -> usize {
    let role_slot = match role {
        0 => 0,
        1 => 1,
        3 => 2,
        4 => 3,
        _ => 0,
    };
    ((role_slot * 2) + usize::from(mean)) * 4 + class_index
}

fn class_of(word: &str) -> usize {
    if word == "is" || word == "not" { 2 } else if word == "at" { 3 } else if COLORS.contains(&word) { 1 } else { 0 }
}

fn relation_of(operation: &str) -> &'static str {
    if operation == "not" { "is not" } else if operation == "is" { "is" } else { "" }
}

fn winner(masses: &[(String, f32, f32)], mean: bool) -> &str {
    let mut best = "";
    let mut score = f32::NEG_INFINITY;
    for (word, sum, mean_score) in masses {
        let value = if mean { *mean_score } else { *sum };
        if value > score {
            score = value;
            best = word;
        }
    }
    best
}

fn scores(masses: &[(String, f32, f32)], mean: bool) -> String {
    masses.iter().map(|(word, sum, mean_score)| format!("{word} {:.4}", if mean { mean_score } else { sum })).collect::<Vec<_>>().join(" ")
}

fn word_spans(sentence: &str) -> Vec<(String, usize, usize)> {
    let bytes = sentence.as_bytes();
    let mut start = 0usize;
    let mut spans = Vec::new();
    while start < bytes.len() {
        while start < bytes.len() && bytes[start] == b' ' { start += 1; }
        if start >= bytes.len() { break; }
        let mut end = start;
        while end < bytes.len() && bytes[end] != b' ' { end += 1; }
        spans.push((sentence[start..end].to_string(), start, end - start));
        start = end;
    }
    spans
}

impl Item {
    fn sentence(&self) -> String {
        if self.negative { format!("{} is not {} at {}", self.entity, self.color, self.place) } else { format!("{} is {} at {}", self.entity, self.color, self.place) }
    }

    fn operation(&self) -> &'static str {
        if self.negative { "not" } else { "is" }
    }
}

fn guard() -> Result<()> {
    if REGRESSION.len() != 11 { bail!("the regression moved") }
    if HOLDOUT.len() != 24 { bail!("the holdout moved") }
    if HOLDOUT.iter().any(|item| REGRESSION.iter().any(|row| row.sentence == item.sentence())) { bail!("the holdout copies a regression sentence") }
    let mut names = std::collections::BTreeSet::new();
    let mut early = 0usize;
    let mut late = 0usize;
    for item in HOLDOUT {
        let sentence = item.sentence();
        if sentence.len() > 32 { bail!("a holdout sentence does not fit the window") }
        if structurally_parsed(&sentence) { bail!("the parser reads a holdout sentence") }
        if !COLORS.contains(&item.color) { bail!("a holdout color is outside the closed family") }
        let spans = word_spans(&sentence);
        let color = spans.iter().find(|span| span.0 == item.color).ok_or_else(|| anyhow::anyhow!("the color is missing"))?;
        if item.cell == "position-early" && (item.entity.len() != 4 || item.place.len() != 8 || color.1 != 8) { bail!("an early color moved") }
        if item.cell == "position-late" && (item.entity.len() != 8 || item.place.len() != 4 || color.1 != 12) { bail!("a late color moved") }
        if item.cell.starts_with("length-") && (item.entity.len() != 5 || item.place.len() != 5 || color.1 != 9) { bail!("a length sentence moved") }
        if item.cell == "length-4" && item.color.len() != 4 { bail!("a short color moved") }
        if item.cell == "length-6" && item.color.len() != 6 { bail!("a long color moved") }
        if item.cell == "polarity-is" && color.1 != 9 { bail!("an affirmative color moved") }
        if item.cell == "polarity-not" && color.1 != 13 { bail!("a negative color moved") }
        if item.cell == "position-early" { early += 1; }
        if item.cell == "position-late" { late += 1; }
        for word in [item.entity, item.place] {
            if item.negative {
                if !names.contains(word) { bail!("{word} has no affirmative pair") }
            } else if !names.insert(word) {
                bail!("{word} repeated")
            }
            if MASS_WORDS.contains(&word) { bail!("{word} is in the mass suite") }
            if uses_content(word) { bail!("{word} is in the spread lesson") }
            if HELD.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the held eight") }
            if FRESH.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the fresh eight") }
            if UNTOUCHED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the untouched eight") }
            if RESERVED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the reserved eight") }
            if wide().iter().chain(holdout().iter()).any(|held| held.entity == word || held.context == word) { bail!("{word} is in the wide set") }
            if lesson()?.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the own lesson") }
            if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
        }
    }
    if early != 4 || late != 4 { bail!("the position cells are not balanced") }
    if HOLDOUT.iter().filter(|item| item.cell == "polarity-not").count() != 4 { bail!("the polarity cell moved") }
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_holdout_is_not_the_mass_suite() {
        guard().unwrap();
        assert!(FROZEN.contains("steps 0."));
        assert_eq!(class_of("gray"), 1);
        assert_eq!(class_of("is"), 2);
        assert_eq!(class_of("at"), 3);
        assert_eq!(class_of("mara"), 0);
        let tied = vec![("is".into(), 0.2, 0.2), ("gray".into(), 0.2, 0.4)];
        assert_eq!(winner(&tied, false), "is");
        assert_eq!(winner(&tied, true), "gray");
    }
}
