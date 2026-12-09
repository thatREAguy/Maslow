//! v0.10.172. Span-targeted rows for a fronted context.
//! The eval sentence is not a lesson row. The copy is not installed.
//! This is the old lesson protocol. It is not autonomous learning.

use crate::compiler::{checkpoint_layout, train_slot, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const STEPS: u32 = 200;
const COPY: &str = "maslow_v01172_front.safetensors";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const WITHHELD: &str = "during daylight the sky is blue";
const WITHHELD_SPAN: &str = "sky|daylight|is|blue";
const WITHHELD_ROUTE: &str = "sky|day|is|blue";
const KNOWN: &str = "chert is gray";
const KNOWN_GOLD: &str = "chert||is|gray";
const HOLDOUT: &str = "during puna the okapi is gray";
const HOLDOUT_GOLD: &str = "okapi|puna|is|gray";

const ROUTE_TWENTY: &[&str] = &[
    "during daylight the sky is blue",
    "the sky looks blue while the day lasts",
    "grass looks green during the day",
    "green covers the grass in daylight",
    "snow looks white during the day",
    "the daylight snow is white",
    "the sun looks yellow during the day",
    "daylight makes the sun yellow",
    "the sky looks dark at night",
    "night makes the sky dark",
    "an overcast sky looks gray",
    "gray is the color of an overcast sky",
    "snow is not green during daylight",
    "daylight snow is not green",
    "the day sky is not gray",
    "daylight sky is not gray",
    "grass is not blue during the day",
    "daylight grass is not blue",
    "the night sky appears dark",
    "white is how snow looks by daylight",
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01172_front");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== FRONT v0.10.172 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Span targets for a fronted context. The eval sentence is not a lesson row. Scale is not this command.");
    let read = spawn(&exe, &root, "front-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "window unchanged true.",
        "second opened false.",
        "old lesson protocol true.",
        "labeled rows true.",
        "span target true.",
        "documents not the lesson.",
        "withheld sentence not the lesson.",
        "route twenty not the lesson.",
        "source unchanged true.",
        "weights moved true.",
        "installed false.",
        "copy not seated.",
        "autonomous learning false.",
        "paraphrase benchmark closed false.",
        "scale not run.",
        "PASS: the front read held.",
    ] {
        if !read.contains(line) { bail!("front read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "front-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("retrained false.") || !reload.contains("PASS: the front reload held.") {
        bail!("front reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the front protocol held. A span row is not a new paraphrase result.");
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
    let rows = lesson()?;
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("window unchanged true.");
    println!("second opened false.");
    println!("old lesson protocol true. labeled rows true. span target true. documents not the lesson.");
    println!("withheld sentence not the lesson. route twenty not the lesson.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let before = LocalModel::open_matched(&seated_path)?;
    if before.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let withheld_before = fields_of(&before, WITHHELD)?;
    let known_before = fields_of(&before, KNOWN)?;
    let holdout_before = fields_of(&before, HOLDOUT)?;
    let lesson_before = score_fronted(&before, &rows)?;
    drop(before);
    let copy_path = dir.join(COPY);
    let note = train_slot(&seated_path, &copy_path, &rows, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS {
        bail!("the span lesson did not keep the seated file")
    }
    let copy_bytes = std::fs::read(&copy_path)?;
    if copy_bytes == seated_bytes { bail!("the copy did not move") }
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&locked_path)? != locked_bytes {
        bail!("a preserved file changed during the lesson")
    }
    println!("front steps {STEPS}. parameters {}. source unchanged true.", note.parameters);
    println!("weights moved true.");
    let after = LocalModel::open_matched(&copy_path)?;
    let withheld_after = fields_of(&after, WITHHELD)?;
    let known_after = fields_of(&after, KNOWN)?;
    let holdout_after = fields_of(&after, HOLDOUT)?;
    let lesson_after = score_fronted(&after, &rows)?;
    drop(after);
    let known_regressed = !same_fields(&known_after.1, KNOWN_GOLD) || !same_fields(&known_after.0, KNOWN_GOLD);
    println!("withheld `{WITHHELD}` sum before {} after {}.", withheld_before.0, withheld_after.0);
    println!("withheld mean before {} after {}.", withheld_before.1, withheld_after.1);
    println!("withheld moved {}.", withheld_before.1 != withheld_after.1);
    println!("withheld span exact {}.", same_fields(&withheld_after.1, WITHHELD_SPAN) && same_fields(&withheld_after.0, WITHHELD_SPAN));
    println!("withheld route exact {}.", same_fields(&withheld_after.1, WITHHELD_ROUTE) && same_fields(&withheld_after.0, WITHHELD_ROUTE));
    println!("known `{KNOWN}` sum before {} after {}.", known_before.0, known_after.0);
    println!("known mean before {} after {}.", known_before.1, known_after.1);
    println!("known regressed {}.", known_regressed);
    println!("lesson fronted sum {} of {}. mean {} of {}.", lesson_after.0, lesson_before.2, lesson_after.1, lesson_before.2);
    println!("holdout `{HOLDOUT}` sum before {} after {}.", holdout_before.0, holdout_after.0);
    println!("holdout mean before {} after {}.", holdout_before.1, holdout_after.1);
    println!("holdout sum exact {}.", same_fields(&holdout_after.0, HOLDOUT_GOLD));
    println!("holdout mean exact {}.", same_fields(&holdout_after.1, HOLDOUT_GOLD));
    println!("asserted false. new field false. two-document gate not this command.");
    println!("installed false. copy not seated.");
    println!("autonomous learning false.");
    println!("paraphrase benchmark closed false. new result false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the front read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let copy_path = dir.join(COPY);
    if std::fs::read(&copy_path)? == std::fs::read(&seated_path)? { bail!("the copy did not stay distinct") }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. copy not seated. retrained false.");
    println!("PASS: the front reload held.");
    Ok(())
}

fn lesson() -> Result<Vec<SpanRow>> {
    let fronted = [
        ("during noon the fern is green", "fern", "noon", "green"),
        ("during dusk the yew is dark", "yew", "dusk", "dark"),
        ("during auk the mink is pale", "mink", "auk", "pale"),
        ("during cay the tahr is gray", "tahr", "cay", "gray"),
    ];
    let replay = [
        ("chert is gray", "chert", "", "gray"),
        ("fern is green at noon", "fern", "noon", "green"),
        ("yew is dark at dusk", "yew", "dusk", "dark"),
        ("mica is pale", "mica", "", "pale"),
        ("mink is pale at auk", "mink", "auk", "pale"),
        ("tahr is gray at cay", "tahr", "cay", "gray"),
        ("silt is not white", "silt", "", "white"),
        ("thorn is not blue at noon", "thorn", "noon", "blue"),
        ("basalt is not black", "basalt", "", "black"),
        ("lichen is not yellow", "lichen", "", "yellow"),
    ];
    let mut rows = Vec::new();
    for (sentence, entity, context, outcome) in fronted.into_iter().chain(replay) {
        if sentence.len() > WINDOW { bail!("a lesson sentence leaves the window") }
        if !whole(sentence, entity) || !whole(sentence, context) || !whole(sentence, outcome) {
            bail!("a span is not a whole word")
        }
        rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
    }
    if rows.iter().any(|row| row.sentence == WITHHELD || row.sentence == HOLDOUT || ROUTE_TWENTY.contains(&row.sentence.as_str())) {
        bail!("a scored sentence entered the lesson")
    }
    if rows.iter().any(|row| row.sentence.contains("daylight") || row.sentence.split_whitespace().any(|word| word == "sky")) {
        bail!("the withheld words entered the lesson")
    }
    let fronted_count = rows.iter().filter(|row| row.sentence.starts_with("during ")).count();
    if fronted_count != 4 { bail!("the fronted rows moved") }
    Ok(rows)
}

fn score_fronted(model: &LocalModel, rows: &[SpanRow]) -> Result<(usize, usize, usize)> {
    let mut sum_exact = 0usize;
    let mut mean_exact = 0usize;
    let mut count = 0usize;
    for row in rows.iter().filter(|row| row.sentence.starts_with("during ")) {
        let (sum, mean) = fields_of(model, &row.sentence)?;
        let gold = format!("{}|{}|is|{}", row.entity, row.context, row.outcome);
        if same_fields(&sum, &gold) { sum_exact += 1; }
        if same_fields(&mean, &gold) { mean_exact += 1; }
        count += 1;
    }
    Ok((sum_exact, mean_exact, count))
}

fn fields_of(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    let pack = |point: crate::compiler::FieldPoint| format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    Ok((pack(sum), pack(mean)))
}

fn whole(sentence: &str, word: &str) -> bool {
    if word.is_empty() { return true; }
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
