//! v0.10.112. Phase 1 of 3. A new sentence set, scored by the route path.
//! No frame is added. A match is not stored. Phases 2 and 3 are not this command.

use crate::clause::CONTRAST;
use crate::compiler::{train_color, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::fit::fit_ledger;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::fresh::FRESH;
use crate::hold::HOLD;
use crate::nerve;
use crate::probe::probe_curriculum;
use crate::stem::{guard_clauses, ledgers_of};
use crate::stress::SET;
use anyhow::{bail, Result};
use std::path::Path;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01112_side.safetensors";
const MEMORY: &str = "maslow_v01112.json";

pub(crate) struct Row {
    pub(crate) input: &'static str,
    pub(crate) fields: &'static str,
    pub(crate) second: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) bucket: &'static str,
    pub(crate) forbid: &'static [&'static str],
}

pub(crate) const GAIN: &[Row] = &[
    Row { input: "chert is gray", fields: "chert||is|gray", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the fern looks green by day", fields: "fern|day|is|green", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "silt is not white during the day", fields: "silt|day|is not|white", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "mica is pale at dusk", fields: "mica|dusk|is|pale", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the yew is dark", fields: "yew||is|dark", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "thorn is not blue at noon", fields: "thorn|noon|is not|blue", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "basalt looks black under clouds", fields: "basalt|clouds|is|black", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "lichen is yellow at night", fields: "lichen|night|is|yellow", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "the day cobble is not gray", fields: "cobble|day|is not|gray", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "chert is red at glen", fields: "chert|glen|is|red", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "cobble looks white during the day", fields: "cobble|day|is|white", second: "", kind: "exact", bucket: "copula", forbid: &[] },
    Row { input: "grayness settles over the night yew", fields: "yew|night|is|gray", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "the fern takes on a green tint in daylight", fields: "fern|day|is|green", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "white sits on the mica in daylight", fields: "mica|day|is|white", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "silt loses its yellow color during the day", fields: "silt|day|is not|yellow", second: "", kind: "exact", bucket: "light", forbid: &[] },
    Row { input: "the fern is green by day but the yew is not green", fields: "fern|day|is|green", second: "yew|day|is not|green", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the chert is gray because the day is long", fields: "chert||is|gray", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "both the thorn and the lichen are yellow by day", fields: "thorn|day|is|yellow", second: "lichen|day|is|yellow", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the mica which looks white at dusk stays damp", fields: "mica|dusk|is|white", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "by night the lichen turns yellow", fields: "lichen|night|is|yellow", second: "", kind: "exact", bucket: "compound", forbid: &[] },
    Row { input: "the yew is neither gray nor green", fields: "", second: "", kind: "reject", bucket: "reject", forbid: &["yew||is|gray", "yew||is|green", "yew|day|is|gray", "yew|day|is|green"] },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01112_gain");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== GAIN v0.10.112 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Three phases are locked. This is phase 1. No frame is added. A match is not stored.");
    let read = spawn(&exe, &root, "gain-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 1 of 3.")
        || !read.contains("phase 2 not run.")
        || !read.contains("phase 3 not run.")
        || !read.contains("no frame added true.")
        || !read.contains("admission false.")
        || !read.contains("gain exact ")
        || !read.contains("PASS: the gain read held.")
    {
        bail!("gain read did not hold")
    }
    let reload = spawn(&exe, &root, "gain-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the gain reload held.") {
        bail!("gain reload did not hold")
    }
    println!("PASS: the gain protocol held. A new sentence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    unseen()?;
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    for row in GAIN {
        if later.iter().any(|item| item.sentence == row.input) || phase1.iter().any(|item| item.sentence == row.input) {
            bail!("a gain sentence entered the lesson");
        }
    }
    println!("phase 1 of 3. phase 2 not run. phase 3 not run.");
    println!("sentences {}. no frame added true. admission false.", GAIN.len());
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = std::time::Instant::now();
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the gain train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let side = LocalModel::open_long(&side_path)?;
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for row in GAIN {
        let ledgers = route_ledgers(&side, row.input)?;
        let exact = row.kind == "exact" && ledgers.iter().any(|ledger| ledger == row.fields);
        let second_hit = !row.second.is_empty() && ledgers.iter().any(|ledger| ledger == row.second);
        let reject = row.kind == "reject" && ledgers.iter().all(|ledger| !row.forbid.contains(&ledger.as_str()));
        if row.kind == "exact" {
            exact_rows += 1;
            if exact { exact_hit += 1; }
        }
        if !row.second.is_empty() {
            both_rows += 1;
            if exact && second_hit { both_hit += 1; }
        }
        if row.kind == "reject" {
            reject_rows += 1;
            if reject { reject_hit += 1; }
        }
        println!(
            "gain `{}` bucket {} tuples {} first {} second {} gold {} exact {} both {} reject {}",
            row.input,
            row.bucket,
            ledgers.len(),
            shown_fields(ledgers.first().map(String::as_str).unwrap_or("")),
            shown_fields(ledgers.get(1).map(String::as_str).unwrap_or("")),
            if row.fields.is_empty() { "forbid".to_string() } else { shown_fields(row.fields) },
            exact,
            exact && second_hit,
            reject
        );
    }
    let mut prior = 0usize;
    let mut prior_rows = 0usize;
    for row in FRESH {
        if row.kind != "exact" { continue; }
        prior_rows += 1;
        let ledgers = route_ledgers(&side, row.input)?;
        if ledgers.iter().any(|ledger| ledger == row.fields) { prior += 1; }
    }
    let mut route_hit = 0usize;
    let mut route_rows = 0usize;
    for case in crate::route::cases().iter().filter(|case| case.kind == crate::route::Kind::Paraphrase) {
        route_rows += 1;
        let ledgers = route_ledgers(&side, case.input)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { route_hit += 1; }
    }
    drop(side);
    if std::fs::read(&path)? != before { bail!("the gain read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    if session.standing("chert", "", "is", "gray").is_some() || session.standing("fern", "day", "is", "green").is_some() {
        bail!("a gain sentence was stored");
    }
    session.save(&dir.join(MEMORY))?;
    println!("gain exact {exact_hit} of {exact_rows}.");
    println!("gain both {both_hit} of {both_rows}.");
    println!("gain reject {reject_hit} of {reject_rows}.");
    println!("prior untouched {prior} of {prior_rows}. not this set.");
    println!("route path {route_hit} of {route_rows}. not this set.");
    println!("gain stored false.");
    println!("train steps {} {train_us} us. side parameters {LONG_PARAMETERS}. locked parameters {LEADING_PARAMETERS}.", note.steps);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the gain read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = nerve::fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !nerve::reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    if session.standing("chert", "", "is", "gray").is_some() { bail!("a gain fact was stored") }
    println!("side promoted false. ann kept. gain stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the gain reload held.");
    Ok(())
}

fn unseen() -> Result<()> {
    for row in GAIN {
        if FRESH.iter().any(|item| item.input == row.input) || HOLD.iter().any(|item| item.input == row.input) || SET.iter().any(|item| item.input == row.input) {
            bail!("a gain sentence was already used");
        }
    }
    Ok(())
}

fn route_ledgers(model: &LocalModel, sentence: &str) -> Result<Vec<String>> {
    let clauses = guard_clauses(sentence);
    let ledgers = ledgers_of(model, sentence, &clauses)?;
    Ok(ledgers.into_iter().map(|ledger| fit_ledger(sentence, &ledger)).collect())
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn shown_fields(value: &str) -> String {
    if value.is_empty() { return "none".to_string(); }
    value.split('|').map(shown).collect::<Vec<_>>().join("|")
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
        if path.is_dir() { copy_tree(&path, &to.join(name))?; }
        else { std::fs::copy(&path, to.join(name))?; }
    }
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
    use super::{read, unseen};
    use crate::compiler::write_untrained_local;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn the_gain_sentences_were_not_used_before() {
        unseen().unwrap();
    }

    #[test]
    fn the_gain_read_does_not_store_a_sentence_or_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01112_gain_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v01112.json")).unwrap();
        assert_eq!(session.standing("chert", "", "is", "gray"), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
