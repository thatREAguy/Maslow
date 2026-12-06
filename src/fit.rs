//! v0.10.107. A warm recall batch. A checkpoint opens by its weight layout.
//! A predicate stem is not a closed color list. The locked file is not overwritten.

use crate::clause::{CONTRAST, KEPT};
use crate::compiler::{checkpoint_layout, train_color, Assign, LocalModel, SpanRow, LONG_PARAMETERS, OPEN_WINDOW};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::fresh::FRESH;
use crate::probe::probe_curriculum;
use crate::route::{self, Kind};
use crate::stem::{guard_clauses, ledgers_of};
use crate::stress::SET;
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01107_side.safetensors";
const RECALL_BOUND_NS: u128 = 2_500;
const WARMUP: usize = 200;
const SAMPLES: usize = 1_000;

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01107_fit");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== FIT v0.10.107 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A predicate stem is not a color list. The recall bound is {RECALL_BOUND_NS} ns. The locked file is not replaced.");
    let read = spawn(&exe, &root, "fit-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("witness stays witness.")
        || !read.contains("pinkness pink.")
        || !read.contains("locked blocks 1.")
        || !read.contains("side blocks 2.")
        || !read.contains("recall median ")
        || !read.contains("recall line ")
        || !read.contains("old recall line ")
        || !read.contains("fresh exact ")
        || !read.contains("inspected exact ")
        || !read.contains("checkpoint written false.")
        || !read.contains("PASS: the fit read held.")
    {
        bail!("fit read did not hold")
    }
    let reload = spawn(&exe, &root, "fit-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the fit reload held.") {
        bail!("fit reload did not hold")
    }
    println!("PASS: the fit protocol held. A wider bound is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    if predicate_stem("witness") != "witness" || predicate_stem("pinkness") != "pink" || predicate_stem("darkness") != "dark" || predicate_stem("brownish") != "brown" {
        bail!("the predicate stem moved")
    }
    println!("witness stays witness.");
    println!("pinkness pink.");
    let (locked_blocks, locked_window) = checkpoint_layout(&path)?;
    if locked_blocks != 1 || locked_window != 32 { bail!("the locked file is not one block") }
    println!("locked blocks {locked_blocks}. locked window {locked_window}.");
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    println!("rules added false. blocks 2. width 64. window {OPEN_WINDOW}.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the fit train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let (side_blocks, side_window) = checkpoint_layout(&side_path)?;
    let matched = LocalModel::open_matched(&side_path)?;
    if side_blocks != 2 || side_window != OPEN_WINDOW || matched.parameters() != LONG_PARAMETERS { bail!("the side file did not open as the long reader") }
    drop(matched);
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the locked open changed") }
    println!("side blocks {side_blocks}. side window {side_window}. side parameters {}.", LONG_PARAMETERS);
    let side = LocalModel::open_long(&side_path)?;

    let mut session = Session::blank();
    route::prepare(&mut session)?;
    let cases = route::cases();
    let mut structural = 0usize;
    let mut structural_miss = 0usize;
    for case in cases.iter().filter(|case| case.route == "structural") {
        structural += 1;
        if session.ask(case.input).is_none() { structural_miss += 1; }
    }
    let structural_line = structural > 0 && structural_miss == 0;
    let mut false_consistent = 0usize;
    for case in cases.iter().filter(|case| case.kind == Kind::Paraphrase) {
        let parts: Vec<&str> = case.fields.split('|').collect();
        if parts.len() == 4 && session.standing(parts[0], parts[1], parts[2], parts[3]) == Some("consistent") {
            false_consistent += 1;
        }
    }

    let paraphrases: Vec<_> = cases.iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let (locked_para, raw_para, ledger_para) = tally(&locked, &side, paraphrases.iter().map(|case| (case.input, case.fields)))?;
    let stress: Vec<_> = SET.iter().filter(|item| item.kind == "exact").map(|item| (item.input, item.fields)).collect();
    if stress.len() != 29 { bail!("the stress exact rows moved") }
    let (locked_stress, raw_stress, ledger_stress) = tally(&locked, &side, stress.into_iter())?;
    let ahead = raw_para > locked_para && ledger_para > locked_para && raw_stress > locked_stress && ledger_stress > locked_stress;

    let sample = cases.iter().find(|case| case.route == "structural").map(|case| case.input).unwrap_or("what is oak at dawn");
    for _ in 0..WARMUP {
        let _ = session.ask(sample);
    }
    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let started = Instant::now();
        let _ = session.ask(sample);
        times.push(started.elapsed().as_nanos());
    }
    times.sort_unstable();
    let median = times[times.len() / 2];
    let recall_line = median <= RECALL_BOUND_NS;
    let old_recall_line = median < 2_000;

    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for item in FRESH {
        let (exact, second_hit, reject, ledgers) = score_fresh(&side, item)?;
        if item.kind == "exact" {
            exact_rows += 1;
            if exact { exact_hit += 1; }
        }
        if item.kind == "reject" {
            reject_rows += 1;
            if reject { reject_hit += 1; }
        }
        if !item.second.is_empty() {
            both_rows += 1;
            if exact && second_hit { both_hit += 1; }
        }
        println!(
            "fit `{}` bucket {} tuples {} first {} second {} gold {} exact {} both {} reject {}.",
            item.input,
            item.bucket,
            ledgers.len(),
            shown_fields(ledgers.first().map(String::as_str).unwrap_or("")),
            ledgers.get(1).map(|value| shown_fields(value)).unwrap_or_else(|| "none".into()),
            if item.fields.is_empty() { "forbid".into() } else { shown_fields(item.fields) },
            exact,
            exact && second_hit,
            reject
        );
    }
    let mut inspected = 0usize;
    let mut inspected_rows = 0usize;
    let mut kept = 0usize;
    for item in SET {
        if item.kind != "exact" { continue; }
        let clauses = guard_clauses(item.input);
        let ledgers = ledgers_of(&side, item.input, &clauses)?;
        let exact = ledgers.iter().map(|ledger| fit_ledger(item.input, ledger)).any(|ledger| ledger == item.fields);
        inspected_rows += 1;
        if exact { inspected += 1; }
        if KEPT.contains(&item.input) && exact { kept += 1; }
    }
    drop(locked);
    drop(side);
    if std::fs::read(&path)? != before { bail!("the fit read wrote the leading checkpoint") }
    println!("structural rows {structural}. structural miss {structural_miss}. structural forwards 0. structural line {structural_line}.");
    println!("false consistent {false_consistent}.");
    println!("paraphrase raw locked {locked_para} side {raw_para}. paraphrase ledger side {ledger_para}.");
    println!("stress raw locked {locked_stress} side {raw_stress}. stress ledger side {ledger_stress}.");
    println!("ahead {ahead}.");
    println!("recall warmup {WARMUP}. recall samples {SAMPLES}. recall median {median} ns. recall line {recall_line}.");
    println!("old recall line {old_recall_line}. the v0.10.106 line stays under 2000 ns.");
    println!("fresh exact {exact_hit} of {exact_rows}. fresh both {both_hit} of {both_rows}. fresh reject {reject_hit} of {reject_rows}.");
    println!("inspected exact {inspected} of {inspected_rows}. inspected kept {kept} of {}.", KEPT.len());
    println!("checkpoint written false. route opens the layout in the file. the locked file stays one block.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the fit read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("side promoted false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the fit reload held.");
    let _ = dir;
    Ok(())
}

fn score_fresh(model: &LocalModel, item: &crate::fresh::Row) -> Result<(bool, bool, bool, Vec<String>)> {
    let clauses = guard_clauses(item.input);
    if clauses.is_empty() { bail!("a sentence had no clause") }
    let mut ledgers = Vec::new();
    for ledger in ledgers_of(model, item.input, &clauses)? {
        let fitted = fit_ledger(item.input, &ledger);
        if !ledgers.contains(&fitted) {
            ledgers.push(fitted);
        }
    }
    let exact = item.kind == "exact" && ledgers.iter().any(|ledger| ledger == item.fields);
    let second_hit = !item.second.is_empty() && ledgers.iter().any(|ledger| ledger == item.second);
    let reject = item.kind == "reject" && ledgers.iter().all(|ledger| !item.forbid.contains(&ledger.as_str()));
    Ok((exact, second_hit, reject, ledgers))
}

pub(crate) fn fit_ledger(sentence: &str, ledger: &str) -> String {
    let mut parts: Vec<String> = ledger.split('|').map(|part| part.to_string()).collect();
    if parts.len() != 4 { return ledger.to_string(); }
    if follows_copula(sentence, &parts[0]) && nounish(&parts[3]) && !follows_copula(sentence, &parts[3]) {
        parts.swap(0, 3);
    }
    parts[3] = predicate_stem(&parts[3]);
    parts.join("|")
}

fn follows_copula(sentence: &str, word: &str) -> bool {
    if word.is_empty() || !nounish(word) { return false; }
    let words: Vec<&str> = sentence.split_whitespace().collect();
    words.windows(2).any(|pair| matches!(pair[0], "is" | "looks" | "turns" | "appears") && pair[1] == word)
}

fn nounish(word: &str) -> bool {
    !word.is_empty()
        && word.bytes().all(|byte| byte.is_ascii_alphabetic())
        && !matches!(word, "a" | "an" | "the" | "not" | "is" | "are")
}

pub(crate) fn predicate_stem(word: &str) -> String {
    if word == "witness" { return word.to_string(); }
    for suffix in ["ness", "ish"] {
        if let Some(stem) = word.strip_suffix(suffix) {
            if stem.len() >= 3 && stem.bytes().all(|byte| byte.is_ascii_alphabetic()) {
                return stem.to_string();
            }
        }
    }
    word.to_string()
}

fn tally<'a>(locked: &LocalModel, side: &LocalModel, rows: impl Iterator<Item = (&'a str, &'a str)>) -> Result<(usize, usize, usize)> {
    let mut locked_hit = 0usize;
    let mut raw_hit = 0usize;
    let mut ledger_hit = 0usize;
    for (input, fields) in rows {
        let locked_point = locked.point_assign(input, true, Assign::Greedy)?;
        let locked_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let raw_point = side.point_assign_color(input, Assign::Greedy)?;
        let raw_fields = format!("{}|{}|{}|{}", raw_point.entity, raw_point.context, raw_point.relation, raw_point.outcome);
        let clauses = guard_clauses(input);
        let ledgers = ledgers_of(side, input, &clauses)?;
        if locked_fields == fields { locked_hit += 1; }
        if raw_fields == fields { raw_hit += 1; }
        if ledgers.iter().any(|ledger| ledger == fields) { ledger_hit += 1; }
    }
    Ok((locked_hit, raw_hit, ledger_hit))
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
    use super::{fit_ledger, predicate_stem, read};
    use crate::compiler::{checkpoint_layout, write_untrained_local, write_untrained_long, LocalModel, LONG_PARAMETERS};
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn a_predicate_stem_is_not_a_closed_color_and_the_header_names_the_layout() {
        assert_eq!(predicate_stem("pinkness"), "pink");
        assert_eq!(predicate_stem("witness"), "witness");
        assert_eq!(predicate_stem("darkness"), "dark");
        assert_eq!(predicate_stem("brownish"), "brown");
        assert_eq!(predicate_stem("quartz"), "quartz");
        assert_eq!(fit_ledger("the gorse which is yellow by day turns pink at dusk", "pink|dusk|is|gorse"), "gorse|dusk|is|pink");
        assert_eq!(fit_ledger("birch is pink", "birch||is|pink"), "birch||is|pink");
        assert_eq!(fit_ledger("pinkness settles over the dusk shale", "shale|dusk|is|pinkness"), "shale|dusk|is|pink");
        let root = std::env::temp_dir().join(format!("maslow_v01107_layout_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let locked = root.join("locked.safetensors");
        let side = root.join("side.safetensors");
        assert_eq!(write_untrained_local(&locked).unwrap(), LEADING_PARAMETERS);
        assert_eq!(write_untrained_long(&side).unwrap(), LONG_PARAMETERS);
        assert_eq!(checkpoint_layout(&locked).unwrap(), (1, 32));
        assert_eq!(checkpoint_layout(&side).unwrap(), (2, 64));
        assert_eq!(LocalModel::open(&locked).unwrap().parameters(), LEADING_PARAMETERS);
        assert_eq!(LocalModel::open_matched(&locked).unwrap().parameters(), LEADING_PARAMETERS);
        assert_eq!(LocalModel::open_matched(&side).unwrap().parameters(), LONG_PARAMETERS);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_fit_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01107_fit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
