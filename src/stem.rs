//! v0.10.104. A stem in the color list is the ledger word. `are` is `is`. `because` keeps the main clause.

use crate::clause::KEPT;
use crate::compiler::{
    bind_main_context, lemma_alias, read_clauses, train_color, Assign, LocalModel, SpanRow, LONG_PARAMETERS, OPEN_WINDOW,
};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::hold::{Row, HOLD};
use crate::nerve;
use crate::probe::probe_curriculum;
use crate::route::{self, Kind};
use crate::stress::SET;
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v01104_side.safetensors";
const MEMORY: &str = "maslow_v01104.json";

const COLORS: &[&str] = &["blue", "green", "white", "yellow", "dark", "black", "gray", "grey", "red", "brown", "pale"];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01104_stem");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== STEM v0.10.104 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A color stem is the ledger word. `are` is `is`. `because` keeps the main clause. Nothing is stored.");
    let read = spawn(&exe, &root, "stem-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("redness red.")
        || !read.contains("brownish brown.")
        || !read.contains("witness stays witness.")
        || !read.contains("are closed true.")
        || !read.contains("because keeps the main clause.")
        || !read.contains("promotion gate false.")
        || !read.contains("control ledger pointer exact ")
        || !read.contains("stem exact ")
        || !read.contains("stem both ")
        || !read.contains("stem reject ")
        || !read.contains("inspected exact ")
        || !read.contains("stress stored false.")
        || !read.contains("PASS: the stem read held.")
    {
        bail!("stem read did not hold")
    }
    let reload = spawn(&exe, &root, "stem-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("stress stored false.") || !reload.contains("PASS: the stem reload held.") {
        bail!("stem reload did not hold")
    }
    println!("PASS: the stem protocol held. A stem is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    check_rules()?;
    let (phase1, mut later) = probe_curriculum(dir)?;
    if phase1.len() != 24 || later.len() != 56 { bail!("the probe lesson moved") }
    for (sentence, entity, context, outcome) in crate::clause::CONTRAST {
        later.push(SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() });
    }
    later.push(SpanRow { sentence: "grass loses its blue color by day".into(), entity: "grass".into(), context: "day".into(), outcome: "blue".into() });
    later.push(SpanRow { sentence: "sky loses its gray color by day".into(), entity: "sky".into(), context: "day".into(), outcome: "gray".into() });
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), later.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    println!("hold rows {}.", HOLD.len());
    println!("redness {}.", open_lemma("redness"));
    println!("brownish {}.", open_lemma("brownish"));
    println!("witness stays {}.", open_lemma("witness"));
    println!("are closed true.");
    println!("because keeps the main clause.");
    println!("promotion gate false.");
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_color(&path, &side_path, &phase1, &later, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != 80 || note.parameters != LONG_PARAMETERS || !note.source_unchanged { bail!("the stem train moved") }
    if std::fs::read(&path)? != before { bail!("the side file wrote the leading checkpoint") }
    let side_model = LocalModel::open_long(&side_path)?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut control_ledger = 0usize;
    for case in &paraphrases {
        let clauses = guard_clauses(case.input);
        let ledgers = ledgers_of(&side_model, case.input, &clauses)?;
        if ledgers.iter().any(|ledger| ledger == case.fields) { control_ledger += 1; }
    }
    let (exact_hit, exact_rows, both_hit, both_rows, reject_hit, reject_rows) = score_set(&side_model, HOLD, true)?;
    let mut inspected = 0usize;
    let mut inspected_rows = 0usize;
    let mut kept = 0usize;
    for item in SET {
        if item.kind != "exact" { continue; }
        let (exact, _, _, _) = score_one(&side_model, item.input, item.fields, item.second, item.kind, item.forbid)?;
        inspected_rows += 1;
        if exact { inspected += 1; }
        if KEPT.contains(&item.input) && exact { kept += 1; }
    }
    drop(side_model);
    if std::fs::read(&path)? != before { bail!("the stem read wrote the leading checkpoint") }
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    if session.standing("flint", "", "is", "red").is_some() || session.standing("pond", "", "is", "blue").is_some() {
        bail!("a hold sentence was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("control ledger pointer exact {control_ledger} of 20.");
    println!("stem exact {exact_hit} of {exact_rows}.");
    println!("stem both {both_hit} of {both_rows}.");
    println!("stem reject {reject_hit} of {reject_rows}.");
    println!("inspected exact {inspected} of {inspected_rows}.");
    println!("inspected kept {kept} of {}.", KEPT.len());
    println!("stress stored false.");
    println!("train steps {} {train_us} us. side parameters {LONG_PARAMETERS}. locked parameters {LEADING_PARAMETERS}.", note.steps);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the stem read held.");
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
    if session.standing("flint", "", "is", "red").is_some() || session.standing("clay", "", "is", "brown").is_some() {
        bail!("a hold fact was stored")
    }
    println!("side promoted false. ann kept. stress stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the stem reload held.");
    Ok(())
}

fn check_rules() -> Result<()> {
    if open_lemma("redness") != "red" || open_lemma("brownish") != "brown" || open_lemma("darkness") != "dark" { bail!("a color stem was not mapped") }
    if open_lemma("witness") != "witness" || open_lemma("quartz") != "quartz" || open_lemma("sky") != "sky" { bail!("a noun was stripped") }
    if guard_clauses("the clay is brown because the day is long") != vec!["the clay is brown".to_string()] { bail!("because did not keep the main clause") }
    let are = guard_clauses("both the reed and the pond are green by day");
    if are != vec!["reed is green by day".to_string(), "pond is green by day".to_string()] { bail!("are did not share the predicate") }
    if repair("bark is not white at frost", "frost|bark|is not|white") != "bark|frost|is not|white" { bail!("at frost stayed the entity") }
    if repair("the cedar turns brown at dusk", "brown|dusk|is|cedar") != "cedar|dusk|is|brown" { bail!("brown stayed the entity") }
    if repair("redness settles over the night pond", "pond|night|is|redness") != "pond|night|is|red" { bail!("redness stayed") }
    Ok(())
}

fn score_set(model: &LocalModel, rows: &[Row], print: bool) -> Result<(usize, usize, usize, usize, usize, usize)> {
    let mut exact_hit = 0usize;
    let mut exact_rows = 0usize;
    let mut both_hit = 0usize;
    let mut both_rows = 0usize;
    let mut reject_hit = 0usize;
    let mut reject_rows = 0usize;
    for item in rows {
        let (exact, second_hit, reject, ledgers) = score_one(model, item.input, item.fields, item.second, item.kind, item.forbid)?;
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
        if print {
            println!(
                "stem `{}` bucket {} tuples {} first {} second {} gold {} exact {} both {} reject {}.",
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
    }
    Ok((exact_hit, exact_rows, both_hit, both_rows, reject_hit, reject_rows))
}

fn score_one(model: &LocalModel, input: &str, fields: &str, second: &str, kind: &str, forbid: &[&str]) -> Result<(bool, bool, bool, Vec<String>)> {
    let clauses = guard_clauses(input);
    if clauses.is_empty() { bail!("a sentence had no clause") }
    let ledgers = ledgers_of(model, input, &clauses)?;
    let exact = kind == "exact" && ledgers.iter().any(|ledger| ledger == fields);
    let second_hit = !second.is_empty() && ledgers.iter().any(|ledger| ledger == second);
    let reject = kind == "reject" && ledgers.iter().all(|ledger| !forbid.contains(&ledger.as_str()));
    Ok((exact, second_hit, reject, ledgers))
}

pub(crate) fn guard_clauses(sentence: &str) -> Vec<String> {
    if let Some(at) = sentence.find(" because ") {
        let left = sentence[..at].trim();
        if !left.is_empty() {
            return vec![left.to_string()];
        }
    }
    if let Some(shared) = shared_are(sentence) {
        return shared;
    }
    read_clauses(sentence)
}

fn shared_are(sentence: &str) -> Option<Vec<String>> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let are_at = words.iter().position(|word| *word == "are")?;
    if are_at + 1 >= words.len() { return None; }
    let rest = words[are_at + 1..].join(" ");
    let nouns: Vec<&str> = words[..are_at].iter().copied().filter(|word| nounish(word)).collect();
    if nouns.is_empty() { return None; }
    Some(nouns.into_iter().map(|noun| format!("{noun} is {rest}")).collect())
}

fn nounish(word: &str) -> bool {
    word.bytes().all(|byte| byte.is_ascii_alphabetic())
        && !matches!(word, "a" | "an" | "the" | "both" | "and" | "but" | "or" | "not" | "are" | "is")
        && !colorish(word)
}

fn colorish(word: &str) -> bool {
    COLORS.contains(&word)
}

fn open_lemma(word: &str) -> String {
    let word = lemma_alias(word);
    for suffix in ["ness", "ish"] {
        if let Some(stem) = word.strip_suffix(suffix) {
            if colorish(stem) {
                return stem.to_string();
            }
        }
    }
    word
}

fn repair(sentence: &str, ledger: &str) -> String {
    let mut parts: Vec<String> = ledger.split('|').map(|part| open_lemma(part)).collect();
    if parts.len() != 4 { return ledger.to_string(); }
    if colorish(&parts[0]) && !parts[3].is_empty() && !colorish(&parts[3]) {
        parts.swap(0, 3);
    }
    if let Some(object) = at_object(sentence) {
        if parts[0] == object && !parts[1].is_empty() && parts[1] != object && !colorish(&parts[1]) {
            parts.swap(0, 1);
        }
    }
    parts.join("|")
}

fn at_object(sentence: &str) -> Option<String> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let mut pending = false;
    for word in words {
        if pending {
            if !colorish(word) && word.bytes().all(|byte| byte.is_ascii_alphabetic()) && !matches!(word, "the" | "a" | "an") {
                return Some(open_lemma(word));
            }
            pending = false;
        }
        if word == "at" { pending = true; }
    }
    None
}

pub(crate) fn ledgers_of(model: &LocalModel, sentence: &str, clauses: &[String]) -> Result<Vec<String>> {
    let mut raws = Vec::new();
    for clause in clauses {
        let read = model.point_assign_color(clause, Assign::Greedy)?;
        raws.push(format!("{}|{}|{}|{}", open_lemma(&read.entity), open_lemma(&read.context), read.relation, open_lemma(&read.outcome)));
    }
    Ok(assemble(sentence, clauses, &raws))
}

pub(crate) struct StemTrace {
    pub raw: String,
    pub repaired: String,
    pub fitted: String,
    pub forwards: u64,
}

/// One color-pointer read, then the same repair the ledger path already uses.
pub(crate) fn stem_trace(model: &LocalModel, sentence: &str) -> Result<StemTrace> {
    let clauses = guard_clauses(sentence);
    if clauses.is_empty() {
        return Ok(StemTrace { raw: String::new(), repaired: String::new(), fitted: String::new(), forwards: 0 });
    }
    let before = model.forwards();
    let mut raws = Vec::new();
    for clause in &clauses {
        let read = model.point_assign_color(clause, Assign::Greedy)?;
        raws.push(format!("{}|{}|{}|{}", open_lemma(&read.entity), open_lemma(&read.context), read.relation, open_lemma(&read.outcome)));
    }
    let forwards = model.forwards().saturating_sub(before);
    Ok(finish(sentence, &clauses, &raws, forwards))
}

/// The repair and the fit, with an empty ledger. The network is not called.
pub(crate) fn stem_blank(sentence: &str) -> StemTrace {
    let clauses = guard_clauses(sentence);
    if clauses.is_empty() {
        return StemTrace { raw: String::new(), repaired: String::new(), fitted: String::new(), forwards: 0 };
    }
    let raws = vec!["|||".to_string(); clauses.len()];
    finish(sentence, &clauses, &raws, 0)
}

fn finish(sentence: &str, clauses: &[String], raws: &[String], forwards: u64) -> StemTrace {
    let ledgers = assemble(sentence, clauses, raws);
    let fitted: Vec<String> = ledgers.iter().map(|ledger| crate::fit::fit_ledger(sentence, ledger)).filter(|ledger| ledger.split('|').count() == 4).collect();
    StemTrace { raw: raws.join(";"), repaired: ledgers.join(";"), fitted: fitted.join(";"), forwards }
}

fn assemble(sentence: &str, clauses: &[String], raws: &[String]) -> Vec<String> {
    let mut ledgers = Vec::new();
    for (clause, raw) in clauses.iter().zip(raws.iter()) {
        let repaired = repair(clause, raw);
        if !ledgers.contains(&repaired) {
            ledgers.push(repaired);
        }
    }
    let coordinated = sentence.contains(" and ") || sentence.contains(" but ");
    if clauses.len() == 1 && !ledgers.is_empty() && !sentence.contains(" because ") && shared_are(sentence).is_none() {
        ledgers[0] = bind_main_context(sentence, &ledgers[0]);
        ledgers[0] = repair(sentence, &ledgers[0]);
    }
    if coordinated && ledgers.len() == 2 && shared_are(sentence).is_none() {
        let first: Vec<&str> = ledgers[0].split('|').collect();
        let second: Vec<&str> = ledgers[1].split('|').collect();
        if first.len() == 4 && second.len() == 4 && second[1].is_empty() && matches!(first[1], "day" | "night") {
            let inherited = format!("{}|{}|{}|{}", second[0], first[1], second[2], second[3]);
            if inherited != ledgers[0] && !ledgers.contains(&inherited) {
                ledgers[1] = inherited;
            }
        }
    }
    ledgers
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
    use super::{check_rules, read, reload};
    use std::path::Path;

    #[test]
    fn the_stem_rules_do_not_strip_a_noun() {
        check_rules().unwrap();
    }

    #[test]
    fn the_stem_read_does_not_write_the_locked_reader_or_store_a_sentence() {
        let root = std::env::temp_dir().join(format!("maslow_v01104_stem_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v01104.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("flint", "", "is", "red"), None);
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
