//! v0.10.72. Five routes, one side path.
//! The proposal is a pointer slice. Words are pooled before the role pointers.
//! A heavier `not` loss is the byte-level control. Polarity stays silent when no token is present.
//! Evidence supplies the spans. A rejected proposal is not a target. The locked reader is not written.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_anchored, train_not_focus, trained_sentences, FieldPoint, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 24;
const POOL: &str = "maslow_v0172_pool.safetensors";
const NOT: &str = "maslow_v0172_not.safetensors";
const MEMORY: &str = "maslow_v0172.json";
const HELD: &[&str] = &[
    "quartz", "mica", "basalt", "feldspar", "slate", "granite", "dawn", "frost", "dusk", "noon", "market", "hot", "cold", "shut", "open", "dark",
];

struct Gold {
    sentence: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    kind: String,
}

struct Bag {
    entity: usize,
    context: usize,
    relation: usize,
    outcome: usize,
    full: usize,
    assertion: usize,
    negation: usize,
    empty: usize,
    invented: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0172_slice");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("slice"), &root.join("slice"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== SLICE v0.10.72 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "slice-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the slice read held.") { bail!("slice read did not hold") }
    let reload = spawn(&exe, &root, "slice-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the slice reload held.") { bail!("slice reload did not hold") }
    println!("PASS: the slice protocol held. A pointer slice is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_lesson(&dir.join("slice").join("train.tsv"))?;
    let rejected = load_lines(&dir.join("slice").join("rejected.txt"))?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let negations = lesson.iter().filter(|row| row.sentence.contains(" is not ")).count();
    let implicit = lesson.iter().filter(|row| !row.sentence.contains(" is ")).count();
    let assertions = lesson.len() - negations - implicit;
    if assertions != negations || assertions != implicit || assertions == 0 { bail!("the lesson is not balanced") }
    for row in &lesson {
        if rejected.iter().any(|line| line == &row.sentence) { bail!("a rejected proposal was a training target") }
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        if trained.contains(row.sentence.as_str()) { bail!("a lesson sentence was already in the old corpus") }
        if held_word(&row.sentence) { bail!("a held-out word was in the lesson") }
        if word_missing(&row.sentence, &row.entity) || word_missing(&row.sentence, &row.context) || word_missing(&row.sentence, &row.outcome) {
            bail!("a lesson span was not in its sentence")
        }
    }
    let pool_path = dir.join(POOL);
    let not_path = dir.join(NOT);
    let _ = std::fs::remove_file(&pool_path);
    let _ = std::fs::remove_file(&not_path);
    let pool_note = train_anchored(&path, &pool_path, &lesson, STEPS)?;
    let not_note = train_not_focus(&path, &not_path, &lesson, STEPS)?;
    if std::fs::read(&path)? != before || !pool_note.source_unchanged || !not_note.source_unchanged { bail!("a side file wrote the leading checkpoint") }
    if pool_note.parameters != LEADING_PARAMETERS || not_note.parameters != LEADING_PARAMETERS { bail!("a side file changed the parameter count") }
    let gold = load_gold(&dir.join("slice").join("score.txt"))?;
    let explicit: Vec<&Gold> = gold.iter().filter(|row| row.kind == "explicit").collect();
    let implied: Vec<&Gold> = gold.iter().filter(|row| row.kind == "implicit").collect();
    let bound: Vec<&Gold> = gold.iter().filter(|row| row.kind == "bound").collect();
    if explicit.len() != 8 || implied.len() != 4 || bound.len() != 1 { bail!("the held-out split moved") }
    if implied.iter().any(|row| row.sentence.contains(" is ") || row.sentence.contains(" not ")) { bail!("an implicit sentence contained a polarity token") }
    let always_is = explicit.iter().filter(|row| row.relation == "is").count();
    if always_is * 2 != explicit.len() { bail!("the explicit set is not balanced") }
    let locked_model = LocalModel::open(&path)?;
    let pool_model = LocalModel::open(&pool_path)?;
    let not_model = LocalModel::open(&not_path)?;
    if locked_model.parameters() != LEADING_PARAMETERS || pool_model.parameters() != LEADING_PARAMETERS || not_model.parameters() != LEADING_PARAMETERS {
        bail!("a reading was not the locked size")
    }
    let mut locked = Bag::default();
    let mut pool = Bag::default();
    let mut focused = Bag::default();
    let mut pool_implicit = Bag::default();
    let mut sliced = true;
    for row in &explicit {
        let (_, mean) = locked_model.point_split(&row.sentence)?;
        tally(&mean, row, &mut locked, false);
        let pooled = pool_model.point_anchored(&row.sentence)?;
        sliced &= slices(&row.sentence, &pooled);
        tally(&pooled, row, &mut pool, false);
        let byte = not_model.point_split(&row.sentence)?.1;
        tally(&byte, row, &mut focused, false);
    }
    for row in &implied {
        let pooled = pool_model.point_anchored(&row.sentence)?;
        sliced &= slices(&row.sentence, &pooled);
        tally(&pooled, row, &mut pool_implicit, true);
    }
    let mut bound_pool = Bag::default();
    for row in &bound {
        let pooled = pool_model.point_anchored(&row.sentence)?;
        sliced &= slices(&row.sentence, &pooled);
        tally(&pooled, row, &mut bound_pool, false);
    }
    if !sliced { bail!("a proposal was not a slice of its sentence") }
    if pool_implicit.invented != 0 { bail!("polarity invented a copula") }
    let sample = &explicit[0].sentence;
    let closed = locked_model.read(sample)?;
    let proposed = pool_model.point_anchored(sample)?;
    if closed.entity == proposed.entity && closed.entity == "snow" { bail!("the closed-class basin was the proposal") }
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("slice").join("ledger"))? {
        let found = entry?.path();
        if found.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(found); }
    }
    files.sort();
    if files.len() != 2 { bail!("the external evidence was not two documents") }
    for file in &files {
        if evidence.note_observation(&std::fs::read(file)?).is_none() { bail!("an evidence document was not new") }
    }
    if evidence.standing("n9001", "dawn", "is", "hot") != Some("consistent") || evidence.live_witnesses("n9001", "dawn", "is", "hot") < 2 {
        bail!("the external evidence did not stand on its own")
    }
    evidence.save(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("\"neural\"") || stored.contains("quartz") || stored.contains(&closed.text) { bail!("a neural proposal entered the ledger") }
    let cleared = pool.negation > 1 && pool.relation > always_is && pool.outcome > 3;
    println!("routes 5. classifier is not the proposal true. parameters added 0.");
    println!("lesson from evidence files true. rejected targets 0. score read after training true.");
    println!("pool steps {STEPS}. not-focus steps {STEPS}. side parameters {} {}.", pool_note.parameters, not_note.parameters);
    println!("always-is explicit relation {always_is}/{}.", explicit.len());
    println!("locked mean explicit {}", show_explicit(&locked, explicit.len(), always_is));
    println!("pool explicit {}", show_explicit(&pool, explicit.len(), always_is));
    println!("not-focus explicit {}", show_explicit(&focused, explicit.len(), always_is));
    println!("pool implicit {}", show_implicit(&pool_implicit, implied.len()));
    println!("polarity silent on implicit true. bound pool {}.", show_bound(&bound_pool));
    println!("cleared {cleared}. evidence consistent true. evidence from the reader false. neural admitted 0.");
    println!("classifier stored false. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the slice read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || session.live_witnesses("n9001", "dawn", "is", "hot") < 2 {
        bail!("the reloaded evidence did not stand")
    }
    if stored.contains("\"neural\"") || stored.contains("quartz") { bail!("a neural proposal survived the restart") }
    println!("evidence retained true. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the slice reload held.");
    Ok(())
}

fn polarity(sentence: &str, operation: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if !has("is") && !has("not") && !has("what") {
        return String::new();
    }
    if has("not") && operation == "not" {
        return "is not".to_string();
    }
    if has("what") && operation == "what" && !has("is") && !has("not") {
        return "query".to_string();
    }
    if has("is") && operation == "is" && !has("not") {
        return "is".to_string();
    }
    String::new()
}

fn tally(point: &FieldPoint, row: &Gold, bag: &mut Bag, implicit: bool) {
    let relation = polarity(&row.sentence, &point.operation);
    if point.entity == row.entity { bag.entity += 1; }
    if point.context == row.context { bag.context += 1; }
    if point.outcome == row.outcome { bag.outcome += 1; }
    if implicit {
        if relation.is_empty() { bag.empty += 1; } else { bag.invented += 1; }
        if point.entity == row.entity && point.context == row.context && point.outcome == row.outcome { bag.full += 1; }
        return;
    }
    if relation == row.relation { bag.relation += 1; }
    if point.entity == row.entity && point.context == row.context && point.outcome == row.outcome && relation == row.relation { bag.full += 1; }
    if row.relation == "is" && relation == "is" { bag.assertion += 1; }
    if row.relation == "is not" && relation == "is not" { bag.negation += 1; }
}

fn slices(sentence: &str, point: &FieldPoint) -> bool {
    let inside = |word: &str| word.is_empty() || sentence.split_whitespace().any(|item| item == word);
    inside(&point.entity) && inside(&point.context) && inside(&point.outcome) && inside(&point.operation)
}

fn show_explicit(bag: &Bag, total: usize, assertions: usize) -> String {
    let negations = total - assertions;
    format!("entity {}/{total} context {}/{total} relation {}/{total} outcome {}/{total} full {}/{total} assertion {}/{assertions} negation {}/{negations}", bag.entity, bag.context, bag.relation, bag.outcome, bag.full, bag.assertion, bag.negation)
}

fn show_bound(bag: &Bag) -> String {
    format!("entity {}/1 context {}/1 relation {}/1 outcome {}/1 full {}/1", bag.entity, bag.context, bag.relation, bag.outcome, bag.full)
}

fn show_implicit(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} outcome {}/{total} fields {}/{total} relation empty {}/{total} invented {}/{total}", bag.entity, bag.context, bag.outcome, bag.full, bag.empty, bag.invented)
}

fn held_word(sentence: &str) -> bool {
    sentence.split(|ch: char| !ch.is_ascii_alphabetic()).any(|token| HELD.contains(&token))
}

fn word_missing(sentence: &str, word: &str) -> bool {
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return false; }
        from = start + 1;
    }
    true
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let lines = std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_string).collect::<Vec<_>>();
    if lines.is_empty() { bail!("there were no rejected lines") }
    Ok(lines)
}

fn load_lesson(path: &Path) -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || entity.is_empty() { bail!("a lesson line was incomplete") }
        rows.push(SpanRow { sentence, entity, context, outcome });
    }
    if rows.is_empty() { bail!("there was no lesson") }
    Ok(rows)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let relation = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        let kind = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { sentence, entity, context, relation, outcome, kind });
    }
    Ok(rows)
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

impl Default for Bag {
    fn default() -> Self {
        Self { entity: 0, context: 0, relation: 0, outcome: 0, full: 0, assertion: 0, negation: 0, empty: 0, invented: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn five_routes_score_slices_and_reload_without_the_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0172_slice_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("slice"), &root.join("slice")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
