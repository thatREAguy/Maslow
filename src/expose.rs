//! v0.10.71. A side candidate sees a larger balanced lesson. The leading reader is not written.
//! Field counts are not admission. Sum and mean are not two validators.
//! An implicit sentence is not scored as if it contained the word `is`.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_balanced, trained_sentences, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 24;
const SIDE: &str = "maslow_v0171_side.safetensors";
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

struct Scored {
    explicit: Bag,
    implicit: Bag,
    bound: Bag,
    forwards: u64,
    parameters: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0171_expose");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("expose"), &root.join("expose"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== EXPOSE v0.10.71 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "expose-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the expose read held.") { bail!("expose read did not hold") }
    println!("PASS: the expose protocol held. A field count is not admission.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_lesson(&dir.join("expose").join("lesson.txt"))?;
    let negations = lesson.iter().filter(|row| row.sentence.contains(" is not ")).count();
    let implicit = lesson.iter().filter(|row| !row.sentence.contains(" is ")).count();
    let assertions = lesson.len() - negations - implicit;
    if assertions != negations || assertions != implicit || assertions == 0 { bail!("the lesson is not balanced") }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    for row in &lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        if trained.contains(row.sentence.as_str()) { bail!("a lesson sentence was already in the old corpus") }
        if held_word(&row.sentence) { bail!("a held-out word was in the lesson") }
        if word_missing(&row.sentence, &row.entity) || word_missing(&row.sentence, &row.context) || word_missing(&row.sentence, &row.outcome) {
            bail!("a lesson span was not in its sentence")
        }
    }
    let side = dir.join(SIDE);
    let _ = std::fs::remove_file(&side);
    let note = train_balanced(&path, &side, &lesson, STEPS, false)?;
    if std::fs::read(&path)? != before || !note.source_unchanged || note.parameters != LEADING_PARAMETERS {
        bail!("the side candidate wrote the leading checkpoint or changed its size")
    }
    let gold = load_gold(&dir.join("expose").join("score.txt"))?;
    let explicit: Vec<&Gold> = gold.iter().filter(|row| row.kind == "explicit").collect();
    let implied: Vec<&Gold> = gold.iter().filter(|row| row.kind == "implicit").collect();
    let bound: Vec<&Gold> = gold.iter().filter(|row| row.kind == "bound").collect();
    if explicit.len() != 8 || implied.len() != 4 || bound.len() != 1 { bail!("the held-out split moved") }
    if explicit.iter().any(|row| !held_word(&row.sentence)) { bail!("an explicit sentence was not held out") }
    if implied.iter().any(|row| row.relation != "absent" || row.sentence.contains(" is ")) { bail!("an implicit sentence was scored as a copula") }
    let always_is = explicit.iter().filter(|row| row.relation == "is").count();
    if always_is * 2 != explicit.len() { bail!("the explicit set is not balanced") }
    let locked = score(&path, &explicit, &implied, &bound)?;
    let trained_side = score(&side, &explicit, &implied, &bound)?;
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("expose").join("evidence"))? {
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
    let probe = std::env::temp_dir().join(format!("maslow_v0171_evidence_{}.json", std::process::id()));
    evidence.save(&probe)?;
    let stored = std::fs::read_to_string(&probe)?;
    let _ = std::fs::remove_file(&probe);
    if stored.contains("\"neural\"") { bail!("a neural source entered the evidence ledger") }
    println!("lesson assertions {assertions} negations {negations} implicit {implicit}. held explicit {} implicit {} bound {}. overlap 0. steps {STEPS}.", explicit.len(), implied.len(), bound.len());
    println!("side parameters {}. added to the reader false. leading bytes unchanged true.", trained_side.parameters);
    println!("agreement is not validation true. score used for admission false. structural admission not this command.");
    println!("always-is explicit relation {always_is}/{}.", explicit.len());
    println!("locked mean explicit {}", show_explicit(&locked.explicit, explicit.len(), always_is));
    println!("locked mean implicit {}", show_implicit(&locked.implicit, implied.len()));
    println!("locked sum explicit {}", show_explicit(&score_sum_explicit(&path, &explicit)?, explicit.len(), always_is));
    println!("side mean explicit {}", show_explicit(&trained_side.explicit, explicit.len(), always_is));
    println!("side mean implicit {}", show_implicit(&trained_side.implicit, implied.len()));
    println!("side sum explicit {}", show_explicit(&score_sum_explicit(&side, &explicit)?, explicit.len(), always_is));
    println!("bound mean locked {} side {}.", show_bound(&locked.bound), show_bound(&trained_side.bound));
    println!("evidence consistent true. evidence from the reader false. neural admitted 0. neural facts stored false.");
    println!("locked forwards {}. side forwards {}. parameters {LEADING_PARAMETERS}.", locked.forwards, trained_side.forwards);
    println!("PASS: the expose read held.");
    Ok(())
}

fn score(path: &Path, explicit: &[&Gold], implied: &[&Gold], bound: &[&Gold]) -> Result<Scored> {
    let model = LocalModel::open(path)?;
    let parameters = model.parameters();
    let mut scored = Scored { explicit: Bag::default(), implicit: Bag::default(), bound: Bag::default(), forwards: 0, parameters };
    for row in explicit {
        let (_, mean) = model.point_split(&row.sentence)?;
        tally(&mean.entity, &mean.context, &mean.relation, &mean.outcome, &mean.operation, row, &mut scored.explicit, false);
    }
    for row in implied {
        let (_, mean) = model.point_split(&row.sentence)?;
        tally(&mean.entity, &mean.context, &mean.relation, &mean.outcome, &mean.operation, row, &mut scored.implicit, true);
    }
    for row in bound {
        let (_, mean) = model.point_split(&row.sentence)?;
        tally(&mean.entity, &mean.context, &mean.relation, &mean.outcome, &mean.operation, row, &mut scored.bound, false);
    }
    scored.forwards = model.forwards();
    if parameters != LEADING_PARAMETERS || scored.forwards == 0 { bail!("a reading was not the locked size") }
    Ok(scored)
}

fn score_sum_explicit(path: &Path, explicit: &[&Gold]) -> Result<Bag> {
    let model = LocalModel::open(path)?;
    let mut bag = Bag::default();
    for row in explicit {
        let (sum, _) = model.point_split(&row.sentence)?;
        tally(&sum.entity, &sum.context, &sum.relation, &sum.outcome, &sum.operation, row, &mut bag, false);
    }
    Ok(bag)
}

fn tally(entity: &str, context: &str, relation: &str, outcome: &str, operation: &str, row: &Gold, bag: &mut Bag, implicit: bool) {
    if entity == row.entity { bag.entity += 1; }
    if context == row.context { bag.context += 1; }
    if outcome == row.outcome { bag.outcome += 1; }
    if implicit {
        if relation.is_empty() { bag.empty += 1; } else { bag.invented += 1; }
        if entity == row.entity && context == row.context && outcome == row.outcome { bag.full += 1; }
        return;
    }
    if relation == row.relation { bag.relation += 1; }
    if entity == row.entity && context == row.context && outcome == row.outcome && relation == row.relation { bag.full += 1; }
    if row.relation == "is" && operation == "is" { bag.assertion += 1; }
    if row.relation == "is not" && operation == "not" { bag.negation += 1; }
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
    use std::path::Path;

    #[test]
    fn a_side_lesson_scores_fields_and_does_not_admit_them() {
        let root = std::env::temp_dir().join(format!("maslow_v0171_expose_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("expose"), &root.join("expose")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
