//! v0.10.93. Fronted context and a fixed locative bias, on the second block.
//! The paraphrase set is scored and not stored. The locked reader stays one block.

use crate::compiler::{train_locative, Assign, LocalModel, SpanRow, DEEP_PARAMETERS, LOCATIVE_BIAS, SWAP_MARGIN, SWAP_MARGIN_WEIGHT};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve;
use crate::route::{self, Kind};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const PHASE1_STEPS: u32 = 40;
const PHASE2_STEPS: u32 = 40;
const PHASE2_RATE: f64 = 0.3;
const SIDE: &str = "maslow_v0193_side.safetensors";
const MEMORY: &str = "maslow_v0193.json";

#[derive(PartialEq, Eq)]
struct Seen {
    entity: String,
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0193_anchor");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== ANCHOR v0.10.93 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A word after at can be context. A paraphrase is not stored. A bias is not a promotion.");
    let read = spawn(&exe, &root, "anchor-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("blocks 2. width 64.")
        || !read.contains("positive views 5. negative views 4. lesson views 34.")
        || !read.contains("phase 1 rows 6. phase 2 rows 34.")
        || !read.contains("phase 1 steps 40. phase 2 steps 40. phase 2 rate 0.3.")
        || !read.contains(&format!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}."))
        || !read.contains(&format!("locative bias {LOCATIVE_BIAS}."))
        || !read.contains("phase 1 canonical true.")
        || !read.contains("right dislocation true.")
        || !read.contains("ambiguous view false.")
        || !read.contains("pronoun view false.")
        || !read.contains("one witness was not a lesson.")
        || !read.contains("lesson from the reader false.")
        || !read.contains("held-out word in the lesson false.")
        || !read.contains("paraphrase in the lesson false.")
        || !read.contains("ledger experience changed the proposal false.")
        || !read.contains("synthetic negation stored false.")
        || !read.contains("closed word assigned false.")
        || !read.contains("leading bytes unchanged true.")
        || !read.contains(&format!("side parameters {DEEP_PARAMETERS}."))
        || !read.contains("locked parameters 70235.")
        || !read.contains("promoted false.")
        || !read.contains("neural proposal admitted 0.")
        || !read.contains("base entity matched ")
        || !read.contains("side entity matched ")
        || !read.contains("base relation matched ")
        || !read.contains("side relation matched ")
        || !read.contains("entity improved ")
        || !read.contains("relation improved ")
        || !read.contains("same passed ")
        || !read.contains("moved passed ")
        || !read.contains("negation passed ")
        || !read.contains("locked head exact ")
        || !read.contains("side head exact ")
        || !read.contains("locked pointer exact ")
        || !read.contains("side pointer exact ")
        || !read.contains(" of 20.")
        || !read.contains("train steps 80 ")
        || !read.contains("PASS: the anchor read held.")
    {
        bail!("anchor read did not hold")
    }
    let reload = spawn(&exe, &root, "anchor-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("side promoted false.")
        || !reload.contains("ann kept.")
        || !reload.contains("synthetic negation stored false.")
        || !reload.contains("paraphrase stored false.")
        || !reload.contains("PASS: the anchor reload held.")
    {
        bail!("anchor reload did not hold")
    }
    println!("PASS: the anchor protocol held. A locative bias is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let gold = nerve::load_gold(&dir.join("nerve").join("score.txt"))?;
    let paraphrases: Vec<_> = route::cases().into_iter().filter(|case| case.kind == Kind::Paraphrase).collect();
    if paraphrases.len() != 20 { bail!("the paraphrase set moved") }
    let mut views = Vec::new();
    let mut positive = 0usize;
    let mut negative = 0usize;
    for row in &lesson {
        let grown = anchor_views(row)?;
        if row.sentence.split_whitespace().any(|word| word == "not") {
            negative += 1;
            if grown.len() != 4 { bail!("a negation did not keep four views") }
        } else {
            positive += 1;
            if grown.len() != 5 { bail!("a positive witness did not keep five views") }
        }
        views.extend(grown);
    }
    if positive != 6 || negative != 1 || views.len() != 34 { bail!("the lesson split moved") }
    let phase1: Vec<SpanRow> = lesson.iter().filter(|row| !row.sentence.split_whitespace().any(|word| word == "not")).cloned().collect();
    if phase1.len() != 6 { bail!("the canonical phase moved") }
    for row in &phase1 {
        if row.sentence != format!("{} is {} at {}", row.entity, row.outcome, row.context) {
            bail!("phase 1 left the canonical order");
        }
    }
    if !views.iter().any(|view| view.sentence == "at bay is warm ann") { bail!("the right dislocation was not built") }
    if views.iter().any(|view| view.sentence == "warm at bay is ann" || view.sentence.split_whitespace().next() == Some(view.outcome.as_str())) {
        bail!("an outcome-first view was built");
    }
    println!("blocks 2. width 64. positive views 5. negative views 4. lesson views {}.", views.len());
    println!("phase 1 rows {}. phase 2 rows {}.", phase1.len(), views.len());
    println!("phase 1 steps {PHASE1_STEPS}. phase 2 steps {PHASE2_STEPS}. phase 2 rate {PHASE2_RATE}.");
    println!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}.");
    println!("locative bias {LOCATIVE_BIAS}.");
    println!("phase 1 canonical true.");
    println!("right dislocation true.");
    println!("ambiguous view false.");
    println!("pronoun view false.");
    let labeled: Vec<_> = gold.iter().filter(|row| row.kind != "unlabeled").collect();
    if labeled.len() != 4 || gold.iter().filter(|row| row.kind == "unlabeled").count() != 1 { bail!("the held-out split moved") }
    let mut lesson_words = BTreeSet::new();
    for view in &views {
        for word in nerve::content_words(&view.sentence) {
            lesson_words.insert(word);
        }
    }
    for row in &gold {
        if views.iter().any(|view| view.sentence == row.sentence) { bail!("a held-out sentence was a lesson view") }
        for word in nerve::content_words(&row.sentence) {
            if lesson_words.contains(&word) { bail!("a held-out word was in the lesson") }
        }
    }
    for case in &paraphrases {
        if views.iter().any(|view| view.sentence == case.input) { bail!("a paraphrase was a lesson view") }
    }
    if lesson.iter().any(|row| row.sentence.contains("brass")) { bail!("a one-witness fact was a lesson") }
    println!("one witness was not a lesson.");
    println!("lesson from the reader false.");
    println!("held-out word in the lesson false.");
    println!("paraphrase in the lesson false.");
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let base = score_locked(&locked, &gold)?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    let after_ledger = score_locked(&locked, &gold)?;
    if after_ledger != base { bail!("the ledger changed a locked proposal") }
    println!("ledger experience changed the proposal false.");
    drop(locked);
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_locative(&path, &side_path, &phase1, &views, PHASE1_STEPS, PHASE2_STEPS, PHASE2_RATE)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != PHASE1_STEPS + PHASE2_STEPS { bail!("the staged step count moved") }
    if std::fs::read(&path)? != before || !note.source_unchanged { bail!("the side file wrote the leading checkpoint") }
    if note.parameters != DEEP_PARAMETERS { bail!("the side file was not the deep size") }
    let side_model = LocalModel::open_deep(&side_path)?;
    if side_model.parameters() != DEEP_PARAMETERS { bail!("the side reader size moved") }
    let side = score_locative(&side_model, &gold)?;
    drop(side_model);
    let locked_again = LocalModel::open(&path)?;
    let still = score_locked(&locked_again, &gold)?;
    if still != base { bail!("the locked proposal moved after the side update") }
    let locked_forwards = locked_again.forwards();
    drop(locked_again);
    let mut base_entity = 0usize;
    let mut side_entity = 0usize;
    let mut base_relation = 0usize;
    let mut side_relation = 0usize;
    let mut same_passed = true;
    let mut moved_passed = false;
    let mut negation_passed = false;
    let mut saw_same = 0usize;
    for (row, (before_read, after_read)) in gold.iter().zip(base.iter().zip(side.iter())) {
        if closed_role(after_read) { bail!("a closed word was a role") }
        println!(
            "anchor `{}` base entity {} relation {} context {} outcome {}.",
            row.sentence, shown(&before_read.entity), shown(&before_read.relation), shown(&before_read.context), shown(&before_read.outcome)
        );
        println!(
            "anchor `{}` side entity {} relation {} context {} outcome {} kind {}.",
            row.sentence, shown(&after_read.entity), shown(&after_read.relation), shown(&after_read.context), shown(&after_read.outcome), row.kind
        );
        if row.kind == "unlabeled" { continue; }
        if before_read.entity == row.entity { base_entity += 1; }
        if after_read.entity == row.entity { side_entity += 1; }
        if relationship(before_read, row) { base_relation += 1; }
        if relationship(after_read, row) { side_relation += 1; }
        let passed = after_read.entity == row.entity && relationship(after_read, row);
        match row.kind.as_str() {
            "same" => {
                saw_same += 1;
                if !passed { same_passed = false; }
            }
            "moved" => moved_passed = passed,
            "negation" => negation_passed = passed,
            _ => bail!("an unknown held-out kind"),
        }
    }
    if saw_same != 2 { bail!("the same-order split moved") }
    for row in &lesson {
        if row.sentence.split_whitespace().any(|word| word == "not") { continue; }
        if session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some() {
            bail!("a synthetic negation was stored")
        }
    }
    println!("synthetic negation stored false.");
    println!("closed word assigned false.");
    session.save(&dir.join(MEMORY))?;
    let (locked_head, side_head, locked_pointer, side_pointer) = score_paraphrases(&path, &side_path, &paraphrases)?;
    if std::fs::read(&path)? != before { bail!("the paraphrase read wrote the leading checkpoint") }
    println!("base entity matched {base_entity} of 4. side entity matched {side_entity} of 4.");
    println!("base relation matched {base_relation} of 4. side relation matched {side_relation} of 4.");
    println!("entity improved {}. relation improved {}.", side_entity > base_entity, side_relation > base_relation);
    println!("same passed {same_passed}. moved passed {moved_passed}. negation passed {negation_passed}.");
    println!("locked head exact {locked_head} of 20. side head exact {side_head} of 20.");
    println!("locked pointer exact {locked_pointer} of 20. side pointer exact {side_pointer} of 20.");
    println!("paraphrase stored false. paraphrase scored whether or not the moved sentence passed.");
    println!("train steps {} {train_us} us. locked forwards {locked_forwards}. side parameters {}. locked parameters {LEADING_PARAMETERS}.", note.steps, note.parameters);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true. parameters added 0.");
    println!("PASS: the anchor read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = nerve::fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !nerve::reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
        if !row.sentence.split_whitespace().any(|word| word == "not")
            && session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some()
        {
            bail!("a synthetic negation was stored")
        }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    if session.standing("sky", "day", "is", "blue").is_some() { bail!("a paraphrase was stored") }
    println!("side promoted false. ann kept. synthetic negation stored false. paraphrase stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the anchor reload held.");
    Ok(())
}

fn anchor_views(row: &SpanRow) -> Result<Vec<SpanRow>> {
    let negated = row.sentence.split_whitespace().any(|word| word == "not");
    let dislocated = if negated {
        format!("at {} is not {} {}", row.context, row.outcome, row.entity)
    } else {
        format!("at {} is {} {}", row.context, row.outcome, row.entity)
    };
    let mut sentences = vec![row.sentence.clone()];
    if negated {
        if row.sentence != format!("{} is not {} at {}", row.entity, row.outcome, row.context) {
            bail!("a negative lesson row was not canonical");
        }
        sentences.push(format!("at {} {} is not {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is not {}", row.entity, row.context, row.outcome));
    } else {
        if row.sentence != format!("{} is {} at {}", row.entity, row.outcome, row.context) {
            bail!("a positive lesson row was not canonical");
        }
        sentences.push(format!("at {} {} is {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is {}", row.entity, row.context, row.outcome));
        sentences.push(format!("{} is not {} at {}", row.entity, row.outcome, row.context));
    }
    sentences.push(dislocated);
    let banned = [
        format!("{} at {} is {}", row.outcome, row.context, row.entity),
        format!("{} at {} is not {}", row.outcome, row.context, row.entity),
        format!("{} is {} at {}", row.outcome, row.entity, row.context),
        format!("it is {} at {} for {}", row.outcome, row.context, row.entity),
    ];
    let mut views = Vec::new();
    for sentence in sentences {
        if sentence.len() > 32 { bail!("a lesson view does not fit the window") }
        if banned.iter().any(|item| item == &sentence) { bail!("an ambiguous view was built") }
        if sentence.split_whitespace().any(|word| word == "it" || word == "for") { bail!("a pronoun view was built") }
        let words: Vec<&str> = sentence.split_whitespace().collect();
        let is_at = words.iter().position(|word| *word == "is").ok_or_else(|| anyhow::anyhow!("a view lost is"))?;
        let entity_at = words.iter().position(|word| *word == row.entity.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the entity"))?;
        let outcome_at = words.iter().position(|word| *word == row.outcome.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the outcome"))?;
        let context_at = words.iter().position(|word| *word == row.context.as_str()).ok_or_else(|| anyhow::anyhow!("a view lost the context"))?;
        let right = sentence == format!("at {} is {} {}", row.context, row.outcome, row.entity) || sentence == format!("at {} is not {} {}", row.context, row.outcome, row.entity);
        if right {
            if context_at > is_at || outcome_at < is_at || entity_at < outcome_at || words.last().copied() != Some(row.entity.as_str()) {
                bail!("a right dislocation moved a role");
            }
        } else if entity_at > is_at || outcome_at < is_at {
            bail!("a view put the outcome before is");
        }
        views.push(SpanRow { sentence, entity: row.entity.clone(), context: row.context.clone(), outcome: row.outcome.clone() });
    }
    Ok(views)
}

fn score_paraphrases(locked_path: &Path, side_path: &Path, paraphrases: &[route::Case]) -> Result<(usize, usize, usize, usize)> {
    let locked_head_model = LocalModel::open(locked_path)?;
    let side_head_model = LocalModel::open_deep(side_path)?;
    let locked_pointer_model = LocalModel::open(locked_path)?;
    let side_pointer_model = LocalModel::open_deep(side_path)?;
    let mut locked_head = 0usize;
    let mut side_head = 0usize;
    let mut locked_pointer = 0usize;
    let mut side_pointer = 0usize;
    for case in paraphrases {
        let locked_read = locked_head_model.read(case.input)?;
        let side_read = side_head_model.read(case.input)?;
        let locked_fields = if locked_read.mapped { format!("{}|{}|{}|{}", locked_read.entity, locked_read.context, locked_read.relation, locked_read.outcome) } else { String::new() };
        let side_fields = if side_read.mapped { format!("{}|{}|{}|{}", side_read.entity, side_read.context, side_read.relation, side_read.outcome) } else { String::new() };
        let locked_point = locked_pointer_model.point_assign(case.input, true, Assign::Greedy)?;
        let side_point = side_pointer_model.point_assign_locative(case.input, Assign::Greedy)?;
        let locked_point_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let side_point_fields = format!("{}|{}|{}|{}", side_point.entity, side_point.context, side_point.relation, side_point.outcome);
        if locked_fields == case.fields { locked_head += 1; }
        if side_fields == case.fields { side_head += 1; }
        if locked_point_fields == case.fields { locked_pointer += 1; }
        if side_point_fields == case.fields { side_pointer += 1; }
        println!(
            "anchor paraphrase `{}` head locked {} head side {} pointer locked {} pointer side {}.",
            case.input,
            shown_fields(&locked_fields),
            shown_fields(&side_fields),
            shown_fields(&locked_point_fields),
            shown_fields(&side_point_fields)
        );
    }
    Ok((locked_head, side_head, locked_pointer, side_pointer))
}

fn score_locked(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn score_locative(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign_locative(&row.sentence, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn relationship(seen: &Seen, gold: &nerve::Gold) -> bool {
    seen.relation == gold.relation && seen.context == gold.context && seen.outcome == gold.outcome
}

fn closed_role(seen: &Seen) -> bool {
    [seen.entity.as_str(), seen.context.as_str(), seen.outcome.as_str()].into_iter().any(|word| word == "at" || word == "is" || word == "not" || word == "upon" || word == "the")
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn shown_fields(value: &str) -> String {
    if value.is_empty() {
        "abstain".to_string()
    } else {
        value.split('|').map(shown).collect::<Vec<_>>().join("|")
    }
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
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn a_locative_bias_does_not_write_the_locked_reader_or_store_a_paraphrase() {
        let root = std::env::temp_dir().join(format!("maslow_v0193_anchor_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0193.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is not", "warm"), None);
        assert_eq!(session.standing("oak", "glen", "is", "cool"), None);
        assert_eq!(session.standing("sky", "day", "is", "blue"), None);
        assert!(root.join("maslow_v0193_side.safetensors").is_file());
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
