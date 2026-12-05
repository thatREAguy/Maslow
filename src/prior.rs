//! v0.10.95. Phase 1 only. Canonical nerve rows and lexicon assertions.
//! Moved views and negations are not trained. The locked reader stays at 32 bytes.

use crate::compiler::{
    relation_bias_name, train_prior, Assign, LocalModel, SpanRow, COPULA_BIAS, DEEP_PARAMETERS, LONG_PARAMETERS, NEGATION_BIAS, OPEN_WINDOW, PREP_BIAS, SWAP_MARGIN, SWAP_MARGIN_WEIGHT,
};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve;
use crate::route::{self, Kind};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 40;
const SIDE: &str = "maslow_v0195_side.safetensors";
const MEMORY: &str = "maslow_v0195.json";

const LEXICON: &[(&str, &str, &str, &str)] = &[
    ("day sky is blue", "sky", "day", "blue"),
    ("blue sky during day", "sky", "day", "blue"),
    ("by day the sky blue", "sky", "day", "blue"),
    ("night sky is dark", "sky", "night", "dark"),
    ("dark night sky above", "sky", "night", "dark"),
    ("overcast sky is gray", "sky", "overcast", "gray"),
    ("gray sky if overcast", "sky", "overcast", "gray"),
    ("day grass is green", "grass", "day", "green"),
    ("green grass by day", "grass", "day", "green"),
    ("grass green in day", "grass", "day", "green"),
    ("day snow is white", "snow", "day", "white"),
    ("white snow by day", "snow", "day", "white"),
    ("snow white in day", "snow", "day", "white"),
    ("day sun is yellow", "sun", "day", "yellow"),
    ("yellow sun by day", "sun", "day", "yellow"),
    ("sun yellow in day", "sun", "day", "yellow"),
    ("coal is black at night", "coal", "night", "black"),
    ("sky is gray in clouds", "sky", "clouds", "gray"),
    ("day snow is not green", "snow", "day", "green"),
    ("not green snow day", "snow", "day", "green"),
    ("day sky is not gray", "sky", "day", "gray"),
    ("day grass not blue", "grass", "day", "blue"),
];

#[derive(PartialEq, Eq)]
struct Seen {
    entity: String,
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0195_prior");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== PRIOR v0.10.95 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Phase 1 is the only training. A moved view is not a lesson. Phase 2 was not run.");
    let read = spawn(&exe, &root, "prior-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("blocks 2. width 64. window 64.")
        || !read.contains("phase 1 rows 24. phase 2 rows 0.")
        || !read.contains("phase 1 steps 40. phase 2 steps 0.")
        || !read.contains("lexicon phase 1 rows 18. lexicon excluded 4.")
        || !read.contains("negation in phase 1 false.")
        || !read.contains("moved view in phase 1 false.")
        || !read.contains("paraphrase in phase 1 false.")
        || !read.contains("phase 2 not run.")
        || !read.contains(&format!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}."))
        || !read.contains(&format!("prep bias {PREP_BIAS}. negation bias {NEGATION_BIAS}. copula bias {COPULA_BIAS}."))
        || !read.contains("one witness was not a lesson.")
        || !read.contains("held-out word in the lesson false.")
        || !read.contains("ledger experience changed the proposal false.")
        || !read.contains("synthetic negation stored false.")
        || !read.contains("closed word assigned false.")
        || !read.contains("relation override held true.")
        || !read.contains("leading bytes unchanged true.")
        || !read.contains(&format!("side parameters {LONG_PARAMETERS}."))
        || !read.contains("locked parameters 70235.")
        || !read.contains("position parameters added 2048.")
        || !read.contains("locked parameters added 0.")
        || !read.contains("promoted false.")
        || !read.contains("neural proposal admitted 0.")
        || !read.contains("same passed ")
        || !read.contains("moved passed ")
        || !read.contains("negation passed ")
        || !read.contains("locked pointer exact ")
        || !read.contains("side pointer exact ")
        || !read.contains("train steps 40 ")
        || !read.contains("PASS: the prior read held.")
    {
        bail!("prior read did not hold")
    }
    let reload = spawn(&exe, &root, "prior-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("side promoted false.")
        || !reload.contains("ann kept.")
        || !reload.contains("paraphrase stored false.")
        || !reload.contains("lexicon stored false.")
        || !reload.contains("phase 2 not run.")
        || !reload.contains("PASS: the prior reload held.")
    {
        bail!("prior reload did not hold")
    }
    println!("PASS: the prior protocol held. Phase 2 was not run.");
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
    let mut phase1: Vec<SpanRow> = Vec::new();
    for row in &lesson {
        if row.sentence.split_whitespace().any(|word| word == "not") { continue; }
        if row.sentence != format!("{} is {} at {}", row.entity, row.outcome, row.context) {
            bail!("phase 1 left the canonical order");
        }
        phase1.push(row.clone());
    }
    if phase1.len() != 6 { bail!("the canonical phase moved") }
    let mut lexicon_kept = 0usize;
    let mut lexicon_excluded = 0usize;
    for (sentence, entity, context, outcome) in LEXICON {
        let row = SpanRow { sentence: (*sentence).to_string(), entity: (*entity).to_string(), context: (*context).to_string(), outcome: (*outcome).to_string() };
        if sentence.split_whitespace().any(|word| word == "not") {
            lexicon_excluded += 1;
            continue;
        }
        if !sentence.split_whitespace().any(|word| word == *entity)
            || !sentence.split_whitespace().any(|word| word == *context)
            || !sentence.split_whitespace().any(|word| word == *outcome)
        {
            bail!("a lexicon span is not in its sentence");
        }
        phase1.push(row);
        lexicon_kept += 1;
    }
    if lexicon_kept != 18 || lexicon_excluded != 4 || phase1.len() != 24 { bail!("the phase 1 split moved") }
    if phase1.iter().any(|row| row.sentence.split_whitespace().any(|word| word == "not")) { bail!("a negation entered phase 1") }
    for row in &lesson {
        let moved = format!("at {} {} is {}", row.context, row.entity, row.outcome);
        let fronted = format!("is {} at {} {}", row.outcome, row.context, row.entity);
        if phase1.iter().any(|item| item.sentence == moved || item.sentence == fronted) { bail!("a moved view entered phase 1") }
    }
    for case in &paraphrases {
        if phase1.iter().any(|row| row.sentence == case.input) { bail!("a paraphrase entered phase 1") }
    }
    let mut lesson_words = BTreeSet::new();
    for row in &phase1 {
        for word in nerve::content_words(&row.sentence) {
            lesson_words.insert(word);
        }
    }
    for row in &gold {
        if phase1.iter().any(|item| item.sentence == row.sentence) { bail!("a held-out sentence was a lesson") }
        for word in nerve::content_words(&row.sentence) {
            if lesson_words.contains(&word) { bail!("a held-out word was in the lesson") }
        }
    }
    if lesson.iter().any(|row| row.sentence.contains("brass")) { bail!("a one-witness fact was a lesson") }
    let mut words = BTreeSet::new();
    for row in &phase1 {
        for word in row.sentence.split_whitespace() { words.insert(word.to_string()); }
    }
    for word in ["sky", "grass", "snow", "sun", "coal", "day", "night", "clouds"] {
        if !words.contains(word) { bail!("a lexicon word was missing") }
    }
    println!("blocks 2. width 64. window {OPEN_WINDOW}.");
    println!("phase 1 rows {}. phase 2 rows 0.", phase1.len());
    println!("phase 1 steps {STEPS}. phase 2 steps 0.");
    println!("lexicon phase 1 rows {lexicon_kept}. lexicon excluded {lexicon_excluded}.");
    println!("negation in phase 1 false.");
    println!("moved view in phase 1 false.");
    println!("paraphrase in phase 1 false.");
    println!("phase 2 not run.");
    println!("margin {SWAP_MARGIN}. margin weight {SWAP_MARGIN_WEIGHT}.");
    println!("prep bias {PREP_BIAS}. negation bias {NEGATION_BIAS}. copula bias {COPULA_BIAS}.");
    println!("one witness was not a lesson.");
    println!("held-out word in the lesson false.");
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
    let note = train_prior(&path, &side_path, &phase1, STEPS)?;
    let train_us = started.elapsed().as_micros();
    if note.steps != STEPS || note.window != OPEN_WINDOW { bail!("the prior step count moved") }
    if std::fs::read(&path)? != before || !note.source_unchanged { bail!("the side file wrote the leading checkpoint") }
    if note.parameters != LONG_PARAMETERS { bail!("the side file was not the long size") }
    let side_model = LocalModel::open_long(&side_path)?;
    if side_model.parameters() != LONG_PARAMETERS { bail!("the side reader size moved") }
    let side = score_open(&side_model, &gold)?;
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
    let mut override_held = true;
    for (row, (before_read, after_read)) in gold.iter().zip(base.iter().zip(side.iter())) {
        if closed_role(after_read) { bail!("a closed word was a role") }
        let expected = relation_bias_name(&row.sentence);
        if !expected.is_empty() && after_read.relation != expected { override_held = false; }
        println!(
            "prior `{}` base entity {} relation {} context {} outcome {}.",
            row.sentence, shown(&before_read.entity), shown(&before_read.relation), shown(&before_read.context), shown(&before_read.outcome)
        );
        println!(
            "prior `{}` side entity {} relation {} context {} outcome {} kind {}.",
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
    let (locked_pointer, side_pointer, side_override) = score_paraphrases(&path, &side_path, &paraphrases)?;
    if !side_override { override_held = false; }
    if std::fs::read(&path)? != before { bail!("the paraphrase read wrote the leading checkpoint") }
    println!("relation override held {override_held}.");
    if !override_held { bail!("the relation override did not hold") }
    let position_added = LONG_PARAMETERS - DEEP_PARAMETERS;
    println!("base entity matched {base_entity} of 4. side entity matched {side_entity} of 4.");
    println!("base relation matched {base_relation} of 4. side relation matched {side_relation} of 4.");
    println!("entity improved {}. relation improved {}.", side_entity > base_entity, side_relation > base_relation);
    println!("same passed {same_passed}. moved passed {moved_passed}. negation passed {negation_passed}.");
    println!("locked pointer exact {locked_pointer} of 20. side pointer exact {side_pointer} of 20.");
    println!("paraphrase head not scored. paraphrase stored false. phase 2 not run.");
    println!("train steps {} {train_us} us. locked forwards {locked_forwards}. side parameters {}. locked parameters {LEADING_PARAMETERS}.", note.steps, note.parameters);
    println!("position parameters added {position_added}. locked parameters added 0.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the prior read held.");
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
    if session.standing("sky", "day", "is", "blue").is_some() || session.standing("coal", "night", "is", "black").is_some() {
        bail!("a lexicon row was stored")
    }
    println!("side promoted false. ann kept. synthetic negation stored false. paraphrase stored false. lexicon stored false. phase 2 not run. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the prior reload held.");
    Ok(())
}

fn score_paraphrases(locked_path: &Path, side_path: &Path, paraphrases: &[route::Case]) -> Result<(usize, usize, bool)> {
    let locked_pointer_model = LocalModel::open(locked_path)?;
    let side_pointer_model = LocalModel::open_long(side_path)?;
    let mut locked_pointer = 0usize;
    let mut side_pointer = 0usize;
    let mut override_held = true;
    for case in paraphrases {
        let locked_point = locked_pointer_model.point_assign(case.input, true, Assign::Greedy)?;
        let side_point = side_pointer_model.point_assign_open(case.input, Assign::Greedy)?;
        let expected = relation_bias_name(case.input);
        if !expected.is_empty() && side_point.relation != expected { override_held = false; }
        let locked_fields = format!("{}|{}|{}|{}", locked_point.entity, locked_point.context, locked_point.relation, locked_point.outcome);
        let side_fields = format!("{}|{}|{}|{}", side_point.entity, side_point.context, side_point.relation, side_point.outcome);
        if locked_fields == case.fields { locked_pointer += 1; }
        if side_fields == case.fields { side_pointer += 1; }
        println!("prior paraphrase `{}` pointer locked {} pointer side {}.", case.input, shown_fields(&locked_fields), shown_fields(&side_fields));
    }
    Ok((locked_pointer, side_pointer, override_held))
}

fn score_locked(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn score_open(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign_open(&row.sentence, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn relationship(seen: &Seen, gold: &nerve::Gold) -> bool {
    seen.relation == gold.relation && seen.context == gold.context && seen.outcome == gold.outcome
}

fn closed_role(seen: &Seen) -> bool {
    [seen.entity.as_str(), seen.context.as_str(), seen.outcome.as_str()].into_iter().any(|word| {
        word == "at" || word == "is" || word == "not" || word == "upon" || word == "the" || word == "in" || word == "by" || word == "during" || word == "while"
            || word == "looks" || word == "appears" || word == "makes" || word == "covers" || word == "a" || word == "an"
    })
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn shown_fields(value: &str) -> String {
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
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn phase_1_does_not_train_a_moved_view_or_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0195_prior_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0195.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("sky", "day", "is", "blue"), None);
        assert!(root.join("maslow_v0195_side.safetensors").is_file());
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
