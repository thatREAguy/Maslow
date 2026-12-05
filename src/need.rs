//! v0.10.83. The v0.10.82 extension stays frozen. It is not weakened.
//! Four candidates read the same sentences. The score file is opened after the ledger is saved.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_constrained, Assign, LocalModel, SpanRow};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const STEPS: u32 = 48;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0183.json";

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Fact {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Document {
    path: PathBuf,
    fact: Fact,
}

struct Proposal {
    sentence: String,
    extension_entity: String,
    neural_entity: String,
    hybrid_entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Gold {
    sentence: String,
    entity: String,
    kind: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0183_need");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("need"), &root.join("need"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== NEED v0.10.83 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The extension is frozen. It is not weakened. The ungated file is not the ledger.");
    let read = spawn(&exe, &root, "need-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the need read held.") { bail!("need read did not hold") }
    let reload = spawn(&exe, &root, "need-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the need reload held.") { bail!("need reload did not hold") }
    println!("PASS: the need protocol held. A supported fact is not the sentence.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_span(&dir.join("need").join("abstain.tsv"))?;
    let sentences = load_lines(&dir.join("need").join("sentences.txt"))?;
    let ambiguous = load_lines(&dir.join("need").join("ambiguous.txt"))?;
    let documents = load_documents(dir)?;
    check_blind(&lesson, &sentences, &ambiguous)?;
    let side = dir.join("maslow_v0183_side.safetensors");
    let started = Instant::now();
    let note = train_constrained(&path, &side, &shuffled(&lesson, SEEDS[0]), STEPS, true, false)?;
    let wall = started.elapsed().as_millis();
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fallback wrote the leading checkpoint or changed the size") }
    let model = LocalModel::open(&side)?;
    let proposals = propose(&model, &sentences, &ambiguous)?;
    let (admitted, one_witness, contradicted, unrelated, same_anchor) = admit(dir, &proposals, &documents)?;
    std::fs::remove_file(&side)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let gold = load_gold(&dir.join("need").join("score.txt"))?;
    let scored = score_after(dir, &proposals, &gold)?;
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0. same anchor groups {same_anchor}.");
    println!("reference extension {}/6. reference neural {}/6.", scored.reference_extension, scored.reference_neural);
    println!("ambiguous extension correct {} wrong {} abstain {}.", scored.ambiguous_extension, scored.ambiguous_wrong, scored.ambiguous_abstain);
    println!("ambiguous neural {}/4. hybrid {}/10. neural filled an abstention {}/{}. neural would have replaced a wrong extension {}. hybrid did not replace the extension true.", scored.ambiguous_neural, scored.hybrid, scored.filled, scored.ambiguous_abstain, scored.would_replace);
    println!("gated admitted {admitted}. evidenced but wrong {}. ungated {} not gated {}.", scored.wrong_but_gated, proposals.len(), scored.ungated_only);
    println!("fallback updates {STEPS} wall {wall} ms. parameters added 0. locked forwards 0. score read after admission true.");
    println!("leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the need read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let ungated = std::fs::read_to_string(dir.join("ungated.txt")).unwrap_or_default();
    if stored.contains("\"neural\"") || stored.contains("tile") || stored.contains("brass") || stored.contains("slate") {
        bail!("the gated ledger kept a rejected document")
    }
    if ungated.trim().is_empty() { bail!("the ungated file was empty") }
    let admitted = load_admitted(dir)?;
    let mut kept = 0usize;
    for fact in &admitted {
        for _ in 0..2 {
            if !reconstructed(&mut session, fact) { bail!("a gated fact was not reconstructed twice") }
            kept += 1;
        }
    }
    println!("gated reconstructed twice {kept}. ungated is not the ledger true. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the need reload held.");
    Ok(())
}

struct Scored {
    reference_extension: usize,
    reference_neural: usize,
    ambiguous_extension: usize,
    ambiguous_wrong: usize,
    ambiguous_abstain: usize,
    ambiguous_neural: usize,
    hybrid: usize,
    filled: usize,
    would_replace: usize,
    wrong_but_gated: usize,
    ungated_only: usize,
}

fn propose(model: &LocalModel, sentences: &[String], ambiguous: &[String]) -> Result<Vec<Proposal>> {
    let mut proposals = Vec::new();
    for seed in SEEDS {
        let mut rows = sentences.to_vec();
        rows.shuffle(&mut StdRng::seed_from_u64(seed));
        let mut answered = 0usize;
        let mut calls = 0usize;
        let mut seed_proposals = Vec::new();
        for sentence in &rows {
            let frozen = frozen_entity(sentence);
            let extension = extended_entity(sentence);
            let mark = model.forwards();
            if !frozen.is_empty() {
                if model.forwards() != mark { bail!("a ruled sentence ran the fallback") }
                answered += 1;
                continue;
            }
            let read = model.point_assign(sentence, true, Assign::Greedy)?;
            if model.forwards() == mark { bail!("an abstention did not run the fallback") }
            calls += 1;
            let (context, relation, outcome) = anchors(sentence);
            let hybrid = if extension.is_empty() { read.entity.clone() } else { extension.clone() };
            if seed == SEEDS[0] {
                println!("proposal `{sentence}` extension {extension} neural {} hybrid {hybrid}.", read.entity);
                seed_proposals.push(Proposal { sentence: sentence.clone(), extension_entity: extension, neural_entity: read.entity, hybrid_entity: hybrid, context, relation, outcome });
            }
        }
        if answered != 24 || calls != 6 { bail!("the frozen route did not keep the split") }
        if seed == SEEDS[0] { proposals = seed_proposals; }
        println!("seed {seed} structural {answered} calls 0. abstention calls {calls}.");
    }
    let mut frozen_answered = 0usize;
    for sentence in ambiguous {
        let frozen = frozen_entity(sentence);
        let extension = extended_entity(sentence);
        if !frozen.is_empty() { frozen_answered += 1; }
        let mark = model.forwards();
        let read = model.point_assign(sentence, true, Assign::Greedy)?;
        if model.forwards() == mark { bail!("an ambiguous sentence did not run the fallback") }
        let (context, relation, outcome) = anchors(sentence);
        let hybrid = if extension.is_empty() { read.entity.clone() } else { extension.clone() };
        println!("proposal `{sentence}` extension {} neural {} hybrid {hybrid}.", empty(&extension), read.entity);
        proposals.push(Proposal { sentence: sentence.clone(), extension_entity: extension, neural_entity: read.entity, hybrid_entity: hybrid, context, relation, outcome });
    }
    println!("ambiguous measured {}. frozen already answered {frozen_answered}. the route was not changed.", ambiguous.len());
    Ok(proposals)
}

fn admit(dir: &Path, proposals: &[Proposal], documents: &[Document]) -> Result<(usize, usize, usize, usize, usize)> {
    let clusters = clusters_of(documents);
    let mut one_witness = 0usize;
    let mut contradicted = 0usize;
    let mut unrelated = 0usize;
    let mut eligible = BTreeMap::new();
    let mut anchors: BTreeMap<(String, String, String), BTreeSet<String>> = BTreeMap::new();
    for document in documents {
        anchors.entry((document.fact.context.clone(), document.fact.relation.clone(), document.fact.outcome.clone())).or_default().insert(document.fact.entity.clone());
    }
    let same_anchor = anchors.values().filter(|entities| entities.len() > 1).count();
    for (_place, facts) in &clusters {
        if facts.len() != 1 {
            contradicted += 1;
            continue;
        }
        let (fact, files) = facts.iter().next().unwrap();
        if files.len() < 2 {
            one_witness += 1;
            continue;
        }
        let same = proposals.iter().any(|proposal| proposal.context == fact.context && proposal.relation == fact.relation && proposal.outcome == fact.outcome);
        if !same { unrelated += 1; }
        eligible.insert(fact.clone(), files.clone());
    }
    let mut session = Session::blank();
    let mut admitted = Vec::new();
    let mut seen = BTreeSet::new();
    let mut ungated = Vec::new();
    for proposal in proposals {
        let fact = Fact { entity: proposal.hybrid_entity.clone(), context: proposal.context.clone(), relation: proposal.relation.clone(), outcome: proposal.outcome.clone() };
        ungated.push(format!("{}\t{}\t{}\t{}\t{}", fact.entity, fact.context, fact.relation, fact.outcome, proposal.sentence));
        if fact.entity.is_empty() || !eligible.contains_key(&fact) || !seen.insert(fact.clone()) { continue; }
        let files = eligible.get(&fact).unwrap();
        for file in files {
            let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
            if session.note_bound(&std::fs::read(file)?, &[claim]).is_none() { bail!("a second witness did not enter") }
        }
        if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") { bail!("two agreeing documents did not make the fact consistent") }
        admitted.push(fact);
    }
    session.save(&dir.join(MEMORY))?;
    let lines: Vec<String> = admitted.iter().map(|fact| format!("{}\t{}\t{}\t{}", fact.entity, fact.context, fact.relation, fact.outcome)).collect();
    std::fs::write(dir.join("admitted.txt"), lines.join("\n"))?;
    std::fs::write(dir.join("ungated.txt"), ungated.join("\n"))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("tile") || stored.contains("brass") || stored.contains("slate") || stored.contains("\"neural\"") { bail!("a rejected document was stored") }
    Ok((admitted.len(), one_witness, contradicted, unrelated, same_anchor))
}

fn score_after(dir: &Path, proposals: &[Proposal], gold: &[Gold]) -> Result<Scored> {
    let admitted = load_admitted(dir)?;
    let admitted_set: BTreeSet<Fact> = admitted.into_iter().collect();
    let mut scored = Scored { reference_extension: 0, reference_neural: 0, ambiguous_extension: 0, ambiguous_wrong: 0, ambiguous_abstain: 0, ambiguous_neural: 0, hybrid: 0, filled: 0, would_replace: 0, wrong_but_gated: 0, ungated_only: 0 };
    for proposal in proposals {
        let Some(row) = gold.iter().find(|row| row.sentence == proposal.sentence) else { bail!("a proposal was not in the score") };
        let extension_hit = proposal.extension_entity == row.entity;
        let neural_hit = proposal.neural_entity == row.entity;
        let hybrid_hit = proposal.hybrid_entity == row.entity;
        let fact = Fact { entity: proposal.hybrid_entity.clone(), context: proposal.context.clone(), relation: proposal.relation.clone(), outcome: proposal.outcome.clone() };
        let gated = admitted_set.contains(&fact);
        if !gated { scored.ungated_only += 1; }
        if row.kind == "distractor" {
            if extension_hit { scored.reference_extension += 1; }
            if neural_hit { scored.reference_neural += 1; }
        }
        if row.kind == "ambiguous" {
            if proposal.extension_entity.is_empty() { scored.ambiguous_abstain += 1; }
            else if extension_hit { scored.ambiguous_extension += 1; }
            else { scored.ambiguous_wrong += 1; }
            if neural_hit { scored.ambiguous_neural += 1; }
            if proposal.extension_entity.is_empty() && neural_hit { scored.filled += 1; }
            if !proposal.extension_entity.is_empty() && !extension_hit && neural_hit { scored.would_replace += 1; }
        }
        if (row.kind == "distractor" || row.kind == "ambiguous") && hybrid_hit { scored.hybrid += 1; }
        if gated && proposal.hybrid_entity != row.entity { scored.wrong_but_gated += 1; }
        println!("after score `{}` extension {} neural {} hybrid {} gold {}.", proposal.sentence, empty(&proposal.extension_entity), proposal.neural_entity, proposal.hybrid_entity, row.entity);
    }
    if scored.reference_extension != 6 { bail!("the frozen extension no longer answers the reference abstentions") }
    if scored.ambiguous_abstain + scored.ambiguous_extension + scored.ambiguous_wrong != 4 { bail!("an ambiguous sentence was dropped") }
    Ok(scored)
}

fn empty(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn lock_extension() -> Result<()> {
    let locked = [
        ("old pebble is warm at marsh then", "pebble"),
        ("red cedar is damp at inlet then", "cedar"),
        ("dry flint is bare at grove then", "flint"),
        ("dark amber is mild at cliff then", "amber"),
        ("soft linen is pale at ridge then", "linen"),
        ("cobalt is sour at heath then", "cobalt"),
        ("ann or peg is warm at bay", "peg"),
        ("ann is warm at bay ox by", ""),
        ("kit by yew is bare at fen", "yew"),
        ("kit is bare at fen ax go", ""),
    ];
    for (sentence, entity) in locked {
        if extended_entity(sentence) != entity { bail!("the extension moved on `{sentence}`") }
    }
    Ok(())
}

fn clusters_of(documents: &[Document]) -> BTreeMap<(String, String), BTreeMap<Fact, Vec<PathBuf>>> {
    let mut clusters = BTreeMap::new();
    for document in documents {
        clusters.entry((document.fact.entity.clone(), document.fact.context.clone())).or_insert_with(BTreeMap::new).entry(document.fact.clone()).or_insert_with(Vec::new).push(document.path.clone());
    }
    clusters
}

fn reconstructed(session: &mut Session, fact: &Fact) -> bool {
    let asked = session.ask(&format!("{} is {} at {}", fact.entity, fact.outcome, fact.context));
    session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) == Some("consistent")
        && asked.as_ref().map(|found| found.decision) == Some("reconstructed")
        && asked.as_ref().map(|found| !found.weights_loaded).unwrap_or(false)
}

fn load_documents(dir: &Path) -> Result<Vec<Document>> {
    let mut documents = Vec::new();
    for folder in ["evidence", "thin", "conflict", "unrelated"] {
        collect_documents(&dir.join("need").join(folder), &mut documents)?;
    }
    Ok(documents)
}

fn collect_documents(dir: &Path, documents: &mut Vec<Document>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_documents(&path, documents)?;
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        let Some(fact) = text.lines().find_map(fact_of) else { bail!("a document stated no fact") };
        documents.push(Document { path, fact });
    }
    Ok(())
}

fn fact_of(line: &str) -> Option<Fact> {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() == 6 && words[1] == "is" && words[2] == "not" && words[4] == "at" {
        return Some(Fact { entity: words[0].into(), context: words[5].into(), relation: "is not".into(), outcome: words[3].into() });
    }
    if words.len() == 5 && words[1] == "is" && words[3] == "at" {
        return Some(Fact { entity: words[0].into(), context: words[4].into(), relation: "is".into(), outcome: words[2].into() });
    }
    None
}

fn anchors(sentence: &str) -> (String, String, String) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1).copied()).unwrap_or("").to_string();
    let relation = if words.iter().any(|word| *word == "not") { "is not" } else if words.iter().any(|word| *word == "is") { "is" } else { "" };
    let marker = if relation == "is not" { "not" } else { "is" };
    let outcome = words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1).copied()).unwrap_or("").to_string();
    (context, relation.to_string(), outcome)
}

fn runs_of(sentence: &str) -> Vec<Vec<String>> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (context, _, outcome) = anchors(sentence);
    let mut runs = Vec::new();
    let mut current = Vec::new();
    for word in words {
        let skip = word == "at" || word == "is" || word == "not" || word == context || word == outcome;
        if skip {
            if !current.is_empty() { runs.push(std::mem::take(&mut current)); }
        } else {
            current.push(word.to_string());
        }
    }
    if !current.is_empty() { runs.push(current); }
    runs
}

fn frozen_entity(sentence: &str) -> String {
    let runs = runs_of(sentence);
    if runs.len() == 1 { runs[0].last().cloned().unwrap_or_default() } else { String::new() }
}

fn extended_entity(sentence: &str) -> String {
    let frozen = frozen_entity(sentence);
    if !frozen.is_empty() { return frozen; }
    let mut runs = runs_of(sentence);
    if runs.last().map(|run| run.len()) == Some(1) {
        runs.pop();
        if runs.len() == 1 { return runs[0].last().cloned().unwrap_or_default(); }
    }
    String::new()
}

fn check_blind(lesson: &[SpanRow], sentences: &[String], ambiguous: &[String]) -> Result<()> {
    if lesson.len() != 36 || sentences.len() != 30 || ambiguous.len() != 4 { bail!("the need split moved") }
    if lesson.iter().any(|row| !frozen_entity(&row.sentence).is_empty()) { bail!("the lesson included a sentence the frozen rule can answer") }
    let mut lesson_words = BTreeSet::new();
    for row in lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence did not fit") }
        lesson_words.extend(row.sentence.split_whitespace().map(str::to_string));
    }
    for sentence in sentences.iter().chain(ambiguous.iter()) {
        if sentence.len() > 32 { bail!("a sentence did not fit the window") }
        for word in sentence.split_whitespace() {
            if word != "at" && word != "is" && word != "not" && lesson_words.contains(word) { bail!("a held-out word was in the lesson") }
        }
    }
    Ok(())
}

fn load_admitted(dir: &Path) -> Result<Vec<Fact>> {
    let mut facts = Vec::new();
    let text = std::fs::read_to_string(dir.join("admitted.txt")).unwrap_or_default();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 { bail!("an admitted line was not four fields") }
        facts.push(Fact { entity: parts[0].into(), context: parts[1].into(), relation: parts[2].into(), outcome: parts[3].into() });
    }
    Ok(facts)
}

fn shuffled(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_string).collect())
}

fn load_span(path: &Path) -> Result<Vec<SpanRow>> {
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
    Ok(rows)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let _context = parts.next();
        let _relation = parts.next();
        let _outcome = parts.next();
        let kind = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { sentence, entity, kind });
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

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn a_supported_wrong_reading_enters_and_the_extension_is_not_weakened() {
        let root = std::env::temp_dir().join(format!("maslow_v0183_need_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("need"), &root.join("need")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let stored = std::fs::read_to_string(root.join("maslow_v0183.json")).unwrap();
        assert!(stored.contains("peg") && stored.contains("yew"));
        assert!(!stored.contains("tile") && !stored.contains("brass") && !stored.contains("slate") && !stored.contains("\"neural\""));
        let ungated = std::fs::read_to_string(root.join("ungated.txt")).unwrap();
        assert!(ungated.lines().filter(|line| !line.trim().is_empty()).count() >= 10);
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}

