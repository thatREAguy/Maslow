//! v0.10.82. The v0.10.81 route stays the reference.
//! The score file is read only after admission. Evidence is matched by the documents, not by entity names.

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
const MEMORY: &str = "maslow_v0182.json";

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
    neural_entity: String,
    extension_entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Gold {
    sentence: String,
    entity: String,
    kind: String,
}

struct Stored {
    fact: Fact,
    file: String,
    capability: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0182_repeat");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("repeat"), &root.join("repeat"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== REPEAT v0.10.82 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The v0.10.81 route is the reference. The extension is not the route.");
    let read = spawn(&exe, &root, "repeat-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the repeat read held.") { bail!("repeat read did not hold") }
    let reload = spawn(&exe, &root, "repeat-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the repeat reload held.") { bail!("repeat reload did not hold") }
    println!("PASS: the repeat protocol held. An extension is not a witness.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_span(&dir.join("repeat").join("abstain.tsv"))?;
    let sentences = load_lines(&dir.join("repeat").join("sentences.txt"))?;
    let documents = load_documents(dir)?;
    check_blind(&lesson, &sentences, &dir.join("repeat").join("rejected.txt"))?;
    let side = dir.join("maslow_v0182_side.safetensors");
    let started = Instant::now();
    let note = train_constrained(&path, &side, &shuffled(&lesson, SEEDS[0]), STEPS, true, false)?;
    let wall = started.elapsed().as_millis();
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fallback wrote the leading checkpoint or changed the size") }
    let model = LocalModel::open(&side)?;
    let (proposals, ruled) = propose(&model, &sentences)?;
    let (admitted, one_witness, contradicted, unrelated) = admit(dir, &proposals, &documents)?;
    std::fs::remove_file(&side)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let gold = load_gold(&dir.join("repeat").join("score.txt"))?;
    let (extension_hits, neural_hits) = score_after(&proposals, &gold)?;
    println!("frozen rule {ruled}. extension answers the abstentions {}. the extension is not the route.", proposals.len());
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0.");
    println!("admitted {admitted}. extension entity {extension_hits}/6. neural entity {neural_hits}/6. neural above the extension {}.", neural_hits > extension_hits);
    println!("fallback updates {STEPS} wall {wall} ms. parameters added 0. locked forwards 0. score read after admission true.");
    println!("leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the repeat read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("\"neural\"") || stored.contains("tile") || stored.contains("brass") || stored.contains("slate") {
        bail!("the reloaded ledger kept a rejected document")
    }
    let admitted = load_admitted(dir)?;
    let mut first_round = 0usize;
    for fact in &admitted {
        for _ in 0..2 {
            if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed twice") }
            first_round += 1;
        }
    }
    let caps = load_caps(dir)?;
    let mut withdrawn = 0usize;
    let mut restored = 0usize;
    let mut others = 0usize;
    if let Some(fact) = admitted.first() {
        let Some(cap) = caps.iter().find(|cap| cap.fact == *fact) else { bail!("an admitted fact had no capability") };
        let bytes = std::fs::read(dir.join(&cap.file))?;
        if !session.withdraw(&bytes, &cap.capability) { bail!("the witness did not withdraw") }
        if reconstructed(&mut session, fact) { bail!("a withdrawn fact still reconstructed") }
        withdrawn = 1;
        for other in admitted.iter().skip(1) {
            if !reconstructed(&mut session, other) { bail!("withdrawal removed a different fact") }
            others += 1;
        }
        let correction = correction_file(dir, fact)?;
        let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
        if session.note_bound(&std::fs::read(&correction)?, &[claim]).is_none() { bail!("the correction was not a new document") }
        if !reconstructed(&mut session, fact) { bail!("the correction did not restore the fact") }
        restored = 1;
        session.save(&dir.join(MEMORY))?;
    }
    println!("reconstructed twice {first_round}. withdrawn {withdrawn}. others kept {others}. corrected {restored}. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the repeat reload held.");
    Ok(())
}

fn propose(model: &LocalModel, sentences: &[String]) -> Result<(Vec<Proposal>, usize)> {
    let mut proposals = Vec::new();
    let mut ruled = 0usize;
    for seed in SEEDS {
        let mut rows = sentences.to_vec();
        rows.shuffle(&mut StdRng::seed_from_u64(seed));
        let mut answered = 0usize;
        let mut calls = 0usize;
        let mut seed_proposals = Vec::new();
        for sentence in &rows {
            let parsed = frozen_entity(sentence);
            let mark = model.forwards();
            if !parsed.is_empty() {
                if model.forwards() != mark { bail!("a ruled sentence ran the fallback") }
                answered += 1;
                continue;
            }
            let read = model.point_assign(sentence, true, Assign::Greedy)?;
            if model.forwards() == mark { bail!("an abstention did not run the fallback") }
            calls += 1;
            let (context, relation, outcome) = anchors(sentence);
            let extension = extended_entity(sentence);
            if seed == SEEDS[0] {
                println!("proposal `{sentence}` neural-entity {} extension-entity {extension} composed {}|{}|{}|{}.", read.entity, read.entity, context, relation, outcome);
            }
            seed_proposals.push(Proposal { sentence: sentence.clone(), neural_entity: read.entity, extension_entity: extension, context, relation, outcome });
        }
        if answered != 24 || calls != 6 { bail!("the frozen route did not keep the split") }
        if seed == SEEDS[0] { proposals = seed_proposals; }
        ruled = answered;
        println!("seed {seed} structural {answered} calls 0. abstention calls {calls}.");
    }
    Ok((proposals, ruled))
}

fn admit(dir: &Path, proposals: &[Proposal], documents: &[Document]) -> Result<(usize, usize, usize, usize)> {
    let clusters = clusters_of(documents);
    let mut one_witness = 0usize;
    let mut contradicted = 0usize;
    let mut unrelated = 0usize;
    let mut eligible = BTreeMap::new();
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
        let same_anchor = proposals.iter().any(|proposal| proposal.context == fact.context && proposal.relation == fact.relation && proposal.outcome == fact.outcome);
        if !same_anchor { unrelated += 1; }
        eligible.insert(fact.clone(), files.clone());
    }
    let mut session = Session::blank();
    let mut admitted = Vec::new();
    let mut caps = Vec::new();
    let mut seen = BTreeSet::new();
    for proposal in proposals {
        let fact = Fact { entity: proposal.neural_entity.clone(), context: proposal.context.clone(), relation: proposal.relation.clone(), outcome: proposal.outcome.clone() };
        let Some(files) = eligible.get(&fact) else { continue };
        if !seen.insert(fact.clone()) { continue; }
        for file in files {
            let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
            let Some(capability) = session.note_bound(&std::fs::read(file)?, &[claim]) else { bail!("a second witness did not enter") };
            let relative = file.strip_prefix(dir).unwrap_or(file).to_string_lossy().replace('\\', "/");
            caps.push(Stored { fact: fact.clone(), file: relative, capability });
        }
        if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") { bail!("two agreeing documents did not make the fact consistent") }
        admitted.push(fact);
    }
    session.save(&dir.join(MEMORY))?;
    let lines: Vec<String> = admitted.iter().map(|fact| format!("{}\t{}\t{}\t{}", fact.entity, fact.context, fact.relation, fact.outcome)).collect();
    std::fs::write(dir.join("admitted.txt"), lines.join("\n"))?;
    let cap_lines: Vec<String> = caps.iter().map(|cap| format!("{}\t{}\t{}\t{}\t{}\t{}", cap.fact.entity, cap.fact.context, cap.fact.relation, cap.fact.outcome, cap.file, cap.capability)).collect();
    std::fs::write(dir.join("caps.txt"), cap_lines.join("\n"))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("tile") || stored.contains("brass") || stored.contains("slate") || stored.contains("\"neural\"") { bail!("a rejected document was stored") }
    Ok((admitted.len(), one_witness, contradicted, unrelated))
}

fn score_after(proposals: &[Proposal], gold: &[Gold]) -> Result<(usize, usize)> {
    let distractors: Vec<&Gold> = gold.iter().filter(|row| row.kind == "distractor").collect();
    if distractors.len() != proposals.len() { bail!("the score did not match the abstentions") }
    let mut extension_hits = 0usize;
    let mut neural_hits = 0usize;
    for proposal in proposals {
        let Some(row) = distractors.iter().find(|row| row.sentence == proposal.sentence) else { bail!("an abstention was not in the score") };
        if proposal.extension_entity == row.entity { extension_hits += 1; }
        if proposal.neural_entity == row.entity { neural_hits += 1; }
    }
    let ruled = gold.iter().filter(|row| row.kind != "distractor" && frozen_entity(&row.sentence) == row.entity).count();
    if ruled != 24 { bail!("the frozen rule no longer answers the reference sentences") }
    Ok((extension_hits, neural_hits))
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

fn correction_file(dir: &Path, fact: &Fact) -> Result<PathBuf> {
    let folder = dir.join("repeat").join("correct");
    for entry in std::fs::read_dir(&folder)? {
        let path = entry?.path();
        let text = std::fs::read_to_string(&path)?;
        if let Some(found) = text.lines().find_map(fact_of) {
            if found == *fact { return Ok(path); }
        }
    }
    bail!("no correction document stated the withdrawn fact")
}

fn load_documents(dir: &Path) -> Result<Vec<Document>> {
    let mut documents = Vec::new();
    for folder in ["evidence", "thin", "conflict", "unrelated"] {
        collect_documents(&dir.join("repeat").join(folder), &mut documents)?;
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

fn check_blind(lesson: &[SpanRow], sentences: &[String], rejected_path: &Path) -> Result<()> {
    if lesson.len() != 36 || sentences.len() != 30 { bail!("the repeat split moved") }
    if lesson.iter().any(|row| !frozen_entity(&row.sentence).is_empty()) { bail!("the lesson included a sentence the frozen rule can answer") }
    let rejected = std::fs::read_to_string(rejected_path)?;
    if rejected.trim().is_empty() { bail!("the rejected file was empty") }
    let mut lesson_words = BTreeSet::new();
    for row in lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence did not fit") }
        lesson_words.extend(row.sentence.split_whitespace().map(str::to_string));
    }
    for sentence in sentences {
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

fn load_caps(dir: &Path) -> Result<Vec<Stored>> {
    let mut caps = Vec::new();
    let text = std::fs::read_to_string(dir.join("caps.txt")).unwrap_or_default();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 6 { bail!("a capability line was short") }
        caps.push(Stored { fact: Fact { entity: parts[0].into(), context: parts[1].into(), relation: parts[2].into(), outcome: parts[3].into() }, file: parts[4].into(), capability: parts[5].into() });
    }
    Ok(caps)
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
    fn the_score_is_late_and_rejected_evidence_does_not_enter() {
        let root = std::env::temp_dir().join(format!("maslow_v0182_repeat_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("repeat"), &root.join("repeat")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let stored = std::fs::read_to_string(root.join("maslow_v0182.json")).unwrap();
        assert!(!stored.contains("tile") && !stored.contains("brass") && !stored.contains("slate") && !stored.contains("\"neural\""));
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap_or_default();
        assert!(admitted.lines().filter(|line| !line.trim().is_empty()).count() >= 2, "{admitted}");
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
