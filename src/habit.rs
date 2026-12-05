//! v0.10.85. The resolution process is kept, not only the noun it chose.
//! The evidence gate stays at two documents. No parameter is added.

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
const MEMORY: &str = "maslow_v0185.json";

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

#[derive(Clone)]
struct Proposal {
    sentence: String,
    extension_entity: String,
    neural_entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Gold {
    sentence: String,
    entity: String,
    kind: String,
}

#[derive(Clone)]
struct Note {
    sentence: String,
    subject: String,
}

struct Pattern {
    name: String,
    votes: usize,
    conflicted: usize,
}

struct Kept {
    path: PathBuf,
    capability: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0185_habit");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("habit"), &root.join("habit"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== HABIT v0.10.85 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The gate stays at two documents. A pattern is not a stored noun.");
    let read = spawn(&exe, &root, "habit-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the habit read held.") { bail!("habit read did not hold") }
    let reload = spawn(&exe, &root, "habit-reload")?;
    println!("{reload}");
    if !reload.contains("before withdrawal pattern true") || !reload.contains("after withdrawal pattern false") || !reload.contains("PASS: the habit reload held.") {
        bail!("habit reload did not hold")
    }
    println!("PASS: the habit protocol held. A pattern is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_span(&dir.join("habit").join("abstain.tsv"))?;
    let sentences = load_lines(&dir.join("habit").join("sentences.txt"))?;
    let ambiguous = load_lines(&dir.join("habit").join("ambiguous.txt"))?;
    let transfer = load_lines(&dir.join("habit").join("transfer.txt"))?;
    let uncovered = load_lines(&dir.join("habit").join("uncovered.txt"))?;
    let conflicted = load_lines(&dir.join("habit").join("conflicted.txt"))?;
    let documents = load_documents(dir)?;
    check_blind(&lesson, &sentences, &ambiguous, &transfer, &uncovered, &conflicted)?;
    let side = dir.join("maslow_v0185_side.safetensors");
    let started = Instant::now();
    let note = train_constrained(&path, &side, &shuffled(&lesson, SEEDS[0]), STEPS, true, false)?;
    let wall = started.elapsed().as_millis();
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fallback wrote the leading checkpoint or changed the size") }
    let model = LocalModel::open(&side)?;
    let regression = propose(&model, &sentences, &ambiguous)?;
    let (eligible, one_witness, contradicted, unrelated, same_anchor) = index_documents(&documents, &regression);
    let mut session = Session::blank();
    let (first, competing) = first_pass(&mut session, &regression, &eligible)?;
    if competing != 4 { bail!("a sentence with two supported nouns was not held") }
    if first.iter().any(|fact| matches!(fact.entity.as_str(), "ann" | "peg" | "kit" | "yew" | "ox" | "ax")) {
        bail!("a competing noun was admitted before it was named")
    }
    let notes = load_notes(&dir.join("habit").join("clarify"))?;
    let named = clarify(&mut session, &notes, &regression, &eligible, &first)?;
    let pattern = pattern_of(&notes, &regression, &eligible)?;
    if pattern.name != "leftmost" || pattern.votes != 4 || pattern.conflicted != 0 { bail!("the corrected exposures did not agree") }
    let peg_docs = documents.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = documents.iter().filter(|doc| doc.fact.entity == "ann").count();
    if peg_docs <= ann_docs { bail!("the extra documents did not leave peg with the larger count") }
    let blocked = pattern_of(&with_correction(&notes, &regression, &eligible)?, &regression, &eligible)?;
    if blocked.name != "none" || blocked.conflicted != 1 { bail!("a contradictory naming did not block the pattern") }
    println!("regression admitted before clarification {}. named {}. competing {competing}.", first.len(), named.len());
    println!("pattern {} votes {} conflicted {}. correction blocks the pattern true.", pattern.name, pattern.votes, pattern.conflicted);
    println!("peg documents {peg_docs}. ann documents {ann_docs}. larger count was not selected true.");
    let held_out = transfer.iter().chain(uncovered.iter()).chain(conflicted.iter()).cloned().collect::<Vec<_>>();
    let mark = model.forwards();
    for sentence in &held_out {
        let seen = model.forwards();
        let _ = model.point_assign(sentence, true, Assign::Greedy)?;
        if model.forwards() == seen { bail!("a held-out sentence did not open the reader before the pattern") }
    }
    let calls_before = model.forwards() - mark;
    let conflicts = load_notes(&dir.join("habit").join("conflict-clarify"))?;
    let mark = model.forwards();
    let mut kept = Vec::new();
    let mut transferred = 0usize;
    for sentence in &transfer {
        let proposal = bare(sentence);
        if local_conflict(&conflicts, &proposal, &eligible) { bail!("a transfer sentence was treated as conflicted") }
        let Some(entity) = apply_pattern(&pattern, &proposal, &eligible) else { bail!("the pattern did not transfer") };
        kept.extend(store(&mut session, &fact_for(&proposal, &entity), &eligible)?);
        transferred += 1;
        println!("transfer `{sentence}` pattern {entity}.");
    }
    for sentence in &conflicted {
        let proposal = bare(sentence);
        if !local_conflict(&conflicts, &proposal, &eligible) { bail!("conflicting clarifications were ignored") }
        if apply_pattern(&pattern, &proposal, &eligible).is_none() { bail!("the conflict was not on a pattern sentence") }
        println!("conflict `{sentence}` blocked. the pattern was not applied.");
    }
    if model.forwards() != mark { bail!("the pattern opened the reader") }
    let mark = model.forwards();
    for sentence in &uncovered {
        let read = model.point_assign(sentence, true, Assign::Greedy)?;
        let mut proposal = bare(sentence);
        proposal.neural_entity = read.entity;
        if let Some(entity) = grounded(&proposal, &eligible) {
            let fact = fact_for(&proposal, &entity);
            if eligible.contains_key(&fact) {
                kept.extend(store(&mut session, &fact, &eligible)?);
                println!("uncovered `{sentence}` grounded {entity}.");
            } else {
                println!("uncovered `{sentence}` grounded {entity} failed the gate.");
            }
        } else {
            println!("uncovered `{sentence}` not grounded.");
        }
    }
    let calls_after = model.forwards() - mark;
    if calls_after == 0 { bail!("an uncovered sentence did not open the reader") }
    if calls_before <= calls_after { bail!("consolidation did not reduce the held-out forwards") }
    let mut admitted = first.clone();
    admitted.extend(named);
    for item in &kept {
        let fact = fact_at(&documents, item);
        if fact.entity.is_empty() { bail!("a stored witness did not match a document") }
        if !admitted.contains(&fact) { admitted.push(fact); }
    }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    write_kept(dir, &kept)?;
    std::fs::remove_file(&side)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let admitted_text = std::fs::read_to_string(dir.join("admitted.txt"))?;
    for noun in ["peg", "yew", "ash", "rue", "fig", "yam", "brass", "tile", "slate"] {
        if admitted_text.lines().any(|line| line.split('\t').next() == Some(noun)) { bail!("a refused noun was stored") }
    }
    let gold = load_gold(&dir.join("habit").join("score.txt"))?;
    let wrong = wrong_after(&admitted, &regression, &transfer, &uncovered, &conflicted, &gold)?;
    if wrong != 0 { bail!("an incorrect noun was admitted") }
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0. same anchor groups {same_anchor}.");
    println!("held-out before {calls_before}. held-out after {calls_after}. transferred {transferred}. conflicted admitted 0.");
    println!("evidenced but wrong {wrong}. score read after admission true. fallback updates {STEPS} wall {wall} ms.");
    println!("parameters added 0. the gate remained two documents true. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the habit read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let documents = load_documents(dir)?;
    let ambiguous = load_lines(&dir.join("habit").join("ambiguous.txt"))?;
    let transfer = load_lines(&dir.join("habit").join("transfer.txt"))?;
    let regression = ambiguous.iter().map(|sentence| bare(sentence)).collect::<Vec<_>>();
    let (eligible, _, _, _, _) = index_documents(&documents, &regression);
    let notes = load_notes(&dir.join("habit").join("clarify"))?;
    let pattern = pattern_of(&notes, &regression, &eligible)?;
    if pattern.name != "leftmost" || pattern.votes != 4 { bail!("the pattern did not survive the restart") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let admitted = load_facts(dir, "admitted.txt")?;
    for fact in &admitted {
        if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed") }
    }
    for sentence in &transfer {
        if apply_pattern(&pattern, &bare(sentence), &eligible).is_none() { bail!("the pattern did not apply after restart") }
    }
    println!("before withdrawal pattern true. votes {}. transfer reconstructed {}. forwards 0.", pattern.votes, transfer.len());
    let mut voting = Vec::new();
    for note in &notes {
        let Some(proposal) = regression.iter().find(|proposal| proposal.sentence == note.sentence) else { continue };
        let words = supported(proposal, &eligible);
        if words.len() >= 2 && words.iter().any(|word| word == &note.subject) && !voting.contains(&note.sentence) {
            voting.push(note.sentence.clone());
        }
    }
    voting.sort();
    if voting.len() < 3 { bail!("there were not enough source sentences to withdraw") }
    for sentence in &voting[..voting.len() - 1] {
        for path in clarify_paths(dir)? {
            let text = std::fs::read_to_string(&path)?;
            if text.lines().next().unwrap_or("").trim() == sentence {
                std::fs::remove_file(&path)?;
            }
        }
    }
    let notes = load_notes(&dir.join("habit").join("clarify"))?;
    let pattern = pattern_of(&notes, &regression, &eligible)?;
    if pattern.name != "none" || pattern.votes >= 2 { bail!("withdrawal left the pattern standing") }
    for item in load_kept(dir)? {
        let bytes = std::fs::read(&item.path)?;
        if !session.withdraw(&bytes, &item.capability) { bail!("a transfer witness did not withdraw") }
    }
    session.save(&dir.join(MEMORY))?;
    for sentence in &transfer {
        let proposal = bare(sentence);
        let words = supported(&proposal, &eligible);
        if words.is_empty() { bail!("a transfer sentence lost its nouns") }
        if reconstructed(&mut session, &fact_for(&proposal, &words[0])) { bail!("a withdrawn pattern still answered") }
    }
    println!("after withdrawal pattern false. votes {}. transfer missing. forwards 0. parameters {LEADING_PARAMETERS}.", pattern.votes);
    println!("PASS: the habit reload held.");
    Ok(())
}

fn first_pass(session: &mut Session, proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<(Vec<Fact>, usize)> {
    let mut admitted = Vec::new();
    let mut competing = 0usize;
    let mut seen = BTreeSet::new();
    for proposal in proposals {
        let words = supported(proposal, eligible);
        let extension_ok = candidates(proposal).iter().any(|word| word == &proposal.extension_entity);
        let neural_ok = candidates(proposal).iter().any(|word| word == &proposal.neural_entity);
        let chosen = if words.len() >= 2 {
            competing += 1;
            String::new()
        } else if extension_ok && neural_ok && proposal.extension_entity != proposal.neural_entity {
            String::new()
        } else if extension_ok {
            proposal.extension_entity.clone()
        } else if neural_ok {
            proposal.neural_entity.clone()
        } else {
            String::new()
        };
        if !chosen.is_empty() {
            let fact = fact_for(proposal, &chosen);
            if eligible.contains_key(&fact) && seen.insert(fact.clone()) {
                store(session, &fact, eligible)?;
                admitted.push(fact);
            }
        }
        println!("reading `{}` extension {} neural {} chosen {}.", proposal.sentence, shown(&proposal.extension_entity), shown(&proposal.neural_entity), shown(&chosen));
    }
    Ok((admitted, competing))
}

fn clarify(session: &mut Session, notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>, already: &[Fact]) -> Result<Vec<Fact>> {
    let mut added = Vec::new();
    let mut seen: BTreeSet<Fact> = already.iter().cloned().collect();
    for note in notes {
        let Some(proposal) = proposals.iter().find(|row| row.sentence == note.sentence) else { continue };
        if !candidates(proposal).iter().any(|word| word == &note.subject) { continue; }
        let fact = fact_for(proposal, &note.subject);
        if seen.contains(&fact) || !eligible.contains_key(&fact) { continue; }
        seen.insert(fact.clone());
        store(session, &fact, eligible)?;
        added.push(fact);
    }
    Ok(added)
}

fn pattern_of(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<Pattern> {
    let mut votes = 0usize;
    let mut conflicted = 0usize;
    for proposal in proposals {
        let words = supported(proposal, eligible);
        if words.len() < 2 { continue; }
        let mut named = Vec::new();
        for note in notes {
            if note.sentence == proposal.sentence && words.iter().any(|word| word == &note.subject) && !named.contains(&note.subject) {
                named.push(note.subject.clone());
            }
        }
        if named.len() > 1 {
            conflicted += 1;
        } else if named.len() == 1 {
            if named[0] != words[0] { bail!("a corrected exposure did not name the leftmost supported noun") }
            votes += 1;
        }
    }
    let name = if conflicted == 0 && votes >= 2 { "leftmost" } else { "none" };
    Ok(Pattern { name: name.to_string(), votes, conflicted })
}

fn with_correction(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<Vec<Note>> {
    let proposal = proposals.iter().find(|proposal| supported(proposal, eligible).len() >= 2).ok_or_else(|| anyhow::anyhow!("no competing sentence was available"))?;
    let words = supported(proposal, eligible);
    let extra = words.iter().find(|word| !notes.iter().any(|note| note.sentence == proposal.sentence && note.subject == **word)).ok_or_else(|| anyhow::anyhow!("the competing sentence had no second noun"))?;
    let mut copy = notes.to_vec();
    copy.push(Note { sentence: proposal.sentence.clone(), subject: extra.clone() });
    Ok(copy)
}

fn apply_pattern(pattern: &Pattern, proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<String> {
    if pattern.name != "leftmost" { return None; }
    let words = supported(proposal, eligible);
    if words.len() < 2 { None } else { Some(words[0].clone()) }
}

fn local_conflict(notes: &[Note], proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> bool {
    let words = supported(proposal, eligible);
    notes.iter().filter(|note| note.sentence == proposal.sentence && words.iter().any(|word| word == &note.subject)).map(|note| note.subject.clone()).collect::<BTreeSet<_>>().len() > 1
}

fn grounded(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<String> {
    if supported(proposal, eligible).len() >= 2 { return None; }
    let extension_ok = candidates(proposal).iter().any(|word| word == &proposal.extension_entity);
    let neural_ok = candidates(proposal).iter().any(|word| word == &proposal.neural_entity);
    if extension_ok && neural_ok && proposal.extension_entity != proposal.neural_entity { return None; }
    if extension_ok { return Some(proposal.extension_entity.clone()); }
    if neural_ok { Some(proposal.neural_entity.clone()) } else { None }
}

fn store(session: &mut Session, fact: &Fact, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<Vec<Kept>> {
    let files = eligible.get(fact).ok_or_else(|| anyhow::anyhow!("a fact had no documents"))?;
    if files.len() < 2 { bail!("the gate admitted a fact with fewer than two documents") }
    let mut kept = Vec::new();
    for file in files {
        let bytes = std::fs::read(file)?;
        let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
        let Some(capability) = session.note_bound(&bytes, &[claim]) else { bail!("a second witness did not enter") };
        kept.push(Kept { path: file.clone(), capability });
    }
    if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") {
        bail!("two agreeing documents did not make the fact consistent")
    }
    Ok(kept)
}

fn fact_at(documents: &[Document], kept: &Kept) -> Fact {
    documents.iter().find(|doc| doc.path == kept.path).map(|doc| doc.fact.clone()).unwrap_or_else(|| Fact { entity: String::new(), context: String::new(), relation: String::new(), outcome: String::new() })
}

fn bare(sentence: &str) -> Proposal {
    let (context, relation, outcome) = anchors(sentence);
    Proposal { sentence: sentence.to_string(), extension_entity: extended_entity(sentence), neural_entity: String::new(), context, relation, outcome }
}

fn supported(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).collect()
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
            if seed == SEEDS[0] {
                seed_proposals.push(Proposal { sentence: sentence.clone(), extension_entity: extension, neural_entity: read.entity, context, relation, outcome });
            }
        }
        if answered != 24 || calls != 6 { bail!("the frozen route did not keep the split") }
        if seed == SEEDS[0] { proposals = seed_proposals; }
        println!("seed {seed} structural {answered} calls 0. abstention calls {calls}.");
    }
    for sentence in ambiguous {
        let extension = extended_entity(sentence);
        let mark = model.forwards();
        let read = model.point_assign(sentence, true, Assign::Greedy)?;
        if model.forwards() == mark { bail!("an ambiguous sentence did not run the fallback") }
        let (context, relation, outcome) = anchors(sentence);
        proposals.push(Proposal { sentence: sentence.clone(), extension_entity: extension, neural_entity: read.entity, context, relation, outcome });
    }
    Ok(proposals)
}

fn index_documents(documents: &[Document], proposals: &[Proposal]) -> (BTreeMap<Fact, Vec<PathBuf>>, usize, usize, usize, usize) {
    let clusters = clusters_of(documents);
    let mut one_witness = 0usize;
    let mut contradicted = 0usize;
    let mut unrelated = 0usize;
    let mut eligible = BTreeMap::new();
    let mut anchors_seen: BTreeMap<(String, String, String), BTreeSet<String>> = BTreeMap::new();
    for document in documents {
        anchors_seen.entry((document.fact.context.clone(), document.fact.relation.clone(), document.fact.outcome.clone())).or_default().insert(document.fact.entity.clone());
    }
    let same_anchor = anchors_seen.values().filter(|entities| entities.len() > 1).count();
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
    (eligible, one_witness, contradicted, unrelated, same_anchor)
}

fn wrong_after(admitted: &[Fact], proposals: &[Proposal], transfer: &[String], uncovered: &[String], conflicted: &[String], gold: &[Gold]) -> Result<usize> {
    let mut wrong = 0usize;
    let mut reference_extension = 0usize;
    for proposal in proposals {
        let Some(row) = gold.iter().find(|row| row.sentence == proposal.sentence) else { bail!("a proposal was not in the score") };
        if row.kind == "distractor" && proposal.extension_entity == row.entity { reference_extension += 1; }
        if admitted_wrong(admitted, proposal, &row.entity) { wrong += 1; }
        println!("after score `{}` extension {} neural {} gold {}.", proposal.sentence, shown(&proposal.extension_entity), shown(&proposal.neural_entity), row.entity);
    }
    for sentence in transfer.iter().chain(uncovered.iter()).chain(conflicted.iter()) {
        let proposal = bare(sentence);
        let Some(row) = gold.iter().find(|row| row.sentence == *sentence) else { bail!("a held-out sentence was not in the score") };
        if admitted_wrong(admitted, &proposal, &row.entity) { wrong += 1; }
        println!("after score `{sentence}` extension {} gold {}.", shown(&proposal.extension_entity), row.entity);
    }
    if reference_extension != 6 { bail!("the frozen extension no longer answers the reference abstentions") }
    Ok(wrong)
}

fn admitted_wrong(admitted: &[Fact], proposal: &Proposal, gold: &str) -> bool {
    admitted.iter().any(|fact| fact.context == proposal.context && fact.relation == proposal.relation && fact.outcome == proposal.outcome && fact.entity != gold && candidates(proposal).iter().any(|word| word == &fact.entity))
}

fn candidates(proposal: &Proposal) -> Vec<String> {
    let mut words = Vec::new();
    for word in proposal.sentence.split_whitespace() {
        if word == "at" || word == "is" || word == "not" || word == proposal.context || word == proposal.outcome { continue; }
        if !words.iter().any(|seen| seen == word) { words.push(word.to_string()); }
    }
    words
}

fn fact_for(proposal: &Proposal, entity: &str) -> Fact {
    Fact { entity: entity.to_string(), context: proposal.context.clone(), relation: proposal.relation.clone(), outcome: proposal.outcome.clone() }
}

fn shown(value: &str) -> &str {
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
        collect_documents(&dir.join("habit").join(folder), &mut documents)?;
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

fn load_notes(dir: &Path) -> Result<Vec<Note>> {
    let mut notes = Vec::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?.map(|entry| entry.map(|found| found.path())).collect::<Result<_, _>>()?;
    names.sort();
    for path in names {
        let text = std::fs::read_to_string(&path)?;
        let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let sentence = lines.next().unwrap_or("").to_string();
        let subject_line = lines.next().unwrap_or("");
        let Some(subject) = subject_line.strip_prefix("subject ") else { bail!("a clarification did not name a subject") };
        if sentence.is_empty() || subject.is_empty() { bail!("a clarification was empty") }
        notes.push(Note { sentence, subject: subject.to_string() });
    }
    Ok(notes)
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

fn check_blind(lesson: &[SpanRow], sentences: &[String], ambiguous: &[String], transfer: &[String], uncovered: &[String], conflicted: &[String]) -> Result<()> {
    if lesson.len() != 36 || sentences.len() != 30 || ambiguous.len() != 4 || transfer.len() != 2 || uncovered.len() != 1 || conflicted.len() != 1 {
        bail!("the habit split moved")
    }
    if lesson.iter().any(|row| !frozen_entity(&row.sentence).is_empty()) { bail!("the lesson included a sentence the frozen rule can answer") }
    let mut lesson_words = BTreeSet::new();
    for row in lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence did not fit") }
        lesson_words.extend(row.sentence.split_whitespace().map(str::to_string));
    }
    for sentence in sentences.iter().chain(ambiguous.iter()).chain(transfer.iter()).chain(uncovered.iter()).chain(conflicted.iter()) {
        if sentence.len() > 32 { bail!("a sentence did not fit the window") }
        for word in sentence.split_whitespace() {
            if word != "at" && word != "is" && word != "not" && lesson_words.contains(word) { bail!("a held-out word was in the lesson") }
        }
    }
    Ok(())
}

fn write_facts(dir: &Path, name: &str, facts: &[Fact]) -> Result<()> {
    let lines: Vec<String> = facts.iter().map(|fact| format!("{}\t{}\t{}\t{}", fact.entity, fact.context, fact.relation, fact.outcome)).collect();
    std::fs::write(dir.join(name), lines.join("\n"))?;
    Ok(())
}

fn load_facts(dir: &Path, name: &str) -> Result<Vec<Fact>> {
    let mut facts = Vec::new();
    let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 { bail!("an admitted line was not four fields") }
        facts.push(Fact { entity: parts[0].into(), context: parts[1].into(), relation: parts[2].into(), outcome: parts[3].into() });
    }
    Ok(facts)
}

fn write_kept(dir: &Path, kept: &[Kept]) -> Result<()> {
    let lines: Vec<String> = kept.iter().map(|item| format!("{}\t{}", item.path.display(), item.capability)).collect();
    std::fs::write(dir.join("transfer-caps.txt"), lines.join("\n"))?;
    Ok(())
}

fn load_kept(dir: &Path) -> Result<Vec<Kept>> {
    let mut kept = Vec::new();
    let text = std::fs::read_to_string(dir.join("transfer-caps.txt"))?;
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let Some((path, capability)) = line.split_once('\t') else { bail!("a transfer witness was not path and capability") };
        if path.is_empty() || capability.is_empty() { bail!("a transfer witness was empty") }
        kept.push(Kept { path: PathBuf::from(path), capability: capability.to_string() });
    }
    if kept.is_empty() { bail!("no transfer witness was saved") }
    Ok(kept)
}

fn clarify_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir.join("habit").join("clarify"))?.map(|entry| entry.map(|found| found.path())).collect::<Result<_, _>>()?;
    names.sort();
    Ok(names)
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
    fn a_pattern_transfers_and_withdrawal_removes_it() {
        let root = std::env::temp_dir().join(format!("maslow_v0185_habit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("habit"), &root.join("habit")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        let entities: Vec<&str> = admitted.lines().filter_map(|line| line.split('\t').next()).collect();
        for noun in ["elm", "nib", "ann"] {
            assert!(entities.contains(&noun), "{noun} was not admitted");
        }
        for noun in ["peg", "yew", "ash", "rue", "fig", "yam", "brass"] {
            assert!(!entities.contains(&noun), "{noun} was admitted");
        }
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let saved = std::fs::read_to_string(root.join("maslow_v0185.json")).unwrap();
        assert!(saved.contains("\"entity\": \"ann\""), "ann did not survive withdrawal");
        let session = crate::foundation::Session::load(&root.join("maslow_v0185.json")).unwrap();
        assert_eq!(session.standing("elm", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("nib", "tar", "is", "mild"), Some("retracted"));
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
