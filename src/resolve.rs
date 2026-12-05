//! v0.10.84. The evidence gate stays at two documents.
//! A sentence with two supported nouns is not admitted until one noun is named.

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
const MEMORY: &str = "maslow_v0184.json";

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
    context: String,
    relation: String,
    outcome: String,
}

struct Gold {
    sentence: String,
    entity: String,
    kind: String,
}

struct Note {
    sentence: String,
    subject: String,
}

struct Reading {
    sentence: String,
    decision: String,
    chosen: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0184_resolve");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("resolve"), &root.join("resolve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== RESOLVE v0.10.84 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The gate stays at two documents. A larger count does not choose the noun.");
    let read = spawn(&exe, &root, "resolve-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the resolve read held.") { bail!("resolve read did not hold") }
    let reload = spawn(&exe, &root, "resolve-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the resolve reload held.") { bail!("resolve reload did not hold") }
    println!("PASS: the resolve protocol held. A named subject is not a guess.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_span(&dir.join("resolve").join("abstain.tsv"))?;
    let sentences = load_lines(&dir.join("resolve").join("sentences.txt"))?;
    let ambiguous = load_lines(&dir.join("resolve").join("ambiguous.txt"))?;
    let documents = load_documents(dir)?;
    check_blind(&lesson, &sentences, &ambiguous)?;
    let side = dir.join("maslow_v0184_side.safetensors");
    let started = Instant::now();
    let note = train_constrained(&path, &side, &shuffled(&lesson, SEEDS[0]), STEPS, true, false)?;
    let wall = started.elapsed().as_millis();
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fallback wrote the leading checkpoint or changed the size") }
    let model = LocalModel::open(&side)?;
    let proposals = propose(&model, &sentences, &ambiguous)?;
    let (eligible, one_witness, contradicted, unrelated, same_anchor) = index_documents(&documents, &proposals);
    let mut session = Session::blank();
    let (first, readings) = first_pass(&mut session, &proposals, &eligible)?;
    write_facts(dir, "before.txt", &first)?;
    let peg_docs = documents.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = documents.iter().filter(|doc| doc.fact.entity == "ann").count();
    if peg_docs <= ann_docs { bail!("the extra documents did not leave peg with the larger count") }
    let competing = readings.iter().filter(|row| row.decision == "competing").count();
    let unresolved = readings.iter().filter(|row| row.decision == "unresolved").count();
    let role = readings.iter().filter(|row| row.decision == "role").count();
    let agree = readings.iter().filter(|row| row.decision == "agree").count();
    if competing != 4 { bail!("a sentence with two supported nouns was not held") }
    if first.iter().any(|fact| matches!(fact.entity.as_str(), "ann" | "peg" | "kit" | "yew" | "ox" | "ax")) {
        bail!("a competing noun was admitted before it was named")
    }
    println!("peg documents {peg_docs}. ann documents {ann_docs}. larger count was not selected true.");
    println!("competing {competing}. unresolved {unresolved}. role {role}. agree {agree}. admitted before clarification {}.", first.len());
    let notes = load_notes(&dir.join("resolve").join("clarify"))?;
    let (added, not_subject, gate_refused, unused) = clarify(&mut session, &notes, &proposals, &eligible, &first)?;
    let mut admitted = first.clone();
    for fact in &added {
        if !admitted.contains(fact) { admitted.push(fact.clone()); }
    }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    std::fs::remove_file(&side)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("peg") || stored.contains("yew") || stored.contains("tile") || stored.contains("brass") || stored.contains("slate") || stored.contains("\"neural\"") {
        bail!("a refused noun was stored")
    }
    let gold = load_gold(&dir.join("resolve").join("score.txt"))?;
    let wrong = wrong_after(&admitted, &proposals, &gold)?;
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0. same anchor groups {same_anchor}.");
    println!("clarification was not a subject {not_subject}. clarification failed the gate {gate_refused}. clarification unused {unused}. named after the hold {}.", added.len());
    println!("evidenced but wrong {wrong}. score read after admission true.");
    println!("fallback updates {STEPS} wall {wall} ms. parameters added 0. locked forwards 0. the gate remained two documents true.");
    println!("leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the resolve read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("peg") || stored.contains("yew") || stored.contains("tile") || stored.contains("brass") || stored.contains("slate") || stored.contains("\"neural\"") {
        bail!("a refused noun was stored")
    }
    let admitted = load_facts(dir, "admitted.txt")?;
    let before = load_facts(dir, "before.txt")?;
    if before.iter().any(|fact| fact.entity == "ann" || fact.entity == "kit") { bail!("a competing noun was admitted before it was named") }
    if !admitted.iter().any(|fact| fact.entity == "ann") || !admitted.iter().any(|fact| fact.entity == "kit") {
        bail!("a named subject did not survive")
    }
    let mut kept = 0usize;
    for fact in &admitted {
        for _ in 0..2 {
            if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed twice") }
            kept += 1;
        }
    }
    println!("reconstructed twice {kept}. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the resolve reload held.");
    Ok(())
}

fn first_pass(session: &mut Session, proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<(Vec<Fact>, Vec<Reading>)> {
    let mut admitted = Vec::new();
    let mut readings = Vec::new();
    let mut seen = BTreeSet::new();
    for proposal in proposals {
        let words = candidates(proposal);
        let supported = words.iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).count();
        let extension_ok = words.iter().any(|word| word == &proposal.extension_entity);
        let neural_ok = words.iter().any(|word| word == &proposal.neural_entity);
        let (decision, chosen) = if supported >= 2 {
            ("competing", String::new())
        } else if extension_ok && neural_ok && proposal.extension_entity != proposal.neural_entity {
            ("unresolved", String::new())
        } else if extension_ok && neural_ok {
            ("agree", proposal.extension_entity.clone())
        } else if extension_ok || neural_ok {
            ("role", if extension_ok { proposal.extension_entity.clone() } else { proposal.neural_entity.clone() })
        } else {
            ("ungrounded", String::new())
        };
        println!("reading `{}` extension {} neural {} decision {decision} chosen {}.", proposal.sentence, shown(&proposal.extension_entity), shown(&proposal.neural_entity), shown(&chosen));
        if !chosen.is_empty() {
            let fact = fact_for(proposal, &chosen);
            if eligible.contains_key(&fact) && seen.insert(fact.clone()) {
                store(session, &fact, eligible)?;
                admitted.push(fact);
            }
        }
        readings.push(Reading { sentence: proposal.sentence.clone(), decision: decision.to_string(), chosen });
    }
    Ok((admitted, readings))
}

fn clarify(session: &mut Session, notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>, already: &[Fact]) -> Result<(Vec<Fact>, usize, usize, usize)> {
    let mut added = Vec::new();
    let mut not_subject = 0usize;
    let mut gate_refused = 0usize;
    let mut unused = 0usize;
    let mut seen: BTreeSet<Fact> = already.iter().cloned().collect();
    for note in notes {
        let Some(proposal) = proposals.iter().find(|row| row.sentence == note.sentence) else {
            bail!("a clarification named a sentence that was not read")
        };
        if !candidates(proposal).iter().any(|word| word == &note.subject) {
            not_subject += 1;
            println!("clarification `{}` subject {} was not a subject.", note.sentence, note.subject);
            continue;
        }
        let fact = fact_for(proposal, &note.subject);
        if seen.contains(&fact) {
            unused += 1;
            println!("clarification `{}` subject {} unused.", note.sentence, note.subject);
            continue;
        }
        if !eligible.contains_key(&fact) {
            gate_refused += 1;
            println!("clarification `{}` subject {} failed the gate.", note.sentence, note.subject);
            continue;
        }
        seen.insert(fact.clone());
        store(session, &fact, eligible)?;
        added.push(fact);
        println!("clarification `{}` subject {} named.", note.sentence, note.subject);
    }
    Ok((added, not_subject, gate_refused, unused))
}

fn store(session: &mut Session, fact: &Fact, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<()> {
    let files = eligible.get(fact).ok_or_else(|| anyhow::anyhow!("a fact had no documents"))?;
    if files.len() < 2 { bail!("the gate admitted a fact with fewer than two documents") }
    for file in files {
        let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
        if session.note_bound(&std::fs::read(file)?, &[claim]).is_none() { bail!("a second witness did not enter") }
    }
    if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") {
        bail!("two agreeing documents did not make the fact consistent")
    }
    Ok(())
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

fn wrong_after(admitted: &[Fact], proposals: &[Proposal], gold: &[Gold]) -> Result<usize> {
    let mut wrong = 0usize;
    let mut reference_extension = 0usize;
    for proposal in proposals {
        let Some(row) = gold.iter().find(|row| row.sentence == proposal.sentence) else { bail!("a proposal was not in the score") };
        if row.kind == "distractor" && proposal.extension_entity == row.entity { reference_extension += 1; }
        let admitted_here = admitted.iter().any(|fact| fact.context == proposal.context && fact.relation == proposal.relation && fact.outcome == proposal.outcome && fact.entity != row.entity && candidates(proposal).iter().any(|word| word == &fact.entity));
        if admitted_here { wrong += 1; }
        println!("after score `{}` extension {} neural {} gold {}.", proposal.sentence, shown(&proposal.extension_entity), proposal.neural_entity, row.entity);
    }
    if reference_extension != 6 { bail!("the frozen extension no longer answers the reference abstentions") }
    Ok(wrong)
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
        collect_documents(&dir.join("resolve").join(folder), &mut documents)?;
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

fn check_blind(lesson: &[SpanRow], sentences: &[String], ambiguous: &[String]) -> Result<()> {
    if lesson.len() != 36 || sentences.len() != 30 || ambiguous.len() != 4 { bail!("the resolve split moved") }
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
    fn a_competing_noun_waits_until_it_is_named() {
        let root = std::env::temp_dir().join(format!("maslow_v0184_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("resolve"), &root.join("resolve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let held = std::fs::read_to_string(root.join("before.txt")).unwrap();
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        for noun in ["ann", "peg", "kit", "yew"] {
            assert!(!held.contains(noun), "{noun} was admitted before it was named");
        }
        assert!(admitted.contains("ann") && admitted.contains("kit"));
        assert!(!admitted.contains("peg") && !admitted.contains("yew"));
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
