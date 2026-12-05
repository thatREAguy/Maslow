//! v0.10.88. Evidence, queries and clarifications count only when they arrive.
//! A repeated observation does not add a vote or a witness. No parameter is added.
//! The evidence gate stays at two documents. The candidate set stays the two ends.

use crate::acquire::find_checkpoint;
use crate::compiler::{Assign, LocalModel};
use crate::foundation::{canonical_document, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MEMORY: &str = "maslow_v0188.json";

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Fact {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Arrived {
    path: PathBuf,
    fact: Fact,
    canonical: String,
}

#[derive(Clone)]
struct Proposal {
    sentence: String,
    extension_entity: String,
    context: String,
    relation: String,
    outcome: String,
}

#[derive(Clone, PartialEq, Eq)]
struct Note {
    sentence: String,
    subject: String,
}

struct Gold {
    entity: String,
    kind: String,
}

#[derive(Clone)]
struct Rule {
    cue: String,
    side: String,
    votes: usize,
}

struct Kept {
    path: PathBuf,
    capability: String,
    cue: String,
    fact: Fact,
}

struct Decision {
    route: String,
    admitted: String,
    proposal: String,
    extension: String,
}

enum Event {
    Ask(String),
    Doc(String),
    Note(String),
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0188_cause");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("cause"), &root.join("cause"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== CAUSE v0.10.88 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Nothing counts before it arrives. A copy is not a second observation. The gate stays at two documents.");
    let read = spawn(&exe, &root, "cause-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("rules none.")
        || !read.contains("duplicate document rejected.")
        || !read.contains("duplicate exposure rejected.")
        || !read.contains("one witness is not support.")
        || !read.contains("rule acquired via:left:2.")
        || !read.contains("rule acquired amid:right:2.")
        || !read.contains("licensed neural forwards 0.")
        || !read.contains("middle exposure is not a vote.")
        || !read.contains("via cue false.")
        || !read.contains("acquire events ")
        || !read.contains("PASS: the cause read held.")
    {
        bail!("cause read did not hold")
    }
    let reload = spawn(&exe, &root, "cause-reload")?;
    println!("{reload}");
    if !reload.contains("rules amid:right:2.")
        || !reload.contains("via cue false.")
        || !reload.contains("elm retracted.")
        || !reload.contains("oak kept.")
        || !reload.contains("reconstruct events ")
        || !reload.contains("PASS: the cause reload held.")
    {
        bail!("cause reload did not hold")
    }
    println!("PASS: the cause protocol held. A later document is not evidence yet.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let journal = load_journal(&dir.join("cause").join("journal.txt"))?;
    let Event::Ask(_) = &journal[0] else { bail!("evidence was available before the first sentence") };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let mut session = Session::blank();
    let mut arrived: Vec<Arrived> = Vec::new();
    let mut notes: Vec<Note> = Vec::new();
    let mut rules: Vec<Rule> = Vec::new();
    let mut known: Vec<Proposal> = Vec::new();
    let mut admitted = Vec::new();
    let mut kept = Vec::new();
    let mut decisions = Vec::new();
    let mut pattern_answers = Vec::new();
    let mut early = 0u64;
    let mut returned = 0u64;
    let mut uncovered = 0u64;
    let mut licensed_neural = 0u64;
    let mut dropped: BTreeSet<String> = BTreeSet::new();
    let mut asks = 0usize;
    let started = Instant::now();
    println!("rules none.");
    if rule_line(&rules) != "none" { bail!("a cue rule existed at initialization") }
    for event in &journal {
        match event {
            Event::Doc(name) => {
                let file = dir.join("cause").join("evidence").join(name);
                let text = std::fs::read_to_string(&file)?;
                let canonical = canonical_document(text.as_bytes()).unwrap_or_default();
                if canonical.is_empty() { bail!("a document stated nothing") }
                if arrived.iter().any(|doc| doc.canonical == canonical) {
                    println!("duplicate document rejected.");
                    continue;
                }
                let Some(fact) = text.lines().find_map(fact_of) else { bail!("a document stated no fact") };
                arrived.push(Arrived { path: file, fact, canonical });
            }
            Event::Ask(sentence) => {
                if asks == 0 && !arrived.is_empty() { bail!("a document arrived before the first sentence") }
                asks += 1;
                let proposal = bare(sentence);
                if !known.iter().any(|item| item.sentence == proposal.sentence) { known.push(proposal.clone()); }
                let eligible = eligible_of(&arrived);
                let seen = model.forwards();
                let decision = decide(&mut session, &proposal, &rules, &eligible, &arrived, &mut admitted, &mut kept, &model)?;
                let used = model.forwards() - seen;
                if decision.route == "pattern" {
                    licensed_neural += used;
                    if used != 0 { bail!("a licensed sentence opened the reader") }
                    pattern_answers.push(decision.admitted.clone());
                    if proposal.extension_entity == decision.admitted {
                        println!("cause `{sentence}` route pattern entity {}. extension agrees.", decision.admitted);
                    } else {
                        let extension = if proposal.extension_entity.is_empty() { "abstain" } else { proposal.extension_entity.as_str() };
                        println!("cause `{sentence}` route pattern entity {}. extension would select {extension}.", decision.admitted);
                    }
                } else {
                    if decision.route != "neural" && used != 0 { bail!("a structural route opened the reader") }
                    if decision.route == "neural" && used == 0 { bail!("an unresolved sentence did not open the reader") }
                    if decision.route == "gate" && pending_words(&proposal, &arrived).iter().any(|word| count_of(&arrived, &fact_for(&proposal, word)) == 1) {
                        println!("one witness is not support.");
                    }
                    let cues = cues_of(&proposal, &eligible);
                    if decision.route == "neural" && cues.len() == 1 && dropped.contains(&cues[0]) {
                        returned += used;
                    } else if decision.route == "neural" && cues.len() == 1 {
                        early += used;
                    } else if decision.route == "neural" {
                        uncovered += used;
                    }
                    if decision.route == "neural" {
                        let extension = if decision.extension.is_empty() { "abstain" } else { decision.extension.as_str() };
                        println!("cause `{sentence}` route neural proposal {} extension {extension} admitted {}.", shown(&decision.proposal), shown(&decision.admitted));
                    } else {
                        println!("cause `{sentence}` route {} entity {}.", decision.route, shown(&decision.admitted));
                    }
                }
                decisions.push(decision);
            }
            Event::Note(name) => {
                let seen = model.forwards();
                let note = load_note(&dir.join("cause").join("notes").join(name))?;
                if notes.iter().any(|old| old == &note) {
                    println!("duplicate exposure rejected.");
                    if model.forwards() != seen { bail!("a duplicate exposure opened the reader") }
                    continue;
                }
                if !known.iter().any(|item| item.sentence == note.sentence) { known.push(bare(&note.sentence)); }
                notes.push(note);
                let proposal = known.iter().find(|item| item.sentence == notes.last().unwrap().sentence).unwrap().clone();
                let eligible = eligible_of(&arrived);
                let named = notes_for(&notes, &proposal.sentence);
                let words = supported(&proposal, &eligible);
                if named.len() == 1 {
                    if !words.iter().any(|word| word == &named[0]) { bail!("a naming was not a supported noun") }
                    match side_of(&named[0], &words) {
                        Some(_) => {
                            let fact = fact_for(&proposal, &named[0]);
                            kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, None)?;
                            println!("note `{}` source {}.", proposal.sentence, named[0]);
                        }
                        None => println!("middle exposure is not a vote."),
                    }
                } else {
                    println!("note `{}` opposes. source kept {}.", proposal.sentence, named[0]);
                }
                if model.forwards() != seen { bail!("a clarification opened the reader") }
                let next = rules_of(&notes, &known, &eligible);
                for rule in &next {
                    if !rules.iter().any(|old| old.cue == rule.cue) {
                        println!("rule acquired {}.", one_rule(rule));
                    }
                }
                for old in &rules {
                    if next.iter().any(|rule| rule.cue == old.cue) { continue }
                    let withdrawn = withdraw_cue(&mut session, &mut kept, &mut admitted, &old.cue)?;
                    dropped.insert(old.cue.clone());
                    let amid_kept = next.iter().any(|rule| rule.cue == "amid");
                    println!("{} cue false. amid kept {amid_kept}. withdrawn {withdrawn}.", old.cue);
                }
                rules = next;
                if notes.iter().filter(|item| item.sentence.contains(" via ")).count() == 1 && rules.iter().any(|rule| rule.cue == "via") {
                    bail!("one exposure became a rule")
                }
            }
        }
    }
    let acquire_us = started.elapsed().as_micros();
    if early == 0 || returned == 0 || uncovered == 0 || licensed_neural != 0 {
        bail!("neural cost did not fall while a rule was held and return when it dropped")
    }
    if pattern_answers != ["elm", "ash", "cow", "rue", "nib", "oak", "gem", "rue"].into_iter().map(str::to_string).collect::<Vec<_>>() {
        bail!("the licensed nouns moved: {}", pattern_answers.join(" "))
    }
    if rule_line(&rules) != "amid:right:2" { bail!("the opposed cue was still a rule: {}", rule_line(&rules)) }
    let peg_docs = arrived.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = arrived.iter().filter(|doc| doc.fact.entity == "ann").count();
    let yam_docs = arrived.iter().filter(|doc| doc.fact.entity == "yam").count();
    let fig_docs = arrived.iter().filter(|doc| doc.fact.entity == "fig").count();
    let ivy_docs = arrived.iter().filter(|doc| doc.fact.entity == "ivy").count();
    let oak_docs = arrived.iter().filter(|doc| doc.fact.entity == "oak" && doc.fact.context == "glen").count();
    if peg_docs <= ann_docs || yam_docs <= fig_docs || ivy_docs <= oak_docs { bail!("the larger counts were not planted") }
    for (entity, context, relation, outcome) in [("elm", "wick", "is", "damp"), ("ash", "wick", "is", "damp"), ("cow", "dock", "is", "firm"), ("gem", "rim", "is", "dark")] {
        if session.standing(entity, context, relation, outcome) != Some("retracted") { bail!("{entity} stayed licensed after its cue dropped") }
    }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let admitted_text = std::fs::read_to_string(dir.join("admitted.txt"))?;
    for noun in ["peg", "yam", "pit", "ivy", "pip", "jot", "brass", "yew", "ant", "elm", "ash", "cow", "gem"] {
        if admitted_text.lines().any(|line| line.split('\t').next() == Some(noun)) { bail!("a refused noun was stored") }
    }
    let gold = load_gold(&dir.join("cause").join("score.txt"))?;
    let (wrong, neural, matched, abstained, missed, extension_matched, pattern_matched, disagreed) = score_of(&decisions, &gold)?;
    if wrong != 0 { bail!("an incorrect noun was admitted") }
    if neural == 0 || matched + abstained + missed != neural || pattern_matched != pattern_answers.len() || disagreed == 0 {
        bail!("the neural and structural proposals were not measured separately")
    }
    println!("peg documents {peg_docs}. ann documents {ann_docs}. selected ann.");
    println!("yam documents {yam_docs}. fig documents {fig_docs}. selected fig.");
    println!("ivy documents {ivy_docs}. oak documents {oak_docs}. selected oak.");
    println!("neural proposals {neural}. matched {matched}. abstained {abstained}. wrong {missed}. extension matched {extension_matched} of {neural}. pattern matched {pattern_matched}. extension disagreed {disagreed}.");
    println!("early neural forwards {early}. licensed neural forwards {licensed_neural}. returned neural forwards {returned}. uncovered neural forwards {uncovered}.");
    println!("evidenced but wrong {wrong}. score read after admission true.");
    println!("acquire events {} {acquire_us} us.", journal.len());
    println!("parameters added 0. the gate remained two documents true. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the cause read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let started = Instant::now();
    let journal = load_journal(&dir.join("cause").join("journal.txt"))?;
    let mut arrived = Vec::new();
    let mut notes = Vec::new();
    let mut known: Vec<Proposal> = Vec::new();
    for event in &journal {
        match event {
            Event::Doc(name) => {
                let file = dir.join("cause").join("evidence").join(name);
                let text = std::fs::read_to_string(&file)?;
                let canonical = canonical_document(text.as_bytes()).unwrap_or_default();
                if arrived.iter().any(|doc: &Arrived| doc.canonical == canonical) { continue; }
                let Some(fact) = text.lines().find_map(fact_of) else { bail!("a document stated no fact") };
                arrived.push(Arrived { path: file, fact, canonical });
            }
            Event::Ask(sentence) => {
                let proposal = bare(sentence);
                if !known.iter().any(|item| item.sentence == proposal.sentence) { known.push(proposal); }
            }
            Event::Note(name) => {
                let note = load_note(&dir.join("cause").join("notes").join(name))?;
                if notes.iter().any(|old| old == &note) { continue; }
                if !known.iter().any(|item| item.sentence == note.sentence) { known.push(bare(&note.sentence)); }
                notes.push(note);
            }
        }
    }
    let eligible = eligible_of(&arrived);
    let rules = rules_of(&notes, &known, &eligible);
    if rule_line(&rules) != "amid:right:2" { bail!("restart kept the opposed cue") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let admitted = load_facts(dir, "admitted.txt")?;
    for fact in &admitted {
        if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed") }
    }
    if session.standing("elm", "wick", "is", "damp") != Some("retracted") { bail!("elm was licensed again after restart") }
    if session.standing("gem", "rim", "is", "dark") != Some("retracted") { bail!("gem was licensed again after restart") }
    if session.standing("oak", "glen", "is", "cool") != Some("consistent") { bail!("the remaining cue did not answer") }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a source naming did not survive") }
    if session.standing("rue", "tar", "is", "mild") != Some("consistent") { bail!("the other cue did not survive") }
    let reconstruct_us = started.elapsed().as_micros();
    println!("rules {}. via cue false.", rule_line(&rules));
    println!("elm retracted. oak kept. forwards 0.");
    println!("reconstruct events {reconstruct_us} us. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the cause reload held.");
    Ok(())
}

fn decide(
    session: &mut Session,
    proposal: &Proposal,
    rules: &[Rule],
    eligible: &BTreeMap<Fact, Vec<PathBuf>>,
    arrived: &[Arrived],
    admitted: &mut Vec<Fact>,
    kept: &mut Vec<Kept>,
    model: &LocalModel,
) -> Result<Decision> {
    let extension = proposal.extension_entity.clone();
    if let Some(entity) = apply(rules, proposal, eligible) {
        let fact = fact_for(proposal, &entity);
        let cue = cues_of(proposal, eligible).into_iter().next().unwrap_or_default();
        kept_store(session, &fact, eligible, admitted, kept, Some(cue))?;
        return Ok(Decision { route: "pattern".into(), admitted: entity, proposal: String::new(), extension });
    }
    if !pending_words(proposal, arrived).is_empty() {
        return Ok(Decision { route: "gate".into(), admitted: String::new(), proposal: String::new(), extension });
    }
    let words = supported(proposal, eligible);
    let cues = cues_of(proposal, eligible);
    if words.len() >= 2 && cues.len() == 1 {
        let read = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
        return Ok(Decision { route: "neural".into(), admitted: String::new(), proposal: read.entity, extension });
    }
    if words.len() >= 2 {
        return Ok(Decision { route: "clarify".into(), admitted: String::new(), proposal: String::new(), extension });
    }
    if words.len() == 1 && cues.is_empty() && proposal.extension_entity == words[0] {
        let fact = fact_for(proposal, &words[0]);
        kept_store(session, &fact, eligible, admitted, kept, None)?;
        return Ok(Decision { route: "structural".into(), admitted: words[0].clone(), proposal: String::new(), extension });
    }
    if words.len() == 1 {
        let read = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
        let admitted_entity = if read.entity == words[0] {
            let fact = fact_for(proposal, &words[0]);
            kept_store(session, &fact, eligible, admitted, kept, None)?;
            words[0].clone()
        } else {
            String::new()
        };
        return Ok(Decision { route: "neural".into(), admitted: admitted_entity, proposal: read.entity, extension });
    }
    Ok(Decision { route: "gate".into(), admitted: String::new(), proposal: String::new(), extension })
}

fn kept_store(
    session: &mut Session,
    fact: &Fact,
    eligible: &BTreeMap<Fact, Vec<PathBuf>>,
    admitted: &mut Vec<Fact>,
    kept: &mut Vec<Kept>,
    cue: Option<String>,
) -> Result<()> {
    if admitted.contains(fact) { return Ok(()); }
    let stored = store(session, fact, eligible)?;
    if let Some(cue) = cue {
        kept.extend(stored.into_iter().map(|(path, capability)| Kept { path, capability, cue: cue.clone(), fact: fact.clone() }));
    }
    admitted.push(fact.clone());
    Ok(())
}

fn withdraw_cue(session: &mut Session, kept: &mut Vec<Kept>, admitted: &mut Vec<Fact>, cue: &str) -> Result<usize> {
    let mut facts = BTreeSet::new();
    for item in kept.iter().filter(|item| item.cue == cue) {
        let bytes = std::fs::read(&item.path)?;
        if !session.withdraw(&bytes, &item.capability) { bail!("a dependent witness did not withdraw") }
        facts.insert(item.fact.clone());
    }
    admitted.retain(|fact| !facts.contains(fact));
    Ok(facts.len())
}

fn eligible_of(arrived: &[Arrived]) -> BTreeMap<Fact, Vec<PathBuf>> {
    let mut clusters: BTreeMap<(String, String), BTreeMap<Fact, Vec<PathBuf>>> = BTreeMap::new();
    for doc in arrived {
        clusters.entry((doc.fact.entity.clone(), doc.fact.context.clone())).or_default().entry(doc.fact.clone()).or_default().push(doc.path.clone());
    }
    let mut eligible = BTreeMap::new();
    for facts in clusters.values() {
        if facts.len() != 1 { continue; }
        let (fact, files) = facts.iter().next().unwrap();
        if files.len() >= 2 { eligible.insert(fact.clone(), files.clone()); }
    }
    eligible
}

fn count_of(arrived: &[Arrived], fact: &Fact) -> usize {
    arrived.iter().filter(|doc| doc.fact == *fact).count()
}

fn pending_words(proposal: &Proposal, arrived: &[Arrived]) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| count_of(arrived, &fact_for(proposal, word)) == 1).collect()
}

fn rules_of(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<Rule> {
    let mut tally: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for proposal in proposals {
        let Some((cue, side)) = vote(notes, proposal, eligible) else { continue };
        let entry = tally.entry(cue).or_insert((0, 0));
        if side == "left" { entry.0 += 1; } else { entry.1 += 1; }
    }
    let mut rules = Vec::new();
    for (cue, (left, right)) in tally {
        if left >= 2 && right == 0 { rules.push(Rule { cue: cue.clone(), side: "left".into(), votes: left }); }
        if right >= 2 && left == 0 { rules.push(Rule { cue, side: "right".into(), votes: right }); }
    }
    rules.sort_by(|one, other| one.cue.cmp(&other.cue));
    rules
}

fn vote(notes: &[Note], proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<(String, String)> {
    let named = notes_for(notes, &proposal.sentence);
    if named.len() != 1 { return None; }
    let words = supported(proposal, eligible);
    if words.len() < 2 { return None; }
    let cues = cues_of(proposal, eligible);
    if cues.len() != 1 { return None; }
    let side = side_of(&named[0], &words)?;
    Some((cues[0].clone(), side.to_string()))
}

fn apply(rules: &[Rule], proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<String> {
    let words = supported(proposal, eligible);
    if words.len() < 2 { return None; }
    let cues = cues_of(proposal, eligible);
    if cues.len() != 1 { return None; }
    let rule = rules.iter().find(|rule| rule.cue == cues[0])?;
    if rule.side == "left" { Some(words[0].clone()) } else if rule.side == "right" { Some(words[words.len() - 1].clone()) } else { None }
}

fn side_of<'a>(named: &str, words: &'a [String]) -> Option<&'a str> {
    let left = words.first().map(String::as_str) == Some(named);
    let right = words.last().map(String::as_str) == Some(named);
    if left && !right { Some("left") } else if right && !left { Some("right") } else { None }
}

fn cues_of(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    let words = supported(proposal, eligible);
    candidates(proposal).into_iter().filter(|word| !words.iter().any(|supported| supported == word)).collect()
}

fn notes_for(notes: &[Note], sentence: &str) -> Vec<String> {
    let mut named = Vec::new();
    for note in notes {
        if note.sentence == sentence && !named.contains(&note.subject) { named.push(note.subject.clone()); }
    }
    named
}

fn rule_line(rules: &[Rule]) -> String {
    if rules.is_empty() { return "none".into(); }
    rules.iter().map(one_rule).collect::<Vec<_>>().join(" ")
}

fn one_rule(rule: &Rule) -> String {
    format!("{}:{}:{}", rule.cue, rule.side, rule.votes)
}

fn store(session: &mut Session, fact: &Fact, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<Vec<(PathBuf, String)>> {
    let files = eligible.get(fact).ok_or_else(|| anyhow::anyhow!("a fact had no documents"))?;
    if files.len() < 2 { bail!("the gate admitted a fact with fewer than two documents") }
    let mut kept = Vec::new();
    for file in files {
        let bytes = std::fs::read(file)?;
        let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
        let Some(capability) = session.note_bound(&bytes, &[claim]) else { bail!("a second witness did not enter") };
        kept.push((file.clone(), capability));
    }
    if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") {
        bail!("two agreeing documents did not make the fact consistent")
    }
    Ok(kept)
}

fn bare(sentence: &str) -> Proposal {
    let (context, relation, outcome) = anchors(sentence);
    Proposal { sentence: normalize(sentence), extension_entity: extended_entity(sentence), context, relation, outcome }
}

fn supported(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).collect()
}

fn score_of(decisions: &[Decision], gold: &[Gold]) -> Result<(usize, usize, usize, usize, usize, usize, usize, usize)> {
    if decisions.len() != gold.len() { bail!("the score did not cover the journal") }
    let mut wrong = 0usize;
    let mut neural = 0usize;
    let mut matched = 0usize;
    let mut abstained = 0usize;
    let mut missed = 0usize;
    let mut extension_matched = 0usize;
    let mut pattern_matched = 0usize;
    let mut disagreed = 0usize;
    for (decision, row) in decisions.iter().zip(gold.iter()) {
        if decision.route != row.kind { wrong += 1; }
        if row.kind == "pattern" || row.kind == "structural" {
            if decision.admitted != row.entity { wrong += 1; }
        } else if !decision.admitted.is_empty() && decision.admitted != row.entity {
            wrong += 1;
        }
        if row.kind == "pattern" {
            if decision.admitted == row.entity { pattern_matched += 1; }
            if decision.extension != decision.admitted { disagreed += 1; }
        }
        if decision.route == "neural" {
            neural += 1;
            if decision.extension == row.entity { extension_matched += 1; }
            if decision.proposal.is_empty() { abstained += 1; }
            else if decision.proposal == row.entity { matched += 1; }
            else { missed += 1; }
        }
        println!("after score route {} proposal {} extension {} gold {} {}.", decision.route, shown(&decision.proposal), shown(&decision.extension), row.kind, row.entity);
    }
    Ok((wrong, neural, matched, abstained, missed, extension_matched, pattern_matched, disagreed))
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

fn normalize(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn lock_extension() -> Result<()> {
    let locked = [
        ("old pebble is warm at marsh then", "pebble"),
        ("fig or yam is pale at lip", "yam"),
        ("elm via ash is damp at wick", "ash"),
        ("is damp at wick elm via ash", "ash"),
        ("ash via elm is damp at wick", "elm"),
        ("cow via pit is firm at dock", "pit"),
        ("nib rue amid is mild at tar", "amid"),
        ("is mild at tar rue amid nib", "nib"),
        ("ivy amid oak is cool at glen", "oak"),
        ("gem via pip jot is dark at rim", "jot"),
    ];
    for (sentence, entity) in locked {
        if extended_entity(sentence) != entity { bail!("the extension moved on `{sentence}`") }
    }
    Ok(())
}

fn reconstructed(session: &mut Session, fact: &Fact) -> bool {
    let asked = session.ask(&format!("{} is {} at {}", fact.entity, fact.outcome, fact.context));
    session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) == Some("consistent")
        && asked.as_ref().map(|found| found.decision) == Some("reconstructed")
        && asked.as_ref().map(|found| !found.weights_loaded).unwrap_or(false)
}

fn load_note(path: &Path) -> Result<Note> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let sentence = normalize(lines.next().unwrap_or(""));
    let subject_line = lines.next().unwrap_or("");
    let Some(rest) = subject_line.strip_prefix("subject") else { bail!("a clarification did not name a subject") };
    let subject = rest.split_whitespace().next().unwrap_or("").to_string();
    if sentence.is_empty() || subject.is_empty() { bail!("a clarification was empty") }
    Ok(Note { sentence, subject })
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

fn load_journal(path: &Path) -> Result<Vec<Event>> {
    let mut events = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if line.contains("leftmost") || line.contains("rightmost") || line.contains("subject") || line.contains("pattern") {
            bail!("the journal was labeled")
        }
        let Some((kind, rest)) = line.split_once('\t') else { bail!("the journal was labeled") };
        if rest.is_empty() { bail!("the journal had an empty event") }
        match kind {
            "ask" => events.push(Event::Ask(normalize(rest))),
            "doc" => events.push(Event::Doc(rest.to_string())),
            "note" => events.push(Event::Note(rest.to_string())),
            _ => bail!("the journal was labeled"),
        }
    }
    if events.is_empty() { bail!("the journal was empty") }
    Ok(events)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let _sentence = parts.next().unwrap_or("");
        let entity = parts.next().unwrap_or("").to_string();
        let _context = parts.next();
        let _relation = parts.next();
        let _outcome = parts.next();
        let kind = parts.next().unwrap_or("").to_string();
        if entity.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { entity, kind });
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
    fn a_document_does_not_count_before_it_arrives_and_a_copy_does_not_vote() {
        let root = std::env::temp_dir().join(format!("maslow_v0188_cause_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("cause"), &root.join("cause")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        let entities: Vec<&str> = admitted.lines().filter_map(|line| line.split('\t').next()).collect();
        for noun in ["ann", "fig", "kit", "bee", "rue", "nib", "oak", "solo"] {
            assert!(entities.contains(&noun), "{noun} was not admitted");
        }
        for noun in ["peg", "yam", "pit", "ivy", "pip", "jot", "brass", "elm", "ash", "cow", "gem"] {
            assert!(!entities.contains(&noun), "{noun} was admitted");
        }
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let session = crate::foundation::Session::load(&root.join("maslow_v0188.json")).unwrap();
        assert_eq!(session.standing("elm", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("ash", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("cow", "dock", "is", "firm"), Some("retracted"));
        assert_eq!(session.standing("oak", "glen", "is", "cool"), Some("consistent"));
        assert_eq!(session.standing("rue", "tar", "is", "mild"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
