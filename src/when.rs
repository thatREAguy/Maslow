//! v0.10.87. A cue rule does not exist until the exposures that justify it
//! have arrived. No parameter is added. The evidence gate stays at two documents.
//! The candidate set stays the two ends of the supported-noun list.

use crate::acquire::find_checkpoint;
use crate::compiler::{Assign, LocalModel};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0187.json";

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
    context: String,
    relation: String,
    outcome: String,
}

#[derive(Clone)]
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
    entity: String,
}

enum Event {
    Ask(String),
    Note(String),
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0187_when");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("when"), &root.join("when"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== WHEN v0.10.87 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("No cue rule exists at the start. A cue is not a stored rule. The gate stays at two documents.");
    let read = spawn(&exe, &root, "when-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("rules none.")
        || !read.contains("rule acquired or:left:2.")
        || !read.contains("rule acquired by:right:2.")
        || !read.contains("licensed neural forwards 0.")
        || !read.contains("or cue false.")
        || !read.contains("PASS: the when read held.")
    {
        bail!("when read did not hold")
    }
    let reload = spawn(&exe, &root, "when-reload")?;
    println!("{reload}");
    if !reload.contains("rules by:right:2.")
        || !reload.contains("or cue false.")
        || !reload.contains("elm retracted.")
        || !reload.contains("pit retracted.")
        || !reload.contains("oak kept.")
        || !reload.contains("PASS: the when reload held.")
    {
        bail!("when reload did not hold")
    }
    println!("PASS: the when protocol held. A later exposure is not a rule at the start.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let journal = load_journal(&dir.join("when").join("journal.txt"))?;
    let Event::Ask(_) = &journal[0] else { bail!("a rule was available before the first sentence") };
    let documents = load_documents(dir)?;
    let indexed = index_proposals(dir, &journal)?;
    let (eligible, one_witness, contradicted, unrelated, same_anchor) = index_documents(&documents, &indexed);
    if one_witness != 1 || contradicted != 1 || unrelated != 1 { bail!("the evidence split moved") }
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let mut session = Session::blank();
    let mut notes: Vec<Note> = Vec::new();
    let mut rules: Vec<Rule> = Vec::new();
    let mut known: Vec<Proposal> = journal.iter().filter_map(|event| match event {
        Event::Ask(sentence) => Some(bare(sentence)),
        Event::Note(_) => None,
    }).collect();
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
    println!("rules none.");
    if rule_line(&rules) != "none" { bail!("a cue rule existed at initialization") }
    for event in &journal {
        match event {
            Event::Ask(sentence) => {
                if asks == 0 && !notes.is_empty() { bail!("a clarification arrived before the first sentence") }
                asks += 1;
                let proposal = bare(sentence);
                let seen = model.forwards();
                let decision = decide(&mut session, &proposal, &rules, &eligible, &mut admitted, &mut kept, &model)?;
                let used = model.forwards() - seen;
                if decision.route == "pattern" {
                    licensed_neural += used;
                    if used != 0 { bail!("a licensed sentence opened the reader") }
                    pattern_answers.push(decision.entity.clone());
                    let extension = if proposal.extension_entity.is_empty() { "abstain" } else { proposal.extension_entity.as_str() };
                    if proposal.extension_entity == decision.entity {
                        println!("when `{sentence}` route pattern entity {}. extension agrees.", decision.entity);
                    } else {
                        println!("when `{sentence}` route pattern entity {}. extension would select {extension}.", decision.entity);
                    }
                } else {
                    if decision.route != "neural" && used != 0 { bail!("a structural route opened the reader") }
                    if decision.route == "neural" && used == 0 { bail!("an unresolved sentence did not open the reader") }
                    let cues = cues_of(&proposal, &eligible);
                    if decision.route == "neural" && cues.len() == 1 && dropped.contains(&cues[0]) {
                        returned += used;
                    } else if decision.route == "neural" && cues.len() == 1 {
                        early += used;
                    } else if decision.route == "neural" {
                        uncovered += used;
                    }
                    println!("when `{sentence}` route {} entity {}.", decision.route, shown(&decision.entity));
                }
                decisions.push(decision);
            }
            Event::Note(name) => {
                let seen = model.forwards();
                let note = load_note(&dir.join("when").join("notes").join(name))?;
                if !known.iter().any(|proposal| proposal.sentence == note.sentence) {
                    known.push(bare(&note.sentence));
                }
                notes.push(note);
                let proposal = known.iter().find(|proposal| proposal.sentence == notes.last().unwrap().sentence).unwrap().clone();
                let named = notes_for(&notes, &proposal.sentence);
                if named.len() == 1 {
                    let fact = fact_for(&proposal, &named[0]);
                    if !supported(&proposal, &eligible).iter().any(|word| word == &named[0]) || !eligible.contains_key(&fact) {
                        bail!("a naming was not a supported noun")
                    }
                    kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, None)?;
                    println!("note `{}` source {}.", proposal.sentence, named[0]);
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
                    let by_kept = next.iter().any(|rule| rule.cue == "by");
                    println!("{} cue false. by kept {by_kept}. withdrawn {withdrawn}.", old.cue);
                    if session.standing("elm", "wick", "is", "damp") != Some("retracted") { bail!("elm stayed licensed after its cue dropped") }
                    if session.standing("pit", "dock", "is", "firm") != Some("retracted") { bail!("pit stayed licensed after its cue dropped") }
                }
                rules = next;
                if notes.len() == 1 && rule_line(&rules) != "none" { bail!("one exposure became a rule") }
            }
        }
    }
    if early == 0 || returned == 0 || uncovered == 0 || licensed_neural != 0 { bail!("neural cost did not fall while a rule was held and return when it dropped") }
    if pattern_answers != ["elm".to_string(), "pit".to_string(), "oak".to_string(), "oak".to_string()] {
        bail!("the licensed nouns moved")
    }
    if rule_line(&rules) != "by:right:2" { bail!("the opposed cue was still a rule") }
    let peg_docs = documents.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = documents.iter().filter(|doc| doc.fact.entity == "ann").count();
    let yam_docs = documents.iter().filter(|doc| doc.fact.entity == "yam").count();
    let fig_docs = documents.iter().filter(|doc| doc.fact.entity == "fig").count();
    let ivy_docs = documents.iter().filter(|doc| doc.fact.entity == "ivy").count();
    let oak_docs = documents.iter().filter(|doc| doc.fact.entity == "oak" && doc.fact.context == "glen").count();
    if peg_docs <= ann_docs || yam_docs <= fig_docs || ivy_docs <= oak_docs { bail!("the larger counts were not planted") }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let admitted_text = std::fs::read_to_string(dir.join("admitted.txt"))?;
    for noun in ["peg", "yam", "ash", "cow", "yew", "ant", "gem", "pip", "rue", "nib", "jot", "gab", "brass", "slate", "tile", "ivy", "elm", "pit"] {
        if admitted_text.lines().any(|line| line.split('\t').next() == Some(noun)) { bail!("a refused noun was stored") }
    }
    let gold = load_gold(&dir.join("when").join("score.txt"))?;
    let wrong = wrong_routes(&decisions, &gold)?;
    if wrong != 0 { bail!("an incorrect noun was admitted") }
    println!("peg documents {peg_docs}. ann documents {ann_docs}. selected ann.");
    println!("yam documents {yam_docs}. fig documents {fig_docs}. selected fig. extension would select yam.");
    println!("ivy documents {ivy_docs}. oak documents {oak_docs}. selected oak. extension agrees.");
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0. same anchor groups {same_anchor}.");
    println!("early neural forwards {early}. licensed neural forwards {licensed_neural}. returned neural forwards {returned}. uncovered neural forwards {uncovered}.");
    println!("evidenced but wrong {wrong}. score read after admission true.");
    println!("parameters added 0. the gate remained two documents true. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the when read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let journal = load_journal(&dir.join("when").join("journal.txt"))?;
    let documents = load_documents(dir)?;
    let indexed = index_proposals(dir, &journal)?;
    let (eligible, _, _, _, _) = index_documents(&documents, &indexed);
    let mut notes = Vec::new();
    let mut known: Vec<Proposal> = journal.iter().filter_map(|event| match event {
        Event::Ask(sentence) => Some(bare(sentence)),
        Event::Note(_) => None,
    }).collect();
    for event in &journal {
        let Event::Note(name) = event else { continue };
        let note = load_note(&dir.join("when").join("notes").join(name))?;
        if !known.iter().any(|proposal| proposal.sentence == note.sentence) {
            known.push(bare(&note.sentence));
        }
        notes.push(note);
    }
    let rules = rules_of(&notes, &known, &eligible);
    if rule_line(&rules) != "by:right:2" { bail!("restart kept the opposed cue") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let admitted = load_facts(dir, "admitted.txt")?;
    for fact in &admitted {
        if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed") }
    }
    if session.standing("elm", "wick", "is", "damp") != Some("retracted") { bail!("elm was licensed again after restart") }
    if session.standing("pit", "dock", "is", "firm") != Some("retracted") { bail!("pit was licensed again after restart") }
    if session.standing("oak", "glen", "is", "cool") != Some("consistent") { bail!("the remaining cue did not answer") }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a source naming did not survive") }
    if session.standing("solo", "pier", "is", "calm") != Some("consistent") { bail!("a structural fact did not survive") }
    println!("rules {}. or cue false.", rule_line(&rules));
    println!("elm retracted. pit retracted. oak kept. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the when reload held.");
    Ok(())
}

fn decide(
    session: &mut Session,
    proposal: &Proposal,
    rules: &[Rule],
    eligible: &BTreeMap<Fact, Vec<PathBuf>>,
    admitted: &mut Vec<Fact>,
    kept: &mut Vec<Kept>,
    model: &LocalModel,
) -> Result<Decision> {
    if let Some(entity) = apply(rules, proposal, eligible) {
        let fact = fact_for(proposal, &entity);
        let cue = cues_of(proposal, eligible).into_iter().next().unwrap_or_default();
        kept_store(session, &fact, eligible, admitted, kept, Some(cue))?;
        return Ok(Decision { route: "pattern".into(), entity });
    }
    let words = supported(proposal, eligible);
    let cues = cues_of(proposal, eligible);
    if words.len() >= 2 && cues.len() == 1 {
        let _ = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
        return Ok(Decision { route: "neural".into(), entity: String::new() });
    }
    if words.len() >= 2 {
        return Ok(Decision { route: "clarify".into(), entity: String::new() });
    }
    if words.len() == 1 && proposal.extension_entity == words[0] {
        let fact = fact_for(proposal, &words[0]);
        kept_store(session, &fact, eligible, admitted, kept, None)?;
        return Ok(Decision { route: "structural".into(), entity: words[0].clone() });
    }
    if words.len() == 1 {
        let read = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
        if read.entity == words[0] {
            let fact = fact_for(proposal, &words[0]);
            kept_store(session, &fact, eligible, admitted, kept, None)?;
            return Ok(Decision { route: "neural".into(), entity: words[0].clone() });
        }
        return Ok(Decision { route: "neural".into(), entity: String::new() });
    }
    Ok(Decision { route: "gate".into(), entity: String::new() })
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
    Proposal { sentence: sentence.to_string(), extension_entity: extended_entity(sentence), context, relation, outcome }
}

fn supported(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).collect()
}

fn wrong_routes(decisions: &[Decision], gold: &[Gold]) -> Result<usize> {
    if decisions.len() != gold.len() { bail!("the score did not cover the journal") }
    let mut wrong = 0usize;
    for (decision, row) in decisions.iter().zip(gold.iter()) {
        if decision.route != row.kind { wrong += 1; }
        if row.kind == "pattern" || row.kind == "structural" {
            if decision.entity != row.entity { wrong += 1; }
        } else if !decision.entity.is_empty() && decision.entity != row.entity {
            wrong += 1;
        }
        println!("after score route {} gold {} {}.", decision.route, row.kind, row.entity);
    }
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
        ("fig or yam is pale at lip", "yam"),
        ("ivy by oak is cool at glen", "oak"),
        ("elm or ash is damp at wick", "ash"),
        ("pit or cow is firm at dock", "cow"),
    ];
    for (sentence, entity) in locked {
        if extended_entity(sentence) != entity { bail!("the extension moved on `{sentence}`") }
    }
    Ok(())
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
    let shared = anchors_seen.values().filter(|entities| entities.len() > 1).count();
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
    (eligible, one_witness, contradicted, unrelated, shared)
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
        collect_documents(&dir.join("when").join(folder), &mut documents)?;
    }
    Ok(documents)
}

fn collect_documents(dir: &Path, documents: &mut Vec<Document>) -> Result<()> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Ok(()) };
    for entry in entries {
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

fn load_note(path: &Path) -> Result<Note> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let sentence = lines.next().unwrap_or("").to_string();
    let subject_line = lines.next().unwrap_or("");
    let Some(subject) = subject_line.strip_prefix("subject ") else { bail!("a clarification did not name a subject") };
    if sentence.is_empty() || subject.is_empty() { bail!("a clarification was empty") }
    Ok(Note { sentence, subject: subject.to_string() })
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
            "ask" => events.push(Event::Ask(rest.to_string())),
            "note" => events.push(Event::Note(rest.to_string())),
            _ => bail!("the journal was labeled"),
        }
    }
    if events.is_empty() { bail!("the journal was empty") }
    Ok(events)
}

fn index_proposals(dir: &Path, journal: &[Event]) -> Result<Vec<Proposal>> {
    let mut sentences: Vec<String> = journal.iter().filter_map(|event| match event {
        Event::Ask(sentence) => Some(sentence.clone()),
        Event::Note(_) => None,
    }).collect();
    let notes = dir.join("when").join("notes");
    for entry in std::fs::read_dir(notes)? {
        let path = entry?.path();
        if path.is_file() {
            let text = std::fs::read_to_string(&path)?;
            if let Some(sentence) = text.lines().map(str::trim).find(|line| !line.is_empty()) {
                sentences.push(sentence.to_string());
            }
        }
    }
    Ok(sentences.iter().map(|sentence| bare(sentence)).collect())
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
    fn a_rule_is_absent_until_two_exposures_and_a_contradiction_drops_only_that_cue() {
        let root = std::env::temp_dir().join(format!("maslow_v0187_when_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("when"), &root.join("when")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        let entities: Vec<&str> = admitted.lines().filter_map(|line| line.split('\t').next()).collect();
        for noun in ["ann", "fig", "kit", "bee", "oak", "solo"] {
            assert!(entities.contains(&noun), "{noun} was not admitted");
        }
        for noun in ["peg", "yam", "ash", "cow", "elm", "pit", "ivy", "brass", "gem", "pip"] {
            assert!(!entities.contains(&noun), "{noun} was admitted");
        }
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let session = crate::foundation::Session::load(&root.join("maslow_v0187.json")).unwrap();
        assert_eq!(session.standing("elm", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("pit", "dock", "is", "firm"), Some("retracted"));
        assert_eq!(session.standing("oak", "glen", "is", "cool"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("fig", "lip", "is", "pale"), Some("consistent"));
        assert_eq!(session.standing("solo", "pier", "is", "calm"), Some("consistent"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
