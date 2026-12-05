//! v0.10.89. A hypothesis is a cue, a width, and an index.
//! The index is the place the exposures named. It is not a table, and it is not a neural proposal.
//! A rule covers only the width it was acquired at. Two documents can restrict it.
//! A second contradicted application retires it. No parameter is added.

use crate::acquire::find_checkpoint;
use crate::compiler::{Assign, LocalModel};
use crate::foundation::{canonical_document, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MEMORY: &str = "maslow_v0189.json";

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Fact {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Doc {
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

#[derive(Clone)]
struct Rule {
    cue: String,
    width: usize,
    index: usize,
    votes: usize,
}

#[derive(Clone)]
struct Hit {
    entity: String,
    cue: String,
    width: usize,
    index: usize,
}

struct Kept {
    path: PathBuf,
    capability: String,
    fact: Fact,
}

struct Lic {
    cue: String,
    width: usize,
    index: usize,
    fact: Fact,
    sentences: Vec<String>,
    live: bool,
}

struct World {
    arrived: Vec<Doc>,
    counters: Vec<Doc>,
    notes: Vec<Note>,
    known: Vec<Proposal>,
    rules: Vec<Rule>,
    licensed: Vec<Lic>,
    invalidated: BTreeSet<(String, usize)>,
    restricted: BTreeSet<String>,
    dropped: BTreeSet<String>,
}

struct Decision {
    route: String,
    admitted: String,
    proposal: String,
    extension: String,
}

struct Gold {
    entity: String,
    kind: String,
}

enum Event {
    Ask(String),
    Doc(String),
    Note(String),
}

enum RouteKind {
    Pattern(Hit),
    Gate,
    Neural { insufficient: bool, sole: bool },
    Structural(String),
    Clarify,
}

enum Change {
    Held,
    Restricted { cue: String, width: usize, index: usize, facts: Vec<Fact> },
    Invalidated { cue: String, width: usize, index: usize, facts: Vec<Fact> },
}

enum Absorb {
    DuplicateDoc,
    DuplicateNote,
    Document,
    Counter(Option<Change>),
    Noted { acquired: Vec<Rule>, dropped: Vec<Rule> },
    Ask(RouteKind),
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0189_space");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("space"), &root.join("space"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== SPACE v0.10.89 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A hypothesis is cue:width:index. A different width is not covered. Two documents can retire a rule. A proposal is not a position.");
    let read = spawn(&exe, &root, "space-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("rules none.")
        || !read.contains("duplicate document rejected.")
        || !read.contains("duplicate exposure rejected.")
        || !read.contains("one witness is not support.")
        || !read.contains("rule acquired upon:2:0:2.")
        || !read.contains("rule acquired along:3:1:2.")
        || !read.contains("strategy insufficient.")
        || !read.contains("licensed neural forwards 0.")
        || !read.contains("one counterexample is not a restriction.")
        || !read.contains("rule restricted upon:2:0.")
        || !read.contains("rule invalidated upon:2:0.")
        || !read.contains("neural supplied a rule 0.")
        || !read.contains("upon cue false.")
        || !read.contains("along kept true.")
        || !read.contains("acquire events ")
        || !read.contains("PASS: the space read held.")
    {
        bail!("space read did not hold")
    }
    let reload = spawn(&exe, &root, "space-reload")?;
    println!("{reload}");
    if !reload.contains("rules along:3:1:2.")
        || !reload.contains("upon cue false.")
        || !reload.contains("elm retracted.")
        || !reload.contains("kit kept.")
        || !reload.contains("reconstruct events ")
        || !reload.contains("PASS: the space reload held.")
    {
        bail!("space reload did not hold")
    }
    println!("PASS: the space protocol held. A proposal is not a position.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let journal = load_journal(&dir.join("space").join("journal.txt"))?;
    let Event::Ask(_) = &journal[0] else { bail!("evidence was available before the first sentence") };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let mut session = Session::blank();
    let mut world = World::blank();
    let mut admitted = Vec::new();
    let mut kept = Vec::new();
    let mut decisions = Vec::new();
    let mut pattern_answers = Vec::new();
    let mut early = 0u64;
    let mut returned = 0u64;
    let mut uncovered = 0u64;
    let mut licensed_neural = 0u64;
    let mut insufficient_count = 0usize;
    let mut saw_upon = false;
    let mut saw_along = false;
    let mut saw_held = false;
    let mut saw_restricted = false;
    let mut saw_invalidated = false;
    let mut asks = 0usize;
    let started = Instant::now();
    println!("rules none.");
    if rule_line(&world.rules) != "none" { bail!("a cue rule existed at initialization") }
    for event in &journal {
        match absorb(&mut world, event, dir)? {
            Absorb::DuplicateDoc => println!("duplicate document rejected."),
            Absorb::Document => {}
            Absorb::DuplicateNote => {
                let seen = model.forwards();
                println!("duplicate exposure rejected.");
                if model.forwards() != seen { bail!("a duplicate exposure opened the reader") }
            }
            Absorb::Counter(change) => {
                let seen = model.forwards();
                match change {
                    Some(Change::Held) => {
                        saw_held = true;
                        println!("one counterexample is not a restriction.");
                    }
                    Some(Change::Restricted { cue, width, index, facts }) => {
                        saw_restricted = true;
                        let withdrawn = withdraw_facts(&mut session, &mut kept, &mut admitted, &facts)?;
                        println!("rule restricted {cue}:{width}:{index}. withdrawn {withdrawn}.");
                    }
                    Some(Change::Invalidated { cue, width, index, facts }) => {
                        saw_invalidated = true;
                        let withdrawn = withdraw_facts(&mut session, &mut kept, &mut admitted, &facts)?;
                        let along_kept = world.rules.iter().any(|rule| rule.cue == "along");
                        println!("rule invalidated {cue}:{width}:{index}.");
                        println!("{cue} cue false. along kept {along_kept}. withdrawn {withdrawn}.");
                    }
                    None => {}
                }
                if model.forwards() != seen { bail!("a document opened the reader") }
            }
            Absorb::Noted { acquired, dropped } => {
                let seen = model.forwards();
                let note = world.notes.last().cloned().unwrap();
                let proposal = world.known.iter().find(|item| item.sentence == note.sentence).unwrap().clone();
                let eligible = eligible_of(&world.arrived);
                let named = notes_for(&world.notes, &proposal.sentence);
                if named.len() == 1 {
                    if !supported(&proposal, &eligible).iter().any(|word| word == &named[0]) {
                        bail!("a naming was not a supported noun")
                    }
                    let fact = fact_for(&proposal, &named[0]);
                    kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, false)?;
                    println!("note `{}` source {}.", proposal.sentence, named[0]);
                } else if !named.is_empty() {
                    println!("note `{}` opposes. source kept {}.", proposal.sentence, named[0]);
                } else {
                    bail!("a clarification named nothing")
                }
                if model.forwards() != seen { bail!("a clarification opened the reader") }
                for rule in &acquired {
                    if rule.cue == "upon" && rule.width == 2 && rule.index == 0 { saw_upon = true; }
                    if rule.cue == "along" && rule.width == 3 && rule.index == 1 { saw_along = true; }
                    println!("rule acquired {}.", one_rule(rule));
                }
                for old in &dropped {
                    println!("{} cue false.", old.cue);
                }
            }
            Absorb::Ask(route) => {
                let Event::Ask(sentence) = event else { bail!("the route was not a sentence") };
                if asks == 0 && !world.arrived.is_empty() { bail!("a document arrived before the first sentence") }
                asks += 1;
                let proposal = bare(sentence);
                let eligible = eligible_of(&world.arrived);
                let seen = model.forwards();
                let extension = proposal.extension_entity.clone();
                let decision = match route {
                    RouteKind::Pattern(hit) => {
                        let fact = fact_for(&proposal, &hit.entity);
                        kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, true)?;
                        let used = model.forwards() - seen;
                        licensed_neural += used;
                        if used != 0 { bail!("a licensed sentence opened the reader") }
                        pattern_answers.push(hit.entity.clone());
                        if extension == hit.entity {
                            println!("space `{sentence}` route pattern entity {}. extension agrees.", hit.entity);
                        } else {
                            let shown_extension = if extension.is_empty() { "abstain" } else { extension.as_str() };
                            println!("space `{sentence}` route pattern entity {}. extension would select {shown_extension}.", hit.entity);
                        }
                        Decision { route: "pattern".into(), admitted: hit.entity, proposal: String::new(), extension }
                    }
                    RouteKind::Neural { insufficient, sole } => {
                        let read = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
                        let used = model.forwards() - seen;
                        if used == 0 { bail!("an unresolved sentence did not open the reader") }
                        let words = supported(&proposal, &eligible);
                        let cues = cues_of(&proposal, &eligible);
                        let admitted_entity = if sole && words.len() == 1 && read.entity == words[0] {
                            let fact = fact_for(&proposal, &words[0]);
                            kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, false)?;
                            words[0].clone()
                        } else {
                            String::new()
                        };
                        if insufficient {
                            returned += used;
                            insufficient_count += 1;
                        } else if cues.len() == 1 {
                            early += used;
                        } else {
                            uncovered += used;
                        }
                        if insufficient {
                            println!("space `{sentence}` route neural proposal {} extension {} admitted {}. strategy insufficient.", shown(&read.entity), shown(&extension), shown(&admitted_entity));
                        } else {
                            println!("space `{sentence}` route neural proposal {} extension {} admitted {}.", shown(&read.entity), shown(&extension), shown(&admitted_entity));
                        }
                        Decision { route: "neural".into(), admitted: admitted_entity, proposal: read.entity, extension }
                    }
                    RouteKind::Gate => {
                        if model.forwards() != seen { bail!("a structural route opened the reader") }
                        if pending_words(&proposal, &world.arrived).iter().any(|word| count_of(&world.arrived, &fact_for(&proposal, word)) == 1) {
                            println!("one witness is not support.");
                        }
                        println!("space `{sentence}` route gate entity abstain.");
                        Decision { route: "gate".into(), admitted: String::new(), proposal: String::new(), extension }
                    }
                    RouteKind::Structural(entity) => {
                        if model.forwards() != seen { bail!("a structural route opened the reader") }
                        let fact = fact_for(&proposal, &entity);
                        kept_store(&mut session, &fact, &eligible, &mut admitted, &mut kept, false)?;
                        println!("space `{sentence}` route structural entity {entity}.");
                        Decision { route: "structural".into(), admitted: entity, proposal: String::new(), extension }
                    }
                    RouteKind::Clarify => {
                        if model.forwards() != seen { bail!("a structural route opened the reader") }
                        println!("space `{sentence}` route clarify entity abstain.");
                        Decision { route: "clarify".into(), admitted: String::new(), proposal: String::new(), extension }
                    }
                };
                decisions.push(decision);
            }
        }
    }
    let acquire_us = started.elapsed().as_micros();
    if !saw_upon || !saw_along || !saw_held || !saw_restricted || !saw_invalidated {
        bail!("the hypothesis was not acquired and then retired by documents")
    }
    if insufficient_count < 3 { bail!("the strategy was not recognized as insufficient") }
    if early == 0 || returned == 0 || uncovered == 0 || licensed_neural != 0 {
        bail!("neural cost did not fall while a rule was held and return when it did not cover")
    }
    if pattern_answers != ["elm", "ash", "cow", "kit", "ash", "kit"].into_iter().map(str::to_string).collect::<Vec<_>>() {
        bail!("the licensed nouns moved: {}", pattern_answers.join(" "))
    }
    if rule_line(&world.rules) != "along:3:1:2" { bail!("the retired rule was still active: {}", rule_line(&world.rules)) }
    let eligible = eligible_of(&world.arrived);
    let voted = rules_of(&world.notes, &world.known, &eligible);
    if !voted.iter().any(|rule| rule.cue == "upon" && rule.width == 2 && rule.index == 0) {
        bail!("the exposures no longer vote for the retired rule")
    }
    for rule in &world.rules {
        let same = voted.iter().find(|item| item.cue == rule.cue && item.width == rule.width);
        if same.map(|item| item.index) != Some(rule.index) { bail!("a position was not voted") }
    }
    let replayed = replay(dir)?;
    if rule_line(&replayed.rules) != rule_line(&world.rules) { bail!("the same files would not derive the same rule on restart") }
    let peg_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "ann").count();
    let yam_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "yam").count();
    let fig_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "fig").count();
    let ant_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "ant").count();
    let kit_docs = world.arrived.iter().filter(|doc| doc.fact.entity == "kit").count();
    if peg_docs <= ann_docs || yam_docs <= fig_docs || ant_docs <= kit_docs { bail!("the larger counts were not planted") }
    for (entity, context, relation, outcome) in [("elm", "wick", "is", "damp"), ("ash", "wick", "is", "damp"), ("cow", "dock", "is", "firm")] {
        if session.standing(entity, context, relation, outcome) != Some("retracted") { bail!("{entity} stayed licensed") }
    }
    if session.standing("kit", "fen", "is", "bare") != Some("consistent") { bail!("the non-end position did not answer") }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a source naming did not survive") }
    if session.standing("pip", "rim", "is", "dark") != Some("consistent") { bail!("a non-end source did not survive") }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let admitted_text = std::fs::read_to_string(dir.join("admitted.txt"))?;
    for noun in ["peg", "yam", "pit", "hen", "ant", "yew", "gem", "jot", "nib", "bee", "brass", "elm", "ash", "cow"] {
        if admitted_text.lines().any(|line| line.split('\t').next() == Some(noun)) { bail!("a refused noun was stored") }
    }
    let gold = load_gold(&dir.join("space").join("score.txt"))?;
    let (wrong, neural, matched, abstained, missed, extension_matched, pattern_matched, disagreed) = score_of(&decisions, &gold)?;
    if wrong != 0 { bail!("an incorrect noun was admitted") }
    if neural == 0 || matched + abstained + missed != neural || pattern_matched != pattern_answers.len() || disagreed != pattern_answers.len() {
        bail!("the neural and structural proposals were not measured separately")
    }
    println!("peg documents {peg_docs}. ann documents {ann_docs}. selected ann.");
    println!("yam documents {yam_docs}. fig documents {fig_docs}. selected fig.");
    println!("ant documents {ant_docs}. kit documents {kit_docs}. selected kit.");
    println!("neural proposals {neural}. matched {matched}. abstained {abstained}. wrong {missed}. extension matched {extension_matched} of {neural}. pattern matched {pattern_matched}. extension disagreed {disagreed}.");
    println!("early neural forwards {early}. licensed neural forwards {licensed_neural}. returned neural forwards {returned}. uncovered neural forwards {uncovered}.");
    println!("neural supplied a rule 0. evidenced but wrong {wrong}. score read after admission true.");
    println!("rules {}.", rule_line(&world.rules));
    println!("acquire events {} {acquire_us} us.", journal.len());
    println!("parameters added 0. the gate remained two documents true. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the space read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let started = Instant::now();
    let world = replay(dir)?;
    if rule_line(&world.rules) != "along:3:1:2" { bail!("restart kept the retired rule") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let admitted = load_facts(dir, "admitted.txt")?;
    for fact in &admitted {
        if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed") }
    }
    if session.standing("elm", "wick", "is", "damp") != Some("retracted") { bail!("elm was licensed again after restart") }
    if session.standing("ash", "wick", "is", "damp") != Some("retracted") { bail!("ash was licensed again after restart") }
    if session.standing("cow", "dock", "is", "firm") != Some("retracted") { bail!("cow was licensed again after restart") }
    if session.standing("kit", "fen", "is", "bare") != Some("consistent") { bail!("the non-end position did not answer") }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a source naming did not survive") }
    let reconstruct_us = started.elapsed().as_micros();
    println!("rules {}. upon cue false.", rule_line(&world.rules));
    println!("elm retracted. kit kept. forwards 0.");
    println!("reconstruct events {reconstruct_us} us. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the space reload held.");
    Ok(())
}

fn replay(dir: &Path) -> Result<World> {
    let journal = load_journal(&dir.join("space").join("journal.txt"))?;
    let mut world = World::blank();
    for event in &journal {
        absorb(&mut world, event, dir)?;
    }
    Ok(world)
}

fn absorb(world: &mut World, event: &Event, dir: &Path) -> Result<Absorb> {
    match event {
        Event::Doc(name) => {
            let file = dir.join("space").join("evidence").join(name);
            let text = std::fs::read_to_string(&file)?;
            let canonical = canonical_document(text.as_bytes()).unwrap_or_default();
            if canonical.is_empty() { bail!("a document stated nothing") }
            if world.arrived.iter().any(|doc| doc.canonical == canonical) || world.counters.iter().any(|doc| doc.canonical == canonical) {
                return Ok(Absorb::DuplicateDoc);
            }
            let Some(fact) = text.lines().find_map(fact_of) else { bail!("a document stated no fact") };
            if fact.relation == "is not" {
                world.counters.push(Doc { path: file, fact, canonical });
                let change = consider_counters(world);
                return Ok(Absorb::Counter(change));
            }
            world.arrived.push(Doc { path: file, fact, canonical });
            Ok(Absorb::Document)
        }
        Event::Ask(sentence) => {
            let proposal = bare(sentence);
            if !world.known.iter().any(|item| item.sentence == proposal.sentence) { world.known.push(proposal.clone()); }
            let route = classify(world, &proposal);
            if let RouteKind::Pattern(hit) = &route {
                let fact = fact_for(&proposal, &hit.entity);
                license(world, &proposal.sentence, &hit.cue, hit.width, hit.index, &fact);
            }
            Ok(Absorb::Ask(route))
        }
        Event::Note(name) => {
            let note = load_note(&dir.join("space").join("notes").join(name))?;
            if world.notes.iter().any(|old| old == &note) { return Ok(Absorb::DuplicateNote); }
            if !world.known.iter().any(|item| item.sentence == note.sentence) { world.known.push(bare(&note.sentence)); }
            world.notes.push(note);
            let (acquired, dropped) = refresh_and_diff(world);
            for cue in ["upon", "along"] {
                let marker = format!(" {cue} ");
                let count = world.notes.iter().filter(|item| item.sentence.contains(marker.as_str())).count();
                if count == 1 && world.rules.iter().any(|rule| rule.cue == cue) { bail!("one exposure became a rule") }
            }
            for old in &dropped {
                if !world.rules.iter().any(|rule| rule.cue == old.cue) { world.dropped.insert(old.cue.clone()); }
            }
            Ok(Absorb::Noted { acquired, dropped })
        }
    }
}

fn consider_counters(world: &mut World) -> Option<Change> {
    let counts: Vec<usize> = world.licensed.iter().map(|item| count_counters(&world.counters, &item.fact)).collect();
    let groups: BTreeSet<(String, usize, usize)> = world.licensed.iter().map(|item| (item.cue.clone(), item.width, item.index)).collect();
    let mut held = None;
    for (cue, width, index) in groups {
        if world.invalidated.contains(&(cue.clone(), width)) { continue; }
        let rows: Vec<usize> = world.licensed.iter().enumerate().filter(|(_, item)| item.cue == cue && item.width == width).map(|(i, _)| i).collect();
        let heavy: Vec<usize> = rows.iter().copied().filter(|&i| counts[i] >= 2).collect();
        let pending = rows.iter().any(|&i| counts[i] == 1);
        if heavy.len() >= 2 {
            let mut facts = Vec::new();
            for i in &rows {
                for sentence in &world.licensed[*i].sentences { world.restricted.insert(sentence.clone()); }
                if world.licensed[*i].live {
                    facts.push(world.licensed[*i].fact.clone());
                    world.licensed[*i].live = false;
                }
            }
            world.invalidated.insert((cue.clone(), width));
            refresh_rules(world);
            if !world.rules.iter().any(|rule| rule.cue == cue) { world.dropped.insert(cue.clone()); }
            return Some(Change::Invalidated { cue, width, index, facts });
        }
        if let Some(&row) = heavy.first() {
            if world.licensed[row].live {
                let facts = vec![world.licensed[row].fact.clone()];
                for sentence in &world.licensed[row].sentences { world.restricted.insert(sentence.clone()); }
                world.licensed[row].live = false;
                return Some(Change::Restricted { cue, width, index, facts });
            }
        }
        if pending { held = Some((cue, width, index)); }
    }
    held.map(|_| Change::Held)
}

fn classify(world: &World, proposal: &Proposal) -> RouteKind {
    let eligible = eligible_of(&world.arrived);
    if let Some(hit) = apply(world, proposal, &eligible) { return RouteKind::Pattern(hit); }
    if !pending_words(proposal, &world.arrived).is_empty() { return RouteKind::Gate; }
    let words = supported(proposal, &eligible);
    let cues = cues_of(proposal, &eligible);
    if words.len() >= 2 && cues.len() == 1 {
        let cue = &cues[0];
        let insufficient = world.dropped.contains(cue) || world.restricted.contains(&proposal.sentence) || world.rules.iter().any(|rule| rule.cue == *cue);
        return RouteKind::Neural { insufficient, sole: false };
    }
    if words.len() >= 2 { return RouteKind::Clarify; }
    if words.len() == 1 && cues.is_empty() && proposal.extension_entity == words[0] { return RouteKind::Structural(words[0].clone()); }
    if words.len() == 1 { return RouteKind::Neural { insufficient: false, sole: true }; }
    RouteKind::Gate
}

fn apply(world: &World, proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<Hit> {
    let words = supported(proposal, eligible);
    if words.len() < 2 { return None; }
    let cues = cues_of(proposal, eligible);
    if cues.len() != 1 { return None; }
    let cue = &cues[0];
    if world.invalidated.contains(&(cue.clone(), words.len())) { return None; }
    if world.restricted.contains(&proposal.sentence) { return None; }
    let rule = world.rules.iter().find(|rule| rule.cue == *cue && rule.width == words.len())?;
    let entity = words.get(rule.index)?.clone();
    Some(Hit { entity, cue: rule.cue.clone(), width: rule.width, index: rule.index })
}

fn license(world: &mut World, sentence: &str, cue: &str, width: usize, index: usize, fact: &Fact) {
    if let Some(found) = world.licensed.iter_mut().find(|item| item.fact == *fact && item.cue == cue && item.width == width) {
        if !found.sentences.iter().any(|item| item == sentence) { found.sentences.push(sentence.to_string()); }
        return;
    }
    world.licensed.push(Lic { cue: cue.into(), width, index, fact: fact.clone(), sentences: vec![sentence.into()], live: true });
}

fn refresh_rules(world: &mut World) {
    let eligible = eligible_of(&world.arrived);
    let blocked = world.invalidated.clone();
    let mut rules = rules_of(&world.notes, &world.known, &eligible);
    rules.retain(|rule| !blocked.contains(&(rule.cue.clone(), rule.width)));
    world.rules = rules;
}

fn refresh_and_diff(world: &mut World) -> (Vec<Rule>, Vec<Rule>) {
    let before = world.rules.clone();
    refresh_rules(world);
    let acquired = world.rules.iter().filter(|rule| !before.iter().any(|old| old.cue == rule.cue && old.width == rule.width)).cloned().collect();
    let dropped = before.iter().filter(|old| !world.rules.iter().any(|rule| rule.cue == old.cue && old.width == rule.width)).cloned().collect();
    (acquired, dropped)
}

fn count_counters(counters: &[Doc], fact: &Fact) -> usize {
    counters.iter().filter(|doc| doc.fact.relation == "is not" && doc.fact.entity == fact.entity && doc.fact.context == fact.context && doc.fact.outcome == fact.outcome).count()
}

fn withdraw_facts(session: &mut Session, kept: &mut Vec<Kept>, admitted: &mut Vec<Fact>, facts: &[Fact]) -> Result<usize> {
    let mut removed = BTreeSet::new();
    let mut rest = Vec::new();
    for item in kept.drain(..) {
        if facts.iter().any(|fact| fact == &item.fact) {
            let bytes = std::fs::read(&item.path)?;
            if !session.withdraw(&bytes, &item.capability) { bail!("a dependent witness did not withdraw") }
            removed.insert(item.fact.clone());
        } else {
            rest.push(item);
        }
    }
    *kept = rest;
    admitted.retain(|fact| !removed.contains(fact));
    Ok(removed.len())
}

fn kept_store(session: &mut Session, fact: &Fact, eligible: &BTreeMap<Fact, Vec<PathBuf>>, admitted: &mut Vec<Fact>, kept: &mut Vec<Kept>, track: bool) -> Result<()> {
    if admitted.contains(fact) { return Ok(()); }
    let stored = store(session, fact, eligible)?;
    if track {
        kept.extend(stored.into_iter().map(|(path, capability)| Kept { path, capability, fact: fact.clone() }));
    }
    admitted.push(fact.clone());
    Ok(())
}

fn eligible_of(arrived: &[Doc]) -> BTreeMap<Fact, Vec<PathBuf>> {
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

fn count_of(arrived: &[Doc], fact: &Fact) -> usize {
    arrived.iter().filter(|doc| doc.fact == *fact).count()
}

fn pending_words(proposal: &Proposal, arrived: &[Doc]) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| count_of(arrived, &fact_for(proposal, word)) == 1).collect()
}

fn rules_of(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<Rule> {
    let mut tally: BTreeMap<(String, usize), BTreeMap<usize, usize>> = BTreeMap::new();
    for proposal in proposals {
        let Some((cue, width, index)) = vote(notes, proposal, eligible) else { continue };
        *tally.entry((cue, width)).or_default().entry(index).or_insert(0) += 1;
    }
    let mut rules = Vec::new();
    for ((cue, width), indices) in tally {
        if indices.len() != 1 { continue; }
        let (index, votes) = indices.iter().next().unwrap();
        if *votes >= 2 { rules.push(Rule { cue, width, index: *index, votes: *votes }); }
    }
    rules.sort_by(|one, other| one.cue.cmp(&other.cue).then(one.width.cmp(&other.width)).then(one.index.cmp(&other.index)));
    rules
}

fn vote(notes: &[Note], proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Option<(String, usize, usize)> {
    let named = notes_for(notes, &proposal.sentence);
    if named.len() != 1 { return None; }
    let words = supported(proposal, eligible);
    if words.len() < 2 { return None; }
    let cues = cues_of(proposal, eligible);
    if cues.len() != 1 { return None; }
    let index = place_of(&named[0], &words)?;
    Some((cues[0].clone(), words.len(), index))
}

fn place_of(named: &str, words: &[String]) -> Option<usize> {
    let mut found = None;
    for (index, word) in words.iter().enumerate() {
        if word == named {
            if found.is_some() { return None; }
            found = Some(index);
        }
    }
    found
}

fn notes_for(notes: &[Note], sentence: &str) -> Vec<String> {
    let mut named = Vec::new();
    for note in notes {
        if note.sentence == sentence && !named.contains(&note.subject) { named.push(note.subject.clone()); }
    }
    named
}

fn supported(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).collect()
}

fn cues_of(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    let words = supported(proposal, eligible);
    candidates(proposal).into_iter().filter(|word| !words.iter().any(|supported| supported == word)).collect()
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

fn rule_line(rules: &[Rule]) -> String {
    if rules.is_empty() { return "none".into(); }
    rules.iter().map(one_rule).collect::<Vec<_>>().join(" ")
}

fn one_rule(rule: &Rule) -> String {
    format!("{}:{}:{}:{}", rule.cue, rule.width, rule.index, rule.votes)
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
        if row.entity == "none" {
            if !decision.admitted.is_empty() { wrong += 1; }
        } else if row.kind == "pattern" || row.kind == "structural" {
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
            if row.entity != "none" && decision.extension == row.entity { extension_matched += 1; }
            if decision.proposal.is_empty() { abstained += 1; }
            else if row.entity != "none" && decision.proposal == row.entity { matched += 1; }
            else { missed += 1; }
        }
        println!("after score route {} proposal {} extension {} gold {} {}.", decision.route, shown(&decision.proposal), shown(&decision.extension), row.kind, row.entity);
    }
    Ok((wrong, neural, matched, abstained, missed, extension_matched, pattern_matched, disagreed))
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn bare(sentence: &str) -> Proposal {
    let (context, relation, outcome) = anchors(sentence);
    Proposal { sentence: normalize(sentence), extension_entity: extended_entity(sentence), context, relation, outcome }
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
        ("elm upon ash is damp at wick", "ash"),
        ("is damp at wick elm upon ash", "ash"),
        ("ash upon elm is damp at wick", "elm"),
        ("cow upon pit is firm at dock", "pit"),
        ("cow upon pit hen is firm at dock", "hen"),
        ("gem along pip jot is dark at rim", "jot"),
        ("nib along rue bee is mild at tar", "bee"),
        ("yew along kit ant is bare at fen", "ant"),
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

impl World {
    fn blank() -> Self {
        Self { arrived: Vec::new(), counters: Vec::new(), notes: Vec::new(), known: Vec::new(), rules: Vec::new(), licensed: Vec::new(), invalidated: BTreeSet::new(), restricted: BTreeSet::new(), dropped: BTreeSet::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn an_index_is_acquired_a_copy_does_not_vote_and_a_document_can_retire_the_rule() {
        let root = std::env::temp_dir().join(format!("maslow_v0189_space_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("space"), &root.join("space")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        let entities: Vec<&str> = admitted.lines().filter_map(|line| line.split('\t').next()).collect();
        for noun in ["ann", "fig", "pip", "rue", "kit", "solo"] {
            assert!(entities.contains(&noun), "{noun} was not admitted");
        }
        for noun in ["elm", "ash", "cow", "peg", "yam", "yew", "ant", "hen", "brass"] {
            assert!(!entities.contains(&noun), "{noun} was admitted");
        }
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let session = crate::foundation::Session::load(&root.join("maslow_v0189.json")).unwrap();
        assert_eq!(session.standing("elm", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("ash", "wick", "is", "damp"), Some("retracted"));
        assert_eq!(session.standing("cow", "dock", "is", "firm"), Some("retracted"));
        assert_eq!(session.standing("kit", "fen", "is", "bare"), Some("consistent"));
        assert_eq!(session.standing("pip", "rim", "is", "dark"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
