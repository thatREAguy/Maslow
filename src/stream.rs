//! v0.10.86. One unlabeled stream. A closed set of subject rules is scored
//! against the same corrections. The set is not grown. No parameter is added.
//! The evidence gate stays at two documents.

use crate::acquire::find_checkpoint;
use crate::compiler::{Assign, LocalModel};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0186.json";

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
    sentence: String,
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
}

struct Decision {
    route: String,
    entity: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0186_stream");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("stream"), &root.join("stream"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== STREAM v0.10.86 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The gate stays at two documents. The stream has no kind label. A cue is not a stored rule.");
    let read = spawn(&exe, &root, "stream-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the stream read held.") { bail!("stream read did not hold") }
    let reload = spawn(&exe, &root, "stream-reload")?;
    println!("{reload}");
    if !reload.contains("before withdrawal rules by:right:2 or:left:2")
        || !reload.contains("after withdrawal rules by:right:2")
        || !reload.contains("or cue false")
        || !reload.contains("PASS: the stream reload held.")
    {
        bail!("stream reload did not hold")
    }
    println!("PASS: the stream protocol held. A selected cue is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    lock_extension()?;
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let stream = load_lines(&dir.join("stream").join("input.txt"))?;
    if stream.iter().any(|line| line.contains('\t') || line.contains("leftmost") || line.contains("rightmost")) {
        bail!("the stream was labeled")
    }
    let documents = load_documents(dir)?;
    let notes = load_notes(&dir.join("stream").join("clarify"))?;
    let proposals = stream.iter().map(|sentence| bare(sentence)).collect::<Vec<_>>();
    let (eligible, one_witness, contradicted, unrelated, same_anchor) = index_documents(&documents, &proposals);
    if one_witness != 1 || contradicted != 1 || unrelated != 1 { bail!("the evidence split moved") }
    let rules = rules_of(&notes, &proposals, &eligible);
    if rule_line(&rules) != "by:right:2 or:left:2" { bail!("the corrections did not separate the cues: {}", rule_line(&rules)) }
    let refused = refused_line(&notes, &proposals, &eligible);
    if !refused.contains("near:left:1") { bail!("a single cue vote became a rule") }
    let blocked = rules_of(&contradict_one(&notes, &proposals, &eligible)?, &proposals, &eligible);
    if rule_line(&blocked) != "by:right:2" { bail!("a contradictory naming did not drop its cue") }
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let mut session = Session::blank();
    let mut admitted = Vec::new();
    let mut kept = Vec::new();
    let mut decisions = Vec::new();
    let mut pattern_answers = Vec::new();
    let mark = model.forwards();
    for proposal in &proposals {
        let seen = model.forwards();
        let decision = decide(&mut session, proposal, &notes, &rules, &eligible, &mut admitted, &mut kept, Some(&model))?;
        if decision.route != "neural" && model.forwards() != seen { bail!("a structural route opened the reader") }
        if decision.route == "neural" && model.forwards() == seen { bail!("the uncovered sentence did not open the reader") }
        if decision.route == "pattern" { pattern_answers.push(decision.entity.clone()); }
        println!("stream `{}` route {} entity {}.", proposal.sentence, decision.route, shown(&decision.entity));
        decisions.push(decision);
    }
    let neural_forwards = model.forwards() - mark;
    if pattern_answers != ["fig".to_string(), "oak".to_string()] { bail!("the stream did not license fig and oak") }
    let peg_docs = documents.iter().filter(|doc| doc.fact.entity == "peg").count();
    let ann_docs = documents.iter().filter(|doc| doc.fact.entity == "ann").count();
    let yam_docs = documents.iter().filter(|doc| doc.fact.entity == "yam").count();
    let fig_docs = documents.iter().filter(|doc| doc.fact.entity == "fig").count();
    let ivy_docs = documents.iter().filter(|doc| doc.fact.entity == "ivy").count();
    let oak_docs = documents.iter().filter(|doc| doc.fact.entity == "oak" && doc.fact.context == "glen").count();
    if peg_docs <= ann_docs || yam_docs <= fig_docs || ivy_docs <= oak_docs { bail!("the larger counts were not planted") }
    session.save(&dir.join(MEMORY))?;
    write_facts(dir, "admitted.txt", &admitted)?;
    write_kept(dir, &kept)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let admitted_text = std::fs::read_to_string(dir.join("admitted.txt"))?;
    for noun in ["peg", "yam", "ivy", "ash", "cow", "bee", "lo", "mid", "zeta", "ion", "gem", "pip", "ant", "brass", "slate", "tile", "jot", "rim", "gab"] {
        if admitted_text.lines().any(|line| line.split('\t').next() == Some(noun)) { bail!("a refused noun was stored") }
    }
    let gold = load_gold(&dir.join("stream").join("score.txt"))?;
    let wrong = wrong_after(&admitted, &proposals, &decisions, &gold)?;
    if wrong != 0 { bail!("an incorrect noun was admitted") }
    println!("rules {}. refused {refused}. correction drops the or cue true. by kept true.", rule_line(&rules));
    println!("peg documents {peg_docs}. ann documents {ann_docs}. selected ann.");
    println!("yam documents {yam_docs}. fig documents {fig_docs}. selected fig. extension would select yam.");
    println!("ivy documents {ivy_docs}. oak documents {oak_docs}. selected oak. extension agrees.");
    println!("one-witness refused {one_witness}. contradicted refused {contradicted}. unrelated groups {unrelated} matched 0. same anchor groups {same_anchor}.");
    println!("pattern answers {}. neural forwards {neural_forwards}. evidenced but wrong {wrong}. score read after admission true.", pattern_answers.len());
    println!("parameters added 0. the gate remained two documents true. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the stream read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let stream = load_lines(&dir.join("stream").join("input.txt"))?;
    let documents = load_documents(dir)?;
    let proposals = stream.iter().map(|sentence| bare(sentence)).collect::<Vec<_>>();
    let (eligible, _, _, _, _) = index_documents(&documents, &proposals);
    let notes = load_notes(&dir.join("stream").join("clarify"))?;
    let rules = rules_of(&notes, &proposals, &eligible);
    if rule_line(&rules) != "by:right:2 or:left:2" { bail!("the cues did not survive the restart") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let admitted = load_facts(dir, "admitted.txt")?;
    for fact in &admitted {
        if !reconstructed(&mut session, fact) { bail!("an admitted fact was not reconstructed") }
    }
    let licensed = licensed_entities(&stream, &notes, &rules, &eligible);
    if licensed != ["fig".to_string(), "oak".to_string()] { bail!("restart did not license the same nouns") }
    println!("before withdrawal rules {}. pattern answers {}. forwards 0.", rule_line(&rules), licensed.len());
    for path in clarify_paths(dir)? {
        let text = std::fs::read_to_string(&path)?;
        let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let sentence = lines.next().unwrap_or("");
        let Some(proposal) = proposals.iter().find(|proposal| proposal.sentence == sentence) else { continue };
        if cues_of(proposal, &eligible) == ["or"] && notes_for(&notes, sentence).len() == 1 {
            std::fs::remove_file(&path)?;
        }
    }
    let notes = load_notes(&dir.join("stream").join("clarify"))?;
    let rules = rules_of(&notes, &proposals, &eligible);
    if rule_line(&rules) != "by:right:2" { bail!("withdrawal left the or cue standing") }
    for item in load_kept(dir)? {
        let fact = fact_at(&documents, &item);
        let Some(proposal) = proposals.iter().find(|proposal| same_anchor(proposal, &fact) && candidates(proposal).iter().any(|word| word == &fact.entity)) else {
            bail!("a pattern witness did not match the stream")
        };
        if apply(&rules, proposal, &eligible).as_deref() == Some(fact.entity.as_str()) { continue; }
        let bytes = std::fs::read(&item.path)?;
        if !session.withdraw(&bytes, &item.capability) { bail!("a pattern witness did not withdraw") }
    }
    session.save(&dir.join(MEMORY))?;
    let licensed = licensed_entities(&stream, &notes, &rules, &eligible);
    if licensed != ["oak".to_string()] { bail!("the right cue did not remain") }
    if reconstructed(&mut session, &fact_for(&bare("fig or yam is pale at lip"), "fig")) { bail!("a withdrawn cue still answered") }
    if !reconstructed(&mut session, &fact_for(&bare("ivy by oak is cool at glen"), "oak")) { bail!("the remaining cue did not answer") }
    println!("after withdrawal rules {}. or cue false. left pattern missing. right pattern kept. forwards 0. parameters {LEADING_PARAMETERS}.", rule_line(&rules));
    println!("PASS: the stream reload held.");
    Ok(())
}

fn decide(
    session: &mut Session,
    proposal: &Proposal,
    notes: &[Note],
    rules: &[Rule],
    eligible: &BTreeMap<Fact, Vec<PathBuf>>,
    admitted: &mut Vec<Fact>,
    kept: &mut Vec<Kept>,
    model: Option<&LocalModel>,
) -> Result<Decision> {
    let named = notes_for(notes, &proposal.sentence);
    let words = supported(proposal, eligible);
    if named.len() > 1 {
        return Ok(Decision { route: "clarify".into(), entity: String::new() });
    }
    if named.len() == 1 {
        let fact = fact_for(proposal, &named[0]);
        if !words.iter().any(|word| word == &named[0]) || !eligible.contains_key(&fact) {
            bail!("a naming was not a supported noun")
        }
        kept_store(session, &fact, eligible, admitted, kept, false)?;
        return Ok(Decision { route: "source".into(), entity: named[0].clone() });
    }
    if let Some(entity) = apply(rules, proposal, eligible) {
        let fact = fact_for(proposal, &entity);
        kept_store(session, &fact, eligible, admitted, kept, true)?;
        return Ok(Decision { route: "pattern".into(), entity });
    }
    if words.len() >= 2 {
        return Ok(Decision { route: "clarify".into(), entity: String::new() });
    }
    if words.len() == 1 && proposal.extension_entity == words[0] {
        let fact = fact_for(proposal, &words[0]);
        kept_store(session, &fact, eligible, admitted, kept, false)?;
        return Ok(Decision { route: "structural".into(), entity: words[0].clone() });
    }
    if words.len() == 1 {
        let model = model.ok_or_else(|| anyhow::anyhow!("the neural route had no reader"))?;
        let read = model.point_assign(&proposal.sentence, true, Assign::Greedy)?;
        if read.entity == words[0] {
            let fact = fact_for(proposal, &words[0]);
            kept_store(session, &fact, eligible, admitted, kept, false)?;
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
    pattern: bool,
) -> Result<()> {
    if admitted.contains(fact) { return Ok(()); }
    let stored = store(session, fact, eligible)?;
    if pattern { kept.extend(stored); }
    admitted.push(fact.clone());
    Ok(())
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

fn refused_line(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> String {
    let mut tally: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for proposal in proposals {
        let Some((cue, side)) = vote(notes, proposal, eligible) else { continue };
        let entry = tally.entry(cue).or_insert((0, 0));
        if side == "left" { entry.0 += 1; } else { entry.1 += 1; }
    }
    let mut parts = Vec::new();
    for (cue, (left, right)) in tally {
        if left >= 2 && right == 0 || right >= 2 && left == 0 { continue; }
        if left > 0 { parts.push(format!("{cue}:left:{left}")); }
        if right > 0 { parts.push(format!("{cue}:right:{right}")); }
    }
    if parts.is_empty() { "none".into() } else { parts.join(" ") }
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

fn contradict_one(notes: &[Note], proposals: &[Proposal], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Result<Vec<Note>> {
    let proposal = proposals.iter().find(|proposal| vote(notes, proposal, eligible).as_ref().map(|(cue, _)| cue.as_str()) == Some("or")).ok_or_else(|| anyhow::anyhow!("no or cue vote was available"))?;
    let words = supported(proposal, eligible);
    let extra = words.into_iter().find(|word| !notes.iter().any(|note| note.sentence == proposal.sentence && note.subject == *word)).ok_or_else(|| anyhow::anyhow!("the or cue had no second noun"))?;
    let mut copy = notes.to_vec();
    copy.push(Note { sentence: proposal.sentence.clone(), subject: extra });
    Ok(copy)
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

fn licensed_entities(stream: &[String], notes: &[Note], rules: &[Rule], eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    let mut found = Vec::new();
    for sentence in stream {
        if notes_for(notes, sentence).len() != 0 { continue; }
        if let Some(entity) = apply(rules, &bare(sentence), eligible) { found.push(entity); }
    }
    found
}

fn rule_line(rules: &[Rule]) -> String {
    if rules.is_empty() { return "none".into(); }
    rules.iter().map(|rule| format!("{}:{}:{}", rule.cue, rule.side, rule.votes)).collect::<Vec<_>>().join(" ")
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
    Proposal { sentence: sentence.to_string(), extension_entity: extended_entity(sentence), context, relation, outcome }
}

fn supported(proposal: &Proposal, eligible: &BTreeMap<Fact, Vec<PathBuf>>) -> Vec<String> {
    candidates(proposal).into_iter().filter(|word| eligible.contains_key(&fact_for(proposal, word))).collect()
}

fn same_anchor(proposal: &Proposal, fact: &Fact) -> bool {
    proposal.context == fact.context && proposal.relation == fact.relation && proposal.outcome == fact.outcome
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
        let same = proposals.iter().any(|proposal| same_anchor(proposal, fact));
        if !same { unrelated += 1; }
        eligible.insert(fact.clone(), files.clone());
    }
    (eligible, one_witness, contradicted, unrelated, shared)
}

fn wrong_after(admitted: &[Fact], proposals: &[Proposal], decisions: &[Decision], gold: &[Gold]) -> Result<usize> {
    let mut wrong = 0usize;
    for (proposal, decision) in proposals.iter().zip(decisions.iter()) {
        let Some(row) = gold.iter().find(|row| row.sentence == proposal.sentence) else { bail!("a stream sentence was not in the score") };
        let admitted_here: Vec<&Fact> = admitted.iter().filter(|fact| same_anchor(proposal, fact) && candidates(proposal).iter().any(|word| word == &fact.entity)).collect();
        if row.kind == "clarify" || row.kind == "gate" {
            if !admitted_here.is_empty() { wrong += 1; }
        } else if row.kind == "neural" {
            if admitted_here.iter().any(|fact| fact.entity != row.entity) { wrong += 1; }
        } else if admitted_here.len() != 1 || admitted_here[0].entity != row.entity {
            wrong += 1;
        }
        println!("after score `{}` route {} gold {}.", proposal.sentence, decision.route, row.entity);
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
        ("ann is warm at bay ox by", ""),
        ("kit by yew is bare at fen", "yew"),
        ("kit is bare at fen ax go", ""),
        ("fig or yam is pale at lip", "yam"),
        ("ivy by oak is cool at glen", "oak"),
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
        collect_documents(&dir.join("stream").join(folder), &mut documents)?;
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

fn load_notes(dir: &Path) -> Result<Vec<Note>> {
    let mut notes = Vec::new();
    let mut names = clarify_paths_in(dir)?;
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
    std::fs::write(dir.join("stream-caps.txt"), lines.join("\n"))?;
    Ok(())
}

fn load_kept(dir: &Path) -> Result<Vec<Kept>> {
    let mut kept = Vec::new();
    let text = std::fs::read_to_string(dir.join("stream-caps.txt"))?;
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let Some((path, capability)) = line.split_once('\t') else { bail!("a pattern witness was not path and capability") };
        if path.is_empty() || capability.is_empty() { bail!("a pattern witness was empty") }
        kept.push(Kept { path: PathBuf::from(path), capability: capability.to_string() });
    }
    if kept.is_empty() { bail!("no pattern witness was saved") }
    Ok(kept)
}

fn clarify_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    clarify_paths_in(&dir.join("stream").join("clarify"))
}

fn clarify_paths_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?.map(|entry| entry.map(|found| found.path())).collect::<Result<_, _>>()?;
    names.retain(|path| path.is_file());
    names.sort();
    Ok(names)
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_string).collect())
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
    fn a_cue_is_chosen_from_one_stream_and_withdrawal_drops_only_that_cue() {
        let root = std::env::temp_dir().join(format!("maslow_v0186_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("stream"), &root.join("stream")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let admitted = std::fs::read_to_string(root.join("admitted.txt")).unwrap();
        let entities: Vec<&str> = admitted.lines().filter_map(|line| line.split('\t').next()).collect();
        for noun in ["fig", "oak", "ann", "elm", "kit", "nib", "pit", "solo"] {
            assert!(entities.contains(&noun), "{noun} was not admitted");
        }
        for noun in ["peg", "yam", "ivy", "bee", "ant", "gem", "pip", "brass", "jot"] {
            assert!(!entities.contains(&noun), "{noun} was admitted");
        }
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let session = crate::foundation::Session::load(&root.join("maslow_v0186.json")).unwrap();
        assert_eq!(session.standing("fig", "lip", "is", "pale"), Some("retracted"));
        assert_eq!(session.standing("oak", "glen", "is", "cool"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("solo", "pier", "is", "calm"), Some("consistent"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
