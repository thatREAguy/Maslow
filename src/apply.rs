//! v0.10.36 shared applicator.
//! Two supplied rules use one binder. The binder does not name the materials.
//! A conclusion is not stored. The reader is not opened.

use crate::foundation::{canonical_document, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const RULES: &str = "maslow_v0136_rules.json";
const BEFORE: &str = "maslow_v0136_before.json";
const AFTER: &str = "maslow_v0136_after.json";

#[derive(Clone, Serialize, Deserialize)]
struct Bundle {
    patterns: Vec<Pattern>,
    rules: Vec<Rule>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Pattern {
    form: Vec<String>,
    relation: String,
    entity: String,
    outcome: String,
}

#[derive(Clone, Serialize, Deserialize)]
struct Rule {
    name: String,
    supplied: bool,
    when: Vec<Clause>,
    permit: usize,
    block: Clause,
    subject: String,
    emit: String,
    then_emit: String,
}

#[derive(Clone, Serialize, Deserialize)]
struct Clause {
    relation: String,
    entity: Pat,
    outcome: Pat,
}

#[derive(Clone, Serialize, Deserialize)]
enum Pat {
    Lit(String),
    Var(String),
    Pair(String, String),
}

#[derive(Clone)]
struct Fact {
    entity: String,
    relation: String,
    outcome: String,
    live: usize,
}

#[derive(Clone, Debug)]
struct Outcome {
    rule: String,
    paths: Vec<String>,
    then: Vec<String>,
    refused: Vec<String>,
    undetermined: Vec<String>,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0136_apply");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== APPLY v0.10.36 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "apply-read")?;
    println!("{read}");
    if !read.contains("PASS: the apply read held.") {
        bail!("apply read did not hold");
    }
    let reload = spawn(&exe, &root, "apply-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the apply reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("apply reload did not hold");
    }
    println!("PASS: the apply protocol held. A shared binder is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let bundle = supplied_bundle();
    save_bundle(&dir.join(RULES), &bundle)?;
    let mut session = Session::blank();
    if session.note_external(b"copper conducts electricity").is_some() || session.note_external(b"iron holds heat").is_some() || session.record_count() != 0 {
        bail!("the grammar acquired a bound sentence");
    }
    let copper = drive(&mut session, &bundle.patterns)?;
    let full = evaluate(&session, &bundle.rules)?;
    if !same(&full, "conductivity", &[PATH_A], &[CIRCUIT_A], &["object-d"], &["object-e"]) || !same(&full, "heat", &[PATH_F], &[THEN_F], &["object-g"], &[]) || cross_fire(&full) || stored(&session, &full) {
        bail!("the shared binder did not keep the two rules apart: {}", show(&full));
    }
    session.save(&dir.join(BEFORE))?;
    if !session.withdraw(COPPER_2, &copper) {
        bail!("the copper witness was not withdrawn");
    }
    let standing = session.standing("copper", "", "conducts", "electricity").unwrap_or("absent");
    let after = evaluate(&session, &bundle.rules)?;
    if session.live_witnesses("copper", "", "conducts", "electricity") != 1 || !same(&after, "conductivity", &[], &[], &["object-d"], &["object-a", "object-e"]) || !same(&after, "heat", &[PATH_F], &[THEN_F], &["object-g"], &[]) || stored(&session, &after) {
        bail!("copper withdrawal crossed into the other rule: {}", show(&after));
    }
    let records = session.record_count();
    session.save(&dir.join(AFTER))?;
    println!("rules supplied true. induced false. applicator shared true.");
    println!("parser acquired conducts false. duplicate document false. copied withdrawal false.");
    println!("properties alone derived false.");
    println!("conductive path object-a true. thermal path object-f true. cross fire false.");
    println!("rubber refused true. mica undetermined true. cork refused true. stored false.");
    println!("copper witness withdrawn. foundation standing {standing}. live 1. conductive path false. thermal path kept true.");
    println!("records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the apply read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let bundle = load_bundle(&dir.join(RULES))?;
    let text = std::fs::read_to_string(dir.join(RULES))?;
    if bundle.rules.len() != 2 || bundle.rules.iter().any(|rule| !rule.supplied) || text.contains("copper") || text.contains("iron") || text.contains("rubber") {
        bail!("reload used a rule that names a material or is not supplied");
    }
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    let full = evaluate(&before, &bundle.rules)?;
    let dropped = evaluate(&after, &bundle.rules)?;
    if !same(&full, "conductivity", &[PATH_A], &[CIRCUIT_A], &["object-d"], &["object-e"]) || !same(&full, "heat", &[PATH_F], &[THEN_F], &["object-g"], &[]) || stored(&before, &full) {
        bail!("reload did not apply the stored rules");
    }
    if !same(&dropped, "conductivity", &[], &[], &["object-d"], &["object-a", "object-e"]) || !same(&dropped, "heat", &[PATH_F], &[THEN_F], &["object-g"], &[]) || stored(&after, &dropped) {
        bail!("reload kept the conductive path or dropped the thermal path");
    }
    println!("=== APPLY RELOAD v0.10.36 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("rules loaded from the file true. material names in the rule file false.");
    println!("before withdrawal conductive true thermal true. after one copper witness conductive false thermal true. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the apply reload held.");
    Ok(())
}

const PATH_A: &str = "object-a provides a conductive path between terminal-a1 and terminal-a2";
const CIRCUIT_A: &str = "the circuit between terminal-a1 and terminal-a2 is closed";
const PATH_F: &str = "object-f provides a thermal path to plate";
const THEN_F: &str = "plate is warmed";
const COPPER_2: &[u8] = b"copper conducts electricity\nwitness";

fn drive(session: &mut Session, patterns: &[Pattern]) -> Result<String> {
    let copper = note(session, patterns, b"copper conducts electricity")?;
    let copper_2 = note(session, patterns, COPPER_2)?;
    let _ = note(session, patterns, b"iron holds heat")?;
    let _ = note(session, patterns, b"iron holds heat\nwitness")?;
    if !evaluate(session, &supplied_bundle().rules)?.iter().all(|item| item.paths.is_empty()) || session.record_count() != 2 {
        bail!("properties alone formed a conclusion");
    }
    if noted(session, patterns, b"copper conducts electricity").is_some() || noted(session, patterns, b"copper   conducts   electricity").is_some() || session.live_witnesses("copper", "", "conducts", "electricity") != 2 {
        bail!("a repeated document counted as a new witness");
    }
    if session.withdraw(COPPER_2, "copied-document") {
        bail!("a copied capability withdrew the claim");
    }
    for bytes in [
        &b"object-a is made of copper"[..],
        b"object-a is made of copper\nwitness",
        b"object-a connects terminal-a1 and terminal-a2",
        b"object-a connects terminal-a1 and terminal-a2\nwitness",
        b"rubber does not conduct electricity",
        b"rubber does not conduct electricity\nwitness",
        b"object-d is made of rubber",
        b"object-d is made of rubber\nwitness",
        b"object-d connects terminal-d1 and terminal-d2",
        b"object-d connects terminal-d1 and terminal-d2\nwitness",
        b"mica conducts electricity",
        b"object-e is made of mica",
        b"object-e is made of mica\nwitness",
        b"object-e connects terminal-e1 and terminal-e2",
        b"object-e connects terminal-e1 and terminal-e2\nwitness",
        b"object-f is made of iron",
        b"object-f is made of iron\nwitness",
        b"object-f touches plate",
        b"object-f touches plate\nwitness",
        b"cork sheds heat",
        b"cork sheds heat\nwitness",
        b"object-g is made of cork",
        b"object-g is made of cork\nwitness",
        b"object-g touches board",
        b"object-g touches board\nwitness",
    ] {
        let _ = note(session, patterns, bytes)?;
    }
    if session.live_witnesses("mica", "", "conducts", "electricity") != 1 || session.record_count() != 15 {
        bail!("the ledger did not keep fifteen claims");
    }
    let _ = copper;
    Ok(copper_2)
}

fn evaluate(session: &Session, rules: &[Rule]) -> Result<Vec<Outcome>> {
    if rules.iter().any(|rule| !rule.supplied) {
        bail!("a rule was marked as induced");
    }
    let facts = facts_of(session);
    Ok(rules.iter().map(|rule| evaluate_rule(&facts, session, rule, &[])).collect())
}

fn evaluate_rule(facts: &[Fact], session: &Session, rule: &Rule, extras: &[Fact]) -> Outcome {
    let mut paths = Vec::new();
    let mut then = Vec::new();
    let mut refused = Vec::new();
    let mut undetermined = Vec::new();
    let partial: Vec<&Clause> = rule.when.iter().enumerate().filter(|(index, _)| *index != rule.permit).map(|(_, clause)| clause).collect();
    for binding in satisfy(facts, &partial) {
        let Some(subject) = binding.get(&rule.subject).cloned() else { continue };
        let permit = rule.when.get(rule.permit);
        let permit_live = permit.and_then(|clause| live_of(session, extras, clause, &binding)).unwrap_or(0);
        let block_live = live_of(session, extras, &rule.block, &binding).unwrap_or(0);
        if permit_live >= 2 && block_live < 2 {
            let path = fill(&rule.emit, &binding);
            let next = fill(&rule.then_emit, &binding);
            if !path.contains('{') && !next.contains('{') {
                paths.push(path);
                then.push(next);
            }
        } else if block_live >= 2 && permit_live < 2 {
            refused.push(subject);
        } else {
            undetermined.push(subject);
        }
    }
    paths.sort();
    paths.dedup();
    then.sort();
    then.dedup();
    refused.sort();
    refused.dedup();
    undetermined.sort();
    undetermined.dedup();
    Outcome { rule: rule.name.clone(), paths, then, refused, undetermined }
}

fn satisfy(facts: &[Fact], clauses: &[&Clause]) -> Vec<BTreeMap<String, String>> {
    let mut bindings = vec![BTreeMap::new()];
    for clause in clauses {
        let mut next = Vec::new();
        for binding in &bindings {
            for fact in facts.iter().filter(|fact| fact.relation == clause.relation && fact.live >= 2) {
                if let Some(bound) = unify_clause(binding, clause, fact) {
                    next.push(bound);
                }
            }
        }
        bindings = next;
    }
    bindings.sort_by(|one, other| one.iter().cmp(other.iter()));
    bindings.dedup();
    bindings
}

fn unify_clause(binding: &BTreeMap<String, String>, clause: &Clause, fact: &Fact) -> Option<BTreeMap<String, String>> {
    let bound = unify(binding, &clause.entity, &fact.entity)?;
    unify(&bound, &clause.outcome, &fact.outcome)
}

fn unify(binding: &BTreeMap<String, String>, pat: &Pat, value: &str) -> Option<BTreeMap<String, String>> {
    let mut next = binding.clone();
    match pat {
        Pat::Lit(lit) if lit == value => Some(next),
        Pat::Lit(_) => None,
        Pat::Var(name) => match next.get(name) {
            Some(found) if found == value => Some(next),
            Some(_) => None,
            None => {
                next.insert(name.clone(), value.to_string());
                Some(next)
            }
        },
        Pat::Pair(left, right) => {
            let (first, second) = value.split_once('/')?;
            if first.is_empty() || second.is_empty() || first == second {
                return None;
            }
            let next = unify(&next, &Pat::Var(left.clone()), first)?;
            unify(&next, &Pat::Var(right.clone()), second)
        }
    }
}

fn live_of(session: &Session, extras: &[Fact], clause: &Clause, binding: &BTreeMap<String, String>) -> Option<usize> {
    let entity = concrete(&clause.entity, binding)?;
    let outcome = concrete(&clause.outcome, binding)?;
    let stored = session.live_witnesses(&entity, "", &clause.relation, &outcome);
    if stored > 0 {
        return Some(stored);
    }
    Some(extras.iter().find(|fact| fact.entity == entity && fact.relation == clause.relation && fact.outcome == outcome).map(|fact| fact.live).unwrap_or(0))
}

fn concrete(pat: &Pat, binding: &BTreeMap<String, String>) -> Option<String> {
    match pat {
        Pat::Lit(lit) => Some(lit.clone()),
        Pat::Var(name) => binding.get(name).cloned(),
        Pat::Pair(left, right) => Some(format!("{}/{}", binding.get(left)?, binding.get(right)?)),
    }
}

fn fill(template: &str, binding: &BTreeMap<String, String>) -> String {
    let mut text = template.to_string();
    for (key, value) in binding {
        text = text.replace(&format!("{{{key}}}"), value);
    }
    text
}

fn facts_of(session: &Session) -> Vec<Fact> {
    session
        .facts()
        .into_iter()
        .map(|fact| Fact { live: session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3), entity: fact.0, relation: fact.2, outcome: fact.3 })
        .collect()
}

fn same(found: &[Outcome], rule: &str, paths: &[&str], then: &[&str], refused: &[&str], undetermined: &[&str]) -> bool {
    let Some(item) = found.iter().find(|item| item.rule == rule) else { return false };
    item.paths == paths.iter().map(|line| (*line).to_string()).collect::<Vec<_>>()
        && item.then == then.iter().map(|line| (*line).to_string()).collect::<Vec<_>>()
        && item.refused == refused.iter().map(|line| (*line).to_string()).collect::<Vec<_>>()
        && item.undetermined == undetermined.iter().map(|line| (*line).to_string()).collect::<Vec<_>>()
}

fn cross_fire(found: &[Outcome]) -> bool {
    found.iter().any(|item| {
        (item.rule == "conductivity" && item.paths.iter().any(|line| line.contains("object-f") || line.contains("thermal")))
            || (item.rule == "heat" && item.paths.iter().any(|line| line.contains("object-a") || line.contains("conductive")))
    })
}

fn stored(session: &Session, found: &[Outcome]) -> bool {
    let lines: Vec<&str> = found.iter().flat_map(|item| item.paths.iter().chain(item.then.iter())).map(String::as_str).collect();
    session.facts().iter().any(|fact| {
        let rendered = format!("{} {} {}", fact.0, fact.2, fact.3);
        lines.iter().any(|line| *line == rendered) || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| lines.contains(&item.as_str()))
    })
}

fn show(found: &[Outcome]) -> String {
    found.iter().map(|item| format!("{} paths {:?} refused {:?} open {:?}", item.rule, item.paths, item.refused, item.undetermined)).collect::<Vec<_>>().join("; ")
}

fn note(session: &mut Session, patterns: &[Pattern], bytes: &[u8]) -> Result<String> {
    noted(session, patterns, bytes).ok_or_else(|| anyhow::anyhow!("document was not new evidence: {}", String::from_utf8_lossy(bytes)))
}

fn noted(session: &mut Session, patterns: &[Pattern], bytes: &[u8]) -> Option<String> {
    session.note_bound(bytes, &claims_from(bytes, patterns))
}

fn claims_from(bytes: &[u8], patterns: &[Pattern]) -> Vec<BoundClaim> {
    let Some(text) = canonical_document(bytes) else { return Vec::new() };
    text.lines().filter_map(|line| claim_line(line, patterns)).collect()
}

fn claim_line(line: &str, patterns: &[Pattern]) -> Option<BoundClaim> {
    let words: Vec<&str> = line.split_whitespace().collect();
    for pattern in patterns {
        if pattern.form.len() != words.len() {
            continue;
        }
        let mut bound = BTreeMap::new();
        let mut matched = true;
        for (slot, word) in pattern.form.iter().zip(words.iter()) {
            if let Some(name) = slot.strip_prefix('?') {
                if !token(word) || bound.get(name).is_some_and(|found| found != word) {
                    matched = false;
                    break;
                }
                bound.insert(name.to_string(), (*word).to_string());
            } else if slot != word {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }
        let entity = fill(&pattern.entity, &bound);
        let outcome = fill(&pattern.outcome, &bound);
        if entity.contains('{') || outcome.contains('{') || entity.is_empty() || outcome.is_empty() {
            continue;
        }
        return Some(BoundClaim { entity, context: String::new(), relation: pattern.relation.clone(), outcome });
    }
    None
}

fn token(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|character| character.is_ascii_lowercase() || character.is_ascii_digit() || character == '-')
}

fn supplied_bundle() -> Bundle {
    Bundle {
        patterns: vec![
            pattern(&["?object", "is", "made", "of", "?material"], "made-of", "{object}", "{material}"),
            pattern(&["?material", "conducts", "electricity"], "conducts", "{material}", "electricity"),
            pattern(&["?material", "does", "not", "conduct", "electricity"], "does-not-conduct", "{material}", "electricity"),
            pattern(&["?object", "connects", "?left", "and", "?right"], "connects", "{object}", "{left}/{right}"),
            pattern(&["?material", "holds", "heat"], "holds-heat", "{material}", "heat"),
            pattern(&["?material", "sheds", "heat"], "sheds-heat", "{material}", "heat"),
            pattern(&["?object", "touches", "?surface"], "touches", "{object}", "{surface}"),
        ],
        rules: vec![
            Rule {
                name: "conductivity".into(),
                supplied: true,
                when: vec![
                    clause("made-of", Pat::Var("object".into()), Pat::Var("material".into())),
                    clause("conducts", Pat::Var("material".into()), Pat::Lit("electricity".into())),
                    clause("connects", Pat::Var("object".into()), Pat::Pair("left".into(), "right".into())),
                ],
                permit: 1,
                block: clause("does-not-conduct", Pat::Var("material".into()), Pat::Lit("electricity".into())),
                subject: "object".into(),
                emit: "{object} provides a conductive path between {left} and {right}".into(),
                then_emit: "the circuit between {left} and {right} is closed".into(),
            },
            Rule {
                name: "heat".into(),
                supplied: true,
                when: vec![
                    clause("made-of", Pat::Var("object".into()), Pat::Var("material".into())),
                    clause("holds-heat", Pat::Var("material".into()), Pat::Lit("heat".into())),
                    clause("touches", Pat::Var("object".into()), Pat::Var("surface".into())),
                ],
                permit: 1,
                block: clause("sheds-heat", Pat::Var("material".into()), Pat::Lit("heat".into())),
                subject: "object".into(),
                emit: "{object} provides a thermal path to {surface}".into(),
                then_emit: "{surface} is warmed".into(),
            },
        ],
    }
}

fn pattern(form: &[&str], relation: &str, entity: &str, outcome: &str) -> Pattern {
    Pattern { form: form.iter().map(|slot| (*slot).to_string()).collect(), relation: relation.into(), entity: entity.into(), outcome: outcome.into() }
}

fn clause(relation: &str, entity: Pat, outcome: Pat) -> Clause {
    Clause { relation: relation.into(), entity, outcome }
}

fn save_bundle(path: &Path, bundle: &Bundle) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(bundle)?)?;
    Ok(())
}

fn load_bundle(path: &Path) -> Result<Bundle> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// A conclusion from a rule that was admitted and still has two live witnesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fired {
    pub rule: String,
    pub paths: Vec<String>,
    pub then_lines: Vec<String>,
    pub refused: Vec<String>,
    pub undetermined: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleRow {
    pub name: String,
    pub live: usize,
    pub firing: &'static str,
    pub foundation: String,
}

/// Admit a fact document or a rule document. The source is the document hash.
/// `induced` is refused. The same bytes are not a second witness.
pub fn admit_document(session: &mut Session, bytes: &[u8]) -> Option<String> {
    let text = canonical_document(bytes)?;
    if text.lines().any(|line| line == "induced") {
        return None;
    }
    if text.lines().any(|line| line.starts_with("rule ")) {
        let body = text.lines().filter(|line| *line != "witness" && *line != "restore").collect::<Vec<_>>().join("\n");
        let rule = parse_rule(&body)?;
        let claim = BoundClaim { entity: rule.name, context: String::new(), relation: "rule".into(), outcome: body };
        return session.note_bound(bytes, &[claim]);
    }
    let claims = claims_from(bytes, &supplied_bundle().patterns);
    let capability = session.note_bound(bytes, &claims)?;
    if let Some(text) = canonical_document(bytes) {
        for line in text.lines() {
            if let Some(claim) = claim_line(line, &supplied_bundle().patterns) {
                let _ = session.note_alias(&claim.entity, &claim.context, &claim.relation, &claim.outcome, line);
            }
        }
    }
    Some(capability)
}

/// Claims the existing pattern list can read. This does not store them.
pub fn document_claims(bytes: &[u8]) -> Vec<BoundClaim> {
    claims_from(bytes, &supplied_bundle().patterns)
}

/// A repeated unfamiliar span seen with two or more verified bindings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Association {
    pub span: String,
    pub relation: String,
    pub support: usize,
}

/// A structural reading of an unfamiliar sentence. It is not stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    pub entity: String,
    pub relation: String,
    pub outcome: String,
    pub span: String,
}

pub fn associations(session: &Session) -> Vec<Association> {
    let mut found: Vec<Association> = support_of(session).into_iter().map(|((span, relation, _), support)| Association { span, relation, support }).collect();
    found.sort_by(|one, other| one.span.cmp(&other.span).then(one.relation.cmp(&other.relation)));
    found
}

pub fn projections(session: &Session) -> Vec<Projection> {
    let support = support_of(session);
    let mut found = Vec::new();
    for (sentence, live) in unfamiliar(session) {
        if live < 2 {
            continue;
        }
        let mut frames: BTreeMap<(String, String), Vec<Hit>> = BTreeMap::new();
        for hit in align_all(&sentence) {
            frames.entry((hit.span.clone(), hit.shape.clone())).or_default().push(hit);
        }
        for group in frames.into_values() {
            if let Some(hit) = choose(session, &support, &group) {
                found.push(Projection { entity: hit.entity, relation: hit.relation, outcome: hit.outcome, span: hit.span });
            }
        }
    }
    found.sort_by(|one, other| one.entity.cmp(&other.entity).then(one.relation.cmp(&other.relation)).then(one.outcome.cmp(&other.outcome)).then(one.span.cmp(&other.span)));
    found.dedup();
    found
}

fn projected_facts(session: &Session) -> Vec<Fact> {
    projections(session).into_iter().map(|item| Fact { entity: item.entity, relation: item.relation, outcome: item.outcome, live: 2 }).collect()
}

#[derive(Clone)]
struct Hit {
    span: String,
    relation: String,
    shape: String,
    entity: String,
    outcome: String,
    binding: String,
}

fn choose(session: &Session, support: &BTreeMap<(String, String, String), usize>, group: &[Hit]) -> Option<Hit> {
    let mut relations = BTreeSet::new();
    for hit in group {
        relations.insert(hit.relation.clone());
    }
    let count = |hit: &Hit| support.get(&(hit.span.clone(), hit.relation.clone(), hit.shape.clone())).copied().unwrap_or(0);
    if relations.len() <= 1 {
        return group.iter().find(|hit| count(hit) >= 2).cloned();
    }
    let mut matched = Vec::new();
    let mut blocked = false;
    let mut seen = BTreeSet::new();
    for hit in group {
        if !seen.insert(hit.relation.clone()) || !cue_matches(session, hit, group) {
            continue;
        }
        if count(hit) >= 2 {
            matched.push(hit.clone());
        } else if count(hit) >= 1 {
            blocked = true;
        }
    }
    if blocked || matched.len() != 1 { None } else { matched.pop() }
}

fn cue_matches(session: &Session, hit: &Hit, group: &[Hit]) -> bool {
    let ours = exposure_entities(session, &hit.span, &hit.relation, &hit.shape);
    if ours.is_empty() {
        return false;
    }
    let mut rivals = BTreeSet::new();
    for other in group {
        if other.relation != hit.relation {
            rivals.extend(exposure_entities(session, &other.span, &other.relation, &other.shape));
        }
    }
    if rivals.is_empty() {
        return false;
    }
    let cues = exclusive_cues(session, &ours, &rivals, &hit.relation);
    if cues.is_empty() {
        return false;
    }
    let held = surroundings(session, &hit.entity);
    cues.iter().any(|cue| held.contains(cue))
}

fn exposure_entities(session: &Session, span: &str, relation: &str, shape: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for (sentence, live) in unfamiliar(session) {
        if live < 2 {
            continue;
        }
        for hit in align_all(&sentence) {
            if hit.span == span && hit.relation == relation && hit.shape == shape && session.standing(&hit.entity, "", &hit.relation, &hit.outcome) == Some("consistent") {
                found.insert(hit.entity);
            }
        }
    }
    found
}

fn surroundings(session: &Session, entity: &str) -> BTreeSet<(String, String)> {
    session.facts().into_iter().filter(|fact| fact.0 == entity && fact.4 == "consistent" && fact.2 != "unparsed").map(|fact| (fact.2, fact.3)).collect()
}

fn exclusive_cues(session: &Session, ours: &BTreeSet<String>, rivals: &BTreeSet<String>, relation: &str) -> BTreeSet<(String, String)> {
    let mut common: Option<BTreeSet<(String, String)>> = None;
    for entity in ours {
        let mut here = surroundings(session, entity);
        here.retain(|(found, _)| found != relation);
        common = Some(match common {
            None => here,
            Some(kept) => kept.intersection(&here).cloned().collect(),
        });
    }
    let mut common = common.unwrap_or_default();
    for entity in rivals {
        let theirs = surroundings(session, entity);
        common.retain(|fact| !theirs.contains(fact));
    }
    common
}

fn unfamiliar(session: &Session) -> Vec<(String, usize)> {
    session.facts().into_iter().filter(|fact| fact.2 == "unparsed" && fact.4 == "consistent").map(|fact| (fact.0.clone(), session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3))).collect()
}

fn support_of(session: &Session) -> BTreeMap<(String, String, String), usize> {
    let mut groups: BTreeMap<(String, String, String), BTreeSet<String>> = BTreeMap::new();
    for (sentence, live) in unfamiliar(session) {
        if live < 2 {
            continue;
        }
        for hit in align_all(&sentence) {
            if session.standing(&hit.entity, "", &hit.relation, &hit.outcome) == Some("consistent") {
                groups.entry((hit.span, hit.relation, hit.shape)).or_default().insert(hit.binding);
            }
        }
    }
    groups.into_iter().map(|(key, bindings)| (key, bindings.len())).collect()
}

fn align_all(sentence: &str) -> Vec<Hit> {
    supplied_bundle().patterns.iter().filter_map(|pattern| align_one(sentence, pattern)).collect()
}

fn align_one(sentence: &str, pattern: &Pattern) -> Option<Hit> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    if words.len() != pattern.form.len() {
        return None;
    }
    let mut binding = BTreeMap::new();
    let mut span = Vec::new();
    let mut marks = Vec::new();
    let mut open = false;
    let mut closed = false;
    for (slot, word) in pattern.form.iter().zip(words.iter()) {
        if let Some(name) = slot.strip_prefix('?') {
            if !token(word) || binding.get(name).is_some_and(|found| found != word) {
                return None;
            }
            if open {
                open = false;
                closed = true;
            }
            binding.insert(name.to_string(), (*word).to_string());
            marks.push("V");
        } else if slot == word {
            if open {
                open = false;
                closed = true;
            }
            marks.push("L");
        } else if closed {
            return None;
        } else {
            open = true;
            span.push((*word).to_string());
            marks.push("M");
        }
    }
    if span.is_empty() {
        return None;
    }
    let entity = fill(&pattern.entity, &binding);
    let outcome = fill(&pattern.outcome, &binding);
    if entity.contains('{') || outcome.contains('{') || entity.is_empty() || outcome.is_empty() {
        return None;
    }
    let relation = pattern.relation.clone();
    let shape = frame_of(&marks, &words);
    let key = format!("{entity}\0{relation}\0{outcome}");
    Some(Hit { span: span.join(" "), relation, shape, entity, outcome, binding: key })
}

fn frame_of(marks: &[&str], words: &[&str]) -> String {
    let mut out = Vec::new();
    let mut misses = 0usize;
    for (index, mark) in marks.iter().enumerate() {
        if *mark == "M" {
            misses += 1;
            continue;
        }
        if misses > 0 {
            out.push(format!("M{misses}"));
            misses = 0;
        }
        if *mark == "V" {
            out.push("V".into());
        } else {
            out.push(format!("L:{}", words[index]));
        }
    }
    if misses > 0 {
        out.push(format!("M{misses}"));
    }
    out.join(" ")
}

/// Rules with two live witnesses only. A drafted or once-witnessed rule does not fire.
pub fn fire(session: &Session) -> Result<Vec<Fired>> {
    let mut rules = Vec::new();
    for fact in session.facts() {
        if fact.2 != "rule" || session.live_witnesses(&fact.0, "", "rule", &fact.3) < 2 {
            continue;
        }
        let Some(rule) = parse_rule(&fact.3) else { bail!("an admitted rule could not be read") };
        rules.push(rule);
    }
    rules.sort_by(|one, other| one.name.cmp(&other.name));
    let extras = projected_facts(session);
    let mut facts = facts_of(session);
    facts.extend(extras.iter().cloned());
    Ok(rules.iter().map(|rule| evaluate_rule(&facts, session, rule, &extras)).map(fired_from).collect())
}

pub fn rule_rows(session: &Session) -> Vec<RuleRow> {
    let mut rows: Vec<RuleRow> = session
        .facts()
        .into_iter()
        .filter(|fact| fact.2 == "rule")
        .map(|fact| {
            let live = session.live_witnesses(&fact.0, "", "rule", &fact.3);
            RuleRow {
                name: fact.0,
                live,
                firing: if live >= 2 { "consistent" } else { "unverified" },
                foundation: fact.4,
            }
        })
        .collect();
    rows.sort_by(|one, other| one.name.cmp(&other.name));
    rows.dedup_by(|one, other| one.name == other.name);
    rows
}

fn fired_from(item: Outcome) -> Fired {
    Fired { rule: item.rule, paths: item.paths, then_lines: item.then, refused: item.refused, undetermined: item.undetermined }
}

fn parse_rule(body: &str) -> Option<Rule> {
    let mut name = None;
    let mut when = Vec::new();
    let mut permit = None;
    let mut block = None;
    let mut subject = None;
    let mut emit = None;
    let mut then_emit = None;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line == "witness" || line == "restore" {
            continue;
        }
        if line == "induced" {
            return None;
        } else if let Some(rest) = line.strip_prefix("rule ") {
            name = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("when ") {
            when.push(parse_clause(rest)?);
        } else if let Some(rest) = line.strip_prefix("permit ") {
            permit = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("block ") {
            block = Some(parse_clause(rest)?);
        } else if let Some(rest) = line.strip_prefix("subject ") {
            subject = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("emit ") {
            emit = Some(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("then ") {
            then_emit = Some(rest.to_string());
        } else {
            return None;
        }
    }
    let permit = permit?;
    let permit_index = when.iter().position(|clause| clause.relation == permit)?;
    Some(Rule { name: name?, supplied: true, when, permit: permit_index, block: block?, subject: subject?, emit: emit?, then_emit: then_emit? })
}

fn parse_clause(rest: &str) -> Option<Clause> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    Some(Clause { relation: parts[0].to_string(), entity: pat(parts[1])?, outcome: pat(parts[2])? })
}

fn pat(token: &str) -> Option<Pat> {
    if let Some((left, right)) = token.split_once('/') {
        let left = left.strip_prefix('?')?;
        let right = right.strip_prefix('?')?;
        if left.is_empty() || right.is_empty() {
            return None;
        }
        return Some(Pat::Pair(left.to_string(), right.to_string()));
    }
    if let Some(name) = token.strip_prefix('?') {
        if name.is_empty() {
            return None;
        }
        return Some(Pat::Var(name.to_string()));
    }
    if token.is_empty() {
        return None;
    }
    Some(Pat::Lit(token.to_string()))
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{evaluate, read, reload, Rule};
    use crate::foundation::Session;

    #[test]
    fn two_supplied_rules_share_one_binder_and_reload_from_the_file() {
        let root = std::env::temp_dir().join(format!("maslow_v0136_apply_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_induced_flag_is_refused() {
        let session = Session::blank();
        let rule = Rule { name: "made".into(), supplied: false, when: Vec::new(), permit: 0, block: super::clause("none", super::Pat::Lit("x".into()), super::Pat::Lit("y".into())), subject: "object".into(), emit: String::new(), then_emit: String::new() };
        assert!(evaluate(&session, &[rule]).is_err());
    }
}
