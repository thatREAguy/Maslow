//! v0.10.31 grounding probe.
//! A new word can be named without becoming a fact.
//! The neural reader is not opened and its parameter count is not increased.

use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const ENTITIES: [&str; 5] = ["oak", "kettle", "river", "bell", "lamp"];
const ATTRIBUTES: [&str; 4] = ["hot", "cold", "open", "shut"];
const CONTEXTS: [&str; 4] = ["dawn", "frost", "storm", "market"];

#[derive(Clone, Debug, PartialEq, Eq)]
struct Skeleton {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Fact {
    skeleton: Skeleton,
    sources: BTreeSet<String>,
    standing: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Parsed {
    Sentence(Skeleton),
    UnknownWord(String),
    UnknownContext(String),
    UnknownAttribute(String),
    NotASentence,
}

pub struct Ground {
    entity: BTreeSet<String>,
    attribute: BTreeSet<String>,
    context: BTreeSet<String>,
    facts: BTreeMap<String, Fact>,
}

impl Ground {
    pub fn new() -> Self {
        Self {
            entity: ENTITIES.into_iter().map(str::to_string).collect(),
            attribute: ATTRIBUTES.into_iter().map(str::to_string).collect(),
            context: CONTEXTS.into_iter().map(str::to_string).collect(),
            facts: BTreeMap::new(),
        }
    }

    pub fn facts(&self) -> usize {
        self.facts.len()
    }

    pub fn name(&mut self, word: &str, kind: &str) -> &'static str {
        if reserved(word) || word.contains(|ch: char| !ch.is_ascii_lowercase()) {
            return "refused";
        }
        let (mine, other) = match kind {
            "entity" => (&mut self.entity, self.attribute.contains(word) || self.context.contains(word)),
            "attribute" => (&mut self.attribute, self.entity.contains(word) || self.context.contains(word)),
            "context" => (&mut self.context, self.entity.contains(word) || self.attribute.contains(word)),
            _ => return "refused",
        };
        if other {
            return "refused";
        }
        if mine.contains(word) {
            return "kept";
        }
        mine.insert(word.to_string());
        "named"
    }

    fn parse(&self, sentence: &str) -> Parsed {
        let words: Vec<&str> = sentence.split_whitespace().collect();
        let entity = |word: &str| self.entity.contains(word);
        let attribute = |word: &str| self.attribute.contains(word);
        let context = |word: &str| self.context.contains(word);
        let skeleton = |entity: &str, context: &str, relation: &str, outcome: &str| Parsed::Sentence(Skeleton {
            entity: entity.into(),
            context: context.into(),
            relation: relation.into(),
            outcome: outcome.into(),
        });
        match words.as_slice() {
            ["what", "is", e, "at", c] if entity(e) && context(c) => skeleton(e, c, "query", ""),
            ["what", "is", e, "at", c] if entity(e) && !context(c) => Parsed::UnknownContext((*c).to_string()),
            ["what", "is", e] if entity(e) => skeleton(e, "", "query", ""),
            ["what", "is", e] if !entity(e) => Parsed::UnknownWord((*e).to_string()),
            ["at", c, e, "is", a] if context(c) && entity(e) && attribute(a) => skeleton(e, c, "is", a),
            [e, "is", "not", a, "at", c] if entity(e) && attribute(a) && context(c) => skeleton(e, c, "is not", a),
            [e, "is", "not", a, "at", c] if entity(e) && attribute(a) && !context(c) => Parsed::UnknownContext((*c).to_string()),
            [e, "is", "not", a] if entity(e) && attribute(a) => skeleton(e, "", "is not", a),
            [e, "is", "not", a] if entity(e) && !attribute(a) => Parsed::UnknownAttribute((*a).to_string()),
            [e, "is", a, "at", c] if entity(e) && attribute(a) && context(c) => skeleton(e, c, "is", a),
            [e, "is", a, "at", c] if entity(e) && attribute(a) && !context(c) => Parsed::UnknownContext((*c).to_string()),
            [e, "is", a] if entity(e) && attribute(a) => skeleton(e, "", "is", a),
            [e, "is", a] if entity(e) && !attribute(a) => Parsed::UnknownAttribute((*a).to_string()),
            [e, ..] if !entity(e) && !e.is_empty() => Parsed::UnknownWord((*e).to_string()),
            _ => Parsed::NotASentence,
        }
    }

    pub fn admit(&mut self, sentence: &str, source: &str) -> &'static str {
        let Parsed::Sentence(skeleton) = self.parse(sentence) else { return "refused" };
        if skeleton.relation == "query" || source.trim().is_empty() {
            return "refused";
        }
        let key = identity(&skeleton);
        let fact = self.facts.entry(key).or_insert_with(|| Fact { skeleton, sources: BTreeSet::new(), standing: "unverified".into() });
        if !fact.sources.insert(source.trim().to_string()) {
            return "same source";
        }
        if fact.sources.len() >= 2 {
            fact.standing = "consistent".into();
            "consistent"
        } else {
            fact.standing = "unverified".into();
            "unverified"
        }
    }

    pub fn ask(&self, sentence: &str) -> (&'static str, String) {
        match self.parse(sentence) {
            Parsed::UnknownWord(word) => ("unknown word", word),
            Parsed::UnknownContext(word) => ("unknown context", word),
            Parsed::UnknownAttribute(word) => ("unknown attribute", word),
            Parsed::NotASentence => ("not a sentence", String::new()),
            Parsed::Sentence(skeleton) if skeleton.relation != "query" => ("recognized", render(&skeleton)),
            Parsed::Sentence(skeleton) => {
                let matched: Vec<&Fact> = self.facts.values().filter(|fact| fact.skeleton.entity == skeleton.entity && (skeleton.context.is_empty() || fact.skeleton.context == skeleton.context)).collect();
                if matched.is_empty() {
                    return ("missing", String::new());
                }
                let said: Vec<String> = matched.iter().filter(|fact| fact.standing == "consistent").map(|fact| render(&fact.skeleton)).collect();
                if said.is_empty() {
                    return ("withheld", String::new());
                }
                let decision = if said.len() == 1 && !skeleton.context.is_empty() { "reconstructed" } else { "qualified" };
                (decision, said.join("; "))
            }
        }
    }
}

fn reserved(word: &str) -> bool {
    matches!(word, "" | "name" | "entity" | "attribute" | "context" | "is" | "not" | "at" | "what" | "and")
}

fn identity(skeleton: &Skeleton) -> String {
    format!("{}|{}|{}|{}", skeleton.entity, skeleton.context, skeleton.relation, skeleton.outcome)
}

fn render(skeleton: &Skeleton) -> String {
    let core = if skeleton.relation == "is not" {
        format!("{} is not {}", skeleton.entity, skeleton.outcome)
    } else if skeleton.relation == "query" {
        format!("what is {}", skeleton.entity)
    } else {
        format!("{} is {}", skeleton.entity, skeleton.outcome)
    };
    if skeleton.context.is_empty() { core } else { format!("{core} at {}", skeleton.context) }
}

struct Step {
    prefix: String,
    entity: String,
    context: String,
    complete: bool,
}

fn trace(ground: &Ground, sentence: &str) -> Vec<Step> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let mut steps = Vec::new();
    for count in 1..=words.len() {
        let prefix = words[..count].join(" ");
        let entity = if ground.entity.contains(words[0]) { words[0].to_string() } else { String::new() };
        match ground.parse(&prefix) {
            Parsed::Sentence(skeleton) => steps.push(Step { prefix, entity: skeleton.entity, context: if skeleton.context.is_empty() { "absent".into() } else { skeleton.context }, complete: true }),
            _ => steps.push(Step { prefix, entity, context: "absent".into(), complete: false }),
        }
    }
    steps
}

struct Report {
    named_without_fact: bool,
    entity_held: bool,
    absent_is_not_dawn: bool,
    missing_is_not_unknown: bool,
    grammar_transferred: bool,
    facts: usize,
}

fn probe() -> Report {
    let mut ground = Ground::new();
    let unknown = ground.parse("pine is warm");
    let named_entity = ground.name("pine", "entity");
    let named_attribute = ground.name("warm", "attribute");
    let recognized = ground.parse("pine is warm");
    let unknown_attribute = ground.parse("pine is crimson");
    let steps = trace(&ground, "pine is warm at dawn");
    let entity_held = steps.iter().all(|step| step.entity == "pine")
        && steps.last().is_some_and(|step| step.complete && step.context == "dawn" && step.prefix == "pine is warm at dawn")
        && steps.iter().any(|step| step.complete && step.context == "absent");
    let market = ground.ask("what is pine at market");
    let dusk = ground.ask("what is pine at dusk");
    let named_context = ground.name("dusk", "context");
    let dusk_sentence = ground.parse("pine is warm at dusk");
    let facts_after_naming = ground.facts();
    let first = ground.admit("pine is warm at dawn", "north");
    let repeated = ground.admit("pine is warm at dawn", "north");
    let withheld = ground.ask("what is pine at dawn");
    let second = ground.admit("pine  is warm at dawn", "south");
    let said = ground.ask("what is pine at dawn");
    let unqualified = ground.ask("what is pine");
    let negation = ground.parse("pine is not warm at frost");
    let frost = ground.ask("what is pine at frost");
    let _ = ground.admit("pine is open", "north");
    let open_second = ground.admit("pine is open", "south");
    let both = ground.ask("what is pine");
    let dawn_only = ground.ask("what is pine at dawn");
    Report {
        named_without_fact: facts_after_naming == 0
            && unknown == Parsed::UnknownWord("pine".into())
            && named_entity == "named"
            && named_attribute == "named"
            && matches!(recognized, Parsed::Sentence(skeleton) if skeleton.entity == "pine" && skeleton.context.is_empty() && skeleton.outcome == "warm")
            && matches!(unknown_attribute, Parsed::UnknownAttribute(word) if word == "crimson")
            && market == ("missing", String::new())
            && dusk == ("unknown context", "dusk".into())
            && named_context == "named"
            && matches!(dusk_sentence, Parsed::Sentence(skeleton) if skeleton.context == "dusk")
            && first == "unverified"
            && repeated == "same source"
            && withheld == ("withheld", String::new())
            && second == "consistent"
            && said == ("reconstructed", "pine is warm at dawn".into())
            && unqualified == ("qualified", "pine is warm at dawn".into())
            && frost == ("missing", String::new())
            && open_second == "consistent"
            && both == ("qualified", "pine is warm at dawn; pine is open".into())
            && dawn_only == ("reconstructed", "pine is warm at dawn".into()),
        entity_held,
        absent_is_not_dawn: both.1.contains("pine is open") && !both.1.contains("pine is open at") && dawn_only.1 == "pine is warm at dawn",
        missing_is_not_unknown: market.0 == "missing" && dusk.0 == "unknown context",
        grammar_transferred: matches!(negation, Parsed::Sentence(skeleton) if skeleton.relation == "is not" && skeleton.entity == "pine" && skeleton.context == "frost" && skeleton.outcome == "warm"),
        facts: ground.facts(),
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let report = probe();
    println!("=== GROUND v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters 70235. This command does not open it. Neural parameters added: 0.");
    println!("named without a fact: {}. facts after naming {}", report.named_without_fact, 0);
    println!("entity held while context arrived: {}", report.entity_held);
    println!("absent context is not dawn: {}", report.absent_is_not_dawn);
    println!("missing context is not an unknown word: {}", report.missing_is_not_unknown);
    println!("existing negation pattern applied to pine: {}", report.grammar_transferred);
    println!("facts after two witnesses: {}. A recognized sentence was not enough.", report.facts);
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("ground changed a preserved candidate");
    }
    if !report.named_without_fact || !report.entity_held || !report.absent_is_not_dawn || !report.missing_is_not_unknown || !report.grammar_transferred || report.facts != 2 {
        anyhow::bail!("the grounding read did not hold");
    }
    println!("preserved files unchanged: true. reader loaded: false.");
    println!("promoted: false.");
    println!("PASS: the grounding protocol held. A name is not a fact.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return files };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let kept = name.starts_with("maslow_v1030b_compose_balanced_") || name.starts_with("maslow_v1030b_compose_hierarchical_") || name == "maslow_v1030b_ordinary.safetensors";
        if kept {
            if let Ok(bytes) = std::fs::read(entry.path()) {
                files.push((name, bytes));
            }
        }
    }
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_new_name_is_not_a_fact_and_the_entity_survives_context() {
        let report = super::probe();
        assert!(report.named_without_fact);
        assert!(report.entity_held);
        assert!(report.absent_is_not_dawn);
        assert!(report.missing_is_not_unknown);
        assert!(report.grammar_transferred);
        assert_eq!(report.facts, 2);
    }
}
