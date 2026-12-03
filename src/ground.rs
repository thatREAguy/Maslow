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

#[derive(Clone, Debug, PartialEq, Eq)]
struct Reading {
    sentence: String,
    mode: String,
    polarity: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    sources: BTreeSet<String>,
    standing: String,
    proposed_mode: String,
    proposed_polarity: String,
}

pub struct Ground {
    entity: BTreeSet<String>,
    attribute: BTreeSet<String>,
    context: BTreeSet<String>,
    facts: BTreeMap<String, Fact>,
    pending: BTreeSet<String>,
    readings: BTreeMap<String, Reading>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub standing: String,
    pub mode: String,
    pub polarity: String,
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
    pub proposed_mode: String,
    pub proposed_polarity: String,
}

pub struct Exposure {
    pub sentence: String,
    pub mode: String,
    pub polarity: String,
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lexical {
    pub entity: String,
    pub context: String,
    pub outcome: String,
    pub complete: bool,
    pub ambiguous: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathChoice {
    Structural,
    Neural,
    Clarify,
    Refuse,
}

impl Ground {
    pub fn new() -> Self {
        Self {
            entity: ENTITIES.into_iter().map(str::to_string).collect(),
            attribute: ATTRIBUTES.into_iter().map(str::to_string).collect(),
            context: CONTEXTS.into_iter().map(str::to_string).collect(),
            facts: BTreeMap::new(),
            pending: BTreeSet::new(),
            readings: BTreeMap::new(),
        }
    }

    pub fn facts(&self) -> usize {
        self.facts.len()
    }

    pub fn name(&mut self, word: &str, kind: &str) -> &'static str {
        if reserved(word) || word.contains(|ch: char| !ch.is_ascii_lowercase() && !ch.is_ascii_digit()) {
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
        let words = bare(sentence);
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
            [e, ..] if !entity(e) && !function_word(e) && !e.is_empty() => Parsed::UnknownWord((*e).to_string()),
            _ => Parsed::NotASentence,
        }
    }

    pub fn named_entities(&self) -> usize {
        self.entity.len()
    }

    pub fn choose(&self, sentence: &str) -> PathChoice {
        if self.readings.get(sentence).is_some_and(|reading| reading.standing == "consistent") {
            return PathChoice::Structural;
        }
        let read = self.lexical(sentence);
        if read.ambiguous {
            return PathChoice::Refuse;
        }
        if !self.unknown_words(sentence).is_empty() {
            return PathChoice::Clarify;
        }
        match self.parse(sentence) {
            Parsed::Sentence(_) => PathChoice::Structural,
            Parsed::NotASentence if read.complete && !read.entity.is_empty() && !read.outcome.is_empty() => PathChoice::Neural,
            _ => PathChoice::Refuse,
        }
    }

    pub fn clarify(&mut self, sentence: &str) -> &'static str {
        if self.choose(sentence) != PathChoice::Clarify {
            return "not unclear";
        }
        let unknown = self.unknown_words(sentence);
        if unknown.is_empty() {
            return "not unclear";
        }
        for word in unknown {
            self.pending.insert(word);
        }
        "clarify"
    }

    pub fn teach(&mut self, word: &str, kind: &str) -> &'static str {
        if !self.pending.contains(word) {
            return "not pending";
        }
        let named = self.name(word, kind);
        if named == "named" || named == "kept" {
            self.pending.remove(word);
            "named"
        } else {
            named
        }
    }

    pub fn propose_reading(&mut self, sentence: &str, mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> &'static str {
        let reading = self.readings.entry(sentence.to_string()).or_insert_with(|| Reading {
            sentence: sentence.into(),
            mode: mode.into(),
            polarity: polarity.into(),
            entity: entity.into(),
            context: context.into(),
            relation: relation.into(),
            outcome: outcome.into(),
            sources: BTreeSet::new(),
            standing: "unverified".into(),
            proposed_mode: mode.into(),
            proposed_polarity: polarity.into(),
        });
        if !reading.sources.insert("reader".into()) {
            return "same source";
        }
        reading.standing = "unverified".into();
        "unverified"
    }

    pub fn confirm_reading(&mut self, sentence: &str, source: &str) -> &'static str {
        let source = source.trim();
        if source.is_empty() || source == "reader" {
            return "refused";
        }
        let Some(reading) = self.readings.get_mut(sentence) else {
            return "not proposed";
        };
        if !reading.sources.insert(source.to_string()) {
            return "same source";
        }
        let witnesses = reading.sources.iter().filter(|source| source.as_str() != "reader").count();
        if witnesses >= 2 {
            reading.standing = "consistent".into();
            "consistent"
        } else {
            reading.standing = "unverified".into();
            "unverified"
        }
    }

    pub fn correct_reading(&mut self, sentence: &str, mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> &'static str {
        let Some(reading) = self.readings.get_mut(sentence) else {
            return "not proposed";
        };
        if reading.standing == "consistent" {
            return "already consistent";
        }
        let changed = reading.mode != mode || reading.polarity != polarity || reading.entity != entity || reading.context != context || reading.relation != relation || reading.outcome != outcome;
        if changed {
            reading.sources.clear();
        }
        reading.mode = mode.into();
        reading.polarity = polarity.into();
        reading.entity = entity.into();
        reading.context = context.into();
        reading.relation = relation.into();
        reading.outcome = outcome.into();
        reading.standing = "unverified".into();
        "corrected"
    }

    pub fn revoke_reading(&mut self, sentence: &str, source: &str) -> &'static str {
        let source = source.trim();
        if source.is_empty() || source == "reader" {
            return "refused";
        }
        let Some(reading) = self.readings.get_mut(sentence) else {
            return "not proposed";
        };
        if !reading.sources.remove(source) {
            return "refused";
        }
        let witnesses = reading.sources.iter().filter(|source| source.as_str() != "reader").count();
        if witnesses < 2 {
            reading.standing = "unverified".into();
        }
        "revoked"
    }

    pub fn validate_reading(&mut self, sentence: &str, mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str, source: &str) -> &'static str {
        let matches = self.readings.get(sentence).is_some_and(|reading| {
            reading.mode == mode && reading.polarity == polarity && reading.entity == entity && reading.context == context && reading.relation == relation && reading.outcome == outcome
        });
        if !matches {
            return "refused";
        }
        self.confirm_reading(sentence, source)
    }

    pub fn held(&self, sentence: &str) -> Option<Held> {
        self.readings.get(sentence).map(|reading| Held {
            standing: reading.standing.clone(),
            mode: reading.mode.clone(),
            polarity: reading.polarity.clone(),
            entity: reading.entity.clone(),
            context: reading.context.clone(),
            relation: reading.relation.clone(),
            outcome: reading.outcome.clone(),
            proposed_mode: reading.proposed_mode.clone(),
            proposed_polarity: reading.proposed_polarity.clone(),
        })
    }

    pub fn reading(&self, sentence: &str) -> Option<(&str, &str, &str)> {
        self.readings.get(sentence).map(|reading| (reading.standing.as_str(), reading.mode.as_str(), reading.polarity.as_str()))
    }

    fn known_word(&self, word: &str) -> bool {
        self.entity.contains(word) || self.attribute.contains(word) || self.context.contains(word)
    }

    fn unknown_words(&self, sentence: &str) -> Vec<String> {
        sentence.split_whitespace().filter(|word| !function_word(word) && !self.known_word(word)).map(|word| (*word).to_string()).collect()
    }

    pub fn known_fields(&self, sentence: &str) -> Option<(String, String, String, String)> {
        match self.parse(sentence) {
            Parsed::Sentence(skeleton) if skeleton.relation != "query" => Some((skeleton.entity, skeleton.context, skeleton.relation, skeleton.outcome)),
            _ => None,
        }
    }

    pub fn standing(&self, entity: &str, context: &str, relation: &str, outcome: &str) -> Option<&str> {
        self.facts.get(&format!("{entity}|{context}|{relation}|{outcome}")).map(|fact| fact.standing.as_str())
    }

    pub fn consistent_exposures(&self) -> Vec<Exposure> {
        self.readings
            .values()
            .filter(|reading| reading.standing == "consistent")
            .map(|reading| Exposure {
                sentence: reading.sentence.clone(),
                mode: reading.mode.clone(),
                polarity: reading.polarity.clone(),
                entity: reading.entity.clone(),
                context: reading.context.clone(),
                relation: reading.relation.clone(),
                outcome: reading.outcome.clone(),
            })
            .collect()
    }

    pub fn word_kind(&self, word: &str) -> &'static str {
        if self.entity.contains(word) {
            "entity"
        } else if self.attribute.contains(word) {
            "attribute"
        } else if self.context.contains(word) {
            "context"
        } else {
            ""
        }
    }

    pub fn lexical(&self, sentence: &str) -> Lexical {
        let mut entities = Vec::new();
        let mut attributes = Vec::new();
        let mut contexts = Vec::new();
        let mut complete = true;
        for word in sentence.split_whitespace() {
            if function_word(word) {
                continue;
            } else if self.entity.contains(word) && !entities.contains(&word) {
                entities.push(word);
            } else if self.attribute.contains(word) && !attributes.contains(&word) {
                attributes.push(word);
            } else if self.context.contains(word) && !contexts.contains(&word) {
                contexts.push(word);
            } else if !self.entity.contains(word) && !self.attribute.contains(word) && !self.context.contains(word) {
                complete = false;
            }
        }
        if entities.len() > 1 || attributes.len() > 1 || contexts.len() > 1 {
            return Lexical { entity: String::new(), context: String::new(), outcome: String::new(), complete: false, ambiguous: true };
        }
        Lexical {
            entity: entities.first().copied().unwrap_or("").to_string(),
            context: contexts.first().copied().unwrap_or("").to_string(),
            outcome: attributes.first().copied().unwrap_or("").to_string(),
            complete,
            ambiguous: false,
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut lines = Vec::new();
        for word in &self.entity {
            lines.push(format!("entity {word}"));
        }
        for word in &self.attribute {
            lines.push(format!("attribute {word}"));
        }
        for word in &self.context {
            lines.push(format!("context {word}"));
        }
        for fact in self.facts.values() {
            let sources = fact.sources.iter().cloned().collect::<Vec<_>>().join(",");
            lines.push(format!(
                "fact {}|{}|{}|{}|{}|{sources}",
                fact.skeleton.entity, fact.skeleton.context, fact.skeleton.relation, fact.skeleton.outcome, fact.standing
            ));
        }
        for word in &self.pending {
            lines.push(format!("pending {word}"));
        }
        for reading in self.readings.values() {
            let sources = reading.sources.iter().cloned().collect::<Vec<_>>().join(",");
            lines.push(format!(
                "reading {}|{}|{}|{}|{}|{}|{}|{}|{}|{sources}|{}",
                reading.standing, reading.mode, reading.polarity, reading.entity, reading.context, reading.relation, reading.outcome, reading.proposed_mode, reading.proposed_polarity, reading.sentence
            ));
        }
        std::fs::write(path, lines.join("\n")).map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|error| anyhow::anyhow!("{error}"))?;
        let mut ground = Self { entity: BTreeSet::new(), attribute: BTreeSet::new(), context: BTreeSet::new(), facts: BTreeMap::new(), pending: BTreeSet::new(), readings: BTreeMap::new() };
        for line in text.lines() {
            if line.is_empty() {
                continue;
            }
            let Some((kind, rest)) = line.split_once(' ') else {
                anyhow::bail!("the lexicon line is not a name");
            };
            match kind {
                "entity" | "attribute" | "context" => {
                    if ground.name(rest, kind) == "refused" {
                        anyhow::bail!("the lexicon refused {rest}");
                    }
                }
                "fact" => {
                    let parts: Vec<&str> = rest.split('|').collect();
                    if parts.len() != 6 {
                        anyhow::bail!("the lexicon fact is incomplete");
                    }
                    let skeleton = Skeleton { entity: parts[0].into(), context: parts[1].into(), relation: parts[2].into(), outcome: parts[3].into() };
                    let mut sources = BTreeSet::new();
                    for source in parts[5].split(',').filter(|source| !source.is_empty()) {
                        sources.insert(source.to_string());
                    }
                    ground.facts.insert(identity(&skeleton), Fact { skeleton, sources, standing: parts[4].into() });
                }
                "pending" => {
                    ground.pending.insert(rest.to_string());
                }
                "reading" => {
                    let (body, sentence) = rest.rsplit_once('|').ok_or_else(|| anyhow::anyhow!("the reading has no sentence"))?;
                    let parts: Vec<&str> = body.split('|').collect();
                    let (source_at, proposed_mode, proposed_polarity) = if parts.len() == 10 {
                        (9, parts[7], parts[8])
                    } else if parts.len() == 8 {
                        (7, "", "")
                    } else {
                        anyhow::bail!("the reading is incomplete");
                    };
                    let mut sources = BTreeSet::new();
                    for source in parts[source_at].split(',').filter(|source| !source.is_empty()) {
                        sources.insert(source.to_string());
                    }
                    ground.readings.insert(sentence.to_string(), Reading {
                        sentence: sentence.into(),
                        mode: parts[1].into(),
                        polarity: parts[2].into(),
                        entity: parts[3].into(),
                        context: parts[4].into(),
                        relation: parts[5].into(),
                        outcome: parts[6].into(),
                        sources,
                        standing: parts[0].into(),
                        proposed_mode: proposed_mode.into(),
                        proposed_polarity: proposed_polarity.into(),
                    });
                }
                _ => anyhow::bail!("the lexicon line is not a name"),
            }
        }
        ground.settle_all();
        Ok(ground)
    }

    pub fn admit(&mut self, sentence: &str, source: &str) -> &'static str {
        let Parsed::Sentence(skeleton) = self.parse(sentence) else { return "refused" };
        if skeleton.relation == "query" || source.trim().is_empty() {
            return "refused";
        }
        let key = identity(&skeleton);
        let slot_entity = skeleton.entity.clone();
        let slot_context = skeleton.context.clone();
        {
            let fact = self.facts.entry(key.clone()).or_insert_with(|| Fact { skeleton, sources: BTreeSet::new(), standing: "unverified".into() });
            if !fact.sources.insert(source.trim().to_string()) {
                return "same source";
            }
            fact.standing = if fact.sources.len() >= 2 { "consistent".into() } else { "unverified".into() };
        }
        self.settle(&slot_entity, &slot_context);
        match self.facts.get(&key).map(|fact| fact.standing.as_str()) {
            Some("contradicted") => "contradicted",
            Some("consistent") => "consistent",
            _ => "unverified",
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
                let matched = self.slot_facts(&skeleton.entity, &skeleton.context);
                if matched.is_empty() {
                    return ("missing", String::new());
                }
                let said: Vec<String> = matched.iter().filter(|fact| fact.standing == "consistent").map(|fact| render(&fact.skeleton)).collect();
                if said.is_empty() && matched.iter().any(|fact| fact.standing == "contradicted") {
                    return ("refused", "contradicted".into());
                }
                if said.is_empty() {
                    return ("withheld", String::new());
                }
                let decision = if said.len() == 1 && !skeleton.context.is_empty() { "reconstructed" } else { "qualified" };
                (decision, said.join("; "))
            }
        }
    }

    fn slot_facts(&self, entity: &str, context: &str) -> Vec<&Fact> {
        let prefix = if context.is_empty() { format!("{entity}|") } else { format!("{entity}|{context}|") };
        let mut matched = Vec::new();
        for (key, fact) in self.facts.range(prefix.clone()..) {
            if !key.starts_with(&prefix) {
                break;
            }
            matched.push(fact);
        }
        matched
    }

    fn settle_all(&mut self) {
        let slots: Vec<(String, String)> = self.facts.values().map(|fact| (fact.skeleton.entity.clone(), fact.skeleton.context.clone())).collect();
        let mut seen = BTreeSet::new();
        for (entity, context) in slots {
            if seen.insert(format!("{entity}|{context}")) {
                self.settle(&entity, &context);
            }
        }
    }

    fn settle(&mut self, entity: &str, context: &str) {
        let prefix = format!("{entity}|{context}|");
        let rows: Vec<(String, String, String)> = self
            .facts
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .map(|(key, fact)| (key.clone(), fact.skeleton.relation.clone(), fact.skeleton.outcome.clone()))
            .collect();
        let mut contradicted = BTreeSet::new();
        for (key, relation, outcome) in &rows {
            let denied = rows.iter().any(|(other, other_relation, other_outcome)| other != key && other_outcome == outcome && relation != other_relation);
            let exclusive = family(outcome).is_some()
                && relation == "is"
                && rows.iter().any(|(other, other_relation, other_outcome)| {
                    other != key && other_relation == "is" && family(other_outcome) == family(outcome) && other_outcome != outcome
                });
            if denied || exclusive {
                contradicted.insert(key.clone());
            }
        }
        let keys: Vec<String> = rows.iter().map(|(key, _, _)| key.clone()).collect();
        for key in keys {
            let Some(fact) = self.facts.get_mut(&key) else { continue };
            if contradicted.contains(&key) {
                fact.standing = "contradicted".into();
            } else if fact.sources.len() >= 2 {
                fact.standing = "consistent".into();
            } else {
                fact.standing = "unverified".into();
            }
        }
    }
}

fn family(outcome: &str) -> Option<&'static str> {
    match outcome {
        "hot" | "cold" => Some("temperature"),
        "open" | "shut" => Some("closure"),
        _ => None,
    }
}

fn reserved(word: &str) -> bool {
    function_word(word) || matches!(word, "" | "name" | "entity" | "attribute" | "context")
}

fn function_word(word: &str) -> bool {
    matches!(word, "a" | "the" | "is" | "not" | "at" | "by" | "during" | "when" | "if" | "of" | "in" | "on" | "and" | "what" | "with" | "how")
}

fn bare(sentence: &str) -> Vec<&str> {
    let mut words: Vec<&str> = sentence.split_whitespace().collect();
    if matches!(words.first().copied(), Some("the" | "a")) {
        words.remove(0);
    }
    words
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
