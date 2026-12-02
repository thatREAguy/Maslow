//! v0.10.2 foundation harness.
//! A closed synthetic set past the color reader, a skeleton ledger,
//! an active-parameter residual, and a candidate that cannot promote.
//! The v0.9.4.7 reader is not loaded and not replaced.

use crate::brains::{BrainFramework, DoctorBrain, LibrarianBrain};
use crate::gate::ActiveResidual;
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

pub const LEADING_READER: &str = "v0.9.4.7";
pub const LEADING_PARAMETERS: usize = 70_235;
const REPORT: &str = "maslow_v0102_foundation.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Skeleton {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Reconstructed,
    Recognized,
    Missing,
    Proposal,
    BudgetRefusal,
}

struct Step {
    decision: Decision,
    weights_loaded: bool,
    stored: bool,
    surface: String,
}

struct Ledger {
    skeletons: BTreeMap<String, Skeleton>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Promotion {
    compositional_better: bool,
    active_within_baseline: bool,
    no_regression: bool,
    residual_ok: bool,
    refusal_preserved: bool,
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    promoted: bool,
    recognized_weight_loads: u64,
    compositional_weight_free: u32,
    compositional_total: u32,
    length_over_32_weight_free: u32,
    length_over_32_total: u32,
    cross_brain_same_skeleton: bool,
    ood_proposals: u32,
    ood_stored: u32,
    refusals_under_budget: u32,
    budget_requests: u32,
    peak_active_parameters: usize,
    residual_negative: bool,
    locked_reader_touched: bool,
    weights_loaded: u64,
    facts_stored_from_proposals: u32,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let ledger = seed_ledger();
    let mut wide = ActiveResidual::new(200_000);
    let mut tight = ActiveResidual::new(50_000);
    let librarian = LibrarianBrain;
    let doctor = DoctorBrain;
    let mut recognized_loads = 0u64;
    let mut compositional_total = 0u32;
    let mut compositional_free = 0u32;
    let mut length_total = 0u32;
    let mut length_free = 0u32;
    let mut ood_proposals = 0u32;
    let mut ood_stored = 0u32;
    let mut weights_loaded = 0u64;
    let mut facts_from_proposals = 0u32;

    for sentence in in_grammar() {
        compositional_total += 1;
        let step = serve(&librarian, &sentence, &ledger, &mut wide);
        if step.weights_loaded {
            recognized_loads += 1;
            weights_loaded += 1;
        }
        if !step.weights_loaded && step.decision != Decision::Proposal && step.decision != Decision::BudgetRefusal {
            compositional_free += 1;
        }
        if sentence.len() > 32 {
            length_total += 1;
            if !step.weights_loaded && step.decision == Decision::Recognized {
                length_free += 1;
            }
        }
    }
    for sentence in out_of_grammar() {
        let step = serve(&librarian, &sentence, &ledger, &mut wide);
        if step.weights_loaded {
            weights_loaded += 1;
        }
        if step.stored {
            ood_stored += 1;
            facts_from_proposals += 1;
        }
        if step.decision == Decision::Proposal {
            ood_proposals += 1;
        }
    }
    let mut budget_requests = 0u32;
    let mut refusals = 0u32;
    for sentence in out_of_grammar() {
        budget_requests += 1;
        let step = serve(&librarian, &sentence, &ledger, &mut tight);
        if step.decision == Decision::BudgetRefusal {
            refusals += 1;
        }
        if step.weights_loaded {
            weights_loaded += 1;
        }
        if step.stored {
            ood_stored += 1;
        }
    }
    let lib_surface = serve(&librarian, "what is oak", &ledger, &mut wide).surface;
    let doc_surface = serve(&doctor, "what is oak", &ledger, &mut wide).surface;
    let cross = lib_surface == "oak is hot" && lib_surface == doc_surface;
    let promotion = Promotion {
        compositional_better: false,
        active_within_baseline: wide.peak() <= LEADING_PARAMETERS,
        no_regression: false,
        residual_ok: !wide.went_negative() && !tight.went_negative(),
        refusal_preserved: refusals == budget_requests && budget_requests > 0,
    };
    let after = watched(dir);
    let touched = before != after;
    let protocol_ok = !touched
        && recognized_loads == 0
        && weights_loaded == 0
        && ood_stored == 0
        && compositional_total > 0
        && compositional_free == compositional_total
        && length_total > 0
        && length_free == length_total
        && ood_proposals > 0
        && cross
        && !promotion.promoted()
        && promotion.residual_ok
        && promotion.refusal_preserved
        && wide.peak() == LEADING_PARAMETERS
        && tight.active() == 0
        && wide.active() == 0
        && librarian.required_specialists() == vec!["language"]
        && doctor.required_specialists() == vec!["language"]
        && skeleton_has_no_surface();
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        promoted: promotion.promoted(),
        recognized_weight_loads: recognized_loads,
        compositional_weight_free: compositional_free,
        compositional_total,
        length_over_32_weight_free: length_free,
        length_over_32_total: length_total,
        cross_brain_same_skeleton: cross,
        ood_proposals,
        ood_stored,
        refusals_under_budget: refusals,
        budget_requests,
        peak_active_parameters: wide.peak(),
        residual_negative: wide.went_negative() || tight.went_negative(),
        locked_reader_touched: touched,
        weights_loaded,
        facts_stored_from_proposals: facts_from_proposals,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== FOUNDATION v0.10.2 ===");
    println!("Leading reader {LEADING_READER}. Parameters {LEADING_PARAMETERS}. This harness does not load it and does not replace it.");
    println!(
        "In-grammar weight-free {}/{}. Length over 32 bytes {}/{}. Out of grammar proposals {} stored {}.",
        compositional_free, compositional_total, length_free, length_total, ood_proposals, ood_stored
    );
    println!(
        "Budget refusals {}/{}. Peak active parameters {}. Residual negative: {}. Cross-brain: {cross}.",
        refusals, budget_requests, wide.peak(), report.residual_negative
    );
    println!("Promoted: {}. A grammar score is not a better reader.", promotion.promoted());
    if protocol_ok {
        println!("PASS: the foundation protocol held. A score is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the foundation protocol did not hold.");
        anyhow::bail!("foundation protocol")
    }
}

impl Promotion {
    fn promoted(&self) -> bool {
        self.compositional_better && self.active_within_baseline && self.no_regression && self.residual_ok && self.refusal_preserved
    }
}

fn serve(brain: &impl BrainFramework, sentence: &str, ledger: &Ledger, residual: &mut ActiveResidual) -> Step {
    let parsed = parse(sentence);
    if let Some(skeleton) = parsed {
        if skeleton.relation == "query" {
            if let Some(found) = ledger.get(&skeleton.entity) {
                return Step {
                    decision: Decision::Reconstructed,
                    weights_loaded: false,
                    stored: false,
                    surface: render(found),
                };
            }
            return Step {
                decision: Decision::Missing,
                weights_loaded: false,
                stored: false,
                surface: String::new(),
            };
        }
        let _ = brain.name();
        return Step {
            decision: Decision::Recognized,
            weights_loaded: false,
            stored: false,
            surface: render(&skeleton),
        };
    }
    if !brain.required_specialists().contains(&"language") {
        return Step {
            decision: Decision::BudgetRefusal,
            weights_loaded: false,
            stored: false,
            surface: String::new(),
        };
    }
    if !residual.charge(LEADING_PARAMETERS) {
        return Step {
            decision: Decision::BudgetRefusal,
            weights_loaded: false,
            stored: false,
            surface: String::new(),
        };
    }
    residual.release(LEADING_PARAMETERS);
    Step {
        decision: Decision::Proposal,
        weights_loaded: false,
        stored: false,
        surface: String::new(),
    }
}

fn seed_ledger() -> Ledger {
    let mut skeletons = BTreeMap::new();
    skeletons.insert(
        "oak".to_string(),
        Skeleton { entity: "oak".into(), context: "dawn".into(), relation: "is".into(), outcome: "hot".into() },
    );
    skeletons.insert(
        "kettle".to_string(),
        Skeleton { entity: "kettle".into(), context: String::new(), relation: "is".into(), outcome: "shut".into() },
    );
    Ledger { skeletons }
}

fn render(skeleton: &Skeleton) -> String {
    if skeleton.relation == "is" && skeleton.outcome.contains('+') {
        let mut parts = skeleton.outcome.split('+');
        let left = parts.next().unwrap_or("");
        let right = parts.next().unwrap_or("");
        return format!("{} is {left} and {right}", skeleton.entity);
    }
    if skeleton.relation == "is" {
        return format!("{} is {}", skeleton.entity, skeleton.outcome);
    }
    if skeleton.relation == "is not" {
        return format!("{} is not {}", skeleton.entity, skeleton.outcome);
    }
    if let Some((first, second)) = skeleton.relation.split_once('+') {
        let mut outcomes = skeleton.outcome.split('/');
        let mid = outcomes.next().unwrap_or("");
        let last = outcomes.next().unwrap_or("");
        let mut text = format!("{} {first} {mid} {second} {last}", skeleton.entity);
        if !skeleton.context.is_empty() {
            text.push_str(" at ");
            text.push_str(&skeleton.context);
        }
        return text;
    }
    let mut text = format!("{} {} {}", skeleton.entity, skeleton.relation, skeleton.outcome);
    if !skeleton.context.is_empty() {
        text.push_str(" at ");
        text.push_str(&skeleton.context);
    }
    text
}

fn parse(sentence: &str) -> Option<Skeleton> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let entity = |word: &str| matches!(word, "oak" | "kettle" | "river" | "bell" | "lamp");
    let attr = |word: &str| matches!(word, "hot" | "cold" | "open" | "shut");
    let rel = |word: &str| matches!(word, "holds" | "blocks" | "follows");
    let ctx = |word: &str| matches!(word, "dawn" | "frost" | "storm" | "market");
    match words.as_slice() {
        ["what", "is", e] if entity(e) => Some(Skeleton {
            entity: (*e).into(),
            context: String::new(),
            relation: "query".into(),
            outcome: String::new(),
        }),
        [e, "is", "not", a] if entity(e) && attr(a) => Some(Skeleton {
            entity: (*e).into(),
            context: String::new(),
            relation: "is not".into(),
            outcome: (*a).into(),
        }),
        [e, "is", a, "and", b] if entity(e) && attr(a) && attr(b) && a != b => Some(Skeleton {
            entity: (*e).into(),
            context: String::new(),
            relation: "is".into(),
            outcome: format!("{a}+{b}"),
        }),
        [e, "is", a] if entity(e) && attr(a) => Some(Skeleton {
            entity: (*e).into(),
            context: String::new(),
            relation: "is".into(),
            outcome: (*a).into(),
        }),
        [e, r1, mid, r2, last, "at", c] if entity(e) && rel(r1) && entity(mid) && rel(r2) && entity(last) && ctx(c) && e != mid && mid != last => {
            Some(Skeleton {
                entity: (*e).into(),
                context: (*c).into(),
                relation: format!("{r1}+{r2}"),
                outcome: format!("{mid}/{last}"),
            })
        }
        [e, r, other, "at", c] if entity(e) && rel(r) && entity(other) && ctx(c) && e != other => Some(Skeleton {
            entity: (*e).into(),
            context: (*c).into(),
            relation: (*r).into(),
            outcome: (*other).into(),
        }),
        [e, r, other] if entity(e) && rel(r) && entity(other) && e != other => Some(Skeleton {
            entity: (*e).into(),
            context: String::new(),
            relation: (*r).into(),
            outcome: (*other).into(),
        }),
        _ => None,
    }
}

fn in_grammar() -> Vec<String> {
    let entities = ["oak", "kettle", "river", "bell", "lamp"];
    let attrs = ["hot", "cold", "open", "shut"];
    let rels = ["holds", "blocks", "follows"];
    let contexts = ["dawn", "frost", "storm", "market"];
    let mut sentences = Vec::new();
    for entity in entities {
        for attr in attrs {
            sentences.push(format!("{entity} is {attr}"));
            sentences.push(format!("{entity} is not {attr}"));
        }
        sentences.push(format!("{entity} is hot and shut"));
        sentences.push(format!("what is {entity}"));
    }
    for (index, entity) in entities.iter().enumerate() {
        let other = entities[(index + 1) % entities.len()];
        let third = entities[(index + 2) % entities.len()];
        for rel in rels {
            sentences.push(format!("{entity} {rel} {other}"));
            for ctx in contexts {
                sentences.push(format!("{entity} {rel} {other} at {ctx}"));
            }
        }
        sentences.push(format!("{entity} holds {other} follows {third} at market"));
    }
    sentences
}

fn out_of_grammar() -> Vec<String> {
    vec![
        "dragon is hot".into(),
        "please describe oak".into(),
        "oak seems hot".into(),
        "the market is loud today".into(),
    ]
}

fn skeleton_has_no_surface() -> bool {
    let ledger = seed_ledger();
    let oak = ledger.get("oak").unwrap();
    let rendered = render(oak);
    let stored = serde_json::to_string(oak).unwrap_or_default();
    rendered == "oak is hot" && !stored.contains("oak is hot") && stored.contains("\"outcome\":\"hot\"")
}

impl Ledger {
    fn get(&self, entity: &str) -> Option<&Skeleton> {
        self.skeletons.get(entity)
    }
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recognized_query_rebuilds_the_surface_and_loads_no_weights() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let step = serve(&LibrarianBrain, "what is oak", &ledger, &mut residual);
        assert_eq!(step.decision, Decision::Reconstructed);
        assert_eq!(step.surface, "oak is hot");
        assert!(!step.weights_loaded);
        assert!(!step.stored);
        assert_eq!(residual.active(), 0);
        assert!(skeleton_has_no_surface());
        let novel = serve(&LibrarianBrain, "what is bell", &ledger, &mut residual);
        assert_eq!(novel.decision, Decision::Missing);
        assert!(!novel.weights_loaded);
    }

    #[test]
    fn a_sentence_longer_than_the_reader_is_still_weight_free() {
        let sentence = "oak holds kettle follows river at market";
        assert!(sentence.len() > 32);
        let parsed = parse(sentence).unwrap();
        assert_eq!(render(&parsed), sentence);
        let mut residual = ActiveResidual::new(200_000);
        let step = serve(&DoctorBrain, sentence, &seed_ledger(), &mut residual);
        assert_eq!(step.decision, Decision::Recognized);
        assert!(!step.weights_loaded);
        assert_eq!(residual.peak(), 0);
    }

    #[test]
    fn an_unknown_sentence_is_a_proposal_when_the_budget_fits_and_a_refusal_when_it_does_not() {
        let ledger = seed_ledger();
        let mut wide = ActiveResidual::new(200_000);
        let fit = serve(&LibrarianBrain, "dragon is hot", &ledger, &mut wide);
        assert_eq!(fit.decision, Decision::Proposal);
        assert!(!fit.stored);
        assert!(!fit.weights_loaded);
        assert_eq!(wide.peak(), LEADING_PARAMETERS);
        assert_eq!(wide.active(), 0);
        let mut tight = ActiveResidual::new(50_000);
        let refused = serve(&LibrarianBrain, "dragon is hot", &ledger, &mut tight);
        assert_eq!(refused.decision, Decision::BudgetRefusal);
        assert_eq!(tight.active(), 0);
        assert!(!tight.went_negative());
        assert!(tight.refused() >= 1);
    }

    #[test]
    fn both_brains_read_one_skeleton_and_a_candidate_does_not_promote() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let left = serve(&LibrarianBrain, "what is oak", &ledger, &mut residual);
        let right = serve(&DoctorBrain, "what is oak", &ledger, &mut residual);
        assert_eq!(left.surface, right.surface);
        assert_eq!(LibrarianBrain.required_specialists(), vec!["language"]);
        assert_eq!(DoctorBrain.required_specialists(), vec!["language"]);
        let ready = Promotion {
            compositional_better: true,
            active_within_baseline: true,
            no_regression: true,
            residual_ok: true,
            refusal_preserved: true,
        };
        assert!(ready.promoted());
        let this_run = Promotion {
            compositional_better: false,
            active_within_baseline: true,
            no_regression: false,
            residual_ok: true,
            refusal_preserved: true,
        };
        assert!(!this_run.promoted());
    }

    #[test]
    fn the_harness_does_not_replace_the_locked_reader() {
        let dir = std::env::temp_dir().join(format!("maslow_v0102_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_v0947_reader.safetensors"), b"leading-reader").unwrap();
        run(&dir).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_v0947_reader.safetensors")).unwrap(), b"leading-reader");
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["promoted"], false);
        assert_eq!(saved["leading_reader"], LEADING_READER);
        assert_eq!(saved["recognized_weight_loads"], 0);
        assert_eq!(saved["weights_loaded"], 0);
        assert_eq!(saved["ood_stored"], 0);
        assert_eq!(saved["locked_reader_touched"], false);
        assert_eq!(saved["residual_negative"], false);
        assert!(saved["compositional_total"].as_u64().unwrap() > 0);
        assert_eq!(saved["compositional_weight_free"], saved["compositional_total"]);
        assert!(saved["length_over_32_total"].as_u64().unwrap() > 0);
        assert_eq!(saved["length_over_32_weight_free"], saved["length_over_32_total"]);
        assert!(saved["refusals_under_budget"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
