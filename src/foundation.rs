//! v0.10.4 foundation harness.
//! Context chooses the fact. Two facts about one entity stay two facts.
//! The 70,235 peak is a reservation, not a loaded reader.

use crate::brains::{BrainFramework, DoctorBrain, LibrarianBrain};
use crate::gate::ActiveResidual;
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

pub const LEADING_READER: &str = "v0.9.4.7";
pub const LEADING_PARAMETERS: usize = 70_235;
const WIDE_BUDGET: usize = 200_000;
const TIGHT_BUDGET: usize = 50_000;
const CANONICAL_TOTAL: usize = 3_705;
const REPORT: &str = "maslow_v0104_foundation.json";
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];
const ENTITIES: [&str; 5] = ["oak", "kettle", "river", "bell", "lamp"];
const ATTRS: [&str; 4] = ["hot", "cold", "open", "shut"];
const RELS: [&str; 3] = ["holds", "blocks", "follows"];
const CONTEXTS: [&str; 4] = ["dawn", "frost", "storm", "market"];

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
    Qualified,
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
    skeletons: Vec<Skeleton>,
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
    retrieval_by_context: bool,
    ood_proposals: u32,
    ood_stored: u32,
    refusals_under_budget: u32,
    budget_requests: u32,
    peak_active_parameters: usize,
    parameter_peak_is: &'static str,
    reader_loaded: bool,
    wide_budget: usize,
    tight_budget: usize,
    residual_negative: bool,
    locked_reader_touched: bool,
    weights_loaded: u64,
    facts_stored_from_proposals: u32,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let ledger = seed_ledger();
    let mut wide = ActiveResidual::new(WIDE_BUDGET);
    let mut tight = ActiveResidual::new(TIGHT_BUDGET);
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

    let specs = canonical();
    let sentences_unique = {
        let set: BTreeSet<&str> = specs.iter().map(|spec| spec.sentence.as_str()).collect();
        set.len() == specs.len()
    };
    let specs_match = specs.len() == CANONICAL_TOTAL
        && specs.len() == pattern_total()
        && sentences_unique
        && specs.iter().all(|spec| parse(&spec.sentence) == Some(spec.skeleton.clone()) && render(&spec.skeleton) == spec.sentence);
    for spec in &specs {
        compositional_total += 1;
        let step = serve(&librarian, &spec.sentence, &ledger, &mut wide);
        if step.weights_loaded {
            recognized_loads += 1;
            weights_loaded += 1;
        }
        if !step.weights_loaded && step.decision != Decision::Proposal && step.decision != Decision::BudgetRefusal {
            compositional_free += 1;
        }
        if spec.sentence.len() > 32 {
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
    let dawn = serve(&librarian, "what is oak at dawn", &ledger, &mut wide);
    let frost = serve(&librarian, "what is oak at frost", &ledger, &mut wide);
    let market = serve(&librarian, "what is oak at market", &ledger, &mut wide);
    let qualified = "oak is hot at dawn; oak is cold at frost";
    let retrieval_by_context = dawn.decision == Decision::Reconstructed
        && dawn.surface == "oak is hot at dawn"
        && frost.decision == Decision::Reconstructed
        && frost.surface == "oak is cold at frost"
        && lib_surface == qualified
        && lib_surface == doc_surface
        && market.decision == Decision::Missing
        && market.surface.is_empty()
        && !market.weights_loaded
        && !market.stored
        && distinct_oak_facts(&ledger);
    let cross = retrieval_by_context;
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
        && compositional_total == CANONICAL_TOTAL as u32
        && specs_match
        && compositional_free == compositional_total
        && length_total > 0
        && length_free == length_total
        && ood_proposals > 0
        && retrieval_by_context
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
        retrieval_by_context,
        ood_proposals,
        ood_stored,
        refusals_under_budget: refusals,
        budget_requests,
        peak_active_parameters: wide.peak(),
        parameter_peak_is: "reservation",
        reader_loaded: false,
        wide_budget: WIDE_BUDGET,
        tight_budget: TIGHT_BUDGET,
        residual_negative: wide.went_negative() || tight.went_negative(),
        locked_reader_touched: touched,
        weights_loaded,
        facts_stored_from_proposals: facts_from_proposals,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== FOUNDATION v0.10.4 ===");
    println!("Leading reader {LEADING_READER}. Parameters {LEADING_PARAMETERS}. This harness does not load it and does not replace it.");
    println!(
        "Canonical sentences {compositional_free}/{compositional_total} weight-free. The expected skeleton is not built by the parser. Length over 32 bytes {length_free}/{length_total}."
    );
    println!(
        "Out of grammar proposals {ood_proposals} stored {ood_stored}. Peak {LEADING_PARAMETERS} is a reservation, not a loaded model. Reader loaded: false."
    );
    println!(
        "Wide budget {WIDE_BUDGET} permits that reservation. Tight budget {TIGHT_BUDGET} refuses it. Refusals {refusals}/{budget_requests}. Residual negative: {}.",
        report.residual_negative
    );
    println!("Reconstructed surface keeps context: {lib_surface}. Cross-brain: {cross}.");
    println!("  what is oak at dawn -> {}", dawn.surface);
    println!("  what is oak at frost -> {}", frost.surface);
    println!("  what is oak -> {lib_surface}");
    println!("  what is oak at market -> missing");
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
            let found = lookup(ledger, &skeleton.entity, &skeleton.context);
            let _ = brain.name();
            return match found.len() {
                0 => Step { decision: Decision::Missing, weights_loaded: false, stored: false, surface: String::new() },
                1 => Step { decision: Decision::Reconstructed, weights_loaded: false, stored: false, surface: render(found[0]) },
                _ => Step {
                    decision: Decision::Qualified,
                    weights_loaded: false,
                    stored: false,
                    surface: found.iter().map(|fact| render(fact)).collect::<Vec<_>>().join("; "),
                },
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
    Ledger {
        skeletons: vec![
            skeleton("oak", "dawn", "is", "hot"),
            skeleton("oak", "frost", "is", "cold"),
            skeleton("kettle", "", "is", "shut"),
        ],
    }
}

fn lookup<'a>(ledger: &'a Ledger, entity: &str, context: &str) -> Vec<&'a Skeleton> {
    let mut found: Vec<&Skeleton> = ledger
        .skeletons
        .iter()
        .filter(|fact| fact.entity == entity && fact.relation == "is" && (context.is_empty() || fact.context == context))
        .collect();
    found.sort_by(|left, right| (&left.context, &left.outcome).cmp(&(&right.context, &right.outcome)));
    found
}

fn distinct_oak_facts(ledger: &Ledger) -> bool {
    let oaks: Vec<&Skeleton> = ledger.skeletons.iter().filter(|fact| fact.entity == "oak").collect();
    oaks.len() == 2 && identity(oaks[0]) != identity(oaks[1])
}

fn identity(fact: &Skeleton) -> String {
    format!("{}|{}|{}|{}", fact.entity, fact.context, fact.relation, fact.outcome)
}

fn render(skeleton: &Skeleton) -> String {
    let core = if skeleton.relation == "query" {
        format!("what is {}", skeleton.entity)
    } else if skeleton.relation == "is" && skeleton.outcome.contains('+') {
        let (left, right) = skeleton.outcome.split_once('+').unwrap_or(("", ""));
        format!("{} is {left} and {right}", skeleton.entity)
    } else if skeleton.relation == "is" {
        format!("{} is {}", skeleton.entity, skeleton.outcome)
    } else if skeleton.relation == "is not" {
        format!("{} is not {}", skeleton.entity, skeleton.outcome)
    } else if let Some((first, second)) = skeleton.relation.split_once('+') {
        let (mid, last) = skeleton.outcome.split_once('/').unwrap_or(("", ""));
        format!("{} {first} {mid} {second} {last}", skeleton.entity)
    } else {
        format!("{} {} {}", skeleton.entity, skeleton.relation, skeleton.outcome)
    };
    if skeleton.context.is_empty() { core } else { format!("{core} at {}", skeleton.context) }
}

fn parse(sentence: &str) -> Option<Skeleton> {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let entity = |word: &str| ENTITIES.contains(&word);
    let attr = |word: &str| ATTRS.contains(&word);
    let rel = |word: &str| RELS.contains(&word);
    let ctx = |word: &str| CONTEXTS.contains(&word);
    match words.as_slice() {
        ["what", "is", e, "at", c] if entity(e) && ctx(c) => Some(skeleton(e, c, "query", "")),
        ["what", "is", e] if entity(e) => Some(skeleton(e, "", "query", "")),
        [e, "is", "not", a, "at", c] if entity(e) && attr(a) && ctx(c) => Some(skeleton(e, c, "is not", a)),
        [e, "is", "not", a] if entity(e) && attr(a) => Some(skeleton(e, "", "is not", a)),
        [e, "is", a, "and", b, "at", c] if entity(e) && attr(a) && attr(b) && a != b && ctx(c) => Some(skeleton(e, c, "is", &format!("{a}+{b}"))),
        [e, "is", a, "and", b] if entity(e) && attr(a) && attr(b) && a != b => Some(skeleton(e, "", "is", &format!("{a}+{b}"))),
        [e, "is", a, "at", c] if entity(e) && attr(a) && ctx(c) => Some(skeleton(e, c, "is", a)),
        [e, "is", a] if entity(e) && attr(a) => Some(skeleton(e, "", "is", a)),
        [e, r1, mid, r2, last, "at", c] if entity(e) && rel(r1) && entity(mid) && rel(r2) && entity(last) && ctx(c) && e != mid && mid != last => {
            Some(skeleton(e, c, &format!("{r1}+{r2}"), &format!("{mid}/{last}")))
        }
        [e, r, other, "at", c] if entity(e) && rel(r) && entity(other) && ctx(c) && e != other => Some(skeleton(e, c, r, other)),
        [e, r, other] if entity(e) && rel(r) && entity(other) && e != other => Some(skeleton(e, "", r, other)),
        _ => None,
    }
}

fn skeleton(entity: &str, context: &str, relation: &str, outcome: &str) -> Skeleton {
    Skeleton { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() }
}

struct Spec {
    sentence: String,
    skeleton: Skeleton,
}

fn canonical() -> Vec<Spec> {
    let mut specs = Vec::with_capacity(CANONICAL_TOTAL);
    for entity in ENTITIES {
        specs.push(Spec { sentence: format!("what is {entity}"), skeleton: skeleton(entity, "", "query", "") });
        for ctx in CONTEXTS {
            specs.push(Spec { sentence: format!("what is {entity} at {ctx}"), skeleton: skeleton(entity, ctx, "query", "") });
        }
        for attr in ATTRS {
            specs.push(Spec { sentence: format!("{entity} is {attr}"), skeleton: skeleton(entity, "", "is", attr) });
            specs.push(Spec { sentence: format!("{entity} is not {attr}"), skeleton: skeleton(entity, "", "is not", attr) });
            for ctx in CONTEXTS {
                specs.push(Spec { sentence: format!("{entity} is {attr} at {ctx}"), skeleton: skeleton(entity, ctx, "is", attr) });
                specs.push(Spec { sentence: format!("{entity} is not {attr} at {ctx}"), skeleton: skeleton(entity, ctx, "is not", attr) });
            }
        }
        for left in ATTRS {
            for right in ATTRS {
                if left == right {
                    continue;
                }
                specs.push(Spec {
                    sentence: format!("{entity} is {left} and {right}"),
                    skeleton: skeleton(entity, "", "is", &format!("{left}+{right}")),
                });
                for ctx in CONTEXTS {
                    specs.push(Spec {
                        sentence: format!("{entity} is {left} and {right} at {ctx}"),
                        skeleton: skeleton(entity, ctx, "is", &format!("{left}+{right}")),
                    });
                }
            }
        }
        for other in ENTITIES {
            if other == entity {
                continue;
            }
            for rel in RELS {
                specs.push(Spec { sentence: format!("{entity} {rel} {other}"), skeleton: skeleton(entity, "", rel, other) });
                for ctx in CONTEXTS {
                    specs.push(Spec { sentence: format!("{entity} {rel} {other} at {ctx}"), skeleton: skeleton(entity, ctx, rel, other) });
                }
            }
            for last in ENTITIES {
                if last == other {
                    continue;
                }
                for first in RELS {
                    for second in RELS {
                        for ctx in CONTEXTS {
                            specs.push(Spec {
                                sentence: format!("{entity} {first} {other} {second} {last} at {ctx}"),
                                skeleton: skeleton(entity, ctx, &format!("{first}+{second}"), &format!("{other}/{last}")),
                            });
                        }
                    }
                }
            }
        }
    }
    specs
}

fn pattern_total() -> usize {
    let entities = ENTITIES.len();
    let attrs = ATTRS.len();
    let rels = RELS.len();
    let contexts = CONTEXTS.len();
    let queries = entities;
    let situated = entities * contexts;
    let positive = entities * attrs;
    let positive_at = positive * contexts;
    let negated = entities * attrs;
    let negated_at = negated * contexts;
    let compound = entities * attrs * (attrs - 1);
    let compound_at = compound * contexts;
    let simple = entities * (entities - 1) * rels;
    let contextual = simple * contexts;
    let chained = entities * rels * (entities - 1) * rels * (entities - 1) * contexts;
    queries + situated + positive + positive_at + negated + negated_at + compound + compound_at + simple + contextual + chained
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
    let oak = ledger.skeletons.iter().find(|fact| fact.entity == "oak" && fact.context == "dawn").unwrap();
    let rendered = render(oak);
    let stored = serde_json::to_string(oak).unwrap_or_default();
    rendered == "oak is hot at dawn" && !stored.contains("oak is hot at dawn") && stored.contains("\"context\":\"dawn\"") && stored.contains("\"outcome\":\"hot\"")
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
        let step = serve(&LibrarianBrain, "what is kettle", &ledger, &mut residual);
        assert_eq!(step.decision, Decision::Reconstructed);
        assert_eq!(step.surface, "kettle is shut");
        assert!(!step.weights_loaded);
        assert!(!step.stored);
        assert_eq!(residual.active(), 0);
        assert!(skeleton_has_no_surface());
        let novel = serve(&LibrarianBrain, "what is bell", &ledger, &mut residual);
        assert_eq!(novel.decision, Decision::Missing);
        assert!(!novel.weights_loaded);
    }

    #[test]
    fn context_chooses_the_fact_and_two_facts_are_not_collapsed() {
        let ledger = seed_ledger();
        let mut residual = ActiveResidual::new(200_000);
        let dawn = serve(&LibrarianBrain, "what is oak at dawn", &ledger, &mut residual);
        let frost = serve(&LibrarianBrain, "what is oak at frost", &ledger, &mut residual);
        let both = serve(&LibrarianBrain, "what is oak", &ledger, &mut residual);
        let market = serve(&DoctorBrain, "what is oak at market", &ledger, &mut residual);
        assert_eq!(dawn.surface, "oak is hot at dawn");
        assert_eq!(frost.surface, "oak is cold at frost");
        assert_eq!(both.decision, Decision::Qualified);
        assert_eq!(both.surface, "oak is hot at dawn; oak is cold at frost");
        assert_eq!(market.decision, Decision::Missing);
        assert!(market.surface.is_empty());
        assert!(!market.weights_loaded);
        assert!(!market.stored);
        assert_eq!(residual.peak(), 0);
        let mut same_context = seed_ledger();
        same_context.skeletons.push(skeleton("oak", "dawn", "is", "open"));
        let both_at_dawn = serve(&LibrarianBrain, "what is oak at dawn", &same_context, &mut residual);
        assert_eq!(both_at_dawn.surface, "oak is hot at dawn; oak is open at dawn");
    }

    #[test]
    fn a_stored_context_is_part_of_the_sentence() {
        assert_eq!(parse("oak is hot at dawn"), Some(skeleton("oak", "dawn", "is", "hot")));
        assert_eq!(render(&skeleton("oak", "dawn", "is", "hot")), "oak is hot at dawn");
        assert_eq!(parse("oak is not hot at dawn"), Some(skeleton("oak", "dawn", "is not", "hot")));
        assert_eq!(render(&skeleton("oak", "dawn", "is not", "hot")), "oak is not hot at dawn");
        assert_eq!(parse("oak is hot and shut at dawn"), Some(skeleton("oak", "dawn", "is", "hot+shut")));
        assert_eq!(render(&skeleton("oak", "dawn", "is", "hot+shut")), "oak is hot and shut at dawn");
    }

    #[test]
    fn every_canonical_sentence_matches_a_skeleton_the_parser_did_not_build() {
        let specs = canonical();
        assert_eq!(pattern_total(), CANONICAL_TOTAL);
        assert_eq!(specs.len(), CANONICAL_TOTAL);
        let unique: BTreeSet<&str> = specs.iter().map(|spec| spec.sentence.as_str()).collect();
        assert_eq!(unique.len(), CANONICAL_TOTAL);
        for spec in specs {
            assert_eq!(parse(&spec.sentence), Some(spec.skeleton.clone()));
            assert_eq!(render(&spec.skeleton), spec.sentence);
        }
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
        assert_eq!(left.surface, "oak is hot at dawn; oak is cold at frost");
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
        assert_eq!(saved["parameter_peak_is"], "reservation");
        assert_eq!(saved["reader_loaded"], false);
        assert_eq!(saved["retrieval_by_context"], true);
        assert_eq!(saved["wide_budget"], WIDE_BUDGET);
        assert_eq!(saved["tight_budget"], TIGHT_BUDGET);
        assert_eq!(saved["compositional_weight_free"], saved["compositional_total"]);
        assert!(saved["length_over_32_total"].as_u64().unwrap() > 0);
        assert_eq!(saved["length_over_32_weight_free"], saved["length_over_32_total"]);
        assert!(saved["refusals_under_budget"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
