//! v0.10.31 acquisition cycle.
//! One turn tries structure first. A miss may open the reader if the gate allows it.
//! A correction is supplied. It is not taken from the reader. A corrected sentence replays without another open.
//! apply looks up one grammatical shape. It does not walk the catalog.

use crate::compiler::trace_split;
use crate::consolidate::Index;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Exposure, Ground};
use crate::measure;
use crate::unify::{self, Step};
use anyhow::Result;
use std::path::{Path, PathBuf};

const FILE: &str = "maslow_cycle_lexicon.txt";
const OPEN_COST: u64 = 4_000;
const NEURAL: [(&str, &str, &str); 3] = [
    ("is the lamp not hot", "lamp", "hot"),
    ("is the pine not warm", "pine", "warm"),
    ("is the ember not red", "ember", "red"),
];

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
    let mut ground = prepared();
    let mut index = Index::from_ground(&ground);
    let facts = ground.facts();
    let mut gate = MaslowGate::new(1_000 + OPEN_COST * NEURAL.len() as u64);
    println!("=== CYCLE v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Seed {seed}.");
    println!("One turn. Structure first. A correction is supplied, not discovered. apply looks up one shape.");
    let mut opens = 0u64;
    let mut forwards = 0u64;
    let mut held = true;
    let known = turn(&mut gate, &ordinary, reader, &ground, &index, "what is lamp at dawn")?;
    let denied = turn(&mut gate, &ordinary, reader, &ground, &index, "what is v00000 at dawn")?;
    let absent = turn(&mut gate, &ordinary, reader, &ground, &index, "what is lamp at frost")?;
    println!(
        "structural known {} contradicted {} missing {} opens {}.",
        known.step.path == "parser" && known.step.decision == "reconstructed" && known.step.surface == "lamp is hot at dawn" && !known.opened,
        denied.step.path == "parser" && denied.step.decision == "refused" && !denied.opened,
        absent.step.path == "parser" && absent.step.decision == "missing" && !absent.opened,
        opens
    );
    if known.opened || denied.opened || absent.opened || known.step.surface != "lamp is hot at dawn" || denied.step.decision != "refused" || absent.step.decision != "missing" {
        held = false;
    }
    let mut neural_stored = false;
    for (sentence, entity, outcome) in NEURAL {
        let read = turn(&mut gate, &ordinary, reader, &ground, &index, sentence)?;
        if read.opened {
            opens += 1;
            forwards += read.forwards;
        } else {
            held = false;
        }
        if read.active != 0 || read.stored || ground.held(sentence).is_some() {
            neural_stored = true;
            held = false;
        }
        println!("neural {sentence} -> {}/{} stored before correction false. active {}.", read.mode, read.polarity, read.active);
        if !accept(&mut ground, &mut index, sentence, "question", "negative", entity, "", "query", outcome) {
            held = false;
        }
    }
    println!("neural opens {opens} forwards {forwards}. neural facts stored before correction: {neural_stored}. patterns {}.", index.len());
    println!("shape bucket {} catalog {}. This is a lookup, not a scan.", index.bucket(&ground, "is the coal not black"), index.len());
    let mut replay_opens = 0u64;
    for (sentence, _, _) in NEURAL {
        let again = turn(&mut gate, &ordinary, reader, &ground, &index, sentence)?;
        if again.opened {
            replay_opens += 1;
        }
        if again.step.path != "reading" || again.step.decision != "missing" {
            held = false;
        }
    }
    let equivalent = turn(&mut gate, &ordinary, reader, &ground, &index, "is the coal not black")?;
    if equivalent.opened {
        replay_opens += 1;
    }
    let frame = equivalent.step.path == "frame" && equivalent.step.mode == "question" && equivalent.step.polarity == "negative" && equivalent.step.entity == "coal" && equivalent.step.outcome == "black" && equivalent.step.decision == "missing";
    println!("replay opens {replay_opens}. equivalent frame {frame}.");
    if replay_opens != 0 || !frame || ground.facts() != facts {
        held = false;
    }
    let refused = turn(&mut gate, &ordinary, reader, &ground, &index, "the lamp hot is")?;
    println!("next open refused before load: {}. model opened: {}.", refused.refused, refused.loaded);
    if !refused.refused || refused.loaded || refused.opened || ground.facts() != facts {
        held = false;
    }
    ground.save(&dir.join(FILE))?;
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("cycle changed a preserved candidate");
    }
    if !held {
        anyhow::bail!("the cycle read did not hold");
    }
    let peak = measure::peak_rss_bytes().unwrap_or(0);
    println!("ledger bytes {}. peak rss {peak}. Peak rss is the process, not the pattern list.", std::fs::metadata(dir.join(FILE)).map(|meta| meta.len()).unwrap_or(0));
    println!("promoted: false.");
    println!("PASS: the cycle protocol held. A correction is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(FILE);
    if !path.is_file() {
        anyhow::bail!("the cycle lexicon is missing; run cycle first");
    }
    let ground = Ground::load(&path)?;
    let index = Index::from_ground(&ground);
    println!("=== CYCLE RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0. Patterns stored on disk: false.");
    let known = unify::serve_with(&ground, &index, "what is lamp at dawn");
    let denied = unify::serve_with(&ground, &index, "what is v00000 at dawn");
    let mut readings = 0usize;
    for (sentence, _, _) in NEURAL {
        let step = unify::serve_with(&ground, &index, sentence);
        if step.path == "reading" && step.decision == "missing" {
            readings += 1;
        }
    }
    let equivalent = unify::serve_with(&ground, &index, "is the coal not black");
    let frame = equivalent.path == "frame" && equivalent.entity == "coal" && equivalent.outcome == "black" && equivalent.decision == "missing";
    println!(
        "known {} contradicted {} readings {}/3 equivalent frame {frame}. shape bucket {} catalog {}.",
        known.decision == "reconstructed" && known.surface == "lamp is hot at dawn",
        denied.decision == "refused",
        readings,
        index.bucket(&ground, "is the coal not black"),
        index.len()
    );
    if known.surface != "lamp is hot at dawn" || denied.decision != "refused" || readings != NEURAL.len() || !frame {
        anyhow::bail!("the cycle lexicon did not survive");
    }
    println!("PASS: the cycle reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Turn {
    step: Step,
    opened: bool,
    refused: bool,
    loaded: bool,
    stored: bool,
    forwards: u64,
    mode: String,
    polarity: String,
    active: usize,
}

fn turn(gate: &mut MaslowGate, ordinary: &Path, readout: &Path, ground: &Ground, index: &Index, sentence: &str) -> Result<Turn> {
    let step = unify::serve_with(ground, index, sentence);
    if step.path != "neural" {
        return Ok(closed(step));
    }
    match open_reader(gate, ordinary, readout, sentence)? {
        Opened::Refused { loaded } => Ok(Turn {
            step,
            opened: false,
            refused: true,
            loaded,
            stored: false,
            forwards: 0,
            mode: String::new(),
            polarity: String::new(),
            active: gate.active_language_parameters(),
        }),
        Opened::Read { forward_count, mode, polarity, active } => Ok(Turn {
            step,
            opened: true,
            refused: false,
            loaded: true,
            stored: false,
            forwards: forward_count,
            mode,
            polarity,
            active,
        }),
    }
}

fn closed(step: Step) -> Turn {
    Turn {
        step,
        opened: false,
        refused: false,
        loaded: false,
        stored: false,
        forwards: 0,
        mode: String::new(),
        polarity: String::new(),
        active: 0,
    }
}

fn accept(ground: &mut Ground, index: &mut Index, sentence: &str, mode: &str, polarity: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> bool {
    ground.propose_reading(sentence, mode, polarity, entity, context, relation, outcome);
    ground.validate_reading(sentence, mode, polarity, entity, context, relation, outcome, "north");
    if ground.validate_reading(sentence, mode, polarity, entity, context, relation, outcome, "south") != "consistent" {
        return false;
    }
    index.observe(&Exposure {
        sentence: sentence.into(),
        mode: mode.into(),
        polarity: polarity.into(),
        entity: entity.into(),
        context: context.into(),
        relation: relation.into(),
        outcome: outcome.into(),
    });
    true
}

fn prepared() -> Ground {
    let mut ground = Ground::new();
    for word in ["lamp", "pine", "ember", "coal", "v00000"] {
        ground.name(word, "entity");
    }
    for word in ["hot", "cold", "warm", "red", "black"] {
        ground.name(word, "attribute");
    }
    for word in ["dawn", "frost"] {
        ground.name(word, "context");
    }
    ground.admit("lamp is hot at dawn", "north");
    ground.admit("lamp is hot at dawn", "south");
    ground.admit("v00000 is hot at dawn", "north");
    ground.admit("v00000 is hot at dawn", "south");
    ground.admit("v00000 is cold at dawn", "north");
    ground.admit("v00000 is cold at dawn", "south");
    ground
}

enum Opened {
    Read { forward_count: u64, mode: String, polarity: String, active: usize },
    Refused { loaded: bool },
}

fn open_reader(gate: &mut MaslowGate, ordinary: &Path, readout: &Path, sentence: &str) -> Result<Opened> {
    if gate.authorize_local_reader().is_err() {
        return Ok(Opened::Refused { loaded: false });
    }
    gate.begin_reader(readout, LEADING_PARAMETERS)?;
    let trace = match trace_split(ordinary, readout, sentence) {
        Ok(trace) => trace,
        Err(error) => {
            gate.release_language();
            return Err(error);
        }
    };
    if let Err(error) = gate.charge_reader_forward().and_then(|_| gate.charge_reader_forward()) {
        gate.release_language();
        return Err(error);
    }
    let last = trace.words.last();
    gate.release_language();
    Ok(Opened::Read {
        forward_count: trace.forwards,
        mode: last.map(|word| word.mode.clone()).unwrap_or_default(),
        polarity: last.map(|word| word.polarity.clone()).unwrap_or_default(),
        active: gate.active_language_parameters(),
    })
}

fn hierarchical(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut found = Vec::new();
    for seed in [9101u64, 9102, 9103, 9104] {
        let path = dir.join(format!("maslow_v1030b_compose_hierarchical_{seed}.safetensors"));
        if path.is_file() {
            found.push((seed, path));
        }
    }
    if found.is_empty() {
        anyhow::bail!("the hierarchical grammatical reader is missing; run transfer first");
    }
    Ok(found)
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
    use super::*;

    #[test]
    fn a_supplied_correction_replays_without_the_reader_and_a_tight_gate_does_not_load() {
        let mut ground = prepared();
        let mut index = Index::from_ground(&ground);
        let facts = ground.facts();
        let known = unify::serve_with(&ground, &index, "what is lamp at dawn");
        assert_eq!(known.path, "parser");
        assert_eq!(known.surface, "lamp is hot at dawn");
        assert_eq!(unify::serve_with(&ground, &index, "what is v00000 at dawn").decision, "refused");
        assert_eq!(unify::serve_with(&ground, &index, NEURAL[0].0).path, "neural");
        for (sentence, entity, outcome) in NEURAL {
            assert!(accept(&mut ground, &mut index, sentence, "question", "negative", entity, "", "query", outcome));
        }
        for (sentence, _, _) in NEURAL {
            let again = unify::serve_with(&ground, &index, sentence);
            assert_eq!(again.path, "reading");
            assert_eq!(again.decision, "missing");
        }
        let equivalent = unify::serve_with(&ground, &index, "is the coal not black");
        assert_eq!(equivalent.path, "frame");
        assert_eq!(equivalent.entity, "coal");
        assert_eq!(equivalent.outcome, "black");
        assert_eq!(ground.facts(), facts);
        let mut gate = MaslowGate::new(1_000);
        let refused = turn(&mut gate, Path::new("missing-backbone"), Path::new("missing-readout"), &ground, &index, "the lamp hot is").unwrap();
        assert!(refused.refused);
        assert!(!refused.loaded);
        assert!(!refused.opened);
        assert_eq!(gate.active_language_parameters(), 0);
        assert_eq!(index.len(), 1);
    }
}
