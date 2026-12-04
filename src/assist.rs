//! v0.10.58 measures whether a reading preserves the sentence's own fields.
//! The correction is one frame. It is not a table of sentences.
//! A closed-class label is not admitted. A pointed token is not admitted.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::path::Path;

const MEMORY: &str = "maslow_v0158.json";

#[derive(Clone, PartialEq, Eq)]
struct Fields {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Reading {
    sentence: String,
    closed: Fields,
    pointed: Fields,
    frame: Option<Fields>,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0158_assist");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("assist"), &root.join("assist"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== ASSIST v0.10.58 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "assist-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the assist read held.") { bail!("assist read did not hold") }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "assist-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the assist reload held.") { bail!("assist reload opened the reader") }
    println!("PASS: the assist protocol held. A closed-class label is not the original field.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let sentences = load_lines(&dir.join("assist").join("sentences.txt"))?;
    if !interface_is_general() { bail!("the correction named a sentence") }
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader was not the locked one") }
    let mut readings = Vec::new();
    for sentence in &sentences {
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        let closed_reading = model.read(sentence)?;
        let pointed = model.point(sentence)?;
        if closed_reading.parameters != LEADING_PARAMETERS { bail!("a reading changed the parameter count") }
        readings.push(Reading {
            sentence: sentence.clone(),
            closed: Fields { entity: closed_reading.entity, context: closed_reading.context, relation: closed_reading.relation, outcome: closed_reading.outcome },
            pointed: Fields { entity: pointed.entity, context: pointed.context, relation: pointed.relation, outcome: pointed.outcome },
            frame: frame(sentence),
        });
    }
    let forwards = model.forwards();
    if forwards == 0 { bail!("the reader did not run") }
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 { bail!("the reader stayed resident") }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let mut session = Session::blank();
    let mut accepted = 0usize;
    let mut closed_lines = Vec::new();
    let mut pointed_lines = Vec::new();
    for reading in &readings {
        if let Some(original) = &reading.frame {
            if reading.closed == *original { accepted += 1; }
            retain(&mut session, &reading.sentence, original)?;
            if reading.closed != *original { keep_proposal(&mut session, &reading.closed)?; }
        } else {
            keep_proposal(&mut session, &reading.closed)?;
        }
        closed_lines.push(format!("{} -> {}", reading.sentence, show(&reading.closed)));
        pointed_lines.push(format!("{} -> {}", reading.sentence, show(&reading.pointed)));
    }
    let gold = load_gold(&dir.join("assist").join("score.txt"))?;
    let scored = score(&readings, &gold)?;
    if scored.changed { bail!("a neural field replaced an original field") }
    if !proposals_are_unwitnessed(&session) { bail!("a proposal was a witness") }
    session.save(&dir.join(MEMORY))?;
    println!("sentences {}. frame {}. open {}.", readings.len(), scored.frame, scored.open);
    println!("structural frame {}/{}. structural open {}/{}.", scored.structural_frame, scored.frame, scored.structural_open, scored.open);
    println!("closed-class {}/{}. closed-class preserved {}/{}. closed-class contribution {} admitted false.", scored.closed, readings.len(), scored.closed_preserved, scored.frame, scored.closed_contribution);
    println!("pointed {}/{}. pointed contribution {} admitted false. candidate parameters added 0. added to the reader false.", scored.pointed, readings.len(), scored.pointed_contribution);
    println!("correction restored the original fields true. neural changed a retained field false. sentence table false.");
    println!("proposal witnesses 0. neural accepted {accepted}. checkpoint loads 1. readings {}. neural forwards {forwards}. parameters {LEADING_PARAMETERS}.", readings.len());
    println!("closed {}", closed_lines.join(" || "));
    println!("pointed {}", pointed_lines.join(" || "));
    println!("PASS: the assist read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() { bail!("the checkpoint was still available") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let sentences = load_lines(&dir.join("assist").join("sentences.txt"))?;
    let mut frame_retained = 0usize;
    for sentence in &sentences {
        match frame(sentence) {
            Some(fields) => {
                if session.live_witnesses(&fields.entity, &fields.context, &fields.relation, &fields.outcome) < 2 || session.standing(&fields.entity, &fields.context, &fields.relation, &fields.outcome) != Some("consistent") {
                    bail!("a frame fact was not retained");
                }
                let recalled = session.ask(sentence).ok_or_else(|| anyhow::anyhow!("a frame sentence was not recalled"))?;
                if recalled.weights_loaded || recalled.decision != "reconstructed" { bail!("restart loaded weights or missed the sentence") }
                frame_retained += 1;
            }
            None => {
                if let Some(found) = session.ask(sentence) {
                    if found.decision == "reconstructed" { bail!("an open sentence was recalled as verified") }
                }
            }
        }
    }
    if frame_retained == 0 || !proposals_are_unwitnessed(&session) { bail!("reload did not keep the separation") }
    println!("=== ASSIST RELOAD v0.10.58 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("frame retained {frame_retained}. open retained 0. proposal witnesses 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the assist reload held.");
    Ok(())
}

fn frame(sentence: &str) -> Option<Fields> {
    let parts: Vec<&str> = sentence.split_whitespace().collect();
    match parts.as_slice() {
        [entity, "is", "not", outcome, "at", context] => Some(fields(entity, context, "is not", outcome)),
        [entity, "is", outcome, "at", context] => Some(fields(entity, context, "is", outcome)),
        _ => None,
    }
}

fn fields(entity: &str, context: &str, relation: &str, outcome: &str) -> Fields {
    Fields { entity: entity.to_string(), context: context.to_string(), relation: relation.to_string(), outcome: outcome.to_string() }
}

fn interface_is_general() -> bool {
    let held = format!("{} is {} at {}", "pebble", "warm", "tide");
    let denied = format!("{} is not {} at {}", "pebble", "warm", "tide");
    let open = format!("the {} at {} is {}", "pebble", "tide", "warm");
    let Some(held) = frame(&held) else { return false };
    let Some(denied) = frame(&denied) else { return false };
    held.entity == "pebble" && held.context == "tide" && held.relation == "is" && held.outcome == "warm"
        && denied.relation == "is not" && denied.outcome == "warm" && frame(&open).is_none()
}

fn retain(session: &mut Session, sentence: &str, fields: &Fields) -> Result<()> {
    let claim = BoundClaim { entity: fields.entity.clone(), context: fields.context.clone(), relation: fields.relation.clone(), outcome: fields.outcome.clone() };
    let again = BoundClaim { entity: fields.entity.clone(), context: fields.context.clone(), relation: fields.relation.clone(), outcome: fields.outcome.clone() };
    let first = format!("{sentence}\n");
    let second = format!("copy\n{sentence}\n");
    let Some(first_key) = session.note_bound(first.as_bytes(), &[claim]) else { bail!("the original fields were not stored") };
    let Some(second_key) = session.note_bound(second.as_bytes(), &[again]) else { bail!("the second document was not a new source") };
    if first_key == second_key { bail!("one document counted twice") }
    if session.live_witnesses(&fields.entity, &fields.context, &fields.relation, &fields.outcome) < 2 { bail!("two documents were not two witnesses") }
    Ok(())
}

fn keep_proposal(session: &mut Session, fields: &Fields) -> Result<()> {
    if session.standing(&fields.entity, &fields.context, &fields.relation, &fields.outcome).is_some() { return Ok(()) }
    if !session.admit_proposal(&fields.entity, &fields.context, &fields.relation, &fields.outcome, "neural") { bail!("the proposal was not preserved") }
    if !session.note_alias(&fields.entity, &fields.context, &fields.relation, &fields.outcome, "mark proposal") { bail!("the proposal was not marked") }
    if session.live_witnesses(&fields.entity, &fields.context, &fields.relation, &fields.outcome) != 0 { bail!("the proposal was a witness") }
    Ok(())
}

struct Scored {
    frame: usize,
    open: usize,
    structural_frame: usize,
    structural_open: usize,
    closed: usize,
    closed_preserved: usize,
    closed_contribution: usize,
    pointed: usize,
    pointed_contribution: usize,
    changed: bool,
}

fn score(readings: &[Reading], gold: &BTreeMap<String, Fields>) -> Result<Scored> {
    let mut scored = Scored { frame: 0, open: 0, structural_frame: 0, structural_open: 0, closed: 0, closed_preserved: 0, closed_contribution: 0, pointed: 0, pointed_contribution: 0, changed: false };
    if readings.len() != gold.len() { bail!("the score file does not cover the sentences") }
    for reading in readings {
        let Some(expected) = gold.get(&reading.sentence) else { bail!("a sentence was not scored") };
        let hit = |fields: &Fields| fields == expected;
        match &reading.frame {
            Some(original) => {
                scored.frame += 1;
                if *original != *expected { bail!("the frame did not preserve the scored fields") }
                scored.structural_frame += 1;
                if hit(&reading.closed) { scored.closed += 1; scored.closed_preserved += 1; }
                if reading.closed != *original && hit(&reading.closed) { scored.changed = true; }
                if hit(&reading.pointed) { scored.pointed += 1; }
            }
            None => {
                scored.open += 1;
                if hit(&reading.closed) { scored.closed += 1; scored.closed_contribution += 1; }
                if hit(&reading.pointed) { scored.pointed += 1; scored.pointed_contribution += 1; }
            }
        }
    }
    if scored.frame == 0 || scored.open == 0 { bail!("the comparison had no open sentence") }
    Ok(scored)
}

fn show(fields: &Fields) -> String {
    let part = |text: &str| if text.is_empty() { "-".to_string() } else { text.to_string() };
    format!("{}|{}|{}|{}", part(&fields.entity), part(&fields.context), part(&fields.relation), part(&fields.outcome))
}

fn proposals_are_unwitnessed(session: &Session) -> bool {
    session.facts().into_iter().filter(|fact| session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|line| line == "mark proposal")).all(|fact| fact.4 == "unverified" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) == 0)
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        lines.push(line.to_string());
    }
    if lines.is_empty() { bail!("there were no sentences") }
    Ok(lines)
}

fn load_gold(path: &Path) -> Result<BTreeMap<String, Fields>> {
    let mut gold = BTreeMap::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.split('\t');
        let Some(sentence) = parts.next() else { bail!("a score line was empty") };
        let Some(entity) = parts.next() else { bail!("a score line had no entity") };
        let Some(context) = parts.next() else { bail!("a score line had no context") };
        let Some(relation) = parts.next() else { bail!("a score line had no relation") };
        let Some(outcome) = parts.next() else { bail!("a score line had no outcome") };
        if parts.next().is_some() { bail!("a score line had an extra field") }
        if gold.insert(sentence.to_string(), fields(entity, context, relation, outcome)).is_some() { bail!("a sentence was scored twice") }
    }
    Ok(gold)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() { copy_tree(&entry.path(), &target)?; } else { std::fs::copy(entry.path(), target)?; }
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
    use super::{read, reload};
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn a_frame_keeps_the_original_fields_and_a_reading_does_not_replace_them() {
        let root = std::env::temp_dir().join(format!("maslow_v0158_assist_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("assist").as_path(), &root.join("assist")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
