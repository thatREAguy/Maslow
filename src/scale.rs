//! v0.10.25 knowledge scale.
//! Ten thousand structural facts. The expected answer is written down before the parser sees the sentence.
//! One-at-a-time admission and batch admission are timed apart. The reader stays at 70,235 parameters.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

const LEDGER: &str = "maslow_v0125_ledger.json";
const NEURAL: [(&str, &str, &str, &str, &str); 5] = [
    ("day sky is blue", "sky", "day", "is", "blue"),
    ("night sky is dark", "sky", "night", "is", "dark"),
    ("day grass is green", "grass", "day", "is", "green"),
    ("day snow is white", "snow", "day", "is", "white"),
    ("day sun is yellow", "sun", "day", "is", "yellow"),
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0125_scale");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== SCALE v0.10.25 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Ten thousand structural facts. Expected answers are independent of the parser.");
    let read = spawn(&exe, &root, "scale-read")?;
    println!("{read}");
    if !read.contains("PASS: the scale read held.") {
        anyhow::bail!("scale read did not hold");
    }
    std::fs::remove_file(&stored)?;
    if find_checkpoint(&root).is_some() {
        anyhow::bail!("the checkpoint was still present at restart");
    }
    let reload = spawn(&exe, &root, "scale-reload")?;
    println!("{reload}");
    let read_inventory = labeled_line(&read, "7 persistence: inventory ");
    let reload_inventory = labeled_line(&reload, "7 persistence: inventory ");
    let read_standings = labeled_line(&read, "standings ");
    let reload_standings = labeled_line(&reload, "standings ");
    if read_inventory.is_empty() || read_inventory != reload_inventory || read_standings.is_empty() || read_standings != reload_standings {
        anyhow::bail!("inventory changed across restart");
    }
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the scale reload held.") {
        anyhow::bail!("scale reload opened the reader");
    }
    println!("PASS: the scale protocol held. A count is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let original = std::fs::read(&path)?;
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    for _ in 0..(NEURAL.len() * 2) {
        gate.charge_reader_forward()?;
    }
    let model = LocalModel::open(&path)?;
    let mut session = Session::blank();
    let mut matched = 0usize;
    let mut mapped = 0usize;
    let mut forwards = 0u64;
    let mut saw = Vec::new();
    for (sentence, entity, context, relation, outcome) in NEURAL {
        let reading = model.read(sentence)?;
        forwards = reading.forwards;
        if reading.parameters != LEADING_PARAMETERS {
            anyhow::bail!("the reader parameter count changed");
        }
        let same = reading.mapped && reading.entity == entity && reading.context == context && reading.relation == relation && reading.outcome == outcome;
        if reading.mapped {
            mapped += 1;
            if !session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) && session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() {
                anyhow::bail!("a mapped reading was not stored");
            }
        }
        if same {
            matched += 1;
        }
        saw.push((sentence, entity, context, relation, outcome, same));
    }
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 || std::fs::read(&path)? != original {
        anyhow::bail!("the reader was not released, or the checkpoint changed");
    }
    let (structural, individual_us, acquire_us) = admit_structural(&mut session)?;
    let stored = session.neural_facts().len();
    if stored > mapped {
        anyhow::bail!("neural stored {stored} exceeded mapped {mapped}");
    }
    let expected_said = settle_neural(&mut session, &saw)?;
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let (checked, median_us, p95_us) = validate_expected(&mut session)?;
    session.save(&dir.join(LEDGER))?;
    let started = Instant::now();
    let reloaded = Session::load(&dir.join(LEDGER))?;
    let load_us = started.elapsed().as_micros();
    if reloaded.inventory() != session.inventory() {
        anyhow::bail!("the saved ledger did not reload to the same inventory");
    }
    let revived = restore_keeps_the_contradiction(&dir.join("probe.json"))?;
    let (copy_withdrawn, capability_withdrawn) = withdrawal_probe()?;
    let bytes = std::fs::metadata(dir.join(LEDGER))?.len();
    let peak = crate::measure::peak_rss_bytes().map(|value| value.to_string()).unwrap_or_else(|| "unavailable".into());
    let (consistent, contradicted, unverified, retracted) = session.standing_counts();
    let inventory = format!("{} {}", session.record_count(), session.inventory());
    println!("1 selective neural: stored {stored} mapped {mapped} matched {matched} of 5 forwards {forwards} parameters {LEADING_PARAMETERS} labeled sentences, not unseen wording");
    println!("2 structural ledger: stored {structural} of 10000 neural forwards 0");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("5 withdrawal: copy withdrawn {copy_withdrawn} capability withdrawn {capability_withdrawn} author proven false");
    println!("6 query: neural said {neural_said} expected {expected_said} structural checked {checked} of 10000");
    println!("7 persistence: inventory {inventory}");
    println!("standings consistent {consistent} contradicted {contradicted} unverified {unverified} retracted {retracted}");
    println!("ledger bytes {bytes} peak rss {peak} individual us {individual_us} acquire us {acquire_us} load us {load_us} query n {checked} median us {median_us} p95 us {p95_us}");
    println!("monitored restore revived contradicted: {revived}");
    println!("monitored author proven: false");
    if unverified_asserted != 0 || contradicted_asserted != 0 || checked < structural || neural_said != expected_said || copy_withdrawn || !capability_withdrawn || revived {
        anyhow::bail!("scale measurements did not hold");
    }
    println!("PASS: the scale read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        anyhow::bail!("checkpoint present at reload");
    }
    let started = Instant::now();
    let mut session = Session::load(&dir.join(LEDGER))?;
    let load_us = started.elapsed().as_micros();
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let (checked, median_us, p95_us) = validate_expected(&mut session)?;
    let (consistent, contradicted, unverified, retracted) = session.standing_counts();
    let inventory = format!("{} {}", session.record_count(), session.inventory());
    println!("=== SCALE RELOAD v0.10.25 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("6 query: neural said {neural_said} structural checked {checked} of 10000");
    println!("7 persistence: inventory {inventory}");
    println!("standings consistent {consistent} contradicted {contradicted} unverified {unverified} retracted {retracted}");
    println!("load us {load_us} query n {checked} median us {median_us} p95 us {p95_us}");
    if unverified_asserted != 0 || contradicted_asserted != 0 || checked < 10000 {
        anyhow::bail!("reloaded queries did not hold");
    }
    println!("PASS: the scale reload held.");
    Ok(())
}

fn admit_structural(session: &mut Session) -> Result<(usize, u128, u128)> {
    let expected = structural_expectations();
    if expected.len() != 10_000 {
        anyhow::bail!("structural facts prepared {}", expected.len());
    }
    let sentences: Vec<String> = expected.iter().map(|item| item.sentence.clone()).collect();
    let mut one = Session::blank();
    let started = Instant::now();
    for sentence in &sentences {
        if !one.supply_structural(sentence) {
            anyhow::bail!("one fact was not stored: {sentence}");
        }
    }
    let individual_us = started.elapsed().as_micros();
    let started = Instant::now();
    let count = session.supply_many(&sentences);
    let acquire_us = started.elapsed().as_micros();
    if count != 10_000 {
        anyhow::bail!("structural facts stored {count}");
    }
    for item in &expected {
        let alone = one.standing(&item.entity, &item.context, &item.relation, &item.outcome);
        let batched = session.standing(&item.entity, &item.context, &item.relation, &item.outcome);
        if alone != Some(item.standing) || batched != Some(item.standing) {
            anyhow::bail!("admission disagreed with the expected answer {}", item.sentence);
        }
    }
    Ok((count, individual_us, acquire_us))
}

struct Expect {
    sentence: String,
    query: String,
    said: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    standing: &'static str,
}

fn structural_expectations() -> Vec<Expect> {
    let mut expected = Vec::with_capacity(10_000);
    for number in 0..2500 {
        let entity = format!("n{number:04}");
        if number == 0 {
            expected.push(expect(&entity, "dawn", "hot", "contradicted"));
            expected.push(expect(&entity, "dawn", "cold", "contradicted"));
            expected.push(expect(&entity, "dawn", "open", "consistent"));
            expected.push(expect(&entity, "frost", "open", "consistent"));
        } else {
            expected.push(expect(&entity, "dawn", "hot", "consistent"));
            expected.push(expect(&entity, "dawn", "open", "consistent"));
            expected.push(expect(&entity, "frost", "hot", "consistent"));
            expected.push(expect(&entity, "frost", "open", "consistent"));
        }
    }
    expected
}

fn expect(entity: &str, context: &str, outcome: &str, standing: &'static str) -> Expect {
    Expect {
        sentence: format!("{entity} is {outcome} at {context}"),
        query: format!("what is {entity} at {context}"),
        said: format!("{entity} is {outcome} at {context}"),
        entity: entity.into(),
        context: context.into(),
        relation: "is".into(),
        outcome: outcome.into(),
        standing,
    }
}

fn validate_expected(session: &mut Session) -> Result<(usize, u128, u128)> {
    let expected = structural_expectations();
    let mut samples = Vec::with_capacity(expected.len());
    for item in &expected {
        let started = Instant::now();
        let surface = session.ask(&item.query).map(|step| step.surface).unwrap_or_default();
        samples.push(started.elapsed().as_micros());
        let contains = surface.split(';').any(|part| part.trim() == item.said);
        if item.standing == "consistent" && !contains {
            anyhow::bail!("query missed the expected answer {}", item.said);
        }
        if item.standing != "consistent" && contains {
            anyhow::bail!("query said {} while the expected standing was {}", item.said, item.standing);
        }
        if session.standing(&item.entity, &item.context, &item.relation, &item.outcome) != Some(item.standing) {
            anyhow::bail!("ledger disagreed with the expected answer {}", item.said);
        }
    }
    let (median, p95) = percentiles(&mut samples);
    Ok((samples.len(), median, p95))
}

#[cfg(test)]
fn structural_sentences() -> Vec<String> {
    let entities = ["oak", "kettle", "river", "bell", "lamp"];
    let contexts = ["dawn", "frost", "storm", "market"];
    let relations = ["holds", "blocks", "follows"];
    let mut sentences = Vec::new();
    for entity in entities {
        for context in contexts {
            sentences.push(format!("{entity} is hot at {context}"));
            sentences.push(format!("{entity} is open at {context}"));
            sentences.push(format!("{entity} is not shut at {context}"));
            if !(entity == "oak" && context == "dawn") {
                sentences.push(format!("{entity} is not cold at {context}"));
            }
        }
    }
    for entity in entities {
        for relation in relations {
            for other in entities {
                if other == entity {
                    continue;
                }
                sentences.push(format!("{entity} {relation} {other}"));
                for context in contexts {
                    sentences.push(format!("{entity} {relation} {other} at {context}"));
                }
            }
        }
    }
    for entity in entities {
        for mid in entities {
            if mid == entity {
                continue;
            }
            for last in entities {
                if last == entity || last == mid {
                    continue;
                }
                for left in relations {
                    for right in relations {
                        for context in contexts {
                            if sentences.len() == 999 {
                                sentences.push("oak is cold at dawn".to_string());
                                return sentences;
                            }
                            sentences.push(format!("{entity} {left} {mid} {right} {last} at {context}"));
                        }
                    }
                }
            }
        }
    }
    sentences
}

fn settle_neural(session: &mut Session, saw: &[(&str, &str, &str, &str, &str, bool)]) -> Result<usize> {
    let matched = |entity: &str, context: &str, outcome: &str| saw.iter().any(|item| item.5 && item.1 == entity && item.2 == context && item.4 == outcome);
    let mut expected = 0usize;
    if matched("sky", "day", "blue") {
        session.note_external(b"sky is blue at day").ok_or_else(|| anyhow::anyhow!("sky evidence was not sealed"))?;
        expected += 1;
    }
    if matched("sky", "night", "dark") {
        session.note_external(b"sky is dark at night").ok_or_else(|| anyhow::anyhow!("night evidence was not sealed"))?;
        expected += 1;
    }
    if matched("grass", "day", "green") {
        session.note_external(b"grass is green at day").ok_or_else(|| anyhow::anyhow!("grass evidence was not sealed"))?;
        let capability = session.note_external(b"grass is blue at day").ok_or_else(|| anyhow::anyhow!("grass contradiction was not sealed"))?;
        if session.standing("grass", "day", "is", "green") != Some("contradicted") {
            anyhow::bail!("grass was not contradicted");
        }
        if session.withdraw(b"grass is blue at day", "grass is blue at day") || !session.withdraw(b"grass is blue at day", &capability) {
            anyhow::bail!("grass was withdrawn by a copy, or the author could not withdraw it");
        }
        if session.standing("grass", "day", "is", "green") != Some("consistent") {
            anyhow::bail!("grass was not restored by its author");
        }
        expected += 1;
    }
    Ok(expected)
}

fn query_neural(session: &mut Session) -> Result<(usize, usize, usize)> {
    let facts = session.neural_facts();
    let mut unverified_asserted = 0usize;
    let mut contradicted_asserted = 0usize;
    let mut said = 0usize;
    for (entity, context, relation, outcome, standing) in facts {
        let asked = session.ask(&format!("what is {entity} at {context}")).map(|step| step.surface).unwrap_or_default();
        let rendered = render_fact(&entity, &relation, &outcome, &context);
        let contains = asked.split(';').any(|part| part.trim() == rendered);
        if standing == "consistent" {
            if !contains {
                anyhow::bail!("query missed a consistent neural fact {rendered}");
            }
            said += 1;
        } else if contains {
            if standing == "contradicted" {
                contradicted_asserted += 1;
            } else {
                unverified_asserted += 1;
            }
        }
    }
    Ok((unverified_asserted, contradicted_asserted, said))
}

fn percentiles(samples: &mut [u128]) -> (u128, u128) {
    if samples.is_empty() {
        return (0, 0);
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let index = (samples.len() * 95 / 100).saturating_sub(1).min(samples.len() - 1);
    (median, samples[index])
}

fn render_fact(entity: &str, relation: &str, outcome: &str, context: &str) -> String {
    let core = if relation == "is not" {
        format!("{entity} is not {outcome}")
    } else if relation == "is" && outcome.contains('+') {
        let (left, right) = outcome.split_once('+').unwrap_or((outcome, ""));
        format!("{entity} is {left} and {right}")
    } else if relation == "is" {
        format!("{entity} is {outcome}")
    } else if let Some((first, second)) = relation.split_once('+') {
        let (mid, last) = outcome.split_once('/').unwrap_or(("", ""));
        format!("{entity} {first} {mid} {second} {last}")
    } else {
        format!("{entity} {relation} {outcome}")
    };
    if context.is_empty() { core } else { format!("{core} at {context}") }
}

fn restore_keeps_the_contradiction(path: &Path) -> Result<bool> {
    let mut consistent = Session::blank();
    if !consistent.supply_structural("oak is hot at dawn") || consistent.standing("oak", "dawn", "is", "hot") != Some("consistent") {
        anyhow::bail!("the probe did not start consistent");
    }
    consistent.save(path)?;
    let mut contradicted = Session::load(path)?;
    if !contradicted.supply_structural("oak is cold at dawn") || contradicted.standing("oak", "dawn", "is", "hot") != Some("contradicted") {
        anyhow::bail!("the probe did not record the contradiction");
    }
    contradicted.save(path)?;
    std::fs::write(path, b"{torn")?;
    let restored = Session::load(path)?;
    Ok(restored.standing("oak", "dawn", "is", "hot") == Some("consistent"))
}

fn withdrawal_probe() -> Result<(bool, bool)> {
    let mut session = Session::blank();
    session.admit_neural("coal", "sunset", "is", "orange");
    let contradict = session.note_external(b"coal is black at sunset").ok_or_else(|| anyhow::anyhow!("probe contradiction was not sealed"))?;
    let copied = session.withdraw(b"coal is black at sunset", "coal is black at sunset");
    let withdrawn = session.withdraw(b"coal is black at sunset", &contradict);
    Ok((copied, withdrawn))
}

fn labeled_line(text: &str, prefix: &str) -> String {
    text.lines().find_map(|line| line.strip_prefix(prefix).map(str::trim).map(str::to_string)).unwrap_or_default()
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        anyhow::bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{structural_expectations, structural_sentences};
    use crate::foundation::Session;

    #[test]
    fn a_deferred_batch_matches_one_fact_at_a_time() {
        let sentences = structural_sentences();
        assert_eq!(sentences.len(), 1000);
        let mut one = Session::blank();
        for sentence in &sentences {
            assert!(one.supply_structural(sentence), "{sentence}");
        }
        let mut batch = Session::blank();
        assert_eq!(batch.supply_many(&sentences), 1000);
        assert_eq!(batch.inventory(), one.inventory());
        assert_eq!(batch.standing_counts(), one.standing_counts());
        assert_eq!(batch.standing("oak", "dawn", "is", "hot"), Some("contradicted"));
        assert_eq!(batch.standing("oak", "dawn", "is", "cold"), Some("contradicted"));
        assert_eq!(batch.standing("oak", "dawn", "is", "open"), Some("consistent"));
        assert_eq!(one.standing_counts(), (998, 2, 0, 0));
    }

    #[test]
    fn ten_thousand_answers_are_written_before_the_parser_runs() {
        let expected = structural_expectations();
        assert_eq!(expected.len(), 10_000);
        assert_eq!(expected[0].sentence, "n0000 is hot at dawn");
        assert_eq!(expected[0].said, "n0000 is hot at dawn");
        assert_eq!(expected[0].standing, "contradicted");
        assert_eq!(expected.iter().filter(|item| item.standing == "contradicted").count(), 2);
        assert_eq!(expected.iter().filter(|item| item.standing == "consistent").count(), 9_998);
    }
}
