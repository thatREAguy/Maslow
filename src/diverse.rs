//! v0.10.26 knowledge diversity.
//! The reader is not opened. An unrecognized sentence is not knowledge.
//! A composed answer uses two stored facts and does not store a third.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::Result;
use std::path::Path;

const LEDGER: &str = "maslow_v0126_ledger.json";

struct Expect {
    query: &'static str,
    decision: &'static str,
    surface: &'static str,
    conflict: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0126_diverse");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== DIVERSE v0.10.26 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "diverse-read")?;
    println!("{read}");
    if !read.contains("PASS: the diversity read held.") {
        anyhow::bail!("diversity read did not hold");
    }
    let reload = spawn(&exe, &root, "diverse-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the diversity reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        anyhow::bail!("diversity reload did not hold");
    }
    println!("PASS: the diversity protocol held. A paraphrase is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    let before = session.record_count();
    if session.supply_structural("oak seems hot when dawn") || session.record_count() != before {
        anyhow::bail!("unrecognized wording was stored");
    }
    if !session.supply_structural("at dawn oak is hot") {
        anyhow::bail!("the recognized paraphrase was not stored");
    }
    if session.supply_structural("oak is hot at dawn") {
        anyhow::bail!("the canonical wording became a second fact");
    }
    for sentence in [
        "oak is cold at dawn",
        "oak is open at dawn",
        "oak is cold at frost",
        "river is hot at storm",
        "river is not hot at storm",
        "bell is hot at frost",
        "bell is cold at frost",
        "oak holds kettle at dawn",
        "kettle blocks river at dawn",
        "oak holds kettle blocks river at dawn",
        "kettle is hot at dawn",
    ] {
        if !session.supply_structural(sentence) {
            anyhow::bail!("not stored: {sentence}");
        }
    }
    let first = session.note_external(b"n0001 is open at market").is_some();
    let repeated = session.note_external(b"n0001  is   open   at   market").is_none();
    if !first || !repeated || session.standing("n0001", "market", "is", "open") != Some("unverified") {
        anyhow::bail!("one source was treated as established");
    }
    let second = session.note_external(b"n0001 is open at market\nsecond witness").is_some();
    if !second || session.standing("n0001", "market", "is", "open") != Some("consistent") {
        anyhow::bail!("a second source did not establish the fact");
    }
    let said = session.ask("what is n0001 at market").map(|step| step.surface).unwrap_or_default();
    if said != "n0001 is open at market" {
        anyhow::bail!("the second source was not said exactly: {said}");
    }
    let third = session.note_external(b"n0001 is shut at market").is_some();
    if !third {
        anyhow::bail!("the evidence sources were not distinct");
    }
    let records = session.record_count();
    check(&mut session)?;
    if session.record_count() != records {
        anyhow::bail!("a query stored a fact");
    }
    session.save(&dir.join(LEDGER))?;
    println!("paraphrase stored 1 duplicate 0 unseen stored 0");
    println!("relations holds 1 blocks 1 chain 1 inferred 0");
    println!("contradictions oak river bell n0001");
    println!("composition said kettle and stored no new fact");
    println!("sources one witness unverified, second witness then contradicted by shut");
    println!("reader loaded: false. forwards 0. labeled sentences were not used.");
    println!("records {records}");
    println!("PASS: the diversity read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    check(&mut session)?;
    println!("=== DIVERSE RELOAD v0.10.26 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("PASS: the diversity reload held.");
    Ok(())
}

fn check(session: &mut Session) -> Result<()> {
    const ANSWERS: [Expect; 12] = [
        Expect { query: "what is oak at dawn", decision: "reconstructed", surface: "oak is open at dawn", conflict: "temperature cold/hot" },
        Expect { query: "what is oak", decision: "qualified", surface: "oak is open at dawn; oak is cold at frost", conflict: "Dawn: temperature cold/hot." },
        Expect { query: "what is oak at market", decision: "missing", surface: "", conflict: "" },
        Expect { query: "what is river at storm", decision: "refused", surface: "", conflict: "hot denied" },
        Expect { query: "what is bell at frost", decision: "refused", surface: "", conflict: "temperature cold/hot" },
        Expect { query: "what is n0001 at market", decision: "refused", surface: "", conflict: "openness open/shut" },
        Expect { query: "what does oak holds at dawn", decision: "reconstructed", surface: "oak holds kettle at dawn", conflict: "" },
        Expect { query: "what does kettle blocks at dawn", decision: "reconstructed", surface: "kettle blocks river at dawn", conflict: "" },
        Expect { query: "what hot does oak holds at dawn", decision: "reconstructed", surface: "kettle", conflict: "" },
        Expect { query: "what cold does oak holds at dawn", decision: "missing", surface: "", conflict: "" },
        Expect { query: "what hot does kettle blocks at dawn", decision: "missing", surface: "", conflict: "" },
        Expect { query: "what is kettle at dawn", decision: "reconstructed", surface: "kettle is hot at dawn", conflict: "" },
    ];
    for answer in ANSWERS {
        let got = session.ask(answer.query).ok_or_else(|| anyhow::anyhow!("no answer for {}", answer.query))?;
        if got.decision != answer.decision || got.surface != answer.surface || got.conflict != answer.conflict || got.weights_loaded {
            anyhow::bail!(
                "{} -> decision {} surface [{}] conflict [{}], expected {} [{}] [{}]",
                answer.query,
                got.decision,
                got.surface,
                got.conflict,
                answer.decision,
                answer.surface,
                answer.conflict
            );
        }
    }
    let standings = [
        ("oak", "dawn", "is", "hot", "contradicted"),
        ("oak", "dawn", "is", "cold", "contradicted"),
        ("oak", "dawn", "is", "open", "consistent"),
        ("oak", "frost", "is", "cold", "consistent"),
        ("river", "storm", "is", "hot", "contradicted"),
        ("river", "storm", "is not", "hot", "contradicted"),
        ("bell", "frost", "is", "hot", "contradicted"),
        ("bell", "frost", "is", "cold", "contradicted"),
        ("n0001", "market", "is", "open", "contradicted"),
        ("n0001", "market", "is", "shut", "contradicted"),
        ("oak", "dawn", "holds", "kettle", "consistent"),
        ("kettle", "dawn", "blocks", "river", "consistent"),
        ("oak", "dawn", "holds+blocks", "kettle/river", "consistent"),
        ("kettle", "dawn", "is", "hot", "consistent"),
    ];
    for (entity, context, relation, outcome, standing) in standings {
        if session.standing(entity, context, relation, outcome) != Some(standing) {
            anyhow::bail!("{entity} {relation} {outcome} at {context} was not {standing}");
        }
    }
    if session.standing("oak", "dawn", "is", "seems").is_some() {
        anyhow::bail!("the unrecognized wording became a standing");
    }
    Ok(())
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
    use super::{read, reload};
    use std::path::PathBuf;

    #[test]
    fn diversity_answers_match_exactly_and_reload_without_the_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0126_diverse_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = PathBuf::from(&root);
    }
}
