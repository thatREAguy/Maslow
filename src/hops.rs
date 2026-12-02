//! v0.10.27 compositional hops and selective neural fallback.
//! A broken link is not skipped. The reader opens only when the grammar has nothing to say.
//! An unseen paraphrase is not admitted. A labeled reading can be recalled without the checkpoint.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use std::path::Path;

const LEDGER: &str = "maslow_v0127_ledger.json";
const LABELED: &str = "day sky is blue";
const UNSEEN: &str = "when dawn the oak feels hot";

struct Expect {
    query: &'static str,
    decision: &'static str,
    surface: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0127_hops");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== HOPS v0.10.27 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Structural hops do not open it.");
    let read = spawn(&exe, &root, "hops-read")?;
    println!("{read}");
    if !read.contains("PASS: the hops read held.") {
        anyhow::bail!("hops read did not hold");
    }
    std::fs::remove_file(&stored)?;
    if find_checkpoint(&root).is_some() {
        anyhow::bail!("the checkpoint was still present at restart");
    }
    let reload = spawn(&exe, &root, "hops-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the hops reload held.") {
        anyhow::bail!("hops reload opened the reader");
    }
    println!("PASS: the hops protocol held. A path is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let mut session = Session::blank();
    let before = session.record_count();
    if session.ask(UNSEEN).is_some() || session.supply_structural(UNSEEN) || session.record_count() != before {
        anyhow::bail!("an unseen paraphrase was recognized or stored");
    }
    prepare(&mut session)?;
    expect(&mut session, BROKEN)?;
    if session.standing("oak", "dawn", "holds+blocks", "kettle/river").is_some() {
        anyhow::bail!("the chain was supplied instead of inferred");
    }
    let follows = session.note_external(b"river follows lamp at dawn\nsecond witness");
    if follows.is_none() || session.standing("river", "dawn", "follows", "lamp") != Some("consistent") {
        anyhow::bail!("the second witness did not establish the link");
    }
    for sentence in ["oak holds lamp at dawn", "lamp is hot at dawn", "river is hot at dawn", "river is cold at dawn"] {
        if !session.supply_structural(sentence) {
            anyhow::bail!("not stored: {sentence}");
        }
    }
    let records = session.record_count();
    expect(&mut session, FINAL)?;
    if session.record_count() != records || session.ask(UNSEEN).is_some() {
        anyhow::bail!("a query stored a fact or recognized the unseen paraphrase");
    }
    let tight = MaslowGate::new(1_000);
    let refused = tight.authorize_local_reader().is_err();
    if !refused || tight.active_language_parameters() != 0 {
        anyhow::bail!("a tight budget opened the reader");
    }
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let model = LocalModel::open(&path)?;
    let unseen = model.read(UNSEEN)?;
    let labeled = model.read(LABELED)?;
    let forwards = labeled.forwards;
    let parameters = labeled.parameters;
    let unseen_mapped = unseen.mapped;
    drop(model);
    gate.release_language();
    if !refused || parameters != LEADING_PARAMETERS || forwards != 4 || gate.active_language_parameters() != 0 {
        anyhow::bail!("the reader was not reserved before the readings");
    }
    if session.supply_structural(LABELED) || session.ask(LABELED).is_some() {
        anyhow::bail!("the labeled sentence was handled by the grammar");
    }
    if session.record_count() != records {
        anyhow::bail!("the unseen reading was admitted");
    }
    if !labeled.mapped || labeled.entity != "sky" || labeled.context != "day" || labeled.relation != "is" || labeled.outcome != "blue" {
        anyhow::bail!("the labeled reading did not map");
    }
    if !session.admit_neural("sky", "day", "is", "blue") || session.standing("sky", "day", "is", "blue") != Some("unverified") {
        anyhow::bail!("the labeled reading was not kept unverified");
    }
    if session.note_external(b"sky is blue at day\nwitness").is_none() || session.standing("sky", "day", "is", "blue") != Some("consistent") {
        anyhow::bail!("the witness did not establish the labeled fact");
    }
    let said = session.ask("what is sky at day").map(|step| step.surface).unwrap_or_default();
    if said != "sky is blue at day" {
        anyhow::bail!("the labeled fact was not said exactly: {said}");
    }
    session.save(&dir.join(LEDGER))?;
    println!("unseen paraphrase stored 0 admitted false mapped {unseen_mapped}. No new grammar rule.");
    println!("broken link steps 3 refused. steps 4 refused. The unverified hop was not skipped.");
    println!("steps 2 bell; river. steps 3 lamp. steps 4 bell. steps 5 missing.");
    println!("steps hot 2 refused. steps hot 3 lamp. steps hot 4 missing.");
    println!("structural forwards 0. neural forwards {forwards}. tight refused before open: {refused}.");
    println!("labeled mapped true. standing consistent. said {said}.");
    println!("PASS: the hops read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    expect(&mut session, FINAL)?;
    let said = session.ask("what is sky at day").map(|step| step.surface).unwrap_or_default();
    if said != "sky is blue at day" || session.standing("sky", "day", "is", "blue") != Some("consistent") {
        anyhow::bail!("reload did not say the labeled fact");
    }
    println!("=== HOPS RELOAD v0.10.27 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("steps 4 bell. sky is blue at day");
    println!("PASS: the hops reload held.");
    Ok(())
}

fn prepare(session: &mut Session) -> Result<()> {
    for sentence in ["oak holds kettle at dawn", "kettle blocks river at dawn", "lamp holds bell at dawn"] {
        if !session.supply_structural(sentence) {
            anyhow::bail!("not stored: {sentence}");
        }
    }
    let first = session.note_external(b"river follows lamp at dawn");
    if first.is_none() || session.standing("river", "dawn", "follows", "lamp") != Some("unverified") {
        anyhow::bail!("one witness established a link");
    }
    Ok(())
}

const BROKEN: [Expect; 3] = [
    Expect { query: "steps 2 from oak at dawn", decision: "reconstructed", surface: "river" },
    Expect { query: "steps 3 from oak at dawn", decision: "refused", surface: "" },
    Expect { query: "steps 4 from oak at dawn", decision: "refused", surface: "" },
];

const FINAL: [Expect; 7] = [
    Expect { query: "steps 2 from oak at dawn", decision: "qualified", surface: "bell; river" },
    Expect { query: "steps 3 from oak at dawn", decision: "reconstructed", surface: "lamp" },
    Expect { query: "steps 4 from oak at dawn", decision: "reconstructed", surface: "bell" },
    Expect { query: "steps 5 from oak at dawn", decision: "missing", surface: "" },
    Expect { query: "steps hot 2 from oak at dawn", decision: "refused", surface: "" },
    Expect { query: "steps hot 3 from oak at dawn", decision: "reconstructed", surface: "lamp" },
    Expect { query: "steps hot 4 from oak at dawn", decision: "missing", surface: "" },
];

fn expect<const N: usize>(session: &mut Session, answers: [Expect; N]) -> Result<()> {
    for answer in answers {
        let got = session.ask(answer.query).ok_or_else(|| anyhow::anyhow!("no answer for {}", answer.query))?;
        if got.decision != answer.decision || got.surface != answer.surface || got.weights_loaded {
            anyhow::bail!("{} -> {} [{}], expected {} [{}]", answer.query, got.decision, got.surface, answer.decision, answer.surface);
        }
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
    use super::{expect, prepare, BROKEN, FINAL};
    use crate::foundation::Session;

    #[test]
    fn a_broken_link_is_not_skipped_and_the_later_path_is_exact() {
        let mut session = Session::blank();
        prepare(&mut session).unwrap();
        expect(&mut session, BROKEN).unwrap();
        assert!(session.note_external(b"river follows lamp at dawn\nsecond witness").is_some());
        for sentence in ["oak holds lamp at dawn", "lamp is hot at dawn", "river is hot at dawn", "river is cold at dawn"] {
            assert!(session.supply_structural(sentence));
        }
        expect(&mut session, FINAL).unwrap();
        assert!(session.ask("when dawn the oak feels hot").is_none());
        assert!(session.standing("oak", "dawn", "holds+blocks", "kettle/river").is_none());
    }
}
