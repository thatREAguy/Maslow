//! v0.10.42 correction.
//! The first reading of `quartz is blue` is kept.
//! Two outside documents supply the correction. They are not induced.
//! The same input and a paraphrase are then answered without the reader.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::path::Path;

const BEFORE: &str = "maslow_v0142_before.json";
const INPUT: &str = "quartz is blue";
const PARAPHRASE: &str = "what is quartz";
const CORRECT_A: &[u8] = b"quartz is blue";
const CORRECT_B: &[u8] = b"field note\nquartz is blue\nnot a reader proposal";
const LAMP_A: &[u8] = b"lamp is hot at dawn";
const LAMP_B: &[u8] = b"separate page\nlamp is hot at dawn\nnot a copy";
const SYNTHESIS: &str = "quartz is blue beside the hot lamp at dawn";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0142_close");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== CLOSE v0.10.42 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}.");
    let read = spawn(&exe, &root, "close-read")?;
    println!("{read}");
    if !read.contains("PASS: the close read held.") {
        bail!("close read did not hold");
    }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "close-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the close reload held.") {
        bail!("close reload opened the reader");
    }
    println!("PASS: the close protocol held. A correction is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let mut session = Session::blank();
    if session.ask(INPUT).is_some() {
        bail!("the input was already structural");
    }
    let reading = read_once(&path)?;
    let preserved = preserve(&mut session, &reading)?;
    if session.ask(INPUT).is_some() {
        bail!("the proposal answered the input");
    }
    let first = session.note_bound(CORRECT_A, &[BoundClaim { entity: "quartz".into(), context: String::new(), relation: "is".into(), outcome: "blue".into() }]).ok_or_else(|| anyhow::anyhow!("the first correction was not stored"))?;
    if session.note_bound(CORRECT_B, &[BoundClaim { entity: "quartz".into(), context: String::new(), relation: "is".into(), outcome: "blue".into() }]).is_none() || session.note_bound(CORRECT_A, &[BoundClaim { entity: "quartz".into(), context: String::new(), relation: "is".into(), outcome: "blue".into() }]).is_some() {
        bail!("the correction documents were not independent");
    }
    if session.standing("quartz", "", "is", "blue") != Some("consistent") || session.live_witnesses("quartz", "", "is", "blue") < 2 {
        bail!("the correction was not retained");
    }
    if !proposal_kept(&session, &preserved) {
        bail!("the original proposal was not preserved");
    }
    let input = session.ask(INPUT).ok_or_else(|| anyhow::anyhow!("the input was not recalled"))?;
    let paraphrase = session.ask(PARAPHRASE).ok_or_else(|| anyhow::anyhow!("the paraphrase was not recalled"))?;
    if input.surface != INPUT || paraphrase.surface != INPUT || input.weights_loaded || paraphrase.weights_loaded {
        bail!("structural recall missed: [{}] [{}]", input.surface, paraphrase.surface);
    }
    if session.note_external(LAMP_A).is_none() || session.note_external(LAMP_B).is_none() {
        bail!("the lamp fact was not stored");
    }
    if !synthesized(&session) || stored_line(&session) {
        bail!("the synthesis was not separate");
    }
    session.save(&dir.join(BEFORE))?;
    if !session.withdraw(CORRECT_A, &first) {
        bail!("one correction witness was not withdrawn");
    }
    let live = session.live_witnesses("quartz", "", "is", "blue");
    let standing = session.standing("quartz", "", "is", "blue").unwrap_or("absent").to_string();
    if live != 1 || synthesized(&session) || session.standing("lamp", "dawn", "is", "hot") != Some("consistent") || !proposal_kept(&session, &preserved) {
        bail!("withdrawal did not drop only the synthesis: live {live} standing {standing}");
    }
    println!("proposal preserved {}|{}|{}|{} mapped {}. standing {}. witnesses {}.", preserved.0, preserved.1, preserved.2, preserved.3, preserved.4, preserved.5, preserved.6);
    println!("correction supplied true. induced false. quartz standing consistent. witnesses 2.");
    println!("input recalled true. paraphrase recalled true. second neural open false.");
    println!("synthesis {SYNTHESIS}. stored false.");
    println!("one correction witness withdrawn. live {live}. foundation standing {standing}. synthesis false. lamp kept true. proposal kept true.");
    println!("neural opens 1. neural forwards {}. parameters {LEADING_PARAMETERS}.", reading.forwards);
    println!("PASS: the close read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        bail!("the checkpoint was still available at recall");
    }
    let mut session = Session::load(&dir.join(BEFORE))?;
    let input = session.ask(INPUT).ok_or_else(|| anyhow::anyhow!("the input was not retained"))?;
    let paraphrase = session.ask(PARAPHRASE).ok_or_else(|| anyhow::anyhow!("the paraphrase was not retained"))?;
    if input.surface != INPUT || paraphrase.surface != INPUT || !synthesized(&session) || stored_line(&session) || session.live_witnesses("quartz", "", "is", "blue") < 2 {
        bail!("restart did not keep the correction");
    }
    let proposal = session.facts().iter().any(|fact| fact.4 == "unverified" && !(fact.0 == "quartz" && fact.2 == "is" && fact.3 == "blue"));
    if !proposal {
        bail!("restart dropped the proposal");
    }
    println!("=== CLOSE RELOAD v0.10.42 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("input retained true. paraphrase retained true. synthesis retained true. stored false. proposal kept true.");
    println!("PASS: the close reload held.");
    Ok(())
}

fn read_once(path: &Path) -> Result<crate::compiler::LocalReading> {
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(path, LEADING_PARAMETERS)?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let model = LocalModel::open(path)?;
    let reading = model.read(INPUT)?;
    let forwards = reading.forwards;
    let parameters = reading.parameters;
    drop(model);
    gate.release_language();
    if parameters != LEADING_PARAMETERS || forwards == 0 || gate.active_language_parameters() != 0 {
        bail!("the reader was not the locked one");
    }
    Ok(reading)
}

fn preserve(session: &mut Session, reading: &crate::compiler::LocalReading) -> Result<(String, String, String, String, bool, String, usize)> {
    if reading.entity == "quartz" && reading.relation == "is" && reading.outcome == "blue" && reading.context.is_empty() {
        bail!("the proposal already stated the correction");
    }
    let kept = if reading.mapped {
        session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome)
    } else {
        session.admit_proposal(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "neural")
    };
    if !kept {
        bail!("the proposal was not preserved");
    }
    let standing = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("absent");
    let witnesses = session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome);
    if standing == "consistent" || witnesses != 0 {
        bail!("the proposal was treated as evidence");
    }
    Ok((reading.entity.clone(), reading.context.clone(), reading.relation.clone(), reading.outcome.clone(), reading.mapped, standing.to_string(), witnesses))
}

fn proposal_kept(session: &Session, preserved: &(String, String, String, String, bool, String, usize)) -> bool {
    session.standing(&preserved.0, &preserved.1, &preserved.2, &preserved.3) == Some("unverified")
        && session.live_witnesses(&preserved.0, &preserved.1, &preserved.2, &preserved.3) == 0
}

fn synthesized(session: &Session) -> bool {
    session.live_witnesses("quartz", "", "is", "blue") >= 2 && session.live_witnesses("lamp", "dawn", "is", "hot") >= 2
}

fn stored_line(session: &Session) -> bool {
    session.facts().iter().any(|fact| format!("{} {} {}", fact.0, fact.2, fact.3) == SYNTHESIS || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|line| line == SYNTHESIS))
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
    use super::{read, reload};
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn a_corrected_sentence_is_recalled_without_a_second_reading() {
        let root = std::env::temp_dir().join(format!("maslow_v0142_close_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        read(&root).unwrap();
        std::fs::remove_file(&checkpoint).unwrap();
        reload(Path::new(&root)).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
