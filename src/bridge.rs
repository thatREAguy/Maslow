//! v0.10.41 joined path.
//! A structural answer does not open the reader.
//! An unfamiliar sentence may. Its proposal is not evidence.
//! Recall after that does not open the reader again.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use crate::induce::{self, HELD_HOT, HELD_SHUT};
use anyhow::{bail, Result};
use std::path::Path;

const BEFORE: &str = "maslow_v0141_before.json";
const AFTER: &str = "maslow_v0141_after.json";
const UNFAMILIAR: &str = "quartz is blue";
const KEPT: &str = "what is n0001 at dawn";
const KEPT_SURFACE: &str = "n0001 is hot at dawn";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0141_bridge");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== BRIDGE v0.10.41 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}.");
    let read = spawn(&exe, &root, "bridge-read")?;
    println!("{read}");
    if !read.contains("PASS: the bridge read held.") {
        bail!("bridge read did not hold");
    }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "bridge-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the bridge reload held.") {
        bail!("bridge reload opened the reader");
    }
    println!("PASS: the bridge protocol held. A proposal is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        bail!("no local checkpoint");
    };
    let mut session = Session::blank();
    induce::install(&mut session)?;
    let kept = session.ask(KEPT).ok_or_else(|| anyhow::anyhow!("the retained fact was not recalled"))?;
    if kept.surface != KEPT_SURFACE || session.ask(UNFAMILIAR).is_some() {
        bail!("structural routing was not respected: [{}] unfamiliar {:?}", kept.surface, session.ask(UNFAMILIAR).map(|step| step.surface));
    }
    let (groups, predicted) = induce::induction(&session);
    if groups != 2 || predicted != vec![HELD_HOT.to_string(), HELD_SHUT.to_string()] || stored(&session, &predicted) {
        bail!("the conditional groups were not ready");
    }
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let model = LocalModel::open(&path)?;
    let reading = model.read(UNFAMILIAR)?;
    let parameters = reading.parameters;
    let forwards = reading.forwards;
    drop(model);
    gate.release_language();
    if parameters != LEADING_PARAMETERS || forwards == 0 || gate.active_language_parameters() != 0 {
        bail!("the reader was not the locked one");
    }
    let admitted = reading.mapped && session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome);
    let standing = if admitted {
        session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("absent").to_string()
    } else {
        "absent".into()
    };
    let live = if admitted { session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome) } else { 0 };
    if admitted && (standing == "consistent" || live != 0) {
        bail!("the proposal was treated as supported knowledge");
    }
    let said = if admitted && !reading.context.is_empty() {
        session.ask(&format!("what is {} at {}", reading.entity, reading.context)).map(|step| step.surface).unwrap_or_default()
    } else {
        String::new()
    };
    let proposal_line = if reading.mapped { format!("{} is {} at {}", reading.entity, reading.outcome, reading.context) } else { String::new() };
    if admitted && said == proposal_line {
        bail!("an unverified proposal was recalled");
    }
    let (after_groups, after_predicted) = induce::induction(&session);
    if after_groups != groups || after_predicted != predicted {
        bail!("the proposal changed the induced groups");
    }
    session.save(&dir.join(BEFORE))?;
    induce::deny(&mut session)?;
    let (denied_groups, denied_predicted) = induce::induction(&session);
    if denied_groups != 1 || denied_predicted != vec![HELD_SHUT.to_string()] || stored(&session, &denied_predicted) {
        bail!("the denial did not remove only the contradicted group");
    }
    session.save(&dir.join(AFTER))?;
    println!("structural {KEPT_SURFACE}. forwards 0. reader opened false.");
    println!("unfamiliar `{UNFAMILIAR}` mapped {}. proposal {}|{}|{}|{}. standing {standing}. witnesses {live}. recalled false.", reading.mapped, reading.entity, reading.context, reading.relation, reading.outcome);
    println!("groups before the proposal {groups}. groups after the proposal {after_groups}. the proposal was not support.");
    println!("cross-domain {HELD_HOT}. cross-domain {HELD_SHUT}. stored false.");
    println!("denial groups {denied_groups}. conditional on the denial true. kept {KEPT_SURFACE}.");
    println!("neural forwards {forwards}. parameters {parameters}.");
    println!("PASS: the bridge read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        bail!("the checkpoint was still available at recall");
    }
    let mut before = Session::load(&dir.join(BEFORE))?;
    let mut after = Session::load(&dir.join(AFTER))?;
    let kept = before.ask(KEPT).ok_or_else(|| anyhow::anyhow!("retained knowledge was not recalled"))?;
    let (groups, predicted) = induce::induction(&before);
    let (denied_groups, denied_predicted) = induce::induction(&after);
    let after_kept = after.ask(KEPT).map(|step| step.surface).unwrap_or_default();
    if kept.surface != KEPT_SURFACE || groups != 2 || predicted != vec![HELD_HOT.to_string(), HELD_SHUT.to_string()] || stored(&before, &predicted) || denied_groups != 1 || denied_predicted != vec![HELD_SHUT.to_string()] || after_kept != KEPT_SURFACE {
        bail!("recall did not reconstruct the retained state");
    }
    println!("=== BRIDGE RELOAD v0.10.41 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("retained {KEPT_SURFACE}. groups 2. after the denial groups 1. predictions stored false.");
    println!("PASS: the bridge reload held.");
    Ok(())
}

fn stored(session: &Session, lines: &[String]) -> bool {
    session.facts().iter().any(|fact| lines.iter().any(|line| line == &format!("{} is {} at {}", fact.0, fact.3, fact.1)))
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
    fn an_unfamiliar_proposal_is_not_recalled_and_the_retained_path_does_not_reopen_the_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0141_bridge_{}", std::process::id()));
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
