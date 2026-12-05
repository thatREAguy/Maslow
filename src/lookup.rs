//! v0.10.62 answers from a retained rule through `ask`.
//! The license is not stored. The search does not run again. The reader is not opened.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const MEMORY: &str = "maslow_v0162.json";

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("form");
    if !source.join("score.txt").is_file() { bail!("the form folder is missing") }
    let root = dir.join("maslow_v0162_lookup");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&source, &root.join("form"))?;
    let exe = std::env::current_exe()?;
    println!("=== LOOKUP v0.10.62 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "lookup-read")?;
    println!("{read}");
    if !read.contains("PASS: the lookup read held.") { bail!("lookup read did not hold") }
    let reload = spawn(&exe, &root, "lookup-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the lookup reload held.") { bail!("lookup reload did not hold") }
    println!("PASS: the lookup protocol held. A licensed answer is not a stored fact.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("form");
    let mut session = Session::blank();
    form::admit_dir(&folder.join("discover"), &mut session)?;
    let found = form::search(&session);
    if found.len() != 1 { bail!("the retained relation was not the one already measured") }
    let (body, _seal, capabilities) = form::commit(&mut session, &found[0])?;
    form::admit_dir(&folder.join("later"), &mut session)?;
    let records = session.record_count();
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the question was not answered"))?;
    let said = session.ask("n1010 is open at market").ok_or_else(|| anyhow::anyhow!("the sentence was not answered"))?;
    if asked.decision != "licensed" || said.decision != "licensed" || asked.surface != "n1010 is open at market" || said.surface != asked.surface || asked.weights_loaded || said.weights_loaded {
        bail!("ask did not return the unstored license: [{}] [{}]", asked.decision, asked.surface);
    }
    if session.record_count() != records || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("the license was stored");
    }
    let partial = session.ask("what is n1012 at market").ok_or_else(|| anyhow::anyhow!("the partial question was refused"))?;
    let frequent = session.ask("what is n1006 at market").ok_or_else(|| anyhow::anyhow!("the stored fact was not recalled"))?;
    if partial.decision != "missing" || frequent.decision == "licensed" || frequent.surface != "n1006 is open at market" {
        bail!("ask licensed the wrong sentence: [{}] [{}]", partial.decision, frequent.decision);
    }
    let stored_antecedent = session.ask("what is n1010 at dawn").ok_or_else(|| anyhow::anyhow!("the stored antecedent was not recalled"))?;
    if stored_antecedent.decision == "licensed" { bail!("a stored fact was called a license") }
    session.save(&dir.join(MEMORY))?;
    if !session.withdraw(body.as_bytes(), &capabilities[0]) { bail!("the rule witness did not withdraw") }
    let dropped = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the withdrawn question was refused"))?;
    if dropped.decision != "missing" || session.live_witnesses("n1010", "dawn", "is", "hot") < 2 || session.live_witnesses("n1010", "frost", "is", "shut") < 2 {
        bail!("withdrawing the rule did not return the question to missing");
    }
    for name in ["discover", "later", "restore"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    println!("ask what is n1010 at market licensed {}. stored false. weights loaded false.", asked.surface);
    println!("ask n1010 is open at market licensed. one antecedent missing. a frequent atom was not licensed.");
    println!("one rule witness withdrawn. ask missing. antecedents kept true.");
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the lookup read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("form");
    if folder.join("discover").exists() || folder.join("later").exists() { bail!("reload found evidence files") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let records = session.record_count();
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the retained question was not answered"))?;
    if asked.decision != "licensed" || asked.surface != "n1010 is open at market" || asked.weights_loaded || session.record_count() != records || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("reload stored the license or did not answer: [{}]", asked.surface);
    }
    println!("=== LOOKUP RELOAD v0.10.62 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("ask licensed {}. stored false. parameters {LEADING_PARAMETERS}.", asked.surface);
    println!("PASS: the lookup reload held.");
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
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn ask_uses_the_retained_rule_and_does_not_store_the_answer() {
        let root = std::env::temp_dir().join(format!("maslow_v0162_lookup_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        crate::form::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("form").as_path(), &root.join("form")).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
