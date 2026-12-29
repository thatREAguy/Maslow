//! v0.10.271. An experimental copy may grow past 70,235 parameters.
//! The seated file is not resized. Phase 2 is not closed by the permission.

use crate::foundation::sha256_hex;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== GROW v0.10.271 ===");
    println!("The parameter lock is lifted. An experimental copy may grow past 70235 parameters.");
    println!("The original five role rows stay frozen. A new context query is allowed when the frozen row copies the entity into the context slot.");
    println!("The five phase 2 checks stay. A larger file is not a closed phase. Gold is not an argument.");
    println!("PEAK is not resized by this command.");
    let mut present = 0;
    for seed in [211, 223] {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if path.is_file() {
            present += 1;
            println!("grow {seed} copy present true.");
        } else {
            println!("grow {seed} copy present false.");
        }
    }
    println!("grow copies present {present}. added 0. the row is not allocated until the copies are on disk.");
    println!("grow written false. phase 2 closed false.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    let seated_after = std::fs::read(&seated)?;
    if seated_after != seated_before { bail!("the seated file was written") }
    println!("sha256 after {}", sha256_hex(&seated_after));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the parameter lock is lifted. A lifted lock is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}
