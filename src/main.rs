fn next_byte(logits: &[f32], seq: usize) -> u8 {
    let start = (seq - 1) * 256;
    let row = &logits[start..start + 256];
    let (index, _) = row
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.partial_cmp(right.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));
    index as u8
}

fn cmd_lifecycle() -> anyhow::Result<()> {
    println!("=== LIFECYCLE: eligibility, load, infer, unload, reload ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    print_activity(&gate, "Start");
    let storage_before = std::fs::metadata(WEIGHTS)?.len();
    println!("Storage bytes: {storage_before}");
    gate.load_experience(Path::new(EXPERIENCE))?;
    match gate.learning_decision(960, "Constant", CORPUS_ID) {
        Ok(()) => println!("Learning decision: authorize. Specialist still dormant."),
        Err(error) => println!("Learning decision: {error}"),
    }
    print_activity(&gate, "After decision");
    if gate.active_language_parameters() != 0 {
        anyhow::bail!("FAIL: a decision allocated the specialist");
    }

    gate.load_language_weights(Path::new(WEIGHTS))?;
    print_activity(&gate, "Loaded for inference");
    let first = gate.language_logits(PROMPT)?;
    println!("Forward while active. Logit count: {}", first.len());
    let expected = next_byte(&first, PROMPT.len());
    gate.release_language();
    print_activity(&gate, "Unloaded");
    match gate.language_logits(PROMPT) {
        Ok(_) => anyhow::bail!("FAIL: a dormant specialist produced logits"),
        Err(error) => println!("Dormant forward: {error}"),
    }
    let storage_after = std::fs::metadata(WEIGHTS)?.len();
    println!("Storage bytes after unload: {storage_after}");
    if storage_before != storage_after {
        anyhow::bail!("FAIL: unloading changed the checkpoint file");
    }

    let ordinary = gate.attempt(PROMPT, &[3])?;
    println!("Ordinary request after unload: {ordinary}");
    print_activity(&gate, "After ordinary request");
    if !ordinary.contains(&format!("{:?}", expected as char)) {
        anyhow::bail!("FAIL: ordinary request did not recover the checkpoint. Expected next byte {:?}.", expected as char);
    }
    if gate.active_language_parameters() != 0 || gate.registry()[1].phase != maslow::gate::SpecialistPhase::Dormant {
        anyhow::bail!("FAIL: ordinary request left a specialist resident");
    }

    gate.load_language_weights(Path::new(WEIGHTS))?;
    let second = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&first, &second)?;
    println!("Reload mismatches: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    gate.release_language();
    print_activity(&gate, "Dormant again");
    if count != 0 || gate.active_language_parameters() != 0 {
        anyhow::bail!("FAIL: learned weights did not survive unloading");
    }
    println!("PASS: an ordinary request recovered the checkpoint, then unloaded it.");
    println!("This is a dormancy measurement, not a 99.4% result.");
    Ok(())
}
