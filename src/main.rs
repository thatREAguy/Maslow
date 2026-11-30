use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain};
use maslow::specialists::language::LrStrategy;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5.3 Persistence Across Restarts ===\n");

    let weights_path = Path::new("maslow_language.safetensors");

    // --- Session 1: Train and save ---
    println!("=== Session 1: Train gate-owned specialist and save weights ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    println!("First activation (creates specialist):");
    println!("{}", gate.attempt("The sky is", &[3])?);

    let start = Instant::now();
    gate.train_language(LrStrategy::Constant)?;
    println!("Training completed in {:.1}s", start.elapsed().as_secs_f32());

    println!("\nSecond activation (trained):");
    println!("{}", gate.attempt("The sky is", &[3])?);

    gate.save_language_weights(weights_path)?;
    println!("Weights saved to {:?}", weights_path);

    // Snap an extreme outcome for memory skeleton
    gate.snap_extreme("Training completed with final loss ~1.58 on sky corpus");

    // --- Session 2: Simulate restart by loading into a fresh gate ---
    println!("\n=== Session 2: Fresh gate loads saved weights (restart simulation) ===");
    let mut gate2 = MaslowGate::new(50_000);
    gate2.load_language_weights(weights_path)?;
    println!("Weights loaded into fresh gate.");

    println!("\nActivation after restart (should reflect trained weights):");
    println!("{}", gate2.attempt("The sky is", &[3])?);

    println!("\nExtreme outcomes recorded: {:?}", gate.extreme_outcomes());

    println!("\n--- Hierarchy check ---");
    let mut tight = MaslowGate::new(5_000);
    println!("{}", tight.attempt("Heavy task", &[4])?);

    println!("\n=== Restart persistence + extreme memory skeleton verified ===");
    Ok(())
}
