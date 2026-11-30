use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain};
use maslow::specialists::language::LrStrategy;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5.2 Integrated Persistence + Training ===\n");

    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    println!("Initial inference budget: {}", gate.remaining());
    println!("Initial learning steps: {}", gate.remaining_learning_steps());

    println!("\n=== Gate-owned specialist training + persistence check ===");

    // First activation (creates the specialist inside the gate)
    println!("\n--- First activation (untrained) ---");
    println!("{}", gate.attempt("The sky is", &[3])?);

    // Train the retained specialist
    println!("\n--- Training the gate-owned language specialist (Constant) ---");
    let start = Instant::now();
    gate.train_language(LrStrategy::Constant)?;
    println!("Training completed in {:.1}s", start.elapsed().as_secs_f32());
    println!("Remaining learning steps: {}", gate.remaining_learning_steps());

    // Second activation through the same gate (uses trained weights)
    println!("\n--- Second activation (trained weights) ---");
    println!("{}", gate.attempt("The sky is", &[3])?);

    // Third activation
    println!("\n--- Third activation ---");
    println!("{}", gate.attempt("The sky is blue", &[3])?);

    println!("\n--- Librarian brain (reuses trained specialist) ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge")?);

    println!("\n--- Hierarchy check (tight budget) ---");
    let mut tight = MaslowGate::new(5_000);
    println!("{}", tight.attempt("Heavy task", &[4])?);

    println!("\n=== Integrated training + persistence verification complete ===");
    Ok(())
}
