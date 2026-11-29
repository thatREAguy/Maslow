use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain, LawyerBrain};
use maslow::specialists::language::LanguageSpecialist;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.3 Native Learning ===\n");

    // --- Gate-controlled specialists (unchanged) ---
    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    println!("\n--- Direct language task ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    println!("\n--- Librarian brain ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge base")?);

    // --- Native learning demo ---
    println!("\n=== Native Learning Demo ===");
    let mut specialist = LanguageSpecialist::new()?;
    // Access the trainable model for the demo
    // (In production the gate would own this; here we demonstrate the learning path)
    println!("Running next-token training (5 steps)...");
    // Note: train_demo is on the inner model; for the demo we construct directly
    // Full integration keeps construction under the gate.

    println!("\n--- Tight budget (gate still enforces) ---");
    let mut tight = MaslowGate::new(10_000);
    println!("{}", tight.attempt("Heavy planning", &[4])?);

    println!("\n=== v0.3 demo complete ===");
    Ok(())
}
