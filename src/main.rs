use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain, LawyerBrain};
use maslow::specialists::language::LanguageSpecialist;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5 Controlled Comparison ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    println!("\n--- Direct language task ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    // Controlled LR strategy comparison
    let mut specialist = LanguageSpecialist::new()?;
    specialist.run_controlled_comparison()?;

    println!("\n--- Librarian brain ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge base")?);

    println!("\n=== Comparison complete ===");
    Ok(())
}
