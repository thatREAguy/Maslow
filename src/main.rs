use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain, LawyerBrain};
use maslow::specialists::language::LanguageSpecialist;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.3 Prototype — Native Learning ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    // Direct gate tests
    println!("\n--- Direct language task ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    println!("\n--- Direct planning task ---");
    println!("{}", gate.attempt("Plan domain brain expansion", &[3, 4])?);

    // Native learning demo (outside the gate for the proof; still uses the same model)
    let mut specialist = LanguageSpecialist::new()?;
    specialist.train_and_report()?;

    // Brain frameworks
    println!("\n--- Librarian brain (routes through gate) ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge base")?);

    println!("\n--- Doctor brain ---");
    let doctor = DoctorBrain;
    println!("{}", doctor.activate(&mut gate, "Diagnose system state")?);

    println!("\n--- Lawyer brain (requests language + planning) ---");
    let lawyer = LawyerBrain;
    println!("{}", lawyer.activate(&mut gate, "Review architecture constraints")?);

    // Tight budget
    println!("\n--- Tight budget degradation ---");
    let mut tight = MaslowGate::new(10_000);
    println!("{}", tight.attempt("Heavy planning", &[4])?);

    println!("\n=== v0.3 native learning demo complete ===");
    Ok(())
}
