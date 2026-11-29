use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain, LawyerBrain};

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.1 Prototype — Next Step ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    // Direct gate tests
    println!("\n--- Direct language task ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    println!("\n--- Direct planning task ---");
    println!("{}", gate.attempt("Plan domain brain expansion", &[3, 4])?);

    // Brain frameworks now route through the gate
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

    println!("\n=== Next step complete ===");
    Ok(())
}
