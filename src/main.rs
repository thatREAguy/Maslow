use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain};

fn main() -> anyhow::Result<()> {
    println!("=== Maslow Prototype End-to-End Test ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    // Test 1: Language only
    println!("\n--- Language task ---");
    let r1 = gate.attempt("Summarize modular AI design", &[1, 3])?;
    println!("{}", r1);

    // Test 2: Language + Planning
    println!("\n--- Planning task ---");
    let r2 = gate.attempt("Plan research on brain frameworks", &[1, 3, 4])?;
    println!("{}", r2);

    // Test 3: Tight budget (should degrade or refuse higher)
    println!("\n--- Tight budget test ---");
    let mut tight = MaslowGate::new(10_000);
    let r3 = tight.attempt("Full planning under tight budget", &[1, 4])?;
    println!("{}", r3);

    // Test 4: Brain frameworks
    println!("\n--- Interchangeable brains ---");
    let librarian = LibrarianBrain;
    println!("{} required: {:?}", librarian.name(), librarian.required_specialists());
    println!("{}", librarian.activate("Organize knowledge base")?);

    let doctor = DoctorBrain;
    println!("{} required: {:?}", doctor.name(), doctor.required_specialists());
    println!("{}", doctor.activate("Diagnose modular issues")?);

    println!("\n=== Prototype test complete ===");
    Ok(())
}
