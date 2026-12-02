// Interchangeable brain frameworks (v0.1)
// Domain specialists that declare required specialists and route through the gate

use crate::gate::MaslowGate;

pub trait BrainFramework {
    fn name(&self) -> &str;
    fn required_levels(&self) -> Vec<u8>;
    fn required_specialists(&self) -> Vec<&'static str>;
    fn activate(&self, gate: &mut MaslowGate, task: &str) -> anyhow::Result<String>;
}

pub struct LibrarianBrain;
impl BrainFramework for LibrarianBrain {
    fn name(&self) -> &str { "Librarian" }
    fn required_levels(&self) -> Vec<u8> { vec![3] } // language
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language"] }
    fn activate(&self, gate: &mut MaslowGate, task: &str) -> anyhow::Result<String> {
        let levels = self.required_levels();
        let result = gate.attempt(task, &levels)?;
        Ok(format!("Librarian brain → {}", result))
    }
}

pub struct DoctorBrain;
impl BrainFramework for DoctorBrain {
    fn name(&self) -> &str { "Doctor" }
    fn required_levels(&self) -> Vec<u8> { vec![3] } // language
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language"] }
    fn activate(&self, gate: &mut MaslowGate, task: &str) -> anyhow::Result<String> {
        let levels = self.required_levels();
        let result = gate.attempt(task, &levels)?;
        Ok(format!("Doctor brain → {}", result))
    }
}

pub struct LawyerBrain;
impl BrainFramework for LawyerBrain {
    fn name(&self) -> &str { "Lawyer" }
    fn required_levels(&self) -> Vec<u8> { vec![3, 4] } // language + planning
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language", "planning"] }
    fn activate(&self, gate: &mut MaslowGate, task: &str) -> anyhow::Result<String> {
        let levels = self.required_levels();
        let result = gate.attempt(task, &levels)?;
        Ok(format!("Lawyer brain → {}", result))
    }
}
