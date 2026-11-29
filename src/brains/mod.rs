// Interchangeable brain frameworks (v0.1)
// Domain specialists that declare required lower-level specialists

use crate::specialists::Specialist;

pub trait BrainFramework {
    fn name(&self) -> &str;
    fn required_specialists(&self) -> Vec<&'static str>;
    fn activate(&self, task: &str) -> anyhow::Result<String>;
}

pub struct LibrarianBrain;
impl BrainFramework for LibrarianBrain {
    fn name(&self) -> &str { "Librarian" }
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language_memory"] }
    fn activate(&self, task: &str) -> anyhow::Result<String> {
        Ok(format!("Librarian brain activated for: {}", task))
    }
}

pub struct DoctorBrain;
impl BrainFramework for DoctorBrain {
    fn name(&self) -> &str { "Doctor" }
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language_memory"] }
    fn activate(&self, task: &str) -> anyhow::Result<String> {
        Ok(format!("Doctor brain activated for: {}", task))
    }
}

pub struct LawyerBrain;
impl BrainFramework for LawyerBrain {
    fn name(&self) -> &str { "Lawyer" }
    fn required_specialists(&self) -> Vec<&'static str> { vec!["language_memory"] }
    fn activate(&self, task: &str) -> anyhow::Result<String> {
        Ok(format!("Lawyer brain activated for: {}", task))
    }
}
