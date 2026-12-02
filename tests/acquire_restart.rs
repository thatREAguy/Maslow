use std::process::Command;

#[test]
fn reload_is_a_second_process_and_does_not_open_the_checkpoint() {
    let dir = std::env::temp_dir().join(format!("maslow_v0114_proc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
    let parameters = maslow::compiler::write_untrained_local(&checkpoint).unwrap();
    assert_eq!(parameters, maslow::foundation::LEADING_PARAMETERS);
    let bin = env!("CARGO_BIN_EXE_maslow");
    let first = Command::new(bin).arg("acquire").current_dir(&dir).output().unwrap();
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stdout));
    let saved = std::fs::read(&checkpoint).unwrap();
    std::fs::remove_file(&checkpoint).unwrap();
    let second = Command::new(bin).arg("acquire-reload").current_dir(&dir).output().unwrap();
    let text = String::from_utf8_lossy(&second.stdout);
    assert!(second.status.success(), "{text}");
    assert!(text.contains("Checkpoint loaded: false"));
    assert!(text.contains("oak is open at dawn"));
    assert!(text.contains("hot denied"));
    assert!(!dir.join("maslow_v0947_00910001_val.safetensors").exists());
    let _ = saved;
    let _ = std::fs::remove_dir_all(&dir);
}
