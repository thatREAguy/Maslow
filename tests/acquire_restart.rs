use std::process::Command;

#[test]
fn reload_refuses_an_unverified_neural_fact_and_says_a_verified_one() {
    let bin = env!("CARGO_BIN_EXE_maslow");
    let unverified = std::env::temp_dir().join(format!("maslow_v0116_unverified_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&unverified);
    std::fs::create_dir_all(&unverified).unwrap();
    let mut session = maslow::foundation::Session::open();
    assert!(session.admit_neural("sky", "day", "is", "blue"));
    session.save(&unverified.join(maslow::acquire::LEDGER)).unwrap();
    let held = Command::new(bin).arg("acquire-reload").current_dir(&unverified).output().unwrap();
    let held_text = String::from_utf8_lossy(&held.stdout);
    assert!(held.status.success(), "{held_text}");
    assert!(held_text.contains("Checkpoint loaded: false"));
    assert!(held_text.contains("Forwards 0"));
    assert!(held_text.contains("Neural standing: unverified. Asserted: false."));
    assert!(!held_text.contains("Asserted: true"));

    let verified = std::env::temp_dir().join(format!("maslow_v0116_verified_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&verified);
    std::fs::create_dir_all(&verified).unwrap();
    let mut agreed = maslow::foundation::Session::open();
    assert!(agreed.admit_neural("sky", "day", "is", "blue"));
    assert!(agreed.note_external(b"sky is blue at day"));
    agreed.save(&verified.join(maslow::acquire::LEDGER)).unwrap();
    let said = Command::new(bin).arg("acquire-reload").current_dir(&verified).output().unwrap();
    let said_text = String::from_utf8_lossy(&said.stdout);
    assert!(said.status.success(), "{said_text}");
    assert!(said_text.contains("Checkpoint loaded: false"));
    assert!(said_text.contains("Forwards 0"));
    assert!(said_text.contains("Neural standing: consistent. Asserted: true. sky is blue at day"));
    let contradicted = std::env::temp_dir().join(format!("maslow_v0118_contradicted_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&contradicted);
    std::fs::create_dir_all(&contradicted).unwrap();
    let mut conflict = maslow::foundation::Session::open();
    assert!(conflict.admit_neural("sky", "day", "is", "blue"));
    assert!(conflict.note_external(b"sky is green at day"));
    conflict.save(&contradicted.join(maslow::acquire::LEDGER)).unwrap();
    let held_back = Command::new(bin).arg("acquire-reload").current_dir(&contradicted).output().unwrap();
    let held_back_text = String::from_utf8_lossy(&held_back.stdout);
    assert!(held_back.status.success(), "{held_back_text}");
    assert!(held_back_text.contains("Checkpoint loaded: false"));
    assert!(held_back_text.contains("Forwards 0"));
    assert!(held_back_text.contains("Neural standing: contradicted. Asserted: false."));
    let _ = std::fs::remove_dir_all(&unverified);
    let _ = std::fs::remove_dir_all(&verified);
    let _ = std::fs::remove_dir_all(&contradicted);
}
