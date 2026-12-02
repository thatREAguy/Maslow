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
    assert!(agreed.note_external(b"sky is blue at day").is_some());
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
    assert!(conflict.note_external(b"sky is green at day").is_some());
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

#[test]
fn one_fact_changes_standing_across_separate_processes() {
    let bin = env!("CARGO_BIN_EXE_maslow");
    let dir = std::env::temp_dir().join(format!("maslow_v0119_life_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut session = maslow::foundation::Session::open();
    assert!(session.admit_neural("sky", "day", "is", "blue"));
    session.save(&dir.join(maslow::acquire::LIFE_LEDGER)).unwrap();
    std::fs::write(dir.join("support.txt"), b"sky is blue at day\n").unwrap();
    std::fs::write(dir.join("contradict.txt"), b"sky is green at day\n").unwrap();
    let expect = [
        ("2", "consistent", "Asserted: true", "0"),
        ("3", "consistent", "Asserted: true", "0"),
        ("4", "contradicted", "Asserted: false", "0"),
        ("5", "contradicted", "Asserted: false", "0"),
        ("6", "consistent", "Asserted: true", "0"),
        ("7", "consistent", "Asserted: true", "0"),
    ];
    for (step, standing, asserted, forwards) in expect {
        let child = Command::new(bin).args(["acquire-life-step", step]).current_dir(&dir).output().unwrap();
        let text = String::from_utf8_lossy(&child.stdout);
        assert!(child.status.success(), "{text}");
        assert!(text.contains("Checkpoint loaded: false"), "{text}");
        assert!(text.contains(&format!("Forwards {forwards}.")), "{text}");
        assert!(text.contains(&format!("Neural standing: {standing}. {asserted}.")), "{text}");
        if asserted.ends_with("true") {
            assert!(text.contains("Query: sky is blue at day"), "{text}");
        } else {
            assert!(text.contains("Query: withheld"), "{text}");
        }
    }
    assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|entry| entry.path().extension().and_then(|ext| ext.to_str()) != Some("safetensors")));
    let _ = std::fs::remove_dir_all(&dir);
}
