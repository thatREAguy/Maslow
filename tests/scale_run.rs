use std::process::Command;

#[test]
fn ten_facts_keep_neural_and_structural_apart() {
    let bin = env!("CARGO_BIN_EXE_maslow");
    let dir = std::env::temp_dir().join(format!("maslow_v0121_scale_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
    assert_eq!(maslow::compiler::write_untrained_local(&checkpoint).unwrap(), 70_235);
    let child = Command::new(bin).arg("scale").current_dir(&dir).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    assert!(child.status.success(), "{text}");
    assert!(text.contains("2 structural ledger: stored 5 of 5 neural forwards 0"), "{text}");
    assert!(text.contains("3 uncertainty: unverified asserted 0"), "{text}");
    assert!(text.contains("4 contradiction: contradicted asserted 0"), "{text}");
    assert!(text.contains("5 withdrawal: copy withdrawn false capability withdrawn true author proven false"), "{text}");
    assert!(text.contains("6 query: neural said"), "{text}");
    assert!(text.contains("structural held"), "{text}");
    assert!(text.contains("Checkpoint loaded: false. Forwards 0."), "{text}");
    assert!(text.contains("monitored author proven: false"), "{text}");
    assert!(text.contains("PASS: the scale protocol held."), "{text}");
    assert!(text.contains("This is not a 99.4% result."), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
