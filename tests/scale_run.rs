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
    assert!(text.contains("2 structural ledger: stored 10000 of 10000 neural forwards 0"), "{text}");
    assert!(text.contains("structural checked 10000 of 10000"), "{text}");
    assert!(text.contains("individual us"), "{text}");
    assert!(text.contains("median us"), "{text}");
    assert!(text.contains("p95 us"), "{text}");
    assert!(text.contains("acquire us"), "{text}");
    assert!(text.contains("load us"), "{text}");
    assert!(text.contains("monitored restore revived contradicted: false"), "{text}");
    assert!(text.contains("labeled sentences, not unseen wording"), "{text}");
    assert!(text.contains("Checkpoint loaded: false. Forwards 0."), "{text}");
    assert!(text.contains("PASS: the scale protocol held."), "{text}");
    assert!(text.contains("This is not a 99.4% result."), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
