use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn run(path: &Path, data: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wedeo-film"))
        .args(["rgb24", "16", "16", "1"])
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(data);
    child.wait_with_output().unwrap()
}

#[test]
fn complete_frames_publish_once() {
    let tmp = tempfile::tempdir().unwrap();
    let output = tmp.path().join("film.mp4");
    for n in [0, 767, 769] {
        assert!(!run(&output, &vec![128; n]).status.success());
        assert!(!output.exists());
    }
    assert!(run(&output, &[128; 768]).status.success());
    let before = std::fs::read(&output).unwrap();
    for atom in [b"ftyp", b"moov", b"avcC", b"mdat"] {
        assert!(before.windows(4).any(|w| w == atom));
    }
    assert!(!run(&output, &[64; 768]).status.success());
    assert_eq!(before, std::fs::read(&output).unwrap());
}
