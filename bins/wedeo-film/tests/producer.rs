use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn submit(format: &str, count: &str, path: &Path, data: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wedeo-film"))
        .args([format, "16", "16", count])
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(data);
    child.wait_with_output().unwrap()
}

fn run(path: &Path, data: &[u8]) -> Output {
    submit("rgb24", "1", path, data)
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

#[test]
fn held_frames_match_raw_across_keyframes() {
    let tmp = tempfile::tempdir().unwrap();
    let mut raw = Vec::new();
    let mut held = Vec::new();
    for (repeat, value) in [(1_u32, 19), (25, 113), (23, 58)] {
        let image = [value; 768];
        held.extend_from_slice(&repeat.to_le_bytes());
        held.extend_from_slice(&image);
        for _ in 0..repeat {
            raw.extend_from_slice(&image);
        }
    }
    let reference = tmp.path().join("raw.mp4");
    let result = tmp.path().join("held.mp4");
    assert!(submit("rgb24", "49", &reference, &raw).status.success());
    assert!(
        submit("rgb24-repeat", "49", &result, &held)
            .status
            .success()
    );
    assert_eq!(
        std::fs::read(reference).unwrap(),
        std::fs::read(result).unwrap()
    );
}
#[test]
fn invalid_runs_never_publish() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("held.mp4");
    let record = [1_u32.to_le_bytes().as_slice(), &[128; 768]].concat();
    let trailing = [record.as_slice(), record.as_slice(), &[1]].concat();
    for bad in [
        vec![],
        vec![1, 0, 0],
        vec![0; 4],
        3_u32.to_le_bytes().to_vec(),
        u32::MAX.to_le_bytes().to_vec(),
        record[..771].to_vec(),
        record.clone(),
        trailing,
    ] {
        assert!(!submit("rgb24-repeat", "2", &p, &bad).status.success());
        assert!(!p.exists());
    }
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
}
