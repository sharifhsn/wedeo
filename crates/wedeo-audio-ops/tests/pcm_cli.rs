use std::io::Write;
use std::process::{Command, Output, Stdio};

fn pipe(rate: u32, channels: u16, bytes: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_wedeo-pcm"))
        .args([rate.to_string(), channels.to_string(), "-".into()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn validates_whole_input_and_drains_on_eof() {
    for (rate, ch, data) in [
        (7999, 1, vec![]),
        (96001, 1, vec![]),
        (16000, 3, vec![]),
        (8000, 1, vec![]),
        (16000, 2, vec![0; 2]),
        (8000, 1, vec![0; 8000 * 24 + 2]),
    ] {
        let out = pipe(rate, ch, &data);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
    }
    let stereo: Vec<u8> = [-32768_i16, 32767, 1, 2, -2, -1]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    assert_eq!(pipe(16000, 2, &stereo).stdout, [0, 0, 2, 0, 255, 255]);
    for (frames, expected) in [(1, 0), (125635, 91163)] {
        let input = 1234_i16.to_le_bytes().repeat(frames);
        let out = pipe(22050, 1, &input);
        assert!(out.status.success());
        assert_eq!(out.stdout, 1234_i16.to_le_bytes().repeat(expected));
    }
}
