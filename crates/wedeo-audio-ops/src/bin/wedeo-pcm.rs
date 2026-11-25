#![forbid(unsafe_code)]
use std::fs::File;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use wedeo_audio_ops::pcm16k;

const USAGE: &str = "Usage: wedeo-pcm RATE CHANNELS [RAW_FILE|-]\nReads interleaved s16le (8000–96000 Hz, mono/stereo, up to 12 s). Writes mono 16000 Hz s16le to stdout. Input defaults to stdin.";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let rate = args.next().ok_or(USAGE)?;
    if rate == "--help" || rate == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if rate == "--version" {
        println!("wedeo-pcm {} (interface 1)", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let rate = rate.to_str().ok_or(USAGE)?.parse::<u32>()?;
    let channels = args.next().ok_or(USAGE)?;
    let channels = channels.to_str().ok_or(USAGE)?.parse::<u16>()?;
    let limit = pcm16k::input_limit(rate, channels)?;
    let path = args.next();
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    let reader: Box<dyn Read> = match path {
        Some(p) if p != "-" => Box::new(File::open(p)?),
        _ => Box::new(io::stdin().lock()),
    };
    let mut input = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut input)?;
    let output = pcm16k::convert(&input, rate, channels)?;
    let mut stdout = io::stdout().lock();
    stdout.write_all(&output)?;
    stdout.flush()?;
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("wedeo-pcm: {err}");
            ExitCode::FAILURE
        }
    }
}
