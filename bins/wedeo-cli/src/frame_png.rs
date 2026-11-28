//! Encode a single straight-alpha RGBA8 raster from Juice PAM or raw bytes.
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use wedeo::{Error, Result};

const NAME: &str = "frame-png";
const USAGE: &str = "Usage: wedeo frame-png [--rgba8 WIDTHxHEIGHT] <file|pipe:0>\nWrites a static sRGB PNG to stdout. Default input is P7 RGB_ALPHA PAM with MAXVAL 255.";

fn pam_header(input: &mut dyn BufRead) -> Result<(u32, u32)> {
    let invalid = || {
        Error::invalid_data(
            NAME,
            "expected a P7 RGB_ALPHA PAM header (DEPTH 4, MAXVAL 255)",
        )
    };
    let mut header = input.take(8192);
    let mut line = String::new();
    header
        .read_line(&mut line)
        .map_err(|e| Error::io(NAME, &e))?;
    if line.trim_end_matches(['\r', '\n']) != "P7" {
        return Err(invalid());
    }
    let mut fields = std::collections::BTreeMap::new();
    loop {
        line.clear();
        header
            .read_line(&mut line)
            .map_err(|e| Error::io(NAME, &e))?;
        if !line.ends_with('\n') {
            return Err(invalid());
        }
        let content = line
            .split_once('#')
            .map_or(line.as_str(), |(before, _)| before);
        let mut words = content.split_ascii_whitespace();
        let Some(key) = words.next() else { continue };
        if key == "ENDHDR" && words.next().is_none() {
            break;
        }
        let value = words.next().ok_or_else(invalid)?;
        if words.next().is_some()
            || !matches!(key, "WIDTH" | "HEIGHT" | "DEPTH" | "MAXVAL" | "TUPLTYPE")
            || fields.insert(key.to_owned(), value.to_owned()).is_some()
        {
            return Err(invalid());
        }
    }
    let get = |key| fields.get(key).map(String::as_str).ok_or_else(invalid);
    if get("DEPTH")? != "4" || get("MAXVAL")? != "255" || get("TUPLTYPE")? != "RGB_ALPHA" {
        return Err(invalid());
    }
    Ok((
        get("WIDTH")?.parse().map_err(|_| invalid())?,
        get("HEIGHT")?.parse().map_err(|_| invalid())?,
    ))
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let (path, size) = match args {
        [help] if matches!(help.as_str(), "--help" | "-h") => {
            println!("{USAGE}");
            return Ok(());
        }
        [path] => (path, None),
        [flag, size, path] if flag == "--rgba8" => (path, Some(crate::ops::parse_size(size)?)),
        _ => return Err(Error::invalid_argument(NAME, USAGE)),
    };
    let mut input: Box<dyn BufRead> = match path.as_str() {
        "-" | "pipe:0" => Box::new(io::stdin().lock()),
        path => Box::new(BufReader::new(
            File::open(path).map_err(|e| Error::io(NAME, &e))?,
        )),
    };
    let (width, height) = match size {
        Some(s) => s,
        None => pam_header(&mut input)?,
    };
    wedeo::write_rgba8_png(width, height, input, io::stdout().lock())
}
