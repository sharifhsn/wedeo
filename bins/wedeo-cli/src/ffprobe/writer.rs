use super::{Error, JsonValue, Result};
use std::io::Write;

pub(super) enum Style {
    Json {
        compact: bool,
    },
    Delimited {
        section: bool,
        keys: bool,
        separator: char,
        csv: bool,
    },
    Default {
        wrappers: bool,
        keys: bool,
    },
}

impl Style {
    pub(super) fn parse(value: &str) -> Result<Self> {
        let (name, opts) = value.split_once('=').unwrap_or((value, ""));
        if name == "json" && matches!(opts, "" | "compact=0" | "compact=1") {
            return Ok(Self::Json {
                compact: opts == "compact=1",
            });
        }
        if matches!(name, "compact" | "csv") {
            let csv = name == "csv";
            let (mut section, mut keys, mut separator) = (true, !csv, if csv { ',' } else { '|' });
            for opt in opts.split(':').filter(|s| !s.is_empty()) {
                let (key, val) = opt.split_once('=').unwrap_or((opt, ""));
                match (key, val) {
                    ("p" | "print_section", "1" | "0") => section = val == "1",
                    ("nk" | "nokey", "1" | "0") => keys = val == "0",
                    ("s" | "item_sep", s) if s.len() == 1 => separator = s.as_bytes()[0] as char,
                    _ => {
                        return Err(Error::unsupported(
                            "ffprobe",
                            format!("unsupported writer option '{opt}'"),
                        ));
                    }
                }
            }
            return Ok(Self::Delimited {
                section,
                keys,
                separator,
                csv,
            });
        }
        if name != "default" {
            return Err(Error::unsupported(
                "ffprobe",
                format!("unsupported writer '{value}'"),
            ));
        }
        let (mut wrappers, mut keys) = (true, true);
        for opt in opts.split(':').filter(|o| !o.is_empty()) {
            match opt {
                "noprint_wrappers=1" | "nw=1" => wrappers = false,
                "noprint_wrappers=0" | "nw=0" => wrappers = true,
                "nokey=1" | "nk=1" => keys = false,
                "nokey=0" | "nk=0" => keys = true,
                _ => {
                    return Err(Error::unsupported(
                        "ffprobe",
                        format!("unsupported writer option '{opt}'"),
                    ));
                }
            }
        }
        Ok(Self::Default { wrappers, keys })
    }
    pub(super) fn record(
        &self,
        out: &mut dyn Write,
        section: &str,
        object: &JsonValue,
        first: bool,
    ) -> std::io::Result<()> {
        match self {
            Self::Json { compact } => {
                if !first {
                    write!(out, ",")?;
                }
                write!(
                    out,
                    "\n{}",
                    if *compact {
                        object.to_compact()
                    } else {
                        object.to_pretty()
                    }
                )
            }
            Self::Delimited {
                section: print_section,
                keys,
                separator,
                csv,
            } => {
                let mut columns = Vec::new();
                if *print_section {
                    columns.push(section.to_owned());
                }
                for (key, value) in object.as_obj().unwrap_or_default() {
                    match value {
                        JsonValue::Arr(rows) if key == "side_data_list" => {
                            for row in rows {
                                let kind = row
                                    .get("side_data_type")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("Skip Samples")
                                    .to_ascii_lowercase()
                                    .replace(' ', "_");
                                for (k, v) in row.as_obj().unwrap_or_default() {
                                    columns.push(column(
                                        &format!("side_datum/{kind}:{k}"),
                                        v,
                                        *keys,
                                        *separator,
                                        *csv,
                                    ));
                                }
                            }
                        }
                        JsonValue::Obj(tags) if key == "tags" => {
                            for (k, v) in tags {
                                columns.push(column(
                                    &format!("tag:{k}"),
                                    v,
                                    *keys,
                                    *separator,
                                    *csv,
                                ));
                            }
                        }
                        v => columns.push(column(key, v, *keys, *separator, *csv)),
                    }
                }
                writeln!(out, "{}", columns.join(&separator.to_string()))
            }
            Self::Default { wrappers, keys } => {
                let label = section.to_ascii_uppercase();
                if *wrappers {
                    writeln!(out, "[{label}]")?;
                }
                for (k, v) in object.as_obj().unwrap_or_default() {
                    match v {
                        JsonValue::Arr(rows) if k == "side_data_list" => {
                            for row in rows {
                                self.record(out, "SIDE_DATA", row, true)?;
                            }
                        }
                        JsonValue::Obj(tags) if k == "tags" => {
                            for (tag, value) in tags {
                                if *keys {
                                    write!(out, "TAG:{tag}=")?;
                                }
                                writeln!(out, "{}", value.as_str().unwrap_or(""))?;
                            }
                        }
                        _ => {
                            if *keys {
                                write!(out, "{k}=")?;
                            }
                            match v {
                                JsonValue::Null => writeln!(out, "N/A")?,
                                JsonValue::Str(s) => writeln!(out, "{s}")?,
                                _ => writeln!(out, "{}", v.to_compact())?,
                            }
                        }
                    }
                }
                if *wrappers {
                    writeln!(out, "[/{label}]")?;
                }
                Ok(())
            }
        }
    }
}

fn column(key: &str, value: &JsonValue, keys: bool, sep: char, csv: bool) -> String {
    let text = match value {
        JsonValue::Null => "N/A".to_string(),
        JsonValue::Str(s) => s.clone(),
        v => v.to_compact(),
    };
    let escaped = if csv {
        if text.contains([sep, '"', '\n', '\r']) {
            format!("\"{}\"", text.replace('"', "\"\""))
        } else {
            text
        }
    } else {
        let mut out = String::new();
        for c in text.chars() {
            match c {
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\\' => out.push_str("\\\\"),
                c if c == sep => {
                    out.push('\\');
                    out.push(c);
                }
                c => out.push(c),
            }
        }
        out
    };
    if keys {
        format!("{key}={escaped}")
    } else {
        escaped
    }
}
