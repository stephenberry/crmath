//! Regenerates crmath's tables and polynomial coefficients from the Sollya
//! scripts in `tools/gen/sollya/`.
//!
//! ```text
//! cargo run -p crmath-gen            # rewrite every generated file
//! cargo run -p crmath-gen -- --check # fail if any generated file is stale
//! ```
//!
//! Each script prints a record stream (documented in `common.sollya`) holding
//! exact binary64 bit patterns, which this driver renders as Rust constants.
//! Sollya must be on `PATH`, or named by the `SOLLYA` environment variable.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Each generator script and the library file it produces, relative to the
/// workspace root.
const JOBS: &[Job] = &[
    Job {
        script: "exp2f.sollya",
        output: "crates/crmath/src/f32/tables/exp2.rs",
    },
    Job {
        script: "expf.sollya",
        output: "crates/crmath/src/f32/tables/exp.rs",
    },
    Job {
        script: "exp10f.sollya",
        output: "crates/crmath/src/f32/tables/exp10.rs",
    },
    Job {
        script: "expm1f.sollya",
        output: "crates/crmath/src/f32/tables/exp_m1.rs",
    },
    Job {
        script: "log2f.sollya",
        output: "crates/crmath/src/f32/tables/log2.rs",
    },
    Job {
        script: "lnf.sollya",
        output: "crates/crmath/src/f32/tables/ln.rs",
    },
    Job {
        script: "log10f.sollya",
        output: "crates/crmath/src/f32/tables/log10.rs",
    },
    Job {
        script: "ln1pf.sollya",
        output: "crates/crmath/src/f32/tables/ln_1p.rs",
    },
    Job {
        script: "cbrtf.sollya",
        output: "crates/crmath/src/f32/tables/cbrt.rs",
    },
    Job {
        script: "trigf.sollya",
        output: "crates/crmath/src/f32/tables/trig.rs",
    },
    Job {
        script: "invtrigf.sollya",
        output: "crates/crmath/src/f32/tables/inv_trig.rs",
    },
    Job {
        script: "hyperbolicf.sollya",
        output: "crates/crmath/src/f32/tables/hyperbolic.rs",
    },
    Job {
        script: "powf.sollya",
        output: "crates/crmath/src/f32/tables/pow.rs",
    },
    Job {
        script: "fixed.sollya",
        output: "crates/crmath/src/common/fixed_tables.rs",
    },
    Job {
        script: "exp2.sollya",
        output: "crates/crmath/src/f64/tables/exp2.rs",
    },
    Job {
        script: "log2.sollya",
        output: "crates/crmath/src/f64/tables/log2.rs",
    },
    Job {
        script: "exp.sollya",
        output: "crates/crmath/src/f64/tables/exp.rs",
    },
    Job {
        script: "log.sollya",
        output: "crates/crmath/src/f64/tables/log.rs",
    },
    Job {
        script: "cbrt.sollya",
        output: "crates/crmath/src/f64/tables/cbrt.rs",
    },
    Job {
        script: "trig.sollya",
        output: "crates/crmath/src/f64/tables/trig.rs",
    },
    Job {
        script: "atan.sollya",
        output: "crates/crmath/src/f64/tables/atan.rs",
    },
    Job {
        script: "asin.sollya",
        output: "crates/crmath/src/f64/tables/asin.rs",
    },
];

struct Job {
    script: &'static str,
    output: &'static str,
}

fn main() -> ExitCode {
    let check = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--check") => true,
        Some(other) => {
            eprintln!("unknown argument `{other}`; usage: crmath-gen [--check]");
            return ExitCode::from(2);
        }
    };
    let root = workspace_root();
    let mut stale = 0_usize;
    for job in JOBS {
        let rendered = match generate(&root, job) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("{}: {err}", job.script);
                return ExitCode::FAILURE;
            }
        };
        let path = root.join(job.output);
        let current = std::fs::read_to_string(&path).unwrap_or_default();
        if current == rendered {
            println!("up to date: {}", job.output);
        } else if check {
            eprintln!("stale: {} (run `cargo run -p crmath-gen`)", job.output);
            stale += 1;
        } else if let Err(err) = std::fs::write(&path, rendered) {
            eprintln!("cannot write {}: {err}", path.display());
            return ExitCode::FAILURE;
        } else {
            println!("wrote: {}", job.output);
        }
    }
    if stale == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Runs one script and renders its records as a Rust source file.
fn generate(root: &Path, job: &Job) -> Result<String, String> {
    let sollya = std::env::var("SOLLYA").unwrap_or_else(|_| "sollya".to_owned());
    let dir = root.join("tools/gen/sollya");
    let out = Command::new(&sollya)
        .arg("--warnonstderr")
        .arg(job.script)
        .current_dir(&dir)
        .output()
        .map_err(|err| format!("cannot run `{sollya}`: {err}"))?;
    let stdout = String::from_utf8(out.stdout).map_err(|err| err.to_string())?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "sollya exited with {}:\n{stderr}{stdout}",
            out.status
        ));
    }
    let records = parse(&stdout)?;
    Ok(render(job, &records))
}

enum Record {
    Scalar {
        name: String,
        ty: String,
        value: String,
        doc: Vec<String>,
    },
    /// An array, or with `single` a constant holding its one element.
    Array {
        name: String,
        kind: Kind,
        single: bool,
        doc: Vec<String>,
        elements: Vec<Element>,
    },
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F64,
    DoubleDouble,
    U64,
    U8,
    /// Two doubles, not a double-double: no relation between them is checked.
    F64x2,
    /// Three doubles, not a double-double: no relation between them is checked.
    F64x3,
    /// A row of `n` doubles, `f64[n]` in the record stream, as `[f64; n]`.
    F64Row(usize),
    /// An unsigned fixed-point value in `[0, 4)` with 382 fractional bits,
    /// as six `u64` limbs, least significant first.
    Fixed6,
}

impl Kind {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "f64" => Some(Self::F64),
            "dd" => Some(Self::DoubleDouble),
            "u64" => Some(Self::U64),
            "u8" => Some(Self::U8),
            "f64x2" => Some(Self::F64x2),
            "f64x3" => Some(Self::F64x3),
            "fx6" => Some(Self::Fixed6),
            _ => {
                let n = text.strip_prefix("f64[")?.strip_suffix(']')?.parse().ok()?;
                (n > 0).then_some(Self::F64Row(n))
            }
        }
    }

    /// The Rust type of one element.
    fn rust_type(self) -> String {
        match self {
            Self::F64 => "f64".into(),
            Self::DoubleDouble => "(f64, f64)".into(),
            Self::U64 => "u64".into(),
            Self::U8 => "u8".into(),
            Self::F64x2 => "(f64, f64)".into(),
            Self::F64x3 => "(f64, f64, f64)".into(),
            Self::F64Row(n) => format!("[f64; {n}]"),
            Self::Fixed6 => "[u64; 6]".into(),
        }
    }
}

struct Element {
    bits: Vec<u64>,
    label: String,
}

fn parse(text: &str) -> Result<Vec<Record>, String> {
    let mut records: Vec<Record> = Vec::new();
    let mut open: Option<(Record, usize)> = None;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        let at = |msg: &str| format!("line {}: {msg}: `{line}`", n + 1);
        if line.is_empty() {
            continue;
        }
        if line.starts_with("error") {
            return Err(at("the script reported an error"));
        }
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match head {
            "doc" => {
                let target = match open.as_mut() {
                    Some((record, _)) => Some(record),
                    None => records.last_mut(),
                };
                match target {
                    Some(Record::Scalar { doc, .. } | Record::Array { doc, .. }) => {
                        doc.push(rest.to_owned());
                    }
                    None => return Err(at("doc before any item")),
                }
            }
            "scalar" => {
                if open.is_some() {
                    return Err(at("scalar inside an item"));
                }
                let mut parts = rest.split_whitespace();
                let (Some(name), Some(ty), Some(value), None) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    return Err(at("expected `scalar <name> <type> <value>`"));
                };
                records.push(Record::Scalar {
                    name: name.to_owned(),
                    ty: ty.to_owned(),
                    value: value.to_owned(),
                    doc: Vec::new(),
                });
            }
            "item" => {
                if open.is_some() {
                    return Err(at("item inside an item"));
                }
                let mut parts = rest.split_whitespace();
                let (Some(name), Some(kind), Some(count), None) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    return Err(at("expected `item <name> <kind> <count>`"));
                };
                let kind = Kind::parse(kind).ok_or_else(|| at("unknown kind"))?;
                let count: usize = count.parse().map_err(|_| at("bad count"))?;
                let record = Record::Array {
                    name: name.to_owned(),
                    kind,
                    single: false,
                    doc: Vec::new(),
                    elements: Vec::new(),
                };
                open = Some((record, count));
            }
            "value" => {
                if open.is_some() {
                    return Err(at("value inside an item"));
                }
                let mut parts = rest.split_whitespace();
                let (Some(name), Some(kind), None) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(at("expected `value <name> <kind>`"));
                };
                let kind = Kind::parse(kind).ok_or_else(|| at("unknown kind"))?;
                let record = Record::Array {
                    name: name.to_owned(),
                    kind,
                    single: true,
                    doc: Vec::new(),
                    elements: Vec::new(),
                };
                open = Some((record, 1));
            }
            "end" => {
                let Some((record, count)) = open.take() else {
                    return Err(at("end without item"));
                };
                if let Record::Array { elements, .. } = &record
                    && elements.len() != count
                {
                    return Err(at(&format!(
                        "item declared {count} elements but has {}",
                        elements.len()
                    )));
                }
                records.push(record);
            }
            _ => {
                let Some((Record::Array { kind, elements, .. }, _)) = open.as_mut() else {
                    return Err(at("element outside an item"));
                };
                let (values, label) = line
                    .split_once('#')
                    .ok_or_else(|| at("element without `# label`"))?;
                let bits = values
                    .split_whitespace()
                    .map(|v| v.parse::<u64>().map_err(|_| at("bad bit pattern")))
                    .collect::<Result<Vec<_>, _>>()?;
                let want = match kind {
                    Kind::F64 | Kind::U64 | Kind::U8 => 1,
                    Kind::DoubleDouble => 2,
                    Kind::F64x2 => 2,
                    Kind::F64x3 => 3,
                    Kind::F64Row(n) => *n,
                    Kind::Fixed6 => 6,
                };
                if bits.len() != want {
                    return Err(at("wrong number of values for the item kind"));
                }
                if *kind == Kind::U8 && bits[0] > u64::from(u8::MAX) {
                    return Err(at("value out of range for u8"));
                }
                if let (Kind::DoubleDouble, [hi, lo]) = (*kind, &bits[..]) {
                    let (hi, lo) = (f64::from_bits(*hi), f64::from_bits(*lo));
                    if hi + lo != hi {
                        return Err(at("double-double is not normalized"));
                    }
                }
                elements.push(Element {
                    bits,
                    label: label.trim().to_owned(),
                });
            }
        }
    }
    if open.is_some() {
        return Err("unterminated item at end of output".to_owned());
    }
    Ok(records)
}

fn render(job: &Job, records: &[Record]) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "// @generated by `cargo run -p crmath-gen` from `tools/gen/sollya/{}`.",
        job.script
    );
    let _ = writeln!(s, "// Do not edit: change the script and regenerate.");
    for record in records {
        s.push('\n');
        match record {
            Record::Scalar {
                name,
                ty,
                value,
                doc,
            } => {
                write_doc(&mut s, doc);
                let _ = writeln!(s, "pub(crate) const {name}: {ty} = {value};");
            }
            Record::Array {
                name,
                kind,
                single,
                doc,
                elements,
            } => {
                write_doc(&mut s, doc);
                let ty = kind.rust_type();
                if let (true, [el]) = (*single, elements.as_slice()) {
                    let _ = writeln!(
                        s,
                        "pub(crate) const {name}: {ty} = {}; // {}",
                        element(*kind, el),
                        comment(*kind, el)
                    );
                } else {
                    let _ = writeln!(s, "pub(crate) const {name}: [{ty}; {}] = [", elements.len());
                    for el in elements {
                        let _ =
                            writeln!(s, "    {}, // {}", element(*kind, el), comment(*kind, el));
                    }
                    let _ = writeln!(s, "];");
                }
            }
        }
    }
    s
}

/// The Rust expression for one element.
fn element(kind: Kind, el: &Element) -> String {
    let floats = || -> Vec<String> {
        el.bits
            .iter()
            .map(|b| format!("f64::from_bits(0x{b:016x})"))
            .collect()
    };
    match kind {
        Kind::F64 => floats().join(""),
        Kind::DoubleDouble | Kind::F64x2 | Kind::F64x3 => format!("({})", floats().join(", ")),
        Kind::F64Row(_) => format!("[{}]", floats().join(", ")),
        Kind::U64 => el.bits.iter().map(|b| format!("0x{b:016x}")).collect(),
        Kind::U8 => el.bits.iter().map(|b| format!("{b}")).collect(),
        Kind::Fixed6 => format!(
            "[{}]",
            el.bits
                .iter()
                .map(|b| format!("0x{b:016x}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The trailing comment for one element: its label, and for floats the
/// (leading) value in decimal.
fn comment(kind: Kind, el: &Element) -> String {
    match (kind, el.bits.first()) {
        (
            Kind::F64 | Kind::DoubleDouble | Kind::F64x2 | Kind::F64x3 | Kind::F64Row(_),
            Some(&bits),
        ) => {
            format!("{}: {:e}", el.label, f64::from_bits(bits))
        }
        _ => el.label.clone(),
    }
}

fn write_doc(s: &mut String, doc: &[String]) {
    for line in doc {
        let _ = writeln!(s, "/// {line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regenerating every table reproduces the committed files exactly.
    /// Skipped, with a note, where Sollya is not installed.
    #[test]
    fn generated_files_are_current() {
        let sollya = std::env::var("SOLLYA").unwrap_or_else(|_| "sollya".to_owned());
        if Command::new(&sollya).arg("--help").output().is_err() {
            eprintln!("skipped: `{sollya}` not found");
            return;
        }
        let root = workspace_root();
        for job in JOBS {
            let rendered = generate(&root, job).unwrap_or_else(|err| panic!("{err}"));
            let current = std::fs::read_to_string(root.join(job.output)).unwrap_or_default();
            assert!(
                current == rendered,
                "{} is stale; run `cargo run -p crmath-gen`",
                job.output
            );
        }
    }
}
