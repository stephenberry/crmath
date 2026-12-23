//! Computes crmath's output digests and compares them with `goldens/`.
//!
//! ```text
//! crmath-digest                 # check every function against the goldens
//! crmath-digest --write         # rewrite the goldens (only after a verified change)
//! crmath-digest --sample        # check the quick sampled digests instead
//! crmath-digest f32::exp2 ...   # only the named functions
//! crmath-digest --via <command>  # run `<command> [--sample] <function>` per function
//! ```
//!
//! One-argument `f32` functions are checked against `goldens/f32-unary.txt`,
//! two-argument ones, `powi` and `pow` among them, against `f32-binary.txt`,
//! one-argument `f64` functions against `f64-unary.txt`, two-argument ones
//! against `f64-binary.txt`, and `mul_add` against `f32-ternary.txt` and
//! `f64-ternary.txt`, in the same directory. Each
//! golden line is `<function> <all|sample> <digest in hex>`. Run it in
//! release mode: a full one-argument digest evaluates a function 2^32 times.
//! Runs on all cores but two, or as many threads as `CRMATH_DIGEST_THREADS`
//! says (`all` for every core).
//!
//! `--via` takes the rest of the command line as a command that runs a build
//! of this tool for another target, such as `wasmtime run crmath-digest.wasm`
//! for wasm32, which has no threads. It runs that command once per function,
//! on as many threads at once, and checks that each reports a match.

use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use crmath_digest::{
    BINARY_F32, BINARY_F64, POW_F32, POWI_F32, TERNARY_F32, TERNARY_F64, UNARY_F32, UNARY_F64,
    UNARY_PAIR_F32, digest_all, digest_all_pair, digest_binary, digest_f64, digest_f64_binary,
    digest_pow, digest_powi, digest_sample, digest_sample_pair, digest_ternary_f32,
    digest_ternary_f64,
};

/// The one-argument goldens, from `CRMATH_GOLDENS` if set.
fn unary_path() -> PathBuf {
    std::env::var_os("CRMATH_GOLDENS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../goldens/f32-unary.txt"),
        PathBuf::from,
    )
}

/// The header of each goldens file.
const HEADER: &str = "# Output digests of crmath's functions; see crates/digest.\n\
     # Regenerate with `cargo run --release -p crmath-digest -- --write [--sample]`\n\
     # only after the change behind them has been verified against MPFR.\n";

/// A function's name and the computation of its digest.
type Job<'a> = (&'static str, Box<dyn Fn() -> u64 + 'a>);

/// The outcome of checking one goldens file.
struct Tally {
    checked: usize,
    failures: usize,
}

/// Computes the digest of each `(name, compute)` in `jobs` and checks it
/// against the goldens in `path` (or rewrites them with `write`, keeping the
/// other lines).
fn run(path: &Path, kind: &str, write: bool, jobs: &[Job<'_>]) -> Result<Tally, String> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    // (function, kind) -> digest, keeping every line so --write preserves the others.
    let mut goldens: BTreeMap<(String, String), String> = BTreeMap::new();
    for line in text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if let [name, k, digest] = parts[..] {
            goldens.insert((name.to_owned(), k.to_owned()), digest.to_owned());
        } else {
            return Err(format!("{}: malformed line `{line}`", path.display()));
        }
    }
    let mut tally = Tally {
        checked: 0,
        failures: 0,
    };
    for (name, compute) in jobs {
        let started = Instant::now();
        let got = format!("{:016x}", compute());
        let secs = started.elapsed().as_secs_f64();
        let key = ((*name).to_owned(), kind.to_owned());
        tally.checked += 1;
        match goldens.get(&key) {
            _ if write => println!("{name} {kind} {got} ({secs:.1} s)"),
            Some(want) if *want == got => println!("ok   {name} {kind} {got} ({secs:.1} s)"),
            Some(want) => {
                println!("FAIL {name} {kind} {got}, golden {want}");
                tally.failures += 1;
            }
            None => {
                println!("MISSING {name} {kind} {got} (no golden)");
                tally.failures += 1;
            }
        }
        goldens.insert(key, got);
    }
    if write && !jobs.is_empty() {
        let mut out = String::from(HEADER);
        for ((name, k), digest) in &goldens {
            out.push_str(&format!("{name} {k} {digest}\n"));
        }
        std::fs::write(path, out)
            .map_err(|err| format!("cannot write {}: {err}", path.display()))?;
        println!("wrote {}", path.display());
    }
    Ok(tally)
}

/// Runs `via` with `--sample` (if `sample`) and each of `names` appended, up
/// to `threads` at once, and returns how many did not report a match. Each
/// run's report is printed as it finishes.
fn run_via(via: &[String], names: &[&str], sample: bool, threads: usize) -> usize {
    let next = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    let stdout = Mutex::new(());
    let work = || {
        while let Some(&name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
            let mut command = Command::new(&via[0]);
            command.args(&via[1..]);
            if sample {
                command.arg("--sample");
            }
            let report = match command.arg(name).output() {
                Err(err) => Err(format!("FAIL {name}: cannot run `{}`: {err}", via[0])),
                Ok(out) => {
                    let text = String::from_utf8_lossy(&out.stdout);
                    // One `ok` line and success, or the child's own words.
                    let mut lines = text
                        .lines()
                        .filter(|l| ["ok ", "FAIL", "MISSING"].iter().any(|p| l.starts_with(p)));
                    match (lines.next(), lines.next()) {
                        (Some(line), None) if out.status.success() && line.starts_with("ok ") => {
                            Ok(line.to_owned())
                        }
                        _ => Err(format!(
                            "FAIL {name}: `{}` exited with {}\n{text}{}",
                            via[0],
                            out.status,
                            String::from_utf8_lossy(&out.stderr)
                        )),
                    }
                }
            };
            let _lock = stdout.lock().unwrap_or_else(PoisonError::into_inner);
            match report {
                Ok(line) => println!("{line}"),
                Err(report) => {
                    println!("{}", report.trim_end());
                    failures.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
    failures.into_inner()
}

fn main() -> ExitCode {
    let mut write = false;
    let mut sample = false;
    let mut only = Vec::new();
    let mut via = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--write" => write = true,
            "--sample" => sample = true,
            "--via" => {
                via.extend(args.by_ref());
                if via.is_empty() {
                    eprintln!("`--via` needs a command");
                    return ExitCode::from(2);
                }
            }
            name if !name.starts_with('-') => only.push(name.to_owned()),
            other => {
                eprintln!("unknown option `{other}`");
                return ExitCode::from(2);
            }
        }
    }
    if write && !via.is_empty() {
        eprintln!("`--write` cannot be combined with `--via`");
        return ExitCode::from(2);
    }
    let kind = if sample { "sample" } else { "all" };
    let wanted = |name: &str| only.is_empty() || only.iter().any(|o| o == name);

    let threads = crmath_digest::threads();
    let unary: Vec<Job<'_>> = UNARY_F32
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = if sample {
                Box::new(move || digest_sample(func))
            } else {
                Box::new(move || digest_all(func.f, threads))
            };
            (func.name, compute)
        })
        .chain(UNARY_PAIR_F32.iter().flat_map(|func| {
            // One pass computes both values' digests; the first job to run
            // computes them, and the other reads its value.
            let both: Rc<OnceCell<[u64; 2]>> = Rc::default();
            let compute = move || {
                if sample {
                    digest_sample_pair(func)
                } else {
                    digest_all_pair(func.f, threads)
                }
            };
            [0, 1].map(|i| {
                let both = Rc::clone(&both);
                let job: Job<'_> = (
                    func.names[i],
                    Box::new(move || both.get_or_init(compute)[i]),
                );
                job
            })
        }))
        .filter(|(name, _)| wanted(name))
        .collect();
    let binary: Vec<Job<'_>> = BINARY_F32
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_binary(func, sample));
            (func.name, compute)
        })
        .chain(
            POWI_F32
                .iter()
                .filter(|func| wanted(func.name))
                .map(|func| {
                    let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_powi(func, sample));
                    (func.name, compute)
                }),
        )
        .chain(POW_F32.iter().filter(|func| wanted(func.name)).map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_pow(func, sample));
            (func.name, compute)
        }))
        .collect();

    let unary_f64: Vec<Job<'_>> = UNARY_F64
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_f64(func, sample));
            (func.name, compute)
        })
        .collect();
    let binary_f64: Vec<Job<'_>> = BINARY_F64
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_f64_binary(func, sample));
            (func.name, compute)
        })
        .collect();
    let ternary: Vec<Job<'_>> = TERNARY_F32
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_ternary_f32(func, sample));
            (func.name, compute)
        })
        .collect();
    let ternary_f64: Vec<Job<'_>> = TERNARY_F64
        .iter()
        .filter(|func| wanted(func.name))
        .map(|func| {
            let compute: Box<dyn Fn() -> u64> = Box::new(move || digest_ternary_f64(func, sample));
            (func.name, compute)
        })
        .collect();

    if !via.is_empty() {
        let names: Vec<&str> = [
            &unary,
            &binary,
            &unary_f64,
            &binary_f64,
            &ternary,
            &ternary_f64,
        ]
        .into_iter()
        .flatten()
        .map(|(name, _)| *name)
        .collect();
        let failures = run_via(&via, &names, sample, threads);
        return summary(names.len(), failures);
    }

    let unary_path = unary_path();
    let binary_path = unary_path.with_file_name("f32-binary.txt");
    let f64_path = unary_path.with_file_name("f64-unary.txt");
    let f64_binary_path = unary_path.with_file_name("f64-binary.txt");
    let ternary_path = unary_path.with_file_name("f32-ternary.txt");
    let f64_ternary_path = unary_path.with_file_name("f64-ternary.txt");
    let mut checked = 0;
    let mut failures = 0;
    for (path, jobs) in [
        (&unary_path, &unary),
        (&binary_path, &binary),
        (&f64_path, &unary_f64),
        (&f64_binary_path, &binary_f64),
        (&ternary_path, &ternary),
        (&f64_ternary_path, &ternary_f64),
    ] {
        match run(path, kind, write, jobs) {
            Ok(tally) => {
                checked += tally.checked;
                failures += tally.failures;
            }
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        }
    }
    if write {
        return ExitCode::SUCCESS;
    }
    summary(checked, failures)
}

/// Prints the closing summary, so a failure is visible even when only the end
/// of the output is kept.
fn summary(checked: usize, failures: usize) -> ExitCode {
    if failures == 0 {
        println!("all {checked} digests match");
        ExitCode::SUCCESS
    } else {
        println!("{failures} of {checked} digests do not match a golden");
        ExitCode::FAILURE
    }
}
