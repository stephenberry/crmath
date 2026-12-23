//! `cargo test` checks the sampled digests against `goldens/`, so a change to
//! any function's output fails the ordinary test run, not only a digest run.
//! The sample covers every exponent, each function's hard cases and the edge
//! pairs; the full digests stay with `crmath-digest` in release mode.

use std::process::Command;

#[test]
fn sampled_digests_match_goldens() {
    let output = Command::new(env!("CARGO_BIN_EXE_crmath-digest"))
        .arg("--sample")
        .output()
        .unwrap_or_else(|err| panic!("cannot run crmath-digest: {err}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let failures: Vec<&str> = stdout
        .lines()
        .filter(|line| !line.starts_with("ok "))
        .collect();
    assert!(
        output.status.success(),
        "crmath-digest --sample failed:\n{}\n{stderr}",
        failures.join("\n")
    );
}
