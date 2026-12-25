//! `--repeat N` (`WI-062`): run an unattended job again and again until a run does not complete.
//!
//! A race that corrupts one run in five leaves nothing to look at in the other four. The wrapper starts the very
//! same command (`--agent`/`--offline`, the launcher and the application) up to N times, each with its own logbook
//! (`<output>-run<K>`), and stops at the first run whose outcome is not `completed`: that run's digest is the
//! output, with the failure rate seen so far. When every run completes it says so and prints the last digest.
//! Combine with `--jitter US` (random pauses in the MPI calls) to make orderings that are rare on a quiet machine
//! likely.

use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;

/// The arguments of the current command line for a child run: `--repeat` and the output path are taken out.
pub fn child_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            // the launcher and the application: theirs, whatever they are called
            out.extend(args[i..].iter().cloned());
            break;
        }
        match a.as_str() {
            "--repeat" | "-o" | "--output" => i += 2,
            _ if a.starts_with("--repeat=") || a.starts_with("--output=") => i += 1,
            _ if a.starts_with("-o") && a.len() > 2 && !a.starts_with("--") => i += 1,
            _ => {
                out.push(a.clone());
                i += 1;
            }
        }
    }
    out
}

/// The outcome of a finished run, from its stdout (the agent digest or the plain `--offline` summary).
pub fn outcome_of(stdout: &str) -> Option<String> {
    // `--agent --json`: the digest is one JSON object with an `outcome` string
    if stdout.trim_start().starts_with('{') {
        return serde_json::from_str::<serde_json::Value>(stdout.trim())
            .ok()
            .and_then(|v| v.get("outcome")?.as_str().map(String::from));
    }
    if let Some(rest) = stdout.split_once("**Outcome:** `").map(|(_, r)| r) {
        return rest.split_once('`').map(|(o, _)| o.to_string());
    }
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("outcome: "))
        .map(|l| l.split(' ').next().unwrap_or("").to_string())
}

pub fn run(repeat: u32, output: &Path) -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let base = child_args(&args);
    let exe = std::env::current_exe().context("locating the mpidbg executable")?;
    let n = repeat.max(1);
    let mut last = String::new();
    for r in 1..=n {
        let run_out = format!("{}-run{r}", output.display());
        let res = Command::new(&exe)
            .args(&base)
            .arg("-o")
            .arg(&run_out)
            .output()
            .with_context(|| format!("starting run {r}"))?;
        let stdout = String::from_utf8_lossy(&res.stdout).into_owned();
        let outcome = outcome_of(&stdout).unwrap_or_else(|| "error".into());
        eprintln!("run {r}/{n}: {outcome}");
        if outcome != "completed" {
            let header = format!(
                "# mpidbg repeat: run {r} of up to {n} did not complete ({outcome}); the {} run(s) before it completed, so the failure rate is about 1 in {r}\n",
                r - 1
            );
            // with `--json` stdout must stay a single JSON document: the header goes to stderr
            if stdout.trim_start().starts_with('{') {
                eprintln!("{header}");
            } else {
                println!("{header}");
            }
            print!("{stdout}");
            if !res.stderr.is_empty() {
                eprint!("{}", String::from_utf8_lossy(&res.stderr));
            }
            return Ok(());
        }
        last = stdout;
    }
    let header = format!("# mpidbg repeat: all {n} runs completed (no failure seen; the failure rate is below about 1 in {n})\n");
    if last.trim_start().starts_with('{') {
        eprintln!("{header}");
    } else {
        println!("{header}");
    }
    print!("{last}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn repeat_and_output_are_taken_out_of_the_child_arguments() {
        let a = v(&[
            "--agent", "--repeat", "20", "-o", "x/rep", "run", "--msgq", "--", "mpirun", "-np",
            "4", "./a",
        ]);
        assert_eq!(
            child_args(&a),
            v(&["--agent", "run", "--msgq", "--", "mpirun", "-np", "4", "./a"])
        );
        let b = v(&["--repeat=5", "--output=r", "--agent", "run", "--", "./a"]);
        assert_eq!(child_args(&b), v(&["--agent", "run", "--", "./a"]));
        // the application's own `-o` is not ours
        let c = v(&["-ox", "--agent", "run", "--", "./a", "-o", "keep"]);
        assert_eq!(
            child_args(&c),
            v(&["--agent", "run", "--", "./a", "-o", "keep"])
        );
    }

    #[test]
    fn the_outcome_is_read_from_the_digest_or_the_plain_summary() {
        assert_eq!(
            outcome_of(
                "# mpidbg Agent Triage Digest\n- **Outcome:** `fault` — SIGSEGV on rank(s) [1]"
            )
            .as_deref(),
            Some("fault")
        );
        assert_eq!(
            outcome_of("outcome: completed (all ranks exited)\nlogbook: a").as_deref(),
            Some("completed")
        );
        assert_eq!(outcome_of("nothing"), None);
        // `--agent --json`
        assert_eq!(
            outcome_of("{\"schema_version\":1,\"outcome\":\"fault\"}\n").as_deref(),
            Some("fault")
        );
        assert_eq!(outcome_of("{not json").as_deref(), None);
    }
}
