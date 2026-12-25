//! `mpidbg diff-run` (`WI-060`): trace the application's functions at two rank counts and report
//! the first function whose results differ.
//!
//! Each run is a child process of this binary (`--offline ... --trace-out FILE run -- <launcher>`),
//! so the two jobs, their daemons and their debuggers are completely separate.

use anyhow::{bail, Context, Result};
use mpidbg_coord::difftrace::{compare, render, TraceData};
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// Options of `mpidbg diff-run` that reach the traced runs.
#[derive(Debug, Clone)]
pub struct DiffRunArgs {
    pub ref_np: u32,
    pub ref_cmd: Option<String>,
    pub terms: Vec<String>,
    pub max_funcs: u32,
    pub call_limit: u64,
    pub rtol: f64,
    pub max_lines: usize,
    pub max_time: u64,
    pub output: PathBuf,
    pub argv: Vec<String>,
}

const NP_FLAGS: [&str; 4] = ["-np", "--np", "-n", "--ntasks"];

/// The launch command of the reference run: `argv` with its rank count replaced (`srun -c` is
/// CPUs per task and is left alone).
pub fn reference_argv(argv: &[String], np: u32) -> Option<Vec<String>> {
    let mut out = argv.to_vec();
    let is_srun = argv.first().is_some_and(|a| a.ends_with("srun"));
    for i in 0..out.len() {
        let tok = out[i].clone();
        // `--ntasks=4`, `--np=4`
        if let Some((flag, val)) = tok.split_once('=') {
            if matches!(flag, "--ntasks" | "--np") && val.parse::<u32>().is_ok() {
                out[i] = format!("{flag}={np}");
                return Some(strip_node_flags(out, is_srun));
            }
        }
        let flags: &[&str] = if is_srun {
            &["-n", "--ntasks"]
        } else {
            &NP_FLAGS
        };
        if flags.contains(&tok.as_str()) && out.get(i + 1).is_some_and(|v| v.parse::<u32>().is_ok())
        {
            out[i + 1] = np.to_string();
            return Some(strip_node_flags(out, is_srun));
        }
    }
    None
}

/// `srun -N 2 -n 8` cannot run with one task: the node count goes with the rank count.
fn strip_node_flags(argv: Vec<String>, is_srun: bool) -> Vec<String> {
    if !is_srun {
        return argv;
    }
    let mut out = Vec::new();
    let mut skip = false;
    for a in argv {
        if skip {
            skip = false;
            continue;
        }
        if matches!(a.as_str(), "-N" | "--nodes" | "--ntasks-per-node") {
            skip = true;
            continue;
        }
        if a.starts_with("--nodes=") || a.starts_with("--ntasks-per-node=") {
            continue;
        }
        out.push(a);
    }
    out
}

fn split_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn trace_one(label: &str, args: &DiffRunArgs, argv: &[String], file: &Path) -> Result<TraceData> {
    let exe = std::env::current_exe().context("locating this executable")?;
    eprintln!("diff-run: tracing the {label} run: {}", argv.join(" "));
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--offline")
        .arg("--max-time")
        .arg(args.max_time.to_string())
        .arg("--trace-out")
        .arg(file)
        .arg("--trace-max-funcs")
        .arg(args.max_funcs.to_string())
        .arg("--trace-call-limit")
        .arg(args.call_limit.to_string());
    if !args.terms.is_empty() {
        cmd.arg("--trace-match").arg(args.terms.join(","));
    }
    cmd.arg("run").arg("--").args(argv);
    let started = std::time::Instant::now();
    let out = cmd
        .stdin(Stdio::null())
        .output()
        .context("starting the traced run")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = err.lines().rev().take(12).collect();
        bail!(
            "the {label} run failed ({}):\n{}",
            out.status,
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        );
    }
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("the {label} run left no trace in {}", file.display()))?;
    let data: TraceData = serde_json::from_str(&text).context("reading the trace")?;
    eprintln!(
        "diff-run: {label} run done in {:.0}s ({} functions traced, np={})",
        started.elapsed().as_secs_f64(),
        data.traced,
        data.np
    );
    Ok(data)
}

/// A run in which no rank reached `MPI_Finalize` has nothing to compare. The usual reason is a
/// launch that does not work at the other rank count (a processor grid in the application's own
/// arguments, `-i 2 -j 2 -k 1`), so say so instead of printing an empty comparison.
fn check_recorded(label: &str, data: &TraceData, argv: &[String]) -> Result<()> {
    if data.ranks_collected > 0 {
        return Ok(());
    }
    bail!(
        "the {label} run recorded nothing: no rank was left to read at the end ({}). \
         Check that `{}` works on its own. The application's arguments may need to change with the rank \
         count (a processor grid such as `-i 2 -j 2 -k 1`): then give the whole launch of the reference \
         with --ref-cmd.",
        data.notes.join("; "),
        argv.join(" ")
    )
}

pub fn run(args: DiffRunArgs) -> Result<()> {
    let ref_argv = match &args.ref_cmd {
        Some(c) => split_words(c),
        None => reference_argv(&args.argv, args.ref_np).with_context(|| {
            format!(
                "could not find the rank count (-np N, -n N, --ntasks N) in `{}`; give the reference launch with --ref-cmd",
                args.argv.join(" ")
            )
        })?,
    };
    if ref_argv == args.argv {
        bail!("the reference launch is the same as the target launch: nothing to compare");
    }
    let dir = std::env::temp_dir().join(format!("mpidbg-diffrun-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let ref_file = dir.join("reference.json");
    let tgt_file = dir.join("target.json");
    let reference = trace_one("reference", &args, &ref_argv, &ref_file)?;
    check_recorded("reference", &reference, &ref_argv)?;
    let target = trace_one("target", &args, &args.argv, &tgt_file)?;
    check_recorded("target", &target, &args.argv)?;
    let report = compare(&reference, &target, args.rtol);
    let text = render(&report, args.max_lines);
    let base = args.output.with_extension("");
    let md = PathBuf::from(format!("{}-diffrun.md", base.display()));
    let _ = std::fs::write(&md, &text);
    let _ = std::fs::copy(
        &ref_file,
        format!("{}-diffrun-reference.json", base.display()),
    );
    let _ = std::fs::copy(&tgt_file, format!("{}-diffrun-target.json", base.display()));
    let _ = std::fs::remove_dir_all(&dir);
    print!("{text}");
    println!("\nreport: {}", md.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Vec<String> {
        split_words(s)
    }

    #[test]
    fn mpirun_rank_counts_are_replaced() {
        assert_eq!(
            reference_argv(&v("mpirun -np 4 ./bin/app --case default"), 1).unwrap(),
            v("mpirun -np 1 ./bin/app --case default")
        );
        assert_eq!(
            reference_argv(&v("mpirun --oversubscribe -n 8 ./a"), 2).unwrap(),
            v("mpirun --oversubscribe -n 2 ./a")
        );
        assert_eq!(
            reference_argv(&v("mpiexec --np 16 ./a"), 1).unwrap(),
            v("mpiexec --np 1 ./a")
        );
    }

    #[test]
    fn srun_loses_its_node_flags_and_keeps_cpus_per_task() {
        assert_eq!(
            reference_argv(&v("srun -N 2 -n 8 -c 4 ./a"), 1).unwrap(),
            v("srun -n 1 -c 4 ./a")
        );
        assert_eq!(
            reference_argv(&v("srun --nodes=2 --ntasks=8 ./a"), 1).unwrap(),
            v("srun --ntasks=1 ./a")
        );
    }

    #[test]
    fn only_the_first_rank_count_is_replaced() {
        assert_eq!(
            reference_argv(&v("mpirun -np 4 ./app -n 20"), 1).unwrap(),
            v("mpirun -np 1 ./app -n 20")
        );
    }

    #[test]
    fn a_launch_without_a_rank_count_cannot_be_rewritten() {
        assert!(reference_argv(&v("mpirun ./app"), 1).is_none());
        assert!(reference_argv(&v("mpirun -np many ./app"), 1).is_none());
    }
}
