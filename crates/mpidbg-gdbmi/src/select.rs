//! Choosing which `gdb` binary drives a target process.
//!
//! Enterprise HPC images often ship an old system GDB (`GDB 8.2` on RHEL/Rocky 8) while current
//! compilers default to DWARF 5 (`clang`/HPE CCE >= 14, `gcc` >= 11). GDB < 10 cannot read DWARF 5
//! (`Dwarf Error: Cannot handle DW_FORM_strx1`) and silently loads *no* symbols, so file:line
//! breakpoints stay pending forever. This module picks a capable GDB when one is installed and
//! otherwise produces an actionable diagnostic.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Lowest GDB major version that reads DWARF 5 debug info reliably.
pub const MIN_GDB_MAJOR_FOR_DWARF5: u32 = 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdbCandidate {
    pub program: PathBuf,
    pub major: u32,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdbChoice {
    pub program: PathBuf,
    /// Major version of the chosen GDB, when known.
    pub major: Option<u32>,
    /// Informational note (auto-selection) or warning (no capable GDB found).
    pub note: Option<String>,
    /// `false` when the chosen GDB is known to be unable to read the target's debug info.
    pub capable: bool,
}

/// Parses the version from a `gdb --version` first line, e.g.
/// `GNU gdb (GDB) Red Hat Enterprise Linux 8.2-20.1.el8_10` -> `(8, "8.2-20.1.el8_10")`.
pub fn parse_gdb_version_line(line: &str) -> Option<(u32, String)> {
    line.split_whitespace().rev().find_map(|tok| {
        let major: u32 = tok.split('.').next()?.parse().ok()?;
        tok.contains('.').then(|| (major, tok.to_string()))
    })
}

/// Runs `<program> --version` and parses its major version (`None` if not runnable).
pub fn probe_gdb(program: &Path) -> Option<GdbCandidate> {
    let out = Command::new(program).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (major, version) = parse_gdb_version_line(text.lines().next()?)?;
    Some(GdbCandidate {
        program: program.to_path_buf(),
        major,
        version,
    })
}

fn which(prog: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(prog))
        .find(|p| p.is_file())
}

/// Well-known side-by-side GDB installs: `MPIDBG_GDB_CANDIDATES` (colon-separated) first, then
/// RHEL/Rocky `gcc-toolset-*` GDBs (`/opt/rh/gcc-toolset-N/root/usr/bin/gdb`).
pub fn candidate_gdb_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::env::var_os("MPIDBG_GDB_CANDIDATES")
        .map(|v| std::env::split_paths(&v).collect())
        .unwrap_or_default();
    if let Ok(rd) = std::fs::read_dir("/opt/rh") {
        let mut toolsets: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("gcc-toolset-"))
            })
            .map(|p| p.join("root/usr/bin/gdb"))
            .filter(|p| p.is_file())
            .collect();
        toolsets.sort();
        out.extend(toolsets);
    }
    out
}

/// Pure selection policy (unit-tested):
/// 1. `override_gdb` (`MPIDBG_GDB`) always wins; warn if it cannot read the target's DWARF.
/// 2. Otherwise keep the `PATH` GDB when it can read the target's DWARF version.
/// 3. Otherwise auto-select the newest capable candidate.
/// 4. Otherwise keep the `PATH` GDB and return an actionable warning.
pub fn choose_gdb(
    override_gdb: Option<GdbCandidate>,
    path_gdb: Option<GdbCandidate>,
    candidates: &[GdbCandidate],
    target_dwarf_version: Option<u16>,
    target_name: &str,
) -> GdbChoice {
    let needs = if target_dwarf_version.unwrap_or(0) >= 5 {
        MIN_GDB_MAJOR_FOR_DWARF5
    } else {
        0
    };
    let dwarf = target_dwarf_version.unwrap_or(0);
    let advice = format!(
        "set MPIDBG_GDB to a GDB >= {MIN_GDB_MAJOR_FOR_DWARF5} (e.g. gcc-toolset or cuda-gdb) \
         or rebuild with -gdwarf-4"
    );

    if let Some(o) = override_gdb {
        let capable = o.major >= needs;
        let note = (!capable).then(|| {
            format!(
                "MPIDBG_GDB={} is GDB {}, which cannot read DWARF {dwarf} in {target_name}; {advice}",
                o.program.display(),
                o.version
            )
        });
        return GdbChoice {
            major: (o.major != u32::MAX).then_some(o.major),
            program: o.program,
            note,
            capable,
        };
    }

    let path_ok = path_gdb.as_ref().is_some_and(|g| g.major >= needs);
    if path_ok {
        let g = path_gdb.unwrap();
        return GdbChoice {
            program: g.program,
            major: Some(g.major),
            note: None,
            capable: true,
        };
    }

    if let Some(best) = candidates
        .iter()
        .filter(|c| c.major >= needs)
        .max_by_key(|c| c.major)
    {
        let from = path_gdb
            .as_ref()
            .map(|g| format!("gdb in PATH is {}", g.version))
            .unwrap_or_else(|| "no gdb in PATH".into());
        return GdbChoice {
            program: best.program.clone(),
            major: Some(best.major),
            note: Some(format!(
                "auto-selected {} (GDB {}) for DWARF {dwarf} target {target_name}; {from}",
                best.program.display(),
                best.version
            )),
            capable: true,
        };
    }

    match path_gdb {
        Some(g) => GdbChoice {
            note: Some(format!(
                "{} is GDB {}, which cannot read DWARF {dwarf} in {target_name}: file:line \
                 breakpoints, locals and source will not resolve; {advice}",
                g.program.display(),
                g.version
            )),
            major: Some(g.major),
            program: g.program,
            capable: false,
        },
        None => GdbChoice {
            program: PathBuf::from("gdb"),
            major: None,
            note: Some(format!("no gdb found in PATH; {advice}")),
            capable: false,
        },
    }
}

/// Selection for an executable: GPU binaries (CUDA fat binaries / HIP) get the vendor debugger
/// (`cuda-gdb` / `rocgdb`, `WI-015`) unless `MPIDBG_GDB` overrides; otherwise DWARF-driven.
pub fn select_gdb_for_exe(exe: &Path, target_dwarf_version: Option<u16>) -> GdbChoice {
    let name = exe
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "target".into());
    if std::env::var_os("MPIDBG_GDB").is_none() {
        if let Some(rt) = crate::gpu::detect_gpu_runtime(exe) {
            match crate::gpu::find_gpu_debugger(rt) {
                Some(p) => {
                    let probed = probe_gdb(&p);
                    return GdbChoice {
                        note: Some(format!(
                            "auto-selected {} for {rt:?} target {name}",
                            p.display()
                        )),
                        major: probed.map(|c| c.major),
                        program: p,
                        capable: true,
                    };
                }
                None => {
                    let mut c = select_gdb_for_target(target_dwarf_version, &name);
                    c.note =
                        Some(format!(
                        "{name} contains {rt:?} device code but no {} was found (PATH / toolkit \
                         prefix); device breakpoints and GPU faults will not be visible",
                        if rt == crate::gpu::GpuRuntime::Cuda { "cuda-gdb" } else { "rocgdb" }
                    ));
                    return c;
                }
            }
        }
    }
    select_gdb_for_target(target_dwarf_version, &name)
}

/// Environment-driven selection for a target with `target_dwarf_version`.
pub fn select_gdb_for_target(target_dwarf_version: Option<u16>, target_name: &str) -> GdbChoice {
    let override_gdb = std::env::var_os("MPIDBG_GDB").map(|p| {
        let p = PathBuf::from(p);
        probe_gdb(&p).unwrap_or(GdbCandidate {
            program: p,
            major: u32::MAX,
            version: "unknown".into(),
        })
    });
    let path_gdb = which("gdb").and_then(|p| probe_gdb(&p));
    let needs_scan = override_gdb.is_none()
        && target_dwarf_version.unwrap_or(0) >= 5
        && path_gdb
            .as_ref()
            .is_none_or(|g| g.major < MIN_GDB_MAJOR_FOR_DWARF5);
    let candidates: Vec<GdbCandidate> = if needs_scan {
        candidate_gdb_paths()
            .iter()
            .filter_map(|p| probe_gdb(p))
            .collect()
    } else {
        Vec::new()
    };
    choose_gdb(
        override_gdb,
        path_gdb,
        &candidates,
        target_dwarf_version,
        target_name,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(p: &str, major: u32, v: &str) -> GdbCandidate {
        GdbCandidate {
            program: PathBuf::from(p),
            major,
            version: v.into(),
        }
    }

    #[test]
    fn parses_distro_and_upstream_version_lines() {
        assert_eq!(
            parse_gdb_version_line("GNU gdb (GDB) Red Hat Enterprise Linux 8.2-20.1.el8_10"),
            Some((8, "8.2-20.1.el8_10".into()))
        );
        assert_eq!(
            parse_gdb_version_line("GNU gdb (GDB)  12.1-4.el8"),
            Some((12, "12.1-4.el8".into()))
        );
        assert_eq!(
            parse_gdb_version_line(
                "GNU gdb (Ubuntu 15.0.50.20240403-0ubuntu1) 15.0.50.20240403-git"
            ),
            Some((15, "15.0.50.20240403-git".into()))
        );
        assert_eq!(parse_gdb_version_line("NVIDIA (R) CUDA Debugger"), None);
    }

    #[test]
    fn keeps_system_gdb_for_dwarf4_targets() {
        let c = choose_gdb(
            None,
            Some(cand("/usr/bin/gdb", 8, "8.2")),
            &[],
            Some(4),
            "app",
        );
        assert_eq!(c.program, PathBuf::from("/usr/bin/gdb"));
        assert!(c.capable && c.note.is_none());
    }

    #[test]
    fn auto_selects_newest_capable_gdb_for_dwarf5_targets() {
        let toolsets = [
            cand("/opt/rh/gcc-toolset-10/root/usr/bin/gdb", 9, "9.2"),
            cand("/opt/rh/gcc-toolset-13/root/usr/bin/gdb", 12, "12.1-4.el8"),
            cand("/opt/rh/gcc-toolset-11/root/usr/bin/gdb", 10, "10.2"),
        ];
        let c = choose_gdb(
            None,
            Some(cand("/usr/bin/gdb", 8, "8.2")),
            &toolsets,
            Some(5),
            "app",
        );
        assert_eq!(
            c.program,
            PathBuf::from("/opt/rh/gcc-toolset-13/root/usr/bin/gdb")
        );
        assert!(c.capable);
        assert!(c.note.unwrap().contains("auto-selected"));
    }

    #[test]
    fn warns_actionably_when_no_capable_gdb_exists() {
        let c = choose_gdb(
            None,
            Some(cand("/usr/bin/gdb", 8, "8.2")),
            &[],
            Some(5),
            "cli_iter_test",
        );
        assert!(!c.capable);
        let note = c.note.unwrap();
        assert!(
            note.contains("cannot read DWARF 5 in cli_iter_test"),
            "{note}"
        );
        assert!(note.contains("MPIDBG_GDB") && note.contains("-gdwarf-4"));
    }

    #[test]
    fn explicit_override_always_wins() {
        let c = choose_gdb(
            Some(cand("/site/gdb", 8, "8.3")),
            Some(cand("/usr/bin/gdb", 15, "15.1")),
            &[],
            Some(5),
            "app",
        );
        assert_eq!(c.program, PathBuf::from("/site/gdb"));
        assert!(!c.capable);
        assert!(c.note.unwrap().contains("MPIDBG_GDB=/site/gdb"));
    }
}
