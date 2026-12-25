//! Message-queue display, deadlock reporting and `PMPI` tracker builds (`WI-011`).

use anyhow::{bail, Context, Result};
use mpidbg_core::{format_rank_ranges, DeadlockReport};
use mpidbg_protocol::{MsgOpClass, MsgOpStatus, MsgQueueWire, MsgWait, RankSet};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

const TRACKER_SRC: &str = include_str!("../../../shims/pmpi_tracker/msgq_tracker.c");

fn which(prog: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(prog))
        .find(|p| p.is_file())
}

/// The MPI C compiler wrapper of the current environment: `MPIDBG_MPICC`, `mpicc`, or the Cray PE
/// `cc` wrapper (which adds `cray-mpich` implicitly).
pub fn mpi_c_compiler() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MPIDBG_MPICC") {
        return Some(PathBuf::from(p));
    }
    // Under CrayPE, `mpicc` refuses to run ("use cc/CC/ftn"); the `cc` wrapper adds cray-mpich.
    let craype =
        std::env::var_os("CRAYPE_VERSION").is_some() || std::env::var_os("PE_ENV").is_some();
    if craype {
        if let Some(cc) = which("cc") {
            return Some(cc);
        }
    }
    which("mpicc")
}

/// Directory holding compiled per-toolchain `PMPI` message-queue tracker libraries (`WI-087`).
///
/// Never writes next to `mpidbg-daemon` (HPC module installs live on read-only prefixes).
/// Resolution order:
/// 1. `$MPIDBG_CACHE_DIR/msgq`
/// 2. `$XDG_CACHE_HOME/mpidbg/msgq`
/// 3. `$HOME/.cache/mpidbg/msgq` (shared filesystem visible from compute nodes on HPC clusters)
/// 4. `<secure_runtime_dir>/msgq` fallback
pub fn tracker_cache_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("MPIDBG_CACHE_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(d).join("msgq");
        make_private_dir(&p)?;
        return Ok(p);
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(xdg).join("mpidbg").join("msgq");
        if make_private_dir(&p).is_ok() {
            return Ok(p);
        }
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(home)
            .join(".cache")
            .join("mpidbg")
            .join("msgq");
        if make_private_dir(&p).is_ok() {
            return Ok(p);
        }
    }
    #[cfg(unix)]
    {
        let p = mpidbg_protocol::secure_runtime_dir()?.join("msgq");
        make_private_dir(&p)?;
        Ok(p)
    }
    #[cfg(not(unix))]
    {
        let p = std::env::temp_dir().join("mpidbg").join("msgq");
        std::fs::create_dir_all(&p).with_context(|| format!("create {}", p.display()))?;
        Ok(p)
    }
}

/// Creates `dir` (and its parents) if needed and makes sure it is a real directory owned by this user that nobody
/// else can write to. The compiled tracker found here is `LD_PRELOAD`ed into every rank, so a directory another
/// user (a group member under `umask 0002`, or whoever pre-created a shared `$MPIDBG_CACHE_DIR`) can write into
/// would let them run code as this user.
fn make_private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let uid = unsafe { libc::geteuid() };
        mpidbg_protocol::ensure_secure_dir(dir, uid)
            .with_context(|| format!("private tracker cache directory {}", dir.display()))
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))
    }
}

/// Compiles (once per MPI toolchain) the `PMPI` tracker against the job's own `mpi.h` into a
/// user-writable cache directory (visible from compute nodes on shared `$HOME`/cache filesystems)
/// and returns the library path.
pub fn build_tracker(_daemon_bin: &Path) -> Result<PathBuf> {
    let cc = mpi_c_compiler().context(
        "`run --msgq` needs the job's MPI C compiler: no mpicc in PATH (set MPIDBG_MPICC)",
    )?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    TRACKER_SRC.hash(&mut h);
    std::fs::canonicalize(&cc)
        .unwrap_or(cc.clone())
        .hash(&mut h);
    for v in [
        "CRAY_MPICH_DIR",
        "MPICH_DIR",
        "MPI_HOME",
        "PE_ENV",
        "OPAL_PREFIX",
    ] {
        std::env::var_os(v).hash(&mut h);
    }
    if let Ok(o) = Command::new(&cc).arg("--version").output() {
        o.stdout.hash(&mut h);
    }
    let dir = tracker_cache_dir()?;
    let lib = dir.join(format!("libmpidbg_msgq_tracker-{:016x}.so", h.finish()));
    if lib.is_file() {
        return Ok(lib);
    }
    let src = dir.join(format!("msgq_tracker-{}.c", std::process::id()));
    std::fs::write(&src, TRACKER_SRC)?;
    let tmp = dir.join(format!(".tracker-{}.so", std::process::id()));
    let build = |fallback: bool| {
        let mut c = Command::new(&cc);
        // The job's `TMPDIR` may not exist on this node (clang: "unable to make temporary file").
        c.env("TMPDIR", &dir);
        if fallback {
            // The Open MPI wrapper's configured compiler is absent on this node: use the system one.
            c.env("OMPI_CC", "cc");
        }
        c.args([
            "-std=gnu11",
            "-O2",
            "-g",
            "-fPIC",
            "-shared",
            "-pthread",
            "-o",
        ])
        .arg(&tmp)
        .arg(&src)
        // the shim resolves the next MPI function with `dlsym`; glibc before 2.34 keeps it in libdl
        .arg("-ldl")
        .output()
        .with_context(|| format!("run {}", cc.display()))
    };
    let mut out = build(false)?;
    if !out.status.success()
        && String::from_utf8_lossy(&out.stderr).contains("unable to find the specified compiler")
    {
        out = build(true)?;
    }
    let _ = std::fs::remove_file(&src);
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!(
            "building the PMPI tracker with {} failed:\n{}{}",
            cc.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::rename(&tmp, &lib)?;
    Ok(lib)
}

/// Reads the exported `mpidbg_msgq_fint_size` (`sizeof(MPI_Fint)`) value from a compiled
/// PMPI tracker shared library, returning `None` if unavailable (`WI-099`).
pub fn read_tracker_fint_size(tracker_lib: &Path) -> Option<u32> {
    use object::{Object, ObjectSection, ObjectSymbol};
    let data = std::fs::read(tracker_lib).ok()?;
    let obj = object::File::parse(&*data).ok()?;
    let sym = obj
        .dynamic_symbols()
        .chain(obj.symbols())
        .find(|s| s.name().ok() == Some("mpidbg_msgq_fint_size"))?;
    let sec_idx = sym.section_index()?;
    let sec = obj.section_by_index(sec_idx).ok()?;
    let sec_data = sec.data().ok()?;
    let off = sym.address().checked_sub(sec.address())? as usize;
    let bytes: [u8; 4] = sec_data.get(off..off + 4)?.try_into().ok()?;
    Some(if obj.is_little_endian() {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    })
}

/// Rejects Fortran executables built with an 8-byte default `INTEGER` (e.g. `-fdefault-integer-8`,
/// `-i8`, `-s integer64`) when the active MPI library's `MPI_Fint` is 4 bytes (`WI-099`).
/// When the MPI library itself is ILP64 (`sizeof(MPI_Fint) >= 8`), 8-byte `INTEGER` is supported
/// natively and allowed through.
pub fn check_fortran_int8_abi(exe: &Path, tracker_lib: &Path) -> Result<()> {
    if std::env::var_os("MPIDBG_ALLOW_FORTRAN_INT8").is_some_and(|v| v == "1") {
        return Ok(());
    }
    let fint_bytes = read_tracker_fint_size(tracker_lib).unwrap_or(4);
    if fint_bytes >= 8 {
        return Ok(());
    }
    if let Some(reason) = mpidbg_unwind::detect_fortran_default_integer8(exe) {
        bail!(
            "Fortran executable '{}' was built with 8-byte default INTEGER ({reason}), which is \
             incompatible with the active MPI library's {fint_bytes}-byte MPI_Fint ABI under `--msgq`. \
             Recompile with 4-byte default INTEGER, use an ILP64 MPI build, or run without `--msgq`. \
             If the 8-byte INTEGER code does not call MPI, set MPIDBG_ALLOW_FORTRAN_INT8=1 to proceed.",
            exe.display()
        );
    }
    Ok(())
}

fn class_label(c: MsgOpClass) -> &'static str {
    match c {
        MsgOpClass::PendingSend => "pending send",
        MsgOpClass::PostedRecv => "posted recv",
        MsgOpClass::Unexpected => "unexpected",
    }
}

fn fmt_peer(p: i64) -> String {
    if p < 0 {
        "ANY".into()
    } else {
        p.to_string()
    }
}

/// Per-rank queue listing for `focus` (ranks with identical empty state are grouped).
pub fn format_queues(snaps: &BTreeMap<u32, MsgQueueWire>, focus: &RankSet) -> String {
    let mut out = String::new();
    let mut by_source: BTreeMap<String, RankSet> = BTreeMap::new();
    let mut by_note: BTreeMap<String, RankSet> = BTreeMap::new();
    let mut quiet: BTreeMap<String, RankSet> = BTreeMap::new();
    let mut body = String::new();
    let (mut n_send, mut n_recv, mut n_unexp) = (0usize, 0usize, 0usize);
    for (r, q) in snaps.iter().filter(|(r, _)| focus.contains(**r)) {
        for s in &q.sources {
            by_source.entry(s.clone()).or_default().insert(*r);
        }
        for n in &q.notes {
            by_note.entry(n.clone()).or_default().insert(*r);
        }
        let state = match &q.blocked_in {
            Some(c) => format!("blocked in {c}"),
            None => "not blocked in MPI".into(),
        };
        if q.ops.is_empty() {
            quiet.entry(state).or_default().insert(*r);
            continue;
        }
        body.push_str(&format!("rank {r}: {state}\n"));
        let mut ops = q.ops.clone();
        ops.sort_by_key(|o| (o.class, o.peer, o.tag));
        for o in &ops {
            match o.class {
                MsgOpClass::PendingSend => n_send += 1,
                MsgOpClass::PostedRecv => n_recv += 1,
                MsgOpClass::Unexpected => n_unexp += 1,
            }
            let arrow = if o.class == MsgOpClass::PendingSend {
                "->"
            } else {
                "<-"
            };
            let mut flags = Vec::new();
            match o.wait {
                MsgWait::All => flags.push("waiting".to_string()),
                MsgWait::Any => flags.push("waiting (any-of)".into()),
                MsgWait::None => {}
            }
            match o.status {
                MsgOpStatus::Matched => flags.push("matched".into()),
                MsgOpStatus::Complete => flags.push("complete".into()),
                MsgOpStatus::Pending => {}
            }
            if o.count > 1 {
                flags.push(format!("{} msgs", o.count));
            }
            if !o.detail.is_empty() {
                flags.push(o.detail.clone());
            }
            body.push_str(&format!(
                "    {:<12} {arrow} {:<4} tag {:<6} {:>8} B  {}{}\n",
                class_label(o.class),
                fmt_peer(o.peer),
                if o.tag < 0 {
                    "ANY".into()
                } else {
                    o.tag.to_string()
                },
                o.bytes,
                o.comm,
                if flags.is_empty() {
                    String::new()
                } else {
                    format!("  [{}]", flags.join(", "))
                }
            ));
        }
    }
    let srcs: Vec<String> = by_source
        .iter()
        .map(|(s, rs)| format!("{s} {}", format_rank_ranges(rs)))
        .collect();
    out.push_str(&format!(
        "Message queues ({} pending sends, {} posted receives, {} unexpected) — sources: {}\n",
        n_send,
        n_recv,
        n_unexp,
        if srcs.is_empty() {
            "none".into()
        } else {
            srcs.join("; ")
        }
    ));
    out.push_str(&body);
    for (state, rs) in quiet {
        out.push_str(&format!(
            "{}: {state}, queues empty\n",
            format_rank_ranges(&rs)
        ));
    }
    for (n, rs) in by_note {
        out.push_str(&format!("note {}: {n}\n", format_rank_ranges(&rs)));
    }
    out.trim_end().to_string()
}

/// One-line cycle rendering: `0 -> 1 -> 2 -> 0`.
pub fn cycle_line(edges: &[mpidbg_core::WaitEdge]) -> String {
    let mut s: Vec<String> = edges.iter().map(|e| e.from.to_string()).collect();
    if let Some(e) = edges.first() {
        s.push(e.from.to_string());
    }
    s.join(" -> ")
}

/// Short summary used by the offline logbook / TUI title, `None` without a deadlock.
pub fn deadlock_summary(rep: &DeadlockReport) -> Option<String> {
    if !rep.has_deadlock() {
        return None;
    }
    if let Some(sm) = rep.collective_site_mismatches.first() {
        return Some(format!(
            "collective call-site mismatch ({}) — deadlocked ranks {}",
            sm.short,
            format_rank_ranges(&rep.deadlocked)
        ));
    }
    if let Some(pm) = rep.collective_param_mismatches.first() {
        return Some(format!(
            "collective parameter mismatch ({pm}) — deadlocked ranks {}",
            format_rank_ranges(&rep.deadlocked)
        ));
    }
    Some(match rep.cycles.first() {
        Some(c) => {
            let call = c
                .first()
                .map(|e| e.reason.split_whitespace().next().unwrap_or("").to_string())
                .unwrap_or_default();
            format!(
                "wait-for cycle {} ({call}) — deadlocked ranks {}",
                cycle_line(c),
                format_rank_ranges(&rep.deadlocked)
            )
        }
        None => format!(
            "ranks {} wait on exited/deadlocked ranks",
            format_rank_ranges(&rep.deadlocked)
        ),
    })
}

/// Full `deadlock` command output.
pub fn format_deadlock(rep: &DeadlockReport, considered: &RankSet) -> String {
    let mut mismatch = String::new();
    for sm in &rep.collective_site_mismatches {
        mismatch.push_str(&format!("COLLECTIVE CALL-SITE MISMATCH: {}\n", sm.text));
    }
    if !rep.mismatched_collectives.is_empty() {
        mismatch.push_str(&format!(
            "COLLECTIVE MISMATCH: {} (every rank of the communicator must call the same collective)\n",
            rep.mismatched_collectives
                .iter()
                .map(|(call, rs)| format!("{} in {call}", format_rank_ranges(rs)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    for pm in &rep.collective_param_mismatches {
        mismatch.push_str(&format!("COLLECTIVE PARAMETER MISMATCH: {pm}\n"));
    }
    for inc in &rep.incomplete_collectives {
        mismatch.push_str(&format!("INCOMPLETE COLLECTIVE: {inc}\n"));
    }
    if !rep.has_deadlock() {
        return format!(
            "{mismatch}No deadlock: {} of {} ranks blocked in MPI with known waits, all satisfiable.",
            rep.blocked.len(),
            considered.len()
        );
    }
    let mut out = mismatch;
    out.push_str(&format!(
        "DEADLOCK: {} ranks can never proceed: {}\n",
        rep.deadlocked.len(),
        format_rank_ranges(&rep.deadlocked)
    ));
    for (i, c) in rep.cycles.iter().enumerate() {
        out.push_str(&format!(
            "cycle #{} ({} ranks): {}\n",
            i + 1,
            c.len(),
            cycle_line(c)
        ));
        for e in c {
            out.push_str(&format!(
                "    {:>4} waits on {:<4} {}\n",
                e.from, e.to, e.reason
            ));
        }
    }
    // Group ranks that wait on the same set (token-compact at hundreds of ranks, BUG-015).
    for (what, map) in [
        ("deadlocked", &rep.dependents),
        ("exited", &rep.waits_on_exited),
    ] {
        let mut groups: Vec<(String, RankSet)> = Vec::new();
        for (r, on) in map {
            let key = format_rank_ranges(&RankSet::from_iter(on.iter().copied()));
            match groups.iter_mut().find(|(k, _)| *k == key) {
                Some((_, rs)) => {
                    rs.insert(*r);
                }
                None => groups.push((key, RankSet::from_iter([*r]))),
            }
        }
        for (key, rs) in groups {
            let who = if rs.len() == 1 { "rank" } else { "ranks" };
            out.push_str(&format!(
                "{who} {} wait{} on {what} ranks {key}\n",
                format_rank_ranges(&rs),
                if rs.len() == 1 { "s" } else { "" }
            ));
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpidbg_protocol::MsgOpWire;

    #[test]
    fn formats_queues_and_ring_deadlock() {
        let mut snaps = BTreeMap::new();
        for r in 0..4u32 {
            snaps.insert(
                r,
                MsgQueueWire {
                    sources: vec!["libompi_dbg_msgq.so (mqs)".into()],
                    blocked_in: Some("MPI_Ssend".into()),
                    comms: vec![("MPI_COMM_WORLD".into(), 4, 0)],
                    ops: vec![MsgOpWire {
                        class: MsgOpClass::PendingSend,
                        status: MsgOpStatus::Pending,
                        comm: "MPI_COMM_WORLD".into(),
                        comm_id: 0,
                        peer: i64::from((r + 1) % 4),
                        peer_local: i64::from((r + 1) % 4),
                        tag: 77,
                        bytes: 4,
                        count: 1,
                        wait: MsgWait::None,
                        detail: "Send: 0x1".into(),
                    }],
                    ..Default::default()
                },
            );
        }
        snaps.insert(4, MsgQueueWire::default());
        let all = RankSet::from_range(0, 4);
        let q = format_queues(&snaps, &all);
        assert!(q.contains("4 pending sends"), "{q}");
        assert!(q.contains("libompi_dbg_msgq.so (mqs) [0-3]"), "{q}");
        assert!(q.contains("pending send -> 1    tag 77"), "{q}");
        assert!(q.contains("[4]: not blocked in MPI, queues empty"), "{q}");
        let rep = mpidbg_core::analyze_deadlock(&snaps, &RankSet::empty(), 5);
        let d = format_deadlock(&rep, &all);
        assert!(
            d.contains("cycle #1 (4 ranks): 0 -> 1 -> 2 -> 3 -> 0"),
            "{d}"
        );
        assert!(d.contains("MPI_Ssend -> 1 tag 77 (MPI_COMM_WORLD)"), "{d}");
        assert_eq!(
            deadlock_summary(&rep).unwrap(),
            "wait-for cycle 0 -> 1 -> 2 -> 3 -> 0 (MPI_Ssend) — deadlocked ranks [0-3]"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_tracker_cache_directory_is_private_and_never_a_symlink() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let base = std::env::temp_dir().join(format!("mpidbg-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        // a group-writable directory that already exists (umask 0002) is tightened, not used as it is
        let dir = base.join("msgq");
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o775)).unwrap();
        make_private_dir(&dir).unwrap();
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        // a symlink in its place is refused
        let target = base.join("elsewhere");
        std::fs::create_dir(&target).unwrap();
        let link = base.join("msgq-link");
        symlink(&target, &link).unwrap();
        assert!(make_private_dir(&link).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tracker_cache_dir_creates_msgq_subdir() {
        let dir = tracker_cache_dir().expect("tracker_cache_dir");
        assert!(dir.is_dir());
        assert_eq!(dir.file_name().and_then(|n| n.to_str()), Some("msgq"));
    }
}
