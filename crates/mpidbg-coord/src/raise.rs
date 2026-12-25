//! First-raise breakpoints (`WI-073`).
//!
//! Libraries report an error by walking back up the stack: PETSc's `PetscError` is called once where the error is
//! detected and then again by every caller on the way to `main`, and only then aborts; LAMMPS's `Error::all` finalises
//! MPI and calls `exit(1)`. By the time the job fails, the frame that detected the problem is gone. A breakpoint on the
//! raise function keeps it on the stack, with its locals, and the arguments of the raise call (PETSc passes the
//! failing function, file, line and message to `PetscError`).

/// A function to stop at when it is called, optionally under a gdb condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaiseSpec {
    pub location: String,
    pub condition: Option<String>,
}

impl RaiseSpec {
    pub fn new(location: &str) -> Self {
        RaiseSpec {
            location: location.to_string(),
            condition: None,
        }
    }

    /// `PetscError`, or `PetscError if p == 1`.
    pub fn parse(s: &str) -> Option<RaiseSpec> {
        let s = s.trim();
        let (loc, cond) = match s.split_once(" if ") {
            Some((l, c)) => (l.trim(), Some(c.trim().to_string())),
            None => (s, None),
        };
        if loc.is_empty() || loc.contains(char::is_whitespace) {
            return None;
        }
        Some(RaiseSpec {
            location: loc.to_string(),
            condition: cond.filter(|c| !c.is_empty()),
        })
    }

    pub fn describe(&self) -> String {
        match &self.condition {
            Some(c) => format!("{} if {c}", self.location),
            None => self.location.clone(),
        }
    }
}

/// The error-raise functions known by default: PETSc and LAMMPS. `MPI_Abort` is already held by the crash guard.
pub fn default_specs() -> Vec<RaiseSpec> {
    NEEDLES.iter().map(|(_, l)| RaiseSpec::new(l)).collect()
}

/// A default raise function and what the executable's symbol names must contain for it to be armed. PETSc user
/// code calls `PetscError` through its `PetscCall` and `SETERRQ` macros, so it is an undefined symbol of the
/// executable; LAMMPS's `Error` class is linked into its executable (mangled `_ZN9LAMMPS_NS5Error3allE...`);
/// C++ binaries that throw exceptions reference `__cxa_throw` (`WI-063`).
const NEEDLES: &[(&str, &str)] = &[
    ("PetscError", "PetscError"),
    ("Error3one", "LAMMPS_NS::Error::one"),
    ("Error3all", "LAMMPS_NS::Error::all"),
    ("__cxa_throw", "__cxa_throw"),
];

/// True when a first-raise stop landed in the C++ exception-throwing runtime (`WI-063`).
pub fn is_cpp_throw_handler(handler: &str) -> bool {
    handler.contains("__cxa_throw") || handler.contains("__cxa_rethrow")
}

/// Largest job for which the default raise functions are armed without being asked: a breakpoint needs a gdb on
/// every rank, which the unattended run otherwise avoids until a rank fails.
pub const AUTO_MAX_RANKS: u64 = 64;

/// For each needle, whether the file's bytes contain it. Reads in 8 MiB chunks, at most 512 MiB, and stops once
/// everything is found.
pub fn file_mentions(path: &std::path::Path, needles: &[&str]) -> Vec<bool> {
    use std::io::Read;
    let mut found = vec![false; needles.len()];
    let Ok(mut f) = std::fs::File::open(path) else {
        return found;
    };
    let keep = needles.iter().map(|n| n.len()).max().unwrap_or(1);
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = vec![0u8; 8 << 20];
    let mut total = 0usize;
    while total < (512 << 20) {
        let n = match f.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        total += n;
        buf.extend_from_slice(&chunk[..n]);
        for (i, needle) in needles.iter().enumerate() {
            if !found[i] {
                let nb = needle.as_bytes();
                found[i] = buf.windows(nb.len()).any(|w| w == nb);
            }
        }
        if found.iter().all(|&x| x) {
            break;
        }
        let tail = buf.len().saturating_sub(keep - 1);
        buf.drain(..tail);
    }
    found
}

/// The default raise functions that a program in `launch` (the launcher command line) has: the ELF files among its
/// arguments are searched for the names. Nothing is armed for a program that has none, so jobs that do not use PETSc
/// or LAMMPS keep their lazily attached gdbs.
pub fn detect_defaults(launch: &[String]) -> Vec<RaiseSpec> {
    let launchers = [
        "mpirun",
        "mpiexec",
        "srun",
        "orterun",
        "prterun",
        "aprun",
        "jsrun",
        "ibrun",
        "mpiexec.hydra",
    ];
    let needles: Vec<&str> = NEEDLES.iter().map(|(n, _)| *n).collect();
    let mut have = vec![false; needles.len()];
    for a in launch.iter().skip(1) {
        let p = std::path::Path::new(a);
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if launchers.contains(&name) || !p.is_file() {
            continue;
        }
        let mut magic = [0u8; 4];
        let is_elf = std::fs::File::open(p)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
            .is_ok()
            && &magic == b"\x7fELF";
        if !is_elf {
            continue;
        }
        for (i, m) in file_mentions(p, &needles).into_iter().enumerate() {
            have[i] |= m;
        }
    }
    NEEDLES
        .iter()
        .zip(have)
        .filter(|(_, h)| *h)
        .map(|((_, l), _)| RaiseSpec::new(l))
        .collect()
}

/// True if a GDB variable value string represents an unreadable-variable diagnostic rather than
/// an actual program value (`WI-071`, e.g. GDB 16.3 `Value cannot be represented as integer of 8 bytes`
/// or `<error reading variable: ...>`).
pub fn is_unreadable_gdb_value(val: &str) -> bool {
    let t = val.trim();
    t == "<unreadable>"
        || t == "<unavailable>"
        || t.contains("<error reading variable")
        || t.contains("Value cannot be represented")
        || t.contains("Cannot access memory at address")
}

/// One line of the digest's details, or `None` when it should not be shown: a local whose value gdb could not read
/// (`[1]: x = <error reading variable: ...>` or `Value cannot be represented ...`) is not a value. In a longer
/// line (a list of uniform variables) the gdb message is replaced by `<unreadable>`.
pub fn scrub_unreadable(line: &str) -> Option<String> {
    let has_err = line.contains("<error reading variable")
        || line.contains("Value cannot be represented")
        || line.contains("Cannot access memory at address");
    if !has_err {
        return Some(line.to_string());
    }
    if line.split_once(": ").is_some_and(|(_, rest)| {
        rest.split_once(" = ")
            .is_some_and(|(_, v)| is_unreadable_gdb_value(v))
    }) && line.starts_with('[')
    {
        return None;
    }
    let mut out = String::new();
    let mut rest = line;
    while let Some(p) = rest.find("<error reading variable") {
        out.push_str(&rest[..p]);
        out.push_str("<unreadable>");
        rest = match rest[p..].find('>') {
            Some(e) => &rest[p + e + 1..],
            None => "",
        };
    }
    out.push_str(rest);
    if out.contains("Value cannot be represented") {
        out = out.replace(
            "Value cannot be represented as integer of 8 bytes",
            "<unreadable>",
        );
    }
    Some(out)
}

/// `[1]: line@entry = 95`: the value an argument had on entry, shown next to the argument itself.
pub fn is_entry_copy(line: &str) -> bool {
    line.split_once(": ").is_some_and(|(_, rest)| {
        rest.split(" = ")
            .next()
            .is_some_and(|n| n.ends_with("@entry"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_parse_with_and_without_a_condition() {
        assert_eq!(
            RaiseSpec::parse("PetscError"),
            Some(RaiseSpec::new("PetscError"))
        );
        let s = RaiseSpec::parse(" PetscError if p == 1 ").unwrap();
        assert_eq!(s.location, "PetscError");
        assert_eq!(s.condition.as_deref(), Some("p == 1"));
        assert_eq!(s.describe(), "PetscError if p == 1");
        assert_eq!(RaiseSpec::parse(""), None);
        assert_eq!(RaiseSpec::parse("two words"), None);
        let d = default_specs();
        assert!(d.iter().any(|s| s.location == "PetscError") && d.len() == 4);
    }

    #[test]
    fn default_raise_functions_are_armed_only_for_programs_that_have_them() {
        let dir = std::env::temp_dir().join(format!("mpidbg-raise-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let elf = |name: &str, body: &[u8]| {
            let p = dir.join(name);
            let mut bytes = b"\x7fELF".to_vec();
            bytes.extend_from_slice(body);
            std::fs::write(&p, bytes).unwrap();
            p.to_string_lossy().into_owned()
        };
        let petsc = elf("petsc_app", b"....PetscCall....PetscError\0....");
        let lammps = elf(
            "lmp",
            b"_ZN9LAMMPS_NS5Error3allEPKciRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
        );
        let plain = elf("plain_app", b"main\0MPI_Init\0exit\0");
        let cpp = elf("cpp_app", b"main\0MPI_Init\0__cxa_throw\0");
        let script = dir.join("run.py");
        std::fs::write(&script, "PetscError").unwrap();
        let l = |app: &str| {
            vec![
                "mpirun".to_string(),
                "-np".into(),
                "4".into(),
                app.to_string(),
                "--flag".into(),
            ]
        };
        let names = |v: Vec<RaiseSpec>| v.into_iter().map(|s| s.location).collect::<Vec<_>>();
        assert_eq!(names(detect_defaults(&l(&petsc))), ["PetscError"]);
        assert_eq!(
            names(detect_defaults(&l(&lammps))),
            ["LAMMPS_NS::Error::all"]
        );
        assert_eq!(names(detect_defaults(&l(&cpp))), ["__cxa_throw"]);
        assert!(detect_defaults(&l(&plain)).is_empty());
        // a script and a missing file are not executables; the launcher itself is never searched
        assert!(detect_defaults(&l(&script.to_string_lossy())).is_empty());
        assert!(detect_defaults(&l("/no/such/app")).is_empty());
        // a needle that straddles two read chunks is still found
        let big = dir.join("big");
        let mut bytes = vec![b'x'; (8 << 20) - 4];
        bytes.extend_from_slice(b"PetscError");
        std::fs::write(&big, bytes).unwrap();
        assert_eq!(
            file_mentions(&big, &["PetscError", "Nope"]),
            vec![true, false]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unreadable_variables_are_not_digest_lines_and_entry_copies_are_told_apart() {
        let err = "[0-1]: ierr_petsc_abort_ = <error reading variable: dwarf2_find_location_expression: Corrupted DWARF expression.>";
        assert_eq!(scrub_unreadable(err), None);
        assert_eq!(
            scrub_unreadable("[0-1]: line = 95").as_deref(),
            Some("[0-1]: line = 95")
        );
        assert_eq!(
            scrub_unreadable(
                "    Uniform Variables in `f`: a = 1, b = <error reading variable b: nope>, c = 3"
            )
            .as_deref(),
            Some("    Uniform Variables in `f`: a = 1, b = <unreadable>, c = 3")
        );
        assert!(is_entry_copy("[0-1]: line@entry = 95"));
        assert!(!is_entry_copy("[0-1]: line = 95"));
    }
}
