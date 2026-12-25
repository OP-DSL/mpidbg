//! Program global variables for cross-rank comparison (`WI-074`).
//!
//! At a hang or fault the digest compares the locals of the divergent frames. Replicated program
//! state that has diverged between ranks (a level count, a phase flag, a loop bound kept in a
//! global) does not show up there. On the TB2-05 hang (`docs/EVALUATION_REVIEW.md` §8.4),
//! `cur_max_level` was 1 on rank 0 and 0 on the other ranks, and it was the defect's variable.
//!
//! This module lists the integer-like global variables that the application itself defines:
//! DWARF variables with a static `DW_OP_addr` location, in the executable's own C, C++ and Fortran
//! compilation units, at file, namespace or Fortran-module scope. A daemon can then read them all
//! with a few memory reads per rank instead of one expression evaluation per variable.

use crate::dwarf_types::{load_dwarf, Slice};
use anyhow::{Context as _, Result};
use gimli::{AttributeValue, Dwarf, Reader as _, Unit, UnitOffset};
use object::Object;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// One integer-like global variable of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramGlobal {
    /// `name`, `ns::name` (C++) or `module::name` (Fortran). A file-static that shares its name with
    /// another listed global has ` (file.c)` appended.
    pub name: String,
    /// Static (link-time) address; add the module's load bias for the runtime address.
    pub addr: u64,
    /// 1, 2, 4 or 8 bytes.
    pub size: u8,
    pub signed: bool,
    pub boolean: bool,
}

/// The program's integer-like globals, sorted by address.
#[derive(Debug, Clone, Default)]
pub struct ProgramGlobals {
    pub vars: Vec<ProgramGlobal>,
    pub little_endian: bool,
    /// Candidates left out because the list hit [`MAX_GLOBALS`].
    pub truncated: usize,
}

/// Upper bound on the number of globals listed for one executable.
pub const MAX_GLOBALS: usize = 20_000;

struct Candidate {
    var: ProgramGlobal,
    cu_base: String,
    external: bool,
}

pub(crate) fn attr_str(
    dwarf: &Dwarf<Slice>,
    unit: &Unit<Slice>,
    v: Option<AttributeValue<Slice>>,
) -> Option<String> {
    let s = dwarf.attr_string(unit, v?).ok()?;
    s.to_string_lossy().ok().map(|c| c.into_owned())
}

pub(crate) fn flag(v: Option<AttributeValue<Slice>>) -> bool {
    matches!(v, Some(AttributeValue::Flag(true)))
}

pub(crate) fn unit_ref(v: Option<AttributeValue<Slice>>) -> Option<UnitOffset> {
    match v? {
        AttributeValue::UnitRef(o) => Some(o),
        _ => None,
    }
}

/// `DW_AT_location` that is exactly `DW_OP_addr <address>`.
fn static_address(v: Option<AttributeValue<Slice>>, addr_size: u8, little: bool) -> Option<u64> {
    let AttributeValue::Exprloc(expr) = v? else {
        return None;
    };
    let bytes = expr.0.to_slice().ok()?;
    let n = addr_size as usize;
    if bytes.len() != 1 + n || bytes[0] != gimli::DW_OP_addr.0 {
        return None;
    }
    let raw = &bytes[1..];
    let mut a = 0u64;
    if little {
        for (k, b) in raw.iter().enumerate() {
            a |= u64::from(*b) << (8 * k);
        }
    } else {
        for b in raw {
            a = (a << 8) | u64::from(*b);
        }
    }
    (a != 0).then_some(a)
}

/// Follows typedefs and `volatile`/`_Atomic` to an integer, boolean or enum type:
/// `(size, signed, boolean)`. `const` objects are left out: they cannot diverge.
fn scalar_type(unit: &Unit<Slice>, mut off: UnitOffset) -> Option<(u8, bool, bool)> {
    for _ in 0..16 {
        let t = unit.entry(off).ok()?;
        match t.tag() {
            gimli::DW_TAG_typedef | gimli::DW_TAG_volatile_type | gimli::DW_TAG_atomic_type => {
                off = unit_ref(t.attr_value(gimli::DW_AT_type))?;
            }
            gimli::DW_TAG_base_type => {
                let size = t.attr_value(gimli::DW_AT_byte_size)?.udata_value()?;
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return None;
                }
                let Some(AttributeValue::Encoding(enc)) = t.attr_value(gimli::DW_AT_encoding)
                else {
                    return None;
                };
                return match enc {
                    gimli::DW_ATE_signed | gimli::DW_ATE_signed_char => {
                        Some((size as u8, true, false))
                    }
                    gimli::DW_ATE_unsigned | gimli::DW_ATE_unsigned_char => {
                        Some((size as u8, false, false))
                    }
                    gimli::DW_ATE_boolean => Some((size as u8, false, true)),
                    _ => None,
                };
            }
            gimli::DW_TAG_enumeration_type => {
                let size = t.attr_value(gimli::DW_AT_byte_size)?.udata_value()?;
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return None;
                }
                let signed = unit_ref(t.attr_value(gimli::DW_AT_type))
                    .and_then(|u| scalar_type(unit, u))
                    .is_some_and(|(_, s, _)| s);
                return Some((size as u8, signed, false));
            }
            _ => return None,
        }
    }
    None
}

/// Compilation units of the C runtime, the compiler's support libraries and anything installed
/// under the system prefixes: their globals are not the application's state.
pub(crate) fn is_system_cu(name: &str, comp_dir: &str) -> bool {
    let full = if name.starts_with('/') || comp_dir.is_empty() {
        name.to_string()
    } else {
        format!("{comp_dir}/{name}")
    };
    const PREFIXES: [&str; 8] = [
        "/usr/",
        "/lib/",
        "/lib64/",
        "/opt/rh/",
        "/opt/cray/",
        "/opt/intel/",
        "/opt/nvidia/",
        "/opt/rocm",
    ];
    const PARTS: [&str; 6] = [
        "/sysdeps/",
        "/glibc-",
        "/libgcc/",
        "/libgfortran/",
        "/libstdc++",
        "/csu/",
    ];
    PREFIXES.iter().any(|p| full.starts_with(p)) || PARTS.iter().any(|p| full.contains(p))
}

/// Names that belong to the language runtime or a library, not to the program's state.
fn is_runtime_name(qualified: &str) -> bool {
    const NAMESPACES: [&str; 6] = [
        "std::",
        "__gnu_cxx::",
        "__cxxabiv1::",
        "boost::",
        "__gnu_debug::",
        "Kokkos::Impl::",
    ];
    NAMESPACES.iter().any(|p| qualified.starts_with(p))
        || qualified.contains('<')
        || qualified.contains('(')
        || qualified
            .split("::")
            .any(|c| c.starts_with("__") || c.starts_with("_IO_") || c.is_empty())
}

struct Walk<'a> {
    dwarf: &'a Dwarf<Slice>,
    unit: &'a Unit<Slice>,
    addr_size: u8,
    little: bool,
    cu_base: String,
    seen: &'a mut HashSet<u64>,
    out: &'a mut Vec<Candidate>,
}

impl Walk<'_> {
    fn children(
        &mut self,
        node: gimli::EntriesTreeNode<'_, '_, Slice>,
        prefix: &str,
        depth: u32,
    ) -> gimli::Result<()> {
        let mut it = node.children();
        while let Some(child) = it.next()? {
            let tag = child.entry().tag();
            match tag {
                gimli::DW_TAG_namespace | gimli::DW_TAG_module if depth < 8 => {
                    let name = attr_str(
                        self.dwarf,
                        self.unit,
                        child.entry().attr_value(gimli::DW_AT_name),
                    );
                    // Anonymous namespaces are file-local: keep their members under the outer prefix.
                    let p = match name {
                        Some(n) => format!("{prefix}{n}::"),
                        None => prefix.to_string(),
                    };
                    self.children(child, &p, depth + 1)?;
                }
                gimli::DW_TAG_variable => self.variable(child.entry(), prefix),
                _ => {}
            }
        }
        Ok(())
    }

    fn variable(&mut self, e: &gimli::DebuggingInformationEntry<Slice>, prefix: &str) {
        if flag(e.attr_value(gimli::DW_AT_declaration))
            || flag(e.attr_value(gimli::DW_AT_artificial))
        {
            return;
        }
        let Some(addr) = static_address(
            e.attr_value(gimli::DW_AT_location),
            self.addr_size,
            self.little,
        ) else {
            return;
        };
        if !self.seen.insert(addr) {
            return;
        }
        // A definition outside its class/namespace points at the declaration for the name and type.
        let spec = unit_ref(e.attr_value(gimli::DW_AT_specification))
            .or_else(|| unit_ref(e.attr_value(gimli::DW_AT_abstract_origin)))
            .and_then(|o| self.unit.entry(o).ok());
        let get = |at: gimli::DwAt| {
            e.attr_value(at)
                .or_else(|| spec.as_ref().and_then(|s| s.attr_value(at)))
        };
        let Some(name) = attr_str(self.dwarf, self.unit, get(gimli::DW_AT_name)) else {
            return;
        };
        let linkage = attr_str(self.dwarf, self.unit, get(gimli::DW_AT_linkage_name))
            .or_else(|| attr_str(self.dwarf, self.unit, get(gimli::DW_AT_MIPS_linkage_name)));
        let qualified = match linkage {
            Some(l) => {
                let d = crate::demangle_symbol(&l);
                if d != l && !d.contains('(') {
                    d
                } else {
                    format!("{prefix}{name}")
                }
            }
            None => format!("{prefix}{name}"),
        };
        if is_runtime_name(&qualified) {
            return;
        }
        let Some((size, signed, boolean)) =
            unit_ref(get(gimli::DW_AT_type)).and_then(|t| scalar_type(self.unit, t))
        else {
            return;
        };
        self.out.push(Candidate {
            var: ProgramGlobal {
                name: qualified,
                addr,
                size,
                signed,
                boolean,
            },
            cu_base: self.cu_base.clone(),
            external: flag(get(gimli::DW_AT_external)),
        });
    }
}

impl ProgramGlobals {
    /// Reads the DWARF of `path` (an executable) and lists its integer-like globals.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let obj =
            object::File::parse(&*raw).with_context(|| format!("parse {}", path.display()))?;
        let dwarf = load_dwarf(&obj)?;
        let little = obj.is_little_endian();
        let addr_size: u8 = if obj.is_64() { 8 } else { 4 };
        let mut seen = HashSet::new();
        let mut cands: Vec<Candidate> = Vec::new();
        let mut units = dwarf.units();
        while let Ok(Some(header)) = units.next() {
            let Ok(unit) = dwarf.unit(header) else {
                continue;
            };
            let lossy = |r: &Option<Slice>| {
                r.as_ref()
                    .and_then(|s| s.to_string_lossy().ok().map(|c| c.into_owned()))
                    .unwrap_or_default()
            };
            let name = lossy(&unit.name);
            let comp_dir = lossy(&unit.comp_dir);
            if is_system_cu(&name, &comp_dir) {
                continue;
            }
            let Ok(mut tree) = unit.entries_tree(None) else {
                continue;
            };
            let Ok(root) = tree.root() else {
                continue;
            };
            if let Some(AttributeValue::Language(lang)) =
                root.entry().attr_value(gimli::DW_AT_language)
            {
                let l = lang.static_string().unwrap_or("");
                if !(l.starts_with("DW_LANG_C") || l.starts_with("DW_LANG_Fortran")) {
                    continue;
                }
            }
            let cu_base = Path::new(&name)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or(name.clone());
            let mut w = Walk {
                dwarf: &dwarf,
                unit: &unit,
                addr_size,
                little,
                cu_base,
                seen: &mut seen,
                out: &mut cands,
            };
            let _ = w.children(root, "", 0);
        }
        // File-statics that share a name (`static int initialized;` in two files) get their file.
        let mut count: HashMap<String, usize> = HashMap::new();
        for c in &cands {
            *count.entry(c.var.name.clone()).or_default() += 1;
        }
        let mut vars: Vec<ProgramGlobal> = cands
            .into_iter()
            .map(|mut c| {
                if count[&c.var.name] > 1 && !c.external {
                    c.var.name = format!("{} ({})", c.var.name, c.cu_base);
                }
                c.var
            })
            .collect();
        vars.sort_by_key(|v| v.addr);
        let truncated = vars.len().saturating_sub(MAX_GLOBALS);
        vars.truncate(MAX_GLOBALS);
        Ok(Self {
            vars,
            little_endian: little,
            truncated,
        })
    }

    /// Groups the variables into contiguous reads `(start, len, index range)`: a variable joins
    /// the current read when it starts at most `max_gap` bytes after it and the read stays within
    /// `max_len` bytes.
    pub fn spans(&self, max_gap: u64, max_len: u64) -> Vec<(u64, u64, Range<usize>)> {
        let v = &self.vars;
        let mut out = Vec::new();
        let mut i = 0;
        while i < v.len() {
            let start = v[i].addr;
            let mut end = start + u64::from(v[i].size);
            let mut j = i + 1;
            while j < v.len() {
                let e = v[j].addr + u64::from(v[j].size);
                if v[j].addr > end + max_gap || e - start > max_len {
                    break;
                }
                end = end.max(e);
                j += 1;
            }
            out.push((start, end - start, i..j));
            i = j;
        }
        out
    }
}

/// Formats the value of `g` from its bytes (at least `g.size` of them).
pub fn decode_value(g: &ProgramGlobal, bytes: &[u8], little_endian: bool) -> Option<String> {
    let b = bytes.get(..g.size as usize)?;
    let mut u = 0u64;
    if little_endian {
        for (k, x) in b.iter().enumerate() {
            u |= u64::from(*x) << (8 * k);
        }
    } else {
        for x in b {
            u = (u << 8) | u64::from(*x);
        }
    }
    if g.boolean {
        return Some(if u != 0 { "true" } else { "false" }.into());
    }
    if g.signed {
        let shift = 64 - 8 * u32::from(g.size);
        Some((((u << shift) as i64) >> shift).to_string())
    } else {
        Some(u.to_string())
    }
}

/// Process-wide cache of [`ProgramGlobals`] keyed by executable path.
pub fn cached_program_globals(path: &Path) -> Option<Arc<ProgramGlobals>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<ProgramGlobals>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(v) = cache.lock().unwrap().get(path) {
        return v.clone();
    }
    let v = ProgramGlobals::load(path).ok().map(Arc::new);
    cache.lock().unwrap().insert(path.to_path_buf(), v.clone());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(name: &str, addr: u64, size: u8) -> ProgramGlobal {
        ProgramGlobal {
            name: name.into(),
            addr,
            size,
            signed: true,
            boolean: false,
        }
    }

    #[test]
    fn decodes_signed_unsigned_and_boolean_values() {
        let mut v = g("x", 0, 4);
        assert_eq!(
            decode_value(&v, &[0xff, 0xff, 0xff, 0xff], true).unwrap(),
            "-1"
        );
        v.signed = false;
        assert_eq!(
            decode_value(&v, &[0xff, 0xff, 0xff, 0xff], true).unwrap(),
            "4294967295"
        );
        let v8 = g("y", 0, 8);
        assert_eq!(decode_value(&v8, &7i64.to_le_bytes(), true).unwrap(), "7");
        assert_eq!(
            decode_value(&v8, &(-3i64).to_be_bytes(), false).unwrap(),
            "-3"
        );
        let mut b = g("f", 0, 1);
        b.boolean = true;
        assert_eq!(decode_value(&b, &[1], true).unwrap(), "true");
        assert!(decode_value(&v8, &[1, 2], true).is_none(), "short buffer");
    }

    #[test]
    fn spans_merge_close_variables_and_split_on_gaps_and_length() {
        let pg = ProgramGlobals {
            vars: vec![
                g("a", 0x1000, 4),
                g("b", 0x1004, 4),
                g("c", 0x1010, 8),
                g("d", 0x9000, 4),
            ],
            little_endian: true,
            truncated: 0,
        };
        let s = pg.spans(64, 4096);
        assert_eq!(s, vec![(0x1000, 0x18, 0..3), (0x9000, 4, 3..4)]);
        let s = pg.spans(64, 8);
        assert_eq!(s.len(), 3, "length cap splits a, b | c | d: {s:?}");
    }

    #[test]
    fn system_units_and_runtime_names_are_left_out() {
        assert!(is_system_cu(
            "../sysdeps/x86_64/start.S",
            "/build/glibc-2.28"
        ));
        assert!(is_system_cu("/usr/include/stdio.h", ""));
        assert!(!is_system_cu("src/block.c", "/tmp/ws"));
        assert!(is_runtime_name("std::__ioinit"));
        assert!(is_runtime_name("__dso_handle"));
        assert!(!is_runtime_name("fields::u"));
        assert!(!is_runtime_name("cur_max_level"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn lists_integer_globals_of_a_c_program() {
        use std::process::Command;
        let dir = std::env::temp_dir().join(format!("mpidbg-glob-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("a.c"),
            "int cur_max_level = 1; static int count; const int fixed = 3; double timer;\n\
             int *ptr; int arr[4]; enum mode { A, B } g_mode = B; _Bool done; volatile long ticks;\n\
             static int shared_name = 5;\n\
             int bump(void) { static int calls; return ++calls + count + shared_name; }\n\
             int main(void) { return bump() + cur_max_level; }\n",
        )
        .unwrap();
        fs::write(
            dir.join("b.c"),
            "static int shared_name = 6; int get_b(void) { return shared_name; }\n",
        )
        .unwrap();
        let exe = dir.join("t");
        let ok = Command::new("cc")
            .args(["-g", "-O0", "-o"])
            .arg(&exe)
            .arg(dir.join("a.c"))
            .arg(dir.join("b.c"))
            .current_dir(&dir)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            eprintln!("skipping: no C compiler");
            return;
        }
        let pg = ProgramGlobals::load(&exe).unwrap();
        let names: Vec<&str> = pg.vars.iter().map(|v| v.name.as_str()).collect();
        for want in [
            "cur_max_level",
            "count",
            "g_mode",
            "done",
            "ticks",
            "shared_name (a.c)",
            "shared_name (b.c)",
        ] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        for not in ["fixed", "timer", "ptr", "arr", "calls"] {
            assert!(!names.contains(&not), "{not} listed: {names:?}");
        }
        let cml = pg.vars.iter().find(|v| v.name == "cur_max_level").unwrap();
        assert_eq!((cml.size, cml.signed, cml.boolean), (4, true, false));
        assert!(pg.vars.iter().find(|v| v.name == "done").unwrap().boolean);
        assert!(
            pg.vars.windows(2).all(|w| w[0].addr < w[1].addr),
            "sorted by address"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
