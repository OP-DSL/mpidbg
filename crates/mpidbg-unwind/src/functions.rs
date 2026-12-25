//! The program's own functions, for the differential run (`WI-060`).
//!
//! A silent wrong result that appears only at some rank counts leaves nothing to inspect at the
//! end of the run: no rank crashed or hung, and no variable differs between ranks. What differs is
//! what some function computed, compared with the same program at another rank count. To record
//! that, the daemon needs every function the application itself defines, with its address, its
//! size and what kind of value it returns. This module reads them from DWARF: out-of-line
//! `DW_TAG_subprogram` entries with a code range, in the executable's own C, C++ and Fortran
//! compilation units.

use crate::dwarf_types::{load_dwarf, Slice};
use crate::globals::{attr_str, flag, is_system_cu, unit_ref};
use anyhow::{Context as _, Result};
use gimli::{AttributeValue, Dwarf, Unit, UnitOffset};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// What a function returns, as far as a debugger can read it from the return registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetKind {
    /// No return value.
    Void,
    /// A struct, union, array, long double, complex number or anything else not in a register.
    Opaque,
    /// Integer or enumeration of 1, 2, 4 or 8 bytes.
    Int {
        size: u8,
        signed: bool,
    },
    Bool,
    /// `float` (4) or `double` (8).
    Float(u8),
    /// Pointer or reference: only null or not null is recorded.
    Ptr,
}

impl RetKind {
    /// Whether the return value can be summed.
    pub fn captured(self) -> bool {
        !matches!(self, RetKind::Void | RetKind::Opaque)
    }

    /// Short label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            RetKind::Void => "void",
            RetKind::Opaque => "struct",
            RetKind::Int { .. } => "int",
            RetKind::Bool => "bool",
            RetKind::Float(_) => "float",
            RetKind::Ptr => "pointer",
        }
    }
}

/// A pointer (or Fortran by-reference) parameter to a scalar, which the function may write.
/// Its value after the call is recorded like a return value (`WI-075`).
#[derive(Debug, Clone, PartialEq)]
pub struct OutParam {
    pub name: String,
    /// Integer argument register that holds the pointer on entry: 0 = `rdi`, 1 = `rsi`, 2 = `rdx`,
    /// 3 = `rcx`, 4 = `r8`, 5 = `r9`; `x0` to `x5` on aarch64.
    pub reg: u8,
    /// What it points to: a 4- or 8-byte `Int` or a `Float`.
    pub pointee: RetKind,
}

/// Most out-parameters recorded per function.
pub const MAX_OUT_PARAMS: usize = 4;

/// One out-of-line function of the application.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramFunction {
    /// `name`, `ns::name` or the demangled C++ name.
    pub name: String,
    /// Base name of the compilation unit the code was compiled from.
    pub file: String,
    /// Static (link-time) entry address; add the module's load bias for the runtime address.
    pub addr: u64,
    pub size: u64,
    pub ret: RetKind,
    /// Scalars the function may write through its arguments (in the first six argument registers).
    pub out_params: Vec<OutParam>,
}

/// The application's functions, sorted by address.
#[derive(Debug, Clone, Default)]
pub struct ProgramFunctions {
    pub funcs: Vec<ProgramFunction>,
}

/// Upper bound on the functions listed for one executable.
pub const MAX_FUNCTIONS: usize = 200_000;

/// `ns::f<T>` from a demangled signature such as `void ns::f<T>(int)` or
/// `ns::C<T>::type ns::f<T>(int, double)`: the parameter list and the return type are dropped.
fn bare_name(demangled: &str) -> String {
    let mut depth = 0usize;
    let mut end = demangled.len();
    for (i, c) in demangled.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            '(' if depth == 0 => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    let head = demangled[..end].trim();
    // The name starts after the last space outside the template arguments (the return type
    // comes before it); `operator new` keeps its space.
    let from = head.find("operator").unwrap_or(head.len());
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, c) in head.char_indices() {
        if i >= from {
            break;
        }
        match c {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            ' ' if depth == 0 => start = i + 1,
            _ => {}
        }
    }
    head[start..].to_string()
}

/// Names that belong to the language runtime or a library, not to the application.
fn is_runtime_function(qualified: &str) -> bool {
    const NAMESPACES: [&str; 6] = [
        "std::",
        "__gnu_cxx::",
        "__cxxabiv1::",
        "boost::",
        "__gnu_debug::",
        "Kokkos::Impl::",
    ];
    qualified == "main"
        || qualified.starts_with("operator ")
        || qualified.starts_with("__")
        || NAMESPACES.iter().any(|p| qualified.starts_with(p))
        || qualified.contains("::__")
}

/// Follows typedefs and qualifiers to the type that decides how a value is returned.
fn ret_kind(unit: &Unit<Slice>, ty: Option<UnitOffset>) -> RetKind {
    let Some(mut off) = ty else {
        return RetKind::Void;
    };
    for _ in 0..16 {
        let Ok(t) = unit.entry(off) else {
            return RetKind::Opaque;
        };
        match t.tag() {
            gimli::DW_TAG_typedef
            | gimli::DW_TAG_const_type
            | gimli::DW_TAG_volatile_type
            | gimli::DW_TAG_atomic_type
            | gimli::DW_TAG_restrict_type => match unit_ref(t.attr_value(gimli::DW_AT_type)) {
                Some(next) => off = next,
                None => return RetKind::Void,
            },
            gimli::DW_TAG_pointer_type
            | gimli::DW_TAG_reference_type
            | gimli::DW_TAG_rvalue_reference_type => return RetKind::Ptr,
            gimli::DW_TAG_enumeration_type => {
                let size = t
                    .attr_value(gimli::DW_AT_byte_size)
                    .and_then(|v| v.udata_value())
                    .unwrap_or(4);
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return RetKind::Opaque;
                }
                let signed = unit_ref(t.attr_value(gimli::DW_AT_type))
                    .map(|u| ret_kind(unit, Some(u)))
                    .is_some_and(|k| matches!(k, RetKind::Int { signed: true, .. }));
                return RetKind::Int {
                    size: size as u8,
                    signed,
                };
            }
            gimli::DW_TAG_base_type => {
                let size = t
                    .attr_value(gimli::DW_AT_byte_size)
                    .and_then(|v| v.udata_value())
                    .unwrap_or(0);
                let Some(AttributeValue::Encoding(enc)) = t.attr_value(gimli::DW_AT_encoding)
                else {
                    return RetKind::Opaque;
                };
                return match (enc, size) {
                    (gimli::DW_ATE_boolean, _) => RetKind::Bool,
                    (gimli::DW_ATE_float, 4) => RetKind::Float(4),
                    (gimli::DW_ATE_float, 8) => RetKind::Float(8),
                    (gimli::DW_ATE_signed | gimli::DW_ATE_signed_char, 1 | 2 | 4 | 8) => {
                        RetKind::Int {
                            size: size as u8,
                            signed: true,
                        }
                    }
                    (gimli::DW_ATE_unsigned | gimli::DW_ATE_unsigned_char, 1 | 2 | 4 | 8) => {
                        RetKind::Int {
                            size: size as u8,
                            signed: false,
                        }
                    }
                    _ => RetKind::Opaque,
                };
            }
            _ => return RetKind::Opaque,
        }
    }
    RetKind::Opaque
}

/// How a parameter is passed on x86-64 System V and aarch64 (AAPCS64), as far as the argument registers are
/// concerned. The two differ for structures only, and those end the walk (`Stop`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ParamClass {
    /// Takes the next integer register (integer, enumeration, bool, or a pointer we cannot read).
    Int,
    /// Takes a vector register: no integer register is used.
    Float,
    /// Takes the next integer register and points to something; `Some` when it is a writable scalar.
    Pointer(Option<RetKind>),
    /// Passed in a way not followed here: the registers of later parameters are not known.
    Stop,
}

/// Whether the type chain from `ty` down to its base passes a `const`.
fn passes_const(unit: &Unit<Slice>, ty: UnitOffset) -> bool {
    let mut off = ty;
    for _ in 0..16 {
        let Ok(t) = unit.entry(off) else {
            return false;
        };
        match t.tag() {
            gimli::DW_TAG_const_type => return true,
            gimli::DW_TAG_typedef
            | gimli::DW_TAG_volatile_type
            | gimli::DW_TAG_atomic_type
            | gimli::DW_TAG_restrict_type => match unit_ref(t.attr_value(gimli::DW_AT_type)) {
                Some(next) => off = next,
                None => return false,
            },
            _ => return false,
        }
    }
    false
}

/// A scalar worth reading back: integers and floats of 4 or 8 bytes. One-byte and two-byte
/// pointees are mostly strings and byte buffers.
fn is_out_scalar(k: RetKind) -> bool {
    matches!(k, RetKind::Int { size: 4 | 8, .. } | RetKind::Float(4 | 8))
}

/// Classifies one parameter. In Fortran every argument is passed by reference, and DWARF gives the
/// pointee type (`real(kind=8)`) rather than a pointer type.
fn param_class(unit: &Unit<Slice>, ty: Option<UnitOffset>, fortran: bool) -> ParamClass {
    let Some(mut off) = ty else {
        return ParamClass::Stop;
    };
    for _ in 0..16 {
        let Ok(t) = unit.entry(off) else {
            return ParamClass::Stop;
        };
        match t.tag() {
            gimli::DW_TAG_typedef
            | gimli::DW_TAG_const_type
            | gimli::DW_TAG_volatile_type
            | gimli::DW_TAG_atomic_type
            | gimli::DW_TAG_restrict_type => match unit_ref(t.attr_value(gimli::DW_AT_type)) {
                Some(next) => off = next,
                None => return ParamClass::Stop,
            },
            gimli::DW_TAG_pointer_type
            | gimli::DW_TAG_reference_type
            | gimli::DW_TAG_rvalue_reference_type => {
                // A Fortran `pointer` or `allocatable` dummy is the address of a descriptor.
                if fortran {
                    return ParamClass::Pointer(None);
                }
                let pointee = unit_ref(t.attr_value(gimli::DW_AT_type))
                    .filter(|p| !passes_const(unit, *p))
                    .map(|p| ret_kind(unit, Some(p)))
                    .filter(|k| is_out_scalar(*k));
                return ParamClass::Pointer(pointee);
            }
            gimli::DW_TAG_array_type => return ParamClass::Pointer(None),
            _ => {
                let k = ret_kind(unit, Some(off));
                if fortran {
                    return ParamClass::Pointer(Some(k).filter(|k| is_out_scalar(*k)));
                }
                return match k {
                    RetKind::Float(_) => ParamClass::Float,
                    RetKind::Int { .. } | RetKind::Bool | RetKind::Ptr => ParamClass::Int,
                    RetKind::Void | RetKind::Opaque => ParamClass::Stop,
                };
            }
        }
    }
    ParamClass::Stop
}

/// Functions that release memory: reading what their pointer arguments point to after the call
/// could fault.
fn releases_memory(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    [
        "free", "destroy", "dealloc", "delete", "release", "finaliz", "cleanup", "teardown",
        "shutdown", "close",
    ]
    .iter()
    .any(|w| l.contains(w))
}

struct Walk<'a> {
    dwarf: &'a Dwarf<Slice>,
    unit: &'a Unit<Slice>,
    fortran: bool,
    cu_base: String,
    seen: &'a mut HashSet<u64>,
    out: &'a mut Vec<ProgramFunction>,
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
            match child.entry().tag() {
                gimli::DW_TAG_namespace | gimli::DW_TAG_module if depth < 8 => {
                    let name = attr_str(
                        self.dwarf,
                        self.unit,
                        child.entry().attr_value(gimli::DW_AT_name),
                    );
                    let p = match name {
                        Some(n) => format!("{prefix}{n}::"),
                        None => prefix.to_string(),
                    };
                    self.children(child, &p, depth + 1)?;
                }
                gimli::DW_TAG_subprogram => {
                    let e = child.entry().clone();
                    let params = if matches!(e.attr_value(gimli::DW_AT_low_pc), Some(AttributeValue::Addr(a)) if a != 0)
                    {
                        self.out_params(child)
                    } else {
                        Vec::new()
                    };
                    self.subprogram(&e, prefix, params);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// An attribute of the entry itself or, failing that, of what it specifies or instantiates.
    fn attr_via_origin(
        &self,
        e: &gimli::DebuggingInformationEntry<Slice>,
        at: gimli::DwAt,
    ) -> Option<AttributeValue<Slice>> {
        if let Some(v) = e.attr_value(at) {
            return Some(v);
        }
        let mut next = unit_ref(e.attr_value(gimli::DW_AT_specification))
            .or_else(|| unit_ref(e.attr_value(gimli::DW_AT_abstract_origin)));
        for _ in 0..4 {
            let o = next?;
            let d = self.unit.entry(o).ok()?;
            if let Some(v) = d.attr_value(at) {
                return Some(v);
            }
            next = unit_ref(d.attr_value(gimli::DW_AT_specification))
                .or_else(|| unit_ref(d.attr_value(gimli::DW_AT_abstract_origin)));
        }
        None
    }

    /// The writable scalar parameters of a subprogram, with the register each arrives in.
    fn out_params(&self, node: gimli::EntriesTreeNode<'_, '_, Slice>) -> Vec<OutParam> {
        let mut out = Vec::new();
        let mut reg = 0u8;
        let mut it = node.children();
        while let Ok(Some(child)) = it.next() {
            let p = child.entry();
            if p.tag() != gimli::DW_TAG_formal_parameter {
                continue;
            }
            let ty = unit_ref(self.attr_via_origin(p, gimli::DW_AT_type));
            let artificial = flag(self.attr_via_origin(p, gimli::DW_AT_artificial));
            match param_class(self.unit, ty, self.fortran) {
                ParamClass::Stop => break,
                ParamClass::Float => {}
                ParamClass::Int => reg += 1,
                ParamClass::Pointer(pointee) => {
                    if let (Some(pointee), false) = (pointee, artificial) {
                        let name = attr_str(
                            self.dwarf,
                            self.unit,
                            self.attr_via_origin(p, gimli::DW_AT_name),
                        )
                        .unwrap_or_else(|| format!("arg{reg}"));
                        if out.len() < MAX_OUT_PARAMS {
                            out.push(OutParam { name, reg, pointee });
                        }
                    }
                    reg += 1;
                }
            }
            if reg >= 6 {
                break;
            }
        }
        out
    }

    fn subprogram(
        &mut self,
        e: &gimli::DebuggingInformationEntry<Slice>,
        prefix: &str,
        mut out_params: Vec<OutParam>,
    ) {
        if flag(e.attr_value(gimli::DW_AT_declaration))
            || flag(self.attr_via_origin(e, gimli::DW_AT_artificial))
        {
            return;
        }
        let Some(AttributeValue::Addr(low)) = e.attr_value(gimli::DW_AT_low_pc) else {
            return;
        };
        let size = match e.attr_value(gimli::DW_AT_high_pc) {
            Some(AttributeValue::Udata(n)) => n,
            Some(AttributeValue::Addr(high)) => high.saturating_sub(low),
            _ => return,
        };
        if low == 0 || size == 0 || !self.seen.insert(low) {
            return;
        }
        let Some(name) = attr_str(
            self.dwarf,
            self.unit,
            self.attr_via_origin(e, gimli::DW_AT_name),
        ) else {
            return;
        };
        let linkage = attr_str(
            self.dwarf,
            self.unit,
            self.attr_via_origin(e, gimli::DW_AT_linkage_name),
        )
        .or_else(|| {
            attr_str(
                self.dwarf,
                self.unit,
                self.attr_via_origin(e, gimli::DW_AT_MIPS_linkage_name),
            )
        });
        let qualified = match linkage {
            Some(l) => {
                let d = crate::demangle_symbol(&l);
                if d != l {
                    bare_name(&d)
                } else {
                    format!("{prefix}{name}")
                }
            }
            None => format!("{prefix}{name}"),
        };
        if is_runtime_function(&qualified) {
            return;
        }
        let ty = unit_ref(self.attr_via_origin(e, gimli::DW_AT_type));
        let ret = ret_kind(self.unit, ty);
        // A struct returned in memory shifts every argument register by one; a function that
        // frees memory may leave its pointers dangling.
        if ret == RetKind::Opaque || releases_memory(&qualified) {
            out_params.clear();
        }
        self.out.push(ProgramFunction {
            name: qualified,
            file: self.cu_base.clone(),
            addr: low,
            size,
            ret,
            out_params,
        });
    }
}

impl ProgramFunctions {
    /// Reads the DWARF of `path` (an executable) and lists the application's functions.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let obj =
            object::File::parse(&*raw).with_context(|| format!("parse {}", path.display()))?;
        let dwarf = load_dwarf(&obj)?;
        let mut seen = HashSet::new();
        let mut funcs: Vec<ProgramFunction> = Vec::new();
        let mut units = dwarf.units();
        while let Ok(Some(header)) = units.next() {
            let Ok(unit) = dwarf.unit(header) else {
                continue;
            };
            let lossy = |r: &Option<Slice>| {
                r.as_ref()
                    .and_then(|s| {
                        gimli::Reader::to_string_lossy(s)
                            .ok()
                            .map(|c| c.into_owned())
                    })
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
            let mut fortran = false;
            if let Some(AttributeValue::Language(lang)) =
                root.entry().attr_value(gimli::DW_AT_language)
            {
                let l = lang.static_string().unwrap_or("");
                if !(l.starts_with("DW_LANG_C") || l.starts_with("DW_LANG_Fortran")) {
                    continue;
                }
                fortran = l.starts_with("DW_LANG_Fortran");
            }
            let cu_base = Path::new(&name)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or(name.clone());
            let mut w = Walk {
                dwarf: &dwarf,
                unit: &unit,
                fortran,
                cu_base,
                seen: &mut seen,
                out: &mut funcs,
            };
            let _ = w.children(root, "", 0);
        }
        funcs.sort_by_key(|f| f.addr);
        funcs.truncate(MAX_FUNCTIONS);
        Ok(Self { funcs })
    }

    /// The functions to trace: those whose name or file contains one of `terms` (all when there
    /// are none), at most `max` of them, largest first when the list has to be cut. Returns them
    /// in address order, with the number of matches before the cut.
    pub fn select(&self, terms: &[String], max: usize) -> (Vec<&ProgramFunction>, usize) {
        let mut hit: Vec<&ProgramFunction> = self
            .funcs
            .iter()
            .filter(|f| {
                terms.is_empty()
                    || terms
                        .iter()
                        .any(|t| f.name.contains(t) || f.file.contains(t))
            })
            .collect();
        let total = hit.len();
        if hit.len() > max {
            hit.sort_by(|a, b| b.size.cmp(&a.size).then(a.addr.cmp(&b.addr)));
            hit.truncate(max);
            hit.sort_by_key(|f| f.addr);
        }
        (hit, total)
    }
}

/// Libraries that are never the application's own code: the dynamic loader and the C/C++/Fortran runtimes, the MPI
/// stack and its transports, GPU and vendor math libraries, and the debugger's own shims. Matched on the file name.
const RUNTIME_LIB_PREFIXES: &[&str] = &[
    "ld-",
    "ld.so",
    "libc.",
    "libc-",
    "libm.",
    "libm-",
    "libdl",
    "libpthread",
    "librt.",
    "libutil",
    "libresolv",
    "libnsl",
    "libgcc_s",
    "libstdc++",
    "libgfortran",
    "libquadmath",
    "libgomp",
    "libomp",
    "libiomp",
    "libatomic",
    "libasan",
    "libubsan",
    "liblsan",
    "libtsan",
    "libz.",
    "libbz2",
    "liblzma",
    "libzstd",
    "libselinux",
    "libpcre",
    "libcap.",
    "libuuid",
    "libudev",
    "libsystemd",
    "libnuma",
    "libhwloc",
    "libevent",
    "libltdl",
    "libfabric",
    "libibverbs",
    "librdmacm",
    "libmlx",
    "libefa",
    "libpsm",
    "libucm",
    "libucs",
    "libucp",
    "libuct",
    "libucx",
    "libpmix",
    "libpmi",
    "libprrte",
    "libprte",
    "libopen-",
    "libmpi",
    "libmpich",
    "libompi",
    "libmca",
    "libcuda",
    "libcudart",
    "libcublas",
    "libcufft",
    "libcusparse",
    "libcusolver",
    "libcurand",
    "libnvidia",
    "libnvrtc",
    "libnccl",
    "libamdhip",
    "libhsa",
    "libmkl",
    "libopenblas",
    "libblas",
    "liblapack",
    "libscalapack",
    "libfftw",
    "libcrypto",
    "libssl",
    "libgmp",
    "libpython",
    "libmpidbg",
    "libmsgq",
    "libcrash_guard",
    "linux-vdso",
];

/// System locations: nothing the user built lives there.
const SYSTEM_LIB_DIRS: &[&str] = &[
    "/lib/",
    "/lib32/",
    "/lib64/",
    "/usr/lib/",
    "/usr/lib32/",
    "/usr/lib64/",
    "/usr/libexec/",
    "/usr/share/",
    "/proc/",
    "/dev/",
    "/sys/",
];

/// Whether a file mapped into a process can hold the application's own code (`WI-076`): not a pseudo-file, not
/// under a system directory, and not one of the runtime, MPI, GPU or math libraries. The executable itself is always
/// traced and is not asked about.
pub fn is_application_module(path: &Path) -> bool {
    let s = path.to_string_lossy();
    if s.starts_with('[') || s.contains("(deleted)") || s.contains("memfd:") {
        return false;
    }
    if SYSTEM_LIB_DIRS.iter().any(|d| s.starts_with(d)) {
        return false;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    !RUNTIME_LIB_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Process-wide cache of [`ProgramFunctions`] keyed by executable path.
pub fn cached_program_functions(path: &Path) -> Option<Arc<ProgramFunctions>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<ProgramFunctions>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(v) = cache.lock().unwrap().get(path) {
        return v.clone();
    }
    let v = ProgramFunctions::load(path).ok().map(Arc::new);
    cache.lock().unwrap().insert(path.to_path_buf(), v.clone());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(name: &str, file: &str, addr: u64, size: u64) -> ProgramFunction {
        ProgramFunction {
            name: name.into(),
            file: file.into(),
            addr,
            size,
            ret: RetKind::Void,
            out_params: Vec::new(),
        }
    }

    #[test]
    fn only_the_applications_own_libraries_are_modules_to_trace() {
        let m = |p: &str| is_application_module(Path::new(p));
        // the liblammps of a thin `lmp_mpi`, a library next to the executable, one under a module tree
        assert!(m("/home/u/build/lammps-2024-buggy/liblammps_mpi.so.0"));
        assert!(m("/home/u/proj/bin/libsilentcore.so"));
        assert!(m("/apps/petsc/3.25/lib/libpetsc.so.3.25"));
        // the system, the runtimes, the MPI stack and the vendor libraries
        assert!(!m("/lib/x86_64-linux-gnu/libc.so.6"));
        assert!(!m("/usr/lib64/libstdc++.so.6"));
        assert!(!m("/opt/gcc/12/lib64/libgfortran.so.5"));
        assert!(!m("/opt/openmpi/5.0.11/lib/libmpi.so.40"));
        assert!(!m("/opt/openmpi/5.0.11/lib/libopen-pal.so.80"));
        assert!(!m("/opt/ucx/lib/libucp.so.0"));
        assert!(!m("/opt/cuda/12.3/lib64/libcudart.so.12"));
        assert!(!m("/opt/intel/mkl/lib/libmkl_core.so.2"));
        assert!(!m("/home/u/debugger/target/debug/libmpidbg_crash_guard.so"));
        assert!(!m("[vdso]"));
        assert!(!m("/dev/shm/mqt-123 (deleted)"));
        assert!(!m("/memfd:xyz (deleted)"));
    }

    #[test]
    fn runtime_names_are_not_the_applications() {
        assert!(is_runtime_function("main"));
        assert!(is_runtime_function("__libc_csu_init"));
        assert!(is_runtime_function("std::vector<int>::push_back"));
        assert!(is_runtime_function("ns::__detail"));
        assert!(!is_runtime_function("neighbor_sum"));
        assert!(!is_runtime_function("lammps::Neighbor::build"));
    }

    #[test]
    fn demangled_signatures_are_cut_down_to_the_name() {
        assert_eq!(bare_name("ns::f(int, double)"), "ns::f");
        assert_eq!(
            bare_name("void miniFE::get_ids<int>(int, int)"),
            "miniFE::get_ids<int>"
        );
        assert_eq!(
            bare_name("miniFE::TypeTraits<miniFE::Vector<double, int, int>::ScalarType>::magnitude_type miniFE::dot<miniFE::Vector<double, int, int> >(miniFE::Vector<double, int, int> const&)"),
            "miniFE::dot<miniFE::Vector<double, int, int> >"
        );
        assert_eq!(bare_name("operator new(unsigned long)"), "operator new");
        assert_eq!(
            bare_name("void* operator new[](unsigned long)"),
            "operator new[]"
        );
        assert_eq!(bare_name("plain"), "plain");
        assert!(is_runtime_function(&bare_name(
            "void std::vector<int, std::allocator<int> >::_M_realloc_insert<int const&>(int const&)"
        )));
        assert!(is_runtime_function("operator new"));
    }

    #[test]
    fn selection_matches_names_and_files_and_keeps_the_largest_when_cutting() {
        let fs = ProgramFunctions {
            funcs: vec![
                f("a_small", "x.c", 0x10, 8),
                f("b_big", "x.c", 0x20, 400),
                f("c_mid", "y.c", 0x30, 100),
                f("d_other", "y.c", 0x40, 50),
            ],
        };
        let (all, total) = fs.select(&[], 10);
        assert_eq!((all.len(), total), (4, 4));
        let (by_file, _) = fs.select(&["y.c".into()], 10);
        assert_eq!(
            by_file.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["c_mid", "d_other"]
        );
        let (by_name, _) = fs.select(&["big".into(), "mid".into()], 10);
        assert_eq!(by_name.len(), 2);
        let (cut, total) = fs.select(&[], 2);
        assert_eq!(total, 4);
        assert_eq!(
            cut.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["b_big", "c_mid"],
            "the largest two, back in address order"
        );
    }

    #[test]
    fn functions_that_release_memory_are_recognised() {
        assert!(releases_memory("free_buffers"));
        assert!(releases_memory("Grid::destroy"));
        assert!(releases_memory("mod::deallocate_fields"));
        assert!(!releases_memory("compute_vcm"));
        assert!(!releases_memory("neighbor_sum"));
    }

    #[test]
    fn only_register_returns_are_captured() {
        assert!(!RetKind::Void.captured());
        assert!(!RetKind::Opaque.captured());
        assert!(RetKind::Float(8).captured());
        assert!(RetKind::Ptr.captured());
        assert!(RetKind::Int {
            size: 4,
            signed: true
        }
        .captured());
    }

    /// Reads a real executable when a C compiler is available: the functions, their return kinds
    /// and the exclusion of `main`.
    #[test]
    fn lists_functions_of_a_compiled_program() {
        let dir = std::env::temp_dir().join(format!("mpidbg-fn-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let src = dir.join("p.c");
        fs::write(
            &src,
            "#include <stdio.h>\n\
             typedef struct { int a, b; } pair;\n\
             double half(double x) { return x * 0.5; }\n\
             int plus1(int x) { return x + 1; }\n\
             unsigned char low(unsigned v) { return (unsigned char)v; }\n\
             int *ident(int *p) { return p; }\n\
             pair mk(int a) { pair p = {a, a}; return p; }\n\
             void show(int x) { printf(\"%d\\n\", x); }\n\
             void outs(const double *in, double *out, int n, double v[3], long *cnt, float f, unsigned *u, char *s)\n\
             { *out = *in * n * f; v[0] = 1; *cnt = n; *u = 1; s[0] = 0; }\n\
             void skipped(pair p, double *after) { *after = p.a; }\n\
             void free_it(double *p) { *p = 0; }\n\
             pair mk2(double *x) { pair p = {1, 2}; *x = 1; return p; }\n\
             int main(void) { double d = 1, w[3]; long c; unsigned u; char s[2]; outs(&d, &d, 1, w, &c, 1.0f, &u, s); skipped(mk(1), &d); free_it(&d); mk2(&d);\n\
               show(plus1((int)half(4.0)) + *ident(&(int){1}) + mk(1).a + low(3)); return 0; }\n",
        )
        .unwrap();
        let exe = dir.join("p");
        let ok = std::process::Command::new("cc")
            .args(["-g", "-O0", "-o"])
            .arg(&exe)
            .arg(&src)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            let _ = fs::remove_dir_all(&dir);
            return; // no C compiler here
        }
        let fns = ProgramFunctions::load(&exe).unwrap();
        let by = |n: &str| fns.funcs.iter().find(|f| f.name == n);
        assert_eq!(by("half").unwrap().ret, RetKind::Float(8));
        assert_eq!(
            by("plus1").unwrap().ret,
            RetKind::Int {
                size: 4,
                signed: true
            }
        );
        assert_eq!(
            by("low").unwrap().ret,
            RetKind::Int {
                size: 1,
                signed: false
            }
        );
        assert_eq!(by("ident").unwrap().ret, RetKind::Ptr);
        assert_eq!(by("mk").unwrap().ret, RetKind::Opaque);
        assert_eq!(by("show").unwrap().ret, RetKind::Void);
        assert!(by("main").is_none(), "main is not traced");
        // Out-parameters: `in` is const, `n` and `f` are by value, `s` is a byte buffer.
        let o = &by("outs").unwrap().out_params;
        assert_eq!(
            o.iter()
                .map(|p| (p.name.as_str(), p.reg))
                .collect::<Vec<_>>(),
            [("out", 1), ("v", 3), ("cnt", 4), ("u", 5)]
        );
        assert_eq!(o[0].pointee, RetKind::Float(8));
        assert_eq!(
            o[2].pointee,
            RetKind::Int {
                size: 8,
                signed: true
            }
        );
        assert!(
            by("skipped").unwrap().out_params.is_empty(),
            "a struct by value hides the registers after it"
        );
        assert!(
            by("free_it").unwrap().out_params.is_empty(),
            "functions that free are skipped"
        );
        assert!(
            by("mk2").unwrap().out_params.is_empty(),
            "a struct in memory shifts the registers"
        );
        assert!(by("half").unwrap().out_params.is_empty());
        assert!(by("half").unwrap().size > 0 && by("half").unwrap().file == "p.c");
        let _ = fs::remove_dir_all(&dir);
    }
}
