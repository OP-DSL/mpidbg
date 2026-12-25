//! Minimal DWARF type-layout index and ELF symbol resolution for debugger plugins (`WI-011`).
//!
//! MPI message-queue DLLs (`mqs_*`, Open MPI `libompi_dbg_msgq.so`, MPICH `libtvmpich.so`) ask the
//! host debugger for struct sizes and field offsets of the MPI library's internal types and for
//! the runtime addresses of its globals. This module answers both from the library's own DWARF
//! (`gimli`) and symbol tables (`object`), without GDB in the loop.

use crate::maps::ProcMaps;
use anyhow::{Context as _, Result};
use gimli::{
    AttributeValue, Dwarf, EndianArcSlice, Reader as _, RunTimeEndian, SectionId, UnitOffset,
};
use object::{Object, ObjectSection, ObjectSegment, ObjectSymbol};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) type Slice = EndianArcSlice<RunTimeEndian>;

/// Resolved layout of a struct/union/base type: total size and (flattened) member offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeLayout {
    pub name: String,
    pub size: u64,
    /// Member name -> byte offset; members of anonymous nested structs/unions are flattened.
    pub fields: HashMap<String, u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeKind {
    Aggregate,
    Typedef,
    Base,
    Pointer,
    Qualifier,
    Enum,
    Array,
}

#[derive(Debug, Clone)]
struct Member {
    name: Option<String>,
    offset: u64,
    ty: Option<usize>,
}

#[derive(Debug, Clone)]
struct Node {
    kind: NodeKind,
    name: Option<String>,
    size: Option<u64>,
    ty: Option<usize>,
    declaration: bool,
    members: Vec<Member>,
}

/// Name-indexed DWARF type table of one ELF module.
#[derive(Debug, Default)]
pub struct TypeIndex {
    nodes: HashMap<usize, Node>,
    by_name: HashMap<String, Vec<usize>>,
    pointer_size: u64,
}

pub(crate) fn load_dwarf(obj: &object::File<'_>) -> Result<Dwarf<Slice>> {
    let endian = if obj.is_little_endian() {
        RunTimeEndian::Little
    } else {
        RunTimeEndian::Big
    };
    Dwarf::load(|id: SectionId| -> Result<Slice, gimli::Error> {
        let data: Arc<[u8]> = obj
            .section_by_name(id.name())
            .and_then(|s| s.uncompressed_data().ok())
            .map(|c| Arc::from(c.as_ref()))
            .unwrap_or_else(|| Arc::from(&[][..]));
        Ok(EndianArcSlice::new(data, endian))
    })
    .map_err(|e| anyhow::anyhow!("DWARF load failed: {e}"))
}

/// Decodes `DW_AT_data_member_location`: a constant, or the `DW_OP_plus_uconst <uleb>` expression
/// older producers emit.
fn member_offset(v: &AttributeValue<Slice>) -> Option<u64> {
    if let Some(u) = v.udata_value() {
        return Some(u);
    }
    if let AttributeValue::Exprloc(expr) = v {
        let bytes = expr.0.to_slice().ok()?;
        if bytes.first() == Some(&0x23) {
            let (mut val, mut shift) = (0u64, 0u32);
            for b in &bytes[1..] {
                val |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    return Some(val);
                }
                shift += 7;
            }
        }
    }
    None
}

impl TypeIndex {
    /// Parses every type DIE of `path` (cheap for MPI libraries: their debug info is typically a
    /// handful of debugger-support compilation units).
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let obj =
            object::File::parse(&*raw).with_context(|| format!("parse {}", path.display()))?;
        let dwarf = load_dwarf(&obj)?;
        let mut idx = TypeIndex {
            pointer_size: if obj.is_64() { 8 } else { 4 },
            ..Default::default()
        };
        let mut units = dwarf.units();
        while let Ok(Some(header)) = units.next() {
            let Ok(unit) = dwarf.unit(header) else {
                continue;
            };
            let global = |o: UnitOffset| -> Option<usize> {
                o.to_debug_info_offset(&unit.header).map(|g| g.0)
            };
            let resolve_ref = |v: AttributeValue<Slice>| -> Option<usize> {
                match v {
                    AttributeValue::UnitRef(o) => global(o),
                    AttributeValue::DebugInfoRef(o) => Some(o.0),
                    _ => None,
                }
            };
            let mut entries = unit.entries();
            // Stack of (depth, aggregate global offset) to attach members to their parent.
            let mut parents: Vec<(isize, usize)> = Vec::new();
            while entries.next_entry().unwrap_or(false) {
                let depth = entries.depth();
                let Some(e) = entries.current() else {
                    continue;
                };
                while parents.last().is_some_and(|(d, _)| *d >= depth) {
                    parents.pop();
                }
                let Some(off) = global(e.offset()) else {
                    continue;
                };
                let tag = e.tag();
                let name = e
                    .attr_value(gimli::DW_AT_name)
                    .and_then(|v| dwarf.attr_string(&unit, v).ok())
                    .and_then(|s| s.to_string_lossy().ok().map(|c| c.into_owned()));
                let ty = e.attr_value(gimli::DW_AT_type).and_then(resolve_ref);
                if tag == gimli::DW_TAG_member {
                    if let Some((_, parent)) = parents.last() {
                        let offset = e
                            .attr_value(gimli::DW_AT_data_member_location)
                            .and_then(|v| member_offset(&v))
                            .or_else(|| {
                                e.attr_value(gimli::DW_AT_data_bit_offset)
                                    .and_then(|v| v.udata_value())
                                    .map(|b| b / 8)
                            })
                            .unwrap_or(0);
                        if let Some(p) = idx.nodes.get_mut(parent) {
                            p.members.push(Member { name, offset, ty });
                        }
                    }
                    continue;
                }
                let kind = match tag {
                    gimli::DW_TAG_structure_type
                    | gimli::DW_TAG_union_type
                    | gimli::DW_TAG_class_type => NodeKind::Aggregate,
                    gimli::DW_TAG_typedef => NodeKind::Typedef,
                    gimli::DW_TAG_base_type => NodeKind::Base,
                    gimli::DW_TAG_pointer_type => NodeKind::Pointer,
                    gimli::DW_TAG_const_type
                    | gimli::DW_TAG_volatile_type
                    | gimli::DW_TAG_atomic_type
                    | gimli::DW_TAG_restrict_type => NodeKind::Qualifier,
                    gimli::DW_TAG_enumeration_type => NodeKind::Enum,
                    gimli::DW_TAG_array_type => NodeKind::Array,
                    _ => continue,
                };
                let size = e
                    .attr_value(gimli::DW_AT_byte_size)
                    .and_then(|v| v.udata_value());
                let declaration = matches!(
                    e.attr_value(gimli::DW_AT_declaration),
                    Some(AttributeValue::Flag(true))
                );
                if kind == NodeKind::Aggregate && e.has_children() {
                    parents.push((depth, off));
                }
                if let Some(n) = &name {
                    idx.by_name.entry(n.clone()).or_default().push(off);
                }
                idx.nodes.insert(
                    off,
                    Node {
                        kind,
                        name,
                        size,
                        ty,
                        declaration,
                        members: Vec::new(),
                    },
                );
            }
        }
        Ok(idx)
    }

    /// Follows typedefs/qualifiers and forward declarations to a complete type node.
    fn resolve(&self, mut off: usize) -> Option<usize> {
        for _ in 0..32 {
            let n = self.nodes.get(&off)?;
            match n.kind {
                NodeKind::Typedef | NodeKind::Qualifier => off = n.ty?,
                NodeKind::Aggregate if n.declaration => {
                    let name = n.name.as_ref()?;
                    off = *self.by_name.get(name)?.iter().find(|o| {
                        self.nodes
                            .get(o)
                            .is_some_and(|c| c.kind == NodeKind::Aggregate && !c.declaration)
                    })?;
                }
                _ => return Some(off),
            }
        }
        None
    }

    fn size_of(&self, off: usize) -> Option<u64> {
        let n = self.nodes.get(&self.resolve(off)?)?;
        match n.kind {
            NodeKind::Pointer => Some(n.size.unwrap_or(self.pointer_size)),
            _ => n.size,
        }
    }

    fn collect_fields(&self, off: usize, base: u64, out: &mut HashMap<String, u64>, depth: u32) {
        let Some(n) = self.nodes.get(&off) else {
            return;
        };
        if depth > 8 {
            return;
        }
        for m in &n.members {
            match &m.name {
                Some(name) => {
                    out.entry(name.clone()).or_insert(base + m.offset);
                }
                None => {
                    if let Some(child) = m.ty.and_then(|t| self.resolve(t)) {
                        self.collect_fields(child, base + m.offset, out, depth + 1);
                    }
                }
            }
        }
    }

    /// Looks up a named type (struct tag, typedef or base type) and returns its layout.
    pub fn find(&self, name: &str) -> Option<TypeLayout> {
        let cands = self.by_name.get(name)?;
        // Prefer a definition that resolves to a complete type with a size.
        let target = cands
            .iter()
            .filter_map(|o| self.resolve(*o))
            .find(|o| self.size_of(*o).is_some())?;
        let size = self.size_of(target)?;
        let mut fields = HashMap::new();
        self.collect_fields(target, 0, &mut fields, 0);
        Some(TypeLayout {
            name: name.to_string(),
            size,
            fields,
        })
    }

    pub fn type_count(&self) -> usize {
        self.by_name.len()
    }
}

/// Process-wide cache of type indices keyed by module path.
pub fn cached_type_index(path: &Path) -> Option<Arc<TypeIndex>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<TypeIndex>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(v) = cache.lock().unwrap().get(path) {
        return v.clone();
    }
    let v = TypeIndex::load(path).ok().map(Arc::new);
    cache.lock().unwrap().insert(path.to_path_buf(), v.clone());
    v
}

/// Data/function symbols (`name -> static address`) and `PT_LOAD` segments of one module.
#[derive(Debug, Default)]
pub struct SymbolTable {
    syms: HashMap<String, u64>,
    /// `(p_vaddr, p_offset)` of each `PT_LOAD`.
    loads: Vec<(u64, u64)>,
}

impl SymbolTable {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let obj =
            object::File::parse(&*raw).with_context(|| format!("parse {}", path.display()))?;
        let mut syms = HashMap::new();
        for s in obj.dynamic_symbols().chain(obj.symbols()) {
            if s.is_undefined() || s.address() == 0 {
                continue;
            }
            if let Ok(n) = s.name() {
                // Strip symbol versions (`foo@@VER`).
                let n = n.split('@').next().unwrap_or(n);
                syms.entry(n.to_string()).or_insert(s.address());
            }
        }
        let loads = obj
            .segments()
            .map(|s| (s.address(), s.file_range().0))
            .collect();
        Ok(Self { syms, loads })
    }

    pub fn static_address(&self, name: &str) -> Option<u64> {
        self.syms.get(name).copied()
    }

    /// Load bias of this module in a process: a mapping of `path` at file offset `F` lies at
    /// runtime address `R`, and the `PT_LOAD` containing `F` has static page address `V`.
    pub fn load_bias(&self, maps: &ProcMaps, path: &Path) -> Option<u64> {
        const PAGE: u64 = 0xfff;
        for r in maps.regions() {
            if r.pathname.as_deref() != Some(path) {
                continue;
            }
            for (vaddr, foff) in &self.loads {
                if foff & !PAGE == r.file_offset {
                    return Some(r.start_vaddr.wrapping_sub(vaddr & !PAGE));
                }
            }
        }
        None
    }
}

/// Process-wide cache of symbol tables keyed by module path.
pub fn cached_symbol_table(path: &Path) -> Option<Arc<SymbolTable>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<SymbolTable>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(v) = cache.lock().unwrap().get(path) {
        return v.clone();
    }
    let v = SymbolTable::load(path).ok().map(Arc::new);
    cache.lock().unwrap().insert(path.to_path_buf(), v.clone());
    v
}

/// Distinct file-backed ELF modules mapped into a process, in mapping order.
pub fn mapped_modules(maps: &ProcMaps) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for r in maps.regions() {
        if let Some(p) = &r.pathname {
            let s = p.to_string_lossy();
            if s.starts_with('[') || s.starts_with("/dev/") || s.contains("(deleted)") {
                continue;
            }
            if !out.contains(p) {
                out.push(p.clone());
            }
        }
    }
    out
}

/// Resolves `name` to a runtime address in a process, searching `modules` in order.
pub fn resolve_symbol(maps: &ProcMaps, modules: &[PathBuf], name: &str) -> Option<(u64, PathBuf)> {
    for m in modules {
        let Some(tab) = cached_symbol_table(m) else {
            continue;
        };
        if let Some(a) = tab.static_address(name) {
            let bias = tab.load_bias(maps, m)?;
            return Some((a.wrapping_add(bias), m.clone()));
        }
    }
    None
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn resolves_struct_layouts_typedefs_and_anonymous_members() {
        let dir = std::env::temp_dir().join(format!("mpidbg-dwt-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let src = dir.join("t.c");
        fs::write(
            &src,
            "struct item { struct item *next; long v; };\n\
             typedef struct item item_t;\n\
             typedef struct list { int obj; item_t sentinel; union { int a; double b; }; char name[64]; } list_t;\n\
             struct opaque;\n struct holder { struct opaque *p; };\n\
             list_t global_list; struct holder h; int marker_sym = 7;\n",
        )
        .unwrap();
        let so = dir.join("libt.so");
        let ok = Command::new("cc")
            .args(["-g", "-shared", "-fPIC", "-o"])
            .arg(&so)
            .arg(&src)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            eprintln!("skipping: no C compiler");
            return;
        }
        let idx = TypeIndex::load(&so).unwrap();
        let l = idx.find("list_t").expect("typedef resolves");
        assert_eq!(l.fields["obj"], 0);
        assert_eq!(l.fields["sentinel"], 8);
        assert_eq!(l.fields["a"], 24, "anonymous union flattened");
        assert_eq!(l.fields["b"], 24);
        assert_eq!(l.fields["name"], 32);
        assert_eq!(l.size, 96);
        let i = idx.find("item_t").unwrap();
        assert_eq!((i.size, i.fields["v"]), (16, 8));
        assert_eq!(idx.find("item").unwrap().size, 16);
        assert_eq!(idx.find("int").unwrap().size, 4);
        assert!(
            idx.find("opaque").is_none(),
            "incomplete types are not reported"
        );
        let tab = SymbolTable::load(&so).unwrap();
        assert!(tab.static_address("marker_sym").is_some());
        let _ = fs::remove_dir_all(&dir);
    }
}
