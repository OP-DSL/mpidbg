//! Node-shared ELF & DWARF4/DWARF5 symbolizer and `.eh_frame` live stack unwinder
//! (`object` + `gimli` + `addr2line`, zero `libdw`/`libelf`/`libunwind`/`libbfd` C dependencies).

pub mod cache;
pub mod dwarf_types;
pub mod functions;
pub mod globals;
pub mod maps;
pub mod ptrace_aarch64;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod ptrace_linux;

pub use cache::{Aarch64UnwindRegs, CachedElfModule, NodeSymbolCache, X86_64UnwindRegs};
pub use maps::{MemoryRegion, ProcMaps};
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub use ptrace_aarch64::{sample_process_stack, sample_process_stack_opts, sample_ranks_parallel};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use ptrace_linux::{sample_process_stack, sample_process_stack_opts, sample_ranks_parallel};

use anyhow::Result;
use mpidbg_protocol::StackFrameWire;
use std::path::Path;

/// Symbolizes an exact virtual PC (`pc`) in `pid`'s address space using `/proc/<pid>/maps`
/// and the node-shared `NodeSymbolCache` (zero `ptrace` interaction required).
pub fn symbolize_process_pc(pid: u32, pc: u64, cache: &NodeSymbolCache) -> Option<StackFrameWire> {
    if pc < 0x1000 {
        return None;
    }
    let maps = ProcMaps::from_pid(pid).ok()?;
    let (region, mod_path) = maps.module_path_for(pc)?;
    let module = cache.get_or_load(mod_path).ok()?;
    let svma = module.vaddr_to_svma(pc, region);
    module.symbolize_svma(pc, svma, 0).into_iter().next()
}

/// Demangles C++ (`_Z...`), Rust (`_R...`), GFortran (`__mod_MOD_fn`), or Intel Fortran
/// (`mod_mp_fn_`) symbol names.
pub fn demangle_symbol(raw: &str) -> String {
    // Strip symbol version suffixes such as `@@GLIBC_2.2.5` or `@OMPI_5.0`
    let base = raw.split('@').next().unwrap_or(raw);

    if base.starts_with("_R") || base.starts_with("_Z") {
        if let Ok(sym) = rustc_demangle::try_demangle(base) {
            return sym.to_string();
        }
        if let Ok(sym) = cpp_demangle::Symbol::new(base) {
            if let Ok(demangled) = sym.demangle() {
                return demangled;
            }
        }
    }
    // GFortran module procedure convention: `__<module>_MOD_<subroutine>`
    if let Some(rest) = base.strip_prefix("__") {
        if let Some((module_name, proc_name)) = rest.split_once("_MOD_") {
            return format!("{module_name}::{proc_name}");
        }
    }
    // Intel Fortran (`ifx`/`ifort`) module procedure convention: `<module>_mp_<subroutine>_`
    if let Some(stem) = base.strip_suffix('_') {
        if !stem.starts_with('_') {
            if let Some((module_name, proc_name)) = stem.split_once("_mp_") {
                let valid = |s: &str| {
                    !s.is_empty()
                        && s.bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                };
                if valid(module_name) && valid(proc_name) {
                    return format!("{module_name}::{proc_name}");
                }
            }
        }
    }
    base.to_string()
}

/// Validates that an ELF binary can be opened by our pure-Rust `object` reader.
pub fn inspect_elf_architecture(path: &Path) -> Result<String> {
    use object::Object;
    let bytes = std::fs::read(path)?;
    let file = object::File::parse(&*bytes)?;
    Ok(format!("{:?}", file.architecture()))
}

/// Highest DWARF unit version in `path`'s `.debug_info` (`None` without debug info).
/// Used to pick a GDB able to read the target (GDB < 10 cannot parse DWARF 5).
pub fn max_dwarf_version(path: &Path) -> Option<u16> {
    use object::{Object, ObjectSection};
    let data = std::fs::read(path).ok()?;
    let obj = object::File::parse(&*data).ok()?;
    let sec = obj.section_by_name(".debug_info")?;
    let bytes = sec.uncompressed_data().ok()?;
    let endian = if obj.is_little_endian() {
        gimli::RunTimeEndian::Little
    } else {
        gimli::RunTimeEndian::Big
    };
    let info = gimli::DebugInfo::new(&bytes, endian);
    let mut units = info.units();
    let mut max_v: Option<u16> = None;
    while let Ok(Some(hdr)) = units.next() {
        let v = hdr.version();
        max_v = Some(max_v.map_or(v, |m| m.max(v)));
    }
    max_v
}

/// DWARF level a GDB must support to read `path`'s debug info.
///
/// GCC >= 11 also emits DWARF 5, but in a form distro GDB 8.x (e.g. RHEL 8 with Red Hat
/// backports) reads fine. What old GDBs cannot parse are LLVM-style string/address index forms
/// (`DW_FORM_strx*`, `DW_FORM_addrx*`) that clang/HPE CCE/icx emit together with a
/// `.debug_str_offsets` section. So this reports `5` only for DWARF 5 *with* `.debug_str_offsets`,
/// and otherwise caps at `4`.
pub fn dwarf_level_for_gdb(path: &Path) -> Option<u16> {
    use object::Object;
    let v = max_dwarf_version(path)?;
    if v < 5 {
        return Some(v);
    }
    let data = std::fs::read(path).ok()?;
    let obj = object::File::parse(&*data).ok()?;
    if obj.section_by_name(".debug_str_offsets").is_some() {
        Some(5)
    } else {
        Some(4)
    }
}

fn producer_has_fortran_int8_flag(producer: &str) -> Option<&'static str> {
    let tokens: Vec<&str> = producer.split_whitespace().collect();
    for (i, &tok) in tokens.iter().enumerate() {
        match tok {
            "-fdefault-integer-8" => return Some("-fdefault-integer-8"),
            "-finteger-4-integer-8" => return Some("-finteger-4-integer-8"),
            "-i8" => return Some("-i8"),
            "-integer-size:64" => return Some("-integer-size:64"),
            "-default64" => return Some("-default64"),
            "-Minteger8" => return Some("-Minteger8"),
            "-integer-size" => {
                if tokens.get(i + 1) == Some(&"64") {
                    return Some("-integer-size 64");
                }
            }
            "-s" => {
                if let Some(&next) = tokens.get(i + 1) {
                    if next == "integer64" {
                        return Some("-s integer64");
                    }
                    if next == "default64" {
                        return Some("-s default64");
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn is_fortran_mpi_sym(name: &str) -> bool {
    let base = name.split('@').next().unwrap_or(name);
    (base.starts_with("mpi_") || base.starts_with("pmpi_")) && base.ends_with('_')
}

/// Virtual addresses of Fortran MPI functions and their x86_64 PLT stubs, used when a compiler
/// (notably `nvfortran` with `include 'mpif.h'`) strips all `mpif.h` DIEs from `.debug_info`.
fn fortran_mpi_call_targets(obj: &object::File<'_>) -> std::collections::HashSet<u64> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
    let mut targets = std::collections::HashSet::new();
    let mut mpi_got_slots = std::collections::HashSet::new();

    for sym in obj.symbols() {
        if sym.address() != 0 && sym.name().ok().is_some_and(is_fortran_mpi_sym) {
            targets.insert(sym.address());
        }
    }
    // `dynamic_relocations()` yields `SymbolIndex` values indexing `.dynsym`, not `.symtab`.
    let mpi_dyn_sym_indices: std::collections::HashSet<object::SymbolIndex> = obj
        .dynamic_symbols()
        .filter(|sym| sym.name().ok().is_some_and(is_fortran_mpi_sym))
        .map(|sym| sym.index())
        .collect();
    if let Some(dyn_rels) = obj.dynamic_relocations() {
        for (offset, rel) in dyn_rels {
            if let RelocationTarget::Symbol(idx) = rel.target() {
                if mpi_dyn_sym_indices.contains(&idx) {
                    mpi_got_slots.insert(offset);
                }
            }
        }
    }
    if !mpi_got_slots.is_empty() && obj.architecture() == object::Architecture::X86_64 {
        for plt_name in [".plt", ".plt.sec"] {
            let Some(plt) = obj.section_by_name(plt_name) else {
                continue;
            };
            let Ok(bytes) = plt.data() else {
                continue;
            };
            let base = plt.address();
            for off in 0..bytes.len().saturating_sub(5) {
                if bytes[off] == 0xff && bytes[off + 1] == 0x25 {
                    let disp =
                        i32::from_le_bytes(bytes[off + 2..off + 6].try_into().unwrap()) as i64;
                    let insn_va = base + off as u64;
                    let got_va = (insn_va as i64).wrapping_add(6).wrapping_add(disp) as u64;
                    if mpi_got_slots.contains(&got_va) {
                        targets.insert(insn_va);
                        if off >= 4 && bytes[off - 4..off] == [0xf3, 0x0f, 0x1e, 0xfa] {
                            targets.insert(insn_va - 4);
                        }
                    }
                }
            }
        }
    }
    targets
}

fn cu_calls_address(
    obj: &object::File<'_>,
    low_pc: u64,
    high_pc: u64,
    targets: &std::collections::HashSet<u64>,
) -> bool {
    use object::{Object, ObjectSection};
    if targets.is_empty() || high_pc <= low_pc || obj.architecture() != object::Architecture::X86_64
    {
        return false;
    }
    let Some(text) = obj.section_by_name(".text") else {
        return false;
    };
    let text_start = text.address();
    let Ok(data) = text.data() else {
        return false;
    };
    let text_end = text_start.saturating_add(data.len() as u64);
    let start = low_pc.max(text_start);
    let end = high_pc.min(text_end);
    if end <= start + 4 {
        return false;
    }
    let slice_start = (start - text_start) as usize;
    let slice_end = (end - text_start) as usize;
    for off in slice_start..slice_end.saturating_sub(4) {
        if data[off] == 0xe8 {
            let disp = i32::from_le_bytes(data[off + 1..off + 5].try_into().unwrap()) as i64;
            let insn_va = text_start + off as u64;
            let dest = (insn_va as i64).wrapping_add(5).wrapping_add(disp) as u64;
            if targets.contains(&dest) {
                return true;
            }
        }
    }
    false
}

/// Returns `Some(reason)` when `path` is a Fortran MPI ELF executable that appears to have been
/// compiled with an 8-byte default `INTEGER` (e.g. `-fdefault-integer-8`, `-i8`, `-s integer64`),
/// or `None` otherwise (`WI-099`).
pub fn detect_fortran_default_integer8(path: &Path) -> Option<String> {
    use gimli::{AttributeValue, Reader};
    use object::{Object, ObjectSymbol};
    use std::collections::HashMap;

    let data = std::fs::read(path).ok()?;
    let obj = object::File::parse(&*data).ok()?;

    // Only inspect binaries that reference Fortran MPI symbols.
    let has_fortran_mpi = obj
        .dynamic_symbols()
        .chain(obj.symbols())
        .any(|sym| sym.name().ok().is_some_and(is_fortran_mpi_sym));
    if !has_fortran_mpi {
        return None;
    }
    let mpi_call_targets = fortran_mpi_call_targets(&obj);

    let dwarf = crate::dwarf_types::load_dwarf(&obj).ok()?;

    let mut units = dwarf.units();
    while let Ok(Some(header)) = units.next() {
        let Ok(unit) = dwarf.unit(header) else {
            continue;
        };
        let mut entries = unit.entries();
        let Ok(Some(root)) = entries.next_dfs() else {
            continue;
        };
        if root.tag() != gimli::DW_TAG_compile_unit {
            continue;
        }
        let is_fortran = root
            .attr_value(gimli::DW_AT_language)
            .and_then(|v| match v {
                AttributeValue::Language(lang) => Some(lang),
                other => other.udata_value().map(|n| gimli::DwLang(n as u16)),
            })
            .is_some_and(|lang| {
                matches!(
                    lang,
                    gimli::DW_LANG_Fortran77
                        | gimli::DW_LANG_Fortran90
                        | gimli::DW_LANG_Fortran95
                        | gimli::DW_LANG_Fortran03
                        | gimli::DW_LANG_Fortran08
                        | gimli::DW_LANG_Fortran18
                )
            });
        if !is_fortran {
            continue;
        }

        let producer_flag = root
            .attr_value(gimli::DW_AT_producer)
            .and_then(|v| dwarf.attr_string(&unit, v).ok())
            .and_then(|s| s.to_string_lossy().ok().map(|c| c.into_owned()))
            .and_then(|p| producer_has_fortran_int8_flag(&p).map(str::to_string));

        let cu_low_pc = root
            .attr_value(gimli::DW_AT_low_pc)
            .and_then(|v| dwarf.attr_address(&unit, v).ok().flatten());
        let cu_high_pc = cu_low_pc.and_then(|low| match root.attr_value(gimli::DW_AT_high_pc) {
            Some(AttributeValue::Udata(len)) => Some(low.saturating_add(len)),
            Some(v) => dwarf.attr_address(&unit, v).ok().flatten(),
            None => None,
        });

        // Fallback for compilers (such as Cray Fortran) that omit CLI flags from DW_AT_producer:
        // inspect MPI constants and default integer status variable `ierr`/`ierror` in this CU.
        let mut base_signed_sizes: HashMap<gimli::UnitOffset, u64> = HashMap::new();
        let mut type_links: HashMap<gimli::UnitOffset, gimli::UnitOffset> = HashMap::new();
        let mut mpi_const_types: Vec<(String, gimli::UnitOffset)> = Vec::new();
        let mut ierr_types: Vec<(String, gimli::UnitOffset)> = Vec::new();
        let mut has_4byte_signed = false;
        // Whether this compilation unit uses MPI at all (`use mpi`, `use mpi_f08`, `include
        // 'mpif.h'`): a library built with `-fdefault-integer-8` that never calls MPI must not make
        // `--msgq` refuse the program (PR 17 review).
        let mut uses_mpi = false;
        let mut scanned = 0usize;

        while let Ok(Some(entry)) = entries.next_dfs() {
            scanned += 1;
            if scanned > 1 << 18 {
                break;
            }
            let entry_name = || {
                entry
                    .attr_value(gimli::DW_AT_name)
                    .and_then(|v| dwarf.attr_string(&unit, v).ok())
                    .and_then(|s| s.to_string_lossy().ok().map(|c| c.to_ascii_lowercase()))
            };
            match entry.tag() {
                gimli::DW_TAG_imported_module | gimli::DW_TAG_module => {
                    // `use mpi` names the module on the imported unit; follow DW_AT_import.
                    let mut name = entry_name();
                    if name.is_none() {
                        if let Some(AttributeValue::UnitRef(off)) =
                            entry.attr_value(gimli::DW_AT_import)
                        {
                            name = unit
                                .entry(off)
                                .ok()
                                .and_then(|e| e.attr_value(gimli::DW_AT_name))
                                .and_then(|v| dwarf.attr_string(&unit, v).ok())
                                .and_then(|s| {
                                    s.to_string_lossy().ok().map(|c| c.to_ascii_lowercase())
                                });
                        }
                    }
                    if name.is_some_and(|n| n == "mpi" || n == "mpi_f08" || n == "pmpi_f08") {
                        uses_mpi = true;
                    }
                }
                // mpif.h: Open MPI `/mpi_fortran_bottom/`, MPICH `/mpipriv1/`.
                gimli::DW_TAG_common_block
                    if entry_name().is_some_and(|n| n.starts_with("mpi")) =>
                {
                    uses_mpi = true;
                }
                _ => {}
            }
            match entry.tag() {
                gimli::DW_TAG_base_type => {
                    let enc = entry
                        .attr_value(gimli::DW_AT_encoding)
                        .and_then(|v| match v {
                            AttributeValue::Encoding(e) => Some(e),
                            other => other.udata_value().map(|n| gimli::DwAte(n as u8)),
                        });
                    let sz = entry
                        .attr_value(gimli::DW_AT_byte_size)
                        .and_then(|v| v.udata_value());
                    if enc == Some(gimli::DW_ATE_signed) {
                        if let Some(sz) = sz {
                            if sz == 4 {
                                has_4byte_signed = true;
                            }
                            base_signed_sizes.insert(entry.offset(), sz);
                        }
                    }
                }
                gimli::DW_TAG_const_type | gimli::DW_TAG_typedef | gimli::DW_TAG_volatile_type => {
                    if let Some(AttributeValue::UnitRef(target)) =
                        entry.attr_value(gimli::DW_AT_type)
                    {
                        type_links.insert(entry.offset(), target);
                    }
                }
                gimli::DW_TAG_variable => {
                    let name = entry
                        .attr_value(gimli::DW_AT_name)
                        .and_then(|v| dwarf.attr_string(&unit, v).ok())
                        .and_then(|s| s.to_string_lossy().ok().map(|c| c.to_ascii_lowercase()));
                    let ty = entry.attr_value(gimli::DW_AT_type).and_then(|v| match v {
                        AttributeValue::UnitRef(off) => Some(off),
                        _ => None,
                    });
                    if name.as_deref().is_some_and(|n| n.starts_with("mpi_")) {
                        uses_mpi = true;
                    }
                    if let (Some(name), Some(ty)) = (name, ty) {
                        match name.as_str() {
                            "mpi_comm_world"
                            | "mpi_integer"
                            | "mpi_status_size"
                            | "mpi_typeclass_integer" => mpi_const_types.push((name, ty)),
                            "ierr" | "ierror" => ierr_types.push((name, ty)),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        let resolve_signed_size = |mut off: gimli::UnitOffset| -> Option<u64> {
            for _ in 0..6 {
                if let Some(&sz) = base_signed_sizes.get(&off) {
                    return Some(sz);
                }
                if let Some(&next) = type_links.get(&off) {
                    off = next;
                } else {
                    break;
                }
            }
            None
        };

        if !uses_mpi {
            if let (Some(low), Some(high)) = (cu_low_pc, cu_high_pc) {
                if cu_calls_address(&obj, low, high, &mpi_call_targets) {
                    uses_mpi = true;
                }
            }
        }
        if !uses_mpi {
            continue;
        }
        if let Some(flag) = producer_flag {
            return Some(format!("compiler flag `{flag}` in DWARF producer"));
        }
        for (name, ty) in mpi_const_types {
            if resolve_signed_size(ty) == Some(8) {
                return Some(format!("8-byte MPI Fortran constant `{name}` in DWARF"));
            }
        }
        if !has_4byte_signed {
            for (name, ty) in ierr_types {
                if resolve_signed_size(ty) == Some(8) {
                    return Some(format!(
                        "8-byte default INTEGER (`{name}`) in Fortran compilation unit DWARF"
                    ));
                }
            }
        }
    }

    None
}

/// Extracts an MPI world rank from `/proc/<pid>/environ` NUL-delimited bytes,
/// strictly prioritizing inner launcher rank variables (`OMPI_COMM_WORLD_RANK`,
/// `PMIX_RANK`, `PMI_RANK`) over outer `SLURM_PROCID` so `mpirun` inside an
/// interactive `srun`/`salloc` shell never gets shadowed by `SLURM_PROCID=0`.
/// `PALS_RANKID` covers HPE Cray EX PALS launches (`mpiexec`/`aprun` under PBS) where no
/// Slurm variables exist; under Slurm `cray_shasta` it is set alongside `PMI_RANK`.
pub fn extract_mpi_rank_from_environ(env_bytes: &[u8]) -> Option<u32> {
    let mut ompi_rank = None;
    let mut pmix_rank = None;
    let mut pmi_rank = None;
    let mut pals_rank = None;
    let mut slurm_rank = None;

    for kv in env_bytes.split(|&b| b == 0) {
        let Ok(s) = std::str::from_utf8(kv) else {
            continue;
        };
        if let Some(v) = s.strip_prefix("OMPI_COMM_WORLD_RANK=") {
            ompi_rank = v.parse::<u32>().ok();
        } else if let Some(v) = s.strip_prefix("PMIX_RANK=") {
            pmix_rank = v.parse::<u32>().ok();
        } else if let Some(v) = s.strip_prefix("PMI_RANK=") {
            pmi_rank = v.parse::<u32>().ok();
        } else if let Some(v) = s.strip_prefix("PALS_RANKID=") {
            pals_rank = v.parse::<u32>().ok();
        } else if let Some(v) = s.strip_prefix("SLURM_PROCID=") {
            slurm_rank = v.parse::<u32>().ok();
        }
    }

    ompi_rank
        .or(pmix_rank)
        .or(pmi_rank)
        .or(pals_rank)
        .or(slurm_rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangles_gfortran_ifx_cpp_and_versioned_symbols() {
        assert_eq!(
            demangle_symbol("__solver_mod_MOD_halo_step"),
            "solver_mod::halo_step"
        );
        assert_eq!(
            demangle_symbol("f_leak_mod_mp_fortran_alloc_grid_"),
            "f_leak_mod::fortran_alloc_grid"
        );
        assert_eq!(
            demangle_symbol("pthread_cond_wait@@GLIBC_2.3.2"),
            "pthread_cond_wait"
        );
        assert_eq!(demangle_symbol("_Z7computeid"), "compute(int, double)");
    }

    #[test]
    fn prioritizes_ompi_and_pmix_rank_over_outer_slurm_procid() {
        let env_blob = b"SLURM_PROCID=0\0PATH=/usr/bin\0PMIX_RANK=15\0OMPI_COMM_WORLD_RANK=15\0";
        assert_eq!(extract_mpi_rank_from_environ(env_blob), Some(15));
        let pals_only = b"PALS_APID=1.0\0PALS_RANKID=11\0";
        assert_eq!(extract_mpi_rank_from_environ(pals_only), Some(11));
        let cray_slurm = b"SLURM_PROCID=0\0PALS_RANKID=3\0PMI_RANK=3\0SLURM_MPI_TYPE=cray_shasta\0";
        assert_eq!(extract_mpi_rank_from_environ(cray_slurm), Some(3));
        let slurm_only = b"SLURM_JOB_ID=99\0SLURM_PROCID=7\0";
        assert_eq!(extract_mpi_rank_from_environ(slurm_only), Some(7));
    }

    #[test]
    fn wi099_detects_fortran_int8_vs_int4() {
        assert_eq!(
            producer_has_fortran_int8_flag("GNU Fortran2008 12.3.0 -g -O0 -fdefault-integer-8"),
            Some("-fdefault-integer-8")
        );
        assert_eq!(
            producer_has_fortran_int8_flag("Intel Fortran -i8 -O2"),
            Some("-i8")
        );
        assert_eq!(
            producer_has_fortran_int8_flag("Intel Fortran -integer-size 64 -O0"),
            Some("-integer-size 64")
        );
        assert_eq!(
            producer_has_fortran_int8_flag("Intel Fortran -integer-size:64 -O0"),
            Some("-integer-size:64")
        );
        assert_eq!(
            producer_has_fortran_int8_flag("Cray Fortran -s integer64"),
            Some("-s integer64")
        );
        assert_eq!(
            producer_has_fortran_int8_flag("GNU Fortran2008 12.3.0 -g -O0"),
            None
        );

        let fc = ["ftn", "mpifort"].into_iter().find(|c| {
            std::process::Command::new("sh")
                .args(["-c", &format!("command -v {c} >/dev/null 2>&1")])
                .status()
                .is_ok_and(|s| s.success())
        });
        let Some(fc) = fc else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("mpidbg-wi099-i8-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("p.f90");
        std::fs::write(
            &src,
            "program p\n  include 'mpif.h'\n  integer :: ierr\n  call MPI_Init(ierr)\n  call MPI_Finalize(ierr)\nend program\n",
        )
        .unwrap();
        let bin4 = dir.join("p4");
        let ok4 = std::process::Command::new(fc)
            .args(["-g", "-O0", "-o"])
            .arg(&bin4)
            .arg(&src)
            .status()
            .is_ok_and(|s| s.success());
        if ok4 {
            assert_eq!(
                detect_fortran_default_integer8(&bin4),
                None,
                "4-byte default INTEGER binary must not be flagged"
            );
        }
        let bin8 = dir.join("p8");
        let ok8 = ["-fdefault-integer-8", "-s"].into_iter().any(|flag| {
            let mut cmd = std::process::Command::new(fc);
            cmd.args(["-g", "-O0"]);
            if flag == "-s" {
                cmd.args(["-s", "integer64"]);
            } else {
                cmd.arg(flag);
            }
            cmd.arg("-o")
                .arg(&bin8)
                .arg(&src)
                .status()
                .is_ok_and(|s| s.success())
        });
        if ok8 {
            let det = detect_fortran_default_integer8(&bin8);
            assert!(
                det.is_some(),
                "8-byte default INTEGER binary compiled with {fc} must be detected"
            );
        }

        // A library built with 8-byte INTEGER that never calls MPI, linked into a 4-byte MPI
        // program, must not be flagged (PR 17 review: it made `--msgq` refuse a correct program).
        let lib_src = dir.join("lib8.f90");
        std::fs::write(
            &lib_src,
            "subroutine twice(n, m)\n  integer :: n, m\n  m = 2 * n\nend subroutine\n",
        )
        .unwrap();
        let main_src = dir.join("main4.f90");
        std::fs::write(
            &main_src,
            "program q\n  include 'mpif.h'\n  integer(4) :: ierr\n  integer(8) :: a, b\n  \
             call MPI_Init(ierr)\n  a = 3\n  call twice(a, b)\n  call MPI_Finalize(ierr)\nend program\n",
        )
        .unwrap();
        let lib_obj = dir.join("lib8.o");
        let mixed = dir.join("mixed");
        let ok_lib = ["-fdefault-integer-8", "-s"].into_iter().any(|flag| {
            let mut cmd = std::process::Command::new(fc);
            cmd.args(["-g", "-O0", "-c"]);
            if flag == "-s" {
                cmd.args(["-s", "integer64"]);
            } else {
                cmd.arg(flag);
            }
            cmd.arg("-o")
                .arg(&lib_obj)
                .arg(&lib_src)
                .status()
                .is_ok_and(|s| s.success())
        });
        let ok_mixed = ok_lib
            && std::process::Command::new(fc)
                .args(["-g", "-O0", "-o"])
                .arg(&mixed)
                .arg(&main_src)
                .arg(&lib_obj)
                .status()
                .is_ok_and(|s| s.success());
        if ok_mixed {
            assert_eq!(
                detect_fortran_default_integer8(&mixed),
                None,
                "an 8-byte INTEGER library that makes no MPI calls must not be flagged"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
