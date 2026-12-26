//! Node-shared ELF, DWARF4/DWARF5 (`addr2line` + `gimli`), `.symtab`/`.dynsym`,
//! and `.eh_frame` CFI unwind table cache.
//!
//! All ranks on a compute node share a single `NodeSymbolCache` so `libmpi.so`,
//! `libc.so`, and the target binary are parsed only once per node.

use crate::demangle_symbol;
use crate::maps::MemoryRegion;
use anyhow::{Context as _, Result};
use gimli::{
    BaseAddresses, CfaRule, Dwarf, EhFrame, EhFrameHdr, Encoding, EndianArcSlice, EvaluationResult,
    Format, ParsedEhFrameHdr, Reader, Register, RegisterRule, RunTimeEndian, SectionId,
    UnwindContext, UnwindSection, UnwindTableRow, Value,
};
use mpidbg_protocol::StackFrameWire;
use object::{Object, ObjectSection, ObjectSegment, ObjectSymbol, SymbolKind};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

type GimliSlice = EndianArcSlice<RunTimeEndian>;
type Addr2LineCtx = addr2line::Context<GimliSlice>;

#[derive(Debug, Clone)]
struct LoadSegmentInfo {
    file_offset: u64,
    file_size: u64,
    p_vaddr: u64,
    mem_size: u64,
}

#[derive(Debug, Clone)]
struct SymEntry {
    start_svma: u64,
    size: u64,
    name: String,
}

/// Maps a runtime `vaddr` inside `region` to a static address using the module's `PT_LOAD`s.
///
/// LLVM `lld` (HPE CCE, clang `-fuse-ld=lld`) packs consecutive segments into the *same file page*
/// while mapping them at *different* virtual pages (e.g. R at `0x200000`, RX `.text` at
/// `0x201000`, both from file offset 0). Matching on file offset alone therefore picks the wrong
/// segment, so a candidate is only accepted when the resulting address lies inside that segment's
/// virtual range. GNU `ld` layouts (one file page per segment) resolve identically either way.
fn segments_vaddr_to_svma(segments: &[LoadSegmentInfo], vaddr: u64, region: &MemoryRegion) -> u64 {
    let offset_in_region = vaddr.saturating_sub(region.start_vaddr);
    let mut first_match: Option<u64> = None;
    for seg in segments {
        let seg_page_off = seg.file_offset & !0xfff;
        let seg_end_off = seg.file_offset.saturating_add(seg.file_size.max(1));
        if region.file_offset >= seg_page_off && region.file_offset < seg_end_off {
            let seg_page_vaddr = seg.p_vaddr & !0xfff;
            let svma = seg_page_vaddr + (region.file_offset - seg_page_off) + offset_in_region;
            let seg_end = seg.p_vaddr + seg.mem_size.max(seg.file_size).max(1);
            if svma >= seg.p_vaddr && svma < seg_end {
                return svma;
            }
            first_match.get_or_insert(svma);
        }
    }
    // No segment contains the address: keep the old file-offset answer (or the raw offset if the
    // PT_LOAD table was empty).
    first_match.unwrap_or(region.file_offset + offset_in_region)
}

pub struct CachedElfModule {
    path: PathBuf,
    endian: RunTimeEndian,
    addr_size: u8,
    segments: Vec<LoadSegmentInfo>,
    symbols: Vec<SymEntry>,
    addr2line: Option<Mutex<Addr2LineCtx>>,
    eh_frame: Option<(
        EhFrame<GimliSlice>,
        Option<ParsedEhFrameHdr<GimliSlice>>,
        BaseAddresses,
    )>,
    is_x86_64: bool,
    is_aarch64: bool,
    /// Raw machine code bytes of `main`/`MAIN__`/`MAIN_` (up to 256 KiB) for return-site
    /// disambiguation (`WI-103`).
    main_code: Option<(u64, Vec<u8>)>,
    /// Shortest unambiguous display label per cleaned DWARF source path when multiple source files
    /// in this ELF share the same basename (`a/util.c` vs `b/util.c`, `WI-103`).
    source_labels: HashMap<String, String>,
}

/// x86_64 register state subset `[rax, rdx, rcx, rbx, rsi, rdi, rbp, rsp, r8..r15, rip]`
/// indexed by DWARF register numbers `0..=16`.
#[derive(Debug, Clone, Copy, Default)]
pub struct X86_64UnwindRegs {
    pub regs: [Option<u64>; 17],
}

impl X86_64UnwindRegs {
    pub const RBP: usize = 6;
    pub const RSP: usize = 7;
    pub const RIP: usize = 16;

    pub fn rip(&self) -> Option<u64> {
        self.regs[Self::RIP]
    }

    pub fn rsp(&self) -> Option<u64> {
        self.regs[Self::RSP]
    }

    pub fn rbp(&self) -> Option<u64> {
        self.regs[Self::RBP]
    }
}

/// AArch64 register state `[x0..=x30, sp]` indexed by DWARF register numbers `0..=31`, plus `pc`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Aarch64UnwindRegs {
    pub regs: [Option<u64>; 32],
    pub pc: Option<u64>,
}

impl Aarch64UnwindRegs {
    pub const X29: usize = 29;
    pub const X30: usize = 30;
    pub const SP: usize = 31;

    pub fn pc(&self) -> Option<u64> {
        self.pc
    }

    pub fn sp(&self) -> Option<u64> {
        self.regs[Self::SP]
    }

    pub fn fp(&self) -> Option<u64> {
        self.regs[Self::X29]
    }

    pub fn lr(&self) -> Option<u64> {
        self.regs[Self::X30]
    }
}

impl CachedElfModule {
    pub fn load(path: &Path) -> Result<Self> {
        let raw_bytes =
            fs::read(path).with_context(|| format!("Failed reading ELF {}", path.display()))?;
        let obj = object::File::parse(&*raw_bytes)
            .with_context(|| format!("Failed parsing ELF {}", path.display()))?;

        let endian = if obj.is_little_endian() {
            RunTimeEndian::Little
        } else {
            RunTimeEndian::Big
        };
        let addr_size: u8 = if obj.is_64() { 8 } else { 4 };

        // 1. Collect PT_LOAD segments for runtime `vaddr -> svma` conversion
        let segments: Vec<LoadSegmentInfo> = obj
            .segments()
            .map(|seg| {
                let (file_offset, file_size) = seg.file_range();
                LoadSegmentInfo {
                    file_offset,
                    file_size,
                    p_vaddr: seg.address(),
                    mem_size: seg.size(),
                }
            })
            .collect();

        // 2. Collect sorted function/untyped code symbols from both `.symtab` and `.dynsym`
        let mut symbols = Vec::new();
        for sym in obj.symbols().chain(obj.dynamic_symbols()) {
            if sym.is_undefined() || sym.address() == 0 {
                continue;
            }
            if !matches!(sym.kind(), SymbolKind::Text | SymbolKind::Unknown) {
                continue;
            }
            if let Ok(name) = sym.name() {
                if !name.is_empty()
                    && !name.starts_with(".annobin")
                    && !name.starts_with(".L")
                    && !is_aarch64_mapping_symbol(name)
                {
                    symbols.push(SymEntry {
                        start_svma: sym.address(),
                        size: sym.size(),
                        name: demangle_symbol(name),
                    });
                }
            }
        }
        symbols.sort_by(|a, b| {
            a.start_svma
                .cmp(&b.start_svma)
                .then_with(|| b.size.cmp(&a.size))
        });
        symbols.dedup_by(|a, b| a.start_svma == b.start_svma && a.name == b.name);

        let is_x86_64 = obj.architecture() == object::Architecture::X86_64;
        let is_aarch64 = obj.architecture() == object::Architecture::Aarch64;
        // Extract raw machine-code bytes of `main` / `MAIN__` / `MAIN_` (capped at 256 KiB) so
        // `resolve_main_return_site(exit_code)` can pinpoint the executed return statement (`WI-103`).
        let main_code = symbols
            .iter()
            .find(|s| s.name == "main" || s.name == "MAIN__" || s.name == "MAIN_")
            .and_then(|sym| {
                let len = (sym.size as usize).clamp(1, 256 * 1024);
                obj.segments().find_map(|seg| {
                    let s_addr = seg.address();
                    let (f_off, f_sz) = seg.file_range();
                    if sym.start_svma >= s_addr && sym.start_svma < s_addr.saturating_add(f_sz) {
                        let rel = (sym.start_svma - s_addr) as usize;
                        let start = (f_off as usize).checked_add(rel)?;
                        let avail = (f_sz as usize).saturating_sub(rel);
                        let end = start.checked_add(len.min(avail))?;
                        raw_bytes
                            .get(start..end)
                            .map(|b| (sym.start_svma, b.to_vec()))
                    } else {
                        None
                    }
                })
            });

        // 3. Load DWARF4/DWARF5 debug info into `addr2line::Context` if present
        let has_debug_info = obj.section_by_name(".debug_info").is_some()
            || obj.section_by_name(".zdebug_info").is_some();
        let mut source_labels = HashMap::new();
        let addr2line = if has_debug_info {
            let dwarf_res = Dwarf::load(|id: SectionId| -> Result<GimliSlice, gimli::Error> {
                let slice: Arc<[u8]> = match obj.section_by_name(id.name()) {
                    Some(sec) => sec
                        .uncompressed_data()
                        .map(|cow| Arc::from(cow.as_ref()))
                        .unwrap_or_else(|_| Arc::from(&[][..])),
                    None => Arc::from(&[][..]),
                };
                Ok(EndianArcSlice::new(slice, endian))
            });
            match dwarf_res {
                Ok(dwarf) => {
                    source_labels = collect_dwarf_source_labels(&dwarf);
                    Addr2LineCtx::from_dwarf(dwarf).ok().map(Mutex::new)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        // 4. Load `.eh_frame` + `.eh_frame_hdr` binary-search table (present even in stripped `.so`s!)
        let eh_frame = if let Some(eh_sec) = obj.section_by_name(".eh_frame") {
            if let Ok(cow) = eh_sec.uncompressed_data() {
                let slice: Arc<[u8]> = if is_aarch64 {
                    let mut buf = cow.into_owned();
                    sanitize_aarch64_eh_frame_pac_ops(&mut buf, endian, addr_size);
                    Arc::from(buf)
                } else {
                    Arc::from(cow.as_ref())
                };
                let mut eh = EhFrame::from(EndianArcSlice::new(slice, endian));
                eh.set_address_size(addr_size);
                let mut bases = BaseAddresses::default().set_eh_frame(eh_sec.address());
                if let Some(hdr) = obj.section_by_name(".eh_frame_hdr") {
                    bases = bases.set_eh_frame_hdr(hdr.address());
                }
                if let Some(txt) = obj.section_by_name(".text") {
                    bases = bases.set_text(txt.address());
                }
                if let Some(got) = obj.section_by_name(".got") {
                    bases = bases.set_got(got.address());
                }
                let parsed_hdr = obj
                    .section_by_name(".eh_frame_hdr")
                    .and_then(|hdr_sec| hdr_sec.uncompressed_data().ok())
                    .and_then(|hcow| {
                        let hslice: Arc<[u8]> = Arc::from(hcow.as_ref());
                        EhFrameHdr::from(EndianArcSlice::new(hslice, endian))
                            .parse(&bases, addr_size)
                            .ok()
                    });
                Some((eh, parsed_hdr, bases))
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            path: path.to_path_buf(),
            endian,
            addr_size,
            segments,
            symbols,
            addr2line,
            eh_frame,
            is_x86_64,
            is_aarch64,
            main_code,
            source_labels,
        })
    }

    /// Returns the shortest unambiguous source label for `path` inside this binary: plain basename
    /// when unique, or minimum trailing directory components (`a/util.c` vs `b/util.c`) when two
    /// source files in this ELF share the same basename (`WI-103`).
    pub fn short_source_name(&self, path: &str) -> String {
        let clean = clean_dwarf_path(path);
        if let Some(lbl) = self.source_labels.get(&clean) {
            return lbl.clone();
        }
        clean.rsplit('/').next().unwrap_or(&clean).to_string()
    }

    pub fn endian(&self) -> RunTimeEndian {
        self.endian
    }

    pub fn address_size(&self) -> u8 {
        self.addr_size
    }

    /// Converts a runtime virtual address `vaddr` inside `/proc/<pid>/maps` `region`
    /// into this ELF module's static virtual memory address (`svma`).
    pub fn vaddr_to_svma(&self, vaddr: u64, region: &MemoryRegion) -> u64 {
        segments_vaddr_to_svma(&self.segments, vaddr, region)
    }

    /// Returns `true` if `svma` lies in any `PT_LOAD` segment's zero-filled `.bss` tail
    /// (`[p_vaddr + file_size, p_vaddr + mem_size)`), which Linux can coalesce with `[heap]`
    /// on non-PIE binaries.
    pub fn is_bss_svma(&self, svma: u64) -> bool {
        self.segments.iter().any(|s| {
            s.mem_size > s.file_size
                && svma >= s.p_vaddr.saturating_add(s.file_size)
                && svma < s.p_vaddr.saturating_add(s.mem_size)
        })
    }

    pub fn lookup_symtab(&self, svma: u64) -> Option<&str> {
        let idx = self.symbols.partition_point(|s| s.start_svma <= svma);
        if idx == 0 {
            return None;
        }
        // Check nearest preceding symbol(s)
        for cand in self.symbols[..idx].iter().rev().take(4) {
            if cand.size > 0 {
                if svma < cand.start_svma + cand.size {
                    return Some(&cand.name);
                }
            } else if cand.name == "_init" {
                if svma - cand.start_svma < 0x20 {
                    return Some(&cand.name);
                }
            } else if svma - cand.start_svma < 0x4000 {
                return Some(&cand.name);
            }
        }
        None
    }

    /// Symbolizes a single `svma` into 1 or more `StackFrameWire`s (expanding DWARF inlined frames
    /// innermost-first when available, falling back to `.symtab`/`.dynsym`).
    pub fn symbolize_svma(
        &self,
        runtime_vaddr: u64,
        svma: u64,
        start_level: u32,
    ) -> Vec<StackFrameWire> {
        let mut out = Vec::new();
        if let Some(ctx_mtx) = &self.addr2line {
            let ctx = ctx_mtx.lock().unwrap();
            if let Ok(mut iter) = ctx.find_frames(svma).skip_all_loads() {
                while let Ok(Some(fr)) = iter.next() {
                    let func = fr
                        .function
                        .as_ref()
                        .and_then(|f| f.raw_name().ok().map(|n| demangle_symbol(&n)))
                        .or_else(|| self.lookup_symtab(svma).map(|s| s.to_string()))
                        .unwrap_or_else(|| format!("0x{runtime_vaddr:x}"));

                    let (file, fullname, line) = if let Some(loc) = fr.location {
                        let full = loc.file.map(|s| s.to_string());
                        let base = loc.file.and_then(|f| {
                            Path::new(f)
                                .file_name()
                                .map(|b| b.to_string_lossy().into_owned())
                        });
                        (base, full, loc.line)
                    } else {
                        (None, None, None)
                    };

                    out.push(StackFrameWire {
                        level: start_level + out.len() as u32,
                        addr: runtime_vaddr,
                        func,
                        file,
                        fullname,
                        line,
                    });
                }
            };
        }

        if out.is_empty() {
            let func = self
                .lookup_symtab(svma)
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    let mod_name = self
                        .path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "??".into());
                    format!("{mod_name}!0x{svma:x}")
                });
            out.push(StackFrameWire {
                level: start_level,
                addr: runtime_vaddr,
                func,
                file: None,
                fullname: None,
                line: None,
            });
        }
        out
    }

    /// Resolves the user source line of the `return` statement executed by `main` (or Fortran
    /// `MAIN__`) from DWARF line info and x86_64 epilogue analysis (`WI-071`, `WI-103`).
    ///
    /// When `main` has several `return` statements (e.g. `return 2;`, `return 5;`, `return 0;`) and
    /// `exit_code` is provided, matches the `return` path that produced `exit_code` across GCC,
    /// Clang, and CCE (`-O0` and `-O2`) rather than blindly picking the highest line number in
    /// `main`'s source file. Returns `None` when the matching returns map to more than one source
    /// line (two `return 1;` statements, two dynamic returns): the machine code cannot say which
    /// one ran, and the same holds for a constant next to a computed return (`return err;`) that
    /// might also have produced `exit_code`. A tail call (`return f(x);` at `-O2`) has no return
    /// site.
    pub fn resolve_main_return_site(&self, exit_code: Option<i32>) -> Option<StackFrameWire> {
        let sym = self
            .symbols
            .iter()
            .find(|s| s.name == "main" || s.name == "MAIN__" || s.name == "MAIN_")?;
        let start = sym.start_svma;
        let end = start.saturating_add(sym.size.max(1));
        let mut best: Option<(u32, StackFrameWire)> = None;
        let mut main_file: Option<String> = None;

        // First determine `main`'s own source file from its prologue / entry instruction.
        for f in self.symbolize_svma(start, start, 0) {
            if f.func == sym.name {
                if let Some(fl) = f.file.clone() {
                    main_file = Some(fl);
                    if let Some(ln) = f.line {
                        best = Some((ln, f));
                    }
                    break;
                }
            }
        }

        // Helper: resolve a PC inside `main` to a `StackFrameWire` in `main`'s own source file.
        // LLVM/Clang/CCE at `-O2` sometimes emit DWARF line 0 (`line: None`) on a hoisted/sunk
        // `mov $imm, %reg` right after the branch's call; step back a few bytes inside `main` to
        // recover the enclosing branch's source line (`WI-103`).
        let main_frame_at = |pc: u64, mf: &Option<String>| -> Option<StackFrameWire> {
            for delta in 0..=12u64 {
                let probe = pc.saturating_sub(delta);
                if probe < start {
                    break;
                }
                if let Some(fr) = self.symbolize_svma(probe, probe, 0).into_iter().find(|f| {
                    f.func == sym.name
                        && f.line.is_some_and(|l| l > 0)
                        && match (mf, &f.file) {
                            (Some(m), Some(ff)) => m == ff,
                            (None, Some(_)) => true,
                            _ => false,
                        }
                }) {
                    return Some(fr);
                }
            }
            None
        };

        // Return-site matching against `exit_code` (`WI-103`).
        if self.is_x86_64 || self.is_aarch64 {
            if let (Some(code), Some((base_svma, bytes))) = (exit_code, self.main_code.as_ref()) {
                let sites = if self.is_aarch64 {
                    find_aarch64_return_sites(*base_svma, bytes)
                } else {
                    find_x86_64_return_sites(*base_svma, bytes)
                };
                // Exact constant return match (`return 2;` for exit code 2).
                let mut exact: Vec<(StackFrameWire, bool)> = Vec::new();
                // POSIX low-byte constant match (`(imm & 0xff) == (code & 0xff)`).
                let mut byte_match: Vec<(StackFrameWire, bool)> = Vec::new();
                // Dynamic (non-constant) return (`return err;`) when code != 0.
                let mut dynamic_match: Vec<(StackFrameWire, bool)> = Vec::new();
                for site in &sites {
                    let Some(mut fr) = main_frame_at(site.pc, &main_file) else {
                        continue;
                    };
                    fr.level = 0;
                    match site.kind {
                        ReturnValueKind::Const(v) if v == code => exact.push((fr, site.shared)),
                        ReturnValueKind::Const(v) if (v & 0xff) == (code & 0xff) => {
                            byte_match.push((fr, site.shared))
                        }
                        ReturnValueKind::Const(_) => {}
                        ReturnValueKind::Dynamic => {
                            if code != 0 {
                                dynamic_match.push((fr, site.shared));
                            }
                        }
                    }
                }
                // Every site that could have produced `exit_code` is a candidate: an exact constant,
                // a constant with the same low byte (the exit status is 8 bits), and a computed value
                // (`return err;`, or `return rank == 1;` that GCC -O2 turns into `sete`). A line is
                // named only when all candidates map to one source line and none of them is reached
                // from several places (`shared`). Several `if (...) return 1;` error branches, or a
                // constant `return 1;` next to a computed return, cannot be told apart from the
                // machine code: naming one of them reported a `return 1;` that never ran (PR 17
                // review). Do not fall back to the highest-line guess either: that would be just as
                // confidently wrong.
                let mut candidates = exact;
                candidates.extend(byte_match);
                candidates.extend(dynamic_match);
                if let Some((first, _)) = candidates.first() {
                    let unique = candidates
                        .iter()
                        .all(|(f, shared)| !shared && f.file == first.file && f.line == first.line);
                    if !unique {
                        return None;
                    }
                    // The byte scan cannot see every return (a value computed before `cmp; jne
                    // <epilogue>` at GCC -O2) and compilers merge return blocks, so cross-check with
                    // the source when it is readable: name a line only when `main` has exactly one
                    // `return` that can yield `code`, and name that statement's own line.
                    let src = first.fullname.as_deref().or(first.file.as_deref());
                    if let (Some(src), Some(line)) = (src, first.line) {
                        if let Some(lines) =
                            source_main_return_candidates(std::path::Path::new(src), line, code)
                        {
                            return match lines.as_slice() {
                                [only] => {
                                    let mut fr = first.clone();
                                    fr.line = Some(*only);
                                    Some(fr)
                                }
                                _ => None,
                            };
                        }
                    }
                    return Some(first.clone());
                }
            }
        }

        // Fallback: scan `main` for the highest line number in `main`'s own file.
        let span = end.saturating_sub(start).min(16 * 1024);
        let step = if span > 512 { 4 } else { 1 };
        let mut pc = end.saturating_sub(1);
        while pc >= start {
            for f in self.symbolize_svma(pc, pc, 0) {
                if f.func == sym.name {
                    let same_file = match (&main_file, &f.file) {
                        (Some(mf), Some(ff)) => mf == ff,
                        (None, Some(_)) => true,
                        _ => false,
                    };
                    if same_file {
                        if main_file.is_none() {
                            main_file = f.file.clone();
                        }
                        if let Some(ln) = f.line {
                            if best.as_ref().is_none_or(|(b, _)| ln > *b) {
                                best = Some((ln, f));
                            }
                        }
                    }
                }
            }
            if pc < start + step {
                break;
            }
            pc -= step;
        }
        best.map(|(_, mut fr)| {
            fr.level = 0;
            fr
        })
    }

    /// Steps one x86_64 stack frame upward using `.eh_frame` CFI rules!
    /// `read_u64` reads an 8-byte word from the target process's virtual address space.
    pub fn step_eh_frame_x86_64<F>(
        &self,
        svma: u64,
        cur: &X86_64UnwindRegs,
        mut read_u64: F,
    ) -> Option<X86_64UnwindRegs>
    where
        F: FnMut(u64) -> Option<u64>,
    {
        let (eh, parsed_hdr, bases) = self.eh_frame.as_ref()?;
        let mut uctx = UnwindContext::new();
        let mut uctx_fb;
        let row = if let Some(table) = parsed_hdr.as_ref().and_then(|h| h.table()) {
            match table.unwind_info_for_address(
                eh,
                bases,
                &mut uctx,
                svma,
                EhFrame::cie_from_offset,
            ) {
                Ok(r) => r,
                Err(_) => {
                    uctx_fb = UnwindContext::new();
                    eh.unwind_info_for_address(bases, &mut uctx_fb, svma, EhFrame::cie_from_offset)
                        .ok()?
                }
            }
        } else {
            eh.unwind_info_for_address(bases, &mut uctx, svma, EhFrame::cie_from_offset)
                .ok()?
        };

        let cfa: u64 = match row.cfa() {
            CfaRule::RegisterAndOffset { register, offset } => {
                let base = cur.regs.get(register.0 as usize).copied().flatten()?;
                (base as i64).wrapping_add(*offset) as u64
            }
            CfaRule::Expression(expr) => {
                if let Some(val) =
                    eval_dwarf_expr_x86_64(eh, *expr, self.addr_size, cur, None, &mut read_u64)
                {
                    val
                } else {
                    return step_frame_pointer_x86_64(cur, &mut read_u64);
                }
            }
        };
        if cfa == 0 {
            return None;
        }

        let next = eval_row_registers_x86_64(eh, row, cfa, self.addr_size, cur, &mut read_u64)?;

        let next_rip = next.rip()?;
        if !is_canonical_user_addr(next_rip) {
            return None;
        }
        // Guard against non-monotonic stack loops when RIP & RSP both fail to advance
        if Some(next_rip) == cur.rip() && next.rsp() == cur.rsp() {
            return None;
        }
        Some(next)
    }

    /// Steps one AArch64 stack frame upward using `.eh_frame` CFI rules.
    /// `read_u64` reads an 8-byte word from the target process's virtual address space.
    pub fn step_eh_frame_aarch64<F>(
        &self,
        svma: u64,
        cur: &Aarch64UnwindRegs,
        pac_insn_mask: u64,
        mut read_u64: F,
    ) -> Option<Aarch64UnwindRegs>
    where
        F: FnMut(u64) -> Option<u64>,
    {
        let (eh, parsed_hdr, bases) = self.eh_frame.as_ref()?;
        let fde = if let Some(table) = parsed_hdr.as_ref().and_then(|h| h.table()) {
            table
                .fde_for_address(eh, bases, svma, EhFrame::cie_from_offset)
                .or_else(|_| eh.fde_for_address(bases, svma, EhFrame::cie_from_offset))
                .ok()?
        } else {
            eh.fde_for_address(bases, svma, EhFrame::cie_from_offset)
                .ok()?
        };
        let ra_reg = fde.cie().return_address_register();
        let mut uctx = UnwindContext::new();
        let row = fde
            .unwind_info_for_address(eh, bases, &mut uctx, svma)
            .ok()?;

        let cfa: u64 = match row.cfa() {
            CfaRule::RegisterAndOffset { register, offset } => {
                let base = cur.regs.get(register.0 as usize).copied().flatten()?;
                (base as i64).wrapping_add(*offset) as u64
            }
            CfaRule::Expression(expr) => {
                if let Some(val) =
                    eval_dwarf_expr_aarch64(eh, *expr, self.addr_size, cur, None, &mut read_u64)
                {
                    val
                } else {
                    return step_frame_pointer_aarch64(cur, pac_insn_mask, &mut read_u64);
                }
            }
        };
        if cfa == 0 {
            return None;
        }

        let mut next =
            eval_row_registers_aarch64(eh, row, ra_reg, cfa, self.addr_size, cur, &mut read_u64)?;

        let next_pc = strip_pac_aarch64(next.pc()?, pac_insn_mask);
        if !is_canonical_user_addr_aarch64(next_pc) || !next_pc.is_multiple_of(4) {
            return None;
        }
        // Guard against non-monotonic stack loops when PC & SP both fail to advance.
        if Some(next_pc) == cur.pc() && next.sp() == cur.sp() {
            return None;
        }
        next.pc = Some(next_pc);
        Some(next)
    }
}

fn is_canonical_user_addr(addr: u64) -> bool {
    (0x1000..=0x0000_7fff_ffff_ffff).contains(&addr)
}

/// Strips ARMv8.3 Pointer Authentication (PAC) tag bits from a user-space instruction address
/// (bit 55 == 0) using the kernel-reported `NT_ARM_PAC_MASK.insn_mask`. No-op when `pac_insn_mask == 0`.
pub(crate) fn strip_pac_aarch64(addr: u64, pac_insn_mask: u64) -> u64 {
    if pac_insn_mask != 0 && (addr & (1u64 << 55)) == 0 {
        addr & !pac_insn_mask
    } else {
        addr
    }
}

/// Linux AArch64 48-bit user virtual address range (`libc`, `ld.so`, and stacks map around `0xffff_xxxx_xxxx`).
pub(crate) fn is_canonical_user_addr_aarch64(addr: u64) -> bool {
    (0x1000..=0x000f_ffff_ffff_ffff).contains(&addr)
}

/// Filters ARM/AArch64 ELF mapping symbols (`$x`, `$d`, `$t`, `$a` and `$x.N`, ...) so they
/// never shadow real function symbols during address lookup.
fn is_aarch64_mapping_symbol(name: &str) -> bool {
    matches!(name, "$x" | "$d" | "$t" | "$a")
        || name.starts_with("$x.")
        || name.starts_with("$d.")
        || name.starts_with("$t.")
        || name.starts_with("$a.")
}

/// Replaces AArch64 PAC CFI opcodes `DW_CFA_AARCH64_negate_ra_state` (`0x2d`) and
/// `DW_CFA_AARCH64_negate_ra_state_with_pc` (`0x2c`) with `DW_CFA_nop` (`0x00`) strictly inside
/// `.eh_frame` CIE/FDE instruction streams so `gimli` 0.34.1 evaluates PAC-hardened AArch64 FDEs
/// without `UnknownCallFrameInstruction(DwCfa(45))`. All byte offsets are preserved verbatim.
pub(crate) fn sanitize_aarch64_eh_frame_pac_ops(
    bytes: &mut [u8],
    endian: RunTimeEndian,
    addr_size: u8,
) {
    #[derive(Clone, Copy)]
    struct CieMeta {
        has_z: bool,
        fde_ptr_enc: u8,
    }

    let read_u32 = |b: &[u8], off: usize| -> Option<u32> {
        let arr: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
        Some(match endian {
            RunTimeEndian::Little => u32::from_le_bytes(arr),
            RunTimeEndian::Big => u32::from_be_bytes(arr),
        })
    };
    let read_u64 = |b: &[u8], off: usize| -> Option<u64> {
        let arr: [u8; 8] = b.get(off..off + 8)?.try_into().ok()?;
        Some(match endian {
            RunTimeEndian::Little => u64::from_le_bytes(arr),
            RunTimeEndian::Big => u64::from_be_bytes(arr),
        })
    };

    let mut cies: HashMap<usize, CieMeta> = HashMap::new();
    let mut off = 0usize;
    while off + 4 <= bytes.len() {
        let record_start = off;
        let Some(len32) = read_u32(bytes, off) else {
            break;
        };
        if len32 == 0 {
            break;
        }
        let (body_start, record_end) = if len32 == u32::MAX {
            let Some(len64) = read_u64(bytes, off + 4) else {
                break;
            };
            let bs = off + 12;
            let Some(re) = (len64 as usize).checked_add(bs) else {
                break;
            };
            (bs, re)
        } else {
            let bs = off + 4;
            let Some(re) = (len32 as usize).checked_add(bs) else {
                break;
            };
            (bs, re)
        };
        if record_end > bytes.len() || body_start + 4 > record_end {
            break;
        }
        let Some(cie_id) = read_u32(bytes, body_start) else {
            break;
        };
        let mut cur = body_start + 4;

        if cie_id == 0 {
            // CIE record.
            let Some(&version) = bytes.get(cur) else {
                break;
            };
            cur += 1;
            let aug_start = cur;
            let Some(nul_rel) = bytes[cur..record_end].iter().position(|&b| b == 0) else {
                off = record_end;
                continue;
            };
            let aug_end = cur + nul_rel;
            cur = aug_end + 1;
            if version >= 4 {
                cur = cur.saturating_add(2); // address_size + segment_selector_size
            }
            let Some(c1) = skip_uleb128(&bytes[..record_end], cur) else {
                off = record_end;
                continue;
            };
            let Some(c2) = skip_uleb128(&bytes[..record_end], c1) else {
                // data_alignment_factor is SLEB128 (same continuation-bit framing as ULEB128).
                off = record_end;
                continue;
            };
            cur = if version == 1 {
                c2.saturating_add(1)
            } else if let Some(c3) = skip_uleb128(&bytes[..record_end], c2) {
                c3
            } else {
                off = record_end;
                continue;
            };

            let mut meta = CieMeta {
                has_z: false,
                fde_ptr_enc: 0x00, // DW_EH_PE_absptr
            };
            if aug_start < aug_end && bytes[aug_start] == b'z' {
                meta.has_z = true;
                if let Some((aug_len, after_len)) = read_uleb128(&bytes[..record_end], cur) {
                    let aug_data_end = after_len.saturating_add(aug_len as usize).min(record_end);
                    let mut p = after_len;
                    for ch_idx in (aug_start + 1)..aug_end {
                        match bytes[ch_idx] {
                            b'L' => p = p.saturating_add(1),
                            b'P' => {
                                let Some(&enc) = bytes.get(p) else {
                                    break;
                                };
                                p = skip_encoded_ptr(&bytes[..aug_data_end], p + 1, enc, addr_size)
                                    .unwrap_or(aug_data_end);
                            }
                            b'R' => {
                                if let Some(&enc) = bytes.get(p) {
                                    meta.fde_ptr_enc = enc;
                                }
                                p = p.saturating_add(1);
                            }
                            b'S' | b'B' | b'G' => {}
                            _ => {}
                        }
                    }
                    cur = aug_data_end;
                } else {
                    off = record_end;
                    continue;
                }
            }
            cies.insert(record_start, meta);
            if cur < record_end {
                sanitize_cfi_instructions(&mut bytes[cur..record_end], addr_size);
            }
        } else {
            // FDE record: `cie_id` is the backward byte offset from `body_start` to its CIE.
            let Some(cie_start) = body_start.checked_sub(cie_id as usize) else {
                off = record_end;
                continue;
            };
            let Some(&meta) = cies.get(&cie_start) else {
                off = record_end;
                continue;
            };
            let Some(after_loc) =
                skip_encoded_ptr(&bytes[..record_end], cur, meta.fde_ptr_enc, addr_size)
            else {
                off = record_end;
                continue;
            };
            let Some(after_range) = skip_encoded_ptr(
                &bytes[..record_end],
                after_loc,
                meta.fde_ptr_enc & 0x0f,
                addr_size,
            ) else {
                off = record_end;
                continue;
            };
            cur = after_range;
            if meta.has_z {
                let Some((aug_len, after_len)) = read_uleb128(&bytes[..record_end], cur) else {
                    off = record_end;
                    continue;
                };
                let Some(next) = after_len.checked_add(aug_len as usize) else {
                    off = record_end;
                    continue;
                };
                cur = next.min(record_end);
            }
            if cur < record_end {
                sanitize_cfi_instructions(&mut bytes[cur..record_end], addr_size);
            }
        }
        off = record_end;
    }
}

fn read_uleb128(bytes: &[u8], mut off: usize) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let &b = bytes.get(off)?;
        off += 1;
        if shift < 64 {
            val |= ((b & 0x7f) as u64) << shift;
        }
        if (b & 0x80) == 0 {
            return Some((val, off));
        }
        shift = shift.saturating_add(7);
        if shift > 70 {
            return None;
        }
    }
}

fn skip_uleb128(bytes: &[u8], off: usize) -> Option<usize> {
    read_uleb128(bytes, off).map(|(_, next)| next)
}

fn skip_encoded_ptr(bytes: &[u8], off: usize, enc: u8, addr_size: u8) -> Option<usize> {
    if enc == 0xff {
        return Some(off);
    }
    let next = match enc & 0x0f {
        0x00 => off.checked_add(addr_size as usize)?,
        0x01 | 0x09 => skip_uleb128(bytes, off)?,
        0x02 | 0x0a => off.checked_add(2)?,
        0x03 | 0x0b => off.checked_add(4)?,
        0x04 | 0x0c => off.checked_add(8)?,
        _ => return None,
    };
    (next <= bytes.len()).then_some(next)
}

fn sanitize_cfi_instructions(insns: &mut [u8], addr_size: u8) {
    let mut i = 0usize;
    while i < insns.len() {
        let op = insns[i];
        let hi = op >> 6;
        i += 1;
        match hi {
            1 | 3 => {
                // DW_CFA_advance_loc (1) / DW_CFA_restore (3): 0 operand bytes.
            }
            2 => {
                // DW_CFA_offset (2): 1 ULEB128 operand.
                let Some(next) = skip_uleb128(insns, i) else {
                    break;
                };
                i = next;
            }
            _ => match op {
                0x00 | 0x0a | 0x0b => {}
                0x2c | 0x2d => {
                    // Replace DW_CFA_AARCH64_negate_ra_state[_with_pc] with DW_CFA_nop.
                    insns[i - 1] = 0x00;
                }
                0x01 => i = i.saturating_add(addr_size as usize),
                0x02 => i = i.saturating_add(1),
                0x03 => i = i.saturating_add(2),
                0x04 => i = i.saturating_add(4),
                0x06 | 0x07 | 0x08 | 0x0d | 0x0e | 0x13 | 0x2e => {
                    let Some(next) = skip_uleb128(insns, i) else {
                        break;
                    };
                    i = next;
                }
                0x05 | 0x09 | 0x0c | 0x11 | 0x12 | 0x14 | 0x15 | 0x2f => {
                    let Some(n1) = skip_uleb128(insns, i) else {
                        break;
                    };
                    let Some(n2) = skip_uleb128(insns, n1) else {
                        break;
                    };
                    i = n2;
                }
                0x0f => {
                    let Some((len, after)) = read_uleb128(insns, i) else {
                        break;
                    };
                    let Some(next) = after.checked_add(len as usize) else {
                        break;
                    };
                    i = next;
                }
                0x10 | 0x16 => {
                    let Some(n1) = skip_uleb128(insns, i) else {
                        break;
                    };
                    let Some((len, after)) = read_uleb128(insns, n1) else {
                        break;
                    };
                    let Some(next) = after.checked_add(len as usize) else {
                        break;
                    };
                    i = next;
                }
                _ => break,
            },
        }
    }
}

fn eval_row_registers_x86_64<F>(
    eh: &EhFrame<GimliSlice>,
    row: &UnwindTableRow<usize>,
    cfa: u64,
    addr_size: u8,
    cur: &X86_64UnwindRegs,
    read_u64: &mut F,
) -> Option<X86_64UnwindRegs>
where
    F: FnMut(u64) -> Option<u64>,
{
    let mut next = X86_64UnwindRegs::default();
    // Default caller RSP on x86_64 is the CFA
    next.regs[X86_64UnwindRegs::RSP] = Some(cfa);

    for reg_idx in 0..=16u16 {
        let idx = reg_idx as usize;
        // gimli >= 0.33 returns `None` for registers without an explicit rule (the old default).
        match row
            .register(Register(reg_idx))
            .unwrap_or(RegisterRule::Undefined)
        {
            RegisterRule::Undefined => {
                if idx == X86_64UnwindRegs::RIP {
                    next.regs[idx] = None;
                } else if matches!(idx, 3 | 6 | 12 | 13 | 14 | 15) {
                    // AMD64 ABI callee-saved registers preserve value if not saved in frame
                    next.regs[idx] = cur.regs[idx];
                }
            }
            RegisterRule::SameValue => {
                next.regs[idx] = cur.regs[idx];
            }
            RegisterRule::Offset(off) => {
                let addr = (cfa as i64).wrapping_add(off) as u64;
                next.regs[idx] = read_u64(addr);
            }
            RegisterRule::ValOffset(off) => {
                next.regs[idx] = Some((cfa as i64).wrapping_add(off) as u64);
            }
            RegisterRule::Register(other) => {
                next.regs[idx] = cur.regs.get(other.0 as usize).copied().flatten();
            }
            RegisterRule::Expression(expr) => {
                let addr = eval_dwarf_expr_x86_64(eh, expr, addr_size, cur, Some(cfa), read_u64)?;
                next.regs[idx] = read_u64(addr);
            }
            RegisterRule::ValExpression(expr) => {
                next.regs[idx] =
                    eval_dwarf_expr_x86_64(eh, expr, addr_size, cur, Some(cfa), read_u64);
            }
            _ => {}
        }
    }
    Some(next)
}

/// Evaluates DWARF `.eh_frame` expressions (used by x86_64 `.plt` trampolines and `__restore_rt` signal frames).
fn eval_dwarf_expr_x86_64<F>(
    eh: &EhFrame<GimliSlice>,
    expr: gimli::UnwindExpression<usize>,
    addr_size: u8,
    cur: &X86_64UnwindRegs,
    initial_cfa: Option<u64>,
    read_u64: &mut F,
) -> Option<u64>
where
    F: FnMut(u64) -> Option<u64>,
{
    let dwarf_expr = expr.get(eh).ok()?;
    let encoding = Encoding {
        address_size: addr_size,
        format: Format::Dwarf32,
        version: 4,
    };
    let mut eval = dwarf_expr.evaluation(encoding);
    if let Some(cfa) = initial_cfa {
        eval.set_initial_value(cfa);
    }
    let mut state = eval.evaluate().ok()?;
    loop {
        match state {
            EvaluationResult::Complete => {
                let pieces = eval.result();
                let piece = pieces.first()?;
                return match piece.location {
                    gimli::Location::Address { address } => Some(address),
                    gimli::Location::Value { value } => value.to_u64(u64::MAX).ok(),
                    _ => None,
                };
            }
            EvaluationResult::RequiresRegister { register, .. } => {
                let v = cur.regs.get(register.0 as usize).copied().flatten()?;
                state = eval.resume_with_register(Value::Generic(v)).ok()?;
            }
            EvaluationResult::RequiresMemory { address, .. } => {
                let v = read_u64(address)?;
                state = eval.resume_with_memory(Value::Generic(v)).ok()?;
            }
            EvaluationResult::RequiresFrameBase => {
                state = eval.resume_with_frame_base(initial_cfa?).ok()?;
            }
            _ => return None,
        }
    }
}

/// Frame-pointer (`RBP`) fallback for JIT / vDSO frames.
pub fn step_frame_pointer_x86_64<F>(
    cur: &X86_64UnwindRegs,
    mut read_u64: F,
) -> Option<X86_64UnwindRegs>
where
    F: FnMut(u64) -> Option<u64>,
{
    let rbp = cur.rbp()?;
    if rbp == 0 || (rbp & 0x7) != 0 {
        return None;
    }
    if let Some(rsp) = cur.rsp() {
        // Sanity check: RBP should lie at or above RSP within reasonable thread stack distance (16 MB)
        if rbp < rsp || rbp.saturating_sub(rsp) > (16 << 20) {
            return None;
        }
    }
    let saved_rbp = read_u64(rbp)?;
    let ret_rip = read_u64(rbp.wrapping_add(8))?;
    if !is_canonical_user_addr(ret_rip) {
        return None;
    }
    let mut next = *cur;
    next.regs[X86_64UnwindRegs::RBP] = Some(saved_rbp);
    next.regs[X86_64UnwindRegs::RSP] = Some(rbp.wrapping_add(16));
    next.regs[X86_64UnwindRegs::RIP] = Some(ret_rip);
    Some(next)
}

fn eval_row_registers_aarch64<F>(
    eh: &EhFrame<GimliSlice>,
    row: &UnwindTableRow<usize>,
    ra_reg: Register,
    cfa: u64,
    addr_size: u8,
    cur: &Aarch64UnwindRegs,
    read_u64: &mut F,
) -> Option<Aarch64UnwindRegs>
where
    F: FnMut(u64) -> Option<u64>,
{
    let mut next = Aarch64UnwindRegs::default();
    // Default caller SP on AArch64 is the CFA.
    next.regs[Aarch64UnwindRegs::SP] = Some(cfa);

    for reg_idx in 0..=31u16 {
        let idx = reg_idx as usize;
        if idx == Aarch64UnwindRegs::SP {
            if let Some(rule) = row.register(Register(reg_idx)) {
                match rule {
                    RegisterRule::Undefined => next.regs[idx] = None,
                    RegisterRule::SameValue => next.regs[idx] = cur.regs[idx],
                    RegisterRule::Offset(off) => {
                        let addr = (cfa as i64).wrapping_add(off) as u64;
                        next.regs[idx] = read_u64(addr);
                    }
                    RegisterRule::ValOffset(off) => {
                        next.regs[idx] = Some((cfa as i64).wrapping_add(off) as u64);
                    }
                    RegisterRule::Register(other) => {
                        next.regs[idx] = cur.regs.get(other.0 as usize).copied().flatten();
                    }
                    RegisterRule::Expression(expr) => {
                        let addr =
                            eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64)?;
                        next.regs[idx] = read_u64(addr);
                    }
                    RegisterRule::ValExpression(expr) => {
                        next.regs[idx] =
                            eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64);
                    }
                    _ => {}
                }
            }
            continue;
        }

        match row.register(Register(reg_idx)) {
            None => {
                // AAPCS64 callee-saved GPRs `x19..=x29` preserve value when no explicit rule exists.
                if (19..=29).contains(&idx) {
                    next.regs[idx] = cur.regs[idx];
                }
            }
            Some(RegisterRule::Undefined) => {
                next.regs[idx] = None;
            }
            Some(RegisterRule::SameValue) => {
                next.regs[idx] = cur.regs[idx];
            }
            Some(RegisterRule::Offset(off)) => {
                let addr = (cfa as i64).wrapping_add(off) as u64;
                next.regs[idx] = read_u64(addr);
            }
            Some(RegisterRule::ValOffset(off)) => {
                next.regs[idx] = Some((cfa as i64).wrapping_add(off) as u64);
            }
            Some(RegisterRule::Register(other)) => {
                next.regs[idx] = cur.regs.get(other.0 as usize).copied().flatten();
            }
            Some(RegisterRule::Expression(expr)) => {
                let addr = eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64)?;
                next.regs[idx] = read_u64(addr);
            }
            Some(RegisterRule::ValExpression(expr)) => {
                next.regs[idx] =
                    eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64);
            }
            _ => {}
        }
    }

    // Recover caller PC from the FDE's `return_address_register` (typically `x30` / LR).
    let next_pc = match row.register(ra_reg) {
        Some(RegisterRule::Undefined) => None,
        None | Some(RegisterRule::SameValue) => {
            let lr = cur.regs.get(ra_reg.0 as usize).copied().flatten();
            // Clear the consumed return-address register so a stale LR cannot loop in a caller frame.
            if let Some(slot) = next.regs.get_mut(ra_reg.0 as usize) {
                *slot = None;
            }
            lr
        }
        Some(RegisterRule::Offset(off)) => {
            let addr = (cfa as i64).wrapping_add(off) as u64;
            read_u64(addr)
        }
        Some(RegisterRule::ValOffset(off)) => Some((cfa as i64).wrapping_add(off) as u64),
        Some(RegisterRule::Register(other)) => cur.regs.get(other.0 as usize).copied().flatten(),
        Some(RegisterRule::Expression(expr)) => {
            let addr = eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64)?;
            read_u64(addr)
        }
        Some(RegisterRule::ValExpression(expr)) => {
            eval_dwarf_expr_aarch64(eh, expr, addr_size, cur, Some(cfa), read_u64)
        }
        _ => None,
    };
    next.pc = next_pc;
    Some(next)
}

/// Evaluates DWARF `.eh_frame` expressions for AArch64.
fn eval_dwarf_expr_aarch64<F>(
    eh: &EhFrame<GimliSlice>,
    expr: gimli::UnwindExpression<usize>,
    addr_size: u8,
    cur: &Aarch64UnwindRegs,
    initial_cfa: Option<u64>,
    read_u64: &mut F,
) -> Option<u64>
where
    F: FnMut(u64) -> Option<u64>,
{
    let dwarf_expr = expr.get(eh).ok()?;
    let encoding = Encoding {
        address_size: addr_size,
        format: Format::Dwarf32,
        version: 4,
    };
    let mut eval = dwarf_expr.evaluation(encoding);
    if let Some(cfa) = initial_cfa {
        eval.set_initial_value(cfa);
    }
    let mut state = eval.evaluate().ok()?;
    loop {
        match state {
            EvaluationResult::Complete => {
                let pieces = eval.result();
                let piece = pieces.first()?;
                return match piece.location {
                    gimli::Location::Address { address } => Some(address),
                    gimli::Location::Value { value } => value.to_u64(u64::MAX).ok(),
                    _ => None,
                };
            }
            EvaluationResult::RequiresRegister { register, .. } => {
                let v = cur.regs.get(register.0 as usize).copied().flatten()?;
                state = eval.resume_with_register(Value::Generic(v)).ok()?;
            }
            EvaluationResult::RequiresMemory { address, .. } => {
                let v = read_u64(address)?;
                state = eval.resume_with_memory(Value::Generic(v)).ok()?;
            }
            EvaluationResult::RequiresFrameBase => {
                state = eval.resume_with_frame_base(initial_cfa?).ok()?;
            }
            _ => return None,
        }
    }
}

/// Frame-pointer (`x29`/`x30`) fallback for JIT / vDSO / frameless-CFI frames on AArch64.
pub fn step_frame_pointer_aarch64<F>(
    cur: &Aarch64UnwindRegs,
    pac_insn_mask: u64,
    mut read_u64: F,
) -> Option<Aarch64UnwindRegs>
where
    F: FnMut(u64) -> Option<u64>,
{
    let fp = cur.fp()?;
    if fp == 0 || !fp.is_multiple_of(8) {
        return None;
    }
    if let Some(sp) = cur.sp() {
        // Sanity check: FP should lie at or above SP within reasonable thread stack distance (16 MiB).
        if fp < sp || fp.saturating_sub(sp) > (16 << 20) {
            return None;
        }
    }
    let saved_fp = read_u64(fp)?;
    let ret_pc = strip_pac_aarch64(read_u64(fp.wrapping_add(8))?, pac_insn_mask);
    if !is_canonical_user_addr_aarch64(ret_pc) || !ret_pc.is_multiple_of(4) {
        return None;
    }
    if saved_fp != 0 && saved_fp <= fp {
        return None;
    }
    let mut next = *cur;
    next.regs[Aarch64UnwindRegs::X29] = Some(saved_fp);
    next.regs[Aarch64UnwindRegs::SP] = Some(fp.wrapping_add(16));
    next.regs[Aarch64UnwindRegs::X30] = None;
    next.pc = Some(ret_pc);
    Some(next)
}

/// Thread-safe per-compute-node ELF/DWARF4/DWARF5/CFI cache shared across all local ranks.
#[derive(Default, Clone)]
pub struct NodeSymbolCache {
    modules: Arc<RwLock<HashMap<PathBuf, Arc<CachedElfModule>>>>,
    /// One lock per canonical path, so that many ranks resolving the same library at once parse it
    /// once instead of once each (128 ranks per node all hit libmpi at start-up).
    loading: Arc<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>>,
}

impl NodeSymbolCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cached_module_count(&self) -> usize {
        self.modules.read().unwrap().len()
    }

    pub fn get_or_load(&self, path: &Path) -> Result<Arc<CachedElfModule>> {
        // Fast path: `/proc/<pid>/maps` kernel dentry paths are already canonical; avoid NFS `realpath`!
        if let Some(existing) = self.modules.read().unwrap().get(path) {
            return Ok(Arc::clone(existing));
        }
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let cached = self.modules.read().unwrap().get(&canonical).cloned();
        if let Some(existing) = cached {
            // The read guard is released before taking the write lock (holding both deadlocked).
            self.modules
                .write()
                .unwrap()
                .insert(path.to_path_buf(), Arc::clone(&existing));
            return Ok(existing);
        }
        let gate = Arc::clone(
            self.loading
                .lock()
                .unwrap()
                .entry(canonical.clone())
                .or_default(),
        );
        let _loading = gate.lock().unwrap();
        let cached = self.modules.read().unwrap().get(&canonical).cloned();
        if let Some(existing) = cached {
            self.modules
                .write()
                .unwrap()
                .insert(path.to_path_buf(), Arc::clone(&existing));
            return Ok(existing);
        }
        let parsed = Arc::new(CachedElfModule::load(&canonical)?);
        let mut guard = self.modules.write().unwrap();
        guard.insert(canonical, Arc::clone(&parsed));
        guard.insert(path.to_path_buf(), Arc::clone(&parsed));
        Ok(parsed)
    }
}

fn clean_dwarf_path(raw: &str) -> String {
    let abs = raw.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for comp in raw.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                    } else if !abs {
                        parts.push("..");
                    }
                } else if !abs {
                    parts.push("..");
                }
            }
            c => parts.push(c),
        }
    }
    if abs {
        format!("/{}", parts.join("/"))
    } else if parts.is_empty() {
        raw.to_string()
    } else {
        parts.join("/")
    }
}

fn trailing_components(path: &str, n: usize) -> String {
    let comps: Vec<&str> = path.split('/').filter(|c| !c.is_empty()).collect();
    if comps.len() <= n {
        comps.join("/")
    } else {
        comps[comps.len() - n..].join("/")
    }
}

/// Scans DWARF compilation-unit line-program file headers (fast header-only walk, capped at 4096
/// files) to build shortest unambiguous display labels whenever two source files in the binary
/// share the same basename (`a/util.c` vs `b/util.c`, `WI-103`).
fn collect_dwarf_source_labels(dwarf: &Dwarf<GimliSlice>) -> HashMap<String, String> {
    let mut by_base: HashMap<String, std::collections::BTreeSet<String>> = HashMap::new();
    let mut total_files = 0usize;
    let mut units = dwarf.units();
    while let Ok(Some(header)) = units.next() {
        if total_files >= 4096 {
            break;
        }
        let Ok(unit) = dwarf.unit(header) else {
            continue;
        };
        let comp_dir = unit
            .comp_dir
            .as_ref()
            .and_then(|s| s.to_string_lossy().ok())
            .map(|c| c.into_owned());
        let Some(ref lp) = unit.line_program else {
            continue;
        };
        let lh = lp.header();
        for fentry in lh.file_names() {
            if total_files >= 4096 {
                break;
            }
            let Ok(name_slice) = dwarf.attr_string(&unit, fentry.path_name()) else {
                continue;
            };
            let Ok(name) = name_slice.to_string_lossy() else {
                continue;
            };
            let dir = fentry
                .directory(lh)
                .and_then(|d| dwarf.attr_string(&unit, d).ok())
                .and_then(|s| s.to_string_lossy().ok().map(|c| c.into_owned()));
            let full = if name.starts_with('/') {
                name.into_owned()
            } else {
                let mut combined = String::new();
                if let Some(d) = dir {
                    if d.starts_with('/') {
                        combined = d;
                    } else if let Some(ref cd) = comp_dir {
                        combined = format!("{cd}/{d}");
                    } else {
                        combined = d;
                    }
                } else if let Some(ref cd) = comp_dir {
                    combined = cd.clone();
                }
                if combined.is_empty() {
                    name.into_owned()
                } else {
                    format!("{combined}/{name}")
                }
            };
            let clean = clean_dwarf_path(&full);
            let base = clean.rsplit('/').next().unwrap_or(&clean).to_string();
            if by_base.entry(base).or_default().insert(clean) {
                total_files += 1;
            }
        }
    }

    let mut labels = HashMap::new();
    for (_base, group) in by_base {
        if group.len() <= 1 {
            continue;
        }
        let max_depth = group
            .iter()
            .map(|p| p.split('/').filter(|c| !c.is_empty()).count())
            .max()
            .unwrap_or(1);
        let mut chosen_k = max_depth;
        for k in 2..=max_depth {
            let mut seen = std::collections::HashSet::new();
            if group.iter().all(|p| seen.insert(trailing_components(p, k))) {
                chosen_k = k;
                break;
            }
        }
        for p in group {
            let lbl = trailing_components(&p, chosen_k);
            labels.insert(p, lbl);
        }
    }
    labels
}

/// Lines of the `return` statements of the C/C++ `main` around `near_line` in `path` that could have
/// produced exit status `code`: a literal with the same low byte (`return 1;`, `return EXIT_FAILURE;`,
/// `return -1;` for 255) or any computed expression (when `code != 0`). `None` when the file cannot be
/// read or no `main` encloses `near_line` (Fortran, a stale or missing source). A lexical scan: block
/// comments and braces inside string literals are not understood.
fn source_main_return_candidates(path: &Path, near_line: u32, code: i32) -> Option<Vec<u32>> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 8 * 1024 * 1024 {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    let lines: Vec<&str> = text.lines().map(strip_line_comment).collect();
    let idx = (near_line as usize).checked_sub(1)?;
    if idx >= lines.len() {
        return None;
    }
    let start = (0..=idx)
        .rev()
        .find(|&i| mentions_main_definition(lines[i]))?;
    let mut depth = 0i64;
    let mut opened = false;
    let mut end = None;
    for (i, l) in lines.iter().enumerate().skip(start) {
        for ch in l.chars() {
            match ch {
                '{' => {
                    depth += 1;
                    opened = true;
                }
                '}' => depth -= 1,
                _ => {}
            }
        }
        if opened && depth <= 0 {
            end = Some(i);
            break;
        }
    }
    let end = end?;
    if idx > end {
        return None;
    }
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate().take(end + 1).skip(start) {
        let mut rest: &str = l;
        while let Some(pos) = find_keyword(rest, "return") {
            let after = &rest[pos + "return".len()..];
            let expr_end = after.find(';').unwrap_or(after.len());
            let expr = after[..expr_end].trim();
            let candidate = match parse_c_int_literal(expr) {
                Some(v) => (v & 0xff) == (i64::from(code) & 0xff),
                None => !expr.is_empty() && code != 0,
            };
            if candidate && out.last() != Some(&((i + 1) as u32)) {
                out.push((i + 1) as u32);
            }
            rest = &after[expr_end..];
        }
    }
    Some(out)
}

fn strip_line_comment(l: &str) -> &str {
    l.find("//").map_or(l, |p| &l[..p])
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Byte offset of `word` in `s` as a whole identifier.
fn find_keyword(s: &str, word: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut from = 0;
    while let Some(p) = s[from..].find(word) {
        let at = from + p;
        let before_ok = at == 0 || !is_ident_byte(b[at - 1]);
        let after = at + word.len();
        let after_ok = after >= b.len() || !is_ident_byte(b[after]);
        if before_ok && after_ok {
            return Some(at);
        }
        from = at + word.len();
    }
    None
}

/// `main(` as an identifier on this line, as in `int main(int argc, char **argv) {`.
fn mentions_main_definition(l: &str) -> bool {
    let mut from = 0;
    while let Some(p) = l[from..].find("main") {
        let at = from + p;
        let b = l.as_bytes();
        let before_ok = at == 0 || !is_ident_byte(b[at - 1]);
        let rest = l[at + 4..].trim_start();
        if before_ok && rest.starts_with('(') && !l.trim_end().ends_with(';') {
            return true;
        }
        from = at + 4;
    }
    false
}

/// An integer literal return value (`1`, `-1`, `0x10`, `(2)`, `3u`, `EXIT_FAILURE`), else `None`.
fn parse_c_int_literal(expr: &str) -> Option<i64> {
    let mut e = expr.trim();
    while e.starts_with('(') && e.ends_with(')') {
        e = e[1..e.len() - 1].trim();
    }
    match e {
        "EXIT_FAILURE" => return Some(1),
        "EXIT_SUCCESS" => return Some(0),
        _ => {}
    }
    let (neg, body) = match e.strip_prefix('-') {
        Some(rest) => (true, rest.trim_start()),
        None => (false, e.strip_prefix('+').unwrap_or(e).trim_start()),
    };
    let body = body.trim_end_matches(['u', 'U', 'l', 'L']);
    let v = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()?
    } else if !body.is_empty() && body.bytes().all(|c| c.is_ascii_digit()) {
        body.parse::<i64>().ok()?
    } else {
        return None;
    };
    Some(if neg { -v } else { v })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReturnValueKind {
    Const(i32),
    Dynamic,
}

#[derive(Debug, Clone, Copy)]
struct ReturnSite {
    pc: u64,
    kind: ReturnValueKind,
    /// The instruction producing the return value has more than one control-flow predecessor, so
    /// several source `return` statements may share it (GCC `-O2` merges two `return 1;` into one
    /// `mov $1` block that DWARF attributes to just one of the lines).
    shared: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum X86RetSlot {
    Eax,
    RbpDisp(i32),
    RspDisp(i32),
    Reg32(u8),
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let sl: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
    Some(i32::from_le_bytes(sl))
}

/// If the bytes immediately preceding `ep` are an x86_64 `-fstack-protector*` canary check
/// (GCC: `mov slot(%rbp|%rsp), %r64; (sub|xor|cmp) %fs:0x28, %r64; (je +5; call | jne)`;
/// Clang: `mov %fs:0x28, %rax; [mov slot, %rcx;] cmp ...; jne`),
/// returns the offset at the start of that canary check so epilogue walking lands on the real
/// return landing pad (`WI-103`).
fn strip_x86_64_stack_canary_check(code: &[u8], ep: usize) -> Option<usize> {
    // 1. Strip the branch (and optional inline `call __stack_chk_fail`) after the canary compare.
    let after_cmp =
        if ep >= 7 && code[ep - 7] == 0x74 && code[ep - 6] == 0x05 && code[ep - 5] == 0xe8 {
            ep - 7
        } else if ep >= 6 && code[ep - 6] == 0x0f && code[ep - 5] == 0x85 {
            ep - 6
        } else if ep >= 2 && code[ep - 2] == 0x75 {
            ep - 2
        } else {
            return None;
        };

    // 2. Locate the 9-byte `%fs:0x28` instruction (`64 (48|4c) (2b|33|3b|8b) modrm 25 28 00 00 00`)
    //    within the preceding 24 bytes (exact at `after_cmp - 9` for GCC, or followed by
    //    `[mov slot, %rcx;] cmp ...` for Clang).
    let win_start = after_cmp.saturating_sub(24);
    let mut fs_pos = None;
    let mut is_fs_load = false;
    for p in (win_start..=after_cmp.saturating_sub(9)).rev() {
        let c = &code[p..p + 9];
        if c[0] == 0x64
            && (c[1] == 0x48 || c[1] == 0x4c)
            && matches!(c[2], 0x2b | 0x33 | 0x3b | 0x8b)
            && c[4..9] == [0x25, 0x28, 0x00, 0x00, 0x00]
        {
            fs_pos = Some(p);
            is_fs_load = c[2] == 0x8b;
            break;
        }
    }
    let cmp_start = fs_pos?;
    if is_fs_load {
        // Clang: `mov %fs:0x28, %rax` is already the first instruction of the canary check.
        return Some(cmp_start);
    }

    // 3. GCC: optionally strip the preceding `mov slot(%rbp|%rsp), %r64` canary load.
    if cmp_start >= 4
        && (code[cmp_start - 4] == 0x48 || code[cmp_start - 4] == 0x4c)
        && code[cmp_start - 3] == 0x8b
        && (code[cmp_start - 2] & 0xc7) == 0x45
    {
        return Some(cmp_start - 4);
    }
    if cmp_start >= 7
        && (code[cmp_start - 7] == 0x48 || code[cmp_start - 7] == 0x4c)
        && code[cmp_start - 6] == 0x8b
        && (code[cmp_start - 5] & 0xc7) == 0x85
    {
        return Some(cmp_start - 7);
    }
    if cmp_start >= 5
        && (code[cmp_start - 5] == 0x48 || code[cmp_start - 5] == 0x4c)
        && code[cmp_start - 4] == 0x8b
        && (code[cmp_start - 3] & 0xc7) == 0x44
        && code[cmp_start - 2] == 0x24
    {
        return Some(cmp_start - 5);
    }
    if cmp_start >= 8
        && (code[cmp_start - 8] == 0x48 || code[cmp_start - 8] == 0x4c)
        && code[cmp_start - 7] == 0x8b
        && (code[cmp_start - 6] & 0xc7) == 0x84
        && code[cmp_start - 5] == 0x24
    {
        return Some(cmp_start - 8);
    }
    if cmp_start >= 4
        && (code[cmp_start - 4] == 0x48 || code[cmp_start - 4] == 0x4c)
        && code[cmp_start - 3] == 0x8b
        && (code[cmp_start - 2] & 0xc7) == 0x04
        && code[cmp_start - 1] == 0x24
    {
        return Some(cmp_start - 4);
    }
    Some(cmp_start)
}

/// Scans an x86_64 `main` function's bytes for epilogue landing pads and the return-value
/// producers feeding them (via fall-through or `jmp rel8`/`jmp rel32`), handling GCC, Clang, and
/// CCE codegen at `-O0` and `-O2` (with or without `-fstack-protector-strong`, `WI-103`).
fn find_x86_64_return_sites(base_svma: u64, code: &[u8]) -> Vec<ReturnSite> {
    struct Epilogue {
        start: usize,
        ret: usize,
        slot: X86RetSlot,
        /// Where the epilogue loads the return value into `%eax` from another slot (`mov
        /// -4(%rbp),%eax`), and that slot. A jump landing at or before it still has its value there,
        /// even after the walk unwrapped a spill above the load and `slot` went back to `Eax`.
        load: Option<(usize, X86RetSlot)>,
    }

    let mut epilogues: Vec<Epilogue> = Vec::new();
    for ret_off in 0..code.len() {
        if code[ret_off] != 0xc3 {
            continue;
        }
        // Walk backward over standard x86_64 epilogue instructions (`leave`, `pop`, `add $imm, %rsp`,
        // `mov %rbp, %rsp`, `-fstack-protector*` canary check, and return-slot reload into `%eax`).
        let mut ep = ret_off;
        let mut slot = X86RetSlot::Eax;
        let mut load: Option<(usize, X86RetSlot)> = None;
        loop {
            if let Some(prev) = strip_x86_64_stack_canary_check(code, ep) {
                ep = prev;
                continue;
            }
            if ep >= 2 && code[ep - 2] == 0x41 && (0x58..=0x5f).contains(&code[ep - 1]) {
                ep -= 2;
                continue;
            }
            if ep >= 1 && (code[ep - 1] == 0xc9 || (0x58..=0x5f).contains(&code[ep - 1])) {
                ep -= 1;
                continue;
            }
            if ep >= 4 && code[ep - 4..ep - 1] == [0x48, 0x83, 0xc4] {
                ep -= 4;
                continue;
            }
            if ep >= 7 && code[ep - 7..ep - 4] == [0x48, 0x81, 0xc4] {
                ep -= 7;
                continue;
            }
            if ep >= 3 && code[ep - 3..ep] == [0x48, 0x89, 0xec] {
                ep -= 3;
                continue;
            }
            if let X86RetSlot::RbpDisp(d) = slot {
                // Unwrap Clang `-O0 -fstack-protector*` spill: `mov %eax, disp(%rbp)` before canary check.
                if ep >= 3
                    && code[ep - 3] == 0x89
                    && code[ep - 2] == 0x45
                    && (code[ep - 1] as i8 as i32) == d
                {
                    slot = X86RetSlot::Eax;
                    ep -= 3;
                    continue;
                }
                if ep >= 6
                    && code[ep - 6] == 0x89
                    && code[ep - 5] == 0x85
                    && read_i32_le(code, ep - 4) == Some(d)
                {
                    slot = X86RetSlot::Eax;
                    ep -= 6;
                    continue;
                }
            }
            if slot == X86RetSlot::Eax {
                if ep >= 3 && code[ep - 3] == 0x8b && code[ep - 2] == 0x45 {
                    slot = X86RetSlot::RbpDisp(code[ep - 1] as i8 as i32);
                    ep -= 3;
                    load = Some((ep, slot));
                    continue;
                }
                if ep >= 6 && code[ep - 6] == 0x8b && code[ep - 5] == 0x85 {
                    if let Some(d) = read_i32_le(code, ep - 4) {
                        slot = X86RetSlot::RbpDisp(d);
                        ep -= 6;
                        load = Some((ep, slot));
                        continue;
                    }
                }
                if ep >= 4 && code[ep - 4..ep - 1] == [0x8b, 0x44, 0x24] {
                    slot = X86RetSlot::RspDisp(code[ep - 1] as i8 as i32);
                    ep -= 4;
                    load = Some((ep, slot));
                    continue;
                }
                if ep >= 7 && code[ep - 7..ep - 4] == [0x8b, 0x84, 0x24] {
                    if let Some(d) = read_i32_le(code, ep - 4) {
                        slot = X86RetSlot::RspDisp(d);
                        ep -= 7;
                        load = Some((ep, slot));
                        continue;
                    }
                }
                if ep >= 3
                    && code[ep - 3] == 0x44
                    && code[ep - 2] == 0x89
                    && code[ep - 1] >= 0xc0
                    && (code[ep - 1] & 7) == 0
                {
                    slot = X86RetSlot::Reg32(8 + ((code[ep - 1] >> 3) & 7));
                    ep -= 3;
                    load = Some((ep, slot));
                    continue;
                }
                if ep >= 2
                    && code[ep - 2] == 0x89
                    && code[ep - 1] >= 0xc0
                    && (code[ep - 1] & 7) == 0
                    && code[ep - 1] != 0xc0
                {
                    slot = X86RetSlot::Reg32((code[ep - 1] >> 3) & 7);
                    ep -= 2;
                    load = Some((ep, slot));
                    continue;
                }
            }
            break;
        }
        epilogues.push(Epilogue {
            start: ep,
            ret: ret_off,
            slot,
            load,
        });
    }

    let match_producer_at = |end: usize, slot: X86RetSlot, is_jmp: bool| -> Option<ReturnSite> {
        match slot {
            X86RetSlot::Eax => {
                if end >= 5 && code[end - 5] == 0xb8 {
                    let imm = read_i32_le(code, end - 4)?;
                    return Some(ReturnSite {
                        pc: base_svma + (end - 5) as u64,
                        kind: ReturnValueKind::Const(imm),
                        shared: false,
                    });
                }
                if end >= 2
                    && (code[end - 2..end] == [0x31, 0xc0] || code[end - 2..end] == [0x33, 0xc0])
                {
                    return Some(ReturnSite {
                        pc: base_svma + (end - 2) as u64,
                        kind: ReturnValueKind::Const(0),
                        shared: false,
                    });
                }
                if is_jmp && end >= 1 {
                    return Some(ReturnSite {
                        pc: base_svma + (end - 1) as u64,
                        kind: ReturnValueKind::Dynamic,
                        shared: false,
                    });
                }
            }
            X86RetSlot::RbpDisp(disp) => {
                if end >= 7
                    && code[end - 7] == 0xc7
                    && code[end - 6] == 0x45
                    && (code[end - 5] as i8 as i32) == disp
                {
                    let imm = read_i32_le(code, end - 4)?;
                    return Some(ReturnSite {
                        pc: base_svma + (end - 7) as u64,
                        kind: ReturnValueKind::Const(imm),
                        shared: false,
                    });
                }
                if end >= 10
                    && code[end - 10] == 0xc7
                    && code[end - 9] == 0x85
                    && read_i32_le(code, end - 8) == Some(disp)
                {
                    let imm = read_i32_le(code, end - 4)?;
                    return Some(ReturnSite {
                        pc: base_svma + (end - 10) as u64,
                        kind: ReturnValueKind::Const(imm),
                        shared: false,
                    });
                }
                if end >= 3
                    && code[end - 3] == 0x89
                    && code[end - 2] == 0x45
                    && (code[end - 1] as i8 as i32) == disp
                {
                    let before = end - 3;
                    if before >= 5 && code[before - 5] == 0xb8 {
                        let imm = read_i32_le(code, before - 4)?;
                        return Some(ReturnSite {
                            pc: base_svma + (before - 5) as u64,
                            kind: ReturnValueKind::Const(imm),
                            shared: false,
                        });
                    }
                    if before >= 2
                        && (code[before - 2..before] == [0x31, 0xc0]
                            || code[before - 2..before] == [0x33, 0xc0])
                    {
                        return Some(ReturnSite {
                            pc: base_svma + (before - 2) as u64,
                            kind: ReturnValueKind::Const(0),
                            shared: false,
                        });
                    }
                    return Some(ReturnSite {
                        pc: base_svma + before as u64,
                        kind: ReturnValueKind::Dynamic,
                        shared: false,
                    });
                }
                if end >= 6
                    && code[end - 6] == 0x89
                    && code[end - 5] == 0x85
                    && read_i32_le(code, end - 4) == Some(disp)
                {
                    return Some(ReturnSite {
                        pc: base_svma + (end - 6) as u64,
                        kind: ReturnValueKind::Dynamic,
                        shared: false,
                    });
                }
            }
            X86RetSlot::RspDisp(disp) => {
                if end >= 8
                    && code[end - 8..end - 5] == [0xc7, 0x44, 0x24]
                    && (code[end - 5] as i8 as i32) == disp
                {
                    let imm = read_i32_le(code, end - 4)?;
                    return Some(ReturnSite {
                        pc: base_svma + (end - 8) as u64,
                        kind: ReturnValueKind::Const(imm),
                        shared: false,
                    });
                }
                if end >= 11
                    && code[end - 11..end - 8] == [0xc7, 0x84, 0x24]
                    && read_i32_le(code, end - 8) == Some(disp)
                {
                    let imm = read_i32_le(code, end - 4)?;
                    return Some(ReturnSite {
                        pc: base_svma + (end - 11) as u64,
                        kind: ReturnValueKind::Const(imm),
                        shared: false,
                    });
                }
                if end >= 4
                    && code[end - 4..end - 1] == [0x89, 0x44, 0x24]
                    && (code[end - 1] as i8 as i32) == disp
                {
                    return Some(ReturnSite {
                        pc: base_svma + (end - 4) as u64,
                        kind: ReturnValueKind::Dynamic,
                        shared: false,
                    });
                }
            }
            X86RetSlot::Reg32(reg) => {
                let lo = end.saturating_sub(16);
                let mut cur = end;
                while cur > lo {
                    if reg < 8 {
                        if cur >= 5 && code[cur - 5] == 0xb8 + reg {
                            let imm = read_i32_le(code, cur - 4)?;
                            return Some(ReturnSite {
                                pc: base_svma + (cur - 5) as u64,
                                kind: ReturnValueKind::Const(imm),
                                shared: false,
                            });
                        }
                        let xor_modrm = 0xc0 | (reg << 3) | reg;
                        if cur >= 2
                            && (code[cur - 2..cur] == [0x31, xor_modrm]
                                || code[cur - 2..cur] == [0x33, xor_modrm])
                        {
                            return Some(ReturnSite {
                                pc: base_svma + (cur - 2) as u64,
                                kind: ReturnValueKind::Const(0),
                                shared: false,
                            });
                        }
                    } else {
                        let r = reg - 8;
                        if cur >= 6 && code[cur - 6] == 0x41 && code[cur - 5] == 0xb8 + r {
                            let imm = read_i32_le(code, cur - 4)?;
                            return Some(ReturnSite {
                                pc: base_svma + (cur - 6) as u64,
                                kind: ReturnValueKind::Const(imm),
                                shared: false,
                            });
                        }
                        let xor_modrm = 0xc0 | (r << 3) | r;
                        if cur >= 3
                            && code[cur - 3] == 0x45
                            && (code[cur - 2..cur] == [0x31, xor_modrm]
                                || code[cur - 2..cur] == [0x33, xor_modrm])
                        {
                            return Some(ReturnSite {
                                pc: base_svma + (cur - 3) as u64,
                                kind: ReturnValueKind::Const(0),
                                shared: false,
                            });
                        }
                    }
                    cur -= 1;
                }
                if is_jmp && end >= 1 {
                    return Some(ReturnSite {
                        pc: base_svma + (end - 1) as u64,
                        kind: ReturnValueKind::Dynamic,
                        shared: false,
                    });
                }
            }
        }
        None
    };

    // Every `jmp`/`jcc` byte pattern (short and near forms) is decoded once: rescanning all of `main`
    // per epilogue and per constant site was quadratic, which a 256 KiB Fortran `MAIN__` with many
    // stray `0xc3` bytes turns into hundreds of millions of steps (PR 17 review).
    // `jumps` keeps the unconditional ones in code order (their producers are checked per epilogue);
    // `jump_in` counts all of them by target.
    let mut jumps: Vec<(usize, isize)> = Vec::new();
    let mut jump_in: HashMap<isize, usize> = HashMap::new();
    for j in 0..code.len() {
        let (target, unconditional): (Option<isize>, bool) = match code[j] {
            0xeb if j + 2 <= code.len() => {
                (Some(j as isize + 2 + (code[j + 1] as i8 as isize)), true)
            }
            0x70..=0x7f if j + 2 <= code.len() => {
                (Some(j as isize + 2 + (code[j + 1] as i8 as isize)), false)
            }
            0xe9 if j + 5 <= code.len() => (
                read_i32_le(code, j + 1).map(|d| j as isize + 5 + d as isize),
                true,
            ),
            0x0f if j + 6 <= code.len() && (0x80..=0x8f).contains(&code[j + 1]) => (
                read_i32_le(code, j + 2).map(|d| j as isize + 6 + d as isize),
                false,
            ),
            _ => (None, false),
        };
        if let Some(t) = target {
            *jump_in.entry(t).or_default() += 1;
            if unconditional {
                jumps.push((j, t));
            }
        }
    }

    // Number of control-flow predecessors of the instruction at offset `p`: every `jmp`/`jcc` that
    // targets it, plus fall-through from the preceding instruction unless the bytes just before `p`
    // end an unconditional `ret`/`jmp`. Byte patterns, not a decoder: a stray match can only raise
    // the count, which errs towards "ambiguous".
    let predecessors = |p: usize| -> usize {
        let mut n = jump_in.get(&(p as isize)).copied().unwrap_or(0);
        let ends_unconditionally = (p >= 1 && code[p - 1] == 0xc3)
            || (p >= 2 && code[p - 2] == 0xeb)
            || (p >= 5 && code[p - 5] == 0xe9);
        if p > 0 && !ends_unconditionally {
            n += 1;
        }
        n
    };

    let mut sites: Vec<ReturnSite> = Vec::new();
    for ep in &epilogues {
        // 1. Direct fall-through into `ep.start`.
        if let Some(s) = match_producer_at(ep.start, ep.slot, false) {
            sites.push(s);
        } else if let Some(s) = (ep.slot == X86RetSlot::Eax)
            .then(|| match_producer_at(ep.ret, X86RetSlot::Eax, false))
            .flatten()
        {
            // Handle `pop %reg; mov $imm, %eax; ret` scheduling.
            sites.push(s);
        } else if ep.start > 0 && (ep.start < ep.ret || ep.ret + 1 == code.len()) {
            // Falling into a real epilogue (at least one `leave`/`pop`/... consumed, or the final
            // `ret` of `main`) from an instruction that is not a recognised constant producer: the
            // return value is computed (`return mode + 6;` -> `add $6,%eax; leave; ret`). Without
            // this site such a return was invisible and a constant elsewhere looked unique (PR 17
            // review). A stray `0xc3` inside another instruction consumes nothing and is skipped.
            sites.push(ReturnSite {
                pc: base_svma + (ep.start - 1) as u64,
                kind: ReturnValueKind::Dynamic,
                shared: false,
            });
        }
        // 2. Jumps (`jmp rel8` / `jmp rel32`) landing inside `[ep.start, ep.ret]`.
        for &(j, t) in &jumps {
            if t >= ep.start as isize && t <= ep.ret as isize {
                let eff_slot = match ep.load {
                    _ if t as usize <= ep.start => ep.slot,
                    Some((load_at, load_slot)) if t as usize <= load_at => load_slot,
                    _ => X86RetSlot::Eax,
                };
                if let Some(s) = match_producer_at(j, eff_slot, true) {
                    sites.push(s);
                }
            }
        }
    }
    for site in &mut sites {
        if matches!(site.kind, ReturnValueKind::Const(_)) {
            let p = (site.pc - base_svma) as usize;
            site.shared = predecessors(p) >= 2;
        }
    }
    sites
}

/// Where the return value is while walking backward from a `ret` of aarch64 code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum A64Slot {
    Reg(u32),
    /// Memory at `[register, #offset]` (`sp` or the frame pointer).
    Stack(u32, i64),
}

fn a64_sext(v: u32, bits: u32) -> i64 {
    ((v as i64) << (64 - bits)) >> (64 - bits)
}

/// Branch of the instruction `w` at index `i`: `(target index, falls through)`.
fn a64_branch(w: u32, i: usize) -> Option<(i64, bool)> {
    let at = |d: i64| i as i64 + d;
    if w >> 26 == 0b000101 {
        return Some((at(a64_sext(w & 0x03ff_ffff, 26)), false)); // b
    }
    if w >> 24 == 0x54 || (w >> 25) & 0x3f == 0b011010 {
        return Some((at(a64_sext((w >> 5) & 0x7_ffff, 19)), true)); // b.cond, cbz, cbnz
    }
    if (w >> 25) & 0x3f == 0b011011 {
        return Some((at(a64_sext((w >> 5) & 0x3fff, 14)), true)); // tbz, tbnz
    }
    None
}

/// `br` (0), `blr` (1) or `ret` (2), with or without pointer authentication.
fn a64_branch_register(w: u32) -> Option<u32> {
    (w >> 25 == 0b1101011).then_some((w >> 21) & 7)
}

fn a64_is_call(w: u32) -> bool {
    w >> 26 == 0b100101 || a64_branch_register(w) == Some(1)
}

/// `(is a load, data register, slot)` of a single-register `ldr`/`str`/`ldur`/`stur` of a `w` or `x`
/// register with an immediate offset and no write-back.
fn a64_stack_access(w: u32) -> Option<(bool, u32, A64Slot)> {
    let (rt, rn) = (w & 31, (w >> 5) & 31);
    let size = w >> 30;
    if size < 2 {
        return None;
    }
    let (load, off) = match w & 0x3fc0_0000 {
        0x3940_0000 => (true, (((w >> 10) & 0xfff) as i64) << size),
        0x3900_0000 => (false, (((w >> 10) & 0xfff) as i64) << size),
        0x3840_0000 if (w >> 10) & 3 == 0 && (w >> 21) & 1 == 0 => {
            (true, a64_sext((w >> 12) & 0x1ff, 9))
        }
        0x3800_0000 if (w >> 10) & 3 == 0 && (w >> 21) & 1 == 0 => {
            (false, a64_sext((w >> 12) & 0x1ff, 9))
        }
        _ => return None,
    };
    Some((load, rt, A64Slot::Stack(rn, off)))
}

/// Whether `w` may write general register `r`. Errs towards "yes": the return is then "computed".
fn a64_writes_reg(w: u32, r: u32) -> bool {
    let (rd, rn) = (w & 31, (w >> 5) & 31);
    match (w >> 25) & 0xf {
        // Data processing, immediate and register; `ccmp`/`ccmn` have flags where `rd` would be.
        0b1000 | 0b1001 => rd == r,
        0b0101 | 0b1101 => (w & 0x1fe0_0000) != 0x1a40_0000 && rd == r,
        // Branches, system: only `mrs` writes a register (calls are handled by the caller).
        0b1010 | 0b1011 => w >> 20 == 0xd53 && rd == r,
        // Loads and stores.
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            let vector = (w >> 26) & 1 == 1;
            let pair = (w & 0x3a00_0000) == 0x2800_0000;
            let single = (w & 0x3a00_0000) == 0x3800_0000;
            let writeback = (pair && (w >> 23) & 1 == 1)
                || (single && (w >> 24) & 1 == 0 && (w >> 21) & 1 == 0 && (w >> 10) & 1 == 1);
            if writeback && rn == r {
                return true;
            }
            if vector {
                return false;
            }
            if pair {
                return (w >> 22) & 1 == 1 && (rd == r || (w >> 10) & 31 == r);
            }
            let atomic = single && (w >> 24) & 1 == 0 && (w >> 21) & 1 == 1 && (w >> 10) & 3 == 0;
            let plain_store = single && (w >> 22) & 3 == 0 && !atomic;
            !plain_store && rd == r
        }
        // Floating point and SIMD: conversions and moves to a general register.
        0b0111 | 0b1111 => {
            let to_int = (w & 0x5f20_fc00) == 0x1e20_0000 && !matches!((w >> 16) & 7, 2 | 3 | 7);
            let lane = matches!(w & 0xbfe0_fc00, 0x0e00_3c00 | 0x0e00_2c00);
            (to_int || lane) && rd == r
        }
        _ => rd == r,
    }
}

/// The aarch64 counterpart of [`find_x86_64_return_sites`]. Instructions have a fixed width, so instead of
/// matching epilogue shapes this follows the return value backward from every `ret` through register
/// copies, spills and branches to the instruction that produced it.
fn find_aarch64_return_sites(base_svma: u64, code: &[u8]) -> Vec<ReturnSite> {
    let insns: Vec<u32> = code
        .chunks(4)
        .filter_map(|b| Some(u32::from_le_bytes(b.try_into().ok()?)))
        .collect();
    let mut jumps_to: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &w) in insns.iter().enumerate() {
        if let Some((t, _)) = a64_branch(w, i) {
            if t >= 0 && (t as usize) < insns.len() {
                jumps_to.entry(t as usize).or_default().push(i);
            }
        }
    }
    let falls_through = |i: usize| -> bool {
        match a64_branch(insns[i], i) {
            Some((_, falls)) => falls,
            None => !matches!(a64_branch_register(insns[i]), Some(0 | 2)),
        }
    };
    let predecessors = |i: usize| -> usize {
        jumps_to.get(&i).map_or(0, |v| v.len()) + usize::from(i > 0 && falls_through(i - 1))
    };
    // Index of the conditional branch skipping call `i`: GCC emits `b.eq ok; bl fail; ok:`,
    // while Clang `-O0` inserts a redundant `b fail` (`b.eq ok; b fail; bl fail; ok:`).
    let guard_branch_idx = |i: usize| -> Option<usize> {
        if i > 0 && a64_branch(insns[i - 1], i - 1) == Some((i as i64 + 1, true)) {
            Some(i - 1)
        } else if i > 1
            && a64_branch(insns[i - 1], i - 1) == Some((i as i64, false))
            && a64_branch(insns[i - 2], i - 2) == Some((i as i64 + 1, true))
        {
            Some(i - 2)
        } else {
            None
        }
    };
    // Inline stack-protector failure (`subs Xd, Xn, Xm; [mov ...;] b.eq ok; [b fail;] bl __stack_chk_fail; ok:`):
    // `bl __stack_chk_fail` never returns, so it cannot produce or clobber the return value in `ok:`.
    let is_stack_chk_fail = |i: usize| -> bool {
        let Some(b) = guard_branch_idx(i) else {
            return false;
        };
        (insns[b] & 0xff00_001f) == 0x5400_0000
            && (b.saturating_sub(2)..b).any(|k| (insns[k] & 0xff20_0000) == 0xeb00_0000)
    };

    // One step of the walk: the value is in `slot` after instruction `i` has run. `copied` is the copy
    // nearest to the `ret` outside the epilogue; a computed return is attributed to it.
    type Step = (usize, A64Slot, Option<usize>);
    let mut sites: Vec<ReturnSite> = Vec::new();
    let mut seen: std::collections::HashSet<(usize, A64Slot)> = std::collections::HashSet::new();
    let mut work: Vec<Step> = Vec::new();
    // Queues what runs before instruction `i`.
    let enter = |i: usize,
                 slot: A64Slot,
                 copied: Option<usize>,
                 work: &mut Vec<Step>,
                 sites: &mut Vec<ReturnSite>| {
        let mut any = false;
        if i > 0 && falls_through(i - 1) {
            work.push((i - 1, slot, copied));
            any = true;
        }
        for &j in jumps_to.get(&i).into_iter().flatten() {
            work.push((j, slot, copied));
            any = true;
        }
        if !any {
            // The function's entry (an argument is returned) or a jump-table target.
            sites.push(ReturnSite {
                pc: base_svma + 4 * copied.unwrap_or(i) as u64,
                kind: ReturnValueKind::Dynamic,
                shared: false,
            });
        }
    };
    for (i, &w) in insns.iter().enumerate() {
        if a64_branch_register(w) == Some(2) {
            enter(i, A64Slot::Reg(0), None, &mut work, &mut sites);
        }
    }
    // `seen` bounds the walk by instructions times slots; the cap is for a pathological 256 KiB `main`.
    let mut budget = 400_000usize;
    while let Some((i, slot, copied)) = work.pop() {
        if !seen.insert((i, slot)) {
            continue;
        }
        budget -= 1;
        if budget == 0 {
            // Unfinished: whatever was found may not be the only candidate, so claim nothing.
            return Vec::new();
        }
        let w = insns[i];
        let constant = |v: i32| ReturnSite {
            pc: base_svma + 4 * i as u64,
            kind: ReturnValueKind::Const(v),
            shared: predecessors(i) >= 2,
        };
        let computed = ReturnSite {
            pc: base_svma + 4 * copied.unwrap_or(i) as u64,
            kind: ReturnValueKind::Dynamic,
            shared: false,
        };
        if a64_is_call(w) {
            if is_stack_chk_fail(i) {
                continue;
            }
            match slot {
                // Live across the call in a register the call may overwrite: it does not return.
                A64Slot::Reg(1..=18) if guard_branch_idx(i).is_some() => continue,
                // The callee's result, or a stack slot whose address it may have.
                A64Slot::Reg(0..=18) | A64Slot::Stack(..) => {
                    sites.push(computed);
                    continue;
                }
                A64Slot::Reg(_) => {}
            }
        }
        match slot {
            A64Slot::Reg(r) => {
                if w & 0x1f == r {
                    let imm = (w >> 5) & 0xffff;
                    let shift = 16 * ((w >> 21) & 3);
                    if w & 0x7f80_0000 == 0x5280_0000 {
                        sites.push(constant(((imm as u64) << shift) as i32)); // movz
                        continue;
                    }
                    if w & 0x7f80_0000 == 0x1280_0000 {
                        sites.push(constant(!((imm as u64) << shift) as i32)); // movn
                        continue;
                    }
                    if w & 0x7fe0_ffe0 == 0x2a00_03e0 {
                        let from = (w >> 16) & 31; // mov Rd, Rm
                        if from == 31 {
                            sites.push(constant(0));
                        } else {
                            // Back in x0: what lay between was the epilogue's save and restore.
                            let copied = (from != 0).then_some(copied.unwrap_or(i));
                            enter(i, A64Slot::Reg(from), copied, &mut work, &mut sites);
                        }
                        continue;
                    }
                }
                if let Some((true, rt, from @ A64Slot::Stack(base, _))) = a64_stack_access(w) {
                    if rt == r && matches!(base, 29 | 31) {
                        enter(i, from, copied.or(Some(i)), &mut work, &mut sites);
                        continue;
                    }
                }
                if a64_writes_reg(w, r) {
                    sites.push(computed);
                    continue;
                }
            }
            A64Slot::Stack(base, off) => {
                if let Some((false, rt, to)) = a64_stack_access(w) {
                    if to == slot {
                        if rt == 31 {
                            sites.push(constant(0));
                        } else {
                            enter(i, A64Slot::Reg(rt), Some(i), &mut work, &mut sites);
                        }
                        continue;
                    }
                }
                // `stp` over the slot, or the base register changes: not followed.
                let store_pair = (w & 0x3a40_0000) == 0x2800_0000 && (w >> 5) & 31 == base;
                let covers = store_pair && {
                    let size = if w >> 31 == 1 { 8 } else { 4 };
                    let at = a64_sext((w >> 15) & 0x7f, 7) * size;
                    (at..at + 2 * size).contains(&off)
                };
                let moves_base = (w >> 25) & 0xf != 0b1010
                    && (w >> 25) & 0xf != 0b1011
                    && !matches!((w >> 25) & 0xf, 0b0100 | 0b0110 | 0b1100 | 0b1110)
                    && w & 0x1f == base
                    && (base != 31 || w & 0x3f00_0000 == 0x1100_0000);
                if covers || moves_base {
                    sites.push(computed);
                    continue;
                }
            }
        }
        enter(i, slot, copied, &mut work, &mut sites);
    }
    sites.sort_by_key(|s| s.pc);
    sites
}

#[cfg(test)]
mod aarch64_return_tests {
    use super::*;

    fn sites(base: u64, words: &[u32]) -> Vec<(u64, Option<i32>, bool)> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        find_aarch64_return_sites(base, &code)
            .into_iter()
            .map(|s| {
                let v = match s.kind {
                    ReturnValueKind::Const(v) => Some(v),
                    ReturnValueKind::Dynamic => None,
                };
                (s.pc, v, s.shared)
            })
            .collect()
    }

    // GCC 13.3 output for a `main` with `return 2;`, `return 5;`, `return mode + 1;` and `return 0;`.

    /// `-O0` with Ubuntu's default stack protector: the value is saved in `w1` around the inline check.
    #[test]
    fn wi103_aarch64_gcc_o0_with_stack_protector() {
        let code = [
            0xd100c3ff, 0xa9027bfd, 0x910083fd, 0xb9000fe0, 0xf90003e1, 0xf00000e0, 0xf947f400,
            0xf9400001, 0xf9000fe1, 0xd2800001, 0xb9400fe0, 0x7100041f, 0x540000cd, 0xf94003e0,
            0x91002000, 0xf9400000, 0x97ffff76, 0x14000002, 0x52800000, 0xb90017e0, 0xb94017e0,
            0x7100041f, 0x54000081, 0x97ffffd5, 0x52800040, 0x14000011, 0xb94017e0, 0x7100081f,
            0x540000a1, 0x910053e0, 0x97ffffd6, 0x528000a0, 0x1400000a, 0xb94017e0, 0x7100101f,
            0x540000c1, 0x910053e0, 0x97ffffcf, 0xb94017e0, 0x11000400, 0x14000002, 0x52800000,
            0x2a0003e1, 0xf00000e0, 0xf947f400, 0xf9400fe3, 0xf9400002, 0xeb020063, 0xd2800002,
            0x54000040, 0x97ffff58, 0x2a0103e0, 0xa9427bfd, 0x9100c3ff, 0xd65f03c0,
        ];
        assert_eq!(
            sites(0x928, &code),
            [
                (0x988, Some(2), false),
                (0x9a4, Some(5), false),
                (0x9c4, None, false),
                (0x9cc, Some(0), false),
            ]
        );
    }

    #[test]
    fn wi103_aarch64_gcc_o2() {
        let code = [
            0x7100041f, 0x5400006c, 0x52800000, 0xd65f03c0, 0xa9bf7bfd, 0x52800142, 0x910003fd,
            0xf9400420, 0xd2800001, 0x97ffffeb, 0x7100041f, 0x54000160, 0x7100081f, 0x540000c0,
            0x7100101f, 0x54000080, 0x52800000, 0xa8c17bfd, 0xd65f03c0, 0x94000059, 0x528000a0,
            0x17fffffc, 0x94000052, 0x52800040, 0x17fffff9,
        ];
        assert_eq!(
            sites(0x700, &code),
            [
                (0x708, Some(0), false),
                (0x740, Some(0), false),
                (0x750, Some(5), false),
                (0x75c, Some(2), false),
            ]
        );
    }

    /// `return 0;` is reached from two places here, so its line must not be trusted.
    #[test]
    fn wi103_aarch64_gcc_o2_with_stack_protector() {
        let code = [
            0xd10083ff, 0xf00000e2, 0xf947f442, 0xa9017bfd, 0x910043fd, 0xf9400043, 0xf90007e3,
            0xd2800003, 0x7100041f, 0x5400018c, 0x52800000, 0xf00000e1, 0xf947f421, 0xf94007e3,
            0xf9400022, 0xeb020063, 0xd2800002, 0x54000281, 0xa9417bfd, 0x910083ff, 0xd65f03c0,
            0xf9400420, 0x52800142, 0xd2800001, 0x97ffffe0, 0x7100041f, 0x54000100, 0x7100081f,
            0x54000060, 0x7100101f, 0x54fffd81, 0x9400006e, 0x528000a0, 0x17ffffea, 0x94000056,
            0x52800040, 0x17ffffe7, 0x97ffffc3,
        ];
        assert_eq!(
            sites(0x7c0, &code),
            [
                (0x7e8, Some(0), true),
                (0x840, Some(5), false),
                (0x84c, Some(2), false),
            ]
        );
    }

    /// Clang `-O0` with `-fstack-protector-all` on Ubuntu 24.04 aarch64: keeps the return value
    /// in `[sp, #12]` and inserts a redundant `b` before `bl __stack_chk_fail`.
    #[test]
    fn wi103_aarch64_clang_o0_with_stack_protector() {
        let code = [
            0xd10103ff, 0xa9037bfd, 0x9100c3fd, 0xf00000e8, 0xf947e908, 0xf9400108, 0xf81f83a8,
            0xb81f43bf, 0xb81f03a0, 0xf9000fe1, 0xb85f03a8, 0x71000508, 0x540000ed, 0x14000001,
            0xf9400fe8, 0xf9400500, 0x97ffff86, 0xb90013e0, 0x14000004, 0x2a1f03e8, 0xb90013e8,
            0x14000001, 0xb94013e8, 0xb90017e8, 0xb94017e8, 0x71000508, 0x540000c1, 0x14000001,
            0x94000025, 0x52800048, 0xb81f43a8, 0x14000014, 0xb94017e8, 0x71000908, 0x540000c1,
            0x14000001, 0x94000032, 0x528000a8, 0xb81f43a8, 0x1400000c, 0xb94017e8, 0x71000d08,
            0x540000e1, 0x14000001, 0xb94017e0, 0x9400003e, 0x52800128, 0xb81f43a8, 0x14000003,
            0xb81f43bf, 0x14000001, 0xb85f43a8, 0xb9000fe8, 0xf85f83a9, 0xf00000e8, 0xf947e908,
            0xf9400108, 0xeb090108, 0x54000060, 0x14000001, 0x97ffff5e, 0xb9400fe0, 0xa9437bfd,
            0x910103ff, 0xd65f03c0,
        ];
        assert_eq!(
            sites(0x8e8, &code),
            [
                (0x95c, Some(2), false),
                (0x97c, Some(5), false),
                (0x9a0, Some(9), false),
                (0x9ac, Some(0), false),
            ]
        );
    }

    /// A return value kept in a stack slot: the store of 7 is a constant; on the other path the slot was
    /// set before a call that may have changed it, so that path counts as computed.
    #[test]
    fn wi103_aarch64_return_slot_on_the_stack() {
        let code = [
            0xd10043ff, 0xb9000fff, 0x94000040, 0x34000080, 0x528000e8, 0xb9000fe8, 0x14000001,
            0xb9400fe0, 0x910043ff, 0xd65f03c0,
        ];
        assert_eq!(sites(0, &code), [(16, Some(7), false), (28, None, false)]);
    }
}

#[cfg(test)]
mod lld_layout_tests {
    use super::*;

    fn region(start: u64, end: u64, perms: &str, off: u64) -> MemoryRegion {
        MemoryRegion {
            start_vaddr: start,
            end_vaddr: end,
            perms: perms.into(),
            file_offset: off,
            pathname: None,
        }
    }

    #[test]
    fn resolves_lld_shared_file_page_segments() {
        // `readelf -l` shape of a CCE 18 / lld non-PIE executable:
        //   LOAD off 0x000000 vaddr 0x200000 filesz 0x0005e0 (R)
        //   LOAD off 0x0005e0 vaddr 0x2015e0 filesz 0x000d40 (R E)
        //   LOAD off 0x001320 vaddr 0x203320 filesz 0x000200 (RW)
        let segs = vec![
            LoadSegmentInfo {
                file_offset: 0x0,
                file_size: 0x5e0,
                p_vaddr: 0x200000,
                mem_size: 0x5e0,
            },
            LoadSegmentInfo {
                file_offset: 0x5e0,
                file_size: 0xd40,
                p_vaddr: 0x2015e0,
                mem_size: 0xd40,
            },
            LoadSegmentInfo {
                file_offset: 0x1320,
                file_size: 0x200,
                p_vaddr: 0x203320,
                mem_size: 0x260,
            },
        ];
        // Non-PIE: the kernel maps the RX page from file offset 0 at 0x201000.
        let text = region(0x201000, 0x203000, "r-xp", 0x0);
        assert_eq!(segments_vaddr_to_svma(&segs, 0x201d02, &text), 0x201d02);
        let ro = region(0x200000, 0x201000, "r--p", 0x0);
        assert_eq!(segments_vaddr_to_svma(&segs, 0x200100, &ro), 0x200100);
        // PIE variant at an ASLR base: same layout shifted by 0x5555_5540_0000 - 0x200000.
        let base = 0x5555_5540_0000u64;
        let pie_segs: Vec<LoadSegmentInfo> = segs
            .iter()
            .map(|s| LoadSegmentInfo {
                p_vaddr: s.p_vaddr - 0x200000,
                ..s.clone()
            })
            .collect();
        let pie_text = region(base + 0x1000, base + 0x3000, "r-xp", 0x0);
        assert_eq!(
            segments_vaddr_to_svma(&pie_segs, base + 0x1d02, &pie_text),
            0x1d02
        );
    }

    #[test]
    fn gnu_ld_layout_is_unchanged() {
        // GNU ld: each segment starts on its own file page.
        let segs = vec![
            LoadSegmentInfo {
                file_offset: 0x0,
                file_size: 0x6c8,
                p_vaddr: 0x400000,
                mem_size: 0x6c8,
            },
            LoadSegmentInfo {
                file_offset: 0x1000,
                file_size: 0x2f5,
                p_vaddr: 0x401000,
                mem_size: 0x2f5,
            },
        ];
        let text = region(0x401000, 0x402000, "r-xp", 0x1000);
        assert_eq!(segments_vaddr_to_svma(&segs, 0x401136, &text), 0x401136);
    }

    #[test]
    fn wi071_expands_inlined_subroutine_and_resolves_main_return_site() {
        let dir = std::env::temp_dir().join(format!("mpidbg-wi071-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("inline_exit.c");
        let bin = dir.join("inline_exit");
        std::fs::write(
            &src,
            "static volatile int sink;\n\
             static __attribute__((always_inline)) inline int helper_inline(int x) {\n\
                 sink = x * 3;\n\
                 return sink + 1;\n\
             }\n\
             int main(int argc, char **argv) {\n\
                 (void)argv;\n\
                 int r = helper_inline(argc);\n\
                 return r > 0 ? 1 : 0;\n\
             }\n",
        )
        .unwrap();
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let ok = std::process::Command::new(&cc)
            .args(["-O2", "-g", "-o"])
            .arg(&bin)
            .arg(&src)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let elf = CachedElfModule::load(&bin).expect("load compiled ELF");
        // Verify DW_TAG_inlined_subroutine expansion inside main's address range.
        let main_sym = elf
            .symbols
            .iter()
            .find(|s| s.name == "main")
            .expect("main symbol");
        let mut saw_inline = false;
        for pc in main_sym.start_svma..main_sym.start_svma + main_sym.size.max(1) {
            let frames = elf.symbolize_svma(pc, pc, 0);
            if frames.iter().any(|f| f.func == "helper_inline")
                && frames.iter().any(|f| f.func == "main")
            {
                saw_inline = true;
                break;
            }
        }
        assert!(
            saw_inline,
            "expected symbolize_svma to expand inlined helper_inline inside main"
        );

        // Verify resolve_main_return_site finds main's closing return line in inline_exit.c.
        let ret = elf
            .resolve_main_return_site(Some(1))
            .expect("resolve_main_return_site");
        assert_eq!(ret.func, "main");
        assert_eq!(ret.file.as_deref(), Some("inline_exit.c"));
        assert!(
            ret.line.is_some_and(|l| l >= 8),
            "unexpected line: {:?}",
            ret.line
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn wi103_resolve_main_return_site_picks_executed_return_across_compilers() {
        let dir = std::env::temp_dir().join(format!("mpidbg-wi103-ret-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("multi_ret.c");
        // Distinct non-inlined side-effecting calls match real MPI programs (e.g. fprintf /
        // MPI_Finalize before return) and prevent Clang -O2 from folding all branches into a table.
        std::fs::write(
            &src,
            "#include <stdio.h>\n\
             #include <stdlib.h>\n\
             __attribute__((noinline)) static void report_a(void) { puts(\"a\"); }\n\
             __attribute__((noinline)) static void report_b(void) { puts(\"b\"); }\n\
             __attribute__((noinline)) static void report_c(int x) { printf(\"%d\\n\", x); }\n\
             int main(int argc, char **argv) {\n\
                 int mode = argc > 1 ? atoi(argv[1]) : 0;\n\
                 if (mode == 1) {\n\
                     report_a();\n\
                     return 2;\n\
                 }\n\
                 if (mode == 2) {\n\
                     report_b();\n\
                     return 5;\n\
                 }\n\
                 if (mode == 3) {\n\
                     report_c(mode);\n\
                     return 9;\n\
                 }\n\
                 return 0;\n\
             }\n",
        )
        .unwrap();

        let mut compilers = vec![std::env::var("CC").unwrap_or_else(|_| "cc".into())];
        for cand in ["gcc", "clang"] {
            if !compilers.iter().any(|c| c == cand)
                && std::process::Command::new(cand)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            {
                compilers.push(cand.to_string());
            }
        }

        let mut verified = 0usize;
        for comp in &compilers {
            let comp_tag = comp.rsplit('/').next().unwrap_or(comp);
            for (tag, flags) in [
                ("O0", &["-O0", "-g"][..]),
                ("O2", &["-O2", "-g"][..]),
                ("O0_ssp", &["-O0", "-g", "-fstack-protector-all"][..]),
                ("O2_ssp", &["-O2", "-g", "-fstack-protector-all"][..]),
            ] {
                let bin = dir.join(format!("multi_ret_{comp_tag}_{tag}"));
                let ok = std::process::Command::new(comp)
                    .args(flags)
                    .arg("-o")
                    .arg(&bin)
                    .arg(&src)
                    .status()
                    .is_ok_and(|s| s.success());
                if !ok {
                    continue;
                }
                let elf = CachedElfModule::load(&bin).expect("load compiled ELF");
                let diag = |code: i32| -> String {
                    let (base, words) = match elf.main_code.as_ref() {
                        Some((b, bytes)) => (
                            *b,
                            bytes
                                .chunks(4)
                                .filter_map(|c| Some(u32::from_le_bytes(c.try_into().ok()?)))
                                .map(|w| format!("0x{w:08x}"))
                                .collect::<Vec<_>>()
                                .join(", "),
                        ),
                        None => (0, String::new()),
                    };
                    let sites = if elf.is_aarch64 {
                        elf.main_code
                            .as_ref()
                            .map(|(b, bytes)| {
                                find_aarch64_return_sites(*b, bytes)
                                    .into_iter()
                                    .map(|s| {
                                        let fr = elf.symbolize_svma(s.pc, s.pc, 0);
                                        format!(
                                            "(0x{:x}, {:?}, shared={}, line={:?})",
                                            s.pc,
                                            s.kind,
                                            s.shared,
                                            fr.first().and_then(|f| f.line)
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            })
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    format!(
                        "{comp} {tag}: return {code} site missing; base=0x{base:x} sites=[{sites}] code=[{words}]"
                    )
                };
                let r2 = elf
                    .resolve_main_return_site(Some(2))
                    .unwrap_or_else(|| panic!("{}", diag(2)));
                assert!(
                    matches!(r2.line, Some(9..=10)),
                    "{comp} {tag}: expected lines 9..=10 (`report_a`/`return 2;`), got {r2:?}"
                );
                let r5 = elf
                    .resolve_main_return_site(Some(5))
                    .unwrap_or_else(|| panic!("{}", diag(5)));
                assert!(
                    matches!(r5.line, Some(13..=14)),
                    "{comp} {tag}: expected lines 13..=14 (`report_b`/`return 5;`), got {r5:?}"
                );
                let r9 = elf
                    .resolve_main_return_site(Some(9))
                    .unwrap_or_else(|| panic!("{}", diag(9)));
                assert!(
                    matches!(r9.line, Some(17..=18)),
                    "{comp} {tag}: expected lines 17..=18 (`report_c`/`return 9;`), got {r9:?}"
                );
                verified += 1;
            }
        }
        assert!(verified > 0, "expected at least one C compiler to run");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A computed return (`return mode + 6;`) is named when it is the only return that can produce
    /// a non-zero code, and it competes with a constant return of the same code: then no line.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn wi103_computed_return_is_named_only_without_a_competing_constant() {
        let dir = std::env::temp_dir().join(format!("mpidbg-wi103-dyn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Line 9 is the only return that can give a non-zero code in `alone.c`; `mixed.c` adds a
        // constant `return 9;` on line 8 that competes with it.
        let alone = "#include <stdio.h>\n\
                     #include <stdlib.h>\n\
                     __attribute__((noinline)) static void report(int x) { printf(\"%d\\n\", x); }\n\
                     int main(int argc, char **argv) {\n\
                         int mode = argc > 1 ? atoi(argv[1]) : 0;\n\
                         if (mode == 0) { report(0); return 0; }\n\
                         report(mode);\n\
                         puts(\"x\");\n\
                         return mode + 6;\n\
                     }\n";
        let mixed = "#include <stdio.h>\n\
                     #include <stdlib.h>\n\
                     __attribute__((noinline)) static void report(int x) { printf(\"%d\\n\", x); }\n\
                     int main(int argc, char **argv) {\n\
                         int mode = argc > 1 ? atoi(argv[1]) : 0;\n\
                         if (mode == 0) { report(0); return 0; }\n\
                         report(mode);\n\
                         if (mode == 7) { puts(\"seven\"); return 9; }\n\
                         return mode + 6;\n\
                     }\n";
        let mut compilers = vec![std::env::var("CC").unwrap_or_else(|_| "cc".into())];
        for cand in ["gcc", "clang"] {
            if !compilers.iter().any(|c| c == cand)
                && std::process::Command::new(cand)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            {
                compilers.push(cand.to_string());
            }
        }
        let mut verified = 0usize;
        for comp in &compilers {
            let comp_tag = comp.rsplit('/').next().unwrap_or(comp);
            for (tag, flags) in [("O0", &["-O0", "-g"][..]), ("O2", &["-O2", "-g"][..])] {
                for (name, src_text) in [("alone", alone), ("mixed", mixed)] {
                    let src = dir.join(format!("{name}.c"));
                    std::fs::write(&src, src_text).unwrap();
                    let bin = dir.join(format!("{name}_{comp_tag}_{tag}"));
                    let ok = std::process::Command::new(comp)
                        .args(flags)
                        .arg("-o")
                        .arg(&bin)
                        .arg(&src)
                        .status()
                        .is_ok_and(|s| s.success());
                    if !ok {
                        continue;
                    }
                    let elf = CachedElfModule::load(&bin).expect("load compiled ELF");
                    let r9 = elf.resolve_main_return_site(Some(9));
                    if name == "alone" {
                        assert!(
                            matches!(r9.as_ref().and_then(|f| f.line), Some(9 | 10)),
                            "{comp} {tag} {name}: expected line 9 (`return mode + 6;`), got {r9:?}"
                        );
                    } else {
                        assert!(
                            !matches!(r9.as_ref().and_then(|f| f.line), Some(8 | 9)),
                            "{comp} {tag} {name}: `return 9;` and `return mode + 6;` must not be \
                             told apart, got {r9:?}"
                        );
                    }
                    verified += 1;
                }
            }
        }
        assert!(verified > 0, "expected at least one C compiler to run");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two `return 1;` statements cannot be told apart from the machine code: naming the first in
    /// code order reported a return that never ran (PR 17 review), so no line must be named.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn wi103_same_exit_code_from_two_returns_names_no_line() {
        let dir = std::env::temp_dir().join(format!("mpidbg-wi103-amb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("two_ret.c");
        std::fs::write(
            &src,
            "#include <stdio.h>\n\
             __attribute__((noinline)) static int init(int a) { return a > 5; }\n\
             __attribute__((noinline)) static int step(int a) { return a - 3; }\n\
             int main(int argc, char **argv) {\n\
                 (void)argv;\n\
                 if (init(argc) != 0) { puts(\"init\"); return 1; }\n\
                 if (step(argc) < 0) { puts(\"step\"); return 1; }\n\
                 puts(\"ok\");\n\
                 return 0;\n\
             }\n",
        )
        .unwrap();
        let mut compilers = vec![std::env::var("CC").unwrap_or_else(|_| "cc".into())];
        for cand in ["gcc", "clang"] {
            if !compilers.iter().any(|c| c == cand)
                && std::process::Command::new(cand)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            {
                compilers.push(cand.to_string());
            }
        }
        let mut verified = 0usize;
        for comp in &compilers {
            let comp_tag = comp.rsplit('/').next().unwrap_or(comp);
            for (tag, flags) in [("O0", &["-O0", "-g"][..]), ("O2", &["-O2", "-g"][..])] {
                let bin = dir.join(format!("two_ret_{comp_tag}_{tag}"));
                let ok = std::process::Command::new(comp)
                    .args(flags)
                    .arg("-o")
                    .arg(&bin)
                    .arg(&src)
                    .status()
                    .is_ok_and(|s| s.success());
                if !ok {
                    continue;
                }
                let elf = CachedElfModule::load(&bin).expect("load compiled ELF");
                // Neither `return 1;` (lines 6 and 7) may be named. Clang -O2 computes the value
                // without a constant and returns through one epilogue on the closing brace (line 10),
                // which names no `return` statement and is acceptable.
                let r1 = elf.resolve_main_return_site(Some(1));
                assert!(
                    !matches!(r1.as_ref().and_then(|f| f.line), Some(6 | 7)),
                    "{comp} {tag}: two `return 1;` lines must not be resolved to one, got {r1:?}"
                );
                verified += 1;
            }
        }
        assert!(verified > 0, "expected at least one C compiler to run");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wi103_short_source_name_disambiguates_same_basename_files() {
        let dir =
            std::env::temp_dir().join(format!("mpidbg-wi103-samebase-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::create_dir_all(dir.join("b")).unwrap();
        std::fs::write(
            dir.join("a/util.c"),
            "int util_a(int x) { return x + 1; }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("b/util.c"),
            "int util_b(int x) { return x + 2; }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("main.c"),
            "int util_a(int); int util_b(int);\n\
             int main(int argc, char **argv) { (void)argv; return util_a(argc) + util_b(argc); }\n",
        )
        .unwrap();
        let bin = dir.join("samebase");
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let ok = std::process::Command::new(&cc)
            .args(["-g", "-O0", "-o"])
            .arg(&bin)
            .arg(dir.join("a/util.c"))
            .arg(dir.join("b/util.c"))
            .arg(dir.join("main.c"))
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let elf = CachedElfModule::load(&bin).expect("load ELF");
        let sym_a = elf.symbols.iter().find(|s| s.name == "util_a").unwrap();
        let sym_b = elf.symbols.iter().find(|s| s.name == "util_b").unwrap();
        let sym_m = elf.symbols.iter().find(|s| s.name == "main").unwrap();
        let fa = elf.symbolize_svma(sym_a.start_svma, sym_a.start_svma, 0);
        let fb = elf.symbolize_svma(sym_b.start_svma, sym_b.start_svma, 0);
        let fm = elf.symbolize_svma(sym_m.start_svma, sym_m.start_svma, 0);
        let la = elf.short_source_name(fa[0].fullname.as_deref().unwrap());
        let lb = elf.short_source_name(fb[0].fullname.as_deref().unwrap());
        let lm = elf.short_source_name(fm[0].fullname.as_deref().unwrap());
        assert_eq!(la, "a/util.c");
        assert_eq!(lb, "b/util.c");
        assert_eq!(lm, "main.c");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_frame_pointer_aarch64_handles_high_va_and_rejects_bad_frames() {
        let mut mem: HashMap<u64, u64> = HashMap::new();
        let sp = 0x0000_ffff_f700_0000u64;
        let fp1 = sp + 0x20;
        let fp2 = sp + 0x60;
        let ret1 = 0x0000_ffff_f780_1234u64;
        let ret2 = 0x0000_0000_0040_2008u64;

        mem.insert(fp1, fp2);
        mem.insert(fp1 + 8, ret1);
        mem.insert(fp2, 0);
        mem.insert(fp2 + 8, ret2);

        let mut cur = Aarch64UnwindRegs::default();
        cur.regs[Aarch64UnwindRegs::SP] = Some(sp);
        cur.regs[Aarch64UnwindRegs::X29] = Some(fp1);
        cur.regs[Aarch64UnwindRegs::X30] = Some(0x0000_ffff_f780_9999);
        cur.pc = Some(0x0000_ffff_f780_1000);

        let next = step_frame_pointer_aarch64(&cur, 0, |a| mem.get(&a).copied())
            .expect("expected valid step to caller");
        assert_eq!(next.pc(), Some(ret1));
        assert_eq!(next.fp(), Some(fp2));
        assert_eq!(next.sp(), Some(fp1 + 16));
        assert_eq!(next.lr(), None);

        let next2 = step_frame_pointer_aarch64(&next, 0, |a| mem.get(&a).copied())
            .expect("expected second valid step");
        assert_eq!(next2.pc(), Some(ret2));
        assert_eq!(next2.fp(), Some(0));
        assert!(step_frame_pointer_aarch64(&next2, 0, |a| mem.get(&a).copied()).is_none());

        // Strip ARMv8.3 PAC tag bits from user-space return address when `pac_insn_mask != 0`.
        let pac_mask = 0xff7f_0000_0000_0000u64;
        let mut pac_mem = mem.clone();
        pac_mem.insert(fp1 + 8, 0x3a52_ffff_f780_1234);
        assert_eq!(
            strip_pac_aarch64(0x3a52_ffff_f780_1234, pac_mask),
            0x0000_ffff_f780_1234
        );
        let pac_next = step_frame_pointer_aarch64(&cur, pac_mask, |a| pac_mem.get(&a).copied())
            .expect("expected PAC-stripped step to caller");
        assert_eq!(pac_next.pc(), Some(ret1));

        // Reject unaligned FP.
        let mut bad_fp = cur;
        bad_fp.regs[Aarch64UnwindRegs::X29] = Some(fp1 + 4);
        assert!(step_frame_pointer_aarch64(&bad_fp, 0, |a| mem.get(&a).copied()).is_none());

        // Reject non-canonical / unaligned return PC.
        let mut bad_mem = mem.clone();
        bad_mem.insert(fp1 + 8, ret1 + 2);
        assert!(step_frame_pointer_aarch64(&cur, 0, |a| bad_mem.get(&a).copied()).is_none());
        bad_mem.insert(fp1 + 8, 0xffff_8000_0000_1000);
        assert!(step_frame_pointer_aarch64(&cur, 0, |a| bad_mem.get(&a).copied()).is_none());

        // Reject non-monotonic FP cycle.
        let mut cyc_mem = mem;
        cyc_mem.insert(fp1, fp1);
        assert!(step_frame_pointer_aarch64(&cur, 0, |a| cyc_mem.get(&a).copied()).is_none());
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn aarch64_eh_frame_unwinds_omit_frame_pointer_and_rt_sigreturn() {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};

        let dir = std::env::temp_dir().join(format!("mpidbg-aarch64-cfi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("cfi_test.c");
        let bin = dir.join("cfi_test");
        std::fs::write(
            &src,
            r#"
#include <signal.h>
#include <stdio.h>
#include <unistd.h>

static volatile sig_atomic_t in_handler = 0;

static void sig_handler(int sig) {
    (void)sig;
    in_handler = 1;
    pause();
}

__attribute__((noinline))
static int leaf_pause(int trigger_sig) {
    volatile int after = 0;
    if (trigger_sig) {
        raise(SIGUSR1);
    } else {
        puts("READY");
        fflush(stdout);
        pause();
    }
    after = trigger_sig + 1;
    return after;
}

__attribute__((noinline))
static int middle_fn(int trigger_sig) {
    volatile int x = trigger_sig + 41;
    int r = leaf_pause(trigger_sig);
    return r + x;
}

__attribute__((noinline))
static int outer_fn(int trigger_sig) {
    volatile int y = trigger_sig + 7;
    int r = middle_fn(trigger_sig);
    return r + y;
}

int main(int argc, char **argv) {
    int mode = (argc > 1 && argv[1][0] == 's') ? 1 : 0;
    if (mode) {
        struct sigaction sa = {0};
        sa.sa_handler = sig_handler;
        sigaction(SIGUSR1, &sa, NULL);
    }
    if (mode) {
        puts("READY");
        fflush(stdout);
        /* spin briefly after raising inside signal handler via child sleep */
    }
    return outer_fn(mode) == 0;
}
"#,
        )
        .unwrap();

        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let ok = Command::new(&cc)
            .args([
                "-g",
                "-O2",
                "-fomit-frame-pointer",
                "-fno-optimize-sibling-calls",
                "-mbranch-protection=standard",
                "-o",
            ])
            .arg(&bin)
            .arg(&src)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        // 1. Deep 3-level `-O2 -fomit-frame-pointer` call chain.
        let mut child = Command::new(&bin)
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn cfi_test");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));

        let cache = NodeSymbolCache::new();
        let frames = crate::ptrace_aarch64::sample_process_stack(child.id(), 32, &cache)
            .expect("sample omit-frame-pointer stack");
        let names: Vec<&str> = frames.iter().map(|f| f.func.as_str()).collect();
        let _ = child.kill();
        let _ = child.wait();
        for expected in ["leaf_pause", "middle_fn", "outer_fn", "main"] {
            if !names.contains(&expected) {
                let elf = CachedElfModule::load(&bin).expect("reload cfi_test");
                let mut diag = String::new();
                if let Some((eh, parsed_hdr, bases)) = elf.eh_frame.as_ref() {
                    let sym_lp = elf.symbols.iter().find(|s| s.name == "leaf_pause");
                    if let Some(s) = sym_lp {
                        let probe = s.start_svma + 0x20;
                        let fde_res =
                            if let Some(table) = parsed_hdr.as_ref().and_then(|h| h.table()) {
                                table.fde_for_address(eh, bases, probe, EhFrame::cie_from_offset)
                            } else {
                                eh.fde_for_address(bases, probe, EhFrame::cie_from_offset)
                            };
                        match fde_res {
                            Ok(fde) => {
                                let ra = fde.cie().return_address_register();
                                let mut uctx = UnwindContext::new();
                                let row_res =
                                    fde.unwind_info_for_address(eh, bases, &mut uctx, probe);
                                diag.push_str(&format!(
                                    "probe=0x{probe:x} ra={ra:?} row={:?}",
                                    row_res.map(|r| (r.cfa().clone(), r.register(ra)))
                                ));
                            }
                            Err(e) => diag.push_str(&format!("probe=0x{probe:x} fde_err={e:?}")),
                        }
                    }
                }
                panic!(
                    "expected `{expected}` in aarch64 CFI stack, got: {names:?}\n{diag}\nframes={frames:#?}"
                );
            }
        }

        // 2. Unwind across `__kernel_rt_sigreturn`.
        let mut child_sig = Command::new(&bin)
            .arg("s")
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn cfi_test s");
        line.clear();
        BufReader::new(child_sig.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(150));

        let sig_frames = crate::ptrace_aarch64::sample_process_stack(child_sig.id(), 32, &cache)
            .expect("sample signal stack");
        let sig_names: Vec<&str> = sig_frames.iter().map(|f| f.func.as_str()).collect();
        let _ = child_sig.kill();
        let _ = child_sig.wait();
        for expected in [
            "sig_handler",
            "__kernel_rt_sigreturn",
            "leaf_pause",
            "middle_fn",
            "outer_fn",
            "main",
        ] {
            assert!(
                sig_names.contains(&expected),
                "expected `{expected}` in aarch64 signal CFI stack, got: {sig_names:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitizes_aarch64_negate_ra_state_without_corrupting_operands() {
        // Minimal little-endian .eh_frame with 1 CIE (zR, fde_ptr_enc = udata4 = 0x03) + 1 FDE:
        // - FDE initial_location intentionally contains byte `0x2d` (`0x0000_102d`).
        // - FDE instructions:
        //   * DW_CFA_advance_loc 4 (0x44)
        //   * DW_CFA_AARCH64_negate_ra_state (0x2d) -> must become 0x00
        //   * DW_CFA_def_cfa_offset 45 (0x0e, 0x2d) -> operand 0x2d must stay 0x2d!
        //   * DW_CFA_offset r30, 4 (0x9e, 0x04)
        let mut buf: Vec<u8> = Vec::new();
        // CIE body: id(4) ver(1) "zR\0"(3) code_align(1) data_align(1) ra(1) aug_len(1) R=0x03(1) def_cfa sp,0(3)
        let cie_body: [u8; 16] = [
            0, 0, 0, 0, // cie_id = 0
            1, // version = 1
            b'z', b'R', 0,    // augmentation = "zR"
            1,    // code_align = 1
            0x78, // data_align = -8 (SLEB128)
            30,   // ra_reg = x30
            1,    // aug_len = 1
            0x03, // fde_ptr_enc = DW_EH_PE_udata4
            0x0c, 31, 0, // DW_CFA_def_cfa r31, 0
        ];
        buf.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&cie_body);

        // FDE at offset 20; body_start = 24, so cie_id = 24 - 0 = 24.
        let mut fde_body: Vec<u8> = Vec::new();
        fde_body.extend_from_slice(&24u32.to_le_bytes());
        let init_loc_off_in_buf = buf.len() + 4 + fde_body.len();
        fde_body.extend_from_slice(&0x0000_102du32.to_le_bytes()); // initial_location with 0x2d!
        fde_body.extend_from_slice(&0x0000_0040u32.to_le_bytes()); // address_range
        fde_body.push(0); // FDE aug_len = 0
        let insn_negate_off_in_buf = buf.len() + 4 + fde_body.len() + 1;
        let def_cfa_operand_off_in_buf = buf.len() + 4 + fde_body.len() + 3;
        fde_body.extend_from_slice(&[
            0x44, // DW_CFA_advance_loc 4
            0x2d, // DW_CFA_AARCH64_negate_ra_state -> becomes 0x00
            0x0e, 0x2d, // DW_CFA_def_cfa_offset 45 -> operand 0x2d preserved!
            0x9e, 0x04, // DW_CFA_offset r30, 4 (cfa - 32)
            0x00, 0x00,
        ]);
        buf.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&fde_body);
        buf.extend_from_slice(&0u32.to_le_bytes()); // terminator

        sanitize_aarch64_eh_frame_pac_ops(&mut buf, RunTimeEndian::Little, 8);

        assert_eq!(buf[init_loc_off_in_buf], 0x2d, "initial_location untouched");
        assert_eq!(buf[insn_negate_off_in_buf], 0x00, "0x2d rewritten to nop");
        assert_eq!(
            buf[def_cfa_operand_off_in_buf], 0x2d,
            "operand 0x2d preserved"
        );

        let mut eh = EhFrame::from(EndianArcSlice::new(Arc::from(buf), RunTimeEndian::Little));
        eh.set_address_size(8);
        let bases = BaseAddresses::default().set_eh_frame(0);
        let mut uctx = UnwindContext::new();
        let row = eh
            .unwind_info_for_address(&bases, &mut uctx, 0x1035, EhFrame::cie_from_offset)
            .expect("sanitized .eh_frame must unwind cleanly in gimli 0.34.1");
        assert_eq!(
            *row.cfa(),
            CfaRule::RegisterAndOffset {
                register: Register(31),
                offset: 45,
            }
        );
        assert_eq!(row.register(Register(30)), Some(RegisterRule::Offset(-32)));
    }
}
