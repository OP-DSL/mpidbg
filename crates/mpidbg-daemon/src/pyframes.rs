//! CPython frame stitching (`WI-021`, `WI-090`): reads the interpreter's frame chain out of process
//! (`/proc/<pid>/mem`, no GDB scripts, no code injected) and splices `file.py:line func` frames
//! into the native stack in place of `_PyEval_EvalFrameDefault`.
//!
//! Supported runtimes:
//! - **CPython 3.13 & 3.14 (x86_64 and aarch64, GIL and free-threaded):** reads offsets
//!   dynamically from `_PyRuntime.debug_offsets` (`cookie == "xdebugpy"`).
//! - **CPython 3.12 (x86_64):** uses verified `offsetof` constants from 3.12 internal headers.
//! - **Other versions:** logs a single one-time diagnostic warning and keeps native frames intact.

use mpidbg_protocol::StackFrameWire;
use mpidbg_unwind::dwarf_types::{mapped_modules, resolve_symbol};
use mpidbg_unwind::ProcMaps;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Once;

/// Magic cookie at offset 0 of `_PyRuntime.debug_offsets` in CPython 3.13+.
pub const DEBUG_OFFSETS_COOKIE: &[u8; 8] = b"xdebugpy";

/// Maximum CPython frames walked per thread to guard against corrupt/cyclic memory.
const MAX_FRAMES: usize = 400;

/// Byte size of `_Py_DebugOffsets` to read from `_PyRuntime` (3.13 is 584 B, 3.14.0 is 760 B;
/// reading 768 B covers both with headroom).
pub const DEBUG_OFFSETS_READ_LEN: usize = 768;

/// How to reach the innermost `_PyInterpreterFrame*` from a `PyThreadState*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameRoot {
    /// CPython 3.12: `ts->cframe->current_frame`.
    ViaCFrame {
        tstate_cframe: u64,
        cframe_current: u64,
    },
    /// CPython 3.13+: `ts->current_frame` directly.
    Direct { tstate_current_frame: u64 },
}

/// Resolved byte offsets for reading CPython runtime & frame structures from target memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyLayout {
    pub major: u8,
    pub minor: u8,
    pub runtime_interpreters_head: u64,
    pub interp_threads_head: u64,
    pub tstate_next: u64,
    pub tstate_native_id: u64,
    pub frame_root: FrameRoot,
    pub frame_code: u64,
    pub frame_previous: u64,
    pub frame_instr_ptr: u64,
    pub frame_owner: u64,
    /// First frame owner that marks an entry shim, not a Python frame: `FRAME_OWNED_BY_CSTACK` is 3 in 3.12/3.13;
    /// in 3.14 `FRAME_OWNED_BY_INTERPRETER` (3) is the shim the evaluation loop pushes at every C-stack entry and
    /// `FRAME_OWNED_BY_CSTACK` is 4. Every owner at or above this value is a shim.
    pub owned_by_cstack: u8,
    /// True in CPython 3.14+ where `f_executable` is a tagged `_PyStackRef` (`ptr = bits & !3`).
    pub executable_is_stackref: bool,
    pub code_filename: u64,
    pub code_name: u64,
    pub code_qualname: u64,
    pub code_firstline: u64,
    pub code_linetable: u64,
    pub code_adaptive: u64,
    pub bytes_ob_size: u64,
    pub bytes_ob_sval: u64,
    pub unicode_state: u64,
    pub unicode_length: u64,
    pub unicode_ascii_data: u64,
    pub unicode_compact_data: u64,
    /// Bits to shift the `PyASCIIObject.state` flags by: the free-threaded 3.14 build puts a byte (`interned`) in
    /// front of the bitfields, so kind/compact/ascii sit 6 bits higher than in the default build.
    pub unicode_state_shift: u32,
    /// Offset of `_PyInterpreterFrame.tlbc_index` and of `PyCodeObject.co_tlbc` (free-threaded 3.14 only,
    /// where a frame runs a per-thread copy of the bytecode); 0 when the build has neither.
    pub frame_tlbc_index: u64,
    pub code_tlbc: u64,
}

impl PyLayout {
    /// CPython 3.12 x86-64 offsets (generated with `offsetof` against 3.12.2 internal headers).
    pub const fn cpython_312_x86_64() -> Self {
        Self {
            major: 3,
            minor: 12,
            runtime_interpreters_head: 40,
            interp_threads_head: 72,
            tstate_next: 8,
            tstate_native_id: 144,
            frame_root: FrameRoot::ViaCFrame {
                tstate_cframe: 56,
                cframe_current: 0,
            },
            frame_code: 0,
            frame_previous: 8,
            frame_instr_ptr: 56,
            frame_owner: 70,
            owned_by_cstack: 3,
            executable_is_stackref: false,
            code_filename: 112,
            code_name: 120,
            code_qualname: 128,
            code_firstline: 68,
            code_linetable: 136,
            code_adaptive: 192,
            bytes_ob_size: 16,
            bytes_ob_sval: 32,
            unicode_state: 32,
            unicode_length: 16,
            unicode_ascii_data: 40,
            unicode_compact_data: 56,
            unicode_state_shift: 0,
            frame_tlbc_index: 0,
            code_tlbc: 0,
        }
    }
}

/// Parses CPython 3.13 or 3.14 `_Py_DebugOffsets` raw bytes (starting at `_PyRuntime + 0`).
///
/// Field word indices match upstream `Include/internal/pycore_runtime.h` (3.13) and
/// `Include/internal/pycore_debug_offsets.h` (3.14), where every field after `cookie[8]`
/// is a little-endian `uint64_t`.
pub fn parse_debug_offsets(bytes: &[u8]) -> Option<PyLayout> {
    if bytes.len() < 24 || &bytes[0..8] != DEBUG_OFFSETS_COOKIE {
        return None;
    }
    let word = |idx: usize| -> Option<u64> {
        let start = idx * 8;
        let slice = bytes.get(start..start + 8)?;
        Some(u64::from_le_bytes(slice.try_into().ok()?))
    };

    let version = word(1)?;
    let major = ((version >> 24) & 0xff) as u8;
    let minor = ((version >> 16) & 0xff) as u8;
    if major != 3 {
        return None;
    }

    match minor {
        13 => {
            // Word indices for CPython 3.13 `_Py_DebugOffsets`:
            // 0: cookie, 1: version, 2: free_threaded
            // runtime_state (3..6): size(3), finalizing(4), interpreters_head(5)
            // interpreter_state (6..19): size(6), id(7), next(8), threads_head(9), ...
            // thread_state (19..28): size(19), prev(20), next(21), interp(22),
            //   current_frame(23), thread_id(24), native_thread_id(25), datastack_chunk(26), status(27)
            // interpreter_frame (28..34): size(28), previous(29), executable(30),
            //   instr_ptr(31), localsplus(32), owner(33)
            // code_object (34..44): size(34), filename(35), name(36), qualname(37),
            //   linetable(38), firstlineno(39), argcount(40), localsplusnames(41),
            //   localspluskinds(42), co_code_adaptive(43)
            // pyobject (44..46), type_object (46..50), tuple_object (50..53),
            // list_object (53..56), dict_object (56..59), float_object (59..61),
            // long_object (61..64)
            // bytes_object (64..67): size(64), ob_size(65), ob_sval(66)
            // unicode_object (67..71): size(67), state(68), length(69), asciiobject_size(70)
            Some(PyLayout {
                major,
                minor,
                runtime_interpreters_head: word(5)?,
                interp_threads_head: word(9)?,
                tstate_next: word(21)?,
                tstate_native_id: word(25)?,
                frame_root: FrameRoot::Direct {
                    tstate_current_frame: word(23)?,
                },
                frame_previous: word(29)?,
                frame_code: word(30)?,
                frame_instr_ptr: word(31)?,
                frame_owner: word(33)?,
                owned_by_cstack: 3,
                executable_is_stackref: false,
                code_filename: word(35)?,
                code_name: word(36)?,
                code_qualname: word(37)?,
                code_linetable: word(38)?,
                code_firstline: word(39)?,
                code_adaptive: word(43)?,
                bytes_ob_size: word(65)?,
                bytes_ob_sval: word(66)?,
                // `unicode_object.size` is sizeof(PyUnicodeObject); the data of a compact non-ASCII string starts
                // at sizeof(PyCompactUnicodeObject) = sizeof(PyASCIIObject) (word 70) + utf8_length + utf8.
                unicode_compact_data: word(70)?.checked_add(16)?,
                unicode_state: word(68)?,
                unicode_length: word(69)?,
                unicode_ascii_data: word(70)?,
                unicode_state_shift: 0,
                frame_tlbc_index: 0,
                code_tlbc: 0,
            })
        }
        14 => {
            // The layout of 3.14 alphas and betas differs (a7 and b1 have 89 words): only release candidates and
            // final releases (PY_VERSION_HEX release level 0xC and 0xF) are read.
            if ((version >> 4) & 0xf) < 0xc {
                return None;
            }
            // Word indices for CPython 3.14 `_Py_DebugOffsets`:
            // 0: cookie, 1: version, 2: free_threaded
            // runtime_state (3..6): size(3), finalizing(4), interpreters_head(5)
            // interpreter_state (6..22): size(6), id(7), next(8), threads_head(9),
            //   threads_main(10), gc(11), ..., tlbc_generation(21)
            // thread_state (22..31): size(22), prev(23), next(24), interp(25),
            //   current_frame(26), thread_id(27), native_thread_id(28), datastack_chunk(29), status(30)
            // interpreter_frame (31..39): size(31), previous(32), executable(33),
            //   instr_ptr(34), localsplus(35), owner(36), stackpointer(37), tlbc_index(38)
            // code_object (39..50): size(39), filename(40), name(41), qualname(42),
            //   linetable(43), firstlineno(44), argcount(45), localsplusnames(46),
            //   localspluskinds(47), co_code_adaptive(48), co_tlbc(49)
            // pyobject (50..52), type_object (52..56), tuple_object (56..59),
            // list_object (59..62), set_object (62..66), dict_object (66..69),
            // float_object (69..71), long_object (71..74)
            // bytes_object (74..77): size(74), ob_size(75), ob_sval(76)
            // unicode_object (77..81): size(77), state(78), length(79), asciiobject_size(80)
            Some(PyLayout {
                major,
                minor,
                runtime_interpreters_head: word(5)?,
                interp_threads_head: word(9)?,
                tstate_next: word(24)?,
                tstate_native_id: word(28)?,
                frame_root: FrameRoot::Direct {
                    tstate_current_frame: word(26)?,
                },
                frame_previous: word(32)?,
                frame_code: word(33)?,
                frame_instr_ptr: word(34)?,
                frame_owner: word(36)?,
                owned_by_cstack: 3,
                executable_is_stackref: true,
                code_filename: word(40)?,
                code_name: word(41)?,
                code_qualname: word(42)?,
                code_linetable: word(43)?,
                code_firstline: word(44)?,
                code_adaptive: word(48)?,
                bytes_ob_size: word(75)?,
                bytes_ob_sval: word(76)?,
                unicode_compact_data: word(80)?.checked_add(16)?,
                unicode_state: word(78)?,
                unicode_length: word(79)?,
                unicode_ascii_data: word(80)?,
                // word 2 is `free_threaded`
                unicode_state_shift: if word(2)? != 0 { 6 } else { 0 },
                frame_tlbc_index: word(38)?,
                code_tlbc: word(49)?,
            })
        }
        _ => None,
    }
}

fn log_unsupported_python_once(major: u8, minor: u8, detail: &str) -> Option<String> {
    static WARN_ONCE: Once = Once::new();
    let mut emitted = None;
    WARN_ONCE.call_once(|| {
        let msg = format!(
            "CPython {major}.{minor} frame stitching skipped on {arch} ({detail}); showing native frames only (supported: CPython 3.12 on x86_64, CPython 3.13/3.14 via _PyRuntime.debug_offsets)",
            arch = std::env::consts::ARCH
        );
        tracing::warn!(
            python = %format!("{major}.{minor}"),
            arch = std::env::consts::ARCH,
            "{msg}"
        );
        emitted = Some(msg);
    });
    emitted
}

/// `func` without the suffix an optimizer gives to split-off parts of a function (`.cold`, `.warm`, `.part.0`):
/// BOLT splits the evaluation loop of the python-build-standalone (`uv`) interpreters this way.
fn base_symbol(func: &str) -> &str {
    func.split('.').next().unwrap_or(func)
}

/// An opcode handler of CPython 3.14's tail-call interpreter (`--with-tail-call-interp`, `WI-097`).
fn is_tail_call_handler(func: &str) -> bool {
    func.starts_with("_TAIL_CALL_")
}

/// Native frames that run Python bytecode. One C-stack entry into the interpreter is one such frame, except with
/// the tail-call interpreter: there the entry runs in a `_TAIL_CALL_<OPCODE>` handler, and whether the
/// `_PyEval_EvalFrameDefault` that started it is still on the stack depends on how the compiler built it
/// (gone in the `uv` build of 3.14.10, `BUG-028`). `apply_groups` counts such a pair as one entry.
///
/// `_PyEval_EvalFrame` and `PyEval_EvalFrameEx` only call the evaluation loop: they are plumbing, not entries.
/// With debug info 3.12 shows the former as an inlined frame below every `_PyEval_EvalFrameDefault`.
pub fn is_eval_frame(func: &str) -> bool {
    is_tail_call_handler(func) || base_symbol(func) == "_PyEval_EvalFrameDefault"
}

/// CPython runtime plumbing that carries no information once Python frames are shown.
fn is_interpreter_internal(func: &str) -> bool {
    func.starts_with("_Py")
        || func.starts_with("Py")
        || func.starts_with("cfunction_vectorcall")
        || func.starts_with("method_vectorcall")
        || func.starts_with("object_vacall")
        || func.starts_with("slot_")
        || func.starts_with("vectorcall")
        || func.starts_with("pyrun_")
        || func == "run_mod"
        || func == "run_eval_code_obj"
        || func == "pymain_run_python"
        || func.starts_with("pymain_")
        || func == "Py_RunMain"
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyFrame {
    pub func: String,
    pub file: String,
    pub line: u32,
}

/// Python frames grouped per C-stack entry (innermost group first, innermost frame first).
pub type PyGroups = Vec<Vec<PyFrame>>;

/// Minimal memory-reading abstraction (implemented for `/proc/<pid>/mem` and test buffers).
pub trait ReadMem {
    fn bytes(&self, addr: u64, n: usize) -> Option<Vec<u8>>;

    fn u64(&self, addr: u64) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(addr, 8)?.try_into().ok()?))
    }

    fn u32(&self, addr: u64) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(addr, 4)?.try_into().ok()?))
    }

    fn i32(&self, addr: u64) -> Option<i32> {
        self.u32(addr).map(|v| v as i32)
    }

    fn u8(&self, addr: u64) -> Option<u8> {
        Some(self.bytes(addr, 1)?[0])
    }

    /// `str` object (compact ASCII / Latin-1 only).
    fn pystr(&self, obj: u64, layout: &PyLayout) -> Option<String> {
        if obj == 0 {
            return None;
        }
        let state = self.u32(obj + layout.unicode_state)?;
        let len = self.u64(obj + layout.unicode_length)? as usize;
        if len > 4096 {
            return None;
        }
        let sh = layout.unicode_state_shift;
        let compact = state & (1 << (5 + sh)) != 0;
        let ascii = state & (1 << (6 + sh)) != 0;
        let kind = (state >> (2 + sh)) & 7;
        if !compact {
            return None;
        }
        let data = obj
            + if ascii {
                layout.unicode_ascii_data
            } else {
                layout.unicode_compact_data
            };
        if !ascii && kind != 1 {
            return Some("?".into());
        }
        let raw = self.bytes(data, len)?;
        Some(raw.iter().map(|&b| b as char).collect())
    }

    fn pybytes(&self, obj: u64, layout: &PyLayout) -> Option<Vec<u8>> {
        if obj == 0 {
            return None;
        }
        let n = self.u64(obj + layout.bytes_ob_size)? as usize;
        if n > 1 << 20 {
            return None;
        }
        self.bytes(obj + layout.bytes_ob_sval, n)
    }
}

struct ProcMem(File);

impl ReadMem for ProcMem {
    fn bytes(&self, addr: u64, n: usize) -> Option<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.0.read_exact_at(&mut buf, addr).ok()?;
        Some(buf)
    }
}

/// Maps a 3.11+ `co_linetable` (location table) and an instruction index to a source line.
pub fn line_for_instr(firstline: i32, table: &[u8], instr: usize) -> u32 {
    let mut line = firstline as i64;
    let mut pos = 0usize;
    let mut idx = 0usize;
    let varint = |pos: &mut usize| -> Option<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = *table.get(*pos)?;
            *pos += 1;
            v |= ((b & 63) as u64) << shift;
            shift += 6;
            if b & 64 == 0 {
                return Some(v);
            }
        }
    };
    while pos < table.len() {
        let first = table[pos];
        pos += 1;
        if first & 0x80 == 0 {
            return line.max(0) as u32; // malformed
        }
        let code = (first >> 3) & 15;
        let len = (first & 7) as usize + 1;
        let delta: i64 = match code {
            15 => 0,
            14 => {
                let Some(v) = varint(&mut pos) else { break };
                let d = if v & 1 != 0 {
                    -((v >> 1) as i64)
                } else {
                    (v >> 1) as i64
                };
                for _ in 0..3 {
                    if varint(&mut pos).is_none() {
                        return line.max(0) as u32;
                    }
                }
                d
            }
            13 => {
                let Some(v) = varint(&mut pos) else { break };
                if v & 1 != 0 {
                    -((v >> 1) as i64)
                } else {
                    (v >> 1) as i64
                }
            }
            10..=12 => {
                pos += 2;
                (code - 10) as i64
            }
            _ => {
                pos += 1; // short form: same line, one column byte
                0
            }
        };
        line += delta;
        if instr < idx + len {
            // `code == 15` entries have no line info: keep the previous line.
            return line.max(0) as u32;
        }
        idx += len;
    }
    line.max(0) as u32
}

/// Resolves the active `PyLayout` for `ver` (`Py_Version`) and `_PyRuntime` address `rt`.
pub fn resolve_layout<M: ReadMem>(mem: &M, ver: u32, rt: u64) -> Option<PyLayout> {
    resolve_layout_with_notice(mem, ver, rt).0
}

/// Like [`resolve_layout`], returning a one-time user-facing notice when CPython stitching is
/// skipped for an unsupported interpreter or architecture.
pub fn resolve_layout_with_notice<M: ReadMem>(
    mem: &M,
    ver: u32,
    rt: u64,
) -> (Option<PyLayout>, Option<String>) {
    let major = ((ver >> 24) & 0xff) as u8;
    let minor = ((ver >> 16) & 0xff) as u8;
    if major == 3 && minor >= 13 {
        let raw = mem.bytes(rt, DEBUG_OFFSETS_READ_LEN);
        if let Some(layout) = raw.as_deref().and_then(parse_debug_offsets) {
            return (Some(layout), None);
        }
        return (
            None,
            log_unsupported_python_once(
                major,
                minor,
                "missing or unrecognized _PyRuntime.debug_offsets cookie/version",
            ),
        );
    }
    if major == 3 && minor == 12 {
        if cfg!(target_arch = "x86_64") {
            return (Some(PyLayout::cpython_312_x86_64()), None);
        }
        return (
            None,
            log_unsupported_python_once(
                major,
                minor,
                "CPython 3.12 hardcoded offsets are x86_64-only; upgrade to CPython 3.13+ for dynamic debug_offsets on this architecture",
            ),
        );
    }
    (
        None,
        log_unsupported_python_once(major, minor, "unsupported CPython version"),
    )
}

/// Walks the Python frame chain for `tid` given `_PyRuntime` address `rt` and resolved `layout`.
pub fn walk_python_frames<M: ReadMem>(
    mem: &M,
    rt: u64,
    tid: u32,
    layout: &PyLayout,
) -> Option<PyGroups> {
    let interp = mem.u64(rt + layout.runtime_interpreters_head)?;
    if interp == 0 {
        return None;
    }
    let mut ts = mem.u64(interp + layout.interp_threads_head)?;
    let mut found = None;
    for _ in 0..4096 {
        if ts == 0 {
            break;
        }
        if mem.u64(ts + layout.tstate_native_id)? == tid as u64 {
            found = Some(ts);
            break;
        }
        ts = mem.u64(ts + layout.tstate_next)?;
    }
    let ts = found?;
    let mut frame = match layout.frame_root {
        FrameRoot::ViaCFrame {
            tstate_cframe,
            cframe_current,
        } => {
            let cframe = mem.u64(ts + tstate_cframe)?;
            if cframe == 0 {
                return None;
            }
            mem.u64(cframe + cframe_current)?
        }
        FrameRoot::Direct {
            tstate_current_frame,
        } => mem.u64(ts + tstate_current_frame)?,
    };

    let mut groups: PyGroups = vec![Vec::new()];
    for _ in 0..MAX_FRAMES {
        if frame == 0 {
            break;
        }
        let owner = mem.u8(frame + layout.frame_owner)?;
        let previous = mem.u64(frame + layout.frame_previous)?;
        if owner >= layout.owned_by_cstack {
            // Entry shim: everything below it belongs to the next C-stack invocation.
            if groups.last().is_some_and(|g| !g.is_empty()) {
                groups.push(Vec::new());
            }
        } else {
            let raw_code = mem.u64(frame + layout.frame_code)?;
            let code = if layout.executable_is_stackref {
                raw_code & !3u64
            } else {
                raw_code
            };
            if code != 0 {
                let prev_instr = mem.u64(frame + layout.frame_instr_ptr)?;
                let file = mem
                    .pystr(mem.u64(code + layout.code_filename)?, layout)
                    .unwrap_or_else(|| "?".into());
                let func = mem
                    .pystr(mem.u64(code + layout.code_qualname)?, layout)
                    .or_else(|| mem.pystr(mem.u64(code + layout.code_name)?, layout))
                    .unwrap_or_else(|| "?".into());
                let first = mem.i32(code + layout.code_firstline)?;
                let table = mem
                    .pybytes(mem.u64(code + layout.code_linetable)?, layout)
                    .unwrap_or_default();
                let mut base = code + layout.code_adaptive;
                // Free-threaded 3.14: a frame runs the thread's own copy of the bytecode (`co_tlbc`, slot
                // `tlbc_index`) and `instr_ptr` points into it; slot 0 is the code object's own bytecode.
                if layout.frame_tlbc_index != 0 && layout.code_tlbc != 0 {
                    if let Some(idx) = mem.i32(frame + layout.frame_tlbc_index).filter(|i| *i > 0) {
                        let idx = idx as u64;
                        if let Some(arr) = mem.u64(code + layout.code_tlbc).filter(|a| *a != 0) {
                            if mem.u64(arr).is_some_and(|size| idx < size) {
                                if let Some(b) = mem.u64(arr + 8 + 8 * idx).filter(|b| *b != 0) {
                                    base = b;
                                }
                            }
                        }
                    }
                }
                let line = if prev_instr >= base {
                    line_for_instr(first, &table, ((prev_instr - base) / 2) as usize)
                } else {
                    first.max(0) as u32
                };
                groups.last_mut()?.push(PyFrame { func, file, line });
            }
        }
        frame = previous;
    }
    groups.retain(|g| !g.is_empty());
    Some(groups)
}

fn read_python(pid: u32, tid: u32) -> (Option<PyGroups>, Option<String>) {
    let Ok(maps) = ProcMaps::from_pid(pid) else {
        return (None, None);
    };
    let modules = mapped_modules(&maps);
    let Ok(file) = File::open(format!("/proc/{pid}/mem")) else {
        return (None, None);
    };
    let mem = ProcMem(file);
    let Some((ver_addr, _)) = resolve_symbol(&maps, &modules, "Py_Version") else {
        return (None, None);
    };
    let Some(ver) = mem.u32(ver_addr) else {
        return (None, None);
    };
    let Some((rt, _)) = resolve_symbol(&maps, &modules, "_PyRuntime") else {
        return (None, None);
    };
    let (layout, notice) = resolve_layout_with_notice(&mem, ver, rt);
    let Some(layout) = layout else {
        return (None, notice);
    };
    (walk_python_frames(&mem, rt, tid, &layout), None)
}

/// Replaces each interpreter entry (see `is_eval_frame`) of one thread's native `frames` (innermost
/// first) with the matching Python frames, and hides CPython plumbing between them.
/// Returns a one-time notice when CPython stitching is skipped for an unsupported interpreter.
pub fn stitch(pid: u32, tid: u32, frames: &mut Vec<StackFrameWire>) -> Option<String> {
    if !frames.iter().any(|f| is_eval_frame(&f.func)) {
        return None;
    }
    let (groups, notice) = read_python(pid, tid);
    if let Some(groups) = groups {
        apply_groups(frames, groups);
    }
    notice
}

pub fn apply_groups(frames: &mut Vec<StackFrameWire>, groups: PyGroups) {
    let mut groups = groups.into_iter();
    let mut out: Vec<StackFrameWire> = Vec::with_capacity(frames.len());
    let mut callee_is_handler = false;
    for f in frames.drain(..) {
        let handler = is_tail_call_handler(&f.func);
        // The evaluation loop directly below a tail-call handler is the same entry, already replaced (`BUG-028`).
        // Taking another group for it would shift every outer entry's Python frames by one.
        let same_entry = callee_is_handler && !handler && is_eval_frame(&f.func);
        callee_is_handler = handler;
        if same_entry {
            continue;
        }
        if is_eval_frame(&f.func) {
            match groups.next() {
                Some(g) => {
                    for pf in g {
                        let base = pf.file.rsplit('/').next().unwrap_or(&pf.file).to_string();
                        out.push(StackFrameWire {
                            level: 0,
                            addr: 0,
                            func: pf.func,
                            file: Some(base),
                            fullname: Some(pf.file),
                            line: Some(pf.line),
                        });
                    }
                }
                None => out.push(f),
            }
        } else if !is_interpreter_internal(&f.func) {
            out.push(f);
        }
    }
    for (i, f) in out.iter_mut().enumerate() {
        f.level = i as u32;
    }
    *frames = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BufMem {
        base: u64,
        data: Vec<u8>,
    }

    impl BufMem {
        fn new(base: u64, size: usize) -> Self {
            Self {
                base,
                data: vec![0u8; size],
            }
        }

        fn write_bytes(&mut self, addr: u64, src: &[u8]) {
            let off = (addr - self.base) as usize;
            self.data[off..off + src.len()].copy_from_slice(src);
        }

        fn write_u64(&mut self, addr: u64, val: u64) {
            self.write_bytes(addr, &val.to_le_bytes());
        }

        fn write_u32(&mut self, addr: u64, val: u32) {
            self.write_bytes(addr, &val.to_le_bytes());
        }

        fn write_u8(&mut self, addr: u64, val: u8) {
            self.write_bytes(addr, &[val]);
        }

        fn write_ascii_str(&mut self, addr: u64, layout: &PyLayout, s: &str) {
            // compact=1 (bit 5), ascii=1 (bit 6), kind=1 (bits 2..5); a free-threaded 3.14 build has the
            // `interned` byte in front of the bitfields, which moves them up by `unicode_state_shift`
            let state: u32 = ((1 << 5) | (1 << 6) | (1 << 2)) << layout.unicode_state_shift;
            self.write_u32(addr + layout.unicode_state, state);
            self.write_u64(addr + layout.unicode_length, s.len() as u64);
            self.write_bytes(addr + layout.unicode_ascii_data, s.as_bytes());
        }

        /// A compact Latin-1 (non-ASCII) `str`: its data follows the compact-object header, not the ASCII one.
        fn write_latin1_str(&mut self, addr: u64, layout: &PyLayout, bytes: &[u8]) {
            let state: u32 = ((1 << 5) | (1 << 2)) << layout.unicode_state_shift;
            self.write_u32(addr + layout.unicode_state, state);
            self.write_u64(addr + layout.unicode_length, bytes.len() as u64);
            self.write_bytes(addr + layout.unicode_compact_data, bytes);
        }

        fn write_pybytes(&mut self, addr: u64, layout: &PyLayout, b: &[u8]) {
            self.write_u64(addr + layout.bytes_ob_size, b.len() as u64);
            self.write_bytes(addr + layout.bytes_ob_sval, b);
        }
    }

    impl ReadMem for BufMem {
        fn bytes(&self, addr: u64, n: usize) -> Option<Vec<u8>> {
            let off = addr.checked_sub(self.base)? as usize;
            Some(self.data.get(off..off + n)?.to_vec())
        }
    }

    fn nf(func: &str) -> StackFrameWire {
        StackFrameWire {
            level: 0,
            addr: 1,
            func: func.into(),
            file: None,
            fullname: None,
            line: None,
        }
    }

    #[test]
    fn linetable_decodes_short_one_line_and_long_forms() {
        // entry0: short form (code 0), 1 unit; entry1: one-line form (code 11 => +1), 2 units;
        // entry2: no-column (code 13) delta +3 (varint 6), 1 unit.
        let t = [
            0x80,
            0x00,
            0x80 | (11 << 3) | 1,
            0x00,
            0x00,
            0x80 | (13 << 3),
            6,
        ];
        assert_eq!(line_for_instr(10, &t, 0), 10);
        assert_eq!(line_for_instr(10, &t, 1), 11);
        assert_eq!(line_for_instr(10, &t, 2), 11);
        assert_eq!(line_for_instr(10, &t, 3), 14);
    }

    #[test]
    fn stitches_python_frames_in_place_of_eval_frames_and_hides_plumbing() {
        let mut frames: Vec<StackFrameWire> = [
            "MPI_Allreduce",
            "c_kernel",
            "cfunction_vectorcall_NOARGS",
            "_PyEval_EvalFrameDefault",
            "_PyEval_Vector",
            "PyEval_EvalCode",
            "pymain_run_python",
            "main",
        ]
        .iter()
        .map(|n| nf(n))
        .collect();
        let g = vec![vec![
            PyFrame {
                func: "step".into(),
                file: "/home/u/script.py".into(),
                line: 12,
            },
            PyFrame {
                func: "<module>".into(),
                file: "/home/u/script.py".into(),
                line: 20,
            },
        ]];
        apply_groups(&mut frames, g);
        let names: Vec<_> = frames.iter().map(|f| f.func.as_str()).collect();
        assert_eq!(
            names,
            ["MPI_Allreduce", "c_kernel", "step", "<module>", "main"]
        );
        assert_eq!(frames[2].file.as_deref(), Some("script.py"));
        assert_eq!(frames[2].line, Some(12));
        assert_eq!(frames[4].level, 4);
    }

    #[test]
    fn wi090_parses_cpython_313_debug_offsets_and_walks_frames() {
        let base = 0x10_0000u64;
        let mut mem = BufMem::new(base, 0x4000);
        let rt = base;

        // Populate synthetic CPython 3.13 `_Py_DebugOffsets` at `_PyRuntime + 0`.
        let set_word = |m: &mut BufMem, idx: usize, v: u64| m.write_u64(rt + (idx as u64) * 8, v);
        mem.write_bytes(rt, DEBUG_OFFSETS_COOKIE);
        set_word(&mut mem, 1, 0x030d_02f0); // 3.13.2 final
        set_word(&mut mem, 2, 0); // GIL build
        set_word(&mut mem, 5, 0x300); // runtime.interpreters_head
        set_word(&mut mem, 9, 0x40); // interp.threads_head
        set_word(&mut mem, 21, 0x10); // tstate.next
        set_word(&mut mem, 23, 0x38); // tstate.current_frame
        set_word(&mut mem, 25, 0x90); // tstate.native_thread_id
        set_word(&mut mem, 29, 0x08); // frame.previous
        set_word(&mut mem, 30, 0x00); // frame.executable
        set_word(&mut mem, 31, 0x30); // frame.instr_ptr
        set_word(&mut mem, 33, 0x46); // frame.owner
        set_word(&mut mem, 35, 0x70); // code.filename
        set_word(&mut mem, 36, 0x78); // code.name
        set_word(&mut mem, 37, 0x80); // code.qualname
        set_word(&mut mem, 38, 0x88); // code.linetable
        set_word(&mut mem, 39, 0x44); // code.firstlineno
        set_word(&mut mem, 43, 0xc0); // code.co_code_adaptive
        set_word(&mut mem, 65, 0x10); // bytes.ob_size
        set_word(&mut mem, 66, 0x20); // bytes.ob_sval
        set_word(&mut mem, 67, 0x40); // unicode.size = sizeof(PyUnicodeObject): NOT the data offset
        set_word(&mut mem, 68, 0x20); // unicode.state
        set_word(&mut mem, 69, 0x10); // unicode.length
        set_word(&mut mem, 70, 0x28); // unicode.asciiobject_size

        let layout = resolve_layout(&mem, 0x030d_02f0, rt).expect("3.13 layout parsed");
        assert_eq!((layout.major, layout.minor), (3, 13));
        assert_eq!(
            layout.frame_root,
            FrameRoot::Direct {
                tstate_current_frame: 0x38
            }
        );
        // compact non-ASCII data starts at asciiobject_size + utf8_length + utf8 (16 bytes)
        assert_eq!(layout.unicode_compact_data, 0x28 + 16);
        assert_eq!(layout.unicode_state_shift, 0);
        let s_latin = base + 0x2400;
        mem.write_latin1_str(s_latin, &layout, &[0x63, 0xe9]); // "cé"
        assert_eq!(mem.pystr(s_latin, &layout).as_deref(), Some("c\u{e9}"));

        // Build interpreter -> thread (tid=4242) -> frame1 -> cstack_shim -> frame0.
        let interp = base + 0x1000;
        let tstate = base + 0x1200;
        let f_inner = base + 0x1400;
        let f_shim = base + 0x1500;
        let f_outer = base + 0x1600;
        let code_inner = base + 0x1800;
        let code_outer = base + 0x1a00;
        let s_file = base + 0x2000;
        let s_inner = base + 0x2100;
        let s_outer = base + 0x2200;
        let b_lt = base + 0x2300;

        mem.write_u64(rt + layout.runtime_interpreters_head, interp);
        mem.write_u64(interp + layout.interp_threads_head, tstate);
        mem.write_u64(tstate + layout.tstate_native_id, 4242);
        mem.write_u64(tstate + 0x38, f_inner);

        mem.write_ascii_str(s_file, &layout, "/cluster/sim.py");
        mem.write_ascii_str(s_inner, &layout, "Solver.step");
        mem.write_ascii_str(s_outer, &layout, "<module>");
        // linetable: entry0 (+0, 1 unit), entry1 (+1, 2 units) => instr 1 is firstline + 1
        mem.write_pybytes(b_lt, &layout, &[0x80, 0x00, 0x80 | (11 << 3) | 1, 0, 0]);

        mem.write_u64(code_inner + layout.code_filename, s_file);
        mem.write_u64(code_inner + layout.code_qualname, s_inner);
        mem.write_u32(code_inner + layout.code_firstline, 40);
        mem.write_u64(code_inner + layout.code_linetable, b_lt);

        mem.write_u64(code_outer + layout.code_filename, s_file);
        mem.write_u64(code_outer + layout.code_qualname, s_outer);
        mem.write_u32(code_outer + layout.code_firstline, 100);
        mem.write_u64(code_outer + layout.code_linetable, b_lt);

        mem.write_u8(f_inner + layout.frame_owner, 0);
        mem.write_u64(f_inner + layout.frame_previous, f_shim);
        mem.write_u64(f_inner + layout.frame_code, code_inner);
        mem.write_u64(
            f_inner + layout.frame_instr_ptr,
            code_inner + layout.code_adaptive + 2, // instr index 1 => line 41
        );

        mem.write_u8(f_shim + layout.frame_owner, layout.owned_by_cstack);
        mem.write_u64(f_shim + layout.frame_previous, f_outer);

        mem.write_u8(f_outer + layout.frame_owner, 0);
        mem.write_u64(f_outer + layout.frame_previous, 0);
        mem.write_u64(f_outer + layout.frame_code, code_outer);
        mem.write_u64(
            f_outer + layout.frame_instr_ptr,
            code_outer + layout.code_adaptive, // instr index 0 => line 100
        );

        let groups = walk_python_frames(&mem, rt, 4242, &layout).expect("groups walked");
        assert_eq!(
            groups,
            vec![
                vec![PyFrame {
                    func: "Solver.step".into(),
                    file: "/cluster/sim.py".into(),
                    line: 41,
                }],
                vec![PyFrame {
                    func: "<module>".into(),
                    file: "/cluster/sim.py".into(),
                    line: 100,
                }],
            ]
        );
    }

    #[test]
    fn wi090_parses_cpython_314_debug_offsets_with_tagged_stackref_and_rejects_bad_cookie() {
        let base = 0x20_0000u64;
        let mut mem = BufMem::new(base, 0x4000);
        let rt = base;

        // Invalid cookie returns None cleanly.
        mem.write_bytes(rt, b"notpydbg");
        assert!(resolve_layout(&mem, 0x030e_00f0, rt).is_none());

        // Unsupported CPython 3.11 returns None cleanly.
        assert!(resolve_layout(&mem, 0x030b_09f0, rt).is_none());

        // Valid CPython 3.14 `_Py_DebugOffsets` with tagged `_PyStackRef` executable pointer.
        let set_word = |m: &mut BufMem, idx: usize, v: u64| m.write_u64(rt + (idx as u64) * 8, v);
        mem.write_bytes(rt, DEBUG_OFFSETS_COOKIE);
        set_word(&mut mem, 1, 0x030e_00f0); // 3.14.0
        set_word(&mut mem, 2, 1); // free-threaded build
        set_word(&mut mem, 5, 0x320); // runtime.interpreters_head
        set_word(&mut mem, 9, 0x48); // interp.threads_head
        set_word(&mut mem, 24, 0x10); // tstate.next
        set_word(&mut mem, 26, 0x40); // tstate.current_frame
        set_word(&mut mem, 28, 0x98); // tstate.native_thread_id
        set_word(&mut mem, 32, 0x08); // frame.previous
        set_word(&mut mem, 33, 0x00); // frame.executable
        set_word(&mut mem, 34, 0x30); // frame.instr_ptr
        set_word(&mut mem, 36, 0x46); // frame.owner
        set_word(&mut mem, 40, 0x70); // code.filename
        set_word(&mut mem, 41, 0x78); // code.name
        set_word(&mut mem, 42, 0x80); // code.qualname
        set_word(&mut mem, 43, 0x88); // code.linetable
        set_word(&mut mem, 44, 0x44); // code.firstlineno
        set_word(&mut mem, 48, 0xc0); // code.co_code_adaptive
        set_word(&mut mem, 75, 0x10); // bytes.ob_size
        set_word(&mut mem, 76, 0x20); // bytes.ob_sval
        set_word(&mut mem, 38, 0x4c); // frame.tlbc_index (free-threaded)
        set_word(&mut mem, 49, 0xb0); // code.co_tlbc (free-threaded)
        set_word(&mut mem, 77, 0x50); // unicode.size = sizeof(PyUnicodeObject) in a free-threaded build
        set_word(&mut mem, 78, 0x20); // unicode.state
        set_word(&mut mem, 79, 0x10); // unicode.length
        set_word(&mut mem, 80, 0x28); // unicode.asciiobject_size

        let layout = resolve_layout(&mem, 0x030e_00f0, rt).expect("3.14 layout parsed");
        assert!(layout.executable_is_stackref);
        // the entry shim of 3.14 is FRAME_OWNED_BY_INTERPRETER (3); FRAME_OWNED_BY_CSTACK (4) is above it
        assert_eq!(layout.owned_by_cstack, 3);
        // free-threaded build: the string flags sit 6 bits higher, and per-thread bytecode is used
        assert_eq!(layout.unicode_state_shift, 6);
        assert_eq!((layout.frame_tlbc_index, layout.code_tlbc), (0x4c, 0xb0));
        assert_eq!(layout.unicode_compact_data, 0x28 + 16);

        let interp = base + 0x1000;
        let tstate = base + 0x1200;
        let f_interp_sentinel = base + 0x1300;
        let f_user = base + 0x1400;
        let f_shim = base + 0x1500;
        let f_outer = base + 0x1600;
        let code = base + 0x1800;
        let s_file = base + 0x2000;
        let s_fn = base + 0x2100;
        let b_lt = base + 0x2300;
        let tlbc_arr = base + 0x2400;
        let tlbc_bytes = base + 0x2800;

        mem.write_u64(rt + layout.runtime_interpreters_head, interp);
        mem.write_u64(interp + layout.interp_threads_head, tstate);
        mem.write_u64(tstate + layout.tstate_native_id, 99);
        mem.write_u64(tstate + 0x40, f_interp_sentinel);

        // Sentinel owner=3 is skipped cleanly.
        mem.write_u8(f_interp_sentinel + layout.frame_owner, 3);
        mem.write_u64(f_interp_sentinel + layout.frame_previous, f_user);

        mem.write_ascii_str(s_file, &layout, "/app/run.py");
        mem.write_ascii_str(s_fn, &layout, "main");
        mem.write_u64(code + layout.code_filename, s_file);
        mem.write_u64(code + layout.code_qualname, s_fn);
        mem.write_u32(code + layout.code_firstline, 17);
        // lines: instr 0 -> 17, instrs 1-2 -> 18, instr 3 and beyond -> 21 (3 entries, the last is the fallback)
        mem.write_pybytes(
            b_lt,
            &layout,
            &[0x80, 0x00, 0x80 | (11 << 3) | 1, 0, 0, 0x80 | (13 << 3), 6],
        );
        mem.write_u64(code + layout.code_linetable, b_lt);
        // per-thread bytecode: slot 1 of `co_tlbc` is where this frame's `instr_ptr` points
        mem.write_u64(code + layout.code_tlbc, tlbc_arr);
        mem.write_u64(tlbc_arr, 2);
        mem.write_u64(tlbc_arr + 8, 0);
        mem.write_u64(tlbc_arr + 16, tlbc_bytes);

        // f_user runs a thread-local copy of the bytecode (instr index 1 -> line 18); below it an entry shim
        // (owner 3, as 3.14's evaluation loop pushes) separates it from the frame of the outer C-stack entry.
        mem.write_u8(f_user + layout.frame_owner, 0);
        mem.write_u64(f_user + layout.frame_previous, f_shim);
        // Set Py_TAG_DEFERRED (bit 0) to verify stackref unmasking!
        mem.write_u64(f_user + layout.frame_code, code | 1);
        mem.write_u64(f_user + layout.frame_instr_ptr, tlbc_bytes + 2);
        mem.write_u32(f_user + layout.frame_tlbc_index, 1);

        mem.write_u8(f_shim + layout.frame_owner, 3);
        mem.write_u64(f_shim + layout.frame_previous, f_outer);

        mem.write_u8(f_outer + layout.frame_owner, 0);
        mem.write_u64(f_outer + layout.frame_previous, 0);
        mem.write_u64(f_outer + layout.frame_code, code | 1);
        mem.write_u64(
            f_outer + layout.frame_instr_ptr,
            code + layout.code_adaptive,
        );

        let groups = walk_python_frames(&mem, rt, 99, &layout).expect("3.14 groups");
        assert_eq!(
            groups,
            vec![
                vec![PyFrame {
                    func: "main".into(),
                    file: "/app/run.py".into(),
                    line: 18,
                }],
                vec![PyFrame {
                    func: "main".into(),
                    file: "/app/run.py".into(),
                    line: 17,
                }],
            ],
            "the owner-3 shim must split the C-stack groups, and the per-thread bytecode must be used"
        );

        // alphas and betas of 3.14 have a different layout: not read
        set_word(&mut mem, 1, 0x030e_00b1);
        assert!(resolve_layout(&mem, 0x030e_00b1, rt).is_none());
    }

    #[test]
    fn wi097_tail_call_interpreter_frame_is_stitched() {
        assert!(is_eval_frame("_TAIL_CALL_CALL"));
        assert!(is_eval_frame("_TAIL_CALL_CALL_NO_KW"));
        assert!(!is_eval_frame("c_kernel"));

        let mut frames = vec![
            StackFrameWire {
                level: 0,
                addr: 0x1000,
                func: "c_kernel".into(),
                file: Some("cext.c".into()),
                fullname: None,
                line: Some(9),
            },
            StackFrameWire {
                level: 1,
                addr: 0x2000,
                func: "_TAIL_CALL_CALL".into(),
                file: None,
                fullname: None,
                line: None,
            },
            StackFrameWire {
                level: 2,
                addr: 0x3000,
                func: "_PyEval_Vector".into(),
                file: None,
                fullname: None,
                line: None,
            },
            StackFrameWire {
                level: 3,
                addr: 0x4000,
                func: "main".into(),
                file: None,
                fullname: None,
                line: None,
            },
        ];
        apply_groups(
            &mut frames,
            vec![vec![
                PyFrame {
                    func: "Solver.step".into(),
                    file: "/app/script.py".into(),
                    line: 11,
                },
                PyFrame {
                    func: "<module>".into(),
                    file: "/app/script.py".into(),
                    line: 21,
                },
            ]],
        );
        let funcs: Vec<&str> = frames.iter().map(|f| f.func.as_str()).collect();
        assert_eq!(funcs, vec!["c_kernel", "Solver.step", "<module>", "main"]);
    }

    /// Two entries (`sorted` calls back into Python) stitched into native frames `native`.
    fn stitch_two_entries(native: &[&str]) -> Vec<String> {
        let py = |func: &str, line| PyFrame {
            func: func.into(),
            file: "/app/nested.py".into(),
            line,
        };
        let mut frames: Vec<StackFrameWire> = native.iter().map(|n| nf(n)).collect();
        apply_groups(
            &mut frames,
            vec![
                vec![py("Key.__lt__", 5)],
                vec![py("run", 9), py("<module>", 12)],
            ],
        );
        frames.into_iter().map(|f| f.func).collect()
    }

    const TWO_ENTRIES: [&str; 6] = [
        "time_sleep",
        "Key.__lt__",
        "builtin_sorted",
        "run",
        "<module>",
        "main",
    ];

    #[test]
    fn bug028_handler_and_its_eval_loop_are_one_entry() {
        // the evaluation loop stays on the stack below its handler (3.14.11)
        assert_eq!(
            stitch_two_entries(&[
                "time_sleep",
                "_TAIL_CALL_CALL",
                "_PyEval_EvalFrameDefault",
                "slot_tp_richcompare",
                "builtin_sorted",
                "_TAIL_CALL_CALL",
                "_PyEval_EvalFrameDefault",
                "PyEval_EvalCode",
                "main",
            ]),
            TWO_ENTRIES
        );
        // the evaluation loop is gone (3.14.10)
        assert_eq!(
            stitch_two_entries(&[
                "time_sleep",
                "_TAIL_CALL_CALL",
                "slot_tp_richcompare",
                "builtin_sorted",
                "_TAIL_CALL_CALL",
                "_PyEval_Vector",
                "main",
            ]),
            TWO_ENTRIES
        );
    }

    #[test]
    fn bug028_inlined_wrapper_is_not_an_entry() {
        // CPython 3.12 with debug info
        assert_eq!(
            stitch_two_entries(&[
                "time_sleep",
                "_PyEval_EvalFrameDefault",
                "_PyEval_EvalFrame",
                "_PyEval_Vector",
                "slot_tp_richcompare",
                "builtin_sorted",
                "_PyEval_EvalFrameDefault",
                "PyEval_EvalCode",
                "main",
            ]),
            TWO_ENTRIES
        );
    }

    #[test]
    fn bug028_split_eval_loop_is_an_entry() {
        assert!(is_eval_frame("_PyEval_EvalFrameDefault.warm"));
        assert!(is_eval_frame("_PyEval_EvalFrameDefault.cold"));
        assert!(!is_eval_frame("_PyEval_EvalFrameDefaultX"));
        assert_eq!(
            stitch_two_entries(&[
                "time_sleep",
                "_PyEval_EvalFrameDefault.warm",
                "slot_tp_richcompare",
                "builtin_sorted",
                "_PyEval_EvalFrameDefault",
                "main",
            ]),
            TWO_ENTRIES
        );
    }

    #[test]
    fn bug028_adjacent_eval_loops_stay_separate_entries() {
        // without a handler, two adjacent evaluation loops are two entries (`_PyEval_Vector` inlined)
        assert_eq!(
            stitch_two_entries(&[
                "time_sleep",
                "_PyEval_EvalFrameDefault",
                "builtin_sorted",
                "_PyEval_EvalFrameDefault",
                "main",
            ]),
            TWO_ENTRIES
        );
        assert_eq!(
            stitch_two_entries(&["_TAIL_CALL_CALL", "_TAIL_CALL_CALL", "main"]),
            ["Key.__lt__", "run", "<module>", "main"]
        );
        assert_eq!(
            stitch_two_entries(&[
                "_PyEval_EvalFrameDefault",
                "_PyEval_EvalFrameDefault",
                "main"
            ]),
            ["Key.__lt__", "run", "<module>", "main"]
        );
    }
}
