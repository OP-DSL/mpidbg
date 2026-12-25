//! Out-of-process async `GDB/MI2` driver (`--interpreter=mi2 --nx --quiet`).
//!
//! Compatible with GNU `gdb` (`8.2+` on Rocky 8), NVIDIA `cuda-gdb`, and AMD `rocgdb`.

pub mod fortran;
pub mod gpu;
pub mod parser;
pub mod select;
pub mod session;

pub use gpu::{detect_gpu_runtime, find_gpu_debugger, GpuRuntime};
pub use parser::{
    escape_mi_string, parse_mi_line, AsyncKind, MiDict, MiRecord, MiValue, ResultClass,
};
pub use select::{
    choose_gdb, parse_gdb_version_line, probe_gdb, select_gdb_for_exe, select_gdb_for_target,
    GdbCandidate, GdbChoice, MIN_GDB_MAJOR_FOR_DWARF5,
};
pub use session::{
    reset_signal_state, BreakInsertStatus, GdbAsyncEvent, GdbConfig, GdbError, GdbFlavor,
    GdbSession, LocalVar, DEFAULT_MI2_ARGS,
};
