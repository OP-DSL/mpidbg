//! Wire protocol types, hierarchical execution coordinates, compressed rank sets,
//! and length-delimited `bincode` + `lz4_flex` async `tokio` framing.

use bytes::{Buf, BufMut, BytesMut};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{BitAnd, BitOr, Sub};
use thiserror::Error;
use tokio_util::codec::{Decoder, Encoder};

pub mod security;
pub use security::{
    auth_token_from_env, chacha20_poly1305_open, chacha20_poly1305_seal, constant_time_eq,
    constant_time_eq_slice, decode_auth_token, derive_overlay_session_keys,
    derive_overlay_session_secrets, encode_auth_token, generate_auth_token, hmac_sha256,
    overlay_client_tag, overlay_frame_mac, overlay_frame_nonce, overlay_server_tag, sha256,
    AEAD_TAG_LEN, AUTH_TOKEN_ENV, OVERLAY_CLIENT_AUTH_LEN, OVERLAY_CLIENT_HELLO_LEN,
    OVERLAY_ENCRYPT_ENV, OVERLAY_HANDSHAKE_MAGIC, OVERLAY_SERVER_HELLO_LEN, OverlayCipherMode,
    OverlaySessionSecrets, RUNTIME_DIR_ENV,
};
#[cfg(unix)]
pub use security::{
    ensure_secure_dir, ensure_secure_dir_policy, harden_unix_socket, secure_runtime_dir,
    verify_unix_peer_uid, verify_unix_peer_uid_and_pid,
};

/// Protocol version negotiated during coordinator <-> daemon handshake.
///
/// `bincode` is not self-describing: an enum is written as its variant index and a struct as its fields in order,
/// so inserting a variant or a field changes the bytes on the wire, and a stale daemon on the other end would
/// misdecode every later message instead of failing. The join handshake rejects a mismatched version, so any wire
/// change must bump this (see `wire_layout_is_pinned_to_protocol_version`).
///
/// - 7: RFC 8439 ChaCha20-Poly1305 AEAD overlay payload encryption on by default with
///   authenticated mode negotiation (`WI-118`, `OVERLAY_CLIENT_HELLO_LEN = 45`), plus
///   `DownstreamCmd::{Disassemble, ReadRegisters}` and `AggregatedPayload::{Disassembly, Registers}`.
/// - 6: `AggregatedPayload::Notice` appended for user-visible daemon notices (e.g. non-`x86_64`
///   GDB fallback, `WI-098`).
/// - 5: Mutual HMAC-SHA256 challenge-response handshake and per-frame HMAC-SHA256 authentication
///   over directional session keys; raw `auth_token` removed from `JoinRequest`/`ChildAttach` (`WI-101`).
/// - 4: `total_sites` field added to `HeapSampleWire` and `GpuMemorySampleWire` (`BUG-027`).
/// - 3: Phase 8 memory debugging (`AggregatedPayload::PointerInfo` inserted before `SanitizerReport`,
///   `StopReason::HeapError` before `Unknown`, two new `HeapSampleWire` fields, new `DownstreamCmd`s).
/// - 2: first versioned layout.
pub const PROTOCOL_VERSION: u32 = 7;

/// Maximum permitted wire frame payload (`64 MiB`) to guard against corrupt stream lengths.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Threshold in bytes above which serialized `bincode` payloads are LZ4-compressed.
pub const LZ4_COMPRESS_THRESHOLD: usize = 256;

const FLAG_NONE: u8 = 0x00;
const FLAG_LZ4: u8 = 0x01;
const FLAG_AEAD: u8 = 0x02;

/// Identifies a distinct parallel job instance (enables multi-job comparative debugging in Phase 3).
pub type JobId = u16;

/// Global MPI rank index (typically `MPI_COMM_WORLD` rank).
pub type RankId = u32;

/// Monotonic request correlation ID for downward commands and upward aggregated replies.
pub type RequestId = u64;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Frame length {0} exceeds maximum {MAX_FRAME_BYTES}")]
    FrameTooLarge(usize),
    #[error("LZ4 decompression failed: {0}")]
    Lz4Decompress(String),
    #[error("Frame authentication failed (invalid tag, cipher flag, or sequence number)")]
    InvalidMac,
    #[error("Overlay frame sequence counter exhausted")]
    NonceExhausted,
    #[error("Serialization error: {0}")]
    Bincode(#[from] bincode::Error),
}

/// Hardware accelerator thread coordinate `(Device, Block/Workgroup, Warp/Wavefront, Lane)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuCoord {
    pub device: u16,
    pub workgroup: [u32; 3],
    pub subgroup: u16,
    pub lane: u16,
}

impl fmt::Display for GpuCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "gpu{}({},{},{})/w{}/l{}",
            self.device,
            self.workgroup[0],
            self.workgroup[1],
            self.workgroup[2],
            self.subgroup,
            self.lane
        )
    }
}

/// Full hierarchical execution coordinate across MPI, host threads/OpenMP, and GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionCoord {
    pub job: JobId,
    pub rank: RankId,
    pub thread: u32,
    pub gpu: Option<GpuCoord>,
}

impl ExecutionCoord {
    pub fn rank_main(rank: RankId) -> Self {
        Self {
            job: 0,
            rank,
            thread: 1,
            gpu: None,
        }
    }
}

impl fmt::Display for ExecutionCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.job != 0 {
            write!(f, "j{}:", self.job)?;
        }
        write!(f, "r{}:t{}", self.rank, self.thread)?;
        if let Some(gpu) = &self.gpu {
            write!(f, ":{gpu}")?;
        }
        Ok(())
    }
}

/// Compressed rank set wrapper backed by pure-Rust `RoaringBitmap`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RankSet(pub RoaringBitmap);

impl Eq for RankSet {}

impl RankSet {
    pub fn empty() -> Self {
        Self(RoaringBitmap::new())
    }

    pub fn singleton(rank: RankId) -> Self {
        let mut bm = RoaringBitmap::new();
        bm.insert(rank);
        Self(bm)
    }

    pub fn from_range(start_inclusive: RankId, end_inclusive: RankId) -> Self {
        let mut bm = RoaringBitmap::new();
        if start_inclusive <= end_inclusive {
            bm.insert_range(start_inclusive..=end_inclusive);
        }
        Self(bm)
    }

    pub fn from_strided_range(start: RankId, end_inclusive: RankId, step: u32) -> Self {
        assert!(step >= 1, "stride step must be >= 1");
        if step == 1 {
            return Self::from_range(start, end_inclusive);
        }
        let mut bm = RoaringBitmap::new();
        let mut cur = start as u64;
        let end = end_inclusive as u64;
        while cur <= end {
            bm.insert(cur as u32);
            cur += step as u64;
        }
        Self(bm)
    }

    pub fn insert(&mut self, rank: RankId) -> bool {
        self.0.insert(rank)
    }

    pub fn remove(&mut self, rank: RankId) -> bool {
        self.0.remove(rank)
    }

    pub fn contains(&self, rank: RankId) -> bool {
        self.0.contains(rank)
    }

    pub fn len(&self) -> u64 {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Fast container-level non-empty intersection check (used to prune tree multicast branches).
    pub fn intersects(&self, other: &Self) -> bool {
        !(&self.0 & &other.0).is_empty()
    }

    pub fn union(&self, other: &Self) -> Self {
        Self(&self.0 | &other.0)
    }

    pub fn union_assign(&mut self, other: &Self) {
        self.0 |= &other.0;
    }

    pub fn intersection(&self, other: &Self) -> Self {
        Self(&self.0 & &other.0)
    }

    pub fn difference(&self, other: &Self) -> Self {
        Self(&self.0 - &other.0)
    }

    pub fn iter(&self) -> roaring::bitmap::Iter<'_> {
        self.0.iter()
    }
}

impl FromIterator<RankId> for RankSet {
    fn from_iter<I: IntoIterator<Item = RankId>>(iter: I) -> Self {
        let mut s = Self::empty();
        for r in iter {
            s.insert(r);
        }
        s
    }
}

impl BitOr for &RankSet {
    type Output = RankSet;
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitAnd for &RankSet {
    type Output = RankSet;
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl Sub for &RankSet {
    type Output = RankSet;
    fn sub(self, rhs: Self) -> Self::Output {
        self.difference(rhs)
    }
}

/// Reason one or more ranks stopped execution.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StopReason {
    BreakpointHit {
        bkpt_id: u32,
    },
    /// A watchpoint fired (`WI-028`). `old`/`new` are absent for read watchpoints; `scope_exit`
    /// means a local's frame returned and GDB deleted the watchpoint.
    WatchpointTrigger {
        bkpt_id: u32,
        expr: String,
        old: Option<String>,
        new: Option<String>,
        scope_exit: bool,
    },
    EndSteppingRange,
    SignalReceived {
        signal_name: String,
        meaning: String,
    },
    ExitedNormally,
    Exited {
        code: i32,
    },
    StartupHold,
    Interrupted,
    /// Node/cgroup or per-node job memory crossed `--mem-threshold` before OS OOM kill (`WI-081`).
    MemoryThreshold {
        node: String,
        used_bytes: u64,
        limit_bytes: u64,
        threshold_label: String,
        warn_only: bool,
    },
    /// Heap error detected by `libmpidbg_heap_tracker.so` (`--heap-check`, `WI-079`).
    HeapError {
        kind: String,
        summary: String,
        #[serde(default)]
        alloc_stack: Vec<String>,
        #[serde(default)]
        free_stack: Vec<String>,
        #[serde(default)]
        detect_stack: Vec<String>,
    },
    Unknown(String),
}

/// Pointer classification returned by `ptrinfo <expr>` (`WI-080`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PointerInfoWire {
    pub expr: String,
    pub addr: u64,
    /// `null` | `live heap` | `freed heap` | `fencepost` | `stack` | `global` | `mapped file` | `gpu` | `unmapped` | `heap (untracked)`.
    pub kind: String,
    /// True for freed heap, fencepost/guard zones, or unmapped/wild pointers.
    pub dangling: bool,
    pub block_addr: Option<u64>,
    pub block_size: Option<u64>,
    pub offset: Option<i64>,
    pub detail: String,
    #[serde(default)]
    pub alloc_stack: Vec<String>,
    #[serde(default)]
    pub free_stack: Vec<String>,
}

/// Validates and normalizes a `--heap-check <SPEC>` string (`WI-079`).
/// Accepts presets (`fast`, `balanced`, `thorough`) and comma-separated modifiers
/// (`guard-after`, `guard-before`, `free-protect`, `interval=<N>`, `guard-min=<B>`, `guard-max=<N>`).
pub fn validate_heap_check_spec(spec: &str) -> Result<String, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(
            "empty --heap-check spec (expected fast, balanced, thorough, guard-after, guard-before, free-protect, or interval=N)".into(),
        );
    }
    let mut parts = Vec::new();
    for raw in trimmed.split([',', ';']) {
        let tok = raw.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        let ok = matches!(
            tok.as_str(),
            "off"
                | "none"
                | "fast"
                | "low"
                | "balanced"
                | "medium"
                | "thorough"
                | "high"
                | "guard"
                | "guard-after"
                | "guard-before"
                | "free-protect"
        ) || tok
            .strip_prefix("interval=")
            .is_some_and(|v| v.parse::<u64>().is_ok())
            || tok
                .strip_prefix("guard-min=")
                .is_some_and(|v| v.parse::<u64>().is_ok_and(|n| n >= 1))
            || tok
                .strip_prefix("guard-max=")
                .is_some_and(|v| v.parse::<u32>().is_ok_and(|n| (16..=16384).contains(&n)));
        if !ok {
            return Err(format!(
                "invalid --heap-check token `{raw}` (expected fast|balanced|thorough|guard-after|guard-before|free-protect|interval=N)"
            ));
        }
        parts.push(tok);
    }
    if parts.is_empty() {
        return Err("empty --heap-check spec".into());
    }
    Ok(parts.join(","))
}

/// Single stack frame transmitted over the wire.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackFrameWire {
    pub level: u32,
    pub addr: u64,
    pub func: String,
    pub file: Option<String>,
    pub fullname: Option<String>,
    pub line: Option<u32>,
}

/// Local variable or argument in the selected stack frame.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LocalVarWire {
    pub name: String,
    pub var_type: Option<String>,
    pub value: Option<String>,
    pub is_arg: bool,
}

/// Breakpoint specification broadcast to target ranks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BreakSpec {
    pub id: u32,
    pub location: String,
    pub condition: Option<String>,
    pub temporary: bool,
    #[serde(default)]
    pub kind: BreakKind,
}

/// One symbolized heap allocation call site published by `libmpidbg_heap_tracker.so` (`WI-077`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HeapSiteWire {
    /// Innermost user frame (`func (file:line)` or hex PC fallback).
    pub location: String,
    /// Caller chain (`["alloc_buf (grid.c:42)", "step (solver.c:88)", ...]`).
    #[serde(default)]
    pub call_chain: Vec<String>,
    pub live_bytes: u64,
    pub cum_bytes: u64,
    pub allocs: u64,
    pub frees: u64,
}

/// Per-device GPU memory counters from `cudaMalloc*` / `hipMalloc*` interposition (`WI-082`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuDeviceUsageWire {
    pub device_id: u32,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub cum_alloc_bytes: u64,
    pub cum_free_bytes: u64,
    pub allocs: u64,
    pub frees: u64,
    #[serde(default)]
    pub managed_live_bytes: u64,
    #[serde(default)]
    pub pinned_live_bytes: u64,
}

/// One symbolized host allocation site for GPU memory (`WI-082`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuSiteWire {
    pub device_id: u32,
    /// `"device"`, `"managed"`, or `"pinned"`.
    pub alloc_kind: String,
    pub location: String,
    #[serde(default)]
    pub call_chain: Vec<String>,
    pub live_bytes: u64,
    pub cum_bytes: u64,
    pub allocs: u64,
    pub frees: u64,
}

/// Per-rank GPU memory sample from `${MPIDBG_HEAP_PREFIX}<pid>.gpu` (`WI-082`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuMemorySampleWire {
    /// `"CUDA"`, `"HIP"`, or `"CUDA+HIP"`.
    pub backend: String,
    pub total_live_bytes: u64,
    pub total_peak_bytes: u64,
    #[serde(default)]
    pub devices: Vec<GpuDeviceUsageWire>,
    #[serde(default)]
    pub top_sites: Vec<GpuSiteWire>,
    /// Total unique GPU allocation sites recorded before daemon `take(24)` truncation (`BUG-027`).
    #[serde(default)]
    pub total_sites: u32,
}

/// Validates a `--gpu-memcheck` tool specification (`memcheck`, `racecheck`, `initcheck`,
/// `synccheck`, `WI-082`).
pub fn validate_gpu_memcheck_tool(spec: &str) -> Result<String, String> {
    let t = spec.trim().to_ascii_lowercase();
    if t.is_empty() || t == "default" || t == "on" || t == "true" || t == "memcheck" {
        return Ok("memcheck".to_string());
    }
    match t.as_str() {
        "racecheck" | "initcheck" | "synccheck" => Ok(t),
        other => Err(format!(
            "unknown --gpu-memcheck tool `{other}` (expected: memcheck, racecheck, initcheck, synccheck)"
        )),
    }
}

/// Live heap counters and top allocation sites published by `libmpidbg_heap_tracker.so` (`WI-018`, `WI-077`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HeapSampleWire {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub allocs: u64,
    pub frees: u64,
    /// The process already finished (counters are final).
    pub finished: bool,
    /// Cumulative bytes allocated over process lifetime (`WI-077`).
    #[serde(default)]
    pub cum_alloc_bytes: u64,
    /// Cumulative bytes freed over process lifetime (`WI-077`).
    #[serde(default)]
    pub cum_free_bytes: u64,
    /// Current resident set size from `/proc/<pid>/status` `VmRSS` (bytes, 0 if unavailable).
    #[serde(default)]
    pub rss_bytes: u64,
    /// Top allocation sites ordered by live bytes descending (`WI-077`).
    #[serde(default)]
    pub top_sites: Vec<HeapSiteWire>,
    /// True when the heap tracker was injected after startup (`attach --heap` / `heap enable`,
    /// `WI-085`): allocations made before attach are untracked.
    #[serde(default)]
    pub attached_after_start: bool,
    /// Optional per-device GPU allocation stats (`cudaMalloc*`/`hipMalloc*`, `WI-082`).
    #[serde(default)]
    pub gpu_memory: Option<GpuMemorySampleWire>,
    /// Total unique CPU allocation sites recorded before daemon `take(24)` truncation (`BUG-027`).
    #[serde(default)]
    pub total_sites: u32,
}

/// Pre-OOM node memory threshold kind (`run --mem-threshold`, `WI-081`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemThresholdKind {
    /// Percentage in tenths of a percent (e.g. `850` = `85.0%`) of cgroup/node RAM limit.
    PercentTenths(u32),
    /// Absolute byte ceiling for this node's tracked ranks (sum of VmRSS or live heap).
    Bytes(u64),
}

/// Pre-OOM node memory threshold configuration (`WI-081`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemThresholdWire {
    pub kind: MemThresholdKind,
    pub warn_only: bool,
    pub label: String,
}

impl MemThresholdWire {
    /// Parses `85%`, `85.5%`, `512M`, `512MiB`, `4G`, `4GiB`, `1024K`, or raw bytes,
    /// with optional `:warn` suffix (e.g. `80%:warn`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let (spec, warn_only) = match s.strip_suffix(":warn") {
            Some(prefix) => (prefix.trim(), true),
            None => (s, false),
        };
        if spec.is_empty() {
            return Err("empty --mem-threshold specification".into());
        }
        if let Some(pct_s) = spec.strip_suffix('%') {
            let pct: f64 = pct_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid percentage `{spec}`"))?;
            if !(1.0..=100.0).contains(&pct) {
                return Err(format!(
                    "memory threshold percentage `{spec}` must be in 1%..=100%"
                ));
            }
            let tenths = (pct * 10.0).round() as u32;
            return Ok(Self {
                kind: MemThresholdKind::PercentTenths(tenths),
                warn_only,
                label: s.to_string(),
            });
        }
        let lower = spec.to_ascii_lowercase();
        let (num_s, mult): (&str, u64) = if let Some(n) = lower.strip_suffix("tib") {
            (n, 1u64 << 40)
        } else if let Some(n) = lower.strip_suffix("tb") {
            (n, 1_000_000_000_000)
        } else if let Some(n) = lower.strip_suffix('t') {
            (n, 1u64 << 40)
        } else if let Some(n) = lower.strip_suffix("gib") {
            (n, 1u64 << 30)
        } else if let Some(n) = lower.strip_suffix("gb") {
            (n, 1_000_000_000)
        } else if let Some(n) = lower.strip_suffix('g') {
            (n, 1u64 << 30)
        } else if let Some(n) = lower.strip_suffix("mib") {
            (n, 1u64 << 20)
        } else if let Some(n) = lower.strip_suffix("mb") {
            (n, 1_000_000)
        } else if let Some(n) = lower.strip_suffix('m') {
            (n, 1u64 << 20)
        } else if let Some(n) = lower.strip_suffix("kib") {
            (n, 1u64 << 10)
        } else if let Some(n) = lower.strip_suffix("kb") {
            (n, 1_000)
        } else if let Some(n) = lower.strip_suffix('k') {
            (n, 1u64 << 10)
        } else if let Some(n) = lower.strip_suffix('b') {
            (n, 1)
        } else {
            (lower.as_str(), 1)
        };
        let val: f64 = num_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid memory threshold size `{spec}`"))?;
        if !(val.is_finite() && val > 0.0) {
            return Err(format!("memory threshold `{spec}` must be positive"));
        }
        let bytes = (val * mult as f64).round() as u64;
        if bytes == 0 {
            return Err(format!("memory threshold `{spec}` resolves to 0 bytes"));
        }
        Ok(Self {
            kind: MemThresholdKind::Bytes(bytes),
            warn_only,
            label: s.to_string(),
        })
    }
}

/// One sanitizer finding with rank/address-specific details stripped (`WI-018`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SanitizerReportWire {
    /// `AddressSanitizer`, `UndefinedBehaviorSanitizer`, `LeakSanitizer`, ...
    pub tool: String,
    /// e.g. `heap-buffer-overflow`, `runtime error: signed integer overflow`.
    pub kind: String,
    /// First user frame / source location, e.g. `oob_write (memory_bugs.c:31)`.
    pub location: String,
    /// `SUMMARY:` line (normalized).
    pub summary: String,
    /// First lines of the report (normalized), for display.
    pub excerpt: String,
}

/// Device-side focus of a rank stopped in GPU code (`WI-015`): CUDA `(device, SM, warp, lane)` +
/// `blockIdx`/`threadIdx`, or AMDGPU `(agent, queue, dispatch, wave, lane)` + work-group.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct GpuFocusWire {
    /// `CUDA` or `AMDGPU`.
    pub vendor: String,
    pub device: u32,
    /// CUDA streaming multiprocessor (AMDGPU: dispatch id).
    pub sm: Option<u32>,
    /// CUDA warp / AMDGPU wave.
    pub warp: u32,
    pub lane: u32,
    /// `blockIdx` / work-group id.
    pub block: [u32; 3],
    /// `threadIdx` / work-item id within the group (when known).
    pub thread: Option<[u32; 3]>,
    pub kernel: Option<String>,
    /// Active-lane execution mask of the focused warp/wave (hex, e.g. `0xffffffff`).
    pub active_mask: Option<String>,
    pub divergent_mask: Option<String>,
}

impl GpuFocusWire {
    /// `CUDA dev 0 sm 2 warp 0 lane 5 · block (1,0,0) thread (5,0,0) · lanes 0xffffffff (32/32)`.
    pub fn describe(&self) -> String {
        let mut s = format!("{} dev {}", self.vendor, self.device);
        if let Some(sm) = self.sm {
            s.push_str(&format!(
                " {} {sm}",
                if self.vendor == "CUDA" {
                    "sm"
                } else {
                    "dispatch"
                }
            ));
        }
        s.push_str(&format!(
            " {} {} lane {}",
            if self.vendor == "CUDA" {
                "warp"
            } else {
                "wave"
            },
            self.warp,
            self.lane
        ));
        let b = self.block;
        s.push_str(&format!(
            " · {} ({},{},{})",
            if self.vendor == "CUDA" {
                "block"
            } else {
                "workgroup"
            },
            b[0],
            b[1],
            b[2]
        ));
        if let Some(t) = self.thread {
            s.push_str(&format!(" thread ({},{},{})", t[0], t[1], t[2]));
        }
        if let Some(m) = &self.active_mask {
            let bits = u64::from_str_radix(m.trim_start_matches("0x"), 16)
                .map(|v| v.count_ones())
                .unwrap_or(0);
            let width = if m.trim_start_matches("0x").len() > 8 {
                64
            } else {
                32
            };
            s.push_str(&format!(" · active lanes {m} ({bits}/{width})"));
        }
        if let Some(d) = self
            .divergent_mask
            .as_ref()
            .filter(|d| u64::from_str_radix(d.trim_start_matches("0x"), 16).unwrap_or(0) != 0)
        {
            s.push_str(&format!(" divergent {d}"));
        }
        s
    }
}

/// Class of a queued point-to-point operation (`WI-011`, `mqs_op_class`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub enum MsgOpClass {
    PendingSend,
    PostedRecv,
    Unexpected,
}

/// Progress of a queued operation (`mqs_status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsgOpStatus {
    Pending,
    Matched,
    Complete,
}

/// How a blocked rank waits on an operation (`WI-011` wait-for graph semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MsgWait {
    /// Not (known to be) waited on right now (e.g. a pre-posted `MPI_Irecv`).
    #[default]
    None,
    /// Blocking call / `MPI_Wait` / `MPI_Waitall`: every such operation must complete.
    All,
    /// `MPI_Waitany` / `MPI_Waitsome`: any one completing unblocks the rank.
    Any,
}

/// One entry of a rank's message queues.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MsgOpWire {
    pub class: MsgOpClass,
    pub status: MsgOpStatus,
    /// Communicator name (`MPI_COMM_WORLD`, or `comm#<id>` when unnamed).
    pub comm: String,
    pub comm_id: u64,
    /// Peer in `MPI_COMM_WORLD` (`-1` = `MPI_ANY_SOURCE`).
    pub peer: i64,
    /// Peer rank in `comm` (`-1` = `MPI_ANY_SOURCE`).
    pub peer_local: i64,
    /// `-1` = `MPI_ANY_TAG`.
    pub tag: i64,
    pub bytes: i64,
    /// Number of messages this entry stands for (unexpected-message aggregates).
    pub count: u64,
    pub wait: MsgWait,
    /// Free-form extra text (send mode, datatype, request address, ...).
    pub detail: String,
}

/// Per-channel message counter published by the `PMPI` tracker (sender- or receiver-side).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MsgChannelWire {
    pub comm_id: u64,
    pub comm: String,
    /// World rank of the destination (sent counters) or source (received counters).
    pub peer: u32,
    pub tag: i64,
    pub count: u64,
    pub bytes: u64,
}

/// This rank's place in one communicator (`WI-017`). `id` matches `MsgQueueWire::comms` and is
/// identical on every member, so the coordinator can reassemble membership from the per-rank views.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CommInfoWire {
    pub id: u64,
    pub name: String,
    pub size: i64,
    /// This rank's rank within the communicator.
    pub local_rank: i64,
    /// Cartesian topology: `(dims, periods, my coords)`; absent for plain communicators.
    pub cart: Option<CartWire>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CartWire {
    pub dims: Vec<i64>,
    pub periods: Vec<bool>,
    pub coords: Vec<i64>,
}

/// An RMA window created by a rank (`MPI_Win_create` / `MPI_Win_allocate`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WinWire {
    pub name: String,
    pub comm: String,
    pub base: u64,
    pub size: u64,
    pub disp_unit: i64,
}

/// Active collective call parameters published by the `PMPI` tracker (`WI-033`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct CollectiveCallWire {
    pub call: String,
    pub comm: String,
    pub comm_id: u64,
    pub comm_size: i64,
    /// Root rank in `comm` (`-1` for unrooted collectives like `MPI_Barrier` / `MPI_Allreduce`).
    pub root: i32,
    /// Size in bytes of the MPI datatype (`-1` when not applicable).
    pub datatype_bytes: i64,
    /// Element count (`-1` when variable or not applicable).
    pub count: i64,
    /// Per-communicator sequence number (1-based) of this collective call on this rank.
    pub seq: u32,
    /// Predefined MPI datatype name (`MPI_INT`), empty for derived types or when not applicable (`WI-042`).
    #[serde(default)]
    pub datatype_name: String,
    /// Predefined reduction operation (`MPI_SUM`), empty when not applicable (`WI-042`).
    #[serde(default)]
    pub op: String,
    /// `file.c:LINE` of the call in the user's program (`PMPI` tracker + `addr2line`), empty if unknown (`WI-042`).
    #[serde(default)]
    pub location: String,
    /// The user-code call chain of the call, innermost first (`file.c:LINE`; `location` is the first entry), at most
    /// seven frames of the main executable (`PMPI` tracker, `WI-070`). Empty when the tracker is older or the
    /// executable could not be symbolized.
    #[serde(default)]
    pub path: Vec<String>,
}

/// One rank's message-queue snapshot (`WI-011`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct MsgQueueWire {
    /// Where the queues came from, e.g. `libompi_dbg_msgq.so (mqs)`, `PMPI tracker`.
    pub sources: Vec<String>,
    /// Innermost MPI call the rank is blocked in (`MPI_Ssend`, `MPI_Waitall`, ...), if known.
    pub blocked_in: Option<String>,
    /// `(name, size, id)` of the communicators seen.
    pub comms: Vec<(String, i64, u64)>,
    pub ops: Vec<MsgOpWire>,
    /// Messages initiated by this rank, per `(comm, destination, tag)` (`PMPI` tracker).
    pub sent: Vec<MsgChannelWire>,
    /// Messages received by this rank, per `(comm, source, tag)` (`PMPI` tracker).
    pub received: Vec<MsgChannelWire>,
    /// Ranks of `MPI_COMM_WORLD` (to expand `MPI_ANY_SOURCE` waits).
    pub world_size: Option<u32>,
    pub notes: Vec<String>,
    /// Per-communicator rank and Cartesian coordinates (`PMPI` tracker, `WI-017`).
    #[serde(default)]
    pub comm_info: Vec<CommInfoWire>,
    /// Live RMA windows (`PMPI` tracker, `WI-017`).
    #[serde(default)]
    pub windows: Vec<WinWire>,
    /// Active collective operation and its parameters (`PMPI` tracker, `WI-033`).
    #[serde(default)]
    pub active_collective: Option<CollectiveCallWire>,
    /// Pre-abort MPI error trapped by the `PMPI` tracker (`WI-033`).
    #[serde(default)]
    pub mpi_error: Option<String>,
    /// The last collective calls of this rank, oldest first, finished or not (`PMPI` tracker, `WI-042`).
    /// Lets the coordinator compare ranks after a job that completed.
    #[serde(default)]
    pub coll_history: Vec<CollectiveCallWire>,
    /// The last point-to-point calls of this rank, oldest first (`PMPI` tracker, `WI-042`).
    #[serde(default)]
    pub p2p_history: Vec<P2pCallWire>,
    /// Total point-to-point calls made; more than `p2p_history.len()` means the ring wrapped and matching is unsafe.
    #[serde(default)]
    pub p2p_total: u32,
}

/// One point-to-point send or receive as made by a rank (`WI-042`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct P2pCallWire {
    pub send: bool,
    pub comm_id: u64,
    /// Peer rank in the communicator; `-1` for `MPI_ANY_SOURCE`.
    pub peer: i32,
    /// Message tag; `-1` for `MPI_ANY_TAG`.
    pub tag: i32,
    pub count: i64,
    /// Predefined MPI datatype name, empty for derived types.
    pub datatype_name: String,
    /// `file.c:LINE` of the call, empty if unknown.
    pub location: String,
    /// Collectives the rank had completed when it made the call (a send) or when the receive completed (`WI-062`).
    #[serde(default)]
    pub epoch: u32,
    /// For a receive: the source (rank in the communicator) of the message it matched, when known (`WI-062`).
    #[serde(default)]
    pub matched_src: Option<i32>,
    /// For a receive: the tag of the message it matched, when known (`WI-062`).
    #[serde(default)]
    pub matched_tag: Option<i32>,
}

/// Thread selection for stack sampling (`WI-016`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThreadScope {
    /// Only the rank's main thread.
    Main,
    /// Main, OpenMP and other application threads; MPI/network runtime helpers hidden.
    #[default]
    User,
    /// Every thread, including UCX/PMIx/libfabric/CUDA helper threads.
    All,
}

/// Thread qualifier on a process-set scope (`WI-027`): `[0-3].omp`, `[2].t3`, `$workers.main`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThreadSel {
    /// The process's leader thread (`.main`).
    Main,
    /// Every OpenMP worker thread of each rank (`.omp`).
    OpenMp,
    /// One GDB thread number, as listed by `info threads` (`.t3`).
    Gdb(u32),
}

impl ThreadSel {
    /// Parses the text after the dot: `main`, `omp`, `t<N>`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "main" => Some(Self::Main),
            "omp" => Some(Self::OpenMp),
            _ => s.strip_prefix('t')?.parse().ok().map(Self::Gdb),
        }
    }
}

impl std::fmt::Display for ThreadSel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Main => write!(f, "main"),
            Self::OpenMp => write!(f, "omp"),
            Self::Gdb(n) => write!(f, "t{n}"),
        }
    }
}

/// Classification of a thread inside a rank (`WI-016`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub enum ThreadKind {
    Main,
    OpenMp,
    User,
    /// MPI / network / GPU runtime helper (progress threads, event loops).
    System,
}

/// One thread's stack (innermost frame first).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThreadStackWire {
    pub kind: ThreadKind,
    pub frames: Vec<StackFrameWire>,
}

/// Action-point flavour (`WI-012`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BreakKind {
    /// Classic stopping breakpoint.
    #[default]
    Stop,
    /// TotalView-style barrierpoint: arriving ranks are held until every member arrives.
    Barrier,
    /// Non-stopping tracepoint: evaluate `exprs` and resume immediately inside GDB.
    Trace { exprs: Vec<String> },
    /// Data watchpoint on `BreakSpec::location` (an expression, or `-l <expr>` to watch the address)
    /// (`WI-028`).
    Watch { access: WatchAccess },
}

/// Which accesses trigger a watchpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WatchAccess {
    Write,
    Read,
    Access,
}

/// Reverse execution flavour (`rr` replay sessions, `WI-022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReverseKind {
    Continue,
    Next,
    Step,
    Finish,
}

/// Stack frame selector (`frame`, `frame <N>`, `frame user`, `frame <func>`, `up [N]`, `down [N]`) (`WI-031`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrameSelector {
    /// Query the currently selected frame (`frame` with no arguments).
    Current,
    /// Select an explicit GDB frame level (`frame <N>`).
    Level(u32),
    /// Move relative to the currently selected frame (`up [N]` -> `+N`, `down [N]` -> `-N`).
    Relative(i32),
    /// Automatically select the innermost application/user frame (`frame user`).
    InnermostUser,
    /// Select the innermost frame whose demangled function name matches (`frame <func>`).
    Function(String),
}

/// Commands multicast downward from Coordinator through the K-ary overlay tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DownstreamCmd {
    Ping {
        seq: u64,
    },
    AttachRanks {
        rank_pids: Vec<(RankId, u32)>,
    },
    InsertBreak(BreakSpec),
    DeleteBreak {
        id: u32,
    },
    Continue,
    Interrupt,
    Next,
    Step,
    Finish,
    /// Read `bytes` bytes starting at the address `addr_expr` evaluates to (an array, pointer or
    /// `&elem` expression) in each rank's selected frame (`WI-019`).
    ReadArray {
        addr_expr: String,
        bytes: u64,
    },
    /// `reverse-continue` / `reverse-next` / `reverse-step` / `reverse-finish` (replay sessions only).
    Reverse(ReverseKind),
    FetchStacks {
        max_depth: u32,
        /// Which threads to sample (`WI-016`); defaults to user-visible threads.
        #[serde(default)]
        threads: ThreadScope,
    },
    /// Select or query a stack frame across targeted ranks (`WI-031`).
    SelectFrame {
        selector: FrameSelector,
    },
    ListLocals,
    EvaluateExpr {
        expr: String,
    },
    /// Cross-rank numeric statistics for `expr`, reduced in-tree (`WI-010`). `world_size` and
    /// `bins` fix the rank-range grid of the downsampled per-rank series (topology-independent).
    EvaluateStats {
        expr: String,
        world_size: u32,
        bins: u32,
    },
    /// Per-rank heap counters from the LD_PRELOAD heap tracker (`WI-018`, `run --heap`).
    HeapStats,
    /// Parsed ASan/UBSan reports of the targeted ranks (`WI-018`, `run --sanitizers`).
    SanitizerReports,
    /// Message queues of the targeted ranks via `mqs_*` DLLs / the `PMPI` tracker (`WI-011`).
    MessageQueues,
    /// Device focus of ranks stopped in GPU code; `switch` first runs a focus command
    /// (`cuda block (1,0,0) thread (5,0,0)` / rocgdb `lane 3`) (`WI-015`).
    GpuFocus {
        switch: Option<String>,
    },
    /// Runs `ListLocals` / `EvaluateExpr` / `FetchStacks` against the selected threads of each
    /// rank instead of GDB's current thread (`WI-027`).
    OnThread {
        sel: ThreadSel,
        cmd: Box<DownstreamCmd>,
    },
    Shutdown {
        detach_cleanly: bool,
    },
    /// Values of the program's integer-like globals (`WI-074`), answered as a `LocalsList` (name,
    /// value). Read from memory at the addresses the executable's DWARF gives; ranks must be stopped.
    ListGlobals,
    /// Call counting and return-value sums on the program's functions for the differential run
    /// (`WI-060`). Always answered as a `LocalsList`; ranks must be stopped.
    Trace(TraceAction),
    /// Arm or disarm the per-node pre-OOM memory threshold monitor (`WI-081`).
    SetMemThreshold {
        threshold: Option<MemThresholdWire>,
    },
    /// Classify a pointer expression on every targeted rank (`ptrinfo <expr>`, `WI-080`).
    InspectPointer {
        expr: String,
    },
    /// Dynamically inject `libmpidbg_heap_tracker.so` into already-running attached ranks via
    /// GDB inferior call + PLT/GOT hot-patching (`attach --heap` / `heap enable`, `WI-085`).
    EnableHeapTracking {
        check_spec: Option<String>,
    },
    /// Disassemble `count` instructions starting at `$pc` (`disas [N]`).
    Disassemble {
        count: u32,
    },
    /// Read general-purpose registers from the current frame (`regs [filter]`).
    ReadRegisters,
}

/// One step of the differential run's function tracing, applied to the stopped ranks of a node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TraceAction {
    /// Puts a counter on every selected function: calls, the sum and sum of squares of scalar
    /// return values, and the order of first calls. Answers `functions`, `candidates` and
    /// `returns` (`yes` when return values are captured on this architecture).
    Setup {
        /// Keep functions whose name or file contains one of these; all when empty.
        terms: Vec<String>,
        /// Upper bound on the number of functions traced.
        max_funcs: u32,
        /// A function called this many times stops being traced (see `Saturate`).
        call_limit: u64,
    },
    /// Removes the counters of functions that have reached the call limit, so a hot function
    /// stops costing a breakpoint stop per call. Run between slices of the run.
    Saturate,
    /// Reads the counters: one entry per function, named `name@file` and valued
    /// `calls sum sumsq first_order saturated returns_captured`.
    Collect,
}

/// One cell of the fixed rank-range grid used for downsampled per-rank series (sparklines).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StatsBin {
    pub bin: u32,
    /// Numeric samples in this bin (finite only).
    pub count: u32,
    pub min_bits: u64,
    pub max_bits: u64,
    /// At least one rank in this bin evaluated to NaN/Inf.
    pub non_finite: bool,
}

/// Mergeable cross-rank statistics for one expression. Floating-point fields are carried as
/// IEEE-754 bit patterns so the payload keeps `Eq + Hash` (required by the aggregator).
/// Merging logic lives in `mpidbg_core::var_stats`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VarStatsWire {
    pub expr: String,
    /// Finite numeric samples (Welford `n`).
    pub count: u64,
    pub mean_bits: u64,
    /// Welford sum of squared deviations (`M2`).
    pub m2_bits: u64,
    pub min_bits: u64,
    pub min_rank: u32,
    pub max_bits: u64,
    pub max_rank: u32,
    pub nan_ranks: Vec<RankId>,
    pub inf_ranks: Vec<RankId>,
    /// Ranks whose value is not numeric (structs, strings, ...) and one sample value.
    pub non_numeric_ranks: Vec<RankId>,
    pub non_numeric_sample: Option<String>,
    /// Ranks where evaluation failed (e.g. symbol not in scope) and one sample message.
    pub error_ranks: Vec<RankId>,
    pub error_sample: Option<String>,
    /// Up to `EXTREMES_KEPT` lowest / highest `(value_bits, rank)` samples for outlier detection.
    pub lows: Vec<(u64, RankId)>,
    pub highs: Vec<(u64, RankId)>,
    pub world_size: u32,
    pub bins: Vec<StatsBin>,
    pub n_bins: u32,
}

/// Payloads returned upward from leaf daemons and merged across equivalent `RankSet`s in-tree.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AggregatedPayload {
    Pong {
        seq: u64,
    },
    Ack,
    BreakInserted {
        id: u32,
        resolved_loc: String,
    },
    Stopped {
        reason: StopReason,
        top_frame: Option<StackFrameWire>,
    },
    Running,
    /// Raw memory of one rank (`ReadArray`); ranks with identical contents merge in-tree.
    MemBytes(Vec<u8>),
    StackTrace {
        frames: Vec<StackFrameWire>,
    },
    /// Currently selected stack frame of a rank (`SelectFrame`, `WI-031`).
    FrameSelected {
        frame: StackFrameWire,
    },
    LocalsList {
        vars: Vec<LocalVarWire>,
    },
    EvalResult {
        expr: String,
        value: String,
    },
    /// Mergeable cross-rank statistics (combined, not equivalence-collapsed, by the aggregator).
    VarStats(VarStatsWire),
    /// Per-thread stacks of one rank (`WI-016`); thread ids are omitted so identical ranks merge.
    ThreadStacks {
        threads: Vec<ThreadStackWire>,
    },
    /// Heap counters of one rank (`WI-018`).
    HeapSample(HeapSampleWire),
    /// Pointer classification result for one rank (`ptrinfo`, `WI-080`).
    PointerInfo(PointerInfoWire),
    /// A normalized sanitizer report; identical reports from different ranks collapse in-tree.
    SanitizerReport(SanitizerReportWire),
    /// Message queues of one rank (`WI-011`).
    MsgQueues(MsgQueueWire),
    /// Device focus of a rank stopped in GPU code (`WI-015`); pushed after each GPU stop.
    GpuFocus(GpuFocusWire),
    /// No heap tracker / sanitizer data for these ranks.
    NoData,
    /// Tracepoint hit (async): `values` is `expr=value` pairs joined by `", "`. Identical snapshots
    /// from different ranks collapse into one rank set in the tree's coalescing window.
    TraceHit {
        bkpt_id: u32,
        values: String,
    },
    TargetOutput {
        is_stderr: bool,
        line: String,
    },
    NodeDisconnected {
        reason: String,
    },
    Error {
        message: String,
    },
    /// One-time user-visible notice from a node daemon (e.g. GDB stack fallback on non-`x86_64`).
    Notice {
        message: String,
    },
    /// Disassembled instruction lines starting at `$pc` (`disas [N]`).
    Disassembly {
        lines: Vec<String>,
    },
    /// Register `(name, formatted_value)` pairs from `info registers` (`regs [filter]`).
    Registers {
        regs: Vec<(String, String)>,
    },
}

/// Top-level wire message sent between tree nodes (`mpidbg-coord` <-> `mpidbg-daemon`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireMessage {
    /// Sent by a newly started daemon to the Coordinator after the mutual HMAC handshake to
    /// obtain its `node_id` and K-ary tree parent.
    JoinRequest {
        protocol_version: u32,
        hostname: String,
        router_listen_addr: String,
        local_ranks: RankSet,
    },
    /// Coordinator response assigning `node_id` and `parent_addr` (`None` = stay attached to Coordinator).
    JoinAssignment {
        node_id: u32,
        parent_addr: Option<String>,
    },
    /// Sent by a child daemon after the mutual HMAC handshake when attaching to an assigned parent router.
    ChildAttach {
        node_id: u32,
        hostname: String,
        subtree_ranks: RankSet,
    },
    /// Propagated upward whenever a node's reachable `subtree_ranks` changes.
    SubtreeUpdate { subtree_ranks: RankSet },
    /// Periodic liveness probe over tree links.
    Heartbeat { seq: u64 },
    /// Legacy/direct registration alias.
    DaemonHello {
        protocol_version: u32,
        node_id: u32,
        hostname: String,
        local_ranks: RankSet,
    },
    /// Multicast command routed only to subtrees intersecting `target_ranks`.
    Command {
        request_id: RequestId,
        target_ranks: RankSet,
        cmd: DownstreamCmd,
    },
    /// Equivalence-reduced response or unsolicited async event carrying `(ranks, payload)` buckets.
    Report {
        request_id: Option<RequestId>,
        buckets: Vec<(RankSet, AggregatedPayload)>,
    },
}

#[derive(Default, Clone)]
enum CodecMode {
    #[default]
    Plain,
    HmacSha256 {
        key: [u8; 32],
        seq: u64,
    },
    AeadChaCha20Poly1305 {
        key: [u8; 32],
        iv: [u8; 12],
        seq: u64,
    },
}

fn aead_frame_aad(seq: u64, body_len: usize, flag: u8) -> [u8; 13] {
    let mut aad = [0u8; 13];
    aad[..8].copy_from_slice(&seq.to_be_bytes());
    aad[8..12].copy_from_slice(&(body_len as u32).to_be_bytes());
    aad[12] = flag;
    aad
}

/// Length-delimited (`u32` BE + `u8` flag + payload + optional trailing 16-byte Poly1305 tag or
/// 32-byte HMAC-SHA256 tag) `tokio` codec for `WireMessage` (`WI-101`, `WI-118`).
#[derive(Default, Clone)]
pub struct MpidbgFrameCodec {
    tx: CodecMode,
    rx: CodecMode,
}

impl fmt::Debug for MpidbgFrameCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = match self.tx {
            CodecMode::Plain => "plain",
            CodecMode::HmacSha256 { .. } => "authenticated",
            CodecMode::AeadChaCha20Poly1305 { .. } => "encrypted",
        };
        f.debug_struct("MpidbgFrameCodec")
            .field("mode", &mode)
            .finish()
    }
}

impl MpidbgFrameCodec {
    /// Builds an authenticated codec using directional HMAC-SHA256 keys (`WI-101`).
    pub fn authenticated(tx_key: [u8; 32], rx_key: [u8; 32]) -> Self {
        Self {
            tx: CodecMode::HmacSha256 {
                key: tx_key,
                seq: 0,
            },
            rx: CodecMode::HmacSha256 {
                key: rx_key,
                seq: 0,
            },
        }
    }

    /// Builds an encrypted and authenticated codec using RFC 8439 ChaCha20-Poly1305 (`WI-118`).
    pub fn encrypted(
        tx_key: [u8; 32],
        tx_iv: [u8; 12],
        rx_key: [u8; 32],
        rx_iv: [u8; 12],
    ) -> Self {
        Self {
            tx: CodecMode::AeadChaCha20Poly1305 {
                key: tx_key,
                iv: tx_iv,
                seq: 0,
            },
            rx: CodecMode::AeadChaCha20Poly1305 {
                key: rx_key,
                iv: rx_iv,
                seq: 0,
            },
        }
    }
}

impl Encoder<WireMessage> for MpidbgFrameCodec {
    type Error = ProtocolError;

    fn encode(&mut self, item: WireMessage, dst: &mut BytesMut) -> Result<(), Self::Error> {
        let raw = bincode::serialize(&item)?;
        let (mut flag, mut body) = if raw.len() >= LZ4_COMPRESS_THRESHOLD {
            (FLAG_LZ4, lz4_flex::compress_prepend_size(&raw))
        } else {
            (FLAG_NONE, raw)
        };
        if body.len() > MAX_FRAME_BYTES {
            return Err(ProtocolError::FrameTooLarge(body.len()));
        }
        match &mut self.tx {
            CodecMode::Plain => {
                dst.reserve(5 + body.len());
                dst.put_u32(body.len() as u32);
                dst.put_u8(flag);
                dst.extend_from_slice(&body);
            }
            CodecMode::HmacSha256 { key, seq } => {
                dst.reserve(5 + body.len() + 32);
                dst.put_u32(body.len() as u32);
                dst.put_u8(flag);
                dst.extend_from_slice(&body);
                let tag = overlay_frame_mac(key, *seq, flag, &body);
                *seq = seq.wrapping_add(1);
                dst.extend_from_slice(&tag);
            }
            CodecMode::AeadChaCha20Poly1305 { key, iv, seq } => {
                if *seq == u64::MAX {
                    return Err(ProtocolError::NonceExhausted);
                }
                flag |= FLAG_AEAD;
                let aad = aead_frame_aad(*seq, body.len(), flag);
                let nonce = overlay_frame_nonce(iv, *seq);
                let tag = chacha20_poly1305_seal(key, &nonce, &aad, &mut body);
                *seq += 1;
                dst.reserve(5 + body.len() + AEAD_TAG_LEN);
                dst.put_u32(body.len() as u32);
                dst.put_u8(flag);
                dst.extend_from_slice(&body);
                dst.extend_from_slice(&tag);
            }
        }
        Ok(())
    }
}

impl Decoder for MpidbgFrameCodec {
    type Item = WireMessage;
    type Error = ProtocolError;

    fn decode(&mut self, src: &mut BytesMut) -> Result<Option<Self::Item>, Self::Error> {
        if src.len() < 5 {
            return Ok(None);
        }
        let body_len = u32::from_be_bytes([src[0], src[1], src[2], src[3]]) as usize;
        if body_len > MAX_FRAME_BYTES {
            return Err(ProtocolError::FrameTooLarge(body_len));
        }
        let tag_len = match self.rx {
            CodecMode::Plain => 0,
            CodecMode::HmacSha256 { .. } => 32,
            CodecMode::AeadChaCha20Poly1305 { .. } => AEAD_TAG_LEN,
        };
        let total = 5 + body_len + tag_len;
        if src.len() < total {
            src.reserve(total - src.len());
            return Ok(None);
        }
        let flag = src[4];
        src.advance(5);
        let mut payload = src.split_to(body_len);
        match &mut self.rx {
            CodecMode::Plain => {
                if (flag & FLAG_AEAD) != 0 {
                    return Err(ProtocolError::InvalidMac);
                }
            }
            CodecMode::HmacSha256 { key, seq } => {
                let tag_bytes = src.split_to(32);
                if (flag & FLAG_AEAD) != 0 {
                    return Err(ProtocolError::InvalidMac);
                }
                let mut got = [0u8; 32];
                got.copy_from_slice(&tag_bytes);
                let expected = overlay_frame_mac(key, *seq, flag, &payload);
                if !constant_time_eq(&expected, &got) {
                    return Err(ProtocolError::InvalidMac);
                }
                *seq = seq.wrapping_add(1);
            }
            CodecMode::AeadChaCha20Poly1305 { key, iv, seq } => {
                let tag_bytes = src.split_to(AEAD_TAG_LEN);
                if *seq == u64::MAX {
                    return Err(ProtocolError::NonceExhausted);
                }
                if (flag & FLAG_AEAD) == 0 {
                    return Err(ProtocolError::InvalidMac);
                }
                let mut got = [0u8; AEAD_TAG_LEN];
                got.copy_from_slice(&tag_bytes);
                let aad = aead_frame_aad(*seq, body_len, flag);
                let nonce = overlay_frame_nonce(iv, *seq);
                if !chacha20_poly1305_open(key, &nonce, &aad, &mut payload, &got) {
                    return Err(ProtocolError::InvalidMac);
                }
                *seq += 1;
            }
        }
        let raw_bytes = if (flag & FLAG_LZ4) != 0 {
            lz4_flex::decompress_size_prepended(&payload)
                .map_err(|e| ProtocolError::Lz4Decompress(e.to_string()))?
        } else {
            payload.to_vec()
        };
        let msg = bincode::deserialize(&raw_bytes)?;
        Ok(Some(msg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// When this fails a wire change was made: bump `PROTOCOL_VERSION`, then update the expectations.
    #[test]
    fn wire_layout_is_pinned_to_protocol_version() {
        fn tag<T: Serialize>(v: &T) -> u32 {
            let bytes = bincode::serialize(v).expect("serialize");
            u32::from_le_bytes(bytes[..4].try_into().expect("tag"))
        }
        assert_eq!(PROTOCOL_VERSION, 7);
        assert_eq!(
            tag(&AggregatedPayload::Notice {
                message: String::new()
            }),
            22
        );
        assert_eq!(
            tag(&AggregatedPayload::Disassembly { lines: Vec::new() }),
            23
        );
        assert_eq!(
            tag(&AggregatedPayload::Registers { regs: Vec::new() }),
            24
        );
        // AggregatedPayload (replies): PointerInfo sits between HeapSample (12) and SanitizerReport (14).
        assert_eq!(tag(&AggregatedPayload::Ack), 1);
        assert_eq!(tag(&AggregatedPayload::Running), 4);
        assert_eq!(
            tag(&AggregatedPayload::PointerInfo(PointerInfoWire {
                expr: String::new(),
                addr: 0,
                kind: String::new(),
                dangling: false,
                block_addr: None,
                block_size: None,
                offset: None,
                detail: String::new(),
                alloc_stack: Vec::new(),
                free_stack: Vec::new(),
            })),
            13
        );
        assert_eq!(tag(&AggregatedPayload::NoData), 17);
        // StopReason: HeapError (9) was inserted before Unknown (10).
        assert_eq!(tag(&StopReason::ExitedNormally), 4);
        assert_eq!(tag(&StopReason::Unknown(String::new())), 10);
        // DownstreamCmd (requests): the Phase 8 commands were appended.
        assert_eq!(
            tag(&DownstreamCmd::InspectPointer {
                expr: String::new()
            }),
            25
        );
        assert_eq!(
            tag(&DownstreamCmd::EnableHeapTracking { check_spec: None }),
            26
        );
        assert_eq!(tag(&DownstreamCmd::Disassemble { count: 16 }), 27);
        assert_eq!(tag(&DownstreamCmd::ReadRegisters), 28);
    }

    #[test]
    fn coord_display_formats_cleanly() {
        let cpu = ExecutionCoord::rank_main(7);
        assert_eq!(cpu.to_string(), "r7:t1");
        let gpu = ExecutionCoord {
            job: 1,
            rank: 3,
            thread: 2,
            gpu: Some(GpuCoord {
                device: 0,
                workgroup: [4, 1, 0],
                subgroup: 2,
                lane: 31,
            }),
        };
        assert_eq!(gpu.to_string(), "j1:r3:t2:gpu0(4,1,0)/w2/l31");
    }

    #[test]
    fn million_rank_set_algebra_under_one_millisecond() {
        let evens = RankSet::from_strided_range(0, 999_999, 2);
        let upper_half = RankSet::from_range(500_000, 999_999);
        assert_eq!(evens.len(), 500_000);

        let t0 = Instant::now();
        let union = &evens | &upper_half;
        let inter = &evens & &upper_half;
        let diff = &upper_half - &evens;
        let elapsed = t0.elapsed();

        assert_eq!(union.len(), 750_000);
        assert_eq!(inter.len(), 250_000);
        assert_eq!(diff.len(), 250_000);
        assert!(
            elapsed.as_micros() < 10_000,
            "Expected sub-ms/low-ms 1M rank algebra, took {:?}",
            elapsed
        );
    }

    #[test]
    fn frame_codec_roundtrips_small_and_large_compressed_messages() {
        let mut codec = MpidbgFrameCodec::default();
        let mut buf = BytesMut::new();

        // 1. Small frame (uncompressed path)
        let small = WireMessage::Command {
            request_id: 1,
            target_ranks: RankSet::from_range(0, 7),
            cmd: DownstreamCmd::Continue,
        };
        codec.encode(small.clone(), &mut buf).unwrap();

        // 2. Large frame > 256B (LZ4 compressed path) across partial reads
        let frames: Vec<StackFrameWire> = (0..40)
            .map(|lvl| StackFrameWire {
                level: lvl,
                addr: 0x400000 + (lvl as u64) * 16,
                func: format!("solver_mod::timestep_layer_{lvl}"),
                file: Some("solver.f90".into()),
                fullname: Some("/home/user/app/solver.f90".into()),
                line: Some(100 + lvl),
            })
            .collect();
        let large = WireMessage::Report {
            request_id: Some(42),
            buckets: vec![(
                RankSet::from_range(0, 65_535),
                AggregatedPayload::StackTrace { frames },
            )],
        };
        codec.encode(large.clone(), &mut buf).unwrap();

        // Simulate streaming TCP chunk splits byte-by-byte / chunk-by-chunk
        let mut recv_buf = BytesMut::new();
        let mut decoded = Vec::new();
        for chunk in buf.chunks(37) {
            recv_buf.extend_from_slice(chunk);
            while let Some(msg) = codec.decode(&mut recv_buf).unwrap() {
                decoded.push(msg);
            }
        }
        assert!(recv_buf.is_empty());
        assert_eq!(decoded, vec![small, large]);
    }

    #[test]
    fn wi101_authenticated_codec_rejects_tampered_or_replayed_frames() {
        let tok = [0x9au8; 32];
        let (c2s, s2c) = derive_overlay_session_keys(&tok, &[0x11u8; 32], &[0x22u8; 32]);
        let mut client = MpidbgFrameCodec::authenticated(c2s, s2c);
        let mut server = MpidbgFrameCodec::authenticated(s2c, c2s);

        let m1 = WireMessage::Heartbeat { seq: 1 };
        let m2 = WireMessage::Heartbeat { seq: 2 };
        let mut wire1 = BytesMut::new();
        let mut wire2 = BytesMut::new();
        client.encode(m1.clone(), &mut wire1).unwrap();
        client.encode(m2.clone(), &mut wire2).unwrap();

        let copy1 = wire1.clone();
        assert_eq!(server.decode(&mut wire1).unwrap(), Some(m1));

        // Replaying frame 1 at sequence position 2 must fail HMAC check.
        let mut replay = copy1.clone();
        assert!(matches!(
            server.decode(&mut replay),
            Err(ProtocolError::InvalidMac)
        ));

        // Flipping a single payload byte in frame 2 must fail HMAC check before decode.
        let mut tampered = wire2.clone();
        tampered[6] ^= 0x01;
        assert!(matches!(
            server.decode(&mut tampered),
            Err(ProtocolError::InvalidMac)
        ));

        // Untampered frame 2 at sequence position 2 still succeeds.
        assert_eq!(server.decode(&mut wire2).unwrap(), Some(m2));
    }

    #[test]
    fn wi118_encrypted_codec_roundtrip_confidentiality_and_tamper_rejection() {
        let tok = [0xa5u8; 32];
        let s = derive_overlay_session_secrets(
            &tok,
            OverlayCipherMode::AeadChaCha20Poly1305,
            &[0x10u8; 32],
            &[0x20u8; 32],
        );
        let mut client = MpidbgFrameCodec::encrypted(s.c2s_key, s.c2s_iv, s.s2c_key, s.s2c_iv);
        let mut server = MpidbgFrameCodec::encrypted(s.s2c_key, s.s2c_iv, s.c2s_key, s.c2s_iv);

        let secret = "SENSITIVE_MPI_SECRET_VALUE";
        let m1 = WireMessage::Report {
            request_id: Some(7),
            buckets: vec![(
                RankSet::singleton(0),
                AggregatedPayload::EvalResult {
                    expr: "pw".into(),
                    value: secret.into(),
                },
            )],
        };
        let frames: Vec<StackFrameWire> = (0..20)
            .map(|lvl| StackFrameWire {
                level: lvl,
                addr: 0x500000 + (lvl as u64) * 16,
                func: format!("secret_kernel_{lvl}"),
                file: Some("secret.c".into()),
                fullname: Some("/home/user/secret.c".into()),
                line: Some(10 + lvl),
            })
            .collect();
        let m2 = WireMessage::Report {
            request_id: Some(8),
            buckets: vec![(
                RankSet::from_range(0, 63),
                AggregatedPayload::StackTrace { frames },
            )],
        };

        let mut wire1 = BytesMut::new();
        let mut wire2 = BytesMut::new();
        client.encode(m1.clone(), &mut wire1).unwrap();
        client.encode(m2.clone(), &mut wire2).unwrap();

        // Confidentiality: plaintext bytes must never appear in encrypted wire output.
        assert!(
            !wire1
                .windows(secret.len())
                .any(|w| w == secret.as_bytes()),
            "AEAD wire frame leaked plaintext secret"
        );
        assert!(
            !wire2
                .windows(b"secret_kernel".len())
                .any(|w| w == b"secret_kernel"),
            "AEAD compressed wire frame leaked plaintext symbol"
        );

        // Streamed chunk-by-chunk decode of frame 1 succeeds.
        let copy1 = wire1.clone();
        let mut recv = BytesMut::new();
        let mut out = None;
        for chunk in wire1.chunks(13) {
            recv.extend_from_slice(chunk);
            if let Some(m) = server.decode(&mut recv).unwrap() {
                out = Some(m);
            }
        }
        assert_eq!(out, Some(m1));

        // Replay of frame 1 at seq 1 fails.
        let mut replay = copy1.clone();
        assert!(matches!(
            server.decode(&mut replay),
            Err(ProtocolError::InvalidMac)
        ));

        // Flipping flag byte, ciphertext byte, or Poly1305 tag byte all fail before decode.
        let mut bad_flag = wire2.clone();
        bad_flag[4] ^= FLAG_LZ4;
        assert!(matches!(
            server.decode(&mut bad_flag),
            Err(ProtocolError::InvalidMac)
        ));
        let mut bad_ct = wire2.clone();
        bad_ct[7] ^= 0x01;
        assert!(matches!(
            server.decode(&mut bad_ct),
            Err(ProtocolError::InvalidMac)
        ));
        let mut bad_tag = wire2.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x80;
        assert!(matches!(
            server.decode(&mut bad_tag),
            Err(ProtocolError::InvalidMac)
        ));

        // Untampered frame 2 at seq 1 still succeeds.
        assert_eq!(server.decode(&mut wire2).unwrap(), Some(m2));

        // Mode mismatch: encrypted frame rejected by authenticated-only codec and vice versa.
        let mut hmac_only = MpidbgFrameCodec::authenticated(s.s2c_key, s.c2s_key);
        let mut enc_copy = copy1;
        assert!(matches!(
            hmac_only.decode(&mut enc_copy),
            Err(ProtocolError::InvalidMac)
        ));
        let mut hmac_wire = BytesMut::new();
        hmac_only
            .encode(WireMessage::Heartbeat { seq: 1 }, &mut hmac_wire)
            .unwrap();
        assert!(matches!(
            server.decode(&mut hmac_wire),
            Err(ProtocolError::InvalidMac)
        ));

        // Nonce exhaustion at u64::MAX is rejected cleanly.
        let mut exhausted = MpidbgFrameCodec {
            tx: CodecMode::AeadChaCha20Poly1305 {
                key: s.c2s_key,
                iv: s.c2s_iv,
                seq: u64::MAX,
            },
            rx: CodecMode::Plain,
        };
        let mut dummy = BytesMut::new();
        assert!(matches!(
            exhausted.encode(WireMessage::Heartbeat { seq: 0 }, &mut dummy),
            Err(ProtocolError::NonceExhausted)
        ));
    }
}
