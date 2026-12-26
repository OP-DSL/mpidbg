use super::*;

pub(super) fn read_proc_rss_bytes(pid: u32) -> u64 {
    let Ok(text) = fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb.saturating_mul(1024);
        }
    }
    0
}

/// `(used_bytes, limit_bytes)` of the nearest memory-limited cgroup this process belongs to, found through
/// `/proc/self/cgroup` (a job's limit lives in its own cgroup, e.g. a Slurm `job_N`, not at the root). Used bytes
/// leave out inactive file cache, which the kernel reclaims before it kills anything, so a job that has merely read
/// a lot of data does not look like one running out of memory. `None` when no enclosing cgroup has a limit.
fn cgroup_memory_status() -> Option<(u64, u64)> {
    use std::path::Path;
    let cg = fs::read_to_string("/proc/self/cgroup").ok()?;
    let read_u64 = |p: &Path| fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let stat = |dir: &Path, key: &str| -> u64 {
        fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|t| {
                t.lines()
                    .find_map(|l| l.strip_prefix(key)?.trim().parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    // cgroup v2: `0::/path`
    for line in cg.lines() {
        if let Some(path) = line.strip_prefix("0::") {
            let root = Path::new("/sys/fs/cgroup");
            let mut dir = root.join(path.trim_start_matches('/'));
            loop {
                if let Some(max) = read_u64(&dir.join("memory.max")) {
                    if max > 0 && max < (1u64 << 60) {
                        let cur = read_u64(&dir.join("memory.current"))?;
                        return Some((cur.saturating_sub(stat(&dir, "inactive_file ")), max));
                    }
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
    }
    // cgroup v1: `N:memory:/path` (possibly `N:cpu,memory:/path`)
    for line in cg.lines() {
        let mut it = line.splitn(3, ':');
        let (_, ctrl, path) = (it.next(), it.next(), it.next());
        if ctrl.is_some_and(|c| c.split(',').any(|x| x == "memory")) {
            let root = Path::new("/sys/fs/cgroup/memory");
            let mut dir = root.join(path.unwrap_or("/").trim_start_matches('/'));
            loop {
                if let Some(lim) = read_u64(&dir.join("memory.limit_in_bytes")) {
                    if lim > 0 && lim < (1u64 << 55) {
                        let used = read_u64(&dir.join("memory.usage_in_bytes"))?;
                        return Some((
                            used.saturating_sub(stat(&dir, "total_inactive_file ")),
                            lim,
                        ));
                    }
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
    }
    None
}

/// Reads `(used_bytes, limit_bytes)` for this node/cgroup (own cgroup v2 -> own cgroup v1 -> `/proc/meminfo`,
/// `WI-081`).
pub(super) fn read_node_memory_status() -> Option<(u64, u64)> {
    if let Some(r) = cgroup_memory_status() {
        return Some(r);
    }
    // 3. `/proc/meminfo` (`MemTotal` vs `MemAvailable`)
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let total = total_kb?.saturating_mul(1024);
    let avail = avail_kb.unwrap_or(0).saturating_mul(1024);
    Some((total.saturating_sub(avail), total))
}

pub(super) fn hostname_string() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "node".into())
}

pub(super) fn read_heap_live_bytes_fast(path: &str) -> Option<u64> {
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    if !is_own_regular_file(std::path::Path::new(path)) {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let mut buf = [0u8; 16];
    std::io::Read::read_exact(&mut f, &mut buf).ok()?;
    let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    if magic != MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(buf[8..16].try_into().unwrap()))
}

/// Returns `true` when the rank's heap-tracker shared-memory header has its magic intact and
/// `pid == 0`, meaning `heap_tracker_fini()` has written `.maps`/`.gpu` and is ready for the
/// daemon to symbolize and push final exit stats before the process terminates.
pub(super) fn heap_shm_is_finished(path: &str) -> bool {
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    let Ok(mut f) = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    else {
        return false;
    };
    let Ok(m) = f.metadata() else {
        return false;
    };
    if !m.file_type().is_file() || m.uid() != unsafe { libc::geteuid() } {
        return false;
    }
    let mut buf = [0u8; 48];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let pid = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    magic == MAGIC && pid == 0
}

/// Sets the exit-ACK bit (`4`) in `struct mpidbg_heap_stats::sites_enabled` (offset 72) so a rank
/// parked in `heap_tracker_fini()` with `MPIDBG_HEAP_EXIT_ACK=1` can finish exiting once the
/// daemon has symbolized and pushed its final heap/GPU stats upstream.
pub(super) fn ack_heap_shm_exit(path: &str) {
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    const EXIT_ACK_BIT: u64 = 4;
    let Ok(f) = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    else {
        return;
    };
    let Ok(m) = f.metadata() else {
        return;
    };
    if !m.file_type().is_file() || m.uid() != unsafe { libc::geteuid() } || m.len() < 80 {
        return;
    }
    let mut magic_buf = [0u8; 8];
    if f.read_exact_at(&mut magic_buf, 0).is_err() || u64::from_le_bytes(magic_buf) != MAGIC {
        return;
    }
    let mut flags_buf = [0u8; 8];
    if f.read_exact_at(&mut flags_buf, 72).is_err() {
        return;
    }
    let flags = u64::from_le_bytes(flags_buf);
    if (flags & EXIT_ACK_BIT) == 0 {
        let _ = f.write_all_at(&(flags | EXIT_ACK_BIT).to_le_bytes(), 72);
    }
}

fn format_site_frame(
    pc: u64,
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Option<String> {
    if let Some(m) = maps {
        if let Some((region, mod_path)) = m.module_path_for(pc) {
            let mod_s = mod_path.to_string_lossy();
            if mod_s.contains("heap_tracker") {
                return None;
            }
            if let Ok(module) = cache.get_or_load(mod_path) {
                let svma = module.vaddr_to_svma(pc.saturating_sub(1), region);
                if let Some(fr) = module.symbolize_svma(pc, svma, 0).into_iter().next() {
                    if fr.func.contains("heap_tracker") {
                        return None;
                    }
                    let loc = match (fr.fullname.as_deref().or(fr.file.as_deref()), fr.line) {
                        (Some(f), Some(ln)) => {
                            let short = module.short_source_name(f);
                            format!("{} ({short}:{ln})", fr.func)
                        }
                        _ => fr.func,
                    };
                    return Some(loc);
                }
            }
        }
    }
    Some(format!("0x{pc:x}"))
}

/// Reads a heap-tracker shared-memory file (`struct mpidbg_heap_stats`, v1 48 B or v2 96 B + 512 sites)
/// and symbolizes the top allocation call sites out of process (`WI-018`, `WI-077`).
pub(super) fn read_heap_sample(
    path: &str,
    pid: u32,
    cache: &NodeSymbolCache,
) -> Option<mpidbg_protocol::HeapSampleWire> {
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    const HEADER_V2_BYTES: usize = 96;
    const SITE_BYTES: usize = 112;

    let bytes = read_own_file(path, HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < 48 {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    if w(0) != MAGIC {
        return None;
    }
    let live_bytes = w(8);
    let peak_bytes = w(16);
    let allocs = w(24);
    let frees = w(32);
    let finished = w(40) == 0;
    let rss_bytes = if finished {
        0
    } else {
        read_proc_rss_bytes(pid)
    };

    let mut cum_alloc_bytes = live_bytes;
    let mut cum_free_bytes = 0u64;
    let mut top_sites: Vec<mpidbg_protocol::HeapSiteWire> = Vec::new();
    let mut total_sites: u32 = 0;
    let mut attached_after_start = false;

    if bytes.len() >= HEADER_V2_BYTES && w(48) >= 2 {
        cum_alloc_bytes = w(56);
        cum_free_bytes = w(64);
        let sites_flags = w(72);
        let sites_enabled = (sites_flags & 1) != 0;
        attached_after_start = (sites_flags & 2) != 0;
        let max_sites = (bytes.len() - HEADER_V2_BYTES) / SITE_BYTES;
        if sites_enabled && max_sites > 0 {
            struct RawSite {
                live: u64,
                cum: u64,
                allocs: u64,
                frees: u64,
                pcs: Vec<u64>,
            }
            let mut raw_sites: Vec<RawSite> = Vec::new();
            for i in 0..max_sites {
                let off = HEADER_V2_BYTES + i * SITE_BYTES;
                let hash = w(off);
                if hash == 0 {
                    continue;
                }
                let live = w(off + 8);
                let cum = w(off + 16);
                let s_allocs = w(off + 24);
                let s_frees = w(off + 32);
                if live == 0 && cum == 0 {
                    continue;
                }
                let depth = u32::from_le_bytes(bytes[off + 40..off + 44].try_into().unwrap()).min(8)
                    as usize;
                let mut pcs = Vec::with_capacity(depth);
                for k in 0..depth {
                    let pc = w(off + 48 + k * 8);
                    if pc > 0x1000 {
                        pcs.push(pc);
                    }
                }
                if !pcs.is_empty() {
                    raw_sites.push(RawSite {
                        live,
                        cum,
                        allocs: s_allocs,
                        frees: s_frees,
                        pcs,
                    });
                }
            }
            raw_sites.sort_by(|a, b| b.live.cmp(&a.live).then_with(|| b.cum.cmp(&a.cum)));
            total_sites = raw_sites.len().min(u32::MAX as usize) as u32;
            let maps = if finished {
                read_own_text(format!("{path}.maps"), HEAP_SIDE_FILE_MAX)
                    .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
            } else {
                mpidbg_unwind::ProcMaps::from_pid(pid).ok().or_else(|| {
                    read_own_text(format!("{path}.maps"), HEAP_SIDE_FILE_MAX)
                        .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
                })
            };
            for rs in raw_sites.into_iter().take(24) {
                let chain: Vec<String> = rs
                    .pcs
                    .iter()
                    .filter_map(|&pc| format_site_frame(pc, maps.as_ref(), cache))
                    .collect();
                let location = chain
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("0x{:x}", rs.pcs[0]));
                top_sites.push(mpidbg_protocol::HeapSiteWire {
                    location,
                    call_chain: chain,
                    live_bytes: rs.live,
                    cum_bytes: rs.cum,
                    allocs: rs.allocs,
                    frees: rs.frees,
                });
            }
        }
    }

    let gpu_memory = read_gpu_memory_sample(&format!("{path}.gpu"), pid, finished, cache);

    Some(mpidbg_protocol::HeapSampleWire {
        live_bytes,
        peak_bytes,
        allocs,
        frees,
        finished,
        cum_alloc_bytes,
        cum_free_bytes,
        rss_bytes,
        top_sites,
        attached_after_start,
        gpu_memory,
        total_sites,
    })
}

/// Reads `${MPIDBG_HEAP_PREFIX}<pid>.gpu` (`struct mpidbg_gpu_stats`, `WI-082`) and symbolizes
/// host allocation call sites for CUDA / HIP device allocations.
fn read_gpu_memory_sample(
    gpu_path: &str,
    pid: u32,
    finished: bool,
    cache: &NodeSymbolCache,
) -> Option<mpidbg_protocol::GpuMemorySampleWire> {
    const GPU_MAGIC: u64 = 0x4d50_4442_4750_554d; // "MPDBGPUM"
    const HDR_BYTES: usize = 64;
    const MAX_DEVS: usize = 16;
    const DEV_BYTES: usize = 64;
    const SITE_BYTES: usize = 120;
    const SITES_OFF: usize = HDR_BYTES + MAX_DEVS * DEV_BYTES;

    let bytes = read_own_file(gpu_path, HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < SITES_OFF {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    if w(0) != GPU_MAGIC {
        return None;
    }
    let backend_bits = w(24);
    let backend = match backend_bits & 3 {
        1 => "CUDA".to_string(),
        2 => "HIP".to_string(),
        3 => "CUDA+HIP".to_string(),
        _ => "GPU".to_string(),
    };
    let dev_count = (w(32) as usize).min(MAX_DEVS);
    let total_live_bytes = w(48);
    let total_peak_bytes = w(56);

    let mut devices = Vec::new();
    for d in 0..dev_count {
        let off = HDR_BYTES + d * DEV_BYTES;
        let allocs = w(off + 32);
        let frees = w(off + 40);
        let live_bytes = w(off);
        let peak_bytes = w(off + 8);
        if allocs == 0 && frees == 0 && live_bytes == 0 && peak_bytes == 0 {
            continue;
        }
        devices.push(mpidbg_protocol::GpuDeviceUsageWire {
            device_id: d as u32,
            live_bytes,
            peak_bytes,
            cum_alloc_bytes: w(off + 16),
            cum_free_bytes: w(off + 24),
            allocs,
            frees,
            managed_live_bytes: w(off + 48),
            pinned_live_bytes: w(off + 56),
        });
    }

    let max_sites = (bytes.len() - SITES_OFF) / SITE_BYTES;
    struct RawGpuSite {
        device_id: u32,
        alloc_kind: u32,
        live: u64,
        cum: u64,
        allocs: u64,
        frees: u64,
        pcs: Vec<u64>,
    }
    let mut raw_sites: Vec<RawGpuSite> = Vec::new();
    for i in 0..max_sites {
        let off = SITES_OFF + i * SITE_BYTES;
        if w(off) == 0 {
            continue;
        }
        let live = w(off + 8);
        let cum = w(off + 16);
        if live == 0 && cum == 0 {
            continue;
        }
        let allocs = w(off + 24);
        let frees = w(off + 32);
        let device_id = u32_at(off + 40);
        let alloc_kind = u32_at(off + 44);
        let depth = (u32_at(off + 48) as usize).min(8);
        let mut pcs = Vec::with_capacity(depth);
        for k in 0..depth {
            let pc = w(off + 56 + k * 8);
            if pc > 0x1000 {
                pcs.push(pc);
            }
        }
        if !pcs.is_empty() {
            raw_sites.push(RawGpuSite {
                device_id,
                alloc_kind,
                live,
                cum,
                allocs,
                frees,
                pcs,
            });
        }
    }
    raw_sites.sort_by(|a, b| b.live.cmp(&a.live).then_with(|| b.cum.cmp(&a.cum)));

    let base_path = gpu_path.strip_suffix(".gpu").unwrap_or(gpu_path);
    let maps = if finished {
        read_own_text(format!("{base_path}.maps"), HEAP_SIDE_FILE_MAX)
            .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
    } else {
        mpidbg_unwind::ProcMaps::from_pid(pid).ok().or_else(|| {
            read_own_text(format!("{base_path}.maps"), HEAP_SIDE_FILE_MAX)
                .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
        })
    };

    let mut top_sites = Vec::new();
    let total_sites: u32 = raw_sites.len().min(u32::MAX as usize) as u32;
    for rs in raw_sites.into_iter().take(24) {
        let chain: Vec<String> = rs
            .pcs
            .iter()
            .filter_map(|&pc| format_site_frame(pc, maps.as_ref(), cache))
            .collect();
        let location = chain
            .first()
            .cloned()
            .unwrap_or_else(|| format!("0x{:x}", rs.pcs[0]));
        let alloc_kind = match rs.alloc_kind {
            1 => "managed",
            2 => "pinned",
            _ => "device",
        }
        .to_string();
        top_sites.push(mpidbg_protocol::GpuSiteWire {
            device_id: rs.device_id,
            alloc_kind,
            location,
            call_chain: chain,
            live_bytes: rs.live,
            cum_bytes: rs.cum,
            allocs: rs.allocs,
            frees: rs.frees,
        });
    }

    if devices.is_empty() && top_sites.is_empty() && total_peak_bytes == 0 {
        return None;
    }
    Some(mpidbg_protocol::GpuMemorySampleWire {
        backend,
        total_live_bytes,
        total_peak_bytes,
        devices,
        top_sites,
        total_sites,
    })
}

/// Matched allocation/quarantine record from `${MPIDBG_HEAP_PREFIX}<pid>.blocks` (`WI-079`, `WI-080`).
struct MatchedBlock {
    user_addr: u64,
    req_size: u64,
    state: u32,
    in_user_range: bool,
    offset: i64,
    alloc_stack: Vec<String>,
    free_stack: Vec<String>,
}

fn symbolize_pc_list(
    pcs: &[u64],
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Vec<String> {
    pcs.iter()
        .copied()
        .filter(|&pc| pc > 0x1000)
        .filter_map(|pc| format_site_frame(pc, maps, cache))
        .collect()
}

/// Scans `${prefix}${pid}.blocks` for the newest record matching `addr` (either inside
/// `[user_addr, user_addr + req_size)` or inside `[guard_lo, guard_hi)`).
fn lookup_block_for_addr(
    prefix: &str,
    pid: u32,
    addr: u64,
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Option<MatchedBlock> {
    const MAGIC: u64 = 0x4d50_4442_424c_4b53; // "MPDBBLKS"
    const HDR_BYTES: usize = 32;
    const REC_BYTES: usize = 144;

    let bytes = read_own_file(format!("{prefix}{pid}.blocks"), HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < HDR_BYTES + REC_BYTES {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    if w(0) != MAGIC {
        return None;
    }
    let cap = ((bytes.len() - HDR_BYTES) / REC_BYTES).min(w(16) as usize);

    struct RawMatchedBlock {
        user_addr: u64,
        req_size: u64,
        state: u32,
        in_user_range: bool,
        offset: i64,
        apcs: Vec<u64>,
        fpcs: Vec<u64>,
    }
    let mut best_seq = 0u32;
    let mut best: Option<RawMatchedBlock> = None;
    for i in 0..cap {
        let off = HDR_BYTES + i * REC_BYTES;
        let state = u32_at(off + 32);
        if state == 0 {
            continue;
        }
        let user_addr = w(off);
        let req_size = w(off + 8);
        let guard_lo = w(off + 16);
        let guard_hi = w(off + 24);
        let seq = u32_at(off + 44);
        let end = user_addr.saturating_add(req_size.max(1));
        let in_user = addr >= user_addr && addr < end;
        let in_guard = !in_user && guard_lo > 0 && addr >= guard_lo && addr < guard_hi;
        if !in_user && !in_guard {
            continue;
        }
        let is_live = matches!(state, 1 | 3 | 4 | 6);
        let prev_live = best
            .as_ref()
            .is_some_and(|b| matches!(b.state, 1 | 3 | 4 | 6));
        let better = match &best {
            None => true,
            Some(_) if is_live && !prev_live => true,
            Some(_) if !is_live && prev_live => false,
            Some(_) => seq >= best_seq,
        };
        if better {
            let adepth = (u32_at(off + 36) as usize).min(6);
            let fdepth = (u32_at(off + 40) as usize).min(6);
            let mut apcs = Vec::with_capacity(adepth);
            for k in 0..adepth {
                apcs.push(w(off + 48 + k * 8));
            }
            let mut fpcs = Vec::with_capacity(fdepth);
            for k in 0..fdepth {
                fpcs.push(w(off + 96 + k * 8));
            }
            let byte_off = (addr as i128 - user_addr as i128) as i64;
            best_seq = seq;
            best = Some(RawMatchedBlock {
                user_addr,
                req_size,
                state,
                in_user_range: in_user,
                offset: byte_off,
                apcs,
                fpcs,
            });
        }
    }
    let b = best?;
    Some(MatchedBlock {
        user_addr: b.user_addr,
        req_size: b.req_size,
        state: b.state,
        in_user_range: b.in_user_range,
        offset: b.offset,
        alloc_stack: symbolize_pc_list(&b.apcs, maps, cache),
        free_stack: symbolize_pc_list(&b.fpcs, maps, cache),
    })
}

/// Parses `/tmp/mpidbg-heaperr-<pid>.info` written by `heap_tracker.c` right before `SIGSTOP` (`WI-079`).
pub(super) fn read_heap_error_file(
    pid: u32,
    cache: &NodeSymbolCache,
) -> Option<(StopReason, Option<StackFrameWire>)> {
    let path = PathBuf::from(format!("/tmp/mpidbg-heaperr-{pid}.info"));
    let text = read_own_text(&path, HEAP_ERR_FILE_MAX)?;
    let _ = fs::remove_file(&path);

    let mut kind = String::from("HEAP_ERROR");
    let mut bad_addr = 0u64;
    let mut block_addr = 0u64;
    let mut block_size = 0u64;
    let mut offset = 0i64;
    let mut detect_pcs = Vec::new();
    let mut alloc_pcs = Vec::new();
    let mut free_pcs = Vec::new();

    let parse_pcs = |s: &str| -> Vec<u64> {
        s.split(',')
            .filter_map(|tok| {
                let t = tok.trim().trim_start_matches("0x");
                (!t.is_empty()).then(|| u64::from_str_radix(t, 16).ok())?
            })
            .collect()
    };

    for line in text.lines() {
        if let Some(v) = line.strip_prefix("kind=") {
            kind = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("bad_addr=") {
            bad_addr = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("block_addr=") {
            block_addr = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("block_size=") {
            block_size = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("offset=") {
            offset = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("detect_pcs=") {
            detect_pcs = parse_pcs(v);
        } else if let Some(v) = line.strip_prefix("alloc_pcs=") {
            alloc_pcs = parse_pcs(v);
        } else if let Some(v) = line.strip_prefix("free_pcs=") {
            free_pcs = parse_pcs(v);
        }
    }

    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    let detect_stack = symbolize_pc_list(&detect_pcs, maps.as_ref(), cache);
    let alloc_stack = symbolize_pc_list(&alloc_pcs, maps.as_ref(), cache);
    let free_stack = symbolize_pc_list(&free_pcs, maps.as_ref(), cache);

    let summary = if block_addr != 0 {
        format!(
            "{kind} at 0x{bad_addr:x} (offset {offset:+} of {block_size}-byte block at 0x{block_addr:x})"
        )
    } else {
        format!("{kind} at 0x{bad_addr:x} (not a valid heap allocation)")
    };

    let top_frame = detect_pcs
        .first()
        .copied()
        .and_then(|pc| mpidbg_unwind::symbolize_process_pc(pid, pc, cache));

    Some((
        StopReason::HeapError {
            kind,
            summary,
            alloc_stack,
            free_stack,
            detect_stack,
        },
        top_frame,
    ))
}

/// Checks whether a `SIGSEGV`/`SIGBUS` caught by `crash_guard` hit a `--heap-check` guard page or
/// `free-protect` quarantined block, upgrading it to `StopReason::HeapError` with alloc/free stacks (`WI-079`).
pub(super) fn maybe_upgrade_sigsegv_to_heap_error(
    prefix: &str,
    pid: u32,
    sig_name: &str,
    meaning: &str,
    top_frame: Option<&StackFrameWire>,
    cache: &NodeSymbolCache,
) -> Option<StopReason> {
    if sig_name != "SIGSEGV" && sig_name != "SIGBUS" {
        return None;
    }
    let addr_hex = meaning
        .split("addr=")
        .nth(1)?
        .split([',', ')', ' '])
        .next()?
        .trim()
        .trim_start_matches("0x");
    let fault_addr = u64::from_str_radix(addr_hex, 16).ok()?;
    if fault_addr < 0x1000 {
        return None;
    }
    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    let blk = lookup_block_for_addr(prefix, pid, fault_addr, maps.as_ref(), cache)?;
    // state: 3=live_guard_after, 4=live_guard_before, 5=freed_protected, 2=freed
    let kind = if blk.state == 5 || (blk.state == 2 && blk.in_user_range) {
        "FREE_PROTECT_UAF"
    } else if !blk.in_user_range && blk.offset < 0 {
        "GUARD_PAGE_UNDERFLOW"
    } else if !blk.in_user_range {
        "GUARD_PAGE_OVERFLOW"
    } else {
        return None;
    };
    let summary = format!(
        "{kind} ({sig_name}) at 0x{fault_addr:x} (offset {:+} of {}-byte block at 0x{:x})",
        blk.offset, blk.req_size, blk.user_addr
    );
    let detect_stack = top_frame
        .map(|f| {
            let loc = match (&f.file, f.line) {
                (Some(fl), Some(ln)) => format!("{} ({fl}:{ln})", f.func),
                _ => f.func.clone(),
            };
            vec![loc]
        })
        .unwrap_or_default();
    Some(StopReason::HeapError {
        kind: kind.into(),
        summary,
        alloc_stack: blk.alloc_stack,
        free_stack: blk.free_stack,
        detect_stack,
    })
}

/// Evaluates a GDB inferior function call (`dlopen`, `mpidbg_heap_attach_init`) with a hard
/// timeout and unwind recovery (`WI-105`). If a rank was stopped holding a glibc malloc/loader
/// lock and the inferior call deadlocks, `SIGINT` interrupts it and GDB unwinds the dummy frame
/// (`set unwindonsignal on`); if GDB itself remains unresponsive, the wedged session is dropped
pub(super) fn parse_gdb_pointer_addr(val: &str) -> Option<u64> {
    let t = val.trim();
    if let Ok(n) = t.parse::<u64>() {
        return Some(n);
    }
    if let Some(pos) = t.find("0x") {
        let hex: String = t[pos + 2..]
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .collect();
        if !hex.is_empty() {
            return u64::from_str_radix(&hex, 16).ok();
        }
    }
    None
}

/// Classifies `addr` in `pid` into `null`, `live heap`, `freed heap`, `fencepost`, `stack`,
/// `global`, `mapped file`, `gpu`, `heap (untracked)`, or `unmapped` (`WI-080`).
pub(super) fn classify_pointer_for_pid(
    prefix: Option<&str>,
    pid: u32,
    expr: &str,
    addr: u64,
    cache: &NodeSymbolCache,
) -> mpidbg_protocol::PointerInfoWire {
    use mpidbg_protocol::PointerInfoWire;

    if addr == 0 {
        return PointerInfoWire {
            expr: expr.to_string(),
            addr: 0,
            kind: "null".into(),
            dangling: false,
            block_addr: None,
            block_size: None,
            offset: None,
            detail: "NULL pointer".into(),
            alloc_stack: Vec::new(),
            free_stack: Vec::new(),
        };
    }

    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    if let Some(pref) = prefix {
        if let Some(blk) = lookup_block_for_addr(pref, pid, addr, maps.as_ref(), cache) {
            let (kind, dangling, detail) = if !blk.in_user_range {
                let side = if blk.offset < 0 { "before" } else { "after" };
                (
                    "fencepost".to_string(),
                    true,
                    format!(
                        "fencepost/guard zone ({:+} B {side} {}-byte block at 0x{:x})",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 6 {
                (
                    "gpu".to_string(),
                    false,
                    format!(
                        "offset {:+} of live GPU {}-byte allocation at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 7 {
                (
                    "gpu (freed)".to_string(),
                    true,
                    format!(
                        "offset {:+} of freed GPU {}-byte allocation at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 2 || blk.state == 5 {
                let prot = if blk.state == 5 {
                    " [free-protected]"
                } else {
                    ""
                };
                (
                    "freed heap".to_string(),
                    true,
                    format!(
                        "offset {:+} of freed {}-byte block at 0x{:x}{prot}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else {
                (
                    "live heap".to_string(),
                    false,
                    format!(
                        "offset {:+} of live {}-byte block at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            };
            return PointerInfoWire {
                expr: expr.to_string(),
                addr,
                kind,
                dangling,
                block_addr: Some(blk.user_addr),
                block_size: Some(blk.req_size),
                offset: Some(blk.offset),
                detail,
                alloc_stack: blk.alloc_stack,
                free_stack: blk.free_stack,
            };
        }
    }

    // Fall back to raw `/proc/<pid>/maps` classification (stack, heap, global, mapped file, anonymous, GPU).
    if let Ok(raw_maps) = fs::read_to_string(format!("/proc/{pid}/maps")) {
        let mut prev_seg: Option<(u64, u64, String, String)> = None;
        for line in raw_maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range) = parts.next() else { continue };
            let Some(perms) = parts.next() else { continue };
            let Some(off_str) = parts.next() else {
                continue;
            };
            let _dev = parts.next();
            let _ino = parts.next();
            let label = parts.collect::<Vec<_>>().join(" ");
            let Some((s_hex, e_hex)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                u64::from_str_radix(s_hex, 16),
                u64::from_str_radix(e_hex, 16),
            ) else {
                continue;
            };
            if addr < start || addr >= end {
                prev_seg = Some((start, end, perms.to_string(), label));
                continue;
            }
            let file_off = u64::from_str_radix(off_str, 16).unwrap_or(0);
            let rel_off = addr - start;

            if label.starts_with("[stack") {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "stack".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some((end - addr) as i64),
                    detail: format!("{label} ({} B below stack top)", end - addr),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if label == "[heap]" {
                // On non-PIE binaries Linux may merge the executable's anonymous `.bss` tail into
                // the adjacent `[heap]` VMA; check the preceding file-backed segment's ELF PT_LOAD
                // `mem_size` so static/BSS globals are classified as `global`, not `heap (untracked)`.
                if let Some((p_start, p_end, _, ref p_label)) = prev_seg {
                    if p_end == start && p_label.starts_with('/') && perms.starts_with("rw") {
                        if let Some(m) = maps.as_ref() {
                            if let Some((reg, mod_path)) = m.module_path_for(p_start) {
                                if let Ok(elf) = cache.get_or_load(mod_path) {
                                    let base_svma = elf.vaddr_to_svma(p_start, reg);
                                    let svma =
                                        base_svma.saturating_add(addr.saturating_sub(p_start));
                                    if elf.is_bss_svma(svma) {
                                        let clean_prev =
                                            p_label.strip_suffix(" (deleted)").unwrap_or(p_label);
                                        let base_name =
                                            clean_prev.rsplit('/').next().unwrap_or(clean_prev);
                                        let detail = match elf.lookup_symtab(svma) {
                                            Some(sym)
                                                if sym != "_end"
                                                    && sym != "__end__"
                                                    && sym != "end" =>
                                            {
                                                format!(
                                                    "BSS symbol `{sym}` in {base_name} [{perms}]"
                                                )
                                            }
                                            _ => format!(
                                                "BSS / static data in {base_name} [{perms}] (+0x{rel_off:x})"
                                            ),
                                        };
                                        return PointerInfoWire {
                                            expr: expr.to_string(),
                                            addr,
                                            kind: "global".into(),
                                            dangling: false,
                                            block_addr: Some(start),
                                            block_size: Some(end - start),
                                            offset: Some(rel_off as i64),
                                            detail,
                                            alloc_stack: Vec::new(),
                                            free_stack: Vec::new(),
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "heap (untracked)".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: "in [heap] (launch with --heap or --heap-check for block bounds & alloc/free stacks)".into(),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            let lower = label.to_ascii_lowercase();
            if lower.contains("/dev/nvidia")
                || lower.contains("/dev/kfd")
                || lower.contains("nvidia-uvm")
                || lower.contains("amdkfd")
            {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "gpu".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: format!("GPU device mapping `{label}` [{perms}] (+0x{rel_off:x})"),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if label.starts_with('/') {
                let clean = label.strip_suffix(" (deleted)").unwrap_or(&label);
                let base_name = clean.rsplit('/').next().unwrap_or(clean);
                // Check if address resolves to a global symbol inside the ELF module.
                if let Some(m) = maps.as_ref() {
                    if let Some((reg, mod_path)) = m.module_path_for(addr) {
                        if let Ok(elf) = cache.get_or_load(mod_path) {
                            let svma = elf.vaddr_to_svma(addr, reg);
                            if let Some(sym) = elf.lookup_symtab(svma) {
                                return PointerInfoWire {
                                    expr: expr.to_string(),
                                    addr,
                                    kind: "global".into(),
                                    dangling: false,
                                    block_addr: Some(start),
                                    block_size: Some(end - start),
                                    offset: Some(rel_off as i64),
                                    detail: format!("symbol `{sym}` in {base_name} [{perms}]"),
                                    alloc_stack: Vec::new(),
                                    free_stack: Vec::new(),
                                };
                            }
                        }
                    }
                }
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "mapped file".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some((file_off + rel_off) as i64),
                    detail: format!("{base_name} +0x{:x} [{perms}]", file_off + rel_off),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            // Anonymous mapping: distinguish guard pages, ELF `.bss` extensions (large static /
            // Fortran module arrays), guarded thread stacks (OpenMP/pthreads), and general anon mmaps (`BUG-027`).
            if perms == "---p" {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "fencepost".into(),
                    dangling: true,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: format!(
                        "anonymous guard page [{perms}] (size {} B, +0x{rel_off:x})",
                        end - start
                    ),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if let Some((p_start, p_end, ref p_perms, ref p_label)) = prev_seg {
                if p_end == start && p_label.starts_with('/') && perms.starts_with("rw") {
                    let clean_prev = p_label.strip_suffix(" (deleted)").unwrap_or(p_label);
                    let base_name = clean_prev.rsplit('/').next().unwrap_or(clean_prev);
                    if let Some(m) = maps.as_ref() {
                        if let Some((reg, mod_path)) = m.module_path_for(p_start) {
                            if let Ok(elf) = cache.get_or_load(mod_path) {
                                let base_svma = elf.vaddr_to_svma(p_start, reg);
                                let svma = base_svma.saturating_add(addr.saturating_sub(p_start));
                                if let Some(sym) = elf.lookup_symtab(svma) {
                                    return PointerInfoWire {
                                        expr: expr.to_string(),
                                        addr,
                                        kind: "global".into(),
                                        dangling: false,
                                        block_addr: Some(start),
                                        block_size: Some(end - start),
                                        offset: Some(rel_off as i64),
                                        detail: format!(
                                            "BSS symbol `{sym}` in {base_name} [{perms}]"
                                        ),
                                        alloc_stack: Vec::new(),
                                        free_stack: Vec::new(),
                                    };
                                }
                            }
                        }
                    }
                    return PointerInfoWire {
                        expr: expr.to_string(),
                        addr,
                        kind: "anonymous".into(),
                        dangling: false,
                        block_addr: Some(start),
                        block_size: Some(end - start),
                        offset: Some(rel_off as i64),
                        detail: format!(
                            "anonymous BSS/data mapping adjacent to {base_name} [{perms}] (size {} B, +0x{rel_off:x})",
                            end - start
                        ),
                        alloc_stack: Vec::new(),
                        free_stack: Vec::new(),
                    };
                }
                if p_end == start && p_perms == "---p" && perms.starts_with("rw") {
                    return PointerInfoWire {
                        expr: expr.to_string(),
                        addr,
                        kind: "anonymous".into(),
                        dangling: false,
                        block_addr: Some(start),
                        block_size: Some(end - start),
                        offset: Some(rel_off as i64),
                        detail: format!(
                            "anonymous mapping (guarded / thread stack) [{perms}] (size {} B, +0x{rel_off:x})",
                            end - start
                        ),
                        alloc_stack: Vec::new(),
                        free_stack: Vec::new(),
                    };
                }
            }
            return PointerInfoWire {
                expr: expr.to_string(),
                addr,
                kind: "anonymous".into(),
                dangling: false,
                block_addr: Some(start),
                block_size: Some(end - start),
                offset: Some(rel_off as i64),
                detail: format!(
                    "anonymous mapping [{perms}] (size {} B, +0x{rel_off:x})",
                    end - start
                ),
                alloc_stack: Vec::new(),
                free_stack: Vec::new(),
            };
        }
    }

    PointerInfoWire {
        expr: expr.to_string(),
        addr,
        kind: "unmapped".into(),
        dangling: true,
        block_addr: None,
        block_size: None,
        offset: None,
        detail: format!("0x{addr:x} is not in any mapped region (wild/dangling pointer)"),
        alloc_stack: Vec::new(),
        free_stack: Vec::new(),
    }
}
