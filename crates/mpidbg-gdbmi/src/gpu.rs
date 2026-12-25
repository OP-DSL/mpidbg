//! GPU device-focus adapters for `cuda-gdb` and `rocgdb` (`WI-015`).
//!
//! * CUDA: `cuda kernel block thread device sm warp lane` prints the focus as
//!   `kernel 0, block (0,0,0), thread (0,0,0), device 0, sm 0, warp 0, lane 0`, and
//!   `info cuda warps` marks the focused warp with `*` followed by its active / divergent lane
//!   masks. Outside device code it prints `Focus not set on any active CUDA kernel.`
//! * AMDGPU (`rocgdb`): each wavefront is a GDB thread whose `target-id` is
//!   `AMDGPU Wave <agent>:<queue>:<dispatch>:<wave> (<wg-x>,<wg-y>,<wg-z>)/<wave-in-group>`; the
//!   lane comes from `$_lane`, the work-item position from `$_lane_workgroup_pos`, and the
//!   execution mask from the `$exec` register.

use mpidbg_protocol::GpuFocusWire;
use std::path::{Path, PathBuf};

fn triple(s: &str) -> Option<[u32; 3]> {
    let inner = s.trim().strip_prefix('(')?.split(')').next()?;
    let v: Vec<u32> = inner
        .split(',')
        .map(|p| p.trim().parse().ok())
        .collect::<Option<_>>()?;
    (v.len() == 3).then(|| [v[0], v[1], v[2]])
}

fn after<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let i = text.find(key)?;
    Some(text[i + key.len()..].trim_start())
}

fn num_after(text: &str, key: &str) -> Option<u32> {
    let rest = after(text, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Parses `cuda kernel block thread device sm warp lane` output (+ optional `info cuda warps`).
pub fn parse_cuda_focus(focus_text: &str, warps_text: Option<&str>) -> Option<GpuFocusWire> {
    let line = focus_text
        .lines()
        .find(|l| l.contains("device") && l.contains("lane"))?;
    let mut f = GpuFocusWire {
        vendor: "CUDA".into(),
        device: num_after(line, "device ")?,
        sm: num_after(line, "sm "),
        warp: num_after(line, "warp ")?,
        lane: num_after(line, "lane ")?,
        block: triple(after(line, "block ")?)?,
        thread: after(line, "thread ").and_then(triple),
        kernel: num_after(line, "kernel ").map(|k| format!("kernel {k}")),
        ..Default::default()
    };
    if let Some(w) = warps_text {
        // `*  0        0xffffffff           0x00000000 0x00007fffd583de80      0  (0,0,0) ...`
        if let Some(cols) = w
            .lines()
            .map(str::trim_start)
            .find(|l| l.starts_with('*'))
            .map(|l| l[1..].split_whitespace().collect::<Vec<_>>())
        {
            f.active_mask = cols
                .get(1)
                .filter(|c| c.starts_with("0x"))
                .map(|c| c.to_string());
            f.divergent_mask = cols
                .get(2)
                .filter(|c| c.starts_with("0x"))
                .map(|c| c.to_string());
        }
    }
    Some(f)
}

/// Coordinates of an AMDGPU wavefront from its GDB thread `target-id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmdWave {
    pub agent: u32,
    pub queue: u32,
    pub dispatch: u32,
    pub wave: u32,
    pub workgroup: [u32; 3],
    pub wave_in_group: Option<u32>,
}

/// Parses `AMDGPU Wave 1:2:1:1 (0,0,0)/0` (`rocgdb` thread `target-id`).
pub fn parse_amdgpu_wave(target_id: &str) -> Option<AmdWave> {
    let rest = after(target_id, "AMDGPU Wave")?;
    let mut it = rest.splitn(2, ' ');
    let ids: Vec<u32> = it
        .next()?
        .split(':')
        .map(|p| p.parse().ok())
        .collect::<Option<_>>()?;
    if ids.len() != 4 {
        return None;
    }
    let tail = it.next().unwrap_or("").trim();
    let workgroup = triple(tail)?;
    let wave_in_group = tail.split(")/").nth(1).and_then(|n| n.trim().parse().ok());
    Some(AmdWave {
        agent: ids[0],
        queue: ids[1],
        dispatch: ids[2],
        wave: ids[3],
        workgroup,
        wave_in_group,
    })
}

/// Builds the AMDGPU focus from a wave `target-id` and the values of `$_lane`, `$exec` and
/// `$_lane_workgroup_pos` (each optional: older `rocgdb` lack some convenience variables).
pub fn amdgpu_focus(
    target_id: &str,
    lane: Option<&str>,
    exec: Option<&str>,
    workitem: Option<&str>,
    kernel: Option<&str>,
) -> Option<GpuFocusWire> {
    let w = parse_amdgpu_wave(target_id)?;
    let exec_hex = exec.and_then(|e| {
        let e = e.trim();
        let v = if let Some(h) = e.strip_prefix("0x") {
            u64::from_str_radix(h, 16).ok()?
        } else {
            e.parse::<i128>().ok().map(|v| v as u64)?
        };
        Some(format!("0x{v:016x}"))
    });
    Some(GpuFocusWire {
        vendor: "AMDGPU".into(),
        device: w.agent,
        sm: Some(w.dispatch),
        warp: w.wave,
        lane: lane.and_then(|l| l.trim().parse().ok()).unwrap_or(0),
        block: w.workgroup,
        thread: workitem.and_then(|s| triple(s.trim().trim_matches('"'))),
        kernel: kernel.map(str::to_string),
        active_mask: exec_hex,
        divergent_mask: None,
    })
}

/// GPU runtime a target executable was built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuRuntime {
    Cuda,
    Rocm,
}

/// Detects CUDA / HIP device code (fat-binary sections) or runtime libraries in an ELF file.
pub fn detect_gpu_runtime(exe: &Path) -> Option<GpuRuntime> {
    let data = std::fs::read(exe).ok()?;
    let has = |needle: &[u8]| data.windows(needle.len()).any(|w| w == needle);
    if has(b".nv_fatbin") || has(b"__nv_relfatbin") || has(b"libcudart.so") {
        return Some(GpuRuntime::Cuda);
    }
    if has(b".hip_fatbin") || has(b"libamdhip64.so") {
        return Some(GpuRuntime::Rocm);
    }
    None
}

fn which(prog: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(prog))
        .find(|p| p.is_file())
}

/// Locates the vendor debugger for `rt`: `PATH`, then the toolkit's install prefix.
pub fn find_gpu_debugger(rt: GpuRuntime) -> Option<PathBuf> {
    let (prog, envs, defaults): (&str, &[&str], &[&str]) = match rt {
        GpuRuntime::Cuda => (
            "cuda-gdb",
            &["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDATOOLKIT_HOME"],
            &["/usr/local/cuda"],
        ),
        GpuRuntime::Rocm => ("rocgdb", &["ROCM_PATH", "ROCM_HOME"], &["/opt/rocm"]),
    };
    which(prog).or_else(|| {
        envs.iter()
            .filter_map(|e| std::env::var_os(e).map(PathBuf::from))
            .chain(defaults.iter().map(PathBuf::from))
            .map(|d| d.join("bin").join(prog))
            .find(|p| p.is_file())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{parse_mi_line, AsyncKind, MiRecord};

    // Captured from cuda-gdb 12.3 on a V100 (cl, wald).
    const CUDA_FOCUS: &str =
        "kernel 0, block (1,0,0), thread (5,0,0), device 0, sm 2, warp 0, lane 5\n";
    const CUDA_WARPS: &str = "  Wp Active Lanes Mask Divergent Lanes Mask          Active PC Kernel BlockIdx First Active ThreadIdx \n\
Device 0 SM 2\n\
*  0        0xffffffff           0x00000000 0x00007fffd583de80      0  (1,0,0)                (0,0,0) \n\
   1        0xffffffff           0x00000000 0x00007fffd583de80      0  (1,0,0)               (32,0,0) \n";

    #[test]
    fn parses_cuda_focus_and_focused_warp_masks() {
        let f = parse_cuda_focus(CUDA_FOCUS, Some(CUDA_WARPS)).unwrap();
        assert_eq!((f.device, f.sm, f.warp, f.lane), (0, Some(2), 0, 5));
        assert_eq!(f.block, [1, 0, 0]);
        assert_eq!(f.thread, Some([5, 0, 0]));
        assert_eq!(f.active_mask.as_deref(), Some("0xffffffff"));
        assert_eq!(
            f.describe(),
            "CUDA dev 0 sm 2 warp 0 lane 5 · block (1,0,0) thread (5,0,0) · active lanes 0xffffffff (32/32)"
        );
        assert!(parse_cuda_focus("Focus not set on any active CUDA kernel.\n", None).is_none());
    }

    /// Recorded `rocgdb` (ROCm 6.x) MI session: kernel breakpoint hit, then the focus queries the
    /// adapter issues (`-thread-info`, `$_lane`, `$exec`, `$_lane_workgroup_pos`), then a
    /// memory-violation stop on another wave.
    const ROCGDB_SESSION: &[&str] = &[
        r#"=thread-group-started,id="i1",pid="41213""#,
        r#"=thread-created,id="1",group-id="i1""#,
        r#"=library-loaded,id="file:///opt/rocm/lib/libamdhip64.so.6",target-name="/opt/rocm/lib/libamdhip64.so.6",host-name="/opt/rocm/lib/libamdhip64.so.6",symbols-loaded="0",thread-group="i1""#,
        r#"=thread-created,id="5",group-id="i1""#,
        r#"=thread-created,id="6",group-id="i1""#,
        r#"=breakpoint-modified,bkpt={number="1",type="breakpoint",disp="keep",enabled="y",addr="0x00007ffff7e01128",func="saxpy_kernel(int, double, double const*, double*)",file="saxpy_hip.cpp",fullname="/home/u/saxpy_hip.cpp",line="11",thread-groups=["i1"],times="1",original-location="saxpy_hip.cpp:11"}"#,
        r#"*stopped,reason="breakpoint-hit",disp="keep",bkptno="1",frame={addr="0x00007ffff7e01128",func="saxpy_kernel",args=[{name="n",value="256"}],file="saxpy_hip.cpp",fullname="/home/u/saxpy_hip.cpp",line="11",arch="amdgcn:amdgcn-amd-amdhsa--gfx90a"},thread-id="6",stopped-threads="all",core="0""#,
        r#"7^done,threads=[{id="6",target-id="AMDGPU Wave 1:2:1:1 (2,0,0)/0",frame={level="0",addr="0x00007ffff7e01128",func="saxpy_kernel",file="saxpy_hip.cpp",line="11",arch="amdgcn:amdgcn-amd-amdhsa--gfx90a"},state="stopped"}],current-thread-id="6""#,
        r#"8^done,value="5""#,
        r#"9^done,value="18446744073709551615""#,
        r#"10^done,value="\"(5,0,0)\"""#,
        r#"*stopped,reason="signal-received",signal-name="SIGSEGV",signal-meaning="Segmentation fault",frame={addr="0x00007ffff7e01180",func="saxpy_kernel",args=[],file="saxpy_hip.cpp",fullname="/home/u/saxpy_hip.cpp",line="15",arch="amdgcn:amdgcn-amd-amdhsa--gfx90a"},thread-id="9",stopped-threads="all""#,
        r#"11^done,threads=[{id="9",target-id="AMDGPU Wave 1:2:1:4 (3,0,0)/0",frame={level="0",func="saxpy_kernel",line="15"},state="stopped"}],current-thread-id="9""#,
        r#"12^done,value="0""#,
        r#"13^done,value="0x0000000000000001""#,
        r#"14^error,msg="History has not yet reached $_lane_workgroup_pos.""#,
    ];

    #[test]
    fn rocgdb_recorded_session_parses_and_adapts_wave_coordinates() {
        let recs: Vec<MiRecord> = ROCGDB_SESSION
            .iter()
            .map(|l| parse_mi_line(l).unwrap_or_else(|e| panic!("{l}: {e}")))
            .collect();
        // Replay: after each `*stopped`, the next four results answer the adapter's queries.
        let mut focuses = Vec::new();
        let mut stop_signals = Vec::new();
        let mut i = 0;
        while i < recs.len() {
            if let MiRecord::Async {
                kind: AsyncKind::Exec,
                class,
                results,
                ..
            } = &recs[i]
            {
                if class == "stopped" {
                    stop_signals.push(
                        results
                            .get("signal-name")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                    );
                    let kernel = results
                        .get("frame")
                        .and_then(|f| f.get_str("func"))
                        .map(str::to_string);
                    let val = |k: usize| -> Option<String> {
                        match recs.get(i + k)? {
                            MiRecord::Result { results, .. } => results
                                .get("value")
                                .and_then(|v| v.as_str())
                                .map(str::to_string),
                            _ => None,
                        }
                    };
                    let tid = match &recs[i + 1] {
                        MiRecord::Result { results, .. } => results
                            .get("threads")
                            .and_then(|t| t.as_list())
                            .and_then(|l| l.first())
                            .and_then(|t| t.get_str("target-id"))
                            .map(str::to_string),
                        _ => None,
                    }
                    .unwrap();
                    focuses.push(
                        amdgpu_focus(
                            &tid,
                            val(2).as_deref(),
                            val(3).as_deref(),
                            val(4).as_deref(),
                            kernel.as_deref(),
                        )
                        .unwrap(),
                    );
                    i += 5;
                    continue;
                }
            }
            i += 1;
        }
        assert_eq!(focuses.len(), 2);
        let a = &focuses[0];
        assert_eq!(
            (a.device, a.sm, a.warp, a.lane, a.block),
            (1, Some(1), 1, 5, [2, 0, 0])
        );
        assert_eq!(a.thread, Some([5, 0, 0]));
        assert_eq!(a.active_mask.as_deref(), Some("0xffffffffffffffff"));
        assert_eq!(
            a.describe(),
            "AMDGPU dev 1 dispatch 1 wave 1 lane 5 · workgroup (2,0,0) thread (5,0,0) · active lanes 0xffffffffffffffff (64/64)"
        );
        let b = &focuses[1];
        assert_eq!((b.warp, b.lane, b.block, b.thread), (4, 0, [3, 0, 0], None));
        assert_eq!(b.active_mask.as_deref(), Some("0x0000000000000001"));
        assert_eq!(stop_signals, vec![None, Some("SIGSEGV".to_string())]);
        assert_eq!(
            parse_amdgpu_wave("AMDGPU Wave 2:1:7:12 (0,3,1)/5"),
            Some(AmdWave {
                agent: 2,
                queue: 1,
                dispatch: 7,
                wave: 12,
                workgroup: [0, 3, 1],
                wave_in_group: Some(5)
            })
        );
        assert!(parse_amdgpu_wave("Thread 0x7ffff (LWP 4242)").is_none());
    }
}
