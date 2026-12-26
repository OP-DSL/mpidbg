//! Non-destructive live Linux `aarch64` stack sampler using `PTRACE_SEIZE` +
//! `PTRACE_INTERRUPT`, `PTRACE_GETREGSET(NT_PRSTATUS)`, `/proc/<pid>/mem`, and `NodeSymbolCache`
//! (`.eh_frame` CFI + AAPCS64 frame-pointer fallback + `rt_sigreturn` frame recovery).

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use crate::cache::{
    is_canonical_user_addr_aarch64, step_frame_pointer_aarch64, strip_pac_aarch64,
    Aarch64UnwindRegs, NodeSymbolCache,
};
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use crate::maps::ProcMaps;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use anyhow::{bail, Result};
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use mpidbg_protocol::StackFrameWire;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use std::fs::File;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use std::os::unix::fs::FileExt;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use std::ptr;

/// Linux ARM64 signal-return trampoline `__kernel_rt_sigreturn`:
/// `mov x8, #139` (`d2801168`) followed by `svc #0` (`d4000001`).
/// Also checks `pc + 4` to tolerate a leading `bti c` or `nop`.
pub fn is_aarch64_rt_sigreturn_code(read_u64: &impl Fn(u64) -> Option<u64>, pc: u64) -> bool {
    const MOV_X8_139_SVC_0: u64 = 0xd400_0001_d280_1168;
    if pc == 0 || !pc.is_multiple_of(4) {
        return false;
    }
    read_u64(pc) == Some(MOV_X8_139_SVC_0) || read_u64(pc.wrapping_add(4)) == Some(MOV_X8_139_SVC_0)
}

/// Walks an AAPCS64 frame-pointer chain returning `(addr, exact_pc)` pairs up to `max_depth`.
///
/// `exact_pc` is `true` for the leaf PC, signal-return trampolines, and the interrupted instruction
/// immediately behind a signal trampoline; all normal caller return addresses have `exact_pc =
/// false` so callers look up `addr - 1` during symbolization.
pub fn walk_aarch64_raw_pcs(
    pc: u64,
    fp: u64,
    lr: u64,
    max_depth: usize,
    is_exec: impl Fn(u64) -> bool,
    read_u64: impl Fn(u64) -> Option<u64>,
) -> Vec<(u64, bool)> {
    if max_depth == 0 || pc == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(max_depth.min(16));
    out.push((pc, true));
    if max_depth == 1 {
        return out;
    }

    // Leaf-function capture: when stopped inside a frameless leaf (such as glibc `syscall()`),
    // `lr` holds the caller return address while `fp` still points to the caller's frame record
    // whose saved LR differs from `lr`.
    let saved_lr = if fp != 0 && fp.is_multiple_of(8) {
        read_u64(fp.wrapping_add(8))
    } else {
        None
    };
    if lr != 0 && Some(lr) != saved_lr {
        let lr_sigret = is_aarch64_rt_sigreturn_code(&read_u64, lr);
        if lr_sigret {
            out.push((lr, true));
            return out;
        }
        if is_exec(lr.saturating_sub(1)) {
            out.push((lr, false));
        }
    }

    // Walk AAPCS64 frame records `(next_fp, ret_addr)` at `fp` and `fp + 8`.
    // Do NOT require `next_fp > cur_fp`: `crash_guard.so` runs on `sigaltstack` in `.bss`, so
    // unwinding out of a signal handler can jump in either address direction.
    // Stop at `__kernel_rt_sigreturn`: on AAPCS64 a faulting leaf function has no frame record,
    // so `rt_sigframe.fp` skips it and lands on its caller; stopping here lets crash triage fall
    // back to the kernel-saved `fault_pc` (`ucontext.pc`).
    let mut cur_fp = fp;
    let mut visited: Vec<u64> = Vec::with_capacity(max_depth.min(32));
    while out.len() < max_depth {
        if cur_fp == 0 || !cur_fp.is_multiple_of(8) || visited.contains(&cur_fp) {
            break;
        }
        visited.push(cur_fp);
        let Some(next_fp) = read_u64(cur_fp) else {
            break;
        };
        let Some(ret_addr) = read_u64(cur_fp.wrapping_add(8)) else {
            break;
        };
        if ret_addr == 0 {
            break;
        }
        if is_aarch64_rt_sigreturn_code(&read_u64, ret_addr) {
            out.push((ret_addr, true));
            break;
        }
        if !is_exec(ret_addr.saturating_sub(1)) {
            break;
        }
        out.push((ret_addr, false));
        cur_fp = next_fp;
    }

    out
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[repr(C)]
#[derive(Default, Copy, Clone)]
struct UserPtRegs {
    regs: [u64; 31],
    sp: u64,
    pc: u64,
    pstate: u64,
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
struct PtraceSeizeGuard {
    pid: libc::pid_t,
    attached: bool,
    keep_stopped: bool,
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
impl PtraceSeizeGuard {
    fn seize_and_interrupt(pid: u32, keep_stopped: bool) -> Result<Self> {
        let cpid = pid as libc::pid_t;
        // SAFETY: `PTRACE_SEIZE` attaches without injecting `SIGSTOP`.
        let rc = unsafe {
            libc::ptrace(
                libc::PTRACE_SEIZE,
                cpid,
                ptr::null_mut::<libc::c_void>(),
                ptr::null_mut::<libc::c_void>(),
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            bail!("ptrace(PTRACE_SEIZE, pid={pid}) failed: {err}");
        }

        let mut guard = Self {
            pid: cpid,
            attached: true,
            keep_stopped,
        };

        let irc = unsafe {
            libc::ptrace(
                libc::PTRACE_INTERRUPT,
                cpid,
                ptr::null_mut::<libc::c_void>(),
                ptr::null_mut::<libc::c_void>(),
            )
        };
        if irc != 0 {
            let err = std::io::Error::last_os_error();
            bail!("ptrace(PTRACE_INTERRUPT, pid={pid}) failed: {err}");
        }

        loop {
            let mut status: libc::c_int = 0;
            let w = unsafe { libc::waitpid(cpid, &mut status, libc::__WALL) };
            if w == cpid {
                break;
            }
            if w < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                guard.detach();
                bail!("waitpid(pid={pid}) after PTRACE_INTERRUPT failed: {err}");
            }
        }

        Ok(guard)
    }

    fn get_regs(&self) -> Result<Aarch64UnwindRegs> {
        let mut regs = UserPtRegs::default();
        let mut iov = libc::iovec {
            iov_base: &mut regs as *mut UserPtRegs as *mut libc::c_void,
            iov_len: std::mem::size_of::<UserPtRegs>(),
        };
        // SAFETY: `iov` points to a valid writable `UserPtRegs` buffer for `NT_PRSTATUS`.
        let rc = unsafe {
            libc::ptrace(
                libc::PTRACE_GETREGSET,
                self.pid,
                libc::NT_PRSTATUS as *mut libc::c_void,
                &mut iov as *mut libc::iovec as *mut libc::c_void,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            bail!(
                "ptrace(PTRACE_GETREGSET, NT_PRSTATUS, pid={}) failed: {err}",
                self.pid
            );
        }
        let mut out = Aarch64UnwindRegs::default();
        for (i, v) in regs.regs.iter().enumerate() {
            out.regs[i] = Some(*v);
        }
        out.regs[Aarch64UnwindRegs::SP] = Some(regs.sp);
        out.pc = Some(regs.pc);
        Ok(out)
    }

    fn get_pac_insn_mask(&self) -> u64 {
        #[repr(C)]
        #[derive(Default, Copy, Clone)]
        struct UserPacMask {
            data_mask: u64,
            insn_mask: u64,
        }
        const NT_ARM_PAC_MASK: usize = 0x406;
        let mut mask = UserPacMask::default();
        let mut iov = libc::iovec {
            iov_base: &mut mask as *mut UserPacMask as *mut libc::c_void,
            iov_len: std::mem::size_of::<UserPacMask>(),
        };
        // SAFETY: `iov` points to a valid writable `UserPacMask` buffer for `NT_ARM_PAC_MASK`.
        let rc = unsafe {
            libc::ptrace(
                libc::PTRACE_GETREGSET,
                self.pid,
                NT_ARM_PAC_MASK as *mut libc::c_void,
                &mut iov as *mut libc::iovec as *mut libc::c_void,
            )
        };
        if rc == 0 {
            mask.insn_mask
        } else {
            0
        }
    }

    fn detach(&mut self) {
        if self.attached {
            // `PTRACE_INTERRUPT` stops in `PTRACE_EVENT_STOP`, where Linux `PTRACE_DETACH`
            // ignores the `data` signal argument. If `keep_stopped` is requested, queue
            // `SIGSTOP` via `kill` immediately before detaching so the process remains in `'T'`.
            if self.keep_stopped {
                unsafe {
                    let _ = libc::kill(self.pid, libc::SIGSTOP);
                }
            }
            unsafe {
                let _ = libc::ptrace(
                    libc::PTRACE_DETACH,
                    self.pid,
                    ptr::null_mut::<libc::c_void>(),
                    ptr::null_mut::<libc::c_void>(),
                );
            }
            self.attached = false;
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
impl Drop for PtraceSeizeGuard {
    fn drop(&mut self) {
        self.detach();
    }
}

/// Samples the live call stack of `pid` (up to `max_depth` frames) on Linux `aarch64`.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn sample_process_stack(
    pid: u32,
    max_depth: usize,
    cache: &NodeSymbolCache,
) -> Result<Vec<StackFrameWire>> {
    sample_process_stack_opts(pid, max_depth, false, cache)
}

/// Restores the interrupted register context from a Linux AArch64 `rt_sigframe` at `sp`.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn step_rt_sigreturn_aarch64(
    sp: u64,
    pac_insn_mask: u64,
    mut read_u64: impl FnMut(u64) -> Option<u64>,
) -> Option<Aarch64UnwindRegs> {
    // Kernel ABI: `struct rt_sigframe { siginfo_t info; ucontext_t uc; }` lives at `sp`.
    let mcontext_off = std::mem::size_of::<libc::siginfo_t>()
        + std::mem::offset_of!(libc::ucontext_t, uc_mcontext);
    let mcontext_base = sp.checked_add(mcontext_off as u64)?;
    let regs_base =
        mcontext_base.checked_add(std::mem::offset_of!(libc::mcontext_t, regs) as u64)?;
    let sp_addr = mcontext_base.checked_add(std::mem::offset_of!(libc::mcontext_t, sp) as u64)?;
    let pc_addr = mcontext_base.checked_add(std::mem::offset_of!(libc::mcontext_t, pc) as u64)?;

    let restored_pc = strip_pac_aarch64(read_u64(pc_addr)?, pac_insn_mask);
    let restored_sp = read_u64(sp_addr)?;
    if !is_canonical_user_addr_aarch64(restored_pc)
        || !restored_pc.is_multiple_of(4)
        || !is_canonical_user_addr_aarch64(restored_sp)
    {
        return None;
    }

    let mut next = Aarch64UnwindRegs::default();
    for i in 0..31usize {
        let addr = regs_base.checked_add((i * 8) as u64)?;
        next.regs[i] = read_u64(addr);
    }
    next.regs[Aarch64UnwindRegs::SP] = Some(restored_sp);
    next.pc = Some(restored_pc);
    Some(next)
}

/// Samples the live call stack of `pid` on Linux `aarch64`; if `keep_stopped` is true, sends
/// `SIGSTOP` before detaching so an already-paused target rank stays paused.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn sample_process_stack_opts(
    pid: u32,
    max_depth: usize,
    keep_stopped: bool,
    cache: &NodeSymbolCache,
) -> Result<Vec<StackFrameWire>> {
    let maps = ProcMaps::from_pid(pid)?;
    let mut guard = PtraceSeizeGuard::seize_and_interrupt(pid, keep_stopped)?;
    let mut cur_regs = guard.get_regs()?;
    let pac_insn_mask = guard.get_pac_insn_mask();
    let mem_file = File::open(format!("/proc/{pid}/mem")).ok();

    let read_u64 = |addr: u64| -> Option<u64> {
        let f = mem_file.as_ref()?;
        let mut buf = [0u8; 8];
        f.read_exact_at(&mut buf, addr).ok()?;
        Some(u64::from_le_bytes(buf))
    };

    let mut frames: Vec<StackFrameWire> = Vec::new();
    let mut prev_was_sigreturn = false;
    for step_idx in 0..max_depth {
        let Some(pc) = cur_regs.pc() else {
            break;
        };
        if pc == 0 || frames.len() >= max_depth {
            break;
        }

        let is_sigreturn = maps
            .module_path_for(pc)
            .and_then(|(reg, mp)| {
                let m = cache.get_or_load(mp).ok()?;
                let sym = m.lookup_symtab(m.vaddr_to_svma(pc, reg))?;
                Some(matches!(
                    sym,
                    "__kernel_rt_sigreturn" | "__restore_rt" | "__sigtramp"
                ))
            })
            .unwrap_or(false)
            || is_aarch64_rt_sigreturn_code(&read_u64, pc);

        // For normal caller frames (`step_idx > 0`), `pc` is the return address after `bl`/`blr`;
        // for leaf frames, signal trampolines, and the interrupted instruction immediately behind
        // a signal trampoline, look up the exact `pc`.
        let lookup_vaddr = if step_idx == 0 || is_sigreturn || prev_was_sigreturn {
            pc
        } else {
            pc.saturating_sub(4)
        };
        prev_was_sigreturn = is_sigreturn;

        let leaf_lr_fallback = |cur: &Aarch64UnwindRegs| -> Option<Aarch64UnwindRegs> {
            if step_idx != 0 {
                return None;
            }
            let lr = strip_pac_aarch64(cur.lr()?, pac_insn_mask);
            if lr == 0 || lr == pc || !lr.is_multiple_of(4) {
                return None;
            }
            if !maps.find_region(lr).is_some_and(|r| r.is_executable()) {
                return None;
            }
            let mut n = *cur;
            n.pc = Some(lr);
            n.regs[Aarch64UnwindRegs::X30] = None;
            Some(n)
        };

        let next_regs = if is_sigreturn {
            frames.push(StackFrameWire {
                level: frames.len() as u32,
                addr: pc,
                func: "__kernel_rt_sigreturn".into(),
                file: None,
                fullname: None,
                line: None,
            });
            cur_regs
                .sp()
                .and_then(|sp| step_rt_sigreturn_aarch64(sp, pac_insn_mask, read_u64))
        } else if let Some((region, mod_path)) = maps.module_path_for(lookup_vaddr) {
            if let Ok(module) = cache.get_or_load(mod_path) {
                let svma = module.vaddr_to_svma(lookup_vaddr, region);
                let mut resolved = module.symbolize_svma(pc, svma, frames.len() as u32);
                let hit_entry = resolved.iter().any(|f| f.func == "_start");
                frames.append(&mut resolved);
                if hit_entry || frames.len() >= max_depth {
                    break;
                }
                module
                    .step_eh_frame_aarch64(svma, &cur_regs, pac_insn_mask, read_u64)
                    .or_else(|| step_frame_pointer_aarch64(&cur_regs, pac_insn_mask, read_u64))
                    .or_else(|| leaf_lr_fallback(&cur_regs))
            } else {
                frames.push(StackFrameWire {
                    level: frames.len() as u32,
                    addr: pc,
                    func: format!("0x{pc:x}"),
                    file: None,
                    fullname: None,
                    line: None,
                });
                step_frame_pointer_aarch64(&cur_regs, pac_insn_mask, read_u64)
                    .or_else(|| leaf_lr_fallback(&cur_regs))
            }
        } else {
            frames.push(StackFrameWire {
                level: frames.len() as u32,
                addr: pc,
                func: "[vdso]".into(),
                file: None,
                fullname: None,
                line: None,
            });
            step_frame_pointer_aarch64(&cur_regs, pac_insn_mask, read_u64)
                .or_else(|| leaf_lr_fallback(&cur_regs))
        };

        let Some(nr) = next_regs else {
            break;
        };
        cur_regs = nr;
    }

    guard.detach();
    frames.truncate(max_depth);
    Ok(frames)
}

/// Samples multiple `(rank, pid)` processes concurrently on a Linux `aarch64` compute node
/// (up to 8 worker threads) sharing a single `NodeSymbolCache`.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn sample_ranks_parallel(
    rank_pids: &[(u32, u32)],
    max_depth: usize,
    cache: &NodeSymbolCache,
) -> Vec<(u32, Result<Vec<StackFrameWire>>)> {
    if rank_pids.len() <= 1 {
        return rank_pids
            .iter()
            .map(|&(rank, pid)| (rank, sample_process_stack(pid, max_depth, cache)))
            .collect();
    }
    let workers = rank_pids.len().min(8);
    let chunk_size = rank_pids.len().div_ceil(workers);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in rank_pids.chunks(chunk_size) {
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .map(|&(rank, pid)| (rank, sample_process_stack(pid, max_depth, cache)))
                    .collect::<Vec<_>>()
            }));
        }
        let mut out = Vec::with_capacity(rank_pids.len());
        for h in handles {
            if let Ok(mut part) = h.join() {
                out.append(&mut part);
            }
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn recognises_aarch64_sigreturn_trampoline() {
        let mut mem: HashMap<u64, u64> = HashMap::new();
        mem.insert(0x1000, 0xd400_0001_d280_1168); // mov x8, #139; svc #0
        mem.insert(0x2000, 0x0000_0000_d503_245f); // bti c; ...
        mem.insert(0x2004, 0xd400_0001_d280_1168); // mov x8, #139; svc #0
        let read = |addr: u64| mem.get(&addr).copied();

        assert!(is_aarch64_rt_sigreturn_code(&read, 0x1000));
        assert!(is_aarch64_rt_sigreturn_code(&read, 0x2000));
        assert!(!is_aarch64_rt_sigreturn_code(&read, 0x1002));
        assert!(!is_aarch64_rt_sigreturn_code(&read, 0x3000));
        assert!(!is_aarch64_rt_sigreturn_code(&read, 0));
    }

    #[test]
    fn walks_leaf_lr_and_non_monotonic_sigaltstack_chain() {
        let mut mem: HashMap<u64, u64> = HashMap::new();
        let is_exec = |addr: u64| (0x40_0000..0x50_0000).contains(&addr);

        // Leaf PC in syscall() -> lr in cg_stop_after_init -> fp chain through altstack (low addr)
        // back up to main stack (high addr).
        let pc = 0x41_0004;
        let lr = 0x42_0010;
        let fp_cg = 0x10_0020; // sigaltstack in .bss (lower than main stack)
        let fp_mpi = 0x70_0020;
        let fp_main = 0x70_0060;

        mem.insert(fp_cg, fp_mpi);
        mem.insert(fp_cg + 8, 0x43_0020); // MPI_Init
        mem.insert(fp_mpi, fp_main);
        mem.insert(fp_mpi + 8, 0x44_0030); // main
        mem.insert(fp_main, 0);
        mem.insert(fp_main + 8, 0);

        let pcs = walk_aarch64_raw_pcs(pc, fp_cg, lr, 8, is_exec, |a| mem.get(&a).copied());
        assert_eq!(
            pcs,
            vec![
                (0x41_0004, true),
                (0x42_0010, false),
                (0x43_0020, false),
                (0x44_0030, false),
            ]
        );
    }

    #[test]
    fn avoids_duplicate_lr_and_stops_on_cycles_or_non_exec() {
        let mut mem: HashMap<u64, u64> = HashMap::new();
        let is_exec = |addr: u64| (0x40_0000..0x50_0000).contains(&addr);

        // Non-leaf: saved LR at fp+8 equals register lr -> do not emit twice.
        mem.insert(0x80_0010, 0x80_0030);
        mem.insert(0x80_0018, 0x42_0010);
        // Cycle back to 0x80_0010.
        mem.insert(0x80_0030, 0x80_0010);
        mem.insert(0x80_0038, 0x43_0020);

        let pcs = walk_aarch64_raw_pcs(0x41_0000, 0x80_0010, 0x42_0010, 10, is_exec, |a| {
            mem.get(&a).copied()
        });
        assert_eq!(
            pcs,
            vec![(0x41_0000, true), (0x42_0010, false), (0x43_0020, false)]
        );

        // Non-executable return address terminates cleanly.
        let mut bad_mem: HashMap<u64, u64> = HashMap::new();
        bad_mem.insert(0x80_0010, 0x80_0030);
        bad_mem.insert(0x80_0018, 0x99_0000);
        let pcs2 = walk_aarch64_raw_pcs(0x41_0000, 0x80_0010, 0, 10, is_exec, |a| {
            bad_mem.get(&a).copied()
        });
        assert_eq!(pcs2, vec![(0x41_0000, true)]);
    }

    #[test]
    fn stops_at_rt_sigreturn_instead_of_skipping_leaf_fault_frame() {
        let mut mem: HashMap<u64, u64> = HashMap::new();
        let is_exec = |addr: u64| (0x40_0000..0x50_0000).contains(&addr);

        let sigret = 0x90_0000; // [vdso]
        mem.insert(sigret, 0xd400_0001_d280_1168); // mov x8, #139; svc #0
        mem.insert(0x10_0020, 0x70_0020); // crash handler -> sigframe fp
        mem.insert(0x10_0028, sigret); // crash handler saved LR = __kernel_rt_sigreturn
        mem.insert(0x70_0020, 0);
        mem.insert(0x70_0028, 0x44_0030); // caller (main) — must NOT be emitted

        let pcs = walk_aarch64_raw_pcs(0x41_0000, 0x10_0020, 0x42_0010, 10, is_exec, |a| {
            mem.get(&a).copied()
        });
        assert_eq!(
            pcs,
            vec![(0x41_0000, true), (0x42_0010, false), (sigret, true)]
        );
    }
}
