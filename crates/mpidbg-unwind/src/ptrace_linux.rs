//! Non-destructive live Linux `x86_64` stack sampler using `PTRACE_SEIZE` +
//! `PTRACE_INTERRUPT`, `/proc/<pid>/mem`, and `NodeSymbolCache` (`.eh_frame` CFI + DWARF4/5).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::cache::{step_frame_pointer_x86_64, NodeSymbolCache, X86_64UnwindRegs};
use crate::maps::ProcMaps;
use anyhow::{bail, Context, Result};
use mpidbg_protocol::StackFrameWire;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::ptr;

struct PtraceSeizeGuard {
    pid: libc::pid_t,
    attached: bool,
    keep_stopped: bool,
}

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

    fn get_regs(&self) -> Result<X86_64UnwindRegs> {
        let mut uregs: libc::user_regs_struct = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::ptrace(
                libc::PTRACE_GETREGS,
                self.pid,
                ptr::null_mut::<libc::c_void>(),
                &mut uregs as *mut libc::user_regs_struct as *mut libc::c_void,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            bail!("ptrace(PTRACE_GETREGS, pid={}) failed: {err}", self.pid);
        }

        Ok(X86_64UnwindRegs {
            regs: [
                Some(uregs.rax),
                Some(uregs.rdx),
                Some(uregs.rcx),
                Some(uregs.rbx),
                Some(uregs.rsi),
                Some(uregs.rdi),
                Some(uregs.rbp),
                Some(uregs.rsp),
                Some(uregs.r8),
                Some(uregs.r9),
                Some(uregs.r10),
                Some(uregs.r11),
                Some(uregs.r12),
                Some(uregs.r13),
                Some(uregs.r14),
                Some(uregs.r15),
                Some(uregs.rip),
            ],
        })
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

impl Drop for PtraceSeizeGuard {
    fn drop(&mut self) {
        self.detach();
    }
}

/// Samples the live call stack of `pid` (up to `max_depth` frames) using the node-shared
/// `NodeSymbolCache`, immediately detaching cleanly without injecting signals.
pub fn sample_process_stack(
    pid: u32,
    max_depth: usize,
    cache: &NodeSymbolCache,
) -> Result<Vec<StackFrameWire>> {
    sample_process_stack_opts(pid, max_depth, false, cache)
}

/// Samples the live call stack of `pid`; if `keep_stopped` is true, `PTRACE_DETACH`
/// delivers `SIGSTOP` so an already-paused target rank stays paused.
/// x86-64 signal-return trampoline `__restore_rt`: `mov $0xf,%rax; syscall` (`48 c7 c0 0f 00 00 00 0f 05`).
fn is_restore_rt_code(read_u64: &impl Fn(u64) -> Option<u64>, rip: u64) -> bool {
    const FIRST8: u64 = 0x0f00_0000_0fc0_c748;
    read_u64(rip) == Some(FIRST8) && read_u64(rip + 8).is_some_and(|w| w & 0xff == 0x05)
}

pub fn sample_process_stack_opts(
    pid: u32,
    max_depth: usize,
    keep_stopped: bool,
    cache: &NodeSymbolCache,
) -> Result<Vec<StackFrameWire>> {
    let maps = ProcMaps::from_pid(pid)?;
    let mut guard = PtraceSeizeGuard::seize_and_interrupt(pid, keep_stopped)?;
    let mut cur_regs = guard.get_regs()?;
    let mem_file = File::open(format!("/proc/{pid}/mem"))
        .with_context(|| format!("Failed opening /proc/{pid}/mem"))?;

    let read_u64 = |addr: u64| -> Option<u64> {
        let mut buf = [0u8; 8];
        mem_file.read_exact_at(&mut buf, addr).ok()?;
        Some(u64::from_le_bytes(buf))
    };

    let mut frames: Vec<StackFrameWire> = Vec::new();
    let mut prev_was_sigreturn = false;
    for step_idx in 0..max_depth {
        let Some(rip) = cur_regs.rip() else {
            break;
        };
        if rip == 0 || frames.len() >= max_depth {
            break;
        }

        // Check whether `rip` lands directly on a signal return trampoline (`__restore_rt`),
        // which starts at byte +0 of its FDE and was NOT entered via a `call` instruction!
        let is_sigreturn = maps
            .module_path_for(rip)
            .and_then(|(reg, mp)| {
                let m = cache.get_or_load(mp).ok()?;
                let sym = m.lookup_symtab(m.vaddr_to_svma(rip, reg))?;
                Some(matches!(
                    sym,
                    "__restore_rt" | "__kernel_rt_sigreturn" | "__sigtramp"
                ))
            })
            .unwrap_or(false)
            // Stripped libc (Debian/Ubuntu) has no `__restore_rt` symbol: recognise it by its code.
            || is_restore_rt_code(&read_u64, rip);

        // For normal caller frames (`step_idx > 0`), `rip` is the return address *after* `call`;
        // for leaf (`step_idx == 0`), signal trampolines, AND the exact faulting instruction
        // interrupted by a signal, use exact `rip`!
        let lookup_vaddr = if step_idx == 0 || is_sigreturn || prev_was_sigreturn {
            rip
        } else {
            rip.saturating_sub(1)
        };
        prev_was_sigreturn = is_sigreturn;

        let next_regs = if let Some((region, mod_path)) = maps.module_path_for(lookup_vaddr) {
            if let Ok(module) = cache.get_or_load(mod_path) {
                let svma = module.vaddr_to_svma(lookup_vaddr, region);
                let mut resolved = module.symbolize_svma(rip, svma, frames.len() as u32);
                if is_sigreturn {
                    // Name an anonymous trampoline frame so crash triage strips it like a symbolised one.
                    if let Some(f) = resolved.first_mut().filter(|f| f.func.contains("0x")) {
                        f.func = "__restore_rt".into();
                    }
                }
                let hit_entry = resolved.iter().any(|f| f.func == "_start");
                frames.append(&mut resolved);
                if hit_entry || frames.len() >= max_depth {
                    break;
                }
                module
                    .step_eh_frame_x86_64(svma, &cur_regs, read_u64)
                    .or_else(|| step_frame_pointer_x86_64(&cur_regs, read_u64))
            } else {
                frames.push(StackFrameWire {
                    level: frames.len() as u32,
                    addr: rip,
                    func: format!("0x{rip:x}"),
                    file: None,
                    fullname: None,
                    line: None,
                });
                step_frame_pointer_x86_64(&cur_regs, read_u64)
            }
        } else {
            // Anonymous / `[vdso]` frame
            frames.push(StackFrameWire {
                level: frames.len() as u32,
                addr: rip,
                func: "[vdso]".into(),
                file: None,
                fullname: None,
                line: None,
            });
            step_frame_pointer_x86_64(&cur_regs, read_u64).or_else(|| {
                // Leaf vDSO fallback: check if `[rsp]` holds a valid executable return address
                let rsp = cur_regs.rsp()?;
                let cand = read_u64(rsp)?;
                if maps.find_region(cand).is_some_and(|r| r.is_executable()) {
                    let mut n = cur_regs;
                    n.regs[X86_64UnwindRegs::RIP] = Some(cand);
                    n.regs[X86_64UnwindRegs::RSP] = Some(rsp.wrapping_add(8));
                    Some(n)
                } else {
                    None
                }
            })
        };

        let Some(nr) = next_regs else {
            break;
        };
        cur_regs = nr;
    }

    guard.detach();
    // Truncate if inline expansion pushed slightly past `max_depth`
    frames.truncate(max_depth);
    Ok(frames)
}

/// Samples multiple `(rank, pid)` processes concurrently on a compute node (up to 8 worker
/// threads) sharing a single `NodeSymbolCache`.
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
mod restore_rt_tests {
    use super::is_restore_rt_code;

    #[test]
    fn recognises_sigreturn_trampoline_bytes_without_symbols() {
        let code: [u8; 16] = [
            0x48, 0xc7, 0xc0, 0x0f, 0, 0, 0, 0x0f, 0x05, 0x90, 0, 0, 0, 0, 0, 0,
        ];
        let read = |addr: u64| -> Option<u64> {
            let off = addr.checked_sub(0x1000)? as usize;
            let mut b = [0u8; 8];
            b.copy_from_slice(code.get(off..off + 8)?);
            Some(u64::from_le_bytes(b))
        };
        assert!(is_restore_rt_code(&read, 0x1000));
        assert!(!is_restore_rt_code(&read, 0x1001));
        assert!(!is_restore_rt_code(&|_| None, 0x1000));
    }
}
