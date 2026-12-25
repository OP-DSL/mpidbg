//! Call counting and return-value sums on the program's functions, for the differential run
//! (`WI-060`).
//!
//! Every selected function gets a GDB breakpoint at its entry and one at each `ret`. Their
//! *conditions* do the bookkeeping and always evaluate to false, so GDB resumes the rank itself:
//! no stop is reported over MI and nothing is printed. Per hit this costs about 150 µs, which is
//! why a function that reaches the call limit loses its breakpoints (`Saturate`, run between
//! slices of the run) and is left out of the comparison. A breakpoint with a `silent` command
//! list would instead make the daemon resume the rank over MI at every hit.
//!
//! The counters are GDB convenience variables. All start with `$mt_`: a plain `$d0`, `$s0` or `$b0` is a
//! floating-point register on aarch64, and setting it fails with "Invalid cast." (`BUG-030`).
//! They are read at the end through user-defined commands that print them, a hundred functions per command. (Redirecting GDB's output to a file is not an
//! option under MI: it swallows the result records of the commands that follow.)

use anyhow::{bail, Context as _, Result};
use mpidbg_gdbmi::{escape_mi_string, GdbSession};
use mpidbg_protocol::{LocalVarWire, TraceAction};
use mpidbg_unwind::functions::{
    cached_program_functions, is_application_module, OutParam, ProgramFunction, ProgramFunctions,
    RetKind,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Functions per sourced script. GDB announces every new breakpoint; sourcing in pieces keeps
/// the burst of notifications small.
const FUNCS_PER_CHUNK: usize = 120;

/// Lines printed per dump command, so one command's console output stays well inside the event
/// channel. A function prints one line, and one more for each out-parameter.
const LINES_PER_DUMP: usize = 100;

pub(crate) async fn run(
    g: &GdbSession,
    pid: u32,
    action: &TraceAction,
) -> Result<Vec<LocalVarWire>> {
    match action {
        TraceAction::Setup {
            terms,
            max_funcs,
            call_limit,
        } => setup(g, pid, terms, *max_funcs as usize, *call_limit).await,
        TraceAction::Saturate => {
            console(g, "mpidbg_trace_saturate").await?;
            Ok(Vec::new())
        }
        TraceAction::Collect => collect(g, pid).await,
    }
}

async fn console(g: &GdbSession, cmd: &str) -> Result<()> {
    g.raw_cmd(&format!(
        "-interpreter-exec console {}",
        escape_mi_string(cmd)
    ))
    .await
    .map(|_| ())
    .with_context(|| format!("gdb `{}`", cmd.chars().take(60).collect::<String>()))
}

fn scratch(pid: u32, what: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mpidbg-trace-{pid}-{what}"))
}

/// Whether `inst` (one line of GDB's disassembly) is a return.
fn is_return(inst: &str) -> bool {
    for w in inst.split_whitespace() {
        match w {
            "rep" | "repz" | "repe" | "repnz" | "repne" | "bnd" | "notrack" | "data16" => continue,
            "ret" | "retq" | "retl" | "retw" | "lret" | "lretq" | "retaa" | "retab" => return true,
            _ => return false,
        }
    }
    false
}

type RetCache = Mutex<HashMap<(PathBuf, u64), Vec<u64>>>;

/// Static addresses of the return instructions of the functions already disassembled.
fn ret_cache() -> &'static RetCache {
    static CACHE: OnceLock<RetCache> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Runtime addresses of the `ret` instructions of `f`, from GDB's disassembly (the only reliable
/// instruction boundaries). Cached by static address, so the first rank of a node pays for all.
async fn return_addresses(g: &GdbSession, exe: &Path, f: &ProgramFunction, bias: u64) -> Vec<u64> {
    let key = (exe.to_path_buf(), f.addr);
    if let Some(v) = ret_cache().lock().unwrap().get(&key) {
        return v.iter().map(|a| a.wrapping_add(bias)).collect();
    }
    let lo = f.addr.wrapping_add(bias);
    let cmd = format!(
        "-data-disassemble -s 0x{:x} -e 0x{:x} -- 0",
        lo,
        lo + f.size
    );
    let mut rets = Vec::new();
    if let Ok((_, dict)) = g.raw_cmd(&cmd).await {
        if let Some(list) = dict.get("asm_insns").and_then(|v| v.as_list()) {
            for ins in list {
                if let (Some(a), Some(inst)) = (ins.get_u64_auto("address"), ins.get_str("inst")) {
                    if is_return(inst) {
                        rets.push(a);
                    }
                }
            }
        }
    }
    ret_cache()
        .lock()
        .unwrap()
        .insert(key, rets.iter().map(|a| a.wrapping_sub(bias)).collect());
    rets
}

/// The instruction sets whose calling convention is known here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Abi {
    /// x86-64 System V: integers in `rax`, floating point in `xmm0`.
    X86_64,
    /// AAPCS64: integers in `x0`, floating point in `d0`.
    Aarch64,
}

impl Abi {
    /// From GDB's `show architecture`.
    fn from_gdb(text: &str) -> Option<Self> {
        if text.contains("x86-64") {
            Some(Abi::X86_64)
        } else if text.contains("aarch64") {
            Some(Abi::Aarch64)
        } else {
            None
        }
    }

    /// The integer argument register `n`.
    fn arg_register(self, n: u8) -> &'static str {
        let regs = match self {
            Abi::X86_64 => ["rdi", "rsi", "rdx", "rcx", "r8", "r9"],
            Abi::Aarch64 => ["x0", "x1", "x2", "x3", "x4", "x5"],
        };
        regs[(n as usize).min(5)]
    }

    /// The GDB expression that reads a returned value as a `double` right at the `ret`.
    fn return_expr(self, k: RetKind) -> Option<&'static str> {
        let (x86, arm) = match k {
            RetKind::Int {
                size: 8,
                signed: true,
            } => ("(double)$rax", "(double)(long)$x0"),
            RetKind::Int {
                size: 8,
                signed: false,
            } => ("(double)(unsigned long)$rax", "(double)(unsigned long)$x0"),
            RetKind::Int {
                size: 4,
                signed: true,
            } => ("(double)(int)$eax", "(double)(int)$w0"),
            RetKind::Int {
                size: 4,
                signed: false,
            } => ("(double)(unsigned int)$eax", "(double)(unsigned int)$w0"),
            RetKind::Int {
                size: 2,
                signed: true,
            } => ("(double)(short)$ax", "(double)(short)$w0"),
            RetKind::Int {
                size: 2,
                signed: false,
            } => ("(double)(unsigned short)$ax", "(double)(unsigned short)$w0"),
            RetKind::Int {
                size: 1,
                signed: true,
            } => ("(double)(signed char)$al", "(double)(signed char)$w0"),
            RetKind::Int {
                size: 1,
                signed: false,
            } => ("(double)(unsigned char)$al", "(double)(unsigned char)$w0"),
            RetKind::Bool => ("(double)($al & 1)", "(double)($w0 & 1)"),
            RetKind::Float(8) => ("$xmm0.v2_double[0]", "$d0.f"),
            RetKind::Float(4) => ("(double)$xmm0.v4_float[0]", "(double)$s0.f"),
            RetKind::Ptr => ("(double)($rax != 0)", "(double)($x0 != 0)"),
            _ => return None,
        };
        Some(match self {
            Abi::X86_64 => x86,
            Abi::Aarch64 => arm,
        })
    }
}

/// Safe inside a GDB string literal and a `printf` format.
fn clean(s: &str) -> String {
    s.replace(['"', '\\'], "'").replace(['\n', '\r', '%'], " ")
}

/// What a function is called in the report: `name@file`.
fn key_of(f: &ProgramFunction) -> String {
    clean(&format!("{}@{}", f.name, f.file))
}

/// What the value written through one of its pointer parameters is called: `name->param@file`.
fn out_key_of(f: &ProgramFunction, param: &str) -> String {
    clean(&format!("{}->{}@{}", f.name, param, f.file))
}

/// The C type GDB reads through the saved pointer.
fn pointee_ctype(k: RetKind) -> &'static str {
    match k {
        RetKind::Int {
            size: 8,
            signed: true,
        } => "long",
        RetKind::Int { size: 8, .. } => "unsigned long",
        RetKind::Int { signed: true, .. } => "int",
        RetKind::Int { .. } => "unsigned int",
        RetKind::Float(4) => "float",
        _ => "double",
    }
}

struct Planned<'a> {
    id: usize,
    f: &'a ProgramFunction,
    /// Load bias of the module the function is in.
    bias: u64,
    rets: Vec<u64>,
    expr: Option<&'static str>,
    /// Pointer parameters read back at each return.
    outs: &'a [OutParam],
}

impl Planned<'_> {
    /// Whether anything is read at the function's `ret` instructions.
    fn at_return(&self) -> bool {
        self.expr.is_some() || !self.outs.is_empty()
    }
}

/// The script sourced in pieces: counters and breakpoints of `FUNCS_PER_CHUNK` functions each,
/// then the two user commands.
fn build_chunks(plan: &[Planned<'_>], abi: Abi, call_limit: u64) -> Vec<String> {
    let mut chunks = Vec::new();
    for (ci, part) in plan.chunks(FUNCS_PER_CHUNK).enumerate() {
        let mut s = String::new();
        if ci == 0 {
            s.push_str("set pagination off\nset confirm off\nset $mt_seq = 0\nset $mt_v = 0.0\n");
        }
        // The conditions use `?:` and C casts, which GDB's Fortran parser does not know; a
        // condition keeps the language it was parsed in.
        s.push_str("set language c\n");
        for p in part {
            let i = p.id;
            let _ = writeln!(s, "set $mt_n{i} = 0\nset $mt_o{i} = 0\nset $mt_d{i} = 0");
            if p.expr.is_some() {
                let _ = writeln!(s, "set $mt_s{i} = 0.0\nset $mt_q{i} = 0.0");
            }
            let mut on_entry =
                format!("$mt_n{i} = $mt_n{i} + 1, $mt_o{i} = ($mt_o{i} ? $mt_o{i} : ($mt_seq = $mt_seq + 1))");
            let mut on_return = String::new();
            if let Some(expr) = p.expr {
                let _ = write!(
                    on_return,
                    "$mt_v = {expr}, $mt_s{i} = $mt_s{i} + $mt_v, $mt_q{i} = $mt_q{i} + $mt_v * $mt_v, "
                );
            }
            for (j, o) in p.outs.iter().enumerate() {
                let _ = writeln!(
                    s,
                    "set $mt_p{i}_{j} = 0\nset $mt_u{i}_{j} = 0.0\nset $mt_w{i}_{j} = 0.0"
                );
                // The pointer is saved on entry (the argument registers are still intact there)
                // and read on return, so the callee's writes are included; null is skipped.
                let _ = write!(on_entry, ", $mt_p{i}_{j} = ${}", abi.arg_register(o.reg));
                let _ = write!(
                    on_return,
                    "$mt_v = ($mt_p{i}_{j} != 0 ? (double)*({}*)$mt_p{i}_{j} : 0.0), $mt_u{i}_{j} = $mt_u{i}_{j} + $mt_v, $mt_w{i}_{j} = $mt_w{i}_{j} + $mt_v * $mt_v, ",
                    pointee_ctype(o.pointee)
                );
            }
            let entry = p.f.addr.wrapping_add(p.bias);
            let _ = writeln!(
                s,
                "break *0x{entry:x} if ({on_entry}, 0)\nset $mt_b{i} = $bpnum"
            );
            if p.at_return() {
                for (k, r) in p.rets.iter().enumerate() {
                    let _ = writeln!(
                        s,
                        "break *0x{r:x} if ({on_return}0)\nset $mt_r{i}_{k} = $bpnum"
                    );
                }
            }
        }
        s.push_str("set language auto\n");
        chunks.push(s);
    }
    let mut s = String::new();
    s.push_str("define mpidbg_trace_saturate\nset language c\n");
    for p in plan {
        let i = p.id;
        let mut dels = format!("$mt_b{i}");
        if p.at_return() {
            for k in 0..p.rets.len() {
                let _ = write!(dels, " $mt_r{i}_{k}");
            }
        }
        let _ = writeln!(
            s,
            "if $mt_d{i} == 0 && $mt_n{i} >= {call_limit}\ndelete {dels}\nset $mt_d{i} = 1\nend"
        );
    }
    s.push_str("set language auto\nend\n");
    let lines = dump_lines(plan);
    for (k, part) in lines.chunks(LINES_PER_DUMP).enumerate() {
        let _ = writeln!(s, "define mpidbg_trace_dump{k}\nset language c");
        for l in part {
            let _ = writeln!(s, "{l}");
        }
        s.push_str("set language auto\nend\n");
    }
    let _ = writeln!(s, "set $mt_nlines = {}", lines.len());
    chunks.push(s);
    chunks
}

/// One `printf` per recorded value: the function itself, then each out-parameter. The last
/// column says what the sums are: 0 nothing, 1 return values, 2 a value written through a pointer.
fn dump_lines(plan: &[Planned<'_>]) -> Vec<String> {
    let mut lines = Vec::new();
    for p in plan {
        let i = p.id;
        let key = key_of(p.f);
        lines.push(if p.expr.is_some() {
            format!(
                "printf \"%s %d %.17g %.17g %d %d %d\\n\", \"{key}\", $mt_n{i}, $mt_s{i}, $mt_q{i}, $mt_o{i}, $mt_d{i}, 1"
            )
        } else {
            format!(
                "printf \"%s %d %.17g %.17g %d %d %d\\n\", \"{key}\", $mt_n{i}, 0.0, 0.0, $mt_o{i}, $mt_d{i}, 0"
            )
        });
        for (j, o) in p.outs.iter().enumerate() {
            let key = out_key_of(p.f, &o.name);
            lines.push(format!(
                "printf \"%s %d %.17g %.17g %d %d %d\\n\", \"{key}\", $mt_n{i}, $mt_u{i}_{j}, $mt_w{i}_{j}, $mt_o{i}, $mt_d{i}, 2"
            ));
        }
    }
    lines
}

/// Most modules (the executable and shared libraries) traced in one run.
const MAX_MODULES: usize = 6;
/// Shared libraries larger than this are not read (a vendor library, not the application).
const MAX_MODULE_BYTES: u64 = 1 << 30;

/// One file of the program whose functions are traced.
struct Module {
    path: PathBuf,
    /// Load bias in this process: runtime address = static address + bias.
    bias: u64,
    funcs: std::sync::Arc<ProgramFunctions>,
}

/// The executable and the application's own shared libraries mapped into the process (`WI-076`): a thin `main` over
/// `liblammps.so` has everything in the library. A library is skipped when it is a system or runtime library
/// (`is_application_module`), when its load bias cannot be worked out, or when it has no DWARF functions.
async fn modules_of(pid: u32, exe: &Path) -> Result<(Vec<Module>, mpidbg_unwind::ProcMaps)> {
    let maps = mpidbg_unwind::ProcMaps::from_pid(pid)?;
    let mut paths = vec![exe.to_path_buf()];
    for m in mpidbg_unwind::dwarf_types::mapped_modules(&maps) {
        let small = fs::metadata(&m).is_ok_and(|md| md.len() <= MAX_MODULE_BYTES);
        if m != exe && paths.len() < MAX_MODULES && small && is_application_module(&m) {
            paths.push(m);
        }
    }
    let maps_bg = maps.clone();
    let modules = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        for (i, path) in paths.into_iter().enumerate() {
            let Some(funcs) = cached_program_functions(&path) else {
                continue;
            };
            if funcs.funcs.is_empty() {
                continue;
            }
            let bias = mpidbg_unwind::dwarf_types::cached_symbol_table(&path)
                .and_then(|t| t.load_bias(&maps_bg, &path));
            // the executable of a non-PIE build has bias 0; a library whose bias is unknown cannot be planted
            let Some(bias) = bias.or((i == 0).then_some(0)) else {
                continue;
            };
            out.push(Module { path, bias, funcs });
        }
        out
    })
    .await?;
    Ok((modules, maps))
}

/// The functions to trace over all modules: those whose name or file contains one of `terms` (all when there are
/// none), at most `max`, largest first when the list has to be cut. In module then address order, with the number of
/// matches before the cut.
fn select_functions<'a>(
    modules: &'a [Module],
    terms: &[String],
    max: usize,
) -> (Vec<(usize, &'a ProgramFunction)>, usize) {
    let mut hit: Vec<(usize, &ProgramFunction)> = Vec::new();
    for (mi, m) in modules.iter().enumerate() {
        for f in &m.funcs.funcs {
            if terms.is_empty()
                || terms
                    .iter()
                    .any(|t| f.name.contains(t) || f.file.contains(t))
            {
                hit.push((mi, f));
            }
        }
    }
    let total = hit.len();
    if hit.len() > max {
        hit.sort_by(|a, b| {
            b.1.size
                .cmp(&a.1.size)
                .then((a.0, a.1.addr).cmp(&(b.0, b.1.addr)))
        });
        hit.truncate(max);
        hit.sort_by_key(|(mi, f)| (*mi, f.addr));
    }
    (hit, total)
}

async fn setup(
    g: &GdbSession,
    pid: u32,
    terms: &[String],
    max_funcs: usize,
    call_limit: u64,
) -> Result<Vec<LocalVarWire>> {
    if pid == 0 {
        bail!("pid of the rank is unknown");
    }
    let exe = fs::read_link(format!("/proc/{pid}/exe")).context("reading /proc/<pid>/exe")?;
    let (modules, _maps) = modules_of(pid, &exe).await?;
    if modules.is_empty() {
        bail!(
            "no DWARF functions in {} or in any shared library of the application (compile with -g)",
            exe.display()
        );
    }
    let (selected, candidates) = select_functions(&modules, terms, max_funcs.max(1));
    if selected.is_empty() {
        bail!(
            "no function of {} matches {:?} ({} functions in total)",
            modules
                .iter()
                .map(|m| m.path.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            terms,
            modules.iter().map(|m| m.funcs.funcs.len()).sum::<usize>()
        );
    }
    // Unknown architecture: calls are counted, values are not read.
    let abi = g
        .console_capture("show architecture")
        .await
        .ok()
        .and_then(|s| Abi::from_gdb(&s));
    let mut plan = Vec::with_capacity(selected.len());
    for (id, (mi, f)) in selected.iter().enumerate() {
        let m = &modules[*mi];
        let expr = abi.and_then(|a| a.return_expr(f.ret));
        let outs: &[OutParam] = if abi.is_some() { &f.out_params } else { &[] };
        let rets = if expr.is_some() || !outs.is_empty() {
            return_addresses(g, &m.path, f, m.bias).await
        } else {
            Vec::new()
        };
        // A function whose `ret` instructions were not found counts calls only.
        let (expr, outs) = if rets.is_empty() {
            (None, &[][..])
        } else {
            (expr, outs)
        };
        plan.push(Planned {
            id,
            f,
            bias: m.bias,
            rets,
            expr,
            outs,
        });
    }
    for (ci, chunk) in build_chunks(&plan, abi.unwrap_or(Abi::X86_64), call_limit)
        .iter()
        .enumerate()
    {
        let path = scratch(pid, &format!("setup{ci}.gdb"));
        fs::write(&path, chunk).with_context(|| format!("writing {}", path.display()))?;
        let r = console(g, &format!("source {}", path.display())).await;
        let _ = fs::remove_file(&path);
        r?;
    }
    let with_returns = plan.iter().filter(|p| p.expr.is_some()).count();
    let out_params: usize = plan.iter().map(|p| p.outs.len()).sum();
    let var = |name: &str, value: String| LocalVarWire {
        name: name.into(),
        var_type: None,
        value: Some(value),
        is_arg: false,
    };
    let mut vars = vec![
        var("functions", plan.len().to_string()),
        var("candidates", candidates.to_string()),
        var("returns", with_returns.to_string()),
        var("out_params", out_params.to_string()),
        var("modules", modules.len().to_string()),
    ];
    // how many of the traced functions each module contributed: `<file> <count>`
    for (mi, m) in modules.iter().enumerate() {
        let n = selected.iter().filter(|(i, _)| *i == mi).count();
        let name = m
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        vars.push(var(
            "module",
            format!("{} {n}", clean(&name).replace(' ', "_")),
        ));
    }
    Ok(vars)
}

/// `name@file` and `calls sum sumsq first_order saturated captured` (0, 1 return values, 2 a value
/// written through a pointer), from the dump's lines.
fn parse_dump(text: &str) -> Vec<LocalVarWire> {
    let mut out = Vec::new();
    for line in text.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 7 {
            continue;
        }
        let (key, nums) = toks.split_at(toks.len() - 6);
        if nums[0].parse::<u64>().is_err() {
            continue;
        }
        out.push(LocalVarWire {
            name: key.join(" "),
            var_type: None,
            value: Some(nums.join(" ")),
            is_arg: false,
        });
    }
    out
}

async fn collect(g: &GdbSession, _pid: u32) -> Result<Vec<LocalVarWire>> {
    let nlines: usize = g
        .evaluate_expression("$mt_nlines")
        .await
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .context("tracing was not set up on this rank")?;
    let mut out = Vec::with_capacity(nlines);
    for k in 0..nlines.div_ceil(LINES_PER_DUMP) {
        let want = LINES_PER_DUMP.min(nlines - k * LINES_PER_DUMP);
        let mut got = Vec::new();
        // The console records come through a bounded channel: read the chunk again if it was cut.
        for _ in 0..3 {
            let text = g.console_capture(&format!("mpidbg_trace_dump{k}")).await?;
            got = parse_dump(&text);
            if got.len() == want {
                break;
            }
        }
        if got.len() != want {
            bail!(
                "the counters {}..{} came back incomplete ({} of {want} lines)",
                k * LINES_PER_DUMP,
                k * LINES_PER_DUMP + want,
                got.len()
            );
        }
        out.extend(got);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn func(name: &str, ret: RetKind) -> ProgramFunction {
        ProgramFunction {
            name: name.into(),
            file: "a.c".into(),
            addr: 0x1000,
            size: 32,
            ret,
            out_params: Vec::new(),
        }
    }

    fn module(path: &str, bias: u64, funcs: Vec<ProgramFunction>) -> Module {
        Module {
            path: PathBuf::from(path),
            bias,
            funcs: std::sync::Arc::new(ProgramFunctions { funcs }),
        }
    }

    fn sized(name: &str, file: &str, addr: u64, size: u64) -> ProgramFunction {
        ProgramFunction {
            name: name.into(),
            file: file.into(),
            addr,
            size,
            ret: RetKind::Void,
            out_params: Vec::new(),
        }
    }

    #[test]
    fn functions_of_the_executable_and_its_libraries_are_selected_together() {
        let modules = vec![
            module("/p/lmp_mpi", 0, vec![sized("main", "main.cpp", 0x1000, 64)]),
            module(
                "/p/liblammps.so",
                0x7f00_0000_0000,
                vec![
                    sized("Neighbor::build", "neighbor.cpp", 0x2000, 400),
                    sized("Neighbor::copy_neighbor_info", "neighbor.cpp", 0x3000, 200),
                    sized("Atom::add", "atom.cpp", 0x4000, 50),
                ],
            ),
        ];
        let name = |sel: &[(usize, &ProgramFunction)]| -> Vec<(usize, String)> {
            sel.iter().map(|(m, f)| (*m, f.name.clone())).collect()
        };
        let (all, total) = select_functions(&modules, &[], 100);
        assert_eq!(total, 4);
        assert_eq!(name(&all)[0], (0, "main".to_string()));
        assert_eq!(name(&all).len(), 4);
        // terms match in any module; the library's functions keep their module index
        let (nb, total) = select_functions(&modules, &["Neighbor".to_string()], 100);
        assert_eq!(total, 2);
        assert_eq!(
            name(&nb),
            vec![
                (1, "Neighbor::build".to_string()),
                (1, "Neighbor::copy_neighbor_info".to_string())
            ]
        );
        // cut to the largest, then back in module and address order
        let (cut, total) = select_functions(&modules, &[], 2);
        assert_eq!(total, 4);
        assert_eq!(
            name(&cut),
            vec![
                (1, "Neighbor::build".to_string()),
                (1, "Neighbor::copy_neighbor_info".to_string())
            ]
        );
    }

    #[test]
    fn recognises_return_instructions() {
        assert!(is_return("retq   "));
        assert!(is_return("ret"));
        assert!(is_return("repz retq"));
        assert!(is_return("bnd ret"));
        assert!(!is_return("jmpq   *%rax"));
        assert!(!is_return("callq  0x401000 <f>"));
        assert!(!is_return("mov    $0xc3,%eax"));
        assert!(!is_return(""));
    }

    #[test]
    fn return_expressions_cover_the_register_returns_only() {
        assert_eq!(
            Abi::X86_64.return_expr(RetKind::Float(8)),
            Some("$xmm0.v2_double[0]")
        );
        assert_eq!(
            Abi::X86_64.return_expr(RetKind::Int {
                size: 4,
                signed: true
            }),
            Some("(double)(int)$eax")
        );
        assert_eq!(Abi::Aarch64.return_expr(RetKind::Float(8)), Some("$d0.f"));
        assert_eq!(
            Abi::Aarch64.return_expr(RetKind::Int {
                size: 4,
                signed: true
            }),
            Some("(double)(int)$w0")
        );
        assert!(Abi::X86_64.return_expr(RetKind::Void).is_none());
        assert!(Abi::X86_64.return_expr(RetKind::Opaque).is_none());
        assert!(Abi::X86_64.return_expr(RetKind::Float(16)).is_none());
    }

    #[test]
    fn the_script_counts_returns_and_saturates() {
        let f1 = func("neighbor_sum", RetKind::Float(8));
        let f2 = func("copy_info", RetKind::Void);
        let plan = vec![
            Planned {
                id: 0,
                f: &f1,
                bias: 0x400000,
                rets: vec![0x1010, 0x1018],
                expr: Abi::X86_64.return_expr(RetKind::Float(8)),
                outs: &[],
            },
            Planned {
                id: 1,
                f: &f2,
                bias: 0x7f00_0000_0000,
                rets: Vec::new(),
                expr: None,
                outs: &[],
            },
        ];
        let chunks = build_chunks(&plan, Abi::X86_64, 2000);
        assert_eq!(chunks.len(), 2, "one chunk of breakpoints and the commands");
        let c0 = &chunks[0];
        assert!(c0.starts_with("set pagination off"));
        assert!(c0.contains("break *0x401000 if ($mt_n0 = $mt_n0 + 1,"));
        // a function in a shared library is planted at its own module's bias
        assert!(
            c0.contains("break *0x7f0000001000 if ($mt_n1 = $mt_n1 + 1,"),
            "{c0}"
        );
        assert!(
            c0.contains("break *0x1010 if ($mt_v = $xmm0.v2_double[0], $mt_s0 = $mt_s0 + $mt_v")
        );
        assert!(c0.contains("set $mt_r0_1 = $bpnum"));
        assert!(!c0.contains("$mt_s1"), "a void function has no sums");
        let cmds = &chunks[1];
        assert!(
            cmds.contains("if $mt_d0 == 0 && $mt_n0 >= 2000\ndelete $mt_b0 $mt_r0_0 $mt_r0_1\n")
        );
        assert!(cmds.contains("delete $mt_b1\n"));
        assert!(c0.contains("set language c\n") && c0.ends_with("set language auto\n"));
        assert!(cmds.contains("define mpidbg_trace_saturate\nset language c\n"));
        assert!(cmds.contains("define mpidbg_trace_dump0\nset language c\nprintf"));
        assert!(cmds.contains("set $mt_nlines = 2"));
        assert!(cmds.contains("\"neighbor_sum@a.c\", $mt_n0, $mt_s0, $mt_q0, $mt_o0, $mt_d0, 1"));
        assert!(cmds.contains("\"copy_info@a.c\", $mt_n1, 0.0, 0.0, $mt_o1, $mt_d1, 0"));
    }

    /// `set $d0 = 0` is an assignment to a register on aarch64 (`BUG-030`).
    #[test]
    fn bug030_the_script_assigns_only_prefixed_variables() {
        let f = func("f", RetKind::Float(8));
        let outs = [OutParam {
            name: "p".into(),
            reg: 1,
            pointee: RetKind::Float(8),
        }];
        let plan = [Planned {
            id: 0,
            f: &f,
            bias: 0,
            rets: vec![0x1010],
            expr: Abi::Aarch64.return_expr(RetKind::Float(8)),
            outs: &outs,
        }];
        let script = build_chunks(&plan, Abi::Aarch64, 2000).concat();
        assert!(script.contains("$mt_v = $d0.f"), "{script}");
        assert!(script.contains("$mt_p0_0 = $x1"), "{script}");
        for (at, _) in script.match_indices("set $") {
            assert!(script[at..].starts_with("set $mt_"), "{}", &script[at..]);
        }
    }

    #[test]
    fn out_parameters_are_saved_on_entry_and_read_on_return() {
        let f = func("computeVcm", RetKind::Void);
        let outs = [
            OutParam {
                name: "vcm".into(),
                reg: 1,
                pointee: RetKind::Float(8),
            },
            OutParam {
                name: "cnt".into(),
                reg: 4,
                pointee: RetKind::Int {
                    size: 4,
                    signed: true,
                },
            },
        ];
        let plan = vec![Planned {
            id: 0,
            f: &f,
            bias: 0,
            rets: vec![0x1010],
            expr: None,
            outs: &outs,
        }];
        let chunks = build_chunks(&plan, Abi::X86_64, 100);
        let c0 = &chunks[0];
        assert!(
            c0.contains("break *0x1000 if ($mt_n0 = $mt_n0 + 1, $mt_o0 = ($mt_o0 ? $mt_o0 : ($mt_seq = $mt_seq + 1)), $mt_p0_0 = $rsi, $mt_p0_1 = $r8, 0)"),
            "{c0}"
        );
        assert!(c0.contains("break *0x1010 if ($mt_v = ($mt_p0_0 != 0 ? (double)*(double*)$mt_p0_0 : 0.0), $mt_u0_0 = $mt_u0_0 + $mt_v, $mt_w0_0 = $mt_w0_0 + $mt_v * $mt_v, $mt_v = ($mt_p0_1 != 0 ? (double)*(int*)$mt_p0_1 : 0.0)"));
        assert!(c0.contains("set $mt_r0_0 = $bpnum"));
        assert!(
            !c0.contains("$mt_s0"),
            "no return value is summed for a void function"
        );
        let cmds = &chunks[1];
        assert!(
            cmds.contains("delete $mt_b0 $mt_r0_0\n"),
            "the return breakpoint is retired too"
        );
        assert!(cmds.contains("\"computeVcm@a.c\", $mt_n0, 0.0, 0.0, $mt_o0, $mt_d0, 0"));
        assert!(
            cmds.contains("\"computeVcm->vcm@a.c\", $mt_n0, $mt_u0_0, $mt_w0_0, $mt_o0, $mt_d0, 2")
        );
        assert!(
            cmds.contains("\"computeVcm->cnt@a.c\", $mt_n0, $mt_u0_1, $mt_w0_1, $mt_o0, $mt_d0, 2")
        );
        assert!(cmds.contains("set $mt_nlines = 3"));
    }

    #[test]
    fn the_registers_and_types_of_out_parameters() {
        assert_eq!(Abi::X86_64.arg_register(0), "rdi");
        assert_eq!(Abi::X86_64.arg_register(5), "r9");
        assert_eq!(pointee_ctype(RetKind::Float(4)), "float");
        assert_eq!(
            pointee_ctype(RetKind::Int {
                size: 8,
                signed: false
            }),
            "unsigned long"
        );
    }

    #[test]
    fn the_dump_is_split_into_commands_of_a_hundred_functions() {
        let f = func("f", RetKind::Void);
        let plan: Vec<Planned> = (0..LINES_PER_DUMP * 2 + 7)
            .map(|id| Planned {
                id,
                f: &f,
                bias: 0,
                rets: Vec::new(),
                expr: None,
                outs: &[],
            })
            .collect();
        let chunks = build_chunks(&plan, Abi::X86_64, 10);
        let cmds = chunks.last().unwrap();
        assert!(cmds.contains("define mpidbg_trace_dump0\n"));
        assert!(cmds.contains("define mpidbg_trace_dump2\n"));
        assert!(!cmds.contains("define mpidbg_trace_dump3\n"));
        assert!(cmds.contains(&format!("set $mt_nlines = {}", LINES_PER_DUMP * 2 + 7)));
        assert!(
            !cmds.contains("define mpidbg_trace_dump\n"),
            "no single dump command any more"
        );
    }

    #[test]
    fn long_plans_are_cut_into_chunks() {
        let f = func("f", RetKind::Void);
        let plan: Vec<Planned> = (0..FUNCS_PER_CHUNK * 2 + 5)
            .map(|id| Planned {
                id,
                f: &f,
                bias: 0,
                rets: Vec::new(),
                expr: None,
                outs: &[],
            })
            .collect();
        assert_eq!(build_chunks(&plan, Abi::X86_64, 10).len(), 3 + 1);
    }

    #[test]
    fn keys_cannot_break_out_of_the_gdb_string() {
        let mut f = func("operator\"%s\\", RetKind::Void);
        f.file = "x\ny.c".into();
        let k = key_of(&f);
        assert!(!k.contains(['"', '\\', '\n', '%']), "{k}");
    }

    #[test]
    fn the_dump_is_read_back_with_spaces_in_names() {
        let v = parse_dump(
            "neighbor_sum@main.c 1000 4999.5 25000000.25 3 0 1\n\
             operator new@x.cpp 7 0 0 4 1 0\n\
             garbage\n",
        );
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].name, "neighbor_sum@main.c");
        assert_eq!(v[0].value.as_deref(), Some("1000 4999.5 25000000.25 3 0 1"));
        assert_eq!(v[1].name, "operator new@x.cpp");
    }
}
