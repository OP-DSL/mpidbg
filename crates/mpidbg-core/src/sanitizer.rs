//! ASan / UBSan / LSan report parsing and normalization (`WI-018`).
//!
//! Reports from different ranks differ only in PIDs, addresses and sometimes runtime values;
//! normalizing those away lets the overlay tree's equivalence aggregator collapse an 8-rank
//! out-of-bounds bug into a single entry with a rank bitmap.

use mpidbg_protocol::SanitizerReportWire;
use std::path::Path;

/// Replaces `0x…` hex literals and `==PID==` markers so reports compare equal across ranks.
pub fn normalize_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let b: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < b.len() {
        if b[i] == '0' && i + 1 < b.len() && (b[i + 1] == 'x' || b[i + 1] == 'X') {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            out.push_str("0x…");
            i = j;
        } else if b[i] == '=' && i + 1 < b.len() && b[i + 1] == '=' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j + 1 < b.len() && b[j] == '=' && b[j + 1] == '=' {
                out.push_str("==PID==");
                i = j + 2;
            } else {
                out.push('=');
                i += 1;
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out.trim_end().to_string()
}

fn digits_to_n(s: &str) -> String {
    let mut out = String::new();
    let mut prev_digit = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !prev_digit {
                out.push('N');
            }
            prev_digit = true;
        } else {
            out.push(c);
            prev_digit = false;
        }
    }
    out
}

fn basename_loc(path_loc: &str) -> String {
    // "/abs/dir/file.c:31:7" -> "file.c:31"
    let mut parts = path_loc.rsplitn(3, ':').collect::<Vec<_>>();
    parts.reverse();
    let (file, line) = match parts.as_slice() {
        [f, l, _col] if l.chars().all(|c| c.is_ascii_digit()) => (*f, *l),
        [f, l] if l.chars().all(|c| c.is_ascii_digit()) => (*f, *l),
        _ => (path_loc, ""),
    };
    let base = Path::new(file)
        .file_name()
        .map(|b| b.to_string_lossy().into_owned())
        .unwrap_or_else(|| file.to_string());
    if line.is_empty() {
        base
    } else {
        format!("{base}:{line}")
    }
}

fn is_runtime_frame(func: &str, loc: &str) -> bool {
    func.starts_with("__asan")
        || func.starts_with("__interceptor")
        || func.starts_with("__sanitizer")
        || func.starts_with("__ubsan")
        || func.starts_with("__lsan")
        || loc.contains("libasan")
        || loc.contains("libubsan")
        || loc.contains("compiler-rt")
        || func == "malloc"
        || func == "free"
}

/// `#3 0x4011a6 in oob_write /path/memory_bugs.c:31:12` -> `oob_write (memory_bugs.c:31)`.
fn parse_frame(line: &str) -> Option<String> {
    let t = line.trim_start();
    if !t.starts_with('#') {
        return None;
    }
    let after_in = t.split_once(" in ")?.1;
    let (func, loc) = after_in.split_once(' ').unwrap_or((after_in, ""));
    if is_runtime_frame(func, loc) {
        return None;
    }
    let loc = loc.trim().trim_start_matches('(').trim_end_matches(')');
    Some(if loc.is_empty() || loc.contains("+0x") {
        func.to_string()
    } else {
        format!("{func} ({})", basename_loc(loc))
    })
}

/// Parses every finding in one sanitizer log file.
pub fn parse_sanitizer_log(text: &str) -> Vec<SanitizerReportWire> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if let Some(rest) = l.split_once("ERROR: ").map(|(_, r)| r) {
            // ASan / LSan: "AddressSanitizer: heap-buffer-overflow on address ..."
            if let Some((tool, tail)) = rest.split_once(": ") {
                let kind = tail
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches(':')
                    .to_string();
                let mut location = String::new();
                let mut summary = String::new();
                let mut excerpt = vec![normalize_line(l)];
                let mut j = i + 1;
                while j < lines.len() && !lines[j].contains("ERROR: ") {
                    let lj = lines[j];
                    if location.is_empty() {
                        if let Some(f) = parse_frame(lj) {
                            location = f;
                        }
                    }
                    if lj.starts_with("SUMMARY:") {
                        summary = normalize_line(lj);
                        j += 1;
                        break;
                    }
                    if excerpt.len() < 8 && !lj.trim().is_empty() {
                        excerpt.push(normalize_line(lj));
                    }
                    j += 1;
                }
                out.push(SanitizerReportWire {
                    tool: tool.trim().to_string(),
                    kind,
                    location,
                    summary,
                    excerpt: excerpt.join("\n"),
                });
                i = j;
                continue;
            }
        }
        if let Some((loc, msg)) = l.split_once(": runtime error: ") {
            // UBSan: "/path/file.c:12:7: runtime error: signed integer overflow: ..."
            let kind_text = msg.split(':').next().unwrap_or(msg).trim();
            let location = basename_loc(loc.trim());
            let mut summary = String::new();
            let mut j = i + 1;
            while j < lines.len() && !lines[j].contains(": runtime error: ") {
                if lines[j].starts_with("SUMMARY:") {
                    summary = normalize_line(lines[j]);
                    j += 1;
                    break;
                }
                j += 1;
            }
            out.push(SanitizerReportWire {
                tool: "UndefinedBehaviorSanitizer".into(),
                kind: format!("runtime error: {kind_text}"),
                location,
                summary,
                excerpt: digits_to_n(&normalize_line(&format!("runtime error: {msg}"))),
            });
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// Extracts a normalized `kernel (file.cu:line)` location from a `compute-sanitizer` `at ...` line.
fn parse_cs_at_line(rest: &str) -> String {
    // Format A (CUDA 12.3+ with -lineinfo): `at oob_kernel(float *, int)+0x70 in /path/file.cu:18`
    // Format B (older CUDA 12 with -lineinfo): `at 0x70 in /path/file.cu:18:oob_kernel(float *, int)`
    // Format C (without -lineinfo): `at 0x70 in oob_kernel(float *, int)`
    let stripped = rest.trim().strip_prefix("at ").unwrap_or(rest.trim());
    let (before_in, after_in) = match stripped.split_once(" in ") {
        Some((b, a)) => (b.trim(), a.trim()),
        None => ("", stripped),
    };
    let func_before = if !before_in.is_empty() && !before_in.starts_with("0x") {
        before_in
            .split_once("+0x")
            .map(|(f, _)| f.trim())
            .unwrap_or(before_in)
    } else {
        ""
    };
    // Check for `<path>:<line>[:<func>]` pattern in `after_in`.
    let bytes = after_in.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b':' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || bytes[j] == b':') {
                let file_part = &after_in[..i];
                let line_part = &after_in[i + 1..j];
                let func_after = if j < bytes.len() {
                    after_in[j + 1..].trim()
                } else {
                    ""
                };
                let func = if !func_after.is_empty() {
                    func_after
                } else {
                    func_before
                };
                let base = Path::new(file_part)
                    .file_name()
                    .map(|b| b.to_string_lossy().into_owned())
                    .unwrap_or_else(|| file_part.to_string());
                return if func.is_empty() {
                    format!("{base}:{line_part}")
                } else {
                    format!("{func} ({base}:{line_part})")
                };
            }
        }
        i += 1;
    }
    if !func_before.is_empty() {
        func_before.to_string()
    } else {
        after_in.to_string()
    }
}

/// Parses NVIDIA `compute-sanitizer` (CUDA 12 `memcheck`/`racecheck`/`initcheck`/`synccheck`)
/// logs into normalized `SanitizerReportWire` findings that deduplicate cleanly across MPI ranks
/// (`WI-082`).
pub fn parse_compute_sanitizer_log(text: &str, tool_name: &str) -> Vec<SanitizerReportWire> {
    let tool = if tool_name.is_empty() {
        "compute-sanitizer".to_string()
    } else {
        format!("compute-sanitizer/{tool_name}")
    };
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<SanitizerReportWire> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw = lines[i];
        let Some(body) = raw.strip_prefix("=========") else {
            i += 1;
            continue;
        };
        // Non-indented finding header begins with a single space (`========= Invalid ...`),
        // whereas detail lines have extra indentation (`=========     at ...`).
        let Some(after_sp) = body.strip_prefix(' ') else {
            i += 1;
            continue;
        };
        if after_sp.starts_with(' ') || after_sp.is_empty() {
            i += 1;
            continue;
        }
        let head = after_sp.trim();
        let is_banner = head.starts_with("COMPUTE-SANITIZER")
            || head.starts_with("ERROR SUMMARY:")
            || head.starts_with("TARGET APPLICATION")
            || head.starts_with("========= ")
            || head.starts_with("Warning:")
            || head.starts_with("Note:");
        if is_banner {
            i += 1;
            continue;
        }
        let kind = normalize_line(head);
        let mut location = String::new();
        let mut detail_bits: Vec<String> = Vec::new();
        let mut excerpt: Vec<String> = vec![kind.clone()];
        let mut j = i + 1;
        while j < lines.len() {
            let lj = lines[j];
            let Some(bj) = lj.strip_prefix("=========") else {
                break;
            };
            let Some(spj) = bj.strip_prefix(' ') else {
                break;
            };
            if !spj.starts_with(' ') {
                break;
            }
            let d = spj.trim();
            if d.is_empty() {
                j += 1;
                continue;
            }
            if location.is_empty() && d.starts_with("at ") {
                location = parse_cs_at_line(d);
            } else if location.is_empty() && d.starts_with("Host Frame:") {
                let hf = d.trim_start_matches("Host Frame:").trim();
                if !hf.is_empty() && !hf.contains("libcudart") && !hf.contains("libcuda") {
                    location = normalize_line(hf);
                }
            }
            if d.starts_with("Address ") || d.starts_with("and is ") || d.starts_with("by thread ")
            {
                detail_bits.push(normalize_line(d));
            }
            if excerpt.len() < 8 {
                excerpt.push(normalize_line(d));
            }
            j += 1;
        }
        let summary = if detail_bits.is_empty() {
            kind.clone()
        } else {
            format!("{kind} — {}", detail_bits.join("; "))
        };
        let rep = SanitizerReportWire {
            tool: tool.clone(),
            kind,
            location,
            summary,
            excerpt: excerpt.join("\n"),
        };
        // Deduplicate identical findings across multiple GPU threads on the same rank.
        if !out.iter().any(|existing| existing == &rep) {
            out.push(rep);
        }
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASAN: &str = "=================================================================
==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000034 at pc 0x0000004011a6 bp 0x7ffd sp 0x7ffc
WRITE of size 4 at 0x602000000034 thread T0
    #0 0x4011a6 in oob_write /home/u/memory_bugs.c:31
    #1 0x401234 in main /home/u/memory_bugs.c:58:5
    #2 0x7f0a in __libc_start_main (/lib64/libc.so.6+0x3ad84)

0x602000000034 is located 0 bytes to the right of 20-byte region [0x602000000020,0x602000000034)
allocated by thread T0 here:
    #0 0x7f0b in malloc (/usr/lib64/libasan.so.8+0xbb6f7)
    #1 0x401190 in oob_write /home/u/memory_bugs.c:29

SUMMARY: AddressSanitizer: heap-buffer-overflow /home/u/memory_bugs.c:31 in oob_write
Shadow bytes around the buggy address:
";

    #[test]
    fn parses_and_normalizes_asan_reports_identically_across_ranks() {
        let a = parse_sanitizer_log(ASAN);
        let b = parse_sanitizer_log(
            &ASAN
                .replace("12345", "999")
                .replace("0x602000000034", "0x6020000000f4"),
        );
        assert_eq!(a.len(), 1);
        assert_eq!(a, b, "reports from two ranks must compare equal");
        assert_eq!(a[0].tool, "AddressSanitizer");
        assert_eq!(a[0].kind, "heap-buffer-overflow");
        assert_eq!(a[0].location, "oob_write (memory_bugs.c:31)");
        assert!(a[0]
            .summary
            .starts_with("SUMMARY: AddressSanitizer: heap-buffer-overflow"));
        assert!(a[0].excerpt.contains("==PID==ERROR"));
    }

    #[test]
    fn parses_ubsan_runtime_errors() {
        let t = "/src/m.c:12:7: runtime error: signed integer overflow: 2147483647 + 3 cannot be represented in type 'int'\n\
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior /src/m.c:12:7 in\n";
        let r = parse_sanitizer_log(t);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].kind, "runtime error: signed integer overflow");
        assert_eq!(r[0].location, "m.c:12");
        let r2 = parse_sanitizer_log(&t.replace("+ 3", "+ 7"));
        assert_eq!(r, r2);
    }

    #[test]
    fn wi082_parses_and_normalizes_compute_sanitizer_reports() {
        const CS: &str = "\
========= COMPUTE-SANITIZER
========= Invalid __global__ write of size 4 bytes
=========     at 0x70 in /home/u/gpu_memory_bugs.cu:19:oob_write_kernel(float *, int)
=========     by thread (256,0,0) in block (0,0,0)
=========     Address 0x7f9a10000400 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x7f9a10000000 of size 1024 bytes
========= Invalid __global__ write of size 4 bytes
=========     at 0x70 in /home/u/gpu_memory_bugs.cu:19:oob_write_kernel(float *, int)
=========     by thread (256,0,0) in block (0,0,0)
=========     Address 0x7f9a10000404 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x7f9a10000000 of size 1024 bytes
========= ERROR SUMMARY: 2 errors
";
        let r0 = parse_compute_sanitizer_log(CS, "memcheck");
        let r1 = parse_compute_sanitizer_log(
            &CS.replace("0x7f9a10000400", "0x7fb020000400")
                .replace("0x7f9a10000000", "0x7fb020000000"),
            "memcheck",
        );
        assert_eq!(
            r0.len(),
            1,
            "duplicate thread hits on one rank should collapse"
        );
        assert_eq!(r0, r1, "reports from two ranks must normalize identically");
        assert_eq!(r0[0].tool, "compute-sanitizer/memcheck");
        assert_eq!(r0[0].kind, "Invalid __global__ write of size 4 bytes");
        assert_eq!(
            r0[0].location,
            "oob_write_kernel(float *, int) (gpu_memory_bugs.cu:19)"
        );
    }
}
