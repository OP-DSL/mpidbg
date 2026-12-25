//! Value provenance (`WI-061`): which calls feed the statement a rank stopped at.
//!
//! A SIGSEGV on `*column_value(map, g)` or an MPI error at `MPI_Wait(&reqs[0], &st)` is reported at the line where the
//! symptom shows; the defect is usually one call earlier (`column_is_owned`, `layer_budget`). This module walks a
//! *backward slice over the source text* of the stop frame's function: starting from the identifiers of the stopped
//! statement it follows assignments, declarations and out-parameters upwards, and collects the user-function calls on
//! the way. Each call is expanded one level (the user functions its body calls), and expressions are prepared that
//! the caller can evaluate in the stopped frame to get the per-rank value: an inferior call, or the callee's single
//! `return` expression with the actual arguments substituted (for a function gdb cannot call, e.g. an inlined
//! `static`).
//!
//! The analysis is deliberately lexical (comments, strings and preprocessor lines are blanked; no types, no macros
//! beyond simple object-like `#define`s): it over-approximates, lists at most a handful of calls, and never prepares
//! an evaluation of a function that is not provably free of side effects (no writes through pointers or globals, no
//! MPI, no I/O). C and C++ free functions at file scope are understood; methods and namespaces are not.

use std::collections::{BTreeSet, HashMap, HashSet};

/// A source file handed to the index (`name` is the display name, normally the basename).
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub name: String,
    pub text: String,
}

/// Direct calls shown for one stop.
pub const MAX_DIRECT_CALLS: usize = 6;
/// Callee-level calls shown per direct call.
pub const MAX_INNER_CALLS: usize = 3;
/// Callee-level calls shown in all.
pub const MAX_INNER_TOTAL: usize = 8;

const KEYWORDS: &[&str] = &[
    "if", "else", "for", "while", "do", "switch", "case", "default", "return", "break", "continue",
    "goto", "sizeof", "typedef", "struct", "union", "enum", "static", "extern", "const",
    "volatile", "register", "inline", "restrict", "int", "long", "short", "char", "float",
    "double", "void", "unsigned", "signed", "size_t", "ssize_t", "bool", "_Bool", "auto", "NULL",
    "true", "false",
];

/// Statement-leading words that make a statement something other than a declaration.
const NOT_DECL: &[&str] = &[
    "return", "goto", "break", "continue", "case", "default", "typedef", "else", "do",
];

/// Library functions without side effects that a pure function may call (and gdb can evaluate).
const PURE_LIBC: &[&str] = &[
    "abs", "labs", "llabs", "fabs", "fabsf", "sqrt", "sqrtf", "cbrt", "pow", "powf", "exp", "expf",
    "log", "logf", "log2", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh",
    "cosh", "tanh", "floor", "ceil", "round", "trunc", "fmod", "fmin", "fmax", "min", "max", "MIN",
    "MAX", "isnan", "isinf", "isfinite", "strlen",
];

/// Calls that write through one of their arguments: (callee, index of the destination buffer).
const WRITES_ARG: &[(&str, usize)] = &[
    ("MPI_Recv", 0),
    ("MPI_Irecv", 0),
    ("MPI_Bcast", 0),
    ("MPI_Allreduce", 1),
    ("MPI_Reduce", 1),
    ("MPI_Gather", 3),
    ("MPI_Allgather", 3),
    ("MPI_Scatter", 3),
    ("memcpy", 0),
    ("memmove", 0),
    ("memset", 0),
    ("strcpy", 0),
    ("strncpy", 0),
    ("snprintf", 0),
    ("sprintf", 0),
    ("fread", 0),
];

/// Operand marker of `p->n++`, `a[i]++`, `(*p)++`: a write that is not to a local variable.
const NOT_LOCAL: &str = "<member>";

fn is_keyword(s: &str) -> bool {
    KEYWORDS.contains(&s)
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// `src` with comments, string and character literals and preprocessor lines blanked to spaces (newlines kept), so
/// byte offsets and line numbers are the same as in the original.
fn blank_noncode(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    let mut line_start = true;
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line_start = true;
            i += 1;
            continue;
        }
        if line_start && c == b'#' {
            // preprocessor line, with backslash continuations
            while i < b.len() {
                if b[i] == b'\n' {
                    if i > 0 && b[i - 1] == b'\\' {
                        i += 1;
                        continue;
                    }
                    break;
                }
                out[i] = b' ';
                i += 1;
            }
            continue;
        }
        if !c.is_ascii_whitespace() {
            line_start = false;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            out[i] = b' ';
            out[i + 1] = b' ';
            i += 2;
            while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                if b[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            for _ in 0..2 {
                if i < b.len() {
                    out[i] = b' ';
                    i += 1;
                }
            }
        } else if c == b'"' || c == b'\'' {
            i += 1;
            while i < b.len() && b[i] != c && b[i] != b'\n' {
                if b[i] == b'\\' && i + 1 < b.len() {
                    out[i] = b' ';
                    i += 1;
                }
                if b[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            if i < b.len() && b[i] == c {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

/// Object-like `#define NAME value` lines of `src` (simple values only).
fn parse_macros(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in src.lines() {
        let Some(rest) = line.trim_start().strip_prefix('#') else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix("define") else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let rest = rest.trim_start();
        let name_len = rest.bytes().take_while(|&c| is_ident_char(c)).count();
        if name_len == 0 || rest.as_bytes().get(name_len) == Some(&b'(') {
            continue; // function-like macro
        }
        let mut value = rest[name_len..].trim();
        for marker in ["//", "/*"] {
            if let Some(p) = value.find(marker) {
                value = value[..p].trim();
            }
        }
        let simple = !value.is_empty()
            && value.len() <= 60
            && value
                .bytes()
                .all(|c| is_ident_char(c) || b" +-*/()<>.%".contains(&c));
        if simple {
            out.push((rest[..name_len].to_string(), value.to_string()));
        }
    }
    out
}

/// Byte ranges of the identifiers in `s`, skipping numeric literals.
fn scan_idents(s: &str) -> Vec<(usize, usize)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            i += 1;
            while i < b.len()
                && (b[i].is_ascii_alphanumeric()
                    || b[i] == b'.'
                    || b[i] == b'_'
                    || ((b[i] == b'+' || b[i] == b'-')
                        && matches!(b[i - 1], b'e' | b'E' | b'p' | b'P')))
            {
                i += 1;
            }
        } else if is_ident_start(c) {
            let st = i;
            while i < b.len() && is_ident_char(b[i]) {
                i += 1;
            }
            out.push((st, i));
        } else {
            i += 1;
        }
    }
    out
}

fn next_non_space(b: &[u8], mut i: usize) -> Option<(usize, u8)> {
    while i < b.len() {
        if !b[i].is_ascii_whitespace() {
            return Some((i, b[i]));
        }
        i += 1;
    }
    None
}

fn prev_non_space(b: &[u8], i: usize) -> Option<(usize, u8)> {
    let mut j = i;
    while j > 0 {
        j -= 1;
        if !b[j].is_ascii_whitespace() {
            return Some((j, b[j]));
        }
    }
    None
}

/// The identifier starting at `s` is a member name (`x.name`, `p->name`).
fn is_member(b: &[u8], s: usize) -> bool {
    match prev_non_space(b, s) {
        Some((_, b'.')) => true,
        Some((j, b'>')) => j >= 1 && b[j - 1] == b'-',
        _ => false,
    }
}

/// Offset of the bracket that closes the one at `open` (any bracket kind counts as nesting).
fn matching(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Splits `s` on commas outside brackets, trimming each piece.
fn split_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out.into_iter().map(|a| a.trim().to_string()).collect()
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Position and length of the first top-level assignment operator of `s` (`=`, `+=`, `<<=`, ...).
fn find_assign(s: &str) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { b[i - 1] } else { b' ' };
                if b.get(i + 1) == Some(&b'=') {
                    i += 2;
                    continue;
                }
                if prev == b'=' || prev == b'!' {
                    i += 1;
                    continue;
                }
                if prev == b'<' || prev == b'>' {
                    if i >= 2 && b[i - 2] == prev {
                        return Some((i - 2, 3));
                    }
                    i += 1;
                    continue;
                }
                if matches!(prev, b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^') {
                    return Some((i - 1, 2));
                }
                return Some((i, 1));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// What an assignment target writes.
struct Target {
    /// `x` for `x`, `*x`, `x[i]`, `x->f`, `T x` and `T *x[4]`.
    name: String,
    /// The target is a whole variable (a bare name or a declaration), not a part of one.
    plain: bool,
    /// The target is a declaration (`T x`).
    decl: bool,
}

fn lhs_target(lhs: &str) -> Option<Target> {
    let b = lhs.as_bytes();
    let mut head_end = b.len();
    for (i, &c) in b.iter().enumerate() {
        if c == b'[' || c == b'.' || (c == b'-' && b.get(i + 1) == Some(&b'>')) {
            head_end = i;
            break;
        }
    }
    let head = &lhs[..head_end];
    let ids: Vec<&str> = scan_idents(head)
        .iter()
        .map(|&(s, e)| &head[s..e])
        .collect();
    let name = ids.iter().rev().find(|s| !is_keyword(s))?;
    let decl = ids.len() >= 2;
    let whole = head_end == b.len() || decl;
    let plain = whole && (decl || (!head.contains('*') && !head.contains('(')));
    Some(Target {
        name: (*name).to_string(),
        plain,
        decl,
    })
}

/// `text` without leading `else` / `if (..)` / `while (..)` / `for (..)` / `switch (..)`; the flag says one was removed.
fn strip_control(text: &str) -> (&str, bool) {
    let mut t = text.trim();
    let mut had = false;
    loop {
        let before = t;
        if let Some(r) = t.strip_prefix("else") {
            if !r.as_bytes().first().is_some_and(|&c| is_ident_char(c)) {
                t = r.trim_start();
                had = true;
            }
        }
        for kw in ["if", "while", "switch", "for"] {
            let Some(r) = t.strip_prefix(kw) else {
                continue;
            };
            let r2 = r.trim_start();
            if r2.starts_with('(') && !r.as_bytes().first().is_some_and(|&c| is_ident_char(c)) {
                if let Some(end) = matching(r2.as_bytes(), 0) {
                    t = r2[end + 1..].trim_start();
                    had = true;
                }
            }
        }
        if t == before {
            return (t, had);
        }
    }
}

/// The three clauses of a leading `for (init; cond; incr)`.
fn for_header(text: &str) -> Option<Vec<&str>> {
    let t = text.trim_start();
    let t = t.strip_prefix("else").map(str::trim_start).unwrap_or(t);
    let r = t.strip_prefix("for")?;
    if r.as_bytes().first().is_some_and(|&c| is_ident_char(c)) {
        return None;
    }
    let r = r.trim_start();
    if !r.starts_with('(') {
        return None;
    }
    let end = matching(r.as_bytes(), 0)?;
    Some(r[1..end].split(';').collect())
}

/// Variables incremented or decremented in `text`; a marker for an operand that is not a plain variable.
fn incdec_targets(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let idents = scan_idents(text);
    let mut out = Vec::new();
    for pat in ["++", "--"] {
        let mut from = 0;
        while let Some(i) = text[from..].find(pat) {
            let at = from + i;
            from = at + 2;
            // postfix: the operand ends right before the operator
            if let Some(&(a, e)) = idents.iter().rev().find(|&&(_, e)| e <= at) {
                if text[e..at].trim().is_empty() {
                    out.push(if is_member(b, a) {
                        NOT_LOCAL.to_string()
                    } else {
                        text[a..e].to_string()
                    });
                    continue;
                }
            }
            if matches!(prev_non_space(b, at), Some((_, b')' | b']'))) {
                out.push(NOT_LOCAL.to_string());
                continue;
            }
            // prefix: the operand starts right after
            if let Some(&(a, e)) = idents.iter().find(|&&(a, _)| a >= at + 2) {
                if text[at + 2..a].trim().is_empty() {
                    out.push(if is_member(b, a) {
                        NOT_LOCAL.to_string()
                    } else {
                        text[a..e].to_string()
                    });
                }
            }
        }
    }
    out
}

/// The variables a declaration statement (or `for` init clause) declares.
fn declared_names(seg: &str) -> Vec<String> {
    let seg = seg.trim();
    let lhs = match find_assign(seg) {
        Some((p, _)) => &seg[..p],
        None => seg,
    };
    let Some(&(s, e)) = scan_idents(lhs).first() else {
        return Vec::new();
    };
    if NOT_DECL.contains(&&lhs[s..e]) || lhs.contains('(') {
        return Vec::new();
    }
    let pieces = split_commas(lhs);
    let mut out = Vec::new();
    for (k, piece) in pieces.iter().enumerate() {
        let t = lhs_target(piece);
        if k == 0 {
            if let Some(t) = t.filter(|t| t.decl) {
                out.push(t.name);
            }
        } else if let Some(&(a, z)) = scan_idents(piece).first() {
            out.push(piece[a..z].to_string());
        }
    }
    out
}

struct Parsed {
    name: String,
    raw: String,
    clean: String,
    line_starts: Vec<usize>,
}

impl Parsed {
    fn line_of(&self, off: usize) -> u32 {
        match self.line_starts.binary_search(&off) {
            Ok(i) => i as u32 + 1,
            Err(i) => i as u32,
        }
    }
}

struct Func {
    name: String,
    file: usize,
    params: Vec<String>,
    def_line: u32,
    open: usize,
    close: usize,
}

#[derive(Clone, Copy)]
struct Stmt {
    start: usize,
    end: usize,
    line_start: u32,
    line_end: u32,
    depth: u32,
}

struct CallSite {
    callee: String,
    /// The call as written (whitespace collapsed).
    expr: String,
    args: Vec<String>,
    line: u32,
}

#[derive(Default)]
struct StmtInfo {
    /// Variables the statement may define (assignment targets, out-parameters).
    defs: Vec<String>,
    /// An unconditional whole-variable assignment: earlier definitions of `defs` are dead.
    kill: bool,
    /// Identifiers the statement reads.
    uses: BTreeSet<String>,
    calls: Vec<CallSite>,
}

/// A call found in the slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceCall {
    pub callee: String,
    /// The call as written in the source.
    pub expr: String,
    /// Line of the call in the sliced function.
    pub call_line: u32,
    /// The variable the result flows through (`None`: the call is in the stopped statement itself).
    pub via: Option<String>,
    pub def_file: String,
    pub def_line: u32,
    /// Expressions to evaluate in the stopped frame for the value, best first (an inferior call, then the callee's
    /// single `return` expression); empty when the function is not provably side-effect free.
    pub eval: Vec<String>,
    pub inner: Vec<InnerCall>,
}

/// A call inside the body of a [`SliceCall`] callee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InnerCall {
    pub callee: String,
    /// The call as written in the callee.
    pub expr: String,
    pub call_line: u32,
    pub def_file: String,
    pub def_line: u32,
    /// Evaluable in the caller's frame with the actual arguments substituted for the callee's parameters.
    pub eval: Vec<String>,
}

/// The backward slice of one stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    pub func: String,
    pub file: String,
    pub line: u32,
    pub calls: Vec<SliceCall>,
}

/// Parsed source files: function definitions and simple macros.
pub struct SourceIndex {
    files: Vec<Parsed>,
    funcs: Vec<Func>,
    macros: HashMap<String, String>,
}

impl SourceIndex {
    pub fn new(files: Vec<SourceFile>) -> Self {
        let mut idx = SourceIndex {
            files: Vec::new(),
            funcs: Vec::new(),
            macros: HashMap::new(),
        };
        for f in files {
            for (k, v) in parse_macros(&f.text) {
                idx.macros.entry(k).or_insert(v);
            }
            let clean = blank_noncode(&f.text);
            let mut line_starts = vec![0usize];
            for (i, c) in f.text.bytes().enumerate() {
                if c == b'\n' {
                    line_starts.push(i + 1);
                }
            }
            let fi = idx.files.len();
            idx.files.push(Parsed {
                name: f.name,
                raw: f.text,
                clean,
                line_starts,
            });
            let found = find_functions(&idx.files[fi], fi);
            idx.funcs.extend(found);
        }
        idx
    }

    pub fn has_function(&self, name: &str) -> bool {
        self.funcs.iter().any(|f| f.name == name)
    }

    fn find_func(&self, name: &str, file: &str) -> Option<&Func> {
        let first = self.funcs.iter().find(|f| f.name == name)?;
        Some(
            self.funcs
                .iter()
                .find(|f| f.name == name && self.files[f.file].name == file)
                .unwrap_or(first),
        )
    }

    /// The definition of `name` as seen from a function in file `near`: the one in the same file, else the only one.
    /// A name defined in several other files (`static` helpers that share a name) is ambiguous: no answer.
    fn user_func(&self, name: &str, near: usize) -> Option<&Func> {
        let mut cands = self.funcs.iter().filter(|f| f.name == name);
        let first = cands.next()?;
        if let Some(same) = self.funcs.iter().find(|f| f.name == name && f.file == near) {
            return Some(same);
        }
        if cands.next().is_some() {
            return None;
        }
        Some(first)
    }

    fn stmts_of(&self, f: &Func) -> Vec<Stmt> {
        split_statements(&self.files[f.file], f.open, f.close)
    }

    fn stmt_text(&self, f: &Func, s: &Stmt) -> &str {
        &self.files[f.file].clean[s.start..s.end]
    }

    /// Calls of a statement (all nesting levels), in source order. `base` is the offset of `text` in the file.
    fn calls_in(&self, file: usize, base: usize, text: &str) -> Vec<CallSite> {
        let p = &self.files[file];
        let b = text.as_bytes();
        let mut out = Vec::new();
        for (s, e) in scan_idents(text) {
            let name = &text[s..e];
            if is_keyword(name) || is_member(b, s) {
                continue;
            }
            let Some((pi, b'(')) = next_non_space(b, e) else {
                continue;
            };
            let Some(close) = matching(b, pi) else {
                continue;
            };
            out.push(CallSite {
                callee: name.to_string(),
                expr: normalize_ws(&p.raw[base + s..base + close + 1]),
                args: split_commas(&text[pi + 1..close]),
                line: p.line_of(base + s),
            });
        }
        out
    }

    /// Arrays declared in the function (`double out[N];`).
    fn array_vars(&self, f: &Func, stmts: &[Stmt]) -> HashSet<String> {
        let mut out = HashSet::new();
        for s in stmts {
            let t = self.stmt_text(f, s);
            let lhs = match find_assign(t) {
                Some((p, _)) => &t[..p],
                None => t,
            };
            let Some(br) = lhs.find('[') else { continue };
            let ids: Vec<&str> = scan_idents(&lhs[..br])
                .iter()
                .map(|&(a, e)| &lhs[a..e])
                .collect();
            if let (true, Some(n)) = (ids.len() >= 2, ids.last()) {
                out.insert((*n).to_string());
            }
        }
        out
    }

    /// Parameters and declared variables of the function: the names whose assignment is local to a call.
    fn locals_of(&self, f: &Func, stmts: &[Stmt]) -> HashSet<String> {
        let mut out: HashSet<String> = f.params.iter().cloned().collect();
        for s in stmts {
            let t = self.stmt_text(f, s);
            if let Some(segs) = for_header(t) {
                if let Some(init) = segs.first() {
                    out.extend(declared_names(init));
                }
            }
            out.extend(declared_names(strip_control(t).0));
        }
        out
    }

    /// Whether the function `callee` writes through its parameter number `k`.
    fn writes_param(&self, callee: &Func, k: usize) -> bool {
        let Some(name) = callee.params.get(k) else {
            return false;
        };
        self.stmts_of(callee).iter().any(|s| {
            let (rest, _) = strip_control(self.stmt_text(callee, s));
            find_assign(rest)
                .and_then(|(p, _)| lhs_target(&rest[..p]))
                .is_some_and(|t| &t.name == name && !t.plain)
        })
    }

    fn analyze(&self, f: &Func, s: &Stmt, arrays: &HashSet<String>) -> StmtInfo {
        let p = &self.files[f.file];
        let text = &p.clean[s.start..s.end];
        let b = text.as_bytes();
        let mut info = StmtInfo {
            calls: self.calls_in(f.file, s.start, text),
            ..Default::default()
        };
        let (rest, had_control) = strip_control(text);
        let assign =
            find_assign(rest).and_then(|(ap, al)| lhs_target(&rest[..ap]).map(|t| (ap, al, t)));
        // the target of a whole-variable assignment is written, not read (`t = f(a)` does not use `t`)
        let rest_off = rest.as_ptr() as usize - text.as_ptr() as usize;
        let written_span = assign
            .as_ref()
            .filter(|(_, al, t)| t.plain && *al == 1)
            .map(|(ap, _, _)| (rest_off, rest_off + ap));
        // identifiers read: everything but keywords, call names, members and the assigned variable
        let call_names: HashSet<&str> = info.calls.iter().map(|c| c.callee.as_str()).collect();
        for (a, e) in scan_idents(text) {
            let n = &text[a..e];
            if is_keyword(n) || is_member(b, a) {
                continue;
            }
            if written_span.is_some_and(|(lo, hi)| a >= lo && e <= hi) {
                continue;
            }
            if call_names.contains(n) && next_non_space(b, e).is_some_and(|(_, c)| c == b'(') {
                continue;
            }
            info.uses.insert(n.to_string());
        }
        // `for (init; cond; incr)`: the loop variables are defined by the header
        if let Some(segs) = for_header(text) {
            if let Some(t) = segs
                .first()
                .and_then(|init| find_assign(init).and_then(|(ap, _)| lhs_target(&init[..ap])))
            {
                info.defs.push(t.name);
            }
            if let Some(incr) = segs.get(2) {
                if let Some(&(a, e)) = scan_idents(incr)
                    .iter()
                    .find(|&&(a, e)| !is_keyword(&incr[a..e]))
                {
                    info.defs.push(incr[a..e].to_string());
                }
            }
        }
        if let Some((_, al, t)) = assign {
            info.kill = t.plain && al == 1 && !had_control && s.depth == 0;
            info.defs.push(t.name);
        }
        info.defs
            .extend(incdec_targets(text).into_iter().filter(|t| t != NOT_LOCAL));
        // `&x` passed as an out-parameter
        for (i, &c) in b.iter().enumerate() {
            if c != b'&' || b.get(i + 1) == Some(&b'&') || (i > 0 && b[i - 1] == b'&') {
                continue;
            }
            if !matches!(prev_non_space(b, i), Some((_, b'(' | b',' | b'='))) {
                continue;
            }
            if let Some(&(a, e)) = scan_idents(&text[i + 1..]).first() {
                if text[i + 1..i + 1 + a].trim().is_empty() {
                    info.defs.push(text[i + 1 + a..i + 1 + e].to_string());
                }
            }
        }
        // destination buffers of well-known calls, and arguments a user callee writes through
        for call in &info.calls {
            if let Some(&(_, k)) = WRITES_ARG.iter().find(|(n, _)| *n == call.callee) {
                if let Some(a) = call.args.get(k) {
                    if let Some(&(x, y)) = scan_idents(a).first() {
                        info.defs.push(a[x..y].to_string());
                    }
                }
            }
            let Some(callee) = self.user_func(&call.callee, f.file) else {
                continue;
            };
            for (k, a) in call.args.iter().enumerate() {
                let ids = scan_idents(a);
                let bare = ids.len() == 1 && ids[0] == (0, a.len());
                if bare && (arrays.contains(a) || self.writes_param(callee, k)) {
                    info.defs.push(a.clone());
                }
            }
        }
        info
    }

    /// Whether calling `f` cannot change the program state.
    fn is_pure(&self, f: &Func, stack: &mut Vec<String>) -> bool {
        if stack.len() > 3 || stack.contains(&f.name) {
            return false; // recursion or a deep chain: not provably pure
        }
        stack.push(f.name.clone());
        let ok = self.pure_body(f, stack);
        stack.pop();
        ok
    }

    fn pure_body(&self, f: &Func, stack: &mut Vec<String>) -> bool {
        let stmts = self.stmts_of(f);
        let locals = self.locals_of(f, &stmts);
        let local_write =
            |lhs: &str| lhs_target(lhs).is_some_and(|t| t.plain && locals.contains(&t.name));
        for s in &stmts {
            let text = self.stmt_text(f, s);
            let has_static = text
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|w| w == "static");
            if has_static && !text.contains("const") {
                return false;
            }
            if incdec_targets(text).iter().any(|t| !locals.contains(t)) {
                return false;
            }
            if let Some(segs) = for_header(text) {
                for seg in [segs.first(), segs.get(2)].into_iter().flatten() {
                    if let Some((ap, _)) = find_assign(seg) {
                        if !local_write(&seg[..ap]) {
                            return false;
                        }
                    }
                }
            }
            let (rest, _) = strip_control(text);
            if let Some((ap, _)) = find_assign(rest) {
                if !local_write(&rest[..ap]) {
                    return false;
                }
            }
            for c in self.calls_in(f.file, s.start, text) {
                let allowed = PURE_LIBC.contains(&c.callee.as_str())
                    || self
                        .user_func(&c.callee, f.file)
                        .is_some_and(|g| self.is_pure(g, stack));
                if !allowed {
                    return false;
                }
            }
        }
        true
    }

    /// `expr` is safe to evaluate in the stopped process: no assignment, no increment, and every call in it is a pure
    /// user function or a pure library function.
    fn expr_is_safe(&self, expr: &str, near: usize) -> bool {
        if find_assign(expr).is_some() || expr.contains("++") || expr.contains("--") {
            return false;
        }
        let b = expr.as_bytes();
        for (s, e) in scan_idents(expr) {
            let name = &expr[s..e];
            if is_keyword(name)
                || is_member(b, s)
                || !next_non_space(b, e).is_some_and(|(_, c)| c == b'(')
            {
                continue;
            }
            if PURE_LIBC.contains(&name) {
                continue;
            }
            match self.user_func(name, near) {
                Some(g) if self.is_pure(g, &mut Vec::new()) => {}
                _ => return false,
            }
        }
        true
    }

    /// `expr` with object-like macros replaced by their values.
    fn expand_macros(&self, expr: &str) -> String {
        let mut cur = expr.to_string();
        for _ in 0..3 {
            let mut out = String::new();
            let mut last = 0;
            let mut changed = false;
            for (s, e) in scan_idents(&cur) {
                if let Some(v) = self.macros.get(&cur[s..e]) {
                    out.push_str(&cur[last..s]);
                    if v.bytes().all(is_ident_char) {
                        out.push_str(v);
                    } else {
                        out.push('(');
                        out.push_str(v);
                        out.push(')');
                    }
                    last = e;
                    changed = true;
                }
            }
            out.push_str(&cur[last..]);
            cur = out;
            if !changed {
                break;
            }
        }
        cur
    }

    /// The single `return EXPR;` of a function body, if that is all it does.
    fn single_return(&self, f: &Func) -> Option<&str> {
        let stmts = self.stmts_of(f);
        let [only] = stmts.as_slice() else {
            return None;
        };
        let r = self.stmt_text(f, only).trim().strip_prefix("return")?;
        if r.as_bytes().first().is_some_and(|&c| is_ident_char(c)) {
            return None;
        }
        Some(r.trim())
    }

    /// Replaces the identifiers `params[i]` of `text` by `actuals[i]` (parenthesised unless a bare name or number).
    fn substitute(&self, text: &str, params: &[String], actuals: &[String]) -> String {
        let b = text.as_bytes();
        let mut out = String::new();
        let mut last = 0;
        for (s, e) in scan_idents(text) {
            if is_member(b, s) {
                continue;
            }
            let Some(k) = params.iter().position(|p| p == &text[s..e]) else {
                continue;
            };
            out.push_str(&text[last..s]);
            let a = actuals[k].trim();
            if a.bytes().all(is_ident_char) {
                out.push_str(a);
            } else {
                out.push('(');
                out.push_str(a);
                out.push(')');
            }
            last = e;
        }
        out.push_str(&text[last..]);
        out
    }

    /// Evaluation candidates for a call of `callee` with the actual arguments `args`: the call itself, then the
    /// callee's single `return` expression. Empty unless `callee` is pure.
    fn eval_candidates(
        &self,
        callee: &Func,
        expr: &str,
        args: &[String],
        near: usize,
    ) -> Vec<String> {
        let mut out = Vec::new();
        if !self.is_pure(callee, &mut Vec::new()) {
            return out;
        }
        let direct = self.expand_macros(expr);
        if self.expr_is_safe(&direct, near) {
            out.push(direct);
        }
        if args.len() == callee.params.len() {
            if let Some(ret) = self.single_return(callee) {
                let inl = self.expand_macros(&self.substitute(ret, &callee.params, args));
                if self.expr_is_safe(&inl, near) {
                    out.push(inl);
                }
            }
        }
        out
    }

    /// The backward slice of the statement at `file:line` in `func`.
    pub fn backward_slice(&self, func: &str, file: &str, line: u32) -> Option<Slice> {
        let f = self.find_func(func, file)?;
        let stmts = self.stmts_of(f);
        let stop = stmts
            .iter()
            .position(|s| s.line_start <= line && line <= s.line_end)
            .or_else(|| stmts.iter().rposition(|s| s.line_start <= line))?;
        let arrays = self.array_vars(f, &stmts);
        let infos: Vec<StmtInfo> = stmts[..=stop]
            .iter()
            .map(|s| self.analyze(f, s, &arrays))
            .collect();

        // (call, via variable) in slice order: the stopped statement first, then the nearest definition first
        let mut found: Vec<(&CallSite, Option<String>)> =
            infos[stop].calls.iter().map(|c| (c, None)).collect();
        let mut need: BTreeSet<String> = infos[stop].uses.clone();
        for info in infos[..stop].iter().rev() {
            let Some(via) = info.defs.iter().find(|d| need.contains(*d)).cloned() else {
                continue;
            };
            found.extend(info.calls.iter().map(|c| (c, Some(via.clone()))));
            if info.kill {
                for d in &info.defs {
                    need.remove(d);
                }
            }
            need.extend(info.uses.iter().cloned());
        }

        let mut calls: Vec<SliceCall> = Vec::new();
        // callee-level calls are expanded for every direct call (the arguments differ: `g`, `g - 1`), within a budget
        let mut inner_budget = MAX_INNER_TOTAL;
        let mut seen_inner: HashSet<(String, String)> = HashSet::new();
        for (c, via) in found {
            let Some(callee) = self.user_func(&c.callee, f.file) else {
                continue;
            };
            if calls
                .iter()
                .any(|x| x.expr == c.expr && x.call_line == c.line)
            {
                continue;
            }
            if calls.len() >= MAX_DIRECT_CALLS {
                break;
            }
            let mut inner = self.inner_calls(callee, &c.args, f.file);
            inner.retain(|ic| {
                let shown = ic.eval.first().unwrap_or(&ic.expr).clone();
                seen_inner.insert((ic.callee.clone(), shown))
            });
            inner.truncate(inner_budget);
            inner_budget -= inner.len();
            calls.push(SliceCall {
                callee: c.callee.clone(),
                expr: c.expr.clone(),
                call_line: c.line,
                via,
                def_file: self.files[callee.file].name.clone(),
                def_line: callee.def_line,
                eval: self.eval_candidates(callee, &c.expr, &c.args, f.file),
                inner,
            });
        }
        Some(Slice {
            func: f.name.clone(),
            file: self.files[f.file].name.clone(),
            line,
            calls,
        })
    }

    /// The user functions called by `callee`, with expressions to evaluate them in the caller's frame.
    fn inner_calls(&self, callee: &Func, actuals: &[String], near: usize) -> Vec<InnerCall> {
        let mut out: Vec<InnerCall> = Vec::new();
        for s in self.stmts_of(callee) {
            let text = self.stmt_text(callee, &s);
            for c in self.calls_in(callee.file, s.start, text) {
                if c.callee == callee.name || out.iter().any(|x| x.callee == c.callee) {
                    continue;
                }
                let Some(g) = self.user_func(&c.callee, callee.file) else {
                    continue;
                };
                if out.len() >= MAX_INNER_CALLS {
                    return out;
                }
                // evaluable in the caller's frame only when the arguments are made of the callee's parameters
                let params_only = c.args.iter().all(|a| {
                    scan_idents(a).iter().all(|&(x, y)| {
                        let n = &a[x..y];
                        is_keyword(n)
                            || callee.params.iter().any(|p| p == n)
                            || self.macros.contains_key(n)
                    })
                });
                let eval = if params_only && actuals.len() == callee.params.len() {
                    // an argument that is exactly a parameter becomes the actual argument as written
                    let sub_args: Vec<String> = c
                        .args
                        .iter()
                        .map(|a| match callee.params.iter().position(|p| p == a) {
                            Some(k) => actuals[k].trim().to_string(),
                            None => self.substitute(a, &callee.params, actuals),
                        })
                        .collect();
                    let sub_call = format!("{}({})", c.callee, sub_args.join(", "));
                    self.eval_candidates(g, &sub_call, &sub_args, near)
                } else {
                    Vec::new()
                };
                out.push(InnerCall {
                    callee: c.callee.clone(),
                    expr: c.expr.clone(),
                    call_line: c.line,
                    def_file: self.files[g.file].name.clone(),
                    def_line: g.def_line,
                    eval,
                });
            }
        }
        out
    }
}

/// Function definitions at the top level of a file.
fn find_functions(p: &Parsed, file: usize) -> Vec<Func> {
    let clean = &p.clean;
    let b = clean.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut depth = 0i32;
    while i < b.len() {
        let c = b[i];
        if c == b'{' {
            depth += 1;
            i += 1;
        } else if c == b'}' {
            depth = (depth - 1).max(0);
            i += 1;
        } else if depth == 0 && is_ident_start(c) {
            let st = i;
            while i < b.len() && is_ident_char(b[i]) {
                i += 1;
            }
            let name = &clean[st..i];
            if is_keyword(name) {
                continue;
            }
            let Some((pi, b'(')) = next_non_space(b, i) else {
                continue;
            };
            let Some(pc) = matching(b, pi) else { continue };
            let Some((bi, b'{')) = next_non_space(b, pc + 1) else {
                continue;
            };
            let Some(bc) = matching(b, bi) else { continue };
            let params = split_commas(&clean[pi + 1..pc])
                .into_iter()
                .filter(|a| a != "void" && a != "..." && !a.is_empty())
                .filter_map(|a| {
                    let head = a.split('[').next().unwrap_or(&a).to_string();
                    scan_idents(&head)
                        .iter()
                        .map(|&(s, e)| head[s..e].to_string())
                        .rfind(|n| !is_keyword(n))
                })
                .collect();
            out.push(Func {
                name: name.to_string(),
                file,
                params,
                def_line: p.line_of(st),
                open: bi,
                close: bc,
            });
            i = bc + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// Statements of a function body: split at `;`, `{` and `}` outside brackets, so a `for (a; b; c)` header is one.
fn split_statements(p: &Parsed, open: usize, close: usize) -> Vec<Stmt> {
    let b = p.clean.as_bytes();
    let mut out = Vec::new();
    let mut start = open + 1;
    let mut paren = 0i32;
    let mut depth = 0u32;
    let push = |s: usize, e: usize, depth: u32, out: &mut Vec<Stmt>| {
        let (mut s, mut e) = (s, e);
        while s < e && b[s].is_ascii_whitespace() {
            s += 1;
        }
        while e > s && b[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        let t = &p.clean[s..e];
        if t.is_empty() || t == "else" || t == "do" {
            return;
        }
        out.push(Stmt {
            start: s,
            end: e,
            line_start: p.line_of(s),
            line_end: p.line_of(e.saturating_sub(1).max(s)),
            depth,
        });
    };
    for (i, &c) in b.iter().enumerate().take(close).skip(open + 1) {
        match c {
            b'(' | b'[' => paren += 1,
            b')' | b']' => paren -= 1,
            b';' if paren <= 0 => {
                push(start, i, depth, &mut out);
                start = i + 1;
            }
            b'{' if paren <= 0 => {
                push(start, i, depth, &mut out);
                start = i + 1;
                depth += 1;
            }
            b'}' if paren <= 0 => {
                push(start, i, depth, &mut out);
                start = i + 1;
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    push(start, close, depth, &mut out);
    out
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let head: String = s.chars().take(n.saturating_sub(3)).collect();
        format!("{head}...")
    }
}

/// Renders the slice. `value_of` returns the per-rank value text of an evaluated expression (`"NULL on [1-3]"`).
pub fn render(slice: &Slice, value_of: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    let value = |cands: &[String]| -> Option<String> { cands.iter().find_map(|e| value_of(e)) };
    let mut lines = Vec::new();
    for c in &slice.calls {
        let mut l = format!("  {} [{}:{}]", clip(&c.expr, 70), c.def_file, c.def_line);
        if let Some(v) = &c.via {
            l.push_str(&format!(
                " flows into `{v}` ({}:{})",
                slice.file, c.call_line
            ));
        }
        if let Some(v) = value(&c.eval) {
            l.push_str(&format!(" = {v}"));
        }
        lines.push(l);
        for ic in &c.inner {
            let shown = ic.eval.first().map(String::as_str).unwrap_or(&ic.expr);
            let mut l = format!(
                "    inside {}: {} [{}:{}]",
                c.callee,
                clip(shown, 70),
                ic.def_file,
                ic.def_line
            );
            if let Some(v) = value(&ic.eval) {
                l.push_str(&format!(" = {v}"));
            }
            lines.push(l);
        }
    }
    lines
}

/// Every expression the caller should evaluate for `slice`, without duplicates, in display order.
pub fn eval_exprs(slice: &Slice) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for c in &slice.calls {
        for e in c
            .eval
            .iter()
            .chain(c.inner.iter().flat_map(|i| i.eval.iter()))
        {
            if !out.contains(e) {
                out.push(e.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLUMN_MAP: &str = r#"#include <stdlib.h>

#include "app.h"

void column_map_set_halo(ColumnMap *m, double left, double right) {
    m->ghost[0] = left;
    m->ghost[1] = right;
}

static int column_is_owned(const ColumnMap *m, long col) {
    return col >= 0 && col < m->count;
}

const double *column_value(const ColumnMap *m, long global_col) {
    static const double zero = 0.0;
    if (global_col < 0 || global_col >= m->total) return &zero;
    if (column_is_owned(m, global_col)) return m->rows[global_col - m->first];
    for (int k = 0; k < 2; k++)
        if (m->ghost_col[k] == global_col) return &m->ghost[k];
    return NULL;
}
"#;

    const ASSEMBLE: &str = r#"#include "app.h"

double cell_source(long global_index) {
    return (double)(global_index % 7) + 1.0;
}

/* field[g] = value[g] + 0.5 * (value[g-1] + value[g+1]), neighbours looked up by global column. */
void assemble_field(const Partition *p, const ColumnMap *map, double *field) {
    for (long i = 0; i < p->count; i++) {
        long g = p->first + i;
        field[i] = *column_value(map, g) + 0.5 * (*column_value(map, g - 1) + *column_value(map, g + 1));
    }
}
"#;

    const BUDGET: &str = r#"#include "app.h"

/* Expected number of active cells in a layer of the given width: about 4 of every 7 cells are active. */
int layer_budget(int width) {
    return (width * 4) / 7;
}
"#;

    const GHOST: &str = r#"#include <stdlib.h>

#include "app.h"

#define ACTIVE_THRESHOLD 4.0

static int is_active(long global_index) {
    return cell_source(global_index) >= ACTIVE_THRESHOLD;
}

static int layer_start(const Partition *p) {
    return p->count > LAYER_WIDTH ? (int)(p->count - LAYER_WIDTH) : 0;
}

/* Values of the active cells among the last LAYER_WIDTH owned cells. */
static int pack_layer(const Partition *p, const double *source, double *out) {
    int n = 0;
    for (long i = layer_start(p); i < p->count; i++)
        if (is_active(p->first + i)) out[n++] = source[i];
    return n;
}

/* Returns how many received values differ from the cells the sender owns. */
long exchange_ghost_layer(const Partition *p, const double *source, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int below = rank > 0 ? rank - 1 : MPI_PROC_NULL;
    int above = rank < size - 1 ? rank + 1 : MPI_PROC_NULL;

    double out[LAYER_WIDTH];
    int nout = pack_layer(p, source, out);

    int budget = layer_budget(LAYER_WIDTH);
    double *in = malloc((size_t)budget * sizeof *in);
    int nrecv = 0;
    MPI_Request reqs[2];
    MPI_Irecv(in, budget, MPI_DOUBLE, below, 21, comm, &reqs[0]);
    MPI_Isend(out, nout, MPI_DOUBLE, above, 21, comm, &reqs[1]);
    MPI_Status st;
    MPI_Wait(&reqs[0], &st);
    if (below != MPI_PROC_NULL) MPI_Get_count(&st, MPI_DOUBLE, &nrecv);
    MPI_Wait(&reqs[1], MPI_STATUS_IGNORE);
    return 0;
}
"#;

    const APP_H: &str = "#define LAYER_WIDTH 16\n";

    fn file(n: &str, t: &str) -> SourceFile {
        SourceFile {
            name: n.into(),
            text: t.into(),
        }
    }

    fn index() -> SourceIndex {
        SourceIndex::new(vec![
            file("column_map.c", COLUMN_MAP),
            file("assemble.c", ASSEMBLE),
            file("budget.c", BUDGET),
            file("ghost_layer.c", GHOST),
            file("app.h", APP_H),
        ])
    }

    fn line_of(src: &str, needle: &str) -> u32 {
        src.lines().position(|l| l.contains(needle)).unwrap() as u32 + 1
    }

    #[test]
    fn functions_and_params_are_found() {
        let idx = index();
        for n in [
            "column_is_owned",
            "column_value",
            "assemble_field",
            "layer_budget",
            "pack_layer",
            "exchange_ghost_layer",
        ] {
            assert!(idx.has_function(n), "{n}");
        }
        let f = idx.find_func("pack_layer", "ghost_layer.c").unwrap();
        assert_eq!(f.params, ["p", "source", "out"]);
    }

    #[test]
    fn segfault_on_a_null_return_names_the_callee_and_what_it_calls() {
        let idx = index();
        let s = idx
            .backward_slice("assemble_field", "assemble.c", 11)
            .unwrap();
        let direct: Vec<&str> = s.calls.iter().map(|c| c.expr.as_str()).collect();
        assert_eq!(
            direct,
            [
                "column_value(map, g)",
                "column_value(map, g - 1)",
                "column_value(map, g + 1)"
            ]
        );
        let first = &s.calls[0];
        assert_eq!(
            (first.def_file.as_str(), first.def_line),
            ("column_map.c", 14)
        );
        assert_eq!(first.via, None);
        // the callee's own call, in terms of the caller's arguments, with its single-return body as a fallback
        assert_eq!(first.inner.len(), 1, "{:?}", first.inner);
        let inner = &first.inner[0];
        assert_eq!(inner.callee, "column_is_owned");
        assert_eq!(inner.eval[0], "column_is_owned(map, g)");
        assert_eq!(inner.eval[1], "g >= 0 && g < map->count");
        // every direct call is expanded with its own arguments: `g - 1` is the neighbour that is not owned
        let second = &s.calls[1].inner[0];
        assert_eq!(second.eval[0], "column_is_owned(map, g - 1)");
        assert_eq!(second.eval[1], "(g - 1) >= 0 && (g - 1) < map->count");
        assert_eq!(s.calls[2].inner[0].eval[0], "column_is_owned(map, g + 1)");
        // column_value writes nothing, so it may be called from the debugger
        assert_eq!(first.eval, ["column_value(map, g)"]);
    }

    #[test]
    fn mpi_error_at_a_wait_follows_the_buffer_size_back_to_its_call() {
        let idx = index();
        let line = line_of(GHOST, "MPI_Wait(&reqs[0]");
        let s = idx
            .backward_slice("exchange_ghost_layer", "ghost_layer.c", line)
            .unwrap();
        let names: Vec<&str> = s.calls.iter().map(|c| c.callee.as_str()).collect();
        assert_eq!(names, ["layer_budget", "pack_layer"], "{s:#?}");
        let budget = &s.calls[0];
        assert_eq!(budget.via.as_deref(), Some("budget"));
        assert_eq!((budget.def_file.as_str(), budget.def_line), ("budget.c", 4));
        // LAYER_WIDTH comes from a #define: gdb without macro info could not evaluate it by name
        assert_eq!(budget.eval[0], "layer_budget(16)");
        assert_eq!(budget.eval[1], "(16 * 4) / 7");
        // pack_layer writes through `out`: never called from the debugger
        assert!(s.calls[1].eval.is_empty());
        assert_eq!(s.calls[1].via.as_deref(), Some("nout"));
    }

    #[test]
    fn impure_callees_are_listed_but_never_evaluated() {
        let src = r#"
static int counter;
int bump(int x) {
    counter += x;
    return counter;
}
int pure_twice(int x) {
    return x * 2;
}
int via_mpi(MPI_Comm c) {
    int r;
    MPI_Comm_rank(c, &r);
    return r;
}
int use(int a, MPI_Comm c) {
    int u = bump(a);
    int v = pure_twice(a);
    int w = via_mpi(c);
    return u + v + w;
}
"#;
        let idx = SourceIndex::new(vec![file("x.c", src)]);
        let s = idx
            .backward_slice("use", "x.c", line_of(src, "return u + v + w"))
            .unwrap();
        let by: HashMap<&str, &SliceCall> =
            s.calls.iter().map(|c| (c.callee.as_str(), c)).collect();
        assert!(by["bump"].eval.is_empty());
        assert!(by["via_mpi"].eval.is_empty());
        assert_eq!(by["pure_twice"].eval[0], "pure_twice(a)");
        assert_eq!(by["pure_twice"].via.as_deref(), Some("v"));
    }

    #[test]
    fn a_function_that_increments_a_member_or_loops_over_a_local_is_told_apart() {
        let src = r#"
int sum_to(int n) {
    int s = 0;
    for (int i = 0; i < n; i++) s += i;
    return s;
}
int tick(Counter *c) {
    c->n++;
    return c->n;
}
int f(int a, Counter *c) {
    int x = sum_to(a);
    int y = tick(c);
    return x + y;
}
"#;
        let idx = SourceIndex::new(vec![file("m.c", src)]);
        let s = idx
            .backward_slice("f", "m.c", line_of(src, "return x + y"))
            .unwrap();
        let by: HashMap<&str, &SliceCall> =
            s.calls.iter().map(|c| (c.callee.as_str(), c)).collect();
        assert_eq!(by["sum_to"].eval, ["sum_to(a)"]);
        assert!(by["tick"].eval.is_empty());
    }

    #[test]
    fn a_killed_definition_hides_what_fed_the_overwritten_value() {
        let src = r#"
int old_source(int x) { return x + 1; }
int new_source(int x) { return x + 2; }
int f(int a) {
    int t = old_source(a);
    t = new_source(a);
    return t;
}
"#;
        let idx = SourceIndex::new(vec![file("k.c", src)]);
        let s = idx
            .backward_slice("f", "k.c", line_of(src, "return t;"))
            .unwrap();
        let names: Vec<&str> = s.calls.iter().map(|c| c.callee.as_str()).collect();
        assert_eq!(names, ["new_source"]);
    }

    #[test]
    fn comments_and_strings_do_not_create_calls() {
        let src = r#"
int helper(int x) { return x; }
int f(int a) {
    /* helper(a) was here */
    const char *s = "helper(a)";
    // helper(a)
    int r = a + 1;
    return r;
}
"#;
        let idx = SourceIndex::new(vec![file("c.c", src)]);
        let s = idx
            .backward_slice("f", "c.c", line_of(src, "return r;"))
            .unwrap();
        assert!(s.calls.is_empty(), "{s:?}");
    }

    #[test]
    fn render_shows_values_flow_and_callee_calls() {
        let idx = index();
        let s = idx
            .backward_slice("assemble_field", "assemble.c", 11)
            .unwrap();
        let lines = render(&s, &|e| match e {
            "column_value(map, g)" => Some("NULL on [1-3]".into()),
            "column_is_owned(map, g)" => Some("0 on [1-3]".into()),
            _ => None,
        });
        assert_eq!(
            lines[0],
            "  column_value(map, g) [column_map.c:14] = NULL on [1-3]"
        );
        assert_eq!(
            lines[1],
            "    inside column_value: column_is_owned(map, g) [column_map.c:10] = 0 on [1-3]"
        );
        assert!(lines.iter().all(|l| l.len() < 200));
        assert_eq!(eval_exprs(&s)[0], "column_value(map, g)");
        let via = idx
            .backward_slice(
                "exchange_ghost_layer",
                "ghost_layer.c",
                line_of(GHOST, "MPI_Wait(&reqs[0]"),
            )
            .unwrap();
        let l = render(&via, &|e| {
            (e == "layer_budget(16)").then(|| "9 on [1]".to_string())
        });
        assert_eq!(
            l[0],
            "  layer_budget(LAYER_WIDTH) [budget.c:4] flows into `budget` (ghost_layer.c:34) = 9 on [1]"
        );
    }

    #[test]
    fn a_static_helper_that_shares_a_name_resolves_in_the_callers_file() {
        let a = "static int helper(int x) { return x + 1; }\nint fa(int v) {\n    int r = helper(v);\n    return r;\n}\n";
        let b = "static int helper(int x) { return x * 2; }\nint fb(int v) {\n    int r = helper(v);\n    return r;\n}\n";
        let c = "int fc(int v) {\n    int r = helper(v);\n    return r;\n}\n";
        let idx = SourceIndex::new(vec![file("a.c", a), file("b.c", b), file("c.c", c)]);
        let sa = idx.backward_slice("fa", "a.c", 4).unwrap();
        assert_eq!(sa.calls[0].def_file, "a.c");
        assert_eq!(sa.calls[0].eval[1], "v + 1");
        let sb = idx.backward_slice("fb", "b.c", 4).unwrap();
        assert_eq!(sb.calls[0].def_file, "b.c");
        assert_eq!(sb.calls[0].eval[1], "v * 2");
        // a file with no `helper` of its own cannot tell which of the two is meant
        let sc = idx.backward_slice("fc", "c.c", 3).unwrap();
        assert!(sc.calls.is_empty(), "{sc:?}");
    }

    #[test]
    fn unknown_function_gives_no_slice() {
        assert!(index().backward_slice("nope", "x.c", 3).is_none());
    }
}
