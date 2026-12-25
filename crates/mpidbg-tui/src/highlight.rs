//! Zero-dependency lightweight syntax highlighter for HPC source languages
//! (C, C++, CUDA `.cu`/`.cuh`, Fortran `.f90`/`.f95`, and Python).

use ratatui::{
    style::{Color, Modifier, Style},
    text::Span,
};

const C_CUDA_KEYWORDS: &[&str] = &[
    "auto",
    "bool",
    "break",
    "case",
    "char",
    "class",
    "const",
    "constexpr",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "false",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "namespace",
    "nullptr",
    "private",
    "public",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "template",
    "true",
    "typedef",
    "typename",
    "union",
    "unsigned",
    "using",
    "virtual",
    "void",
    "volatile",
    "while",
    "size_t",
    "ssize_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "int32_t",
    "int64_t",
    "__global__",
    "__device__",
    "__host__",
    "__shared__",
    "__constant__",
    "__syncthreads",
];

const FORTRAN_KEYWORDS: &[&str] = &[
    "module",
    "end",
    "program",
    "subroutine",
    "function",
    "contains",
    "use",
    "implicit",
    "none",
    "integer",
    "real",
    "double",
    "precision",
    "complex",
    "logical",
    "character",
    "allocatable",
    "allocate",
    "deallocate",
    "dimension",
    "intent",
    "in",
    "out",
    "inout",
    "parameter",
    "save",
    "do",
    "enddo",
    "while",
    "if",
    "then",
    "else",
    "elseif",
    "endif",
    "select",
    "case",
    "call",
    "return",
    "exit",
    "cycle",
    "stop",
    "print",
    "write",
    "read",
    "omp",
    "parallel",
    "target",
];

fn is_mpi_symbol(tok: &str) -> bool {
    let up = tok.to_ascii_uppercase();
    up.starts_with("MPI_")
        || up.starts_with("PMPI_")
        || up.starts_with("CUDA")
        || up.starts_with("HIP")
}

/// Highlights a single source line into styled `Span`s based on file extension (`ext`).
pub fn highlight_code_line(line: &str, ext: &str) -> Vec<Span<'static>> {
    let is_fortran = matches!(
        ext.to_ascii_lowercase().as_str(),
        "f" | "for" | "f90" | "f95" | "f03" | "f08" | "f90p"
    );

    let trimmed = line.trim_start();
    if !is_fortran && trimmed.starts_with('#') {
        return vec![Span::styled(
            line.to_string(),
            Style::default().fg(Color::Magenta),
        )];
    }

    // Split trailing single-line comment (`!` in Fortran, `//` in C/C++/CUDA) outside quotes
    let (code_part, comment_part) = split_line_comment(line, is_fortran);
    let mut spans: Vec<Span<'static>> = Vec::new();

    let chars: Vec<char> = code_part.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let start = i;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let lit: String = chars[start..i].iter().collect();
            spans.push(Span::styled(lit, Style::default().fg(Color::Yellow)));
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if is_mpi_symbol(&ident) {
                spans.push(Span::styled(
                    ident,
                    Style::default()
                        .fg(Color::LightCyan)
                        .add_modifier(Modifier::BOLD),
                ));
            } else if (is_fortran
                && FORTRAN_KEYWORDS
                    .iter()
                    .any(|kw| kw.eq_ignore_ascii_case(&ident)))
                || (!is_fortran && C_CUDA_KEYWORDS.contains(&ident.as_str()))
            {
                spans.push(Span::styled(
                    ident,
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ));
            } else {
                spans.push(Span::raw(ident));
            }
        } else if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '.' | '_'))
            {
                i += 1;
            }
            let num: String = chars[start..i].iter().collect();
            spans.push(Span::styled(num, Style::default().fg(Color::LightMagenta)));
        } else {
            let start = i;
            i += 1;
            while i < chars.len()
                && !chars[i].is_ascii_alphanumeric()
                && chars[i] != '_'
                && chars[i] != '"'
                && chars[i] != '\''
            {
                i += 1;
            }
            let punct: String = chars[start..i].iter().collect();
            spans.push(Span::raw(punct));
        }
    }

    if let Some(cmt) = comment_part {
        spans.push(Span::styled(
            cmt.to_string(),
            Style::default().fg(Color::DarkGray),
        ));
    }
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

fn split_line_comment(line: &str, is_fortran: bool) -> (&str, Option<&str>) {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && (in_single || in_double) {
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if is_fortran && b == b'!' {
                return (&line[..i], Some(&line[i..]));
            }
            if !is_fortran && b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return (&line[..i], Some(&line[i..]));
            }
        }
        i += 1;
    }
    (line, None)
}
