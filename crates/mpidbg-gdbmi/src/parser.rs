//! Complete `GDB/MI2` line lexer and recursive-descent parser.
//!
//! Handles all quirks of GNU GDB `8.2`..`15.x`, NVIDIA `cuda-gdb`, and AMD `rocgdb`,
//! including MI2's dual list syntax (`[val, val]` vs `[key=val, key=val]`), C octal/hex
//! string escapes, `(gdb)`/`(cuda-gdb)` prompts, and unframed inferior stdout lines.

use std::collections::BTreeMap;
use thiserror::Error;

pub type MiDict = BTreeMap<String, MiValue>;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MiParseError {
    #[error("Unexpected end of MI line")]
    UnexpectedEof,
    #[error("Expected '{expected}' at byte {pos}, found '{found}'")]
    ExpectedChar {
        expected: char,
        pos: usize,
        found: String,
    },
    #[error("Invalid MI syntax at byte {pos}: {detail}")]
    InvalidSyntax { pos: usize, detail: String },
}

/// Structured value inside a `GDB/MI2` tuple or list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiValue {
    String(String),
    Tuple(MiDict),
    List(Vec<MiValue>),
    /// MI2 list of `key=value` pairs, e.g. `stack=[frame={level="0",...},frame={level="1",...}]`.
    KeyedList(Vec<(String, MiValue)>),
}

impl MiValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MiValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&MiDict> {
        match self {
            MiValue::Tuple(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[MiValue]> {
        match self {
            MiValue::List(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_keyed_list(&self) -> Option<&[(String, MiValue)]> {
        match self {
            MiValue::KeyedList(v) => Some(v),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.as_dict()?.get(key)?.as_str()
    }

    pub fn get_u64_auto(&self, key: &str) -> Option<u64> {
        let s = self.get_str(key)?.trim();
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else {
            s.parse::<u64>().ok()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResultClass {
    Done,
    Running,
    Connected,
    Error,
    Exit,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsyncKind {
    /// `*stopped`, `*running`
    Exec,
    /// `+download`
    Status,
    /// `=thread-created`, `=library-loaded`, `=breakpoint-modified`
    Notify,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamKind {
    /// `~"..."` GDB console text
    Console,
    /// `@"..."` Target output via MI
    Target,
    /// `&"..."` GDB internal log/echo
    Log,
}

/// Parsed single line from a `GDB/MI2` stdout pipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiRecord {
    Prompt,
    Result {
        token: Option<u64>,
        class: ResultClass,
        results: MiDict,
    },
    Async {
        token: Option<u64>,
        kind: AsyncKind,
        class: String,
        results: MiDict,
    },
    Stream {
        kind: StreamKind,
        text: String,
    },
    /// Unprefixed line emitted directly by the debuggee sharing stdout.
    InferiorRaw(String),
}

pub fn parse_mi_line(raw_line: &str) -> Result<MiRecord, MiParseError> {
    let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
    let trimmed = line.trim();
    if is_gdb_prompt(trimmed) {
        return Ok(MiRecord::Prompt);
    }

    let bytes = line.as_bytes();
    if bytes.is_empty() {
        return Ok(MiRecord::InferiorRaw(String::new()));
    }

    // Stream records have no leading numeric token
    match bytes[0] {
        b'~' | b'@' | b'&' => {
            let kind = match bytes[0] {
                b'~' => StreamKind::Console,
                b'@' => StreamKind::Target,
                _ => StreamKind::Log,
            };
            let mut p = Cursor { src: line, pos: 1 };
            p.skip_ws();
            if p.peek() == Some('"') {
                let text = p.parse_c_string()?;
                return Ok(MiRecord::Stream { kind, text });
            }
            return Ok(MiRecord::InferiorRaw(line.to_string()));
        }
        _ => {}
    }

    // Optional leading integer token
    let mut p = Cursor { src: line, pos: 0 };
    let token = p.try_parse_token();

    match p.peek() {
        Some('^') => {
            p.pos += 1;
            let class_str = p.parse_ident()?;
            let class = match class_str.as_str() {
                "done" => ResultClass::Done,
                "running" => ResultClass::Running,
                "connected" => ResultClass::Connected,
                "error" => ResultClass::Error,
                "exit" => ResultClass::Exit,
                other => ResultClass::Other(other.to_string()),
            };
            let results = p.parse_trailing_results()?;
            Ok(MiRecord::Result {
                token,
                class,
                results,
            })
        }
        Some('*') | Some('+') | Some('=') => {
            let kind = match p.peek().unwrap() {
                '*' => AsyncKind::Exec,
                '+' => AsyncKind::Status,
                _ => AsyncKind::Notify,
            };
            p.pos += 1;
            let class = p.parse_ident()?;
            let results = p.parse_trailing_results()?;
            Ok(MiRecord::Async {
                token,
                kind,
                class,
                results,
            })
        }
        _ => Ok(MiRecord::InferiorRaw(line.to_string())),
    }
}

fn is_gdb_prompt(s: &str) -> bool {
    // Matches `(gdb)`, `(cuda-gdb)`, `(rocgdb)`, `(gdb-oneapi)`
    (s.starts_with('(') && s.ends_with("gdb)") && s.len() <= 16) || s == "(gdb-oneapi)"
}

struct Cursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c == ' ' || c == '\t' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), MiParseError> {
        match self.peek() {
            Some(c) if c == expected => {
                self.pos += c.len_utf8();
                Ok(())
            }
            Some(c) => Err(MiParseError::ExpectedChar {
                expected,
                pos: self.pos,
                found: c.to_string(),
            }),
            None => Err(MiParseError::UnexpectedEof),
        }
    }

    fn try_parse_token(&mut self) -> Option<u64> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return None;
        }
        // Only treat digits as an MI token if immediately followed by a record sigil
        if matches!(self.peek(), Some('^' | '*' | '+' | '=')) {
            self.src[start..self.pos].parse::<u64>().ok()
        } else {
            self.pos = start;
            None
        }
    }

    fn parse_ident(&mut self) -> Result<String, MiParseError> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(MiParseError::InvalidSyntax {
                pos: start,
                detail: "expected identifier".into(),
            });
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_trailing_results(&mut self) -> Result<MiDict, MiParseError> {
        let mut dict = MiDict::new();
        // GDB < 13 in MI2 (incl. `cuda-gdb` 12.x) emits multi-location breakpoints as the invalid
        // `bkpt={...},{number="1.1",...},{...}`; collect the bare tuples as `locations`
        // (the MI3 spelling) instead of rejecting the whole record.
        let mut bare: Vec<MiValue> = Vec::new();
        while self.peek() == Some(',') {
            self.pos += 1;
            self.skip_ws();
            if self.pos >= self.src.len() {
                break;
            }
            if self.peek() == Some('{') {
                bare.push(self.parse_value()?);
                continue;
            }
            let (k, v) = self.parse_key_val()?;
            dict.insert(k, v);
        }
        if !bare.is_empty() && !dict.contains_key("locations") {
            dict.insert("locations".to_string(), MiValue::List(bare));
        }
        Ok(dict)
    }

    fn parse_key_val(&mut self) -> Result<(String, MiValue), MiParseError> {
        self.skip_ws();
        let key = self.parse_ident()?;
        self.skip_ws();
        self.expect_char('=')?;
        self.skip_ws();
        let val = self.parse_value()?;
        Ok((key, val))
    }

    fn parse_value(&mut self) -> Result<MiValue, MiParseError> {
        self.skip_ws();
        match self.peek() {
            Some('"') => Ok(MiValue::String(self.parse_c_string()?)),
            Some('{') => {
                // GDB quirk: some tuples hold bare values, e.g. a breakpoint's command list
                // `script={"silent","continue"}`. Parse those as a value list.
                let next = self.src[self.pos + 1..].trim_start().chars().next();
                if matches!(next, Some('"' | '{' | '[')) {
                    self.expect_char('{')?;
                    let mut items = Vec::new();
                    loop {
                        self.skip_ws();
                        items.push(self.parse_value()?);
                        self.skip_ws();
                        if self.peek() == Some(',') {
                            self.pos += 1;
                            continue;
                        }
                        break;
                    }
                    self.expect_char('}')?;
                    Ok(MiValue::List(items))
                } else {
                    Ok(MiValue::Tuple(self.parse_tuple()?))
                }
            }
            Some('[') => self.parse_list(),
            Some(_) => Err(MiParseError::InvalidSyntax {
                pos: self.pos,
                detail: format!("unexpected value start '{}'", &self.src[self.pos..]),
            }),
            None => Err(MiParseError::UnexpectedEof),
        }
    }

    fn parse_tuple(&mut self) -> Result<MiDict, MiParseError> {
        self.expect_char('{')?;
        let mut dict = MiDict::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(dict);
        }
        loop {
            let (k, v) = self.parse_key_val()?;
            dict.insert(k, v);
            self.skip_ws();
            if self.peek() == Some(',') {
                self.pos += 1;
                continue;
            }
            break;
        }
        self.skip_ws();
        self.expect_char('}')?;
        Ok(dict)
    }

    fn parse_list(&mut self) -> Result<MiValue, MiParseError> {
        self.expect_char('[')?;
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(MiValue::List(Vec::new()));
        }

        // Distinguish `[val, ...]` (starts with `"`, `{`, `[`) from `[key=val, ...]` (starts with ident)
        let starts_with_val = matches!(self.peek(), Some('"' | '{' | '['));
        if starts_with_val {
            let mut items = Vec::new();
            loop {
                items.push(self.parse_value()?);
                self.skip_ws();
                if self.peek() == Some(',') {
                    self.pos += 1;
                    continue;
                }
                break;
            }
            self.skip_ws();
            self.expect_char(']')?;
            Ok(MiValue::List(items))
        } else {
            let mut pairs = Vec::new();
            loop {
                pairs.push(self.parse_key_val()?);
                self.skip_ws();
                if self.peek() == Some(',') {
                    self.pos += 1;
                    continue;
                }
                break;
            }
            self.skip_ws();
            self.expect_char(']')?;
            Ok(MiValue::KeyedList(pairs))
        }
    }

    fn parse_c_string(&mut self) -> Result<String, MiParseError> {
        self.expect_char('"')?;
        let mut bytes_out: Vec<u8> = Vec::new();
        let raw = self.src.as_bytes();
        while self.pos < raw.len() {
            let b = raw[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(String::from_utf8_lossy(&bytes_out).into_owned());
            }
            if b == b'\\' {
                if self.pos >= raw.len() {
                    return Err(MiParseError::UnexpectedEof);
                }
                let esc = raw[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => bytes_out.push(b'"'),
                    b'\\' => bytes_out.push(b'\\'),
                    b'n' => bytes_out.push(b'\n'),
                    b'r' => bytes_out.push(b'\r'),
                    b't' => bytes_out.push(b'\t'),
                    b'a' => bytes_out.push(0x07),
                    b'b' => bytes_out.push(0x08),
                    b'f' => bytes_out.push(0x0c),
                    b'v' => bytes_out.push(0x0b),
                    b'0'..=b'7' => {
                        let mut val = (esc - b'0') as u32;
                        for _ in 0..2 {
                            if self.pos < raw.len() && (b'0'..=b'7').contains(&raw[self.pos]) {
                                val = val * 8 + (raw[self.pos] - b'0') as u32;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        bytes_out.push((val & 0xff) as u8);
                    }
                    b'x' => {
                        let mut val = 0u32;
                        let mut digits = 0;
                        while digits < 2 && self.pos < raw.len() {
                            let c = raw[self.pos] as char;
                            if let Some(d) = c.to_digit(16) {
                                val = val * 16 + d;
                                self.pos += 1;
                                digits += 1;
                            } else {
                                break;
                            }
                        }
                        if digits > 0 {
                            bytes_out.push((val & 0xff) as u8);
                        } else {
                            bytes_out.push(b'x');
                        }
                    }
                    other => bytes_out.push(other),
                }
            } else {
                bytes_out.push(b);
            }
        }
        Err(MiParseError::UnexpectedEof)
    }
}

/// Escapes an arbitrary string for inclusion inside a quoted `GDB/MI2` argument `"..."`.
pub fn escape_mi_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn accepts_mi2_multi_location_breakpoints_from_cuda_gdb_12() {
        let line = r#"6^done,bkpt={number="1",type="breakpoint",disp="keep",enabled="y",addr="<MULTIPLE>",times="0",original-location="vecadd_cuda_mpi.cu:9"},{number="1.1",enabled="y",addr="0x0000000000403c0e",func="saxpy_mpi_kernel",file="vecadd_cuda_mpi.cu",line="9"},{number="1.2",enabled="n",addr="0x1",line="9"}"#;
        let MiRecord::Result { token, results, .. } = parse_mi_line(line).expect("parse") else {
            panic!("expected result record");
        };
        assert_eq!(token, Some(6));
        assert_eq!(results.get("bkpt").unwrap().get_str("number"), Some("1"));
        match results.get("locations") {
            Some(MiValue::List(v)) => {
                assert_eq!(v.len(), 2);
                assert_eq!(v[0].get_str("func"), Some("saxpy_mpi_kernel"));
            }
            other => panic!("locations: {other:?}"),
        }
    }

    #[test]
    fn parses_breakpoint_script_tuple_of_bare_values() {
        let line = r#"=breakpoint-modified,bkpt={number="1",type="breakpoint",times="3",script={"silent","echo @@MPIDBG_TRACE 1:","output i","continue"},original-location="a.c:5"}"#;
        let rec = parse_mi_line(line).expect("parse");
        let MiRecord::Async { results, .. } = rec else {
            panic!("expected async record");
        };
        let bkpt = results.get("bkpt").unwrap();
        assert_eq!(bkpt.get_str("times"), Some("3"));
        assert_eq!(bkpt.get_str("original-location"), Some("a.c:5"));
        let MiValue::Tuple(fields) = bkpt else {
            panic!("bkpt not a tuple");
        };
        match fields.get("script") {
            Some(MiValue::List(items)) => assert_eq!(items.len(), 4),
            other => panic!("script not a list: {other:?}"),
        }
    }

    use super::*;

    #[test]
    fn parses_prompts_across_cpu_cuda_and_rocm_gdb() {
        assert_eq!(parse_mi_line("(gdb) ").unwrap(), MiRecord::Prompt);
        assert_eq!(parse_mi_line("(cuda-gdb)").unwrap(), MiRecord::Prompt);
        assert_eq!(parse_mi_line("(rocgdb) \r").unwrap(), MiRecord::Prompt);
        assert_eq!(parse_mi_line("(gdb-oneapi)").unwrap(), MiRecord::Prompt);
    }

    #[test]
    fn parses_keyed_stack_list_and_stopped_record() {
        let line = r#"42^done,stack=[frame={level="0",addr="0x0000000000400848",func="solver_mod::halo_step",file="halo_fortran.f90",fullname="/home/user/halo_fortran.f90",line="18"},frame={level="1",addr="0x0000000000400a10",func="MAIN__",file="halo_fortran.f90",line="57"}]"#;
        let rec = parse_mi_line(line).unwrap();
        match rec {
            MiRecord::Result {
                token: Some(42),
                class: ResultClass::Done,
                results,
            } => {
                let stack = results.get("stack").unwrap().as_keyed_list().unwrap();
                assert_eq!(stack.len(), 2);
                assert_eq!(stack[0].0, "frame");
                assert_eq!(stack[0].1.get_str("func"), Some("solver_mod::halo_step"));
                assert_eq!(stack[0].1.get_u64_auto("line"), Some(18));
            }
            other => panic!("unexpected record: {other:?}"),
        }
    }

    #[test]
    fn parses_cuda_and_rocm_async_stop_records() {
        let cuda_stop = r#"*stopped,reason="breakpoint-hit",disp="keep",bkptno="2",cuda-focus={blockIdx={x="1",y="0",z="0"},threadIdx={x="31",y="0",z="0"},dev="0",sm="4",warp="0",lane="31"},frame={addr="0x00007fffd8102300",func="saxpy_mpi_kernel",args=[],file="vecadd_cuda_mpi.cu",line="9"},thread-id="1",stopped-threads="all""#;
        let rec = parse_mi_line(cuda_stop).unwrap();
        if let MiRecord::Async {
            kind: AsyncKind::Exec,
            class,
            results,
            ..
        } = rec
        {
            assert_eq!(class, "stopped");
            let focus = results.get("cuda-focus").unwrap();
            assert_eq!(focus.get_str("warp"), Some("0"));
            assert_eq!(focus.get_str("lane"), Some("31"));
        } else {
            panic!("expected async stop");
        }

        let rocm_thread =
            r#"=thread-created,id="4",group-id="i1",target-id="AMDGPU Wave 1:2:1:1 (0,0,0)/0""#;
        let rec2 = parse_mi_line(rocm_thread).unwrap();
        if let MiRecord::Async {
            kind: AsyncKind::Notify,
            class,
            results,
            ..
        } = rec2
        {
            assert_eq!(class, "thread-created");
            assert_eq!(
                results.get("target-id").and_then(|v| v.as_str()),
                Some("AMDGPU Wave 1:2:1:1 (0,0,0)/0")
            );
        } else {
            panic!("expected notify");
        }
    }

    #[test]
    fn handles_escaped_strings_and_raw_inferior_stdout() {
        let err = r#"7^error,msg="No symbol \"missing_var\" in current context.\n""#;
        if let MiRecord::Result {
            token: Some(7),
            class: ResultClass::Error,
            results,
        } = parse_mi_line(err).unwrap()
        {
            assert_eq!(
                results.get("msg").and_then(|v| v.as_str()),
                Some("No symbol \"missing_var\" in current context.\n")
            );
        } else {
            panic!("expected error record");
        }

        assert_eq!(
            parse_mi_line("ring_c OK: size=8 trips=5").unwrap(),
            MiRecord::InferiorRaw("ring_c OK: size=8 trips=5".into())
        );
    }
}
