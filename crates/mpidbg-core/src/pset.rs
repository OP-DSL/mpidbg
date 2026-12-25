//! Process Set (`pset`) registry, compact range formatter, and algebraic parser.
//!
//! Grammar:
//!   expr       := term (('+' | '|' | '-') term)*
//!   term       := unary ('&' unary)*
//!   unary      := ('~' | '!') unary | primary
//!   primary    := '(' expr ')'
//!               | '[' range_list? ']'
//!               | '{' range_list? '}'
//!               | '$' IDENT
//!               | 'all'
//!               | 'comm' '(' QUOTED ')' ('[' range_list ']')?     communicator-relative ranks
//!               | 'cart' ('(' QUOTED ')')? '[' dim (',' dim)* ']' Cartesian grid slice
//!   dim        := '*' | UINT | UINT '..' UINT
//!               | range_list
//!   range_list := range_item (',' range_item)*
//!   range_item := UINT (('..' | '-') UINT (':' UINT)?)?

use mpidbg_protocol::{RankId, RankSet};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PsetError {
    #[error("Empty process set expression")]
    EmptyExpression,
    #[error("Unexpected token or character at byte {pos}: '{rest}'")]
    SyntaxError { pos: usize, rest: String },
    #[error("Unknown process set '${0}'")]
    UnknownSet(String),
    #[error("Invalid range {start}..{end}")]
    InvalidRange { start: u32, end: u32 },
    #[error("Stride step must be >= 1")]
    ZeroStride,
    #[error("{0}")]
    Topology(String),
    #[error("Rank {rank} exceeds job world size ({world_size})")]
    RankOutOfBounds { rank: u32, world_size: u32 },
}

/// Formats a `RankSet` into compact human-readable ranges, e.g. `[0-6, 8, 10-15]`.
/// Splits a trailing thread qualifier off a scope token: `[0-3].omp` -> (`[0-3]`, `omp`),
/// `$workers.t2`, `($a+$b).main`. Anything that is not `<pset>.<main|omp|tN>` is left untouched.
pub fn split_thread_qualifier(scope: &str) -> (&str, Option<mpidbg_protocol::ThreadSel>) {
    if let Some((head, tail)) = scope.rsplit_once('.') {
        if !head.is_empty() {
            if let Some(sel) = mpidbg_protocol::ThreadSel::parse(tail) {
                return (head, Some(sel));
            }
        }
    }
    (scope, None)
}

pub fn format_rank_ranges(set: &RankSet) -> String {
    if set.is_empty() {
        return "[]".to_string();
    }
    let mut parts = Vec::new();
    let mut iter = set.iter();
    let first = iter.next().unwrap();
    let mut start = first;
    let mut prev = first;
    for r in iter {
        if r == prev + 1 {
            prev = r;
        } else {
            if start == prev {
                parts.push(format!("{start}"));
            } else {
                parts.push(format!("{start}-{prev}"));
            }
            start = r;
            prev = r;
        }
    }
    if start == prev {
        parts.push(format!("{start}"));
    } else {
        parts.push(format!("{start}-{prev}"));
    }
    format!("[{}]", parts.join(", "))
}

/// Registry holding built-in dynamic sets (`$all`, `$stopped`, `$running`, `$faulting`)
/// and user-defined named sets (`defset $workers ...`), plus the currently focused set.
#[derive(Debug, Clone)]
pub struct PsetRegistry {
    world_size: u32,
    all: RankSet,
    stopped: RankSet,
    running: RankSet,
    faulting: RankSet,
    exited: RankSet,
    user_sets: BTreeMap<String, RankSet>,
    topology: Vec<crate::topology::CommTopo>,
    focused_name: String,
    focused_ranks: RankSet,
}

impl PsetRegistry {
    pub fn new(world_size: u32) -> Self {
        let all = if world_size == 0 {
            RankSet::empty()
        } else {
            RankSet::from_range(0, world_size - 1)
        };
        Self {
            world_size,
            stopped: RankSet::empty(),
            running: all.clone(),
            faulting: RankSet::empty(),
            exited: RankSet::empty(),
            user_sets: BTreeMap::new(),
            topology: Vec::new(),
            focused_name: "$all".to_string(),
            focused_ranks: all.clone(),
            all,
        }
    }

    /// Installs the communicators last reported by the ranks (`comm(..)` / `cart[..]` expressions).
    pub fn set_topology(&mut self, topo: Vec<crate::topology::CommTopo>) {
        self.topology = topo;
    }

    pub fn topology(&self) -> &[crate::topology::CommTopo] {
        &self.topology
    }

    /// Whether `expr` needs communicator data to evaluate.
    pub fn needs_topology(expr: &str) -> bool {
        expr.contains("comm(") || expr.contains("cart")
    }

    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    pub fn all(&self) -> &RankSet {
        &self.all
    }

    pub fn stopped(&self) -> &RankSet {
        &self.stopped
    }

    pub fn running(&self) -> &RankSet {
        &self.running
    }

    pub fn faulting(&self) -> &RankSet {
        &self.faulting
    }

    pub fn focused(&self) -> (&str, &RankSet) {
        (&self.focused_name, &self.focused_ranks)
    }

    pub fn set_stopped(&mut self, stopped: RankSet) {
        let alive = &self.all - &self.exited;
        self.stopped = &stopped & &alive;
        self.running = &alive - &self.stopped;
        self.refresh_dynamic_focus();
    }

    pub fn set_faulting(&mut self, faulting: RankSet) {
        self.faulting = &faulting & &self.all;
        self.refresh_dynamic_focus();
    }

    pub fn mark_stopped(&mut self, ranks: &RankSet) {
        let alive = &self.all - &self.exited;
        let eff = ranks & &alive;
        self.stopped.union_assign(&eff);
        self.running = &alive - &self.stopped;
        self.refresh_dynamic_focus();
    }

    pub fn mark_running(&mut self, ranks: &RankSet) {
        let alive = &self.all - &self.exited;
        let eff = ranks & &alive;
        self.stopped = &self.stopped - &eff;
        self.running.union_assign(&eff);
        self.refresh_dynamic_focus();
    }

    pub fn mark_faulting(&mut self, ranks: &RankSet) {
        let eff = ranks & &self.all;
        self.faulting.union_assign(&eff);
        self.refresh_dynamic_focus();
    }

    pub fn mark_exited(&mut self, ranks: &RankSet) {
        let eff = ranks & &self.all;
        self.exited.union_assign(&eff);
        self.stopped = &self.stopped - &eff;
        self.running = &self.running - &eff;
        self.refresh_dynamic_focus();
    }

    pub fn exited(&self) -> &RankSet {
        &self.exited
    }

    fn refresh_dynamic_focus(&mut self) {
        if self.focused_name == "$stopped" {
            self.focused_ranks = self.stopped.clone();
        } else if self.focused_name == "$running" {
            self.focused_ranks = self.running.clone();
        } else if self.focused_name == "$faulting" {
            self.focused_ranks = self.faulting.clone();
        }
    }

    pub fn define(&mut self, name: &str, ranks: RankSet) -> Result<(), PsetError> {
        let clean = name.strip_prefix('$').unwrap_or(name);
        if let Some(max_r) = ranks.iter().next_back() {
            if max_r >= self.world_size {
                return Err(PsetError::RankOutOfBounds {
                    rank: max_r,
                    world_size: self.world_size,
                });
            }
        }
        self.user_sets.insert(clean.to_string(), ranks.clone());
        if self.focused_name == format!("${clean}") {
            self.focused_ranks = ranks;
        }
        Ok(())
    }

    pub fn focus_expr(&mut self, expr: &str) -> Result<RankSet, PsetError> {
        let set = self.eval(expr)?;
        let trimmed = expr.trim();
        self.focused_name = if trimmed == "all" {
            "$all".to_string()
        } else {
            trimmed.to_string()
        };
        self.focused_ranks = set.clone();
        Ok(set)
    }

    pub fn get_named(&self, name: &str) -> Option<&RankSet> {
        let clean = name.strip_prefix('$').unwrap_or(name);
        match clean {
            "all" => Some(&self.all),
            "stopped" => Some(&self.stopped),
            "running" => Some(&self.running),
            "faulting" => Some(&self.faulting),
            other => self.user_sets.get(other),
        }
    }

    pub fn list_sets(&self) -> Vec<(String, &RankSet)> {
        let mut out = vec![
            ("$all".to_string(), &self.all),
            ("$stopped".to_string(), &self.stopped),
            ("$running".to_string(), &self.running),
            ("$faulting".to_string(), &self.faulting),
        ];
        for (k, v) in &self.user_sets {
            out.push((format!("${k}"), v));
        }
        out
    }

    /// Evaluates a `pset` expression against this registry.
    pub fn eval(&self, input: &str) -> Result<RankSet, PsetError> {
        if input.trim().is_empty() {
            return Err(PsetError::EmptyExpression);
        }
        let mut parser = Parser {
            src: input,
            pos: 0,
            reg: self,
        };
        let result = parser.parse_expr()?;
        parser.skip_ws();
        if parser.pos < parser.src.len() {
            return Err(PsetError::SyntaxError {
                pos: parser.pos,
                rest: parser.src[parser.pos..].to_string(),
            });
        }
        Ok(result)
    }
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    reg: &'a PsetRegistry,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn consume_prefix(&mut self, pat: &str) -> bool {
        if self.src[self.pos..].starts_with(pat) {
            self.pos += pat.len();
            true
        } else {
            false
        }
    }

    fn parse_expr(&mut self) -> Result<RankSet, PsetError> {
        let mut acc = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.consume_prefix("+") || self.consume_prefix("|") {
                let rhs = self.parse_term()?;
                acc = &acc | &rhs;
            } else if self.consume_prefix("-") {
                let rhs = self.parse_term()?;
                acc = &acc - &rhs;
            } else {
                break;
            }
        }
        Ok(acc)
    }

    fn parse_term(&mut self) -> Result<RankSet, PsetError> {
        let mut acc = self.parse_unary()?;
        loop {
            self.skip_ws();
            if self.consume_prefix("&") {
                let rhs = self.parse_unary()?;
                acc = &acc & &rhs;
            } else {
                break;
            }
        }
        Ok(acc)
    }

    fn parse_unary(&mut self) -> Result<RankSet, PsetError> {
        self.skip_ws();
        if self.consume_prefix("~") || self.consume_prefix("!") {
            let inner = self.parse_unary()?;
            return Ok(self.reg.all() - &inner);
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<RankSet, PsetError> {
        self.skip_ws();
        match self.peek_char() {
            Some('(') => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                self.skip_ws();
                if !self.consume_prefix(")") {
                    return Err(PsetError::SyntaxError {
                        pos: self.pos,
                        rest: self.src[self.pos..].to_string(),
                    });
                }
                Ok(inner)
            }
            Some('[') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_prefix("]") {
                    return Ok(RankSet::empty());
                }
                let set = self.parse_range_list(true)?;
                self.skip_ws();
                if !self.consume_prefix("]") {
                    return Err(PsetError::SyntaxError {
                        pos: self.pos,
                        rest: self.src[self.pos..].to_string(),
                    });
                }
                Ok(set)
            }
            Some('{') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_prefix("}") {
                    return Ok(RankSet::empty());
                }
                let set = self.parse_range_list(true)?;
                self.skip_ws();
                if !self.consume_prefix("}") {
                    return Err(PsetError::SyntaxError {
                        pos: self.pos,
                        rest: self.src[self.pos..].to_string(),
                    });
                }
                Ok(set)
            }
            Some('$') => {
                self.pos += 1;
                let ident = self.parse_ident()?;
                self.reg
                    .get_named(&ident)
                    .cloned()
                    .ok_or(PsetError::UnknownSet(ident))
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let start_pos = self.pos;
                let ident = self.parse_ident()?;
                if ident == "all" {
                    Ok(self.reg.all().clone())
                } else if ident == "comm" {
                    self.parse_comm()
                } else if ident == "cart" {
                    self.parse_cart()
                } else {
                    Err(PsetError::SyntaxError {
                        pos: start_pos,
                        rest: self.src[start_pos..].to_string(),
                    })
                }
            }
            Some(c) if c.is_ascii_digit() => {
                // Outside brackets, allow `..` ranges and comma lists (`0..7, 10`),
                // while keeping `-` outside brackets for set subtraction (`$all - 3`).
                self.parse_range_list(false)
            }
            _ => Err(PsetError::SyntaxError {
                pos: self.pos,
                rest: self.src[self.pos..].to_string(),
            }),
        }
    }

    /// `'name'` or `"name"`.
    fn parse_quoted(&mut self) -> Result<String, PsetError> {
        self.skip_ws();
        let q = match self.peek_char() {
            Some(c @ ('\'' | '"')) => c,
            _ => {
                return Err(PsetError::SyntaxError {
                    pos: self.pos,
                    rest: self.src[self.pos..].to_string(),
                })
            }
        };
        self.pos += 1;
        let start = self.pos;
        match self.src[start..].find(q) {
            Some(n) => {
                self.pos = start + n + 1;
                Ok(self.src[start..start + n].to_string())
            }
            None => Err(PsetError::SyntaxError {
                pos: start - 1,
                rest: self.src[start - 1..].to_string(),
            }),
        }
    }

    fn expect(&mut self, tok: &str) -> Result<(), PsetError> {
        self.skip_ws();
        if self.consume_prefix(tok) {
            Ok(())
        } else {
            Err(PsetError::SyntaxError {
                pos: self.pos,
                rest: self.src[self.pos..].to_string(),
            })
        }
    }

    fn comms_named(
        reg: &'a PsetRegistry,
        name: &str,
    ) -> Result<Vec<&'a crate::topology::CommTopo>, PsetError> {
        let v: Vec<_> = reg.topology.iter().filter(|t| t.name == name).collect();
        if v.is_empty() {
            let known: Vec<_> = reg.topology.iter().map(|t| t.name.as_str()).collect();
            return Err(PsetError::Topology(format!(
                "no communicator named '{name}' (known: {}); run with `run --msgq` and name communicators with MPI_Comm_set_name",
                if known.is_empty() { "none".to_string() } else { known.join(", ") }
            )));
        }
        Ok(v)
    }

    /// `comm('name')` (every member) or `comm('name')[0..3]` (members by communicator rank).
    /// Communicators sharing a name (e.g. one per `MPI_Comm_split` color) are combined.
    fn parse_comm(&mut self) -> Result<RankSet, PsetError> {
        self.expect("(")?;
        let name = self.parse_quoted()?;
        self.expect(")")?;
        let comms = Self::comms_named(self.reg, &name)?;
        self.skip_ws();
        if !self.src[self.pos..].starts_with('[') {
            let mut out = RankSet::empty();
            for c in &comms {
                out = &out | &c.select_ranks(&(0..c.size).collect::<Vec<_>>());
            }
            return Ok(out);
        }
        self.pos += 1;
        let sels = self.parse_dim_list()?;
        self.expect("]")?;
        let [sel] = sels.as_slice() else {
            return Err(PsetError::Topology(
                "comm('..')[..] takes one rank list; use cart[..] for grids".into(),
            ));
        };
        let mut out = RankSet::empty();
        for c in &comms {
            let (lo, hi) = match *sel {
                crate::topology::DimSel::Any => (0, c.size - 1),
                crate::topology::DimSel::Range(a, b) => (a, b),
            };
            if lo >= c.size {
                return Err(PsetError::Topology(format!(
                    "rank {lo} is outside communicator '{name}' (size {})",
                    c.size
                )));
            }
            let locals: Vec<i64> = (lo..=hi.min(c.size - 1)).collect();
            out = &out | &c.select_ranks(&locals);
        }
        Ok(out)
    }

    /// `cart[*, 0]` or `cart('grid')[1, 0..2]`: members whose grid coordinates match.
    fn parse_cart(&mut self) -> Result<RankSet, PsetError> {
        self.skip_ws();
        let mut name = None;
        if self.src[self.pos..].starts_with('(') {
            self.pos += 1;
            name = Some(self.parse_quoted()?);
            self.expect(")")?;
        }
        self.expect("[")?;
        let sels = self.parse_dim_list()?;
        self.expect("]")?;
        let carts: Vec<&'a crate::topology::CommTopo> = match &name {
            Some(n) => Self::comms_named(self.reg, n)?
                .into_iter()
                .filter(|t| t.cart.is_some())
                .collect(),
            None => self
                .reg
                .topology
                .iter()
                .filter(|t| t.cart.is_some())
                .collect(),
        };
        // Without a name the grid must be unambiguous (several same-shape grids with equal names,
        // e.g. one per color, are combined).
        let first = carts.first().ok_or_else(|| {
            PsetError::Topology(
                "no Cartesian communicator (MPI_Cart_create) reported; run with `run --msgq`"
                    .into(),
            )
        })?;
        if name.is_none() && carts.iter().any(|t| t.name != first.name) {
            let mut names: Vec<_> = carts.iter().map(|t| t.name.clone()).collect();
            names.sort();
            names.dedup();
            return Err(PsetError::Topology(format!(
                "several Cartesian communicators ({}); use cart('name')[..]",
                names.join(", ")
            )));
        }
        let mut out = RankSet::empty();
        for t in carts {
            let nd = t.cart.as_ref().map_or(0, |c| c.dims.len());
            let r = t.select_grid(&sels).ok_or_else(|| {
                PsetError::Topology(format!(
                    "'{}' is {nd}-dimensional but {} selectors were given",
                    t.name,
                    sels.len()
                ))
            })?;
            out = &out | &r;
        }
        Ok(out)
    }

    fn parse_dim_list(&mut self) -> Result<Vec<crate::topology::DimSel>, PsetError> {
        use crate::topology::DimSel;
        let mut v = Vec::new();
        loop {
            self.skip_ws();
            if self.consume_prefix("*") {
                v.push(DimSel::Any);
            } else {
                let a = i64::from(self.parse_u32()?);
                self.skip_ws();
                let b = if self.consume_prefix("..") {
                    i64::from(self.parse_u32()?)
                } else {
                    a
                };
                if b < a {
                    return Err(PsetError::InvalidRange {
                        start: a as u32,
                        end: b as u32,
                    });
                }
                v.push(DimSel::Range(a, b));
            }
            self.skip_ws();
            if !self.consume_prefix(",") {
                break;
            }
        }
        Ok(v)
    }

    fn parse_ident(&mut self) -> Result<String, PsetError> {
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(PsetError::SyntaxError {
                pos: start,
                rest: self.src[start..].to_string(),
            });
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_u32(&mut self) -> Result<u32, PsetError> {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(PsetError::SyntaxError {
                pos: start,
                rest: self.src[start..].to_string(),
            });
        }
        self.src[start..self.pos]
            .parse::<u32>()
            .map_err(|_| PsetError::SyntaxError {
                pos: start,
                rest: self.src[start..].to_string(),
            })
    }

    fn check_bound(&self, rank: RankId) -> Result<(), PsetError> {
        if self.reg.world_size > 0 && rank >= self.reg.world_size {
            return Err(PsetError::RankOutOfBounds {
                rank,
                world_size: self.reg.world_size,
            });
        }
        Ok(())
    }

    fn parse_range_list(&mut self, allow_hyphen_range: bool) -> Result<RankSet, PsetError> {
        let mut out = RankSet::empty();
        loop {
            let item = self.parse_range_item(allow_hyphen_range)?;
            out = &out | &item;
            self.skip_ws();
            if self.consume_prefix(",") {
                continue;
            }
            break;
        }
        Ok(out)
    }

    fn parse_range_item(&mut self, allow_hyphen_range: bool) -> Result<RankSet, PsetError> {
        let start = self.parse_u32()?;
        self.check_bound(start)?;
        self.skip_ws();

        let is_range = if self.consume_prefix("..") {
            true
        } else {
            allow_hyphen_range && self.consume_prefix("-")
        };

        if !is_range {
            return Ok(RankSet::singleton(start));
        }

        let end = self.parse_u32()?;
        if end < start {
            return Err(PsetError::InvalidRange { start, end });
        }
        self.check_bound(end)?;

        self.skip_ws();
        let step = if self.consume_prefix(":") {
            let s = self.parse_u32()?;
            if s == 0 {
                return Err(PsetError::ZeroStride);
            }
            s
        } else {
            1
        };

        Ok(RankSet::from_strided_range(start, end, step))
    }
}

#[cfg(test)]
mod thread_qualifier_tests {
    use super::*;
    use mpidbg_protocol::ThreadSel;

    #[test]
    fn splits_known_qualifiers_only() {
        assert_eq!(
            split_thread_qualifier("[0-3].omp"),
            ("[0-3]", Some(ThreadSel::OpenMp))
        );
        assert_eq!(
            split_thread_qualifier("[2].t3"),
            ("[2]", Some(ThreadSel::Gdb(3)))
        );
        assert_eq!(
            split_thread_qualifier("$workers.main"),
            ("$workers", Some(ThreadSel::Main))
        );
        assert_eq!(
            split_thread_qualifier("($a+$b).omp"),
            ("($a+$b)", Some(ThreadSel::OpenMp))
        );
        assert_eq!(split_thread_qualifier("[0-3]"), ("[0-3]", None));
        assert_eq!(split_thread_qualifier("$x.tx"), ("$x.tx", None));
        assert_eq!(split_thread_qualifier(".omp"), (".omp", None));
        assert_eq!(ThreadSel::Gdb(7).to_string(), "t7");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_formatted_ranges_and_empty() {
        let reg = PsetRegistry::new(64);
        let empty = RankSet::empty();
        assert_eq!(reg.eval(&format_rank_ranges(&empty)).unwrap(), empty);

        let mut complex = RankSet::from_range(0, 6);
        complex.insert(8);
        complex.insert_range_helper(10, 15);
        complex.insert(63);

        let text = format_rank_ranges(&complex);
        assert_eq!(text, "[0-6, 8, 10-15, 63]");
        let parsed = reg.eval(&text).unwrap();
        assert_eq!(parsed, complex);
    }

    trait InsertRangeExt {
        fn insert_range_helper(&mut self, a: u32, b: u32);
    }
    impl InsertRangeExt for RankSet {
        fn insert_range_helper(&mut self, a: u32, b: u32) {
            self.0.insert_range(a..=b);
        }
    }

    #[test]
    fn evaluates_named_sets_strides_and_algebra() {
        let mut reg = PsetRegistry::new(16);
        reg.set_stopped(RankSet::from_range(0, 13));
        reg.set_faulting(RankSet::singleton(7));
        reg.define("$outliers", reg.eval("{7, 12}").unwrap())
            .unwrap();

        // ($stopped - $outliers) & 0..15:2  => even ranks in 0..13 excluding 12 => {0,2,4,6,8,10}
        let res = reg.eval("($stopped - $outliers) & 0..15:2").unwrap();
        assert_eq!(format_rank_ranges(&res), "[0, 2, 4, 6, 8, 10]");

        // Complement ~
        let running = reg.eval("~$stopped").unwrap();
        assert_eq!(&running, reg.running());
        assert_eq!(format_rank_ranges(&running), "[14-15]");

        // Bare subtraction outside brackets works cleanly (`all - 7` vs `[0-7]`)
        let all_but_7 = reg.eval("all - 7").unwrap();
        assert_eq!(format_rank_ranges(&all_but_7), "[0-6, 8-15]");
    }

    #[test]
    fn rejects_out_of_bounds_and_bad_syntax() {
        let reg = PsetRegistry::new(8);
        assert_eq!(
            reg.eval("0..8"),
            Err(PsetError::RankOutOfBounds {
                rank: 8,
                world_size: 8
            })
        );
        assert_eq!(
            reg.eval("$nonexistent"),
            Err(PsetError::UnknownSet("nonexistent".into()))
        );
        assert_eq!(
            reg.eval("5..2"),
            Err(PsetError::InvalidRange { start: 5, end: 2 })
        );
    }
}

#[cfg(test)]
mod topology_tests {
    use super::*;
    use crate::topology::{CartGrid, CommTopo};

    fn reg() -> PsetRegistry {
        let mut r = PsetRegistry::new(6);
        // "ocean" = world ranks 4,2,0 (reordered); "grid" = 2x3 row-major over world 0..5
        r.set_topology(vec![
            CommTopo {
                id: 1,
                name: "ocean".into(),
                size: 3,
                members: vec![Some(4), Some(2), Some(0)],
                cart: None,
            },
            CommTopo {
                id: 2,
                name: "grid".into(),
                size: 6,
                members: (0..6).map(Some).collect(),
                cart: Some(CartGrid {
                    dims: vec![2, 3],
                    periods: vec![false, false],
                    coords: (0..6).map(|i| Some(vec![i / 3, i % 3])).collect(),
                }),
            },
        ]);
        r
    }

    #[test]
    fn comm_and_cart_expressions() {
        let r = reg();
        assert_eq!(
            r.eval("comm('ocean')").unwrap(),
            RankSet::from_iter([0u32, 2, 4])
        );
        assert_eq!(
            r.eval("comm('ocean')[0..1]").unwrap(),
            RankSet::from_iter([4u32, 2])
        );
        assert_eq!(r.eval("comm(\"ocean\")[2]").unwrap(), RankSet::singleton(0));
        assert_eq!(r.eval("cart[*, 0]").unwrap(), RankSet::from_iter([0u32, 3]));
        assert_eq!(
            r.eval("cart('grid')[1, 1..2]").unwrap(),
            RankSet::from_iter([4u32, 5])
        );
        assert_eq!(
            r.eval("cart[0, *] - comm('ocean')[2]").unwrap(),
            RankSet::from_iter([1u32, 2])
        );
        assert!(matches!(r.eval("cart[*]"), Err(PsetError::Topology(_))));
        assert!(matches!(
            r.eval("comm('nope')"),
            Err(PsetError::Topology(_))
        ));
        assert!(matches!(
            r.eval("comm('ocean')[3]"),
            Err(PsetError::Topology(_))
        ));
    }
}
