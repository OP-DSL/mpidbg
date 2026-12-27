//! Distributed array slicer (`WI-019`): stitch per-rank local blocks (with halo cells) of a
//! block-decomposed array into one global array, filter it, render a heatmap and export `.npy`/CSV.
//!
//! Conventions: `local=n0xn1[xn2]` is the *allocated* shape of each rank's block in **index order**
//! (first index first), halo included. `order=c` means the last index varies fastest in memory (C
//! row-major), `order=f` the first (Fortran). Array dimension `d` is distributed over grid dimension
//! `map[d]` (default `d`). The global array keeps index order, so `g[i0][i1]` is shown with `i0` as rows.

use std::fmt::Write as _;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elem {
    F64,
    F32,
    I32,
    I64,
}

impl Elem {
    pub fn size(self) -> usize {
        match self {
            Elem::F64 | Elem::I64 => 8,
            Elem::F32 | Elem::I32 => 4,
        }
    }
    fn descr(self) -> &'static str {
        match self {
            Elem::F64 => "<f8",
            Elem::F32 => "<f4",
            Elem::I32 => "<i4",
            Elem::I64 => "<i8",
        }
    }
    pub fn decode(self, bytes: &[u8]) -> Vec<f64> {
        let n = self.size();
        bytes
            .chunks_exact(n)
            .map(|c| match self {
                Elem::F64 => f64::from_le_bytes(c.try_into().unwrap()),
                Elem::F32 => f64::from(f32::from_le_bytes(c.try_into().unwrap())),
                Elem::I32 => f64::from(i32::from_le_bytes(c.try_into().unwrap())),
                Elem::I64 => i64::from_le_bytes(c.try_into().unwrap()) as f64,
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GridSpec {
    /// Coordinates from a named `MPI_Cart_create` communicator.
    Cart(String),
    /// Row-major rank -> coordinates over an explicit grid, e.g. `4x4`.
    Dims(Vec<usize>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterOp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
}

/// `where=$val > 1e5` or `where=nan` / `where=inf`.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Cmp(FilterOp, f64),
    Nan,
    Inf,
}

impl Filter {
    pub fn parse(s: &str) -> Result<Filter, String> {
        let t = s.trim();
        match t {
            "nan" | "isnan" => return Ok(Filter::Nan),
            "inf" | "isinf" => return Ok(Filter::Inf),
            _ => {}
        }
        let t = t.strip_prefix("$val").map(str::trim).ok_or_else(|| {
            format!("filter `{s}`: expected `$val <op> <number>`, `nan` or `inf`")
        })?;
        for (tok, op) in [
            (">=", FilterOp::Ge),
            ("<=", FilterOp::Le),
            ("==", FilterOp::Eq),
            ("!=", FilterOp::Ne),
            (">", FilterOp::Gt),
            ("<", FilterOp::Lt),
        ] {
            if let Some(rhs) = t.strip_prefix(tok) {
                let v: f64 = rhs
                    .trim()
                    .parse()
                    .map_err(|_| format!("filter `{s}`: bad number `{}`", rhs.trim()))?;
                return Ok(Filter::Cmp(op, v));
            }
        }
        Err(format!("filter `{s}`: unknown operator"))
    }

    pub fn matches(&self, v: f64) -> bool {
        match *self {
            Filter::Nan => v.is_nan(),
            Filter::Inf => v.is_infinite(),
            Filter::Cmp(op, r) => match op {
                FilterOp::Gt => v > r,
                FilterOp::Ge => v >= r,
                FilterOp::Lt => v < r,
                FilterOp::Le => v <= r,
                FilterOp::Eq => v == r,
                FilterOp::Ne => v != r,
            },
        }
    }
}

/// One axis of a strided sub-region slice (`start:stop:step`), Python/NumPy style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceRange {
    pub start: Option<usize>,
    pub stop: Option<usize>,
    pub step: usize,
}

impl SliceRange {
    pub fn parse(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.trim().split(':').collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(format!(
                "bad slice range `{s}` (expected [start]:[stop][:step])"
            ));
        }
        let parse_opt = |tok: &str, name: &str| -> Result<Option<usize>, String> {
            let t = tok.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<usize>()
                    .map(Some)
                    .map_err(|_| format!("bad slice {name} `{t}` in `{s}`"))
            }
        };
        let start = parse_opt(parts[0], "start")?;
        let stop = if parts.len() >= 2 {
            parse_opt(parts[1], "stop")?
        } else {
            return Err(format!(
                "bad slice range `{s}` (expected [start]:[stop][:step])"
            ));
        };
        let step = if parts.len() == 3 {
            parse_opt(parts[2], "step")?.unwrap_or(1)
        } else {
            1
        };
        if step == 0 {
            return Err(format!("slice step cannot be 0 in `{s}`"));
        }
        Ok(Self { start, stop, step })
    }

    fn resolve(self, dim: usize, axis: usize) -> Result<Vec<usize>, String> {
        let start = self.start.unwrap_or(0);
        let stop = self.stop.unwrap_or(dim);
        if start >= dim {
            return Err(format!(
                "slice start {start} out of bounds for axis {axis} of length {dim}"
            ));
        }
        if stop > dim {
            return Err(format!(
                "slice stop {stop} out of bounds for axis {axis} of length {dim}"
            ));
        }
        if start >= stop {
            return Err(format!(
                "slice {start}:{stop}:{} on axis {axis} is empty",
                self.step
            ));
        }
        Ok((start..stop).step_by(self.step).collect())
    }
}

/// Summary metrics for an element-wise difference between two global arrays (`diff=<expr2>`).
#[derive(Debug, Clone, PartialEq)]
pub struct DiffStats {
    pub max_abs: f64,
    pub max_abs_idx: Vec<usize>,
    pub l2_norm: f64,
    pub nonzero: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArraySpec {
    pub expr: String,
    pub local: Vec<usize>,
    pub halo: usize,
    pub grid: GridSpec,
    pub map: Vec<usize>,
    pub elem: Elem,
    pub fortran: bool,
    pub filter: Option<Filter>,
    /// Slice index along the last dimension for 3-D arrays.
    pub slice: Option<usize>,
    /// Optional per-axis strided sub-region slice (`sub=r0:r1[:s],c0:c1[:s]`).
    pub sub: Option<Vec<SliceRange>>,
    /// Optional second expression to subtract element-wise (`diff=<expr2>`).
    pub diff: Option<String>,
    pub save: Option<PathBuf>,
    pub view: View,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Heat,
    Table,
    Stats,
}

/// Splits on whitespace outside quotes/brackets.
fn words(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth, mut q) = (Vec::new(), String::new(), 0i32, None::<char>);
    for ch in s.chars() {
        match (q, ch) {
            (Some(c), x) if c == x => q = None,
            (Some(_), _) => cur.push(ch),
            (None, '\'' | '"') => q = Some(ch),
            (None, '(' | '[') => {
                depth += 1;
                cur.push(ch)
            }
            (None, ')' | ']') => {
                depth -= 1;
                cur.push(ch)
            }
            (None, c) if c.is_whitespace() && depth <= 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn dims(s: &str) -> Result<Vec<usize>, String> {
    s.split(['x', 'X', ','])
        .map(|p| {
            p.trim()
                .parse::<usize>()
                .map_err(|_| format!("bad dimension list `{s}`"))
        })
        .collect()
}

impl ArraySpec {
    /// `array <expr> local=6x5 [halo=1] [grid=cart('g')|4x4] [map=1,0] [type=f64|f32|i32|i64]
    /// [order=c|f] [where=$val>1e5] [slice=k] [save=out.npy|out.csv] [view=heat|table|stats]`
    /// Quote an expression containing spaces: `'&u(1, 1)'`.
    pub fn parse(args: &str) -> Result<ArraySpec, String> {
        let w = words(args);
        let mut it = w.iter();
        let expr = it
            .next()
            .ok_or("usage: array <expr> local=<n0>x<n1> [halo=H] [grid=..] ...")?
            .clone();
        let mut spec = ArraySpec {
            expr,
            local: Vec::new(),
            halo: 0,
            grid: GridSpec::Dims(Vec::new()),
            map: Vec::new(),
            elem: Elem::F64,
            fortran: false,
            filter: None,
            slice: None,
            sub: None,
            diff: None,
            save: None,
            view: View::Heat,
        };
        let mut grid_set = false;
        for tok in it {
            let (k, v) = tok
                .split_once('=')
                .ok_or_else(|| format!("expected key=value, got `{tok}`"))?;
            match k {
                "local" => spec.local = dims(v)?,
                "halo" => spec.halo = v.parse().map_err(|_| format!("bad halo `{v}`"))?,
                "grid" => {
                    grid_set = true;
                    spec.grid = if let Some(inner) =
                        v.strip_prefix("cart(").and_then(|r| r.strip_suffix(')'))
                    {
                        GridSpec::Cart(inner.trim_matches(|c| c == '\'' || c == '"').to_string())
                    } else if v == "cart" {
                        GridSpec::Cart(String::new())
                    } else {
                        GridSpec::Dims(dims(v)?)
                    }
                }
                "map" => spec.map = dims(v)?,
                "type" => {
                    spec.elem = match v {
                        "f64" | "double" | "real8" => Elem::F64,
                        "f32" | "float" | "real4" => Elem::F32,
                        "i32" | "int" | "int32" => Elem::I32,
                        "i64" | "long" | "int64" => Elem::I64,
                        _ => return Err(format!("unknown type `{v}` (f64, f32, i32, i64)")),
                    }
                }
                "order" => {
                    spec.fortran = match v {
                        "c" | "C" | "row" => false,
                        "f" | "F" | "fortran" | "col" => true,
                        _ => return Err(format!("order must be c or f, got `{v}`")),
                    }
                }
                "where" => spec.filter = Some(Filter::parse(v)?),
                "slice" => spec.slice = Some(v.parse().map_err(|_| format!("bad slice `{v}`"))?),
                "sub" | "roi" | "range" => {
                    let parsed: Result<Vec<SliceRange>, String> =
                        v.split(',').map(SliceRange::parse).collect();
                    spec.sub = Some(parsed?);
                }
                "diff" => {
                    if v.trim().is_empty() {
                        return Err("diff=<expr> requires a non-empty expression".into());
                    }
                    spec.diff = Some(v.to_string());
                }
                "save" => spec.save = Some(PathBuf::from(v)),
                "view" => {
                    spec.view = match v {
                        "heat" | "heatmap" => View::Heat,
                        "table" => View::Table,
                        "stats" => View::Stats,
                        _ => return Err(format!("view must be heat, table or stats, got `{v}`")),
                    }
                }
                _ => return Err(format!("unknown option `{k}`")),
            }
        }
        if spec.local.is_empty() || spec.local.len() > 3 {
            return Err("local=<n0>x<n1>[x<n2>] is required (1-3 dimensions)".into());
        }
        if !grid_set {
            return Err("grid=cart('name') or grid=<p0>x<p1> is required".into());
        }
        if spec.map.is_empty() {
            spec.map = (0..spec.local.len()).collect();
        }
        if spec.map.len() != spec.local.len() {
            return Err("map must list one grid dimension per array dimension".into());
        }
        if spec.local.iter().any(|n| *n <= 2 * spec.halo) {
            return Err(format!(
                "local block {:?} has no interior after stripping halo={}",
                spec.local, spec.halo
            ));
        }
        if let Some(ref sub) = spec.sub {
            if sub.len() != spec.local.len() {
                return Err(format!(
                    "sub= must list {} slice range(s) (one per dimension), got {}",
                    spec.local.len(),
                    sub.len()
                ));
            }
        }
        Ok(spec)
    }

    pub fn block_bytes(&self) -> usize {
        self.local.iter().product::<usize>() * self.elem.size()
    }

    pub fn interior(&self) -> Vec<usize> {
        self.local.iter().map(|n| n - 2 * self.halo).collect()
    }
}

/// One rank's local block: grid coordinates + decoded values in memory order.
pub struct Block {
    pub coords: Vec<usize>,
    pub values: Vec<f64>,
}

/// The stitched global array in index order, row-major (`i0` slowest). Cells without a block are NaN.
#[derive(Debug, Clone, PartialEq)]
pub struct Global {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
    pub missing_blocks: usize,
}

pub fn stitch(spec: &ArraySpec, grid_dims: &[usize], blocks: &[Block]) -> Result<Global, String> {
    let nd = spec.local.len();
    for &m in &spec.map {
        if m >= grid_dims.len() {
            return Err(format!(
                "map refers to grid dimension {m}, the grid has {}",
                grid_dims.len()
            ));
        }
    }
    let inner = spec.interior();
    let shape: Vec<usize> = (0..nd).map(|d| grid_dims[spec.map[d]] * inner[d]).collect();
    let total: usize = shape.iter().product();
    if total > 64 << 20 {
        return Err(format!(
            "global array {shape:?} is too large ({total} cells)"
        ));
    }
    let mut data = vec![f64::NAN; total];
    let expected = spec.local.iter().product::<usize>();
    let mut placed = 0usize;
    for b in blocks {
        if b.values.len() != expected {
            return Err(format!(
                "block has {} values, expected {expected}",
                b.values.len()
            ));
        }
        let origin: Vec<usize> = (0..nd).map(|d| b.coords[spec.map[d]] * inner[d]).collect();
        let mut idx = vec![0usize; nd]; // interior index
        'cells: loop {
            // local (halo-shifted) -> memory offset
            let mut off = 0usize;
            if spec.fortran {
                for d in (0..nd).rev() {
                    off = off * spec.local[d] + idx[d] + spec.halo;
                }
            } else {
                #[allow(clippy::needless_range_loop)] // `d` indexes both `spec.local` and `idx`
                for d in 0..nd {
                    off = off * spec.local[d] + idx[d] + spec.halo;
                }
            }
            let mut g = 0usize;
            for d in 0..nd {
                g = g * shape[d] + origin[d] + idx[d];
            }
            data[g] = b.values[off];
            // advance
            for d in (0..nd).rev() {
                idx[d] += 1;
                if idx[d] < inner[d] {
                    continue 'cells;
                }
                idx[d] = 0;
            }
            break;
        }
        placed += 1;
    }
    let want: usize = grid_dims.iter().product();
    Ok(Global {
        shape,
        data,
        missing_blocks: want.saturating_sub(placed),
    })
}

impl Global {
    /// The 2-D view shown/exported: the array itself, or slice `k` (default middle) of the last
    /// dimension of a 3-D array; 1-D arrays are one row. Returns (rows, cols, values).
    pub fn plane(&self, slice: Option<usize>) -> (usize, usize, Vec<f64>, Option<usize>) {
        match self.shape.len() {
            1 => (1, self.shape[0], self.data.clone(), None),
            2 => (self.shape[0], self.shape[1], self.data.clone(), None),
            _ => {
                let (r, c, k) = (self.shape[0], self.shape[1], self.shape[2]);
                let s = slice.unwrap_or(k / 2).min(k - 1);
                let v = (0..r * c).map(|i| self.data[i * k + s]).collect();
                (r, c, v, Some(s))
            }
        }
    }

    pub fn stats(&self, filter: Option<&Filter>) -> Stats {
        let mut s = Stats {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            sum: 0.0,
            n: 0,
            nan: 0,
            inf: 0,
            matches: 0,
        };
        for &v in &self.data {
            if v.is_nan() {
                s.nan += 1;
            } else if v.is_infinite() {
                s.inf += 1;
            } else {
                s.min = s.min.min(v);
                s.max = s.max.max(v);
                s.sum += v;
                s.n += 1;
            }
            if filter.is_some_and(|f| f.matches(v)) {
                s.matches += 1;
            }
        }
        s
    }

    /// Extracts a strided sub-region along every axis (`sub=r0:r1[:s],c0:c1[:s]`).
    pub fn subslice(&self, ranges: &[SliceRange]) -> Result<Global, String> {
        if ranges.len() != self.shape.len() {
            return Err(format!(
                "sub= has {} range(s), array has {} dimension(s)",
                ranges.len(),
                self.shape.len()
            ));
        }
        let mut axes = Vec::with_capacity(ranges.len());
        for (axis, (r, &dim)) in ranges.iter().zip(self.shape.iter()).enumerate() {
            axes.push(r.resolve(dim, axis)?);
        }
        let new_shape: Vec<usize> = axes.iter().map(Vec::len).collect();
        let total: usize = new_shape.iter().product();
        let mut out = Vec::with_capacity(total);
        let nd = self.shape.len();
        let mut idx = vec![0usize; nd];
        'cells: loop {
            let mut src_off = 0usize;
            for d in 0..nd {
                src_off = src_off * self.shape[d] + axes[d][idx[d]];
            }
            out.push(self.data[src_off]);
            for d in (0..nd).rev() {
                idx[d] += 1;
                if idx[d] < new_shape[d] {
                    continue 'cells;
                }
                idx[d] = 0;
            }
            break;
        }
        Ok(Global {
            shape: new_shape,
            data: out,
            missing_blocks: self.missing_blocks,
        })
    }

    /// Computes element-wise `self - other` along with max-abs difference, coordinates, and L2 norm.
    pub fn diff(&self, other: &Global) -> Result<(Global, DiffStats), String> {
        if self.shape != other.shape {
            return Err(format!(
                "cannot diff arrays of different shapes: {:?} vs {:?}",
                self.shape, other.shape
            ));
        }
        let mut data = Vec::with_capacity(self.data.len());
        let mut max_abs = -1.0f64;
        let mut max_flat = 0usize;
        let mut sum_sq = 0.0f64;
        let mut nonzero = 0usize;
        for (i, (&a, &b)) in self.data.iter().zip(other.data.iter()).enumerate() {
            let d = a - b;
            data.push(d);
            let ad = d.abs();
            if d != 0.0 {
                nonzero += 1;
            }
            if d.is_finite() {
                sum_sq += d * d;
            }
            if ad > max_abs || (d.is_nan() && !max_abs.is_nan()) {
                max_abs = ad;
                max_flat = i;
            }
        }
        if max_abs < 0.0 {
            max_abs = 0.0;
        }
        let mut rem = max_flat;
        let mut max_abs_idx = vec![0usize; self.shape.len()];
        for d in (0..self.shape.len()).rev() {
            max_abs_idx[d] = rem % self.shape[d];
            rem /= self.shape[d];
        }
        Ok((
            Global {
                shape: self.shape.clone(),
                data,
                missing_blocks: self.missing_blocks.max(other.missing_blocks),
            },
            DiffStats {
                max_abs,
                max_abs_idx,
                l2_norm: sum_sq.sqrt(),
                nonzero,
            },
        ))
    }

    /// Global indices of the first `limit` cells matching `filter`.
    pub fn matching(&self, filter: &Filter, limit: usize) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for (i, &v) in self.data.iter().enumerate() {
            if filter.matches(v) {
                let mut rem = i;
                let mut idx = vec![0; self.shape.len()];
                for d in (0..self.shape.len()).rev() {
                    idx[d] = rem % self.shape[d];
                    rem /= self.shape[d];
                }
                out.push(idx);
                if out.len() == limit {
                    break;
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub min: f64,
    pub max: f64,
    pub sum: f64,
    pub n: usize,
    pub nan: usize,
    pub inf: usize,
    pub matches: usize,
}

const RAMP: &[char] = &[' ', '·', ':', '-', '=', '+', '*', '#', '%', '@'];

/// ASCII/Unicode heatmap of the 2-D plane, downsampled (block mean) to fit `max_rows` x `max_cols`.
pub fn render_heatmap(g: &Global, spec: &ArraySpec, max_rows: usize, max_cols: usize) -> String {
    let (rows, cols, vals, slice) = g.plane(spec.slice);
    let st = g.stats(spec.filter.as_ref());
    let (lo, hi) = if st.n > 0 {
        (st.min, st.max)
    } else {
        (0.0, 1.0)
    };
    let (fr, fc) = (
        rows.div_ceil(max_rows.max(1)),
        cols.div_ceil(max_cols.max(1)),
    );
    let (orows, ocols) = (rows.div_ceil(fr), cols.div_ceil(fc));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} global {}{}{}",
        spec.expr,
        g.shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x"),
        slice
            .map(|s| format!(" (slice {s} of last dim)"))
            .unwrap_or_default(),
        if fr > 1 || fc > 1 {
            format!(" shown {orows}x{ocols} (each cell = {fr}x{fc} block mean)")
        } else {
            String::new()
        },
    );
    for orow in 0..orows {
        let mut line = String::with_capacity(ocols);
        for ocol in 0..ocols {
            let (mut sum, mut n, mut any_nan, mut hit) = (0.0, 0usize, false, false);
            for r in orow * fr..((orow + 1) * fr).min(rows) {
                for c in ocol * fc..((ocol + 1) * fc).min(cols) {
                    let v = vals[r * cols + c];
                    if spec.filter.as_ref().is_some_and(|f| f.matches(v)) {
                        hit = true;
                    }
                    if v.is_nan() {
                        any_nan = true;
                    } else if v.is_finite() {
                        sum += v;
                        n += 1;
                    }
                }
            }
            let ch = if spec.filter.is_some() && !hit {
                '.'
            } else if n == 0 {
                if any_nan {
                    '?'
                } else {
                    '!'
                }
            } else {
                let m = sum / n as f64;
                let t = if hi > lo { (m - lo) / (hi - lo) } else { 0.5 };
                if spec.filter.is_some() {
                    '#'
                } else {
                    RAMP[((t * (RAMP.len() - 1) as f64).round() as usize).min(RAMP.len() - 1)]
                }
            };
            line.push(ch);
        }
        out.push_str(line.trim_end_matches(' '));
        out.push('\n');
    }
    let _ = writeln!(
        out,
        "scale: ' ' = {lo} .. '@' = {hi}   mean {:.6}   cells {}   NaN {}   Inf {}{}",
        if st.n > 0 {
            st.sum / st.n as f64
        } else {
            f64::NAN
        },
        g.data.len(),
        st.nan,
        st.inf,
        if g.missing_blocks > 0 {
            format!("   MISSING BLOCKS {}", g.missing_blocks)
        } else {
            String::new()
        },
    );
    out
}

pub fn render_table(g: &Global, spec: &ArraySpec, max_rows: usize, max_cols: usize) -> String {
    let (rows, cols, vals, _) = g.plane(spec.slice);
    let mut out = String::new();
    for r in 0..rows.min(max_rows) {
        let line: Vec<String> = (0..cols.min(max_cols))
            .map(|c| format!("{:>10.4}", vals[r * cols + c]))
            .collect();
        let _ = writeln!(out, "{}", line.join(" "));
    }
    if rows > max_rows || cols > max_cols {
        let _ = writeln!(
            out,
            "... ({rows}x{cols} total; save=<file.npy|.csv> for all)"
        );
    }
    out
}

/// NumPy `.npy` v1.0 (C order, native dtype of the source array).
pub fn npy_bytes(g: &Global, elem: Elem) -> Vec<u8> {
    let shape = match g.shape.len() {
        1 => format!("({},)", g.shape[0]),
        _ => format!(
            "({})",
            g.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}",
        elem.descr()
    );
    // total prefix (10 bytes magic+len) + header + '\n' must be a multiple of 64
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + g.data.len() * elem.size());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in &g.data {
        match elem {
            Elem::F64 => out.extend_from_slice(&v.to_le_bytes()),
            Elem::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
            Elem::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
            Elem::I64 => out.extend_from_slice(&(v as i64).to_le_bytes()),
        }
    }
    out
}

pub fn csv_string(g: &Global, slice: Option<usize>) -> String {
    let (rows, cols, vals, _) = g.plane(slice);
    let mut out = String::new();
    for r in 0..rows {
        let line: Vec<String> = (0..cols)
            .map(|c| format!("{}", vals[r * cols + c]))
            .collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gv(i: usize, j: usize) -> f64 {
        (i * 100 + j) as f64
    }

    /// 2x2 grid of 3x4 interiors, halo 1, filled with sentinel -1 in the halo.
    fn blocks(fortran: bool) -> (ArraySpec, Vec<Block>) {
        let spec = ArraySpec::parse(&format!(
            "u local=5x6 halo=1 grid=2x2 {}",
            if fortran { "order=f" } else { "order=c" }
        ))
        .unwrap();
        let mut bl = Vec::new();
        for c0 in 0..2 {
            for c1 in 0..2 {
                let mut vals = vec![-1.0; 30];
                for i in 0..3 {
                    for j in 0..4 {
                        let li = i + 1;
                        let lj = j + 1;
                        let off = if fortran { li + 5 * lj } else { li * 6 + lj };
                        vals[off] = gv(c0 * 3 + i, c1 * 4 + j);
                    }
                }
                bl.push(Block {
                    coords: vec![c0, c1],
                    values: vals,
                });
            }
        }
        (spec, bl)
    }

    #[test]
    fn stitches_c_and_fortran_blocks_and_strips_halo() {
        for f in [false, true] {
            let (spec, bl) = blocks(f);
            let g = stitch(&spec, &[2, 2], &bl).unwrap();
            assert_eq!(g.shape, vec![6, 8]);
            for i in 0..6 {
                for j in 0..8 {
                    assert_eq!(g.data[i * 8 + j], gv(i, j), "order f={f} at {i},{j}");
                }
            }
            assert!(g.data.iter().all(|v| *v >= 0.0), "halo sentinel leaked");
            assert_eq!(g.missing_blocks, 0);
        }
    }

    #[test]
    fn filter_stats_heatmap_and_npy() {
        let (spec, bl) = blocks(false);
        let g = stitch(&spec, &[2, 2], &bl).unwrap();
        let f = Filter::parse("$val >= 500").unwrap();
        let st = g.stats(Some(&f));
        assert_eq!(st.matches, 8);
        assert_eq!(g.matching(&f, 2), vec![vec![5, 0], vec![5, 1]]);
        let hm = render_heatmap(&g, &spec, 20, 40);
        assert!(hm.contains("global 6x8"), "{hm}");
        assert!(
            hm.lines().nth(1).unwrap().trim().is_empty(),
            "lowest row is blank: {hm}"
        );
        assert!(hm.lines().nth(6).unwrap().contains('@'), "{hm}");
        let npy = npy_bytes(&g, Elem::F64);
        assert_eq!(&npy[..6], b"\x93NUMPY");
        let hl = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        assert_eq!((10 + hl) % 64, 0);
        let hdr = std::str::from_utf8(&npy[10..10 + hl]).unwrap();
        assert!(
            hdr.contains("'shape': (6, 8)") && hdr.contains("'<f8'"),
            "{hdr}"
        );
        assert_eq!(npy.len(), 10 + hl + 48 * 8);
        assert_eq!(
            f64::from_le_bytes(npy[10 + hl + 8..10 + hl + 16].try_into().unwrap()),
            1.0
        );
    }

    #[test]
    fn parses_options_and_rejects_bad_input() {
        let s = ArraySpec::parse("'&u(1, 1)' local=6x5 halo=1 grid=cart('grid') map=1,0 type=f32 order=f where=nan save=/tmp/a.npy").unwrap();
        assert_eq!(s.expr, "&u(1, 1)");
        assert_eq!(s.grid, GridSpec::Cart("grid".into()));
        assert_eq!(
            (s.map.clone(), s.elem, s.fortran),
            (vec![1, 0], Elem::F32, true)
        );
        assert!(ArraySpec::parse("u local=2x2 halo=1 grid=2x2").is_err());
        assert!(ArraySpec::parse("u grid=2x2").is_err());
        assert!(Filter::parse("$val ~ 3").is_err());
    }

    #[test]
    fn subslice_and_diff_work_for_2d_and_3d_arrays() {
        let (spec, bl) = blocks(false);
        let g = stitch(&spec, &[2, 2], &bl).unwrap(); // 6x8: g[i][j] = 100*i + j

        let s = ArraySpec::parse("u local=5x6 halo=1 grid=2x2 sub=1:5:2,2:7:2").unwrap();
        let sub = g.subslice(s.sub.as_ref().unwrap()).unwrap();
        assert_eq!(sub.shape, vec![2, 3]);
        assert_eq!(sub.data, vec![102.0, 104.0, 106.0, 302.0, 304.0, 306.0]);

        let open = [
            SliceRange::parse("::2").unwrap(),
            SliceRange::parse("6:").unwrap(),
        ];
        let sub2 = g.subslice(&open).unwrap();
        assert_eq!(sub2.shape, vec![3, 2]);
        assert_eq!(sub2.data, vec![6.0, 7.0, 206.0, 207.0, 406.0, 407.0]);

        // 3D subslice
        let g3 = Global {
            shape: vec![2, 2, 3],
            data: (0..12).map(|x| x as f64).collect(),
            missing_blocks: 0,
        };
        let s3 = [
            SliceRange::parse(":").unwrap(),
            SliceRange::parse("1:2").unwrap(),
            SliceRange::parse("0:3:2").unwrap(),
        ];
        let sub3 = g3.subslice(&s3).unwrap();
        assert_eq!(sub3.shape, vec![2, 1, 2]);
        assert_eq!(sub3.data, vec![3.0, 5.0, 9.0, 11.0]);

        // Error cases
        assert!(SliceRange::parse("0:2:0").is_err());
        assert!(ArraySpec::parse("u local=5x6 grid=2x2 sub=0:2").is_err());
        assert!(g
            .subslice(&[
                SliceRange::parse("10:12").unwrap(),
                SliceRange::parse(":").unwrap()
            ])
            .is_err());

        // Element-wise diff
        let mut other = g.clone();
        other.data[2 * 8 + 5] -= 3.0; // delta +3 at (2, 5)
        other.data[0] += 4.0; // delta -4 at (0, 0)
        let (dg, stats) = g.diff(&other).unwrap();
        assert_eq!(dg.shape, g.shape);
        assert_eq!(stats.max_abs, 4.0);
        assert_eq!(stats.max_abs_idx, vec![0, 0]);
        assert_eq!(stats.nonzero, 2);
        assert!((stats.l2_norm - 5.0).abs() < 1e-12);

        assert!(g.diff(&g3).is_err());
    }
}
