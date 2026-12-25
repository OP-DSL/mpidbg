//! Fortran array-inquiry intrinsics for GDBs that lack them (`WI-014`).
//!
//! GDB < 11 (e.g. RHEL 8's 8.2) rejects `lbound(u,1)`, `ubound`, `size` and `shape` with
//! `No symbol "lbound" in current context`, yet it does know an array's *runtime* bounds through
//! `-var-create`'s dynamic type (`real(kind=8) (-1:8,0:5)`). mpidbg answers those intrinsics from
//! that type so `print`, `stats` and sparklines behave the same on old and new GDBs.

/// Array-inquiry intrinsic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FortranInquiry {
    Lbound,
    Ubound,
    Size,
    Shape,
}

/// Parses `lbound(u)`, `UBOUND(u, 2)`, `size(a,1)`, `shape(field3)` into (intrinsic, array, dim).
pub fn parse_inquiry(expr: &str) -> Option<(FortranInquiry, String, Option<usize>)> {
    let e = expr.trim();
    let open = e.find('(')?;
    if !e.ends_with(')') {
        return None;
    }
    let kind = match e[..open].trim().to_ascii_lowercase().as_str() {
        "lbound" => FortranInquiry::Lbound,
        "ubound" => FortranInquiry::Ubound,
        "size" => FortranInquiry::Size,
        "shape" => FortranInquiry::Shape,
        _ => return None,
    };
    let inner = &e[open + 1..e.len() - 1];
    // Split at the last top-level comma (the array expression may itself contain parentheses).
    let mut depth = 0i32;
    let mut split = None;
    for (i, c) in inner.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => split = Some(i),
            _ => {}
        }
    }
    let (array, dim) = match split {
        Some(i) if kind != FortranInquiry::Shape => {
            let d = inner[i + 1..].trim();
            let d = d
                .strip_prefix("dim")
                .map(|r| r.trim_start().trim_start_matches('=').trim())
                .unwrap_or(d);
            (inner[..i].trim(), Some(d.parse::<usize>().ok()?))
        }
        _ => (inner.trim(), None),
    };
    if array.is_empty() {
        return None;
    }
    Some((kind, array.to_string(), dim))
}

/// Extracts `(lo, hi)` per dimension from a GDB Fortran type such as `real(kind=8) (-1:8,0:5)`,
/// `integer(kind=4) (6,4)` (lower bound 1) or `real(kind=8), allocatable (0:2,-2:1,1:3)`.
pub fn parse_dims(ty: &str) -> Option<Vec<(i64, i64)>> {
    let close = ty.rfind(')')?;
    let open = ty[..close].rfind('(')?;
    let inner = &ty[open + 1..close];
    if inner.contains('=') {
        return None; // `real(kind=8)` without dimensions
    }
    inner
        .split(',')
        .map(|d| {
            let d = d.trim();
            match d.split_once(':') {
                Some((lo, hi)) => Some((lo.trim().parse().ok()?, hi.trim().parse().ok()?)),
                None => Some((1, d.parse().ok()?)),
            }
        })
        .collect()
}

/// Evaluates an inquiry against parsed bounds, formatted like GDB prints Fortran values.
pub fn eval_inquiry(
    kind: FortranInquiry,
    dims: &[(i64, i64)],
    dim: Option<usize>,
) -> Option<String> {
    let pick = |f: &dyn Fn(&(i64, i64)) -> i64| -> Option<String> {
        match dim {
            Some(d) if d >= 1 && d <= dims.len() => Some(f(&dims[d - 1]).to_string()),
            Some(_) => None,
            None => Some(format!(
                "({})",
                dims.iter()
                    .map(|x| f(x).to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    };
    let extent = |x: &(i64, i64)| (x.1 - x.0 + 1).max(0);
    match kind {
        FortranInquiry::Lbound => pick(&|x| x.0),
        FortranInquiry::Ubound => pick(&|x| x.1),
        FortranInquiry::Shape => pick(&extent),
        FortranInquiry::Size => match dim {
            None => Some(dims.iter().map(extent).product::<i64>().to_string()),
            Some(_) => pick(&extent),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inquiry_calls() {
        assert_eq!(
            parse_inquiry("lbound(u,1)"),
            Some((FortranInquiry::Lbound, "u".into(), Some(1)))
        );
        assert_eq!(
            parse_inquiry("UBOUND( field3 , dim=3 )"),
            Some((FortranInquiry::Ubound, "field3".into(), Some(3)))
        );
        assert_eq!(
            parse_inquiry("size(a)"),
            Some((FortranInquiry::Size, "a".into(), None))
        );
        assert_eq!(
            parse_inquiry("size(mesh%cells(2)%u, 2)"),
            Some((FortranInquiry::Size, "mesh%cells(2)%u".into(), Some(2)))
        );
        assert_eq!(
            parse_inquiry("shape(field3)"),
            Some((FortranInquiry::Shape, "field3".into(), None))
        );
        assert_eq!(parse_inquiry("u(1,2)"), None);
        assert_eq!(parse_inquiry("sizeof(x)"), None);
    }

    #[test]
    fn parses_gdb_dynamic_types_and_evaluates() {
        let d = parse_dims("real(kind=8) (-1:8,0:5)").unwrap();
        assert_eq!(d, vec![(-1, 8), (0, 5)]);
        assert_eq!(
            eval_inquiry(FortranInquiry::Lbound, &d, Some(1)).unwrap(),
            "-1"
        );
        assert_eq!(
            eval_inquiry(FortranInquiry::Ubound, &d, Some(2)).unwrap(),
            "5"
        );
        assert_eq!(eval_inquiry(FortranInquiry::Size, &d, None).unwrap(), "60");
        assert_eq!(
            eval_inquiry(FortranInquiry::Shape, &d, None).unwrap(),
            "(10, 6)"
        );
        assert_eq!(
            eval_inquiry(FortranInquiry::Lbound, &d, None).unwrap(),
            "(-1, 0)"
        );
        let a = parse_dims("real(kind=8) (6,4)").unwrap();
        assert_eq!(
            eval_inquiry(FortranInquiry::Size, &a, Some(1)).unwrap(),
            "6"
        );
        assert_eq!(
            parse_dims("real(kind=8), allocatable (0:2,-2:1,1:3)")
                .unwrap()
                .len(),
            3
        );
        assert_eq!(parse_dims("real(kind=8)"), None);
        assert_eq!(eval_inquiry(FortranInquiry::Size, &d, Some(3)), None);
    }
}
