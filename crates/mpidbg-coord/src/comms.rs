//! `comms`: communicator / Cartesian / RMA-window listing and rank translation (`WI-017`).

use mpidbg_core::{format_rank_ranges, CommTopo};
use mpidbg_protocol::{MsgQueueWire, RankSet};
use std::collections::BTreeMap;

fn world_ranks(t: &CommTopo) -> String {
    let known: Vec<u32> = t.members.iter().flatten().copied().collect();
    let in_order = known.windows(2).all(|w| w[1] == w[0] + 1);
    let missing = t.members.iter().filter(|m| m.is_none()).count();
    let body = if in_order && !known.is_empty() {
        format_rank_ranges(&RankSet::from_iter(known.iter().copied()))
    } else if t.members.len() <= 16 {
        let v: Vec<String> = t
            .members
            .iter()
            .map(|m| m.map_or("?".to_string(), |w| w.to_string()))
            .collect();
        format!("[{}] (in communicator-rank order)", v.join(", "))
    } else {
        format!(
            "{} (reordered; `comms translate {} <rank>`)",
            format_rank_ranges(&RankSet::from_iter(known.iter().copied())),
            t.name
        )
    };
    if missing > 0 {
        format!("{body}, {missing} not reporting")
    } else {
        body
    }
}

pub fn format_comms(topo: &[CommTopo], snaps: &BTreeMap<u32, MsgQueueWire>) -> String {
    if topo.is_empty() {
        return "No communicators reported (launch with `run --msgq`).".to_string();
    }
    let mut out = vec![format!("{} communicator(s):", topo.len())];
    for t in topo {
        out.push(format!(
            "  {:<18} size {:<4} world ranks {}",
            t.name,
            t.size,
            world_ranks(t)
        ));
        if let Some(c) = &t.cart {
            let dims: Vec<String> = c.dims.iter().map(|d| d.to_string()).collect();
            let per: Vec<&str> = c
                .periods
                .iter()
                .map(|p| if *p { "periodic" } else { "fixed" })
                .collect();
            let slice: Vec<&str> = (0..c.dims.len())
                .map(|i| if i == 0 { "*" } else { "0" })
                .collect();
            out.push(format!(
                "      cartesian {} ({}); slice with cart('{}')[{}]",
                dims.join("x"),
                per.join(", "),
                t.name,
                slice.join(", ")
            ));
        }
    }
    // Windows: one line per (communicator, name), with the ranks holding it.
    let mut wins: BTreeMap<(String, String), (RankSet, u64, u64)> = BTreeMap::new();
    for (r, q) in snaps {
        for w in &q.windows {
            let e = wins.entry((w.comm.clone(), w.name.clone())).or_insert((
                RankSet::empty(),
                u64::MAX,
                0,
            ));
            e.0 = &e.0 | &RankSet::singleton(*r);
            e.1 = e.1.min(w.size);
            e.2 = e.2.max(w.size);
        }
    }
    if !wins.is_empty() {
        out.push(format!("{} RMA window(s):", wins.len()));
        for ((comm, name), (ranks, lo, hi)) in wins {
            let sz = if lo == hi {
                format!("{lo} B")
            } else {
                format!("{lo}..{hi} B")
            };
            out.push(format!(
                "  {name:<14} on {comm:<14} {sz} per rank, ranks {}",
                format_rank_ranges(&ranks)
            ));
        }
    }
    out.join("\n")
}

/// `comms translate <name|world> <rank>`.
pub fn translate(topo: &[CommTopo], name: &str, rank: u32) -> Result<String, String> {
    if name.eq_ignore_ascii_case("world") || name == "MPI_COMM_WORLD" {
        let mut lines = Vec::new();
        for t in topo {
            if let Some(l) = t.local_of(rank) {
                let coords = t
                    .cart
                    .as_ref()
                    .and_then(|c| c.coords.get(l as usize).cloned().flatten())
                    .map(|c| {
                        format!(
                            " coords ({})",
                            c.iter()
                                .map(|x| x.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .unwrap_or_default();
                lines.push(format!(
                    "world rank {rank} = rank {l} in {}{coords}",
                    t.name
                ));
            }
        }
        if lines.is_empty() {
            return Err(format!(
                "world rank {rank} is not in any reported communicator"
            ));
        }
        return Ok(lines.join("\n"));
    }
    let matches: Vec<&CommTopo> = topo.iter().filter(|t| t.name == name).collect();
    if matches.is_empty() {
        return Err(format!("no communicator named '{name}'"));
    }
    let lines: Vec<String> = matches
        .iter()
        .filter_map(|t| {
            let w = t.world_of(i64::from(rank))?;
            Some(format!("{name} rank {rank} = world rank {w}"))
        })
        .collect();
    if lines.is_empty() {
        Err(format!("rank {rank} is not reported in '{name}'"))
    } else {
        Ok(lines.join("\n"))
    }
}
