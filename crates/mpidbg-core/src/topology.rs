//! Communicator and Cartesian-topology model (`WI-017`), assembled from the per-rank views the
//! `PMPI` tracker publishes: every member of a communicator reports the same id plus its own rank
//! (and grid coordinates), which is enough to rebuild the full membership on the coordinator.

use mpidbg_protocol::{MsgQueueWire, RankId, RankSet};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartGrid {
    pub dims: Vec<i64>,
    pub periods: Vec<bool>,
    /// Grid coordinates of the member with each communicator rank (`None` = not reported).
    pub coords: Vec<Option<Vec<i64>>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommTopo {
    pub id: u64,
    pub name: String,
    pub size: i64,
    /// `MPI_COMM_WORLD` rank of the member with each communicator rank (`None` = not reported,
    /// e.g. the rank has exited or the tracker is not loaded there).
    pub members: Vec<Option<RankId>>,
    pub cart: Option<CartGrid>,
}

impl CommTopo {
    /// World rank of communicator rank `local`.
    pub fn world_of(&self, local: i64) -> Option<RankId> {
        usize::try_from(local)
            .ok()
            .and_then(|i| self.members.get(i).copied().flatten())
    }

    /// Communicator rank of world rank `world`.
    pub fn local_of(&self, world: RankId) -> Option<i64> {
        self.members
            .iter()
            .position(|m| *m == Some(world))
            .map(|i| i as i64)
    }

    /// Members whose communicator rank is in `locals`.
    pub fn select_ranks(&self, locals: &[i64]) -> RankSet {
        RankSet::from_iter(locals.iter().filter_map(|l| self.world_of(*l)))
    }

    /// Members whose grid coordinates match `sel` (one selector per dimension).
    pub fn select_grid(&self, sel: &[DimSel]) -> Option<RankSet> {
        let cart = self.cart.as_ref()?;
        if sel.len() != cart.dims.len() {
            return None;
        }
        let mut out = RankSet::empty();
        for (local, co) in cart.coords.iter().enumerate() {
            let Some(co) = co else { continue };
            if sel.iter().zip(co).all(|(s, c)| s.matches(*c)) {
                if let Some(w) = self.world_of(local as i64) {
                    out = &out | &RankSet::singleton(w);
                }
            }
        }
        Some(out)
    }
}

/// One dimension of a grid slice: `*`, an index, or an inclusive range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimSel {
    Any,
    Range(i64, i64),
}

impl DimSel {
    pub fn matches(&self, c: i64) -> bool {
        match *self {
            DimSel::Any => true,
            DimSel::Range(a, b) => (a..=b).contains(&c),
        }
    }
}

/// Reassembles the communicators every live rank reported.
pub fn build_topology(snaps: &BTreeMap<u32, MsgQueueWire>) -> Vec<CommTopo> {
    let mut by_id: BTreeMap<u64, CommTopo> = BTreeMap::new();
    for (&rank, q) in snaps {
        for ci in &q.comm_info {
            let size = usize::try_from(ci.size).unwrap_or(0);
            let t = by_id.entry(ci.id).or_insert_with(|| CommTopo {
                id: ci.id,
                name: ci.name.clone(),
                size: ci.size,
                members: vec![None; size],
                cart: ci.cart.as_ref().map(|c| CartGrid {
                    dims: c.dims.clone(),
                    periods: c.periods.clone(),
                    coords: vec![None; size],
                }),
            });
            let Ok(local) = usize::try_from(ci.local_rank) else {
                continue;
            };
            if local < t.members.len() {
                t.members[local] = Some(rank);
            }
            if let (Some(grid), Some(c)) = (t.cart.as_mut(), ci.cart.as_ref()) {
                if local < grid.coords.len() {
                    grid.coords[local] = Some(c.coords.clone());
                }
            }
            // A rank may have renamed the communicator after another one reported it.
            if t.name.starts_with("comm#") && !ci.name.starts_with("comm#") {
                t.name = ci.name.clone();
            }
        }
    }
    let mut v: Vec<CommTopo> = by_id.into_values().collect();
    // World first, then by smallest member (stable listing).
    v.sort_by_key(|t| {
        (
            t.name != "MPI_COMM_WORLD",
            t.members.iter().flatten().next().copied(),
            t.id,
        )
    });
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpidbg_protocol::{CartWire, CommInfoWire};

    fn rank_view(local: i64, coords: [i64; 2]) -> MsgQueueWire {
        MsgQueueWire {
            comm_info: vec![
                CommInfoWire {
                    id: 1,
                    name: "MPI_COMM_WORLD".into(),
                    size: 6,
                    local_rank: local,
                    cart: None,
                },
                CommInfoWire {
                    id: 7,
                    name: "grid".into(),
                    size: 6,
                    // reordered: communicator rank = 5 - world rank
                    local_rank: 5 - local,
                    cart: Some(CartWire {
                        dims: vec![2, 3],
                        periods: vec![false, true],
                        coords: coords.to_vec(),
                    }),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn reassembles_membership_and_grid_slices() {
        let mut snaps = BTreeMap::new();
        for w in 0..6i64 {
            // row-major coordinates of communicator rank (5 - w)
            let l = 5 - w;
            snaps.insert(w as u32, rank_view(w, [l / 3, l % 3]));
        }
        let topo = build_topology(&snaps);
        assert_eq!(topo[0].name, "MPI_COMM_WORLD");
        let g = topo.iter().find(|t| t.name == "grid").unwrap();
        assert_eq!(g.world_of(0), Some(5));
        assert_eq!(g.local_of(0), Some(5));
        // column 0 of the grid: coords (*, 0) -> comm ranks 0 and 3 -> world ranks 5 and 2
        let col = g.select_grid(&[DimSel::Any, DimSel::Range(0, 0)]).unwrap();
        assert_eq!(col, RankSet::from_iter([2u32, 5]));
        assert_eq!(g.select_grid(&[DimSel::Any]), None);
        assert_eq!(g.select_ranks(&[0, 1]), RankSet::from_iter([4u32, 5]));
    }
}
