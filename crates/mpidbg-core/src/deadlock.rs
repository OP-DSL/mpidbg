//! Cross-rank message-queue reduction and wait-for-graph deadlock detection (`WI-011`).
//!
//! Each blocked rank contributes a *wait condition*: an AND of clauses, each clause an OR over the
//! world ranks that could satisfy it (`MPI_Recv(src=3)` -> `{3}`, `MPI_Recv(MPI_ANY_SOURCE)` ->
//! every other rank, `MPI_Waitany` -> the union of its requests' peers). A rank can still make
//! progress if every clause has at least one peer that can; the fixed point of that rule leaves
//! exactly the deadlocked ranks (OR-waits are handled correctly, unlike a plain cycle search).
//! Tarjan's SCC over the deadlocked subgraph then names the wait-for cycles for display.

use mpidbg_protocol::{MsgOpClass, MsgOpStatus, MsgOpWire, MsgQueueWire, MsgWait, RankSet};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// One wait-for edge: `from` cannot proceed until `to` acts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaitEdge {
    pub from: u32,
    pub to: u32,
    /// Human-readable reason, e.g. `MPI_Ssend -> 1 tag 77 (MPI_COMM_WORLD)`.
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeadlockReport {
    /// Ranks blocked inside MPI with a known wait condition.
    pub blocked: RankSet,
    /// Ranks that can never make progress.
    pub deadlocked: RankSet,
    /// Wait-for cycles (each a closed path of edges, smallest rank first).
    pub cycles: Vec<Vec<WaitEdge>>,
    /// Deadlocked ranks outside every cycle: `(rank, ranks it waits on)`.
    pub dependents: Vec<(u32, Vec<u32>)>,
    /// Deadlocked ranks waiting on ranks that already exited.
    pub waits_on_exited: Vec<(u32, Vec<u32>)>,
    /// Ranks blocked in *different* collectives on the world communicator: `(call, ranks)`.
    pub mismatched_collectives: Vec<(String, RankSet)>,
    /// Parameter mismatches among ranks in the same collective call (`root`, `datatype_bytes`, `count`) (`WI-033`).
    pub collective_param_mismatches: Vec<String>,
    /// Incomplete collective calls where a subset of communicator ranks are waiting while others have not entered (`WI-033`).
    pub incomplete_collectives: Vec<String>,
    /// Ranks that skipped a collective, so that MPI matched their next one with another call site of the other ranks
    /// (`WI-070`); see [`collective_site_mismatches`].
    pub collective_site_mismatches: Vec<SiteMismatch>,
}

/// One skipped collective (`WI-070`): the full finding and a one-line form for outcome summaries.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SiteMismatch {
    /// Both call chains in full.
    pub text: String,
    /// Only the frames where the chains differ (the helper both groups went through is left out).
    pub short: String,
}

impl DeadlockReport {
    pub fn has_deadlock(&self) -> bool {
        !self.deadlocked.is_empty()
    }
}

fn describe(op: &MsgOpWire, blocked_in: Option<&str>) -> String {
    let call = blocked_in.unwrap_or(match op.class {
        MsgOpClass::PendingSend => "send",
        _ => "recv",
    });
    let peer = if op.peer < 0 {
        "ANY_SOURCE".to_string()
    } else {
        op.peer.to_string()
    };
    let tag = if op.tag < 0 {
        "ANY_TAG".to_string()
    } else {
        op.tag.to_string()
    };
    let dir = match op.class {
        MsgOpClass::PendingSend => "->",
        _ => "<-",
    };
    format!("{call} {dir} {peer} tag {tag} ({})", op.comm)
}

/// The operations a blocked rank is waiting on, with their OR/AND semantics.
fn awaited_ops(q: &MsgQueueWire) -> Vec<&MsgOpWire> {
    let live = |o: &&MsgOpWire| {
        matches!(o.class, MsgOpClass::PendingSend | MsgOpClass::PostedRecv)
            && o.status == MsgOpStatus::Pending
    };
    let explicit: Vec<&MsgOpWire> = q
        .ops
        .iter()
        .filter(live)
        .filter(|o| o.wait != MsgWait::None)
        .collect();
    if !explicit.is_empty() || q.ops.iter().any(|o| o.wait != MsgWait::None) {
        return explicit;
    }
    // No wait semantics (e.g. `mqs` DLL data only): every pending operation counts.
    q.ops.iter().filter(live).collect()
}

/// Blocking collectives (every rank of the communicator must make the same call).
fn is_collective(call: &str) -> bool {
    matches!(
        call,
        "MPI_Barrier"
            | "MPI_Bcast"
            | "MPI_Reduce"
            | "MPI_Allreduce"
            | "MPI_Gather"
            | "MPI_Gatherv"
            | "MPI_Scatter"
            | "MPI_Scatterv"
            | "MPI_Allgather"
            | "MPI_Allgatherv"
            | "MPI_Alltoall"
            | "MPI_Alltoallv"
            | "MPI_Alltoallw"
            | "MPI_Reduce_scatter"
            | "MPI_Reduce_scatter_block"
            | "MPI_Scan"
            | "MPI_Exscan"
    )
}

/// Collectives are only analysed when every communicator the rank knows spans the whole world, so
/// the blocking communicator is unambiguous (a collective on a sub-communicator cannot be told
/// apart from one on the world communicator without reading the call's arguments).
fn world_only(q: &MsgQueueWire, world: u32) -> bool {
    q.comms
        .iter()
        .filter(|c| c.0 != "MPI_COMM_SELF")
        .all(|c| c.1 == i64::from(world))
}

/// Ranks blocked in different world-wide collectives (a classic "someone skipped a collective").
fn collective_mismatch(
    snaps: &BTreeMap<u32, MsgQueueWire>,
    exited: &RankSet,
    world: u32,
) -> Vec<(String, RankSet)> {
    let mut by_call: BTreeMap<String, RankSet> = BTreeMap::new();
    for (r, q) in snaps {
        if exited.contains(*r) || !world_only(q, world) {
            continue;
        }
        if let Some(call) = q.blocked_in.as_deref().filter(|c| is_collective(c)) {
            by_call
                .entry(call.to_string())
                .or_insert_with(RankSet::empty)
                .insert(*r);
        }
    }
    if by_call.len() < 2 {
        return Vec::new();
    }
    by_call.into_iter().collect()
}

/// Compares the collective calls that each rank *made* (`coll_history`, `WI-042`): the same communicator and
/// per-communicator sequence number must name the same call with the same root, predefined datatype and
/// reduction operation. Unlike [`analyze_collective_details`] this finds mismatches that did not hang the job
/// (Open MPI completes a `MPI_Bcast` with disagreeing roots or datatypes when the message is small).
pub fn collective_history_mismatches(snaps: &BTreeMap<u32, MsgQueueWire>) -> Vec<String> {
    use crate::format_rank_ranges;
    // Calls whose datatype and count must agree on every rank (type signature of the data).
    fn same_signature(call: &str) -> bool {
        matches!(
            call,
            "MPI_Bcast"
                | "MPI_Reduce"
                | "MPI_Allreduce"
                | "MPI_Scan"
                | "MPI_Exscan"
                | "MPI_Reduce_scatter_block"
        )
    }
    type Key = (u64, u32);
    let mut by_key: BTreeMap<Key, Vec<(u32, &mpidbg_protocol::CollectiveCallWire)>> =
        BTreeMap::new();
    let mut ambiguous: std::collections::BTreeSet<Key> = std::collections::BTreeSet::new();
    for (&r, q) in snaps {
        let mut seen: std::collections::BTreeSet<Key> = std::collections::BTreeSet::new();
        for c in &q.coll_history {
            let key = (c.comm_id, c.seq);
            // Two communicator objects over the same group share an id: cannot tell them apart.
            if !seen.insert(key) {
                ambiguous.insert(key);
            }
            by_key.entry(key).or_default().push((r, c));
        }
    }
    let mut out: Vec<String> = collective_site_mismatches(snaps)
        .into_iter()
        .map(|f| format!("{SITE_FINDING}{}", f.text))
        .collect();
    for (key, entries) in by_key {
        if ambiguous.contains(&key) || entries.len() < 2 {
            continue;
        }
        let comm = entries
            .first()
            .map(|(_, c)| c.comm.clone())
            .unwrap_or_default();
        let comm = if comm.is_empty() {
            format!("comm {:x}", key.0)
        } else {
            comm
        };
        let describe = |f: &dyn Fn(&mpidbg_protocol::CollectiveCallWire) -> Option<String>| {
            let mut groups: BTreeMap<String, RankSet> = BTreeMap::new();
            for (r, c) in &entries {
                if let Some(v) = f(c) {
                    groups.entry(v).or_default().insert(*r);
                }
            }
            (groups.len() > 1).then(|| {
                groups
                    .iter()
                    .map(|(v, rs)| format!("{}: {v}", format_rank_ranges(rs)))
                    .collect::<Vec<_>>()
                    .join(" vs ")
            })
        };
        if let Some(d) = describe(&|c| Some(c.call.clone())) {
            out.push(format!(
                "collective #{} on {comm}: ranks called different collectives ({d})",
                key.1
            ));
            continue;
        }
        let call = entries[0].1.call.clone();
        // Where each group of ranks made the call (`file.c:LINE`), appended to every finding below.
        let at = describe(&|c| (!c.location.is_empty()).then(|| c.location.clone()))
            .map(|d| format!(" [at {d}]"))
            .or_else(|| {
                entries
                    .iter()
                    .find(|(_, c)| !c.location.is_empty())
                    .map(|(_, c)| format!(" [at {}]", c.location))
            })
            .unwrap_or_default();
        let n_before = out.len();
        if let Some(d) = describe(&|c| (c.root >= 0).then(|| format!("root={}", c.root))) {
            out.push(format!("{call} #{} on {comm}: root mismatch ({d})", key.1));
        }
        if same_signature(&call) {
            if let Some(d) = describe(&|c| {
                (!c.datatype_name.is_empty()).then(|| format!("datatype={}", c.datatype_name))
            }) {
                out.push(format!(
                    "{call} #{} on {comm}: datatype mismatch ({d})",
                    key.1
                ));
            } else if let Some(d) = describe(&|c| {
                (c.count >= 0 && c.datatype_bytes > 0)
                    .then(|| format!("count={} x {}B", c.count, c.datatype_bytes))
            }) {
                out.push(format!("{call} #{} on {comm}: count mismatch ({d})", key.1));
            }
        }
        if let Some(d) = describe(&|c| (!c.op.is_empty()).then(|| format!("op={}", c.op))) {
            out.push(format!(
                "{call} #{} on {comm}: reduction operation mismatch ({d})",
                key.1
            ));
        }
        for f in out.iter_mut().skip(n_before) {
            f.push_str(&at);
        }
    }
    out
}

/// Start of the findings [`collective_history_mismatches`] takes from [`collective_site_mismatches`].
pub const SITE_FINDING: &str = "call-site mismatch: ";

/// Finds ranks that skipped a collective and were matched with the call of another site (`WI-070`).
///
/// Every rank of a communicator makes the same collectives in the same order, so the k-th collective of each rank
/// is the same MPI operation. The tracker records the user-code call chain of each one. Ranks that disagree on the
/// chain at sequence number k are not necessarily wrong (`if (rank == 0) MPI_Bcast(..) else MPI_Bcast(..)` is
/// legal), but when one group's later calls are the other group's calls shifted by `d` places, the first group
/// *skipped* `d` collectives: MPI then matches its next call (here at one site) with the other ranks' earlier call (at
/// another site), the data is combined in the wrong places, and the job hangs or goes wrong further on. That shift
/// is reported with both call chains and the skipped site. Different sites with no shift stay silent.
pub fn collective_site_mismatches(snaps: &BTreeMap<u32, MsgQueueWire>) -> Vec<SiteMismatch> {
    use crate::format_rank_ranges;
    type Rec<'a> = &'a mpidbg_protocol::CollectiveCallWire;
    // Biggest shift looked for, and how many calls after the first one must agree for the shift to count.
    const MAX_SKIP: u32 = 4;
    const CONFIRM: u32 = 4;
    let site = |c: Rec| -> Option<Vec<String>> {
        if !c.path.is_empty() {
            Some(c.path.clone())
        } else if !c.location.is_empty() {
            Some(vec![c.location.clone()])
        } else {
            None
        }
    };
    // `a.c:12 < b.c:30 < b.c:44` prints as `a.c:12 < b.c:30 < 44`: a frame in the file of the one before it is
    // shown by its line only, which keeps the finding inside the digest's line budget.
    let chain = |p: &[String]| {
        let mut prev_file = "";
        let mut out = Vec::new();
        for f in p {
            match f.rsplit_once(':') {
                Some((file, line)) if file == prev_file => out.push(line.to_string()),
                Some((file, _)) => {
                    prev_file = file;
                    out.push(f.clone());
                }
                None => out.push(f.clone()),
            }
        }
        out.join(" < ")
    };

    let mut by_comm: BTreeMap<u64, BTreeMap<u32, BTreeMap<u32, Rec>>> = BTreeMap::new();
    let mut ambiguous: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    for (&r, q) in snaps {
        let mut seen: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for c in &q.coll_history {
            // Two communicator objects over the same group share an id: cannot tell them apart.
            if !seen.insert(c.seq) {
                ambiguous.insert(c.comm_id);
            }
            by_comm
                .entry(c.comm_id)
                .or_default()
                .entry(r)
                .or_default()
                .insert(c.seq, c);
        }
    }
    let mut out = Vec::new();
    for (comm_id, ranks) in &by_comm {
        if ambiguous.contains(comm_id) || ranks.len() < 2 {
            continue;
        }
        let at = |r: u32, s: u32| ranks.get(&r).and_then(|m| m.get(&s)).and_then(|c| site(*c));
        let seqs: std::collections::BTreeSet<u32> =
            ranks.values().flat_map(|m| m.keys().copied()).collect();
        // First sequence number where at least two ranks report different call chains.
        let mut first = None;
        for &s in &seqs {
            let mut groups: BTreeMap<Vec<String>, RankSet> = BTreeMap::new();
            for &r in ranks.keys() {
                if let Some(p) = at(r, s) {
                    groups.entry(p).or_default().insert(r);
                }
            }
            if groups.len() > 1 {
                first = Some((s, groups));
                break;
            }
        }
        let Some((s0, groups)) = first else { continue };
        let mut groups: Vec<(Vec<String>, RankSet)> = groups.into_iter().collect();
        // The biggest group is the reference; ties go to the one holding the lowest rank.
        groups.sort_by_key(|(_, rs)| {
            (
                std::cmp::Reverse(rs.len()),
                rs.iter().next().unwrap_or(u32::MAX),
            )
        });
        let (_, ref_ranks) = groups[0].clone();
        let ra = ref_ranks.iter().next().unwrap_or(0);
        let comm = ranks
            .values()
            .find_map(|m| m.get(&s0))
            .map(|c| c.comm.clone())
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| format!("comm {comm_id:x}"));
        for (_, other_ranks) in groups.iter().skip(1) {
            let rb = other_ranks.iter().next().unwrap_or(0);
            // `skipper` made its calls `d` places earlier in the other rank's sequence: does every call it made
            // from s0 on equal the other rank's call `d` places later?
            let shifted = |skipper: u32, other: u32, d: u32| -> bool {
                let (Some(first), Some(later)) = (at(skipper, s0), at(other, s0 + d)) else {
                    return false;
                };
                if first != later {
                    return false;
                }
                (1..=CONFIRM).all(|t| match (at(skipper, s0 + t), at(other, s0 + d + t)) {
                    (Some(a), Some(b)) => a == b,
                    _ => true,
                })
            };
            let found = (1..=MAX_SKIP).find_map(|d| {
                if shifted(rb, ra, d) {
                    Some((d, true))
                } else if shifted(ra, rb, d) {
                    Some((d, false))
                } else {
                    None
                }
            });
            let Some((d, other_skips)) = found else {
                continue;
            };
            // `skipper` lacks the d calls that `kept` made at s0..s0+d.
            let (skippers, skipper_rank, kept, kept_rank) = if other_skips {
                (other_ranks, rb, &ref_ranks, ra)
            } else {
                (&ref_ranks, ra, other_ranks, rb)
            };
            let skipped_paths: Vec<Vec<String>> =
                (0..d).filter_map(|k| at(kept_rank, s0 + k)).collect();
            let next_path = at(skipper_rank, s0).unwrap_or_default();
            // The frames every chain starts with (the helper that issues the MPI call) say nothing about which
            // call was skipped: the short form leaves them out, but keeps the outermost frame of each chain.
            let all: Vec<&Vec<String>> = skipped_paths
                .iter()
                .chain(std::iter::once(&next_path))
                .collect();
            let min_len = all.iter().map(|p| p.len()).min().unwrap_or(0);
            let mut common = 0;
            while common + 1 < min_len && all.iter().all(|p| p[common] == all[0][common]) {
                common += 1;
            }
            let skipped: Vec<String> = skipped_paths.iter().map(|p| chain(p)).collect();
            let skipped_short: Vec<String> =
                skipped_paths.iter().map(|p| chain(&p[common..])).collect();
            let next = chain(&next_path);
            let next_short = chain(&next_path[common..]);
            let call = ranks
                .get(&kept_rank)
                .and_then(|m| m.get(&s0))
                .map(|c| c.call.clone())
                .unwrap_or_default();
            let what = |sites: &[String]| {
                if d == 1 {
                    format!("the {call} at {}", sites.join("; "))
                } else {
                    format!("{d} collectives (at {})", sites.join("; "))
                }
            };
            let (sk, kp) = (format_rank_ranges(skippers), format_rank_ranges(kept));
            out.push(SiteMismatch {
                text: format!(
                    "collective #{s0} on {comm}: ranks {sk} skipped {} that ranks {kp} made; their next collective, at {next}, was matched with it",
                    what(&skipped)
                ),
                short: format!(
                    "ranks {sk} skipped {}, so their later call at {next_short} was matched with ranks {kp}",
                    what(&skipped_short)
                ),
            });
        }
    }
    out
}

/// Compares point-to-point datatypes between ranks (`WI-042`): the k-th send from rank A to rank B on a
/// communicator and tag matches the k-th receive at B from A with that tag (MPI's non-overtaking rule), and the
/// two must use the same predefined datatype. Receives with `MPI_ANY_SOURCE` or `MPI_ANY_TAG` and ranks whose call
/// ring wrapped are skipped, because the pairing is then not certain.
pub fn p2p_history_mismatches(snaps: &BTreeMap<u32, MsgQueueWire>) -> Vec<String> {
    type Key = (u64, i64, i64, i32); // comm id, sender rank, receiver rank, tag
    type Call<'a> = (u32, &'a mpidbg_protocol::P2pCallWire);
    let mut sends: BTreeMap<Key, Vec<Call>> = BTreeMap::new();
    let mut recvs: BTreeMap<Key, Vec<Call>> = BTreeMap::new();
    for (&r, q) in snaps {
        if q.p2p_total as usize > q.p2p_history.len() {
            continue;
        }
        let me = |comm_id: u64| {
            q.comm_info
                .iter()
                .find(|c| c.id == comm_id)
                .map(|c| c.local_rank)
        };
        for c in &q.p2p_history {
            let Some(my) = me(c.comm_id) else { continue };
            if c.send {
                sends
                    .entry((c.comm_id, my, i64::from(c.peer), c.tag))
                    .or_default()
                    .push((r, c));
            } else if c.peer >= 0 && c.tag >= 0 {
                recvs
                    .entry((c.comm_id, i64::from(c.peer), my, c.tag))
                    .or_default()
                    .push((r, c));
            }
        }
    }
    let mut out = Vec::new();
    for (key, rv) in &recvs {
        let Some(sv) = sends.get(key) else { continue };
        for (k, ((sr, s), (rr, r))) in sv.iter().zip(rv.iter()).enumerate() {
            if s.datatype_name.is_empty()
                || r.datatype_name.is_empty()
                || s.datatype_name == r.datatype_name
            {
                continue;
            }
            let at = |c: &mpidbg_protocol::P2pCallWire| {
                if c.location.is_empty() {
                    String::new()
                } else {
                    format!(" at {}", c.location)
                }
            };
            out.push(format!(
                "point-to-point datatype mismatch (tag {}, message #{}): rank {sr} sent {} x {}{} but rank {rr} received {} x {}{}",
                key.3,
                k + 1,
                s.count,
                s.datatype_name,
                at(s),
                r.count,
                r.datatype_name,
                at(r),
            ));
            break; // one finding per channel
        }
    }
    out
}

/// Start of the findings [`collective_history_mismatches`]' caller takes from [`wrong_round_matches`].
pub const ROUND_FINDING: &str = "wrong-round match: ";

/// Finds a message that was received in an earlier round than the one its sender posted it in (`WI-062`).
///
/// The tracker stamps every point-to-point call with the *epoch* of its rank: the number of collectives it had
/// completed (a blocking one when it returned, a nonblocking one when a test or wait saw it finish). The k-th send
/// from A to B with a tag matches the k-th receive at B from A with that tag, so the two can be paired afterwards.
/// A message sent in a later epoch than the receiver had reached is no error by itself (a message sent after an
/// `MPI_Ibarrier` finished, received before the receiver saw it finish, is how split-phase code works). What is
/// wrong is a tag that carries the messages of *several* epochs and has such a pair: the sender's next round
/// overtook the receiver's current one and was matched in it. That is the nonblocking-consensus (NBX) bug where
/// every round uses one tag. Receives with `MPI_ANY_SOURCE` or `MPI_ANY_TAG` use the source and tag they matched;
/// ranks whose call ring wrapped are skipped, because the pairing is then not certain.
pub fn wrong_round_matches(snaps: &BTreeMap<u32, MsgQueueWire>) -> Vec<String> {
    type Key = (u64, i64, i64, i32); // comm id, sender rank, receiver rank, tag
    type Call<'a> = (u32, &'a mpidbg_protocol::P2pCallWire);
    let mut sends: BTreeMap<Key, Vec<Call>> = BTreeMap::new();
    let mut recvs: BTreeMap<Key, Vec<Call>> = BTreeMap::new();
    let mut comm_names: BTreeMap<u64, String> = BTreeMap::new();
    for (&r, q) in snaps {
        if q.p2p_total as usize > q.p2p_history.len() {
            continue;
        }
        for ci in &q.comm_info {
            comm_names.entry(ci.id).or_insert_with(|| ci.name.clone());
        }
        let me = |comm_id: u64| {
            q.comm_info
                .iter()
                .find(|c| c.id == comm_id)
                .map(|c| c.local_rank)
        };
        for c in &q.p2p_history {
            let Some(my) = me(c.comm_id) else { continue };
            if c.send {
                if c.peer >= 0 && c.tag >= 0 {
                    sends
                        .entry((c.comm_id, my, i64::from(c.peer), c.tag))
                        .or_default()
                        .push((r, c));
                }
            } else {
                let src = c.matched_src.unwrap_or(c.peer);
                let tag = c.matched_tag.unwrap_or(c.tag);
                if src >= 0 && tag >= 0 {
                    recvs
                        .entry((c.comm_id, i64::from(src), my, tag))
                        .or_default()
                        .push((r, c));
                }
            }
        }
    }
    // One finding per (tag, send site, receive site); the channels it covers are counted.
    type Group = (i32, String, String);
    let mut groups: BTreeMap<Group, (usize, String)> = BTreeMap::new();
    for (key, rv) in &recvs {
        let Some(sv) = sends.get(key) else { continue };
        let mut epochs: Vec<u32> = sv.iter().map(|(_, s)| s.epoch).collect();
        epochs.sort_unstable();
        epochs.dedup();
        if epochs.len() < 2 {
            continue;
        }
        let Some((k, ((sr, s), (rr, r)))) = sv
            .iter()
            .zip(rv.iter())
            .enumerate()
            .find(|(_, ((_, s), (_, r)))| s.epoch > r.epoch)
        else {
            continue;
        };
        let comm = comm_names
            .get(&key.0)
            .filter(|n| !n.is_empty() && n.as_str() != "MPI_COMM_WORLD")
            .map(|n| format!(" on {n}"))
            .unwrap_or_default();
        let at = |c: &mpidbg_protocol::P2pCallWire| {
            if c.location.is_empty() {
                String::new()
            } else {
                format!(" at {}", c.location)
            }
        };
        let text = format!(
            "tag {}{comm}: rank {sr}'s message #{} (sent{} after {} collective(s)) was received by rank {rr}{} after only {}: the next round was matched in this one (tag used in epochs {})",
            key.3,
            k + 1,
            at(s),
            s.epoch,
            at(r),
            r.epoch,
            // a long run of epochs (one per round) would push the finding over the digest's line budget
            if epochs.len() <= 4 {
                epochs
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            } else {
                format!(
                    "{}, {}, {} ... {}; {} in all",
                    epochs[0],
                    epochs[1],
                    epochs[2],
                    epochs[epochs.len() - 1],
                    epochs.len()
                )
            },
        );
        let g = (key.3, s.location.clone(), r.location.clone());
        let e = groups.entry(g).or_insert((0, text));
        e.0 += 1;
    }
    groups
        .into_values()
        .map(|(n, text)| {
            if n > 1 {
                format!("{text} ({n} channels)")
            } else {
                text
            }
        })
        .collect()
}

/// Inspects `active_collective` records across `snaps` (`WI-033`) to detect:
/// 1. Parameter mismatches (`root`, `datatype_bytes`, `count`) among ranks in the same collective.
/// 2. Incomplete collectives (a subset of communicator ranks waiting while others have not entered).
fn analyze_collective_details(
    snaps: &BTreeMap<u32, MsgQueueWire>,
    exited: &RankSet,
    world: u32,
) -> (Vec<String>, Vec<String>, RankSet) {
    use crate::format_rank_ranges;

    let mut param_mismatches = Vec::new();
    let mut incomplete = Vec::new();
    let mut param_deadlocked = RankSet::empty();

    // Group active collectives by `(comm_id, comm_name, comm_size, call)`.
    type GroupKey = (u64, String, i64, String);
    let mut groups: BTreeMap<GroupKey, Vec<(u32, &mpidbg_protocol::CollectiveCallWire)>> =
        BTreeMap::new();
    for (&r, q) in snaps {
        if exited.contains(r) {
            continue;
        }
        if let Some(c) = &q.active_collective {
            groups
                .entry((c.comm_id, c.comm.clone(), c.comm_size, c.call.clone()))
                .or_default()
                .push((r, c));
        }
    }

    for ((comm_id, comm_name, comm_size, call), entries) in groups {
        let mut arrived = RankSet::empty();
        let mut by_root: BTreeMap<i32, RankSet> = BTreeMap::new();
        let mut by_dtsz: BTreeMap<i64, RankSet> = BTreeMap::new();
        let mut by_count: BTreeMap<i64, RankSet> = BTreeMap::new();

        for (r, c) in &entries {
            arrived.insert(*r);
            if c.root >= 0 {
                by_root.entry(c.root).or_default().insert(*r);
            }
            if c.datatype_bytes > 0 {
                by_dtsz.entry(c.datatype_bytes).or_default().insert(*r);
            }
            if c.count >= 0 {
                by_count.entry(c.count).or_default().insert(*r);
            }
        }

        if by_root.len() > 1 {
            let desc: Vec<String> = by_root
                .iter()
                .map(|(rt, rs)| format!("{}: root={rt}", format_rank_ranges(rs)))
                .collect();
            param_mismatches.push(format!(
                "{call} on {comm_name}: root mismatch ({})",
                desc.join(" vs ")
            ));
            param_deadlocked.union_assign(&arrived);
        }
        if by_dtsz.len() > 1 {
            let desc: Vec<String> = by_dtsz
                .iter()
                .map(|(sz, rs)| format!("{}: datatype_size={sz}B", format_rank_ranges(rs)))
                .collect();
            param_mismatches.push(format!(
                "{call} on {comm_name}: datatype size mismatch ({})",
                desc.join(" vs ")
            ));
            param_deadlocked.union_assign(&arrived);
        }
        if by_count.len() > 1 {
            let desc: Vec<String> = by_count
                .iter()
                .map(|(cnt, rs)| format!("{}: count={cnt}", format_rank_ranges(rs)))
                .collect();
            param_mismatches.push(format!(
                "{call} on {comm_name}: count mismatch ({})",
                desc.join(" vs ")
            ));
            param_deadlocked.union_assign(&arrived);
        }

        // Determine expected member ranks of this communicator.
        let mut expected_members = RankSet::empty();
        if comm_name == "MPI_COMM_WORLD" || comm_size == i64::from(world) {
            expected_members = RankSet::from_range(0, world.saturating_sub(1));
        } else {
            for (&r, q) in snaps {
                if q.comms.iter().any(|c| c.2 == comm_id)
                    || q.comm_info.iter().any(|ci| ci.id == comm_id)
                {
                    expected_members.insert(r);
                }
            }
        }
        let missing = expected_members.difference(&arrived);
        if !missing.is_empty() && !arrived.is_empty() {
            let seq = entries.first().map(|(_, c)| c.seq).unwrap_or(0);
            let seq_tag = if seq > 0 {
                format!(" (seq #{seq})")
            } else {
                String::new()
            };
            incomplete.push(format!(
                "{call} on {comm_name}{seq_tag}: waiting ranks {} ({}/{}); missing ranks {}",
                format_rank_ranges(&arrived),
                arrived.len(),
                expected_members.len(),
                format_rank_ranges(&missing)
            ));
        }
    }

    (param_mismatches, incomplete, param_deadlocked)
}

/// Note appended to a receive's wait reason when the peer's message exists with another tag.
fn tag_mismatch_hint(q: &MsgQueueWire, o: &MsgOpWire) -> String {
    if o.class != MsgOpClass::PostedRecv {
        return String::new();
    }
    let other: Vec<String> = q
        .ops
        .iter()
        .filter(|u| {
            u.class == MsgOpClass::Unexpected
                && u.comm_id == o.comm_id
                && (o.peer < 0 || u.peer == o.peer)
                && o.tag >= 0
                && u.tag != o.tag
        })
        .map(|u| format!("tag {}", u.tag))
        .collect();
    if other.is_empty() {
        String::new()
    } else {
        format!(
            " [unmatched message(s) from rank {} queued with {}: tag mismatch?]",
            if o.peer < 0 {
                "ANY".to_string()
            } else {
                o.peer.to_string()
            },
            other.join(", ")
        )
    }
}

/// Wait condition: AND over clauses, each `(peers, reason)` an OR over `peers`.
type Clauses = Vec<(Vec<u32>, String)>;

/// `op` (awaited by `rank`) already has its counterpart queued at the peer, so completing it only
/// needs MPI progress, not another action by the peer.
fn counterpart_queued(rank: u32, op: &MsgOpWire, snaps: &BTreeMap<u32, MsgQueueWire>) -> bool {
    let tag_ok = |a: i64, b: i64| a < 0 || b < 0 || a == b;
    let me = i64::from(rank);
    match op.class {
        MsgOpClass::PendingSend if op.peer >= 0 => snaps.get(&(op.peer as u32)).is_some_and(|q| {
            q.ops.iter().any(|o| {
                o.class == MsgOpClass::PostedRecv
                    && o.status != MsgOpStatus::Complete
                    && o.comm_id == op.comm_id
                    && (o.peer < 0 || o.peer == me)
                    && tag_ok(o.tag, op.tag)
            })
        }),
        MsgOpClass::PostedRecv => snaps.iter().any(|(r, q)| {
            (op.peer < 0 || i64::from(*r) == op.peer)
                && *r != rank
                && q.ops.iter().any(|o| {
                    o.class == MsgOpClass::PendingSend
                        && o.status != MsgOpStatus::Complete
                        && o.comm_id == op.comm_id
                        && o.peer == me
                        && tag_ok(o.tag, op.tag)
                })
        }),
        _ => false,
    }
}

fn wait_clauses(
    rank: u32,
    q: &MsgQueueWire,
    world: u32,
    snaps: &BTreeMap<u32, MsgQueueWire>,
) -> Option<Clauses> {
    let call = q.blocked_in.as_deref()?;
    if is_collective(call) && world_only(q, world) {
        // Waits for every other rank to enter the same collective.
        let clauses: Clauses = (0..world)
            .filter(|p| *p != rank)
            .filter(|p| snaps.get(p).and_then(|o| o.blocked_in.as_deref()) != Some(call))
            .map(|p| (vec![p], format!("{call}: rank {p} has not entered it")))
            .collect();
        return (!clauses.is_empty()).then_some(clauses);
    }
    let ops: Vec<&MsgOpWire> = awaited_ops(q)
        .into_iter()
        .filter(|o| !counterpart_queued(rank, o, snaps))
        .collect();
    if ops.is_empty() {
        return None;
    }
    let peers_of = |o: &MsgOpWire| -> Option<Vec<u32>> {
        if o.peer >= 0 {
            return Some(vec![o.peer as u32]);
        }
        // Wildcard: only expandable on a communicator spanning the whole world.
        let comm_size = q.comms.iter().find(|c| c.2 == o.comm_id).map(|c| c.1);
        (comm_size == Some(i64::from(world)) || o.comm == "MPI_COMM_WORLD")
            .then(|| (0..world).filter(|r| *r != rank).collect())
    };
    let mut clauses = Clauses::new();
    let mut any_union: (BTreeSet<u32>, Vec<String>) = Default::default();
    for o in ops {
        let peers = peers_of(o)?;
        let why = format!(
            "{}{}",
            describe(o, q.blocked_in.as_deref()),
            tag_mismatch_hint(q, o)
        );
        if o.wait == MsgWait::Any {
            any_union.0.extend(peers);
            any_union.1.push(why);
        } else {
            clauses.push((peers, why));
        }
    }
    if !any_union.0.is_empty() {
        clauses.push((any_union.0.into_iter().collect(), any_union.1.join(" | ")));
    }
    Some(clauses)
}

/// Adds `Unexpected` entries derived from the `PMPI` tracker's per-channel counters: messages a
/// sender initiated that the receiver has neither received nor posted a matching receive for.
pub fn derive_unexpected(snaps: &mut BTreeMap<u32, MsgQueueWire>) {
    let mut received: HashMap<(u32, u64, u32, i64), (u64, u64)> = HashMap::new();
    for (r, q) in snaps.iter() {
        for c in &q.received {
            let e = received.entry((*r, c.comm_id, c.peer, c.tag)).or_default();
            e.0 += c.count;
            e.1 += c.bytes;
        }
    }
    let mut add: Vec<(u32, MsgOpWire)> = Vec::new();
    for (s, q) in snaps.iter() {
        for c in &q.sent {
            let Some(dst) = snaps.get(&c.peer) else {
                continue;
            };
            // Only receivers with their own counters can be compared.
            if !dst.sources.iter().any(|x| x.contains("PMPI")) {
                continue;
            }
            let (rc, rb) = received
                .get(&(c.peer, c.comm_id, *s, c.tag))
                .copied()
                .unwrap_or_default();
            let mut pending = c.count.saturating_sub(rc);
            if pending == 0 {
                continue;
            }
            // In-flight messages a posted receive will match are not "unexpected".
            let posted = dst
                .ops
                .iter()
                .filter(|o| {
                    o.class == MsgOpClass::PostedRecv
                        && o.comm_id == c.comm_id
                        && (o.peer < 0 || o.peer == i64::from(*s))
                        && (o.tag < 0 || o.tag == c.tag)
                })
                .count() as u64;
            pending = pending.saturating_sub(posted);
            if pending == 0 {
                continue;
            }
            let avg = c.bytes.saturating_sub(rb) / (c.count.saturating_sub(rc)).max(1);
            add.push((
                c.peer,
                MsgOpWire {
                    class: MsgOpClass::Unexpected,
                    status: MsgOpStatus::Pending,
                    comm: c.comm.clone(),
                    comm_id: c.comm_id,
                    peer: i64::from(*s),
                    peer_local: -1,
                    tag: c.tag,
                    bytes: (avg * pending) as i64,
                    count: pending,
                    wait: MsgWait::None,
                    detail: "sent, not yet matched by a receive".into(),
                },
            ));
        }
    }
    for (r, op) in add {
        if let Some(q) = snaps.get_mut(&r) {
            if !q.ops.contains(&op) {
                q.ops.push(op);
            }
        }
    }
}

/// Tarjan's strongly connected components (iterative-friendly sizes: ranks of one job).
fn tarjan(nodes: &[u32], adj: &BTreeMap<u32, Vec<u32>>) -> Vec<Vec<u32>> {
    struct St<'a> {
        adj: &'a BTreeMap<u32, Vec<u32>>,
        index: HashMap<u32, usize>,
        low: HashMap<u32, usize>,
        on: BTreeSet<u32>,
        stack: Vec<u32>,
        next: usize,
        out: Vec<Vec<u32>>,
    }
    fn visit(v: u32, s: &mut St<'_>) {
        s.index.insert(v, s.next);
        s.low.insert(v, s.next);
        s.next += 1;
        s.stack.push(v);
        s.on.insert(v);
        let succ = s.adj.get(&v).cloned().unwrap_or_default();
        for w in succ {
            if !s.index.contains_key(&w) {
                visit(w, s);
                let lw = s.low[&w];
                let lv = s.low.get_mut(&v).unwrap();
                *lv = (*lv).min(lw);
            } else if s.on.contains(&w) {
                let iw = s.index[&w];
                let lv = s.low.get_mut(&v).unwrap();
                *lv = (*lv).min(iw);
            }
        }
        if s.low[&v] == s.index[&v] {
            let mut comp = Vec::new();
            while let Some(w) = s.stack.pop() {
                s.on.remove(&w);
                comp.push(w);
                if w == v {
                    break;
                }
            }
            comp.sort_unstable();
            s.out.push(comp);
        }
    }
    let mut s = St {
        adj,
        index: HashMap::new(),
        low: HashMap::new(),
        on: BTreeSet::new(),
        stack: Vec::new(),
        next: 0,
        out: Vec::new(),
    };
    for &n in nodes {
        if !s.index.contains_key(&n) {
            visit(n, &mut s);
        }
    }
    s.out
}

/// A closed walk through `comp` starting at its smallest rank (ring order for ring deadlocks).
fn cycle_path(comp: &[u32], adj: &BTreeMap<u32, Vec<u32>>) -> Vec<u32> {
    let set: BTreeSet<u32> = comp.iter().copied().collect();
    let start = comp[0];
    // DFS for the longest simple cycle back to `start` (components are small in practice; cap work).
    let mut best: Vec<u32> = Vec::new();
    let mut path = vec![start];
    let mut seen: BTreeSet<u32> = [start].into();
    let mut budget = 20_000usize;
    #[allow(clippy::too_many_arguments)] // recursion state, kept as plain parameters
    fn dfs(
        v: u32,
        start: u32,
        set: &BTreeSet<u32>,
        adj: &BTreeMap<u32, Vec<u32>>,
        path: &mut Vec<u32>,
        seen: &mut BTreeSet<u32>,
        best: &mut Vec<u32>,
        budget: &mut usize,
    ) {
        if *budget == 0 || best.len() == set.len() {
            return;
        }
        *budget -= 1;
        for &w in adj.get(&v).map(|v| v.as_slice()).unwrap_or(&[]) {
            if w == start && path.len() > best.len() {
                *best = path.clone();
            } else if set.contains(&w) && !seen.contains(&w) {
                seen.insert(w);
                path.push(w);
                dfs(w, start, set, adj, path, seen, best, budget);
                path.pop();
                seen.remove(&w);
            }
        }
    }
    dfs(
        start,
        start,
        &set,
        adj,
        &mut path,
        &mut seen,
        &mut best,
        &mut budget,
    );
    best
}

/// Runs the wait-for analysis over per-rank snapshots. `exited` ranks can never satisfy a wait;
/// ranks without a snapshot or without a known wait condition are assumed able to progress.
pub fn analyze_deadlock(
    snaps: &BTreeMap<u32, MsgQueueWire>,
    exited: &RankSet,
    world_size: u32,
) -> DeadlockReport {
    let mut cond: BTreeMap<u32, Clauses> = BTreeMap::new();
    for (r, q) in snaps {
        if exited.contains(*r) {
            continue;
        }
        let world = q.world_size.unwrap_or(world_size).max(world_size);
        if let Some(c) = wait_clauses(*r, q, world, snaps) {
            cond.insert(*r, c);
        }
    }
    let blocked: BTreeSet<u32> = cond.keys().copied().collect();
    let mut free: BTreeSet<u32> = BTreeSet::new();
    let can_act = |p: u32, free: &BTreeSet<u32>| -> bool {
        !exited.contains(p) && (!blocked.contains(&p) || free.contains(&p))
    };
    loop {
        let mut changed = false;
        for (r, clauses) in &cond {
            if free.contains(r) {
                continue;
            }
            if clauses
                .iter()
                .all(|(peers, _)| peers.iter().any(|p| can_act(*p, &free)))
            {
                free.insert(*r);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let dead: Vec<u32> = blocked
        .iter()
        .filter(|r| !free.contains(r))
        .copied()
        .collect();
    let dead_set: BTreeSet<u32> = dead.iter().copied().collect();

    // Edges among deadlocked ranks (each clause's peers that are themselves stuck).
    // Receive waits are unambiguous ("needs a message from p"); a pending eager send may already
    // be buffered, so cycle rendering follows receive edges first.
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut reason: HashMap<(u32, u32), String> = HashMap::new();
    for r in &dead {
        for (peers, why) in &cond[r] {
            let is_recv = why.contains(" <- ");
            for p in peers {
                if dead_set.contains(p) {
                    adj.entry(*r).or_default().push(*p);
                    let e = reason.entry((*r, *p)).or_insert_with(|| why.clone());
                    if is_recv && !e.contains(" <- ") {
                        *e = why.clone();
                    }
                }
            }
        }
        if let Some(v) = adj.get_mut(r) {
            v.sort_unstable();
            v.dedup();
            v.sort_by_key(|p| (!reason[&(*r, *p)].contains(" <- "), *p));
        }
    }

    let (collective_param_mismatches, incomplete_collectives, param_deadlocked) =
        analyze_collective_details(snaps, exited, world_size);
    let mut deadlocked_all = RankSet::from_iter(dead.iter().copied());
    deadlocked_all.union_assign(&param_deadlocked);

    let mut report = DeadlockReport {
        blocked: RankSet::from_iter(blocked.iter().copied()),
        deadlocked: deadlocked_all,
        mismatched_collectives: collective_mismatch(snaps, exited, world_size),
        collective_param_mismatches,
        incomplete_collectives,
        collective_site_mismatches: collective_site_mismatches(snaps),
        ..Default::default()
    };
    let mut in_cycle: BTreeSet<u32> = BTreeSet::new();
    let mut comps = tarjan(&dead, &adj);
    comps.sort();
    for comp in comps {
        let self_loop = comp.len() == 1 && adj.get(&comp[0]).is_some_and(|v| v.contains(&comp[0]));
        if comp.len() < 2 && !self_loop {
            continue;
        }
        let path = cycle_path(&comp, &adj);
        if path.is_empty() {
            continue;
        }
        in_cycle.extend(comp.iter().copied());
        let edges = path
            .iter()
            .enumerate()
            .map(|(i, &from)| {
                let to = path[(i + 1) % path.len()];
                WaitEdge {
                    from,
                    to,
                    reason: reason.get(&(from, to)).cloned().unwrap_or_default(),
                }
            })
            .collect();
        report.cycles.push(edges);
    }
    for r in &dead {
        if in_cycle.contains(r) {
            continue;
        }
        let gone: Vec<u32> = cond[r]
            .iter()
            .flat_map(|(p, _)| p.iter().copied())
            .filter(|p| exited.contains(*p))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !gone.is_empty() {
            report.waits_on_exited.push((*r, gone));
        } else {
            report
                .dependents
                .push((*r, adj.get(r).cloned().unwrap_or_default()));
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpidbg_protocol::MsgChannelWire;

    fn op(class: MsgOpClass, peer: i64, tag: i64, wait: MsgWait) -> MsgOpWire {
        MsgOpWire {
            class,
            status: MsgOpStatus::Pending,
            comm: "MPI_COMM_WORLD".into(),
            comm_id: 0,
            peer,
            peer_local: peer,
            tag,
            bytes: 4,
            count: 1,
            wait,
            detail: String::new(),
        }
    }

    fn blocked(call: &str, ops: Vec<MsgOpWire>) -> MsgQueueWire {
        MsgQueueWire {
            sources: vec!["test".into()],
            blocked_in: Some(call.into()),
            comms: vec![("MPI_COMM_WORLD".into(), 4, 0)],
            ops,
            ..Default::default()
        }
    }

    fn coll(call: &str) -> MsgQueueWire {
        MsgQueueWire {
            sources: vec!["test".into()],
            blocked_in: Some(call.into()),
            comms: vec![("MPI_COMM_WORLD".into(), 4, 0)],
            ..Default::default()
        }
    }

    #[test]
    fn all_ranks_in_the_same_barrier_is_not_a_deadlock() {
        let s: BTreeMap<u32, MsgQueueWire> = (0..4).map(|r| (r, coll("MPI_Barrier"))).collect();
        let r = analyze_deadlock(&s, &RankSet::empty(), 4);
        assert!(
            !r.has_deadlock() && r.mismatched_collectives.is_empty(),
            "{r:?}"
        );
    }

    #[test]
    fn barrier_waiting_for_a_computing_rank_is_not_a_deadlock() {
        let mut s: BTreeMap<u32, MsgQueueWire> = (0..3).map(|r| (r, coll("MPI_Barrier"))).collect();
        s.insert(3, MsgQueueWire::default());
        assert!(!analyze_deadlock(&s, &RankSet::empty(), 4).has_deadlock());
    }

    #[test]
    fn mismatched_collectives_are_reported_and_deadlock() {
        let mut s: BTreeMap<u32, MsgQueueWire> =
            (0..3).map(|r| (r, coll("MPI_Allreduce"))).collect();
        s.insert(3, coll("MPI_Barrier"));
        let r = analyze_deadlock(&s, &RankSet::empty(), 4);
        assert_eq!(r.deadlocked.len(), 4);
        assert_eq!(
            r.mismatched_collectives,
            vec![
                ("MPI_Allreduce".to_string(), RankSet::from_iter([0, 1, 2])),
                ("MPI_Barrier".to_string(), RankSet::from_iter([3]))
            ]
        );
    }

    #[test]
    fn subcommunicator_collectives_are_not_analysed() {
        let mut s: BTreeMap<u32, MsgQueueWire> = BTreeMap::new();
        for r in 0..2 {
            let mut q = coll("MPI_Barrier");
            q.comms.push(("half".into(), 2, 5));
            s.insert(r, q);
        }
        s.insert(2, coll("MPI_Recv"));
        s.insert(3, coll("MPI_Recv"));
        assert!(!analyze_deadlock(&s, &RankSet::empty(), 4).has_deadlock());
    }

    #[test]
    fn receive_with_wrong_tag_cycles_with_a_barrier_and_hints_the_tag() {
        let mut s: BTreeMap<u32, MsgQueueWire> = BTreeMap::new();
        for r in [0, 2, 3] {
            s.insert(r, coll("MPI_Barrier"));
        }
        let mut q1 = blocked(
            "MPI_Recv",
            vec![op(MsgOpClass::PostedRecv, 0, 9, MsgWait::All)],
        );
        q1.comms = vec![("MPI_COMM_WORLD".into(), 4, 0)];
        let mut un = op(MsgOpClass::Unexpected, 0, 7, MsgWait::None);
        un.status = MsgOpStatus::Pending;
        q1.ops.push(un);
        s.insert(1, q1);
        let r = analyze_deadlock(&s, &RankSet::empty(), 4);
        assert!(r.has_deadlock(), "{r:?}");
        let reasons: Vec<&str> = r
            .cycles
            .iter()
            .flatten()
            .map(|e| e.reason.as_str())
            .collect();
        assert!(
            reasons
                .iter()
                .any(|x| x.contains("tag 9") && x.contains("tag mismatch")),
            "{reasons:?}"
        );
    }

    #[test]
    fn detects_two_rank_recv_recv_cycle() {
        let mut s = BTreeMap::new();
        s.insert(
            0,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 1, 5, MsgWait::All)],
            ),
        );
        s.insert(
            1,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 0, 5, MsgWait::All)],
            ),
        );
        let r = analyze_deadlock(&s, &RankSet::empty(), 2);
        assert_eq!(r.deadlocked, RankSet::from_iter([0, 1]));
        assert_eq!(r.cycles.len(), 1);
        let c = &r.cycles[0];
        assert_eq!((c[0].from, c[0].to, c[1].from, c[1].to), (0, 1, 1, 0));
        assert!(
            c[0].reason.contains("MPI_Recv <- 1 tag 5"),
            "{}",
            c[0].reason
        );
    }

    #[test]
    fn detects_n_rank_ssend_ring_from_dll_data_without_wait_flags() {
        let n = 8u32;
        let mut s = BTreeMap::new();
        for r in 0..n {
            s.insert(
                r,
                blocked(
                    "MPI_Ssend",
                    vec![op(
                        MsgOpClass::PendingSend,
                        i64::from((r + 1) % n),
                        77,
                        MsgWait::None,
                    )],
                ),
            );
        }
        let rep = analyze_deadlock(&s, &RankSet::empty(), n);
        assert_eq!(rep.deadlocked.len(), 8);
        assert_eq!(rep.cycles.len(), 1);
        let ring: Vec<u32> = rep.cycles[0].iter().map(|e| e.from).collect();
        assert_eq!(ring, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn any_source_wait_is_satisfiable_by_a_running_rank() {
        let mut s = BTreeMap::new();
        s.insert(
            0,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, -1, 1, MsgWait::All)],
            ),
        );
        s.insert(
            1,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 0, 1, MsgWait::All)],
            ),
        );
        s.insert(2, MsgQueueWire::default()); // computing, not blocked
        let r = analyze_deadlock(&s, &RankSet::empty(), 3);
        assert!(!r.has_deadlock(), "{r:?}");
        // ...but not once rank 2 is blocked on rank 1 as well.
        s.insert(
            2,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 1, 1, MsgWait::All)],
            ),
        );
        let r = analyze_deadlock(&s, &RankSet::empty(), 3);
        assert_eq!(r.deadlocked.len(), 3);
    }

    #[test]
    fn matched_pairs_and_preposted_irecvs_do_not_create_edges() {
        let mut s = BTreeMap::new();
        // 0 waits on its Isend to 1 while 1 waits on the matching Irecv: only progress is needed.
        s.insert(
            0,
            blocked(
                "MPI_Wait",
                vec![op(MsgOpClass::PendingSend, 1, 0, MsgWait::All)],
            ),
        );
        s.insert(
            1,
            blocked(
                "MPI_Wait",
                vec![op(MsgOpClass::PostedRecv, 0, 0, MsgWait::All)],
            ),
        );
        assert!(!analyze_deadlock(&s, &RankSet::empty(), 2).has_deadlock());
        // Tag mismatch (sends tag 0, receives tag 9) is a real deadlock.
        s.insert(
            1,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 0, 9, MsgWait::All)],
            ),
        );
        let r = analyze_deadlock(&s, &RankSet::empty(), 2);
        assert_eq!(r.cycles.len(), 1, "{r:?}");
        // A pre-posted Irecv that nobody waits on never blocks its rank (tracker data with an
        // explicit wait elsewhere, e.g. rank 0 is in a barrier whose only awaited op completed).
        let mut q0 = blocked(
            "MPI_Barrier",
            vec![op(MsgOpClass::PostedRecv, 1, 9, MsgWait::None)],
        );
        let mut done = op(MsgOpClass::PendingSend, 1, 3, MsgWait::All);
        done.status = MsgOpStatus::Complete;
        q0.ops.push(done);
        s.insert(0, q0);
        s.insert(1, MsgQueueWire::default());
        assert!(!analyze_deadlock(&s, &RankSet::empty(), 2).has_deadlock());
    }

    #[test]
    fn waits_on_exited_rank_and_dependents_are_reported() {
        let mut s = BTreeMap::new();
        s.insert(
            0,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 3, 0, MsgWait::All)],
            ),
        );
        s.insert(
            1,
            blocked(
                "MPI_Recv",
                vec![op(MsgOpClass::PostedRecv, 0, 0, MsgWait::All)],
            ),
        );
        let r = analyze_deadlock(&s, &RankSet::singleton(3), 4);
        assert_eq!(r.deadlocked, RankSet::from_iter([0, 1]));
        assert!(r.cycles.is_empty());
        assert_eq!(r.waits_on_exited, vec![(0, vec![3])]);
        assert_eq!(r.dependents, vec![(1, vec![0])]);
    }

    #[test]
    fn derives_unexpected_messages_from_tracker_counters() {
        let ch = |peer: u32, tag: i64, count: u64| MsgChannelWire {
            comm_id: 7,
            comm: "MPI_COMM_WORLD".into(),
            peer,
            tag,
            count,
            bytes: count * 8,
        };
        let mut s = BTreeMap::new();
        let mut q0 = MsgQueueWire {
            sources: vec!["PMPI tracker".into()],
            ..Default::default()
        };
        q0.sent = vec![ch(1, 6, 2), ch(1, 5, 1)];
        let mut q1 = MsgQueueWire {
            sources: vec!["PMPI tracker".into()],
            ..Default::default()
        };
        q1.received = vec![ch(0, 5, 1)];
        q1.ops.push(MsgOpWire {
            comm_id: 7,
            ..op(MsgOpClass::PostedRecv, 0, 5, MsgWait::All)
        });
        s.insert(0, q0);
        s.insert(1, q1);
        derive_unexpected(&mut s);
        let unexpected: Vec<_> = s[&1]
            .ops
            .iter()
            .filter(|o| o.class == MsgOpClass::Unexpected)
            .collect();
        assert_eq!(unexpected.len(), 1);
        assert_eq!(
            (
                unexpected[0].peer,
                unexpected[0].tag,
                unexpected[0].count,
                unexpected[0].bytes
            ),
            (0, 6, 2, 16)
        );
    }

    #[test]
    fn detects_collective_parameter_mismatches_and_incomplete_collectives() {
        use mpidbg_protocol::CollectiveCallWire;
        let mut s = BTreeMap::new();
        for r in 0..3u32 {
            let mut q = coll("MPI_File_write_at_all");
            q.active_collective = Some(CollectiveCallWire {
                call: "MPI_File_write_at_all".into(),
                comm: "MPI_COMM_WORLD".into(),
                comm_id: 1,
                comm_size: 4,
                root: -1,
                datatype_bytes: if r == 2 { 4 } else { 8 },
                count: 100,
                seq: 2,
                ..Default::default()
            });
            s.insert(r, q);
        }
        s.insert(3, MsgQueueWire::default());
        let rep = analyze_deadlock(&s, &RankSet::empty(), 4);
        assert!(rep.has_deadlock());
        assert_eq!(rep.collective_param_mismatches.len(), 1);
        assert!(
            rep.collective_param_mismatches[0].contains(
                "datatype size mismatch ([2]: datatype_size=4B vs [0-1]: datatype_size=8B)"
            ),
            "{:?}",
            rep.collective_param_mismatches
        );
        assert_eq!(rep.incomplete_collectives.len(), 1);
        assert!(
            rep.incomplete_collectives[0].contains("waiting ranks [0-2] (3/4); missing ranks [3]"),
            "{:?}",
            rep.incomplete_collectives
        );
    }

    fn hist(
        call: &str,
        seq: u32,
        root: i32,
        dt: &str,
        op: &str,
        count: i64,
    ) -> mpidbg_protocol::CollectiveCallWire {
        mpidbg_protocol::CollectiveCallWire {
            call: call.into(),
            comm: "MPI_COMM_WORLD".into(),
            comm_id: 7,
            comm_size: 2,
            root,
            datatype_bytes: if dt.is_empty() { -1 } else { 4 },
            count,
            seq,
            datatype_name: dt.into(),
            op: op.into(),
            location: String::new(),
            path: Vec::new(),
        }
    }

    fn with_history(
        h: Vec<Vec<mpidbg_protocol::CollectiveCallWire>>,
    ) -> BTreeMap<u32, MsgQueueWire> {
        h.into_iter()
            .enumerate()
            .map(|(r, coll_history)| {
                (
                    r as u32,
                    MsgQueueWire {
                        coll_history,
                        ..Default::default()
                    },
                )
            })
            .collect()
    }

    #[test]
    fn history_flags_root_datatype_and_op_mismatches_but_not_matching_calls() {
        let ok = with_history(vec![
            vec![hist("MPI_Bcast", 1, 0, "MPI_INT", "", 4)],
            vec![hist("MPI_Bcast", 1, 0, "MPI_INT", "", 4)],
        ]);
        assert!(collective_history_mismatches(&ok).is_empty());

        let root = with_history(vec![
            vec![hist("MPI_Bcast", 1, 0, "MPI_INT", "", 4)],
            vec![hist("MPI_Bcast", 1, 1, "MPI_INT", "", 4)],
        ]);
        assert!(collective_history_mismatches(&root)[0]
            .contains("root mismatch ([0]: root=0 vs [1]: root=1)"));

        let dt = with_history(vec![
            vec![hist("MPI_Bcast", 1, 0, "MPI_INT", "", 2)],
            vec![hist("MPI_Bcast", 1, 0, "MPI_DOUBLE", "", 1)],
        ]);
        assert!(collective_history_mismatches(&dt)[0].contains("datatype mismatch"));

        let op = with_history(vec![
            vec![hist("MPI_Allreduce", 3, -1, "MPI_INT", "MPI_SUM", 1)],
            vec![hist("MPI_Allreduce", 3, -1, "MPI_INT", "MPI_MAX", 1)],
        ]);
        let m = collective_history_mismatches(&op);
        assert_eq!(m.len(), 1);
        assert!(m[0].contains("reduction operation mismatch"), "{m:?}");

        // Gather counts may differ between root and others; derived types carry no name: no report.
        let g = with_history(vec![
            vec![hist("MPI_Gatherv", 1, 0, "MPI_INT", "", 4)],
            vec![hist("MPI_Gatherv", 1, 0, "", "", 9)],
        ]);
        assert!(collective_history_mismatches(&g).is_empty());
    }

    #[test]
    fn history_flags_different_collectives_at_the_same_sequence_number() {
        let s = with_history(vec![
            vec![hist("MPI_Bcast", 1, 0, "MPI_INT", "", 1)],
            vec![hist("MPI_Barrier", 1, -1, "", "", -1)],
        ]);
        assert!(collective_history_mismatches(&s)[0].contains("different collectives"));
    }

    /// A collective call `seq` made through the chain `path` (innermost first).
    fn at(seq: u32, path: &[&str]) -> mpidbg_protocol::CollectiveCallWire {
        mpidbg_protocol::CollectiveCallWire {
            location: path[0].into(),
            path: path.iter().map(|p| p.to_string()).collect(),
            ..hist("MPI_Allreduce", seq, -1, "MPI_DOUBLE", "MPI_SUM", 1)
        }
    }

    const IN_HELPER: &str = "comm_utils.c:12";

    #[test]
    fn a_skipped_collective_is_named_with_both_call_chains() {
        // TB-06: the ranks with a port skip the reduction in finish_operator and reach the one in main; both
        // reductions go through the same helper, so the line of the MPI call is the same for everybody.
        let via_operator = [IN_HELPER, "operator.c:11", "main.c:50"];
        let via_main = [IN_HELPER, "main.c:54"];
        let s = with_history(vec![
            vec![at(1, &via_operator), at(2, &via_main)],
            vec![at(1, &via_operator), at(2, &via_main)],
            vec![at(1, &via_operator), at(2, &via_main)],
            vec![at(1, &via_main)],
        ]);
        let f = collective_site_mismatches(&s);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].text.contains("collective #1 on MPI_COMM_WORLD"),
            "{f:?}"
        );
        assert!(
            f[0].text.contains("ranks [3] skipped the MPI_Allreduce at comm_utils.c:12 < operator.c:11 < main.c:50 that ranks [0-2] made; their next collective, at comm_utils.c:12 < main.c:54, was matched with it"),
            "{f:?}"
        );
        assert!(
            f[0].text.len() < 240,
            "must fit the digest's line budget: {f:?}"
        );
        // The outcome summary leaves out the helper both groups went through.
        assert_eq!(
            f[0].short,
            "ranks [3] skipped the MPI_Allreduce at operator.c:11 < main.c:50, so their later call at main.c:54 was matched with ranks [0-2]"
        );
        // The completed-run path reports it first, marked so that the digest can label it.
        let h = collective_history_mismatches(&s);
        assert!(h[0].starts_with(SITE_FINDING), "{h:?}");
        // And the deadlock report carries it for the hang digest.
        let rep = analyze_deadlock(&s, &RankSet::default(), 4);
        assert_eq!(rep.collective_site_mismatches, f);
    }

    #[test]
    fn a_frame_in_the_file_of_the_previous_one_is_shown_by_its_line() {
        let deep = ["a.c:12", "a.c:30", "b.c:44", "b.c:50"];
        let flat = ["a.c:12", "a.c:99"];
        let s = with_history(vec![
            vec![at(1, &deep), at(2, &flat)],
            vec![at(1, &deep), at(2, &flat)],
            vec![at(1, &flat)],
        ]);
        let f = collective_site_mismatches(&s);
        assert!(
            f[0].text.contains("at a.c:12 < 30 < b.c:44 < 50 that"),
            "{f:?}"
        );
        assert!(f[0].text.contains("at a.c:12 < 99, was"), "{f:?}");
    }

    #[test]
    fn the_group_with_the_extra_call_is_not_blamed() {
        // The ranks of the small group made one collective more than the big group: the big group skipped it.
        let (x, y) = (["a.c:10"], ["a.c:20"]);
        let s = with_history(vec![
            vec![at(1, &y)],
            vec![at(1, &y)],
            vec![at(1, &y)],
            vec![at(1, &x), at(2, &y)],
        ]);
        let f = collective_site_mismatches(&s);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].text
                .contains("ranks [0-2] skipped the MPI_Allreduce at a.c:10 that ranks [3] made"),
            "{f:?}"
        );
    }

    #[test]
    fn two_skipped_collectives_are_counted() {
        let (x, y, z) = (["a.c:10"], ["a.c:20"], ["a.c:30"]);
        let s = with_history(vec![
            vec![at(1, &x), at(2, &y), at(3, &z)],
            vec![at(1, &x), at(2, &y), at(3, &z)],
            vec![at(1, &z)],
        ]);
        let f = collective_site_mismatches(&s);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].text
                .contains("ranks [2] skipped 2 collectives (at a.c:10; a.c:20)"),
            "{f:?}"
        );
        assert!(
            f[0].text.contains("their next collective, at a.c:30,"),
            "{f:?}"
        );
    }

    #[test]
    fn rank_specific_call_sites_with_the_same_number_of_calls_are_legal() {
        // if (rank == 0) MPI_Bcast(..) else MPI_Bcast(..): different lines, same sequence, nothing skipped.
        let (a, b) = (["m.c:10"], ["m.c:20"]);
        let s = with_history(vec![
            vec![at(1, &a), at(2, &a)],
            vec![at(1, &b), at(2, &b)],
            vec![at(1, &b), at(2, &b)],
        ]);
        assert!(collective_site_mismatches(&s).is_empty());
        assert!(collective_history_mismatches(&s).is_empty());
    }

    #[test]
    fn a_helper_called_from_several_sites_is_legal_when_the_sites_agree_per_sequence_number() {
        let s = with_history(
            (0..3)
                .map(|_| {
                    vec![
                        at(1, &[IN_HELPER, "m.c:10"]),
                        at(2, &[IN_HELPER, "m.c:20"]),
                        at(3, &[IN_HELPER, "m.c:10"]),
                    ]
                })
                .collect(),
        );
        assert!(collective_site_mismatches(&s).is_empty());
    }

    #[test]
    fn calls_without_a_known_site_are_not_compared() {
        let s = with_history(vec![
            vec![hist("MPI_Allreduce", 1, -1, "MPI_DOUBLE", "MPI_SUM", 1)],
            vec![at(1, &["m.c:10"])],
        ]);
        assert!(collective_site_mismatches(&s).is_empty());
    }

    #[test]
    fn ranks_whose_history_ring_wrapped_are_aligned_by_sequence_number() {
        // Rank 0 remembers calls 3..=5, rank 1 calls 1..=5: only 3..=5 are compared, and they agree.
        let site = |i: u32| format!("m.c:{}", 10 + i);
        let mk = |range: std::ops::RangeInclusive<u32>| -> Vec<_> {
            range.map(|i| at(i, &[site(i).as_str()])).collect()
        };
        let s = with_history(vec![mk(3..=5), mk(1..=5)]);
        assert!(collective_site_mismatches(&s).is_empty());
    }
    /// A rank's point-to-point history: `(send, peer, tag, epoch, matched source)` per call, all on one communicator.
    fn rounds_rank(
        local: i64,
        calls: &[(bool, i32, i32, u32, Option<i32>)],
        wrapped: bool,
    ) -> MsgQueueWire {
        let history: Vec<mpidbg_protocol::P2pCallWire> = calls
            .iter()
            .map(
                |&(send, peer, tag, epoch, matched_src)| mpidbg_protocol::P2pCallWire {
                    send,
                    comm_id: 7,
                    peer,
                    tag,
                    count: 1,
                    datatype_name: "MPI_BYTE".into(),
                    location: if send {
                        "nbx.c:14".into()
                    } else {
                        "nbx.c:24".into()
                    },
                    epoch,
                    matched_src,
                    matched_tag: Some(tag),
                },
            )
            .collect();
        MsgQueueWire {
            p2p_total: history.len() as u32 + u32::from(wrapped),
            p2p_history: history,
            comm_info: vec![mpidbg_protocol::CommInfoWire {
                id: 7,
                name: "MPI_COMM_WORLD".into(),
                size: 2,
                local_rank: local,
                cart: None,
            }],
            ..Default::default()
        }
    }

    fn two_ranks(a: MsgQueueWire, b: MsgQueueWire) -> BTreeMap<u32, MsgQueueWire> {
        BTreeMap::from([(0, a), (1, b)])
    }

    #[test]
    fn a_message_of_the_next_round_matched_in_this_one_is_found() {
        // NBX with one tag for every round: rank 1 sends in epochs 0 and 1, rank 0 receives both before it has seen
        // the first barrier finish (epoch 0).
        let s = two_ranks(
            rounds_rank(
                0,
                &[(false, 1, 40, 0, Some(1)), (false, -1, 40, 0, Some(1))],
                false,
            ),
            rounds_rank(1, &[(true, 0, 40, 0, None), (true, 0, 40, 1, None)], false),
        );
        let f = wrong_round_matches(&s);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].contains("tag 40: rank 1's message #2 (sent at nbx.c:14 after 1 collective(s)) was received by rank 0 at nbx.c:24 after only 0"),
            "{f:?}"
        );
        assert!(f[0].contains("epochs 0, 1"), "{f:?}");
        assert!(f[0].len() < 240, "must fit the digest's line budget: {f:?}");
    }

    #[test]
    fn many_rounds_keep_the_finding_inside_the_digest_line_budget() {
        // 30 rounds, each round's message of rank 1 received one epoch early by rank 0
        let sends: Vec<_> = (0..30u32).map(|e| (true, 0, 40, e * 2, None)).collect();
        let recvs: Vec<_> = (0..30u32)
            .map(|e| (false, 1, 40, (e * 2).saturating_sub(1), Some(1)))
            .collect();
        let s = two_ranks(rounds_rank(0, &recvs, false), rounds_rank(1, &sends, false));
        let f = wrong_round_matches(&s);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(f[0].contains("epochs 0, 2, 4 ... 58; 30 in all"), "{f:?}");
        assert!(f[0].len() < 240, "{f:?}");
    }

    #[test]
    fn one_tag_per_round_is_not_flagged() {
        let s = two_ranks(
            rounds_rank(
                0,
                &[(false, 1, 41, 0, Some(1)), (false, 1, 42, 1, Some(1))],
                false,
            ),
            rounds_rank(1, &[(true, 0, 41, 0, None), (true, 0, 42, 1, None)], false),
        );
        assert!(wrong_round_matches(&s).is_empty());
    }

    #[test]
    fn a_message_sent_after_a_barrier_and_received_before_it_finished_is_legal_when_the_tag_has_one_epoch(
    ) {
        // split-phase code: the sender posts after the nonblocking barrier finished, the receiver does not wait for it
        // first. One message, one epoch: nothing reused.
        let s = two_ranks(
            rounds_rank(0, &[(false, 1, 40, 0, Some(1))], false),
            rounds_rank(1, &[(true, 0, 40, 1, None)], false),
        );
        assert!(wrong_round_matches(&s).is_empty());
    }

    #[test]
    fn rounds_that_agree_are_not_flagged_and_wrapped_rings_are_skipped() {
        let ok = two_ranks(
            rounds_rank(
                0,
                &[(false, 1, 40, 0, Some(1)), (false, 1, 40, 1, Some(1))],
                false,
            ),
            rounds_rank(1, &[(true, 0, 40, 0, None), (true, 0, 40, 1, None)], false),
        );
        assert!(wrong_round_matches(&ok).is_empty());
        let wrapped = two_ranks(
            rounds_rank(
                0,
                &[(false, 1, 40, 0, Some(1)), (false, -1, 40, 0, Some(1))],
                true,
            ),
            rounds_rank(1, &[(true, 0, 40, 0, None), (true, 0, 40, 1, None)], false),
        );
        assert!(wrong_round_matches(&wrapped).is_empty());
    }

    fn p2p_rank(local: i64, calls: Vec<(bool, i32, &str)>) -> MsgQueueWire {
        let history: Vec<mpidbg_protocol::P2pCallWire> = calls
            .into_iter()
            .map(|(send, peer, dt)| mpidbg_protocol::P2pCallWire {
                send,
                comm_id: 7,
                peer,
                tag: 0,
                count: 1,
                datatype_name: dt.into(),
                location: String::new(),
                ..Default::default()
            })
            .collect();
        MsgQueueWire {
            p2p_total: history.len() as u32,
            p2p_history: history,
            comm_info: vec![mpidbg_protocol::CommInfoWire {
                id: 7,
                name: "MPI_COMM_WORLD".into(),
                size: 2,
                local_rank: local,
                cart: None,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn p2p_datatype_mismatch_is_found_and_matching_types_are_not() {
        let mut snaps = BTreeMap::new();
        snaps.insert(0, p2p_rank(0, vec![(false, 1, "MPI_DOUBLE")]));
        snaps.insert(1, p2p_rank(1, vec![(true, 0, "MPI_INT")]));
        let m = p2p_history_mismatches(&snaps);
        assert_eq!(m.len(), 1, "{m:?}");
        assert!(
            m[0].contains("rank 1 sent 1 x MPI_INT")
                && m[0].contains("rank 0 received 1 x MPI_DOUBLE")
        );
        snaps.insert(1, p2p_rank(1, vec![(true, 0, "MPI_DOUBLE")]));
        assert!(p2p_history_mismatches(&snaps).is_empty());
        // derived types (empty name) and wildcard receives are never compared
        snaps.insert(1, p2p_rank(1, vec![(true, 0, "")]));
        assert!(p2p_history_mismatches(&snaps).is_empty());
        snaps.insert(0, p2p_rank(0, vec![(false, -1, "MPI_DOUBLE")]));
        snaps.insert(1, p2p_rank(1, vec![(true, 0, "MPI_INT")]));
        assert!(p2p_history_mismatches(&snaps).is_empty());
    }
}
