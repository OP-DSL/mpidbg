//! Integration tests for the self-assembling K-ary overlay tree (`WI-004`):
//! 1. Multi-hop `K = 2` across `8` daemons (`32` ranks, depth `3`) + `pset` branch pruning
//! 2. Default `K = 32` star configuration
//! 3. Upward equivalence-class aggregation of `EvalResult` and async `*stopped` events
//! 4. Unexpected leaf/intermediate daemon disconnect detection without hanging

use mpidbg_coord::{LocalCommandHandler, TreeConfig, TreeCoordinator, TreeNodeAgent};
use mpidbg_core::format_rank_ranges;
use mpidbg_protocol::{AggregatedPayload, DownstreamCmd, RankSet, StackFrameWire, StopReason};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;

struct SimDaemonHandler {
    invocations: AtomicUsize,
}

impl SimDaemonHandler {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            invocations: AtomicUsize::new(0),
        })
    }

    fn count(&self) -> usize {
        self.invocations.load(Ordering::SeqCst)
    }
}

impl LocalCommandHandler for SimDaemonHandler {
    fn execute(
        &self,
        target_ranks: RankSet,
        cmd: DownstreamCmd,
    ) -> Pin<Box<dyn Future<Output = Vec<(RankSet, AggregatedPayload)>> + Send>> {
        self.invocations.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match cmd {
                DownstreamCmd::Ping { seq } => {
                    vec![(target_ranks, AggregatedPayload::Pong { seq })]
                }
                DownstreamCmd::EvaluateExpr { expr } => {
                    // Simulate rank 29 having an outlier NaN while all other ranks evaluate to "100"
                    let mut normal = target_ranks.clone();
                    let had_outlier = normal.remove(29);
                    let mut out = Vec::new();
                    if !normal.is_empty() {
                        out.push((
                            normal,
                            AggregatedPayload::EvalResult {
                                expr: expr.clone(),
                                value: "100".into(),
                            },
                        ));
                    }
                    if had_outlier {
                        out.push((
                            RankSet::singleton(29),
                            AggregatedPayload::EvalResult {
                                expr,
                                value: "NaN".into(),
                            },
                        ));
                    }
                    out
                }
                _ => vec![(target_ranks, AggregatedPayload::Ack)],
            }
        })
    }
}

#[tokio::test]
async fn kary_tree_k2_multihop_pruning_aggregation_and_disconnect() {
    let coord = TreeCoordinator::bind(
        "127.0.0.1:0",
        TreeConfig {
            fanout: 2, // Force 3-hop binary tree across 8 daemons!
            coalesce_window: Duration::from_millis(15),
            heartbeat_interval: Duration::from_millis(200),
            auth_token: None,
        },
    )
    .await
    .unwrap();
    let mut unsol_rx = coord.subscribe_events();

    // Spawn 8 daemons, each managing 4 ranks => 32 ranks total (0..31)
    // With K=2:
    //   Coord -> D0 (0..3), D1 (4..7)
    //   D0    -> D2 (8..11), D3 (12..15)
    //   D1    -> D4 (16..19), D5 (20..23)
    //   D2    -> D6 (24..27), D7 (28..31)
    let mut agents = Vec::new();
    let mut handlers = Vec::new();
    for i in 0..8u32 {
        let local = RankSet::from_range(i * 4, i * 4 + 3);
        let h = SimDaemonHandler::new();
        let agent = TreeNodeAgent::connect(
            coord.listen_addr(),
            "127.0.0.1",
            format!("sim-node-{i}"),
            local,
            Duration::from_millis(15),
            coord.auth_token(),
            h.clone(),
        )
        .await
        .unwrap();
        assert_eq!(agent.node_id(), i);
        agents.push(agent);
        handlers.push(h);
    }

    let all_32 = RankSet::from_range(0, 31);
    coord
        .wait_for_ranks(&all_32, Duration::from_secs(5))
        .await
        .unwrap();

    // 1. Broadcast EvaluateExpr across all 32 ranks over the 3-hop tree:
    //    31 ranks return "100", rank 29 (on leaf D7 at depth 3) returns "NaN" -> must reduce to 2 buckets!
    let eval_buckets = coord
        .execute(
            &all_32,
            DownstreamCmd::EvaluateExpr {
                expr: "resid".into(),
            },
            Duration::from_secs(5),
        )
        .await;
    assert_eq!(eval_buckets.len(), 2);
    assert_eq!(format_rank_ranges(&eval_buckets[0].0), "[0-28, 30-31]");
    assert_eq!(format_rank_ranges(&eval_buckets[1].0), "[29]");
    for h in &handlers {
        assert_eq!(h.count(), 1);
    }

    // 2. Test downward `pset` subtree pruning!
    //    Target ONLY rank 29 (on D7, reachable via Coord -> D0 -> D2 -> D7).
    //    D1, D3, D4, D5, D6 MUST NOT have their local handler invoked at all!
    let single_target = RankSet::singleton(29);
    let single_res = coord
        .execute(
            &single_target,
            DownstreamCmd::Ping { seq: 99 },
            Duration::from_secs(5),
        )
        .await;
    assert_eq!(
        single_res,
        vec![(single_target, AggregatedPayload::Pong { seq: 99 })]
    );
    assert_eq!(handlers[7].count(), 2, "D7 owns rank 29 and must run");
    for idx in [0, 1, 2, 3, 4, 5, 6] {
        assert_eq!(
            handlers[idx].count(),
            1,
            "Daemon D{idx} owns no target ranks and must not execute local handler"
        );
    }

    // 3. Test unsolicited upward async *stopped coalescing across all 8 daemons
    let stop_payload = AggregatedPayload::Stopped {
        reason: StopReason::BreakpointHit { bkpt_id: 1 },
        top_frame: Some(StackFrameWire {
            level: 0,
            addr: 0x401000,
            func: "MPI_Allreduce".into(),
            file: Some("solver.c".into()),
            fullname: None,
            line: Some(88),
        }),
    };
    for (i, ag) in agents.iter().enumerate() {
        let r = RankSet::from_range((i as u32) * 4, (i as u32) * 4 + 3);
        ag.emit_async_event(r, stop_payload.clone());
    }

    let mut observed_stopped = RankSet::empty();
    timeout(Duration::from_secs(3), async {
        while observed_stopped != all_32 {
            let batch = unsol_rx.recv().await.unwrap();
            for (rs, p) in batch {
                if p == stop_payload {
                    observed_stopped = &observed_stopped | &rs;
                }
            }
        }
    })
    .await
    .expect("Expected all 32 ranks' async stop events to coalesce at coordinator");

    // 4a. Test leaf daemon disconnect at depth 3 (`D7`, ranks 28..31, attached to D2 -> D0 -> Coord)
    agents[7].shutdown();
    let expected_d7 = RankSet::from_range(28, 31);
    let mut observed_d7 = RankSet::empty();
    timeout(Duration::from_secs(3), async {
        while !expected_d7.difference(&observed_d7).is_empty() {
            let batch = unsol_rx.recv().await.unwrap();
            for (rs, p) in batch {
                if matches!(p, AggregatedPayload::NodeDisconnected { .. }) {
                    observed_d7 = &observed_d7 | &rs;
                }
            }
        }
    })
    .await
    .expect("Expected NodeDisconnected event for leaf D7 routed up 3 hops");

    // 4b. Test abrupt intermediate daemon crash/disconnect (`D1`, which parents `D4` and `D5`, ranks 4..7 and 16..23)!
    agents[1].shutdown();

    let expected_lost = {
        let mut s = RankSet::from_range(4, 7);
        s.0.insert_range(16..=23);
        s
    };

    let mut observed_lost = RankSet::empty();
    timeout(Duration::from_secs(3), async {
        while !expected_lost.difference(&observed_lost).is_empty() {
            let batch = unsol_rx.recv().await.unwrap();
            for (rs, p) in batch {
                if matches!(p, AggregatedPayload::NodeDisconnected { .. }) {
                    observed_lost = &observed_lost | &rs;
                }
            }
        }
    })
    .await
    .expect("Expected NodeDisconnected event for D1 + its children D4, D5");

    // Surviving 16 ranks ([0-3, 8-15, 24-27]) continue responding cleanly!
    let surviving = &(&all_32 - &expected_d7) - &expected_lost;
    let post_crash = coord
        .execute(&surviving, DownstreamCmd::Continue, Duration::from_secs(3))
        .await;
    assert_eq!(post_crash, vec![(surviving, AggregatedPayload::Ack)]);
    assert_eq!(coord.registered_nodes().len(), 8);
}

#[tokio::test]
async fn default_k32_star_configuration_works_cleanly() {
    let coord = TreeCoordinator::bind("127.0.0.1:0", TreeConfig::default())
        .await
        .unwrap();
    let mut agents = Vec::new();
    for i in 0..4u32 {
        let agent = TreeNodeAgent::connect(
            coord.listen_addr(),
            "127.0.0.1",
            format!("node-{i}"),
            RankSet::from_range(i * 2, i * 2 + 1),
            Duration::from_millis(5),
            coord.auth_token(),
            SimDaemonHandler::new(),
        )
        .await
        .unwrap();
        agents.push(agent);
    }
    let all_8 = RankSet::from_range(0, 7);
    coord
        .wait_for_ranks(&all_8, Duration::from_secs(3))
        .await
        .unwrap();
    let res = coord
        .execute(&all_8, DownstreamCmd::Continue, Duration::from_secs(3))
        .await;
    assert_eq!(res, vec![(all_8, AggregatedPayload::Ack)]);
}
