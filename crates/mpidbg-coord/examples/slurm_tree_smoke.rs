//! Multi-node Slurm smoke verification for `mpidbg-coord` K-ary tree (`K=2`).
//! Run via:
//!   srun -p cpu -N 2 -n 8 -t 00:02:00 target/debug/examples/slurm_tree_smoke <rendezvous_file>

use mpidbg_coord::{LocalCommandHandler, TreeConfig, TreeCoordinator, TreeNodeAgent};
use mpidbg_core::format_rank_ranges;
use mpidbg_protocol::{AggregatedPayload, DownstreamCmd, RankSet};
use std::env;
use std::fs;
use std::future::Future;
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

struct NodeEchoHandler {
    host: String,
}

impl LocalCommandHandler for NodeEchoHandler {
    fn execute(
        &self,
        target_ranks: RankSet,
        cmd: DownstreamCmd,
    ) -> Pin<Box<dyn Future<Output = Vec<(RankSet, AggregatedPayload)>> + Send>> {
        let host = self.host.clone();
        Box::pin(async move {
            match cmd {
                DownstreamCmd::EvaluateExpr { expr } if expr == "hostname_check" => {
                    let mut normal = target_ranks.clone();
                    let is_last = normal.remove(7);
                    let mut out = Vec::new();
                    if !normal.is_empty() {
                        out.push((
                            normal,
                            AggregatedPayload::EvalResult {
                                expr: expr.clone(),
                                value: "converged".into(),
                            },
                        ));
                    }
                    if is_last {
                        out.push((
                            RankSet::singleton(7),
                            AggregatedPayload::EvalResult {
                                expr,
                                value: format!("diverged@{host}"),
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

fn local_cluster_ip(nodename: &str) -> String {
    if let Ok(mut addrs) = (nodename, 0u16).to_socket_addrs() {
        if let Some(a) = addrs.find(|a| a.is_ipv4() && !a.ip().is_loopback()) {
            return a.ip().to_string();
        }
    }
    "127.0.0.1".to_string()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();
    let rfile = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| "/tmp/mpidbg_slurm_tree_addr.txt".into()),
    );
    let procid: u32 = env::var("SLURM_PROCID")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let ntasks: u32 = env::var("SLURM_NTASKS")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    let nodename = env::var("SLURMD_NODENAME").unwrap_or_else(|_| "localhost".into());
    let my_ip = local_cluster_ip(&nodename);

    let mut maybe_coord = None;
    if procid == 0 {
        let _ = fs::remove_file(&rfile);
        let coord = TreeCoordinator::bind(
            &format!("{my_ip}:0"),
            TreeConfig {
                fanout: 2,
                coalesce_window: Duration::from_millis(15),
                heartbeat_interval: Duration::from_secs(1),
                auth_token: None,
            },
        )
        .await?;
        let tmp = rfile.with_extension("tmp");
        let tok_hex = mpidbg_protocol::encode_auth_token(&coord.auth_token());
        // the token is a secret: create the file `0600` from the start, not tighten it after it was written
        {
            use std::io::Write as _;
            #[cfg(unix)]
            use std::os::unix::fs::OpenOptionsExt;
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create(true).truncate(true);
            #[cfg(unix)]
            opts.mode(0o600);
            let mut f = opts.open(&tmp)?;
            write!(f, "{} {tok_hex}", coord.listen_addr())?;
        }
        fs::rename(&tmp, &rfile)?;
        if let Some(parent) = rfile.parent() {
            if let Ok(dir) = fs::File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        maybe_coord = Some(coord);
    }

    // Wait for coordinator rendezvous file on shared filesystem (re-read parent dir to refresh NFS dentry cache)
    let (coord_addr, auth_token): (SocketAddr, [u8; 32]) = {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(parent) = rfile.parent() {
                let _ = fs::read_dir(parent).map(|mut d| d.next());
            }
            if let Ok(txt) = fs::read_to_string(&rfile) {
                let mut parts = txt.split_whitespace();
                if let (Some(a), Some(t)) = (parts.next(), parts.next()) {
                    if let (Ok(addr), Some(tok)) = (
                        a.parse::<SocketAddr>(),
                        mpidbg_protocol::decode_auth_token(t),
                    ) {
                        break (addr, tok);
                    }
                }
            }
            if tokio::time::Instant::now() >= deadline {
                anyhow::bail!("Rank {procid} timed out waiting for {rfile:?}");
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    };

    let agent = TreeNodeAgent::connect(
        coord_addr,
        &my_ip,
        format!("{nodename}-task{procid}"),
        RankSet::singleton(procid),
        Duration::from_millis(15),
        auth_token,
        Arc::new(NodeEchoHandler {
            host: nodename.clone(),
        }),
    )
    .await?;

    if let Some(coord) = maybe_coord {
        let all = RankSet::from_range(0, ntasks - 1);
        coord.wait_for_ranks(&all, Duration::from_secs(10)).await?;
        let buckets = coord
            .execute(
                &all,
                DownstreamCmd::EvaluateExpr {
                    expr: "hostname_check".into(),
                },
                Duration::from_secs(5),
            )
            .await;
        println!(
            "SLURM_TREE_OK ntasks={ntasks} buckets={} b0={} b1={}",
            buckets.len(),
            buckets
                .first()
                .map(|(r, p)| format!("{}:{p:?}", format_rank_ranges(r)))
                .unwrap_or_default(),
            buckets
                .get(1)
                .map(|(r, p)| format!("{}:{p:?}", format_rank_ranges(r)))
                .unwrap_or_default(),
        );
        assert_eq!(buckets.len(), if ntasks > 7 { 2 } else { 1 });
        let _ = fs::remove_file(&rfile);
        // Signal all daemons to exit cleanly via Shutdown
        let _ = coord
            .execute(
                &all,
                DownstreamCmd::Shutdown {
                    detach_cleanly: true,
                },
                Duration::from_secs(2),
            )
            .await;
    } else {
        tokio::time::sleep(Duration::from_millis(600)).await;
    }

    agent.shutdown();
    Ok(())
}
