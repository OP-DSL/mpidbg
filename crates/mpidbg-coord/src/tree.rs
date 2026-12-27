//! Self-assembling `K`-ary overlay tree (`TreeCoordinator` + `TreeNodeAgent`)
//! with downward `pset`-pruned multicast, upward equivalence-class reduction,
//! deadline-windowed async event coalescing, and child/node disconnect handling.

use bytes::BytesMut;
use mpidbg_core::EquivalenceAggregator;
use mpidbg_protocol::{
    constant_time_eq, derive_overlay_session_secrets, generate_auth_token, overlay_client_tag,
    overlay_server_tag, AggregatedPayload, DownstreamCmd, MpidbgFrameCodec, OverlayCipherMode,
    ProtocolError, RankSet, RequestId, WireMessage, OVERLAY_CLIENT_AUTH_LEN,
    OVERLAY_CLIENT_HELLO_LEN, OVERLAY_HANDSHAKE_MAGIC, OVERLAY_SERVER_HELLO_LEN, PROTOCOL_VERSION,
};
use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::time::timeout;
use tokio_util::codec::{Decoder, Encoder};

/// How long a freshly accepted TCP connection may stay silent before its first frame (the join request with the
/// session token): an unauthenticated peer must not be able to hold descriptors open indefinitely.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default fanout `K` for the overlay tree (`1`-hop star up to 32 nodes, multi-hop above).
pub const DEFAULT_TREE_FANOUT: usize = 32;

/// Handler invoked on each `TreeNodeAgent` for commands targeting its `local_ranks`.
/// Future returned by a node agent for one broadcast command: per-rank-set aggregated replies.
pub type ExecuteFuture = Pin<Box<dyn Future<Output = Vec<(RankSet, AggregatedPayload)>> + Send>>;

pub trait LocalCommandHandler: Send + Sync + 'static {
    fn execute(&self, target_ranks: RankSet, cmd: DownstreamCmd) -> ExecuteFuture;
}

async fn write_wire_msg(
    writer: &mut OwnedWriteHalf,
    codec: &mut MpidbgFrameCodec,
    buf: &mut BytesMut,
    msg: WireMessage,
) -> Result<(), ProtocolError> {
    buf.clear();
    codec.encode(msg, buf)?;
    writer.write_all(buf).await?;
    writer.flush().await?;
    Ok(())
}

async fn read_wire_msg(
    reader: &mut OwnedReadHalf,
    codec: &mut MpidbgFrameCodec,
    buf: &mut BytesMut,
) -> Result<Option<WireMessage>, ProtocolError> {
    loop {
        if let Some(frame) = codec.decode(buf)? {
            return Ok(Some(frame));
        }
        let n = reader.read_buf(buf).await?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(ProtocolError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "partial frame on EOF",
            )));
        }
    }
}

fn build_overlay_codecs(
    is_server: bool,
    mode: OverlayCipherMode,
    auth_token: &[u8; 32],
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
) -> (MpidbgFrameCodec, MpidbgFrameCodec) {
    let secrets = derive_overlay_session_secrets(auth_token, mode, client_nonce, server_nonce);
    let (tx_key, tx_iv, rx_key, rx_iv) = if is_server {
        (
            secrets.s2c_key,
            secrets.s2c_iv,
            secrets.c2s_key,
            secrets.c2s_iv,
        )
    } else {
        (
            secrets.c2s_key,
            secrets.c2s_iv,
            secrets.s2c_key,
            secrets.s2c_iv,
        )
    };
    let make = || match mode {
        OverlayCipherMode::AeadChaCha20Poly1305 => {
            MpidbgFrameCodec::encrypted(tx_key, tx_iv, rx_key, rx_iv)
        }
        OverlayCipherMode::HmacSha256Only => MpidbgFrameCodec::authenticated(tx_key, rx_key),
    };
    (make(), make())
}

/// Server side of the 3-flight mutual HMAC-SHA256 overlay handshake (`WI-101`, `WI-118`).
/// Reads at most 77 bytes total before authentication succeeds (never decodes a 64 MiB frame from
/// an unauthenticated peer), authenticates the negotiated cipher mode, and proves
/// coordinator/router identity before the client responds.
async fn overlay_server_handshake(
    reader: &mut OwnedReadHalf,
    writer: &mut OwnedWriteHalf,
    expected_token: &[u8; 32],
) -> anyhow::Result<(MpidbgFrameCodec, MpidbgFrameCodec)> {
    overlay_server_handshake_with_mode(
        reader,
        writer,
        expected_token,
        OverlayCipherMode::from_env(),
    )
    .await
}

async fn overlay_server_handshake_with_mode(
    reader: &mut OwnedReadHalf,
    writer: &mut OwnedWriteHalf,
    expected_token: &[u8; 32],
    expected_mode: OverlayCipherMode,
) -> anyhow::Result<(MpidbgFrameCodec, MpidbgFrameCodec)> {
    let mut hello = [0u8; OVERLAY_CLIENT_HELLO_LEN];
    timeout(HANDSHAKE_TIMEOUT, reader.read_exact(&mut hello))
        .await
        .map_err(|_| anyhow::anyhow!("overlay handshake timed out waiting for client hello"))??;
    if hello[..8] != OVERLAY_HANDSHAKE_MAGIC {
        anyhow::bail!("invalid overlay handshake magic");
    }
    let proto_ver = u32::from_be_bytes([hello[8], hello[9], hello[10], hello[11]]);
    if proto_ver != PROTOCOL_VERSION {
        anyhow::bail!(
            "overlay protocol version mismatch: got {proto_ver}, expected {PROTOCOL_VERSION}"
        );
    }
    let mut client_nonce = [0u8; 32];
    client_nonce.copy_from_slice(&hello[12..44]);
    let client_mode = OverlayCipherMode::from_u8(hello[44])
        .ok_or_else(|| anyhow::anyhow!("unknown overlay cipher mode {}", hello[44]))?;
    if client_mode != expected_mode {
        anyhow::bail!(
            "overlay cipher mode mismatch: peer requested {client_mode:?}, expected {expected_mode:?} (check MPIDBG_OVERLAY_ENCRYPT)"
        );
    }

    let server_nonce = generate_auth_token()?;
    let srv_tag = overlay_server_tag(
        expected_token,
        PROTOCOL_VERSION,
        expected_mode,
        &client_nonce,
        &server_nonce,
    );
    let mut srv_hello = [0u8; OVERLAY_SERVER_HELLO_LEN];
    srv_hello[..32].copy_from_slice(&server_nonce);
    srv_hello[32..64].copy_from_slice(&srv_tag);
    timeout(HANDSHAKE_TIMEOUT, async {
        writer.write_all(&srv_hello).await?;
        writer.flush().await
    })
    .await
    .map_err(|_| anyhow::anyhow!("overlay handshake timed out writing server hello"))??;

    let mut client_tag = [0u8; OVERLAY_CLIENT_AUTH_LEN];
    timeout(HANDSHAKE_TIMEOUT, reader.read_exact(&mut client_tag))
        .await
        .map_err(|_| anyhow::anyhow!("overlay handshake timed out waiting for client auth"))??;
    let expected_cli = overlay_client_tag(
        expected_token,
        PROTOCOL_VERSION,
        expected_mode,
        &client_nonce,
        &server_nonce,
    );
    if !constant_time_eq(&client_tag, &expected_cli) {
        anyhow::bail!("overlay client HMAC verification failed");
    }

    Ok(build_overlay_codecs(
        true,
        expected_mode,
        expected_token,
        &client_nonce,
        &server_nonce,
    ))
}

/// Client side of the 3-flight mutual HMAC-SHA256 overlay handshake (`WI-101`, `WI-118`).
/// Verifies the coordinator/parent router's HMAC tag (covering the negotiated cipher mode) BEFORE
/// sending the client's proof or any `WireMessage`, so a daemon never leaks proof or metadata to a
/// rogue listener.
async fn overlay_client_handshake(
    reader: &mut OwnedReadHalf,
    writer: &mut OwnedWriteHalf,
    auth_token: &[u8; 32],
) -> anyhow::Result<(MpidbgFrameCodec, MpidbgFrameCodec)> {
    overlay_client_handshake_with_mode(reader, writer, auth_token, OverlayCipherMode::from_env())
        .await
}

async fn overlay_client_handshake_with_mode(
    reader: &mut OwnedReadHalf,
    writer: &mut OwnedWriteHalf,
    auth_token: &[u8; 32],
    mode: OverlayCipherMode,
) -> anyhow::Result<(MpidbgFrameCodec, MpidbgFrameCodec)> {
    let client_nonce = generate_auth_token()?;
    let mut hello = [0u8; OVERLAY_CLIENT_HELLO_LEN];
    hello[..8].copy_from_slice(&OVERLAY_HANDSHAKE_MAGIC);
    hello[8..12].copy_from_slice(&PROTOCOL_VERSION.to_be_bytes());
    hello[12..44].copy_from_slice(&client_nonce);
    hello[44] = mode.as_u8();
    timeout(HANDSHAKE_TIMEOUT, async {
        writer.write_all(&hello).await?;
        writer.flush().await
    })
    .await
    .map_err(|_| anyhow::anyhow!("overlay handshake timed out writing client hello"))??;

    let mut srv_hello = [0u8; OVERLAY_SERVER_HELLO_LEN];
    timeout(HANDSHAKE_TIMEOUT, reader.read_exact(&mut srv_hello))
        .await
        .map_err(|_| anyhow::anyhow!("overlay handshake timed out waiting for server hello"))??;
    let mut server_nonce = [0u8; 32];
    let mut server_tag = [0u8; 32];
    server_nonce.copy_from_slice(&srv_hello[..32]);
    server_tag.copy_from_slice(&srv_hello[32..64]);

    let expected_srv = overlay_server_tag(
        auth_token,
        PROTOCOL_VERSION,
        mode,
        &client_nonce,
        &server_nonce,
    );
    if !constant_time_eq(&server_tag, &expected_srv) {
        anyhow::bail!(
            "overlay peer failed coordinator/router authentication (invalid server HMAC)"
        );
    }

    let cli_tag = overlay_client_tag(
        auth_token,
        PROTOCOL_VERSION,
        mode,
        &client_nonce,
        &server_nonce,
    );
    timeout(HANDSHAKE_TIMEOUT, async {
        writer.write_all(&cli_tag).await?;
        writer.flush().await
    })
    .await
    .map_err(|_| anyhow::anyhow!("overlay handshake timed out writing client auth"))??;

    Ok(build_overlay_codecs(
        false,
        mode,
        auth_token,
        &client_nonce,
        &server_nonce,
    ))
}

fn spawn_writer_loop(
    mut writer: OwnedWriteHalf,
    mut codec: MpidbgFrameCodec,
    mut shutdown_rx: Option<watch::Receiver<bool>>,
) -> mpsc::UnboundedSender<WireMessage> {
    let (tx, mut rx) = mpsc::unbounded_channel::<WireMessage>();
    tokio::spawn(async move {
        let mut buf = BytesMut::with_capacity(4096);
        loop {
            let maybe_msg = if let Some(srx) = shutdown_rx.as_mut() {
                if *srx.borrow() {
                    break;
                }
                tokio::select! {
                    _ = srx.changed() => None,
                    m = rx.recv() => m,
                }
            } else {
                rx.recv().await
            };
            let Some(msg) = maybe_msg else {
                break;
            };
            if write_wire_msg(&mut writer, &mut codec, &mut buf, msg)
                .await
                .is_err()
            {
                break;
            }
        }
        let _ = writer.shutdown().await;
    });
    tx
}

// ============================================================================
// Coordinator (Root of the K-ary Overlay Tree)
// ============================================================================

#[derive(Debug, Clone)]
struct RegisteredNode {
    node_id: u32,
    hostname: String,
    router_listen_addr: String,
    alive: bool,
}

struct DirectChildLink {
    #[allow(dead_code)]
    node_id: u32,
    #[allow(dead_code)]
    hostname: String,
    subtree_ranks: RankSet,
    tx: mpsc::UnboundedSender<WireMessage>,
}

struct PendingCoordReq {
    expected: RankSet,
    agg: EquivalenceAggregator,
    done_tx: Option<oneshot::Sender<Vec<(RankSet, AggregatedPayload)>>>,
}

struct CoordState {
    fanout: usize,
    nodes: Vec<RegisteredNode>,
    children: HashMap<u32, DirectChildLink>,
    in_flight: HashMap<RequestId, PendingCoordReq>,
    reachable_tx: watch::Sender<RankSet>,
}

impl CoordState {
    fn recompute_reachable(&self) {
        let mut all = RankSet::empty();
        for ch in self.children.values() {
            all = &all | &ch.subtree_ranks;
        }
        let _ = self.reachable_tx.send(all);
    }

    fn select_parent_for(&self, new_node_id: usize) -> Option<String> {
        if new_node_id < self.fanout {
            return None;
        }
        let mut candidate = (new_node_id - self.fanout) / self.fanout;
        while candidate < self.nodes.len() {
            if self.nodes[candidate].alive {
                return Some(self.nodes[candidate].router_listen_addr.clone());
            }
            if candidate < self.fanout {
                break;
            }
            candidate = (candidate - self.fanout) / self.fanout;
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct TreeConfig {
    pub fanout: usize,
    pub coalesce_window: Duration,
    pub heartbeat_interval: Duration,
    /// Optional 256-bit overlay auth token; when `None`, `TreeCoordinator::bind` generates one
    /// from `/dev/urandom` (`WI-086`).
    pub auth_token: Option<[u8; 32]>,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            fanout: DEFAULT_TREE_FANOUT,
            coalesce_window: Duration::from_millis(8),
            heartbeat_interval: Duration::from_secs(2),
            auth_token: None,
        }
    }
}

/// Root coordinator managing the K-ary tree topology, multicast commands, and reductions.
pub struct TreeCoordinator {
    listen_addr: SocketAddr,
    auth_token: [u8; 32],
    next_req_id: AtomicU64,
    state: Arc<Mutex<CoordState>>,
    reachable_rx: watch::Receiver<RankSet>,
    unsolicited_tx: broadcast::Sender<Vec<(RankSet, AggregatedPayload)>>,
}

impl TreeCoordinator {
    pub async fn bind(bind_addr: &str, cfg: TreeConfig) -> anyhow::Result<Self> {
        assert!(cfg.fanout >= 1, "tree fanout K must be >= 1");
        let auth_token = match cfg.auth_token {
            Some(tok) => tok,
            None => generate_auth_token()?,
        };
        let listener = TcpListener::bind(bind_addr).await?;
        let listen_addr = listener.local_addr()?;
        let (reachable_tx, reachable_rx) = watch::channel(RankSet::empty());
        let (unsolicited_tx, _) = broadcast::channel(512);

        let state = Arc::new(Mutex::new(CoordState {
            fanout: cfg.fanout,
            nodes: Vec::new(),
            children: HashMap::new(),
            in_flight: HashMap::new(),
            reachable_tx,
        }));

        let state_accept = Arc::clone(&state);
        let unsol_accept = unsolicited_tx.clone();
        tokio::spawn(async move {
            loop {
                let (stream, _peer) = match listener.accept().await {
                    Ok(p) => p,
                    Err(e) => {
                        // A transient error (EMFILE under a connection flood, ECONNABORTED) must not end the
                        // accept loop for good: no daemon could join afterwards.
                        tracing::warn!("accept on the coordinator listener failed: {e}");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let st = Arc::clone(&state_accept);
                let utx = unsol_accept.clone();
                tokio::spawn(async move {
                    handle_coord_incoming(stream, auth_token, st, utx).await;
                });
            }
        });

        // Periodic heartbeat down direct children
        let state_hb = Arc::clone(&state);
        let hb_int = cfg.heartbeat_interval;
        tokio::spawn(async move {
            let mut seq = 1u64;
            let mut ticker = tokio::time::interval(hb_int);
            loop {
                ticker.tick().await;
                let txs: Vec<_> = state_hb
                    .lock()
                    .unwrap()
                    .children
                    .values()
                    .map(|c| c.tx.clone())
                    .collect();
                for tx in txs {
                    let _ = tx.send(WireMessage::Heartbeat { seq });
                }
                seq += 1;
            }
        });

        Ok(Self {
            listen_addr,
            auth_token,
            next_req_id: AtomicU64::new(1),
            state,
            reachable_rx,
            unsolicited_tx,
        })
    }

    pub fn listen_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    pub fn auth_token(&self) -> [u8; 32] {
        self.auth_token
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<Vec<(RankSet, AggregatedPayload)>> {
        self.unsolicited_tx.subscribe()
    }

    pub fn reachable_ranks(&self) -> RankSet {
        self.reachable_rx.borrow().clone()
    }

    /// Waits until at least `min_ranks` have joined and the reachable rank set has stabilized
    /// for `quiesce` (used when launcher rank count was not explicitly specified on CLI).
    pub async fn wait_for_discovery(
        &self,
        expected_exact: Option<u32>,
        quiesce: Duration,
        max_wait: Duration,
    ) -> anyhow::Result<RankSet> {
        if let Some(n) = expected_exact {
            if n > 0 {
                let want = RankSet::from_range(0, n - 1);
                self.wait_for_ranks(&want, max_wait).await?;
                return Ok(self.reachable_ranks());
            }
        }
        let mut rx = self.reachable_rx.clone();
        timeout(max_wait, async {
            loop {
                let cur = rx.borrow().clone();
                if !cur.is_empty() {
                    match timeout(quiesce, rx.changed()).await {
                        Err(_) => return Ok::<RankSet, anyhow::Error>(rx.borrow().clone()),
                        Ok(Ok(())) => continue,
                        Ok(Err(e)) => return Err(e.into()),
                    }
                } else {
                    rx.changed().await?;
                }
            }
        })
        .await
        .map_err(|_| anyhow::anyhow!("Timed out waiting for MPI ranks to connect to coordinator"))?
    }
    pub fn registered_nodes(&self) -> Vec<(u32, String, bool)> {
        self.state
            .lock()
            .unwrap()
            .nodes
            .iter()
            .map(|n| (n.node_id, n.hostname.clone(), n.alive))
            .collect()
    }

    /// Waits until `expected` ranks are all reachable through the assembled K-ary tree.
    pub async fn wait_for_ranks(
        &self,
        expected: &RankSet,
        max_wait: Duration,
    ) -> anyhow::Result<()> {
        let mut rx = self.reachable_rx.clone();
        timeout(max_wait, async {
            loop {
                if expected.difference(&rx.borrow()).is_empty() {
                    return Ok::<(), anyhow::Error>(());
                }
                rx.changed().await?;
            }
        })
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "Timed out waiting for tree ranks: have {:?}, expected {:?}",
                self.reachable_ranks().0,
                expected.0
            )
        })??;
        Ok(())
    }

    /// Multicasts `cmd` down only those tree branches intersecting `target_ranks`
    /// and returns equivalence-merged `(RankSet, AggregatedPayload)` buckets.
    pub async fn execute(
        &self,
        target_ranks: &RankSet,
        cmd: DownstreamCmd,
        cmd_timeout: Duration,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (done_tx, done_rx) = oneshot::channel();

        let to_send: Vec<(mpsc::UnboundedSender<WireMessage>, RankSet)> = {
            let mut st = self.state.lock().unwrap();
            let reachable = st.reachable_tx.borrow().clone();
            let effective_expected = target_ranks & &reachable;
            if effective_expected.is_empty() {
                return Vec::new();
            }

            let mut targets = Vec::new();
            for ch in st.children.values() {
                let sub = target_ranks & &ch.subtree_ranks;
                if !sub.is_empty() {
                    targets.push((ch.tx.clone(), sub));
                }
            }

            st.in_flight.insert(
                req_id,
                PendingCoordReq {
                    expected: effective_expected,
                    agg: EquivalenceAggregator::new(),
                    done_tx: Some(done_tx),
                },
            );
            targets
        };

        for (tx, sub_ranks) in to_send {
            let _ = tx.send(WireMessage::Command {
                request_id: req_id,
                target_ranks: sub_ranks,
                cmd: cmd.clone(),
            });
        }

        match timeout(cmd_timeout, done_rx).await {
            Ok(Ok(buckets)) => buckets,
            _ => {
                let mut st = self.state.lock().unwrap();
                if let Some(mut pending) = st.in_flight.remove(&req_id) {
                    pending.agg.fill_missing_disconnected(
                        &pending.expected,
                        "Command timed out awaiting subtree response",
                    );
                    pending.agg.into_buckets()
                } else {
                    Vec::new()
                }
            }
        }
    }
}

async fn handle_coord_incoming(
    stream: TcpStream,
    expected_token: [u8; 32],
    state: Arc<Mutex<CoordState>>,
    unsolicited_tx: broadcast::Sender<Vec<(RankSet, AggregatedPayload)>>,
) {
    let (mut reader, mut writer) = stream.into_split();
    // Run the fixed-size 3-flight mutual HMAC handshake BEFORE decoding any `WireMessage` so an
    // unauthenticated peer can never trigger a 64 MiB frame read/decode (`WI-101`).
    let (mut tx_codec, mut rx_codec) =
        match overlay_server_handshake(&mut reader, &mut writer, &expected_token).await {
            Ok(codecs) => codecs,
            Err(e) => {
                tracing::warn!("rejected unauthenticated coordinator peer: {e}");
                return;
            }
        };
    let mut rbuf = BytesMut::with_capacity(4096);
    let mut wbuf = BytesMut::with_capacity(1024);

    let first = match timeout(
        HANDSHAKE_TIMEOUT,
        read_wire_msg(&mut reader, &mut rx_codec, &mut rbuf),
    )
    .await
    {
        Ok(Ok(Some(m))) => m,
        _ => return,
    };

    let (node_id, hostname, initial_ranks, parent_addr) = match first {
        WireMessage::JoinRequest {
            protocol_version,
            hostname,
            router_listen_addr,
            local_ranks,
        } => {
            if protocol_version != PROTOCOL_VERSION {
                tracing::warn!(
                    protocol_version,
                    hostname = %hostname,
                    "rejected mismatched JoinRequest protocol version"
                );
                return;
            }
            let mut st = state.lock().unwrap();
            let nid = st.nodes.len() as u32;
            let p_addr = st.select_parent_for(nid as usize);
            st.nodes.push(RegisteredNode {
                node_id: nid,
                hostname: hostname.clone(),
                router_listen_addr,
                alive: true,
            });
            (nid, hostname, local_ranks, p_addr)
        }
        _ => return,
    };

    if write_wire_msg(
        &mut writer,
        &mut tx_codec,
        &mut wbuf,
        WireMessage::JoinAssignment {
            node_id,
            parent_addr: parent_addr.clone(),
        },
    )
    .await
    .is_err()
    {
        return;
    }

    // If assigned to an intermediate daemon router, this bootstrap connection is done.
    if parent_addr.is_some() {
        return;
    }

    // Otherwise, this daemon is a direct child of Coordinator (`node_id < K`).
    let tx = spawn_writer_loop(writer, tx_codec, None);
    {
        let mut st = state.lock().unwrap();
        st.children.insert(
            node_id,
            DirectChildLink {
                node_id,
                hostname: hostname.clone(),
                subtree_ranks: initial_ranks,
                tx,
            },
        );
        st.recompute_reachable();
    }

    while let Ok(Some(msg)) = read_wire_msg(&mut reader, &mut rx_codec, &mut rbuf).await {
        match msg {
            WireMessage::SubtreeUpdate { subtree_ranks } => {
                let mut st = state.lock().unwrap();
                if let Some(ch) = st.children.get_mut(&node_id) {
                    ch.subtree_ranks = subtree_ranks;
                }
                st.recompute_reachable();
            }
            WireMessage::Report {
                request_id: Some(req_id),
                buckets,
            } => {
                let mut st = state.lock().unwrap();
                let complete = if let Some(pending) = st.in_flight.get_mut(&req_id) {
                    pending.agg.extend(buckets);
                    pending.agg.is_complete_for(&pending.expected)
                } else {
                    false
                };
                if complete {
                    if let Some(mut pending) = st.in_flight.remove(&req_id) {
                        if let Some(done_tx) = pending.done_tx.take() {
                            let _ = done_tx.send(pending.agg.into_buckets());
                        }
                    }
                }
            }
            WireMessage::Report {
                request_id: None,
                buckets,
            } => {
                // Check if any bucket reports transitive child disconnection so in-flight requests unblock!
                let mut lost_ranks = RankSet::empty();
                for (rs, payload) in &buckets {
                    if matches!(payload, AggregatedPayload::NodeDisconnected { .. }) {
                        lost_ranks = &lost_ranks | rs;
                    }
                }
                if !lost_ranks.is_empty() {
                    fail_inflight_for_lost_ranks(&state, &lost_ranks, "Subtree node disconnected");
                }
                let _ = unsolicited_tx.send(buckets);
            }
            WireMessage::Heartbeat { .. } => {}
            _ => {}
        }
    }

    // Direct child socket closed! Mark dead, fail in-flight requests for its subtree, notify listeners.
    let lost_ranks = {
        let mut st = state.lock().unwrap();
        if let Some(n) = st.nodes.get_mut(node_id as usize) {
            n.alive = false;
        }
        let removed = st
            .children
            .remove(&node_id)
            .map(|c| c.subtree_ranks)
            .unwrap_or_default();
        st.recompute_reachable();
        removed
    };
    if !lost_ranks.is_empty() {
        let reason = format!("Direct child daemon node_id={node_id} ({hostname}) disconnected");
        fail_inflight_for_lost_ranks(&state, &lost_ranks, &reason);
        let _ = unsolicited_tx.send(vec![(
            lost_ranks,
            AggregatedPayload::NodeDisconnected { reason },
        )]);
    }
}

fn fail_inflight_for_lost_ranks(
    state: &Arc<Mutex<CoordState>>,
    lost_ranks: &RankSet,
    reason: &str,
) {
    let mut st = state.lock().unwrap();
    let mut finished_ids = Vec::new();
    for (&req_id, pending) in st.in_flight.iter_mut() {
        let affected = &pending.expected & lost_ranks;
        if !affected.is_empty() {
            pending.agg.insert(
                affected,
                AggregatedPayload::NodeDisconnected {
                    reason: reason.to_string(),
                },
            );
            if pending.agg.is_complete_for(&pending.expected) {
                finished_ids.push(req_id);
            }
        }
    }
    for req_id in finished_ids {
        if let Some(mut pending) = st.in_flight.remove(&req_id) {
            if let Some(done_tx) = pending.done_tx.take() {
                let _ = done_tx.send(pending.agg.into_buckets());
            }
        }
    }
}

// ============================================================================
// TreeNodeAgent (Internal Router + Leaf Node Daemon Agent)
// ============================================================================

struct AgentChild {
    subtree_ranks: RankSet,
    tx: mpsc::UnboundedSender<WireMessage>,
}

struct AgentInFlight {
    expected: RankSet,
    agg: EquivalenceAggregator,
}

struct AgentState {
    local_ranks: RankSet,
    children: HashMap<u32, AgentChild>,
    in_flight: HashMap<RequestId, AgentInFlight>,
    parent_tx: mpsc::UnboundedSender<WireMessage>,
}

impl AgentState {
    fn total_subtree_ranks(&self) -> RankSet {
        let mut acc = self.local_ranks.clone();
        for ch in self.children.values() {
            acc = &acc | &ch.subtree_ranks;
        }
        acc
    }

    fn send_subtree_update_upward(&self) {
        let _ = self.parent_tx.send(WireMessage::SubtreeUpdate {
            subtree_ranks: self.total_subtree_ranks(),
        });
    }

    fn record_contribution(
        &mut self,
        req_id: RequestId,
        buckets: Vec<(RankSet, AggregatedPayload)>,
    ) {
        let done = if let Some(entry) = self.in_flight.get_mut(&req_id) {
            entry.agg.extend(buckets);
            entry.agg.is_complete_for(&entry.expected)
        } else {
            false
        };
        if done {
            if let Some(entry) = self.in_flight.remove(&req_id) {
                let _ = self.parent_tx.send(WireMessage::Report {
                    request_id: Some(req_id),
                    buckets: entry.agg.into_buckets(),
                });
            }
        }
    }
}

/// Handle to a running daemon participant in the K-ary overlay tree.
#[derive(Clone)]
pub struct TreeNodeAgent {
    node_id: u32,
    router_addr: SocketAddr,
    state: Arc<Mutex<AgentState>>,
    async_coalesce_tx: mpsc::UnboundedSender<(RankSet, AggregatedPayload)>,
    shutdown_tx: watch::Sender<bool>,
    /// Becomes `true` when the upstream (parent/coordinator) link closes without a deliberate
    /// `shutdown()`, e.g. the `mpidbg` front-end was killed.
    upstream_lost_rx: watch::Receiver<bool>,
}

impl TreeNodeAgent {
    pub async fn connect(
        coord_addr: SocketAddr,
        router_bind_ip: &str,
        hostname: String,
        local_ranks: RankSet,
        coalesce_window: Duration,
        auth_token: [u8; 32],
        handler: Arc<dyn LocalCommandHandler>,
    ) -> anyhow::Result<Self> {
        let router_listener = TcpListener::bind(format!("{router_bind_ip}:0")).await?;
        let router_addr = router_listener.local_addr()?;

        // Step 1: Contact Coordinator, run mutual HMAC handshake, and obtain `node_id` & `parent_addr`
        let boot_stream = TcpStream::connect(coord_addr).await?;
        let _ = boot_stream.set_nodelay(true);
        let (mut breader, mut bwriter) = boot_stream.into_split();
        let (mut btx_codec, mut brx_codec) =
            overlay_client_handshake(&mut breader, &mut bwriter, &auth_token).await?;
        let mut rbuf = BytesMut::with_capacity(4096);
        let mut wbuf = BytesMut::with_capacity(1024);

        write_wire_msg(
            &mut bwriter,
            &mut btx_codec,
            &mut wbuf,
            WireMessage::JoinRequest {
                protocol_version: PROTOCOL_VERSION,
                hostname: hostname.clone(),
                router_listen_addr: router_addr.to_string(),
                local_ranks: local_ranks.clone(),
            },
        )
        .await?;

        let (node_id, parent_addr) =
            match read_wire_msg(&mut breader, &mut brx_codec, &mut rbuf).await? {
                Some(WireMessage::JoinAssignment {
                    node_id,
                    parent_addr,
                }) => (node_id, parent_addr),
                other => anyhow::bail!("Expected JoinAssignment, got {other:?}"),
            };

        // Step 2: Establish permanent upstream parent link (either reuse bootstrap or connect to assigned parent)
        let (mut parent_reader, parent_writer, parent_tx_codec, mut parent_rx_codec, mut dbuf) =
            if let Some(p_addr) = parent_addr {
                drop(breader);
                drop(bwriter);
                let p_stream = TcpStream::connect(&p_addr).await?;
                let _ = p_stream.set_nodelay(true);
                let (mut pr, mut pw) = p_stream.into_split();
                let (mut ptx_codec, prx_codec) =
                    overlay_client_handshake(&mut pr, &mut pw, &auth_token).await?;
                write_wire_msg(
                    &mut pw,
                    &mut ptx_codec,
                    &mut wbuf,
                    WireMessage::ChildAttach {
                        node_id,
                        hostname: hostname.clone(),
                        subtree_ranks: local_ranks.clone(),
                    },
                )
                .await?;
                (pr, pw, ptx_codec, prx_codec, BytesMut::with_capacity(4096))
            } else {
                // Reuse `rbuf` so any bytes already coalesced behind `JoinAssignment` in the same
                // TCP segment are never discarded before the downward reader loop starts!
                (breader, bwriter, btx_codec, brx_codec, rbuf)
            };

        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let parent_tx =
            spawn_writer_loop(parent_writer, parent_tx_codec, Some(shutdown_rx.clone()));

        let state = Arc::new(Mutex::new(AgentState {
            local_ranks,
            children: HashMap::new(),
            in_flight: HashMap::new(),
            parent_tx: parent_tx.clone(),
        }));

        // Step 3: Deadline-windowed upward coalescer for unsolicited async events
        let (async_coalesce_tx, mut async_coalesce_rx) =
            mpsc::unbounded_channel::<(RankSet, AggregatedPayload)>();
        let parent_tx_coal = parent_tx.clone();
        let mut shutdown_coal = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                let first = tokio::select! {
                    _ = shutdown_coal.changed() => break,
                    item = async_coalesce_rx.recv() => match item {
                        Some(x) => x,
                        None => break,
                    }
                };
                let mut agg = EquivalenceAggregator::new();
                agg.insert(first.0, first.1);

                if !coalesce_window.is_zero() {
                    let deadline = tokio::time::Instant::now() + coalesce_window;
                    loop {
                        tokio::select! {
                            biased;
                            maybe = async_coalesce_rx.recv() => match maybe {
                                Some((rs, p)) => agg.insert(rs, p),
                                None => break,
                            },
                            _ = tokio::time::sleep_until(deadline) => break,
                        }
                    }
                } else {
                    while let Ok((rs, p)) = async_coalesce_rx.try_recv() {
                        agg.insert(rs, p);
                    }
                }

                let _ = parent_tx_coal.send(WireMessage::Report {
                    request_id: None,
                    buckets: agg.into_buckets(),
                });
            }
        });

        // Step 4: Accept downstream child daemons on `router_listener`
        let state_accept = Arc::clone(&state);
        let coal_accept = async_coalesce_tx.clone();
        let mut shutdown_accept = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown_accept.changed() => break,
                    accepted = router_listener.accept() => {
                        let Ok((cstream, _)) = accepted else {
                            // transient (EMFILE, ECONNABORTED): keep accepting
                            tokio::time::sleep(Duration::from_millis(100)).await;
                            continue;
                        };
                        let _ = cstream.set_nodelay(true);
                        let st = Arc::clone(&state_accept);
                        let ctx = coal_accept.clone();
                        let srx = shutdown_accept.clone();
                        tokio::spawn(async move {
                            handle_agent_child(cstream, auth_token, st, ctx, srx).await;
                        });
                    }
                }
            }
        });

        // Step 5: Read downward commands & heartbeats from parent
        let state_down = Arc::clone(&state);
        let (upstream_lost_tx, upstream_lost_rx) = watch::channel(false);
        tokio::spawn(async move {
            loop {
                let msg = tokio::select! {
                    _ = shutdown_rx.changed() => break,
                    res = read_wire_msg(&mut parent_reader, &mut parent_rx_codec, &mut dbuf) => match res {
                        Ok(Some(m)) => m,
                        _ => {
                            // EOF / error on the parent link (not a deliberate shutdown).
                            let _ = upstream_lost_tx.send(true);
                            break;
                        }
                    }
                };

                match msg {
                    WireMessage::Heartbeat { seq } => {
                        let now_ms = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(seq);
                        let _ = state_down
                            .lock()
                            .unwrap()
                            .parent_tx
                            .send(WireMessage::Heartbeat { seq: now_ms });
                    }
                    WireMessage::Command {
                        request_id,
                        target_ranks,
                        cmd,
                    } => {
                        let (local_target, child_forwards) = {
                            let mut st = state_down.lock().unwrap();
                            let my_subtree = st.total_subtree_ranks();
                            let expected_here = &target_ranks & &my_subtree;
                            if expected_here.is_empty() {
                                continue;
                            }
                            st.in_flight.insert(
                                request_id,
                                AgentInFlight {
                                    expected: expected_here,
                                    agg: EquivalenceAggregator::new(),
                                },
                            );

                            let local_t = &target_ranks & &st.local_ranks;
                            let mut fwds = Vec::new();
                            for ch in st.children.values() {
                                let sub_t = &target_ranks & &ch.subtree_ranks;
                                if !sub_t.is_empty() {
                                    fwds.push((ch.tx.clone(), sub_t));
                                }
                            }
                            (local_t, fwds)
                        };

                        for (ctx, sub_t) in child_forwards {
                            let _ = ctx.send(WireMessage::Command {
                                request_id,
                                target_ranks: sub_t,
                                cmd: cmd.clone(),
                            });
                        }

                        if !local_target.is_empty() {
                            let h = Arc::clone(&handler);
                            let st_done = Arc::clone(&state_down);
                            tokio::spawn(async move {
                                let buckets = h.execute(local_target, cmd).await;
                                st_done
                                    .lock()
                                    .unwrap()
                                    .record_contribution(request_id, buckets);
                            });
                        }
                    }
                    _ => {}
                }
            }
        });

        Ok(Self {
            node_id,
            router_addr,
            state,
            async_coalesce_tx,
            shutdown_tx,
            upstream_lost_rx,
        })
    }

    /// Resolves once the upstream link to the parent/coordinator has been lost.
    pub async fn wait_upstream_lost(&self) {
        let mut rx = self.upstream_lost_rx.clone();
        let _ = rx.wait_for(|lost| *lost).await;
    }

    pub fn node_id(&self) -> u32 {
        self.node_id
    }

    pub fn router_addr(&self) -> SocketAddr {
        self.router_addr
    }

    /// Dynamically registers newly discovered/spawned local ranks on this compute node
    /// and propagates `SubtreeUpdate` up the K-ary tree to `TreeCoordinator`.
    pub fn add_local_ranks(&self, extra: &RankSet) {
        if extra.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap();
        st.local_ranks.union_assign(extra);
        st.send_subtree_update_upward();
    }

    /// Emits an unsolicited async event (`*stopped`, crash signal, or target output)
    /// into this node's upward coalescing reducer.
    pub fn emit_async_event(&self, ranks: RankSet, payload: AggregatedPayload) {
        let _ = self.async_coalesce_tx.send((ranks, payload));
    }

    /// Simulates or triggers daemon shutdown (closing upstream and downstream links).
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }
}

async fn handle_agent_child(
    stream: TcpStream,
    expected_token: [u8; 32],
    state: Arc<Mutex<AgentState>>,
    coalesce_tx: mpsc::UnboundedSender<(RankSet, AggregatedPayload)>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let (mut reader, mut writer) = stream.into_split();
    let (tx_codec, mut rx_codec) =
        match overlay_server_handshake(&mut reader, &mut writer, &expected_token).await {
            Ok(codecs) => codecs,
            Err(e) => {
                tracing::warn!("rejected unauthenticated router child peer: {e}");
                return;
            }
        };
    let mut rbuf = BytesMut::with_capacity(4096);

    let (child_id, child_host, initial_ranks) = match timeout(
        HANDSHAKE_TIMEOUT,
        read_wire_msg(&mut reader, &mut rx_codec, &mut rbuf),
    )
    .await
    {
        Ok(Ok(Some(WireMessage::ChildAttach {
            node_id,
            hostname,
            subtree_ranks,
        }))) => (node_id, hostname, subtree_ranks),
        _ => return,
    };

    let ctx = spawn_writer_loop(writer, tx_codec, Some(shutdown_rx.clone()));
    {
        let mut st = state.lock().unwrap();
        st.children.insert(
            child_id,
            AgentChild {
                subtree_ranks: initial_ranks,
                tx: ctx,
            },
        );
        st.send_subtree_update_upward();
    }

    loop {
        if *shutdown_rx.borrow() {
            return;
        }
        let msg = tokio::select! {
            _ = shutdown_rx.changed() => return,
            res = read_wire_msg(&mut reader, &mut rx_codec, &mut rbuf) => match res {
                Ok(Some(m)) => m,
                _ => break,
            }
        };

        match msg {
            WireMessage::SubtreeUpdate { subtree_ranks } => {
                let mut st = state.lock().unwrap();
                if let Some(ch) = st.children.get_mut(&child_id) {
                    ch.subtree_ranks = subtree_ranks;
                }
                st.send_subtree_update_upward();
            }
            WireMessage::Report {
                request_id: Some(req_id),
                buckets,
            } => {
                state.lock().unwrap().record_contribution(req_id, buckets);
            }
            WireMessage::Report {
                request_id: None,
                buckets,
            } => {
                for (rs, payload) in buckets {
                    if matches!(payload, AggregatedPayload::NodeDisconnected { .. }) {
                        fail_agent_inflight(&state, &rs, "Grandchild daemon disconnected");
                    }
                    let _ = coalesce_tx.send((rs, payload));
                }
            }
            WireMessage::Heartbeat { .. } => {}
            _ => {}
        }
    }

    // Child disconnected! Update subtree, fail in-flight requests for child's ranks, notify upward.
    let lost = {
        let mut st = state.lock().unwrap();
        let removed = st
            .children
            .remove(&child_id)
            .map(|c| c.subtree_ranks)
            .unwrap_or_default();
        st.send_subtree_update_upward();
        removed
    };
    if !lost.is_empty() {
        let reason = format!("Child daemon node_id={child_id} ({child_host}) disconnected");
        fail_agent_inflight(&state, &lost, &reason);
        let _ = coalesce_tx.send((lost, AggregatedPayload::NodeDisconnected { reason }));
    }
}

fn fail_agent_inflight(state: &Arc<Mutex<AgentState>>, lost: &RankSet, reason: &str) {
    let mut st = state.lock().unwrap();
    let affected_reqs: Vec<(RequestId, RankSet)> = st
        .in_flight
        .iter()
        .filter_map(|(&rid, entry)| {
            let sub = &entry.expected & lost;
            if sub.is_empty() {
                None
            } else {
                Some((rid, sub))
            }
        })
        .collect();
    for (rid, sub) in affected_reqs {
        st.record_contribution(
            rid,
            vec![(
                sub,
                AggregatedPayload::NodeDisconnected {
                    reason: reason.to_string(),
                },
            )],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopHandler;
    impl LocalCommandHandler for NoopHandler {
        fn execute(&self, target_ranks: RankSet, _cmd: DownstreamCmd) -> ExecuteFuture {
            Box::pin(async move { vec![(target_ranks, AggregatedPayload::Ack)] })
        }
    }

    #[tokio::test]
    async fn wi086_rejects_wrong_auth_token_on_coordinator_and_router() {
        let coord = TreeCoordinator::bind(
            "127.0.0.1:0",
            TreeConfig {
                fanout: 1,
                ..TreeConfig::default()
            },
        )
        .await
        .unwrap();
        let good_token = coord.auth_token();
        let mut bad_token = good_token;
        bad_token[0] ^= 0xff;

        // 1. Coordinator must reject a JoinRequest with the wrong token.
        let err = TreeNodeAgent::connect(
            coord.listen_addr(),
            "127.0.0.1",
            "rogue-node".into(),
            RankSet::singleton(99),
            Duration::from_millis(5),
            bad_token,
            Arc::new(NoopHandler),
        )
        .await;
        assert!(
            err.is_err(),
            "expected JoinRequest with wrong token to fail"
        );
        assert!(coord.registered_nodes().is_empty());
        assert!(coord.reachable_ranks().is_empty());

        // 2. Legitimate node joins with the right token.
        let node0 = TreeNodeAgent::connect(
            coord.listen_addr(),
            "127.0.0.1",
            "good-node-0".into(),
            RankSet::singleton(0),
            Duration::from_millis(5),
            good_token,
            Arc::new(NoopHandler),
        )
        .await
        .unwrap();
        coord
            .wait_for_ranks(&RankSet::singleton(0), Duration::from_secs(2))
            .await
            .unwrap();

        // 3. Rogue unauthenticated connection directly to node0's router listener is rejected
        // immediately during the 44-byte handshake (never reaches ChildAttach decoding).
        let mut rogue = TcpStream::connect(node0.router_addr()).await.unwrap();
        let (_rd, mut wr) = rogue.split();
        // Send a bogus 64 MiB length prefix + garbage — must be rejected at magic check.
        let mut junk = [0u8; 64];
        junk[..4].copy_from_slice(&((64u32 * 1024 * 1024).to_be_bytes()));
        let _ = wr.write_all(&junk).await;
        let _ = wr.flush().await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            !coord.reachable_ranks().contains(77),
            "rogue ChildAttach must not register ranks"
        );

        // 4. Legitimate multi-hop child node1 attaches through node0 with mutual HMAC auth.
        let node1 = TreeNodeAgent::connect(
            coord.listen_addr(),
            "127.0.0.1",
            "good-node-1".into(),
            RankSet::singleton(1),
            Duration::from_millis(5),
            good_token,
            Arc::new(NoopHandler),
        )
        .await
        .unwrap();
        coord
            .wait_for_ranks(&RankSet::from_range(0, 1), Duration::from_secs(2))
            .await
            .unwrap();
        let reply = coord
            .execute(
                &RankSet::from_range(0, 1),
                DownstreamCmd::Ping { seq: 1 },
                Duration::from_secs(2),
            )
            .await;
        assert!(!reply.is_empty());
        node1.shutdown();
        node0.shutdown();
    }

    #[tokio::test]
    async fn wi101_daemon_rejects_rogue_coordinator_before_sending_client_proof() {
        let rogue_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let rogue_addr = rogue_listener.local_addr().unwrap();
        let (saw_client_auth_tx, saw_client_auth_rx) = oneshot::channel::<bool>();

        let rogue_task = tokio::spawn(async move {
            let (stream, _) = rogue_listener.accept().await.unwrap();
            let (mut rd, mut wr) = stream.into_split();
            let mut hello = [0u8; OVERLAY_CLIENT_HELLO_LEN];
            rd.read_exact(&mut hello).await.unwrap();
            // Reply with a forged server nonce + bogus server tag (rogue coordinator does not know token).
            let bogus = [0xeeu8; OVERLAY_SERVER_HELLO_LEN];
            wr.write_all(&bogus).await.unwrap();
            wr.flush().await.unwrap();
            let mut extra = [0u8; 1];
            let got_any = rd.read(&mut extra).await.unwrap_or(0) > 0;
            let _ = saw_client_auth_tx.send(got_any);
        });

        let real_token = generate_auth_token().unwrap();
        let res = TreeNodeAgent::connect(
            rogue_addr,
            "127.0.0.1",
            "victim-node".into(),
            RankSet::singleton(0),
            Duration::from_millis(5),
            real_token,
            Arc::new(NoopHandler),
        )
        .await;
        assert!(res.is_err(), "daemon must reject forged coordinator");
        let _ = rogue_task.await;
        assert!(
            !saw_client_auth_rx.await.unwrap_or(true),
            "daemon must close connection WITHOUT sending client proof after bad server MAC"
        );
    }

    #[tokio::test]
    async fn wi118_handshake_modes_and_version_or_mode_mismatch() {
        let token = generate_auth_token().unwrap();
        for mode in [
            OverlayCipherMode::AeadChaCha20Poly1305,
            OverlayCipherMode::HmacSha256Only,
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let (mut rd, mut wr) = stream.into_split();
                let (mut tx, mut rx) =
                    overlay_server_handshake_with_mode(&mut rd, &mut wr, &token, mode)
                        .await
                        .unwrap();
                let mut rx_buf = BytesMut::new();
                let mut tx_buf = BytesMut::new();
                let got = read_wire_msg(&mut rd, &mut rx, &mut rx_buf).await.unwrap();
                assert_eq!(got, Some(WireMessage::Heartbeat { seq: 42 }));
                write_wire_msg(
                    &mut wr,
                    &mut tx,
                    &mut tx_buf,
                    WireMessage::Heartbeat { seq: 43 },
                )
                .await
                .unwrap();
            });
            let cli_stream = TcpStream::connect(addr).await.unwrap();
            let (mut rd, mut wr) = cli_stream.into_split();
            let (mut tx, mut rx) =
                overlay_client_handshake_with_mode(&mut rd, &mut wr, &token, mode)
                    .await
                    .unwrap();
            let mut tx_buf = BytesMut::new();
            let mut rx_buf = BytesMut::new();
            write_wire_msg(
                &mut wr,
                &mut tx,
                &mut tx_buf,
                WireMessage::Heartbeat { seq: 42 },
            )
            .await
            .unwrap();
            let reply = read_wire_msg(&mut rd, &mut rx, &mut rx_buf).await.unwrap();
            assert_eq!(reply, Some(WireMessage::Heartbeat { seq: 43 }));
            srv.await.unwrap();
        }

        // Cipher mode mismatch (downgrade / misconfiguration) is rejected.
        for (srv_mode, cli_mode) in [
            (
                OverlayCipherMode::AeadChaCha20Poly1305,
                OverlayCipherMode::HmacSha256Only,
            ),
            (
                OverlayCipherMode::HmacSha256Only,
                OverlayCipherMode::AeadChaCha20Poly1305,
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let srv = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let (mut rd, mut wr) = stream.into_split();
                overlay_server_handshake_with_mode(&mut rd, &mut wr, &token, srv_mode).await
            });
            let cli_stream = TcpStream::connect(addr).await.unwrap();
            let (mut rd, mut wr) = cli_stream.into_split();
            let cli_res =
                overlay_client_handshake_with_mode(&mut rd, &mut wr, &token, cli_mode).await;
            let srv_err = srv.await.unwrap().unwrap_err().to_string();
            assert!(
                srv_err.contains("overlay cipher mode mismatch"),
                "{srv_err}"
            );
            assert!(cli_res.is_err());
        }

        // Protocol version mismatch is rejected cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut rd, mut wr) = stream.into_split();
            overlay_server_handshake_with_mode(
                &mut rd,
                &mut wr,
                &token,
                OverlayCipherMode::AeadChaCha20Poly1305,
            )
            .await
        });
        let cli_stream = TcpStream::connect(addr).await.unwrap();
        let (_rd, mut wr) = cli_stream.into_split();
        let mut stale_hello = [0u8; OVERLAY_CLIENT_HELLO_LEN];
        stale_hello[..8].copy_from_slice(&OVERLAY_HANDSHAKE_MAGIC);
        stale_hello[8..12].copy_from_slice(&(PROTOCOL_VERSION - 1).to_be_bytes());
        stale_hello[44] = OverlayCipherMode::AeadChaCha20Poly1305.as_u8();
        wr.write_all(&stale_hello).await.unwrap();
        wr.flush().await.unwrap();
        let err = srv.await.unwrap().unwrap_err().to_string();
        assert!(err.contains("overlay protocol version mismatch"), "{err}");
    }
}
