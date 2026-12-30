// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Stratum work source for Cuckaroo29 pools (LuckyPool dialect).
//
// Protocol (reverse-engineered against taric29-ca.luckypool.io:3110 and its
// migrated front name ca.lproute.com:3111): JSON-RPC 2.0 over
// plain TCP, one JSON object per line, OBJECT-form params (array form is
// rejected with "Wallet is missing").
//
//   login  → {"id":N,"jsonrpc":"2.0","method":"login",
//             "params":{"agent":...,"login":"`<wallet>`.`<worker>`","pass":""}}
//            reply carries the session id AND the first job:
//            {"result":{"id":"<session>","job":{...},"status":"OK"}}
//   jobs   → pushed on tip moves / target changes; no getjobs method exists.
//   submit → {"method":"submit","params":{"id":"<session>","job_id":...,
//             "nonce":"%016x","pow":[42 ascending u32s],"result":"`<hex>`"}}
//            result = BLAKE2b-256 of the 153-byte packed proof.
//
// No keepalive: a logged-in connection may sit idle with zero traffic and
// stay open. Silence policy follows TARI.Miner's pool miner:
// no job within JOB_SILENCE_SECS → relogin; repeated silences back off
// exponentially, capped.

use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use tracing::{debug, info, warn};

/// A unit of work pushed by the pool. `blob` is the 32-byte pre-PoW mining
/// hash, exactly what the solver's --mining-hash takes.
#[derive(Debug, Clone)]
pub struct PoolJob {
    pub job_id: String,
    /// Pre-PoW mining hash (64 hex chars).
    pub blob_hex: String,
    /// Template height reported by the pool (informational, the pool builds
    /// blocks server-side; the miner never assembles them locally).
    pub height: u64,
    /// 16-hex target. `b81e85eb51b81e05` = difficulty 1 (minimum): at that
    /// floor every valid cycle is a share and the pool does all verification.
    /// LuckyPool currently starts higher (difficulty 30 on 3111, vardiff).
    pub target_hex: String,
    /// Nonce prefix ("xn" field): hex bytes that must equal the nonce's high
    /// bytes, shares with any other nonce are rejected as low-difficulty.
    /// Empty = no constraint (the solver then mines the full nonce space).
    pub xn_hex: String,
}

impl PoolJob {
    /// Difficulty implied by the 16-hex target, parsed as little-endian bytes,
    /// verified live: target "b81e85eb51b81e05" byte-reversed is
    /// 0x051eb851eb851eb8 = 2^64/50, and TARI.Miner (which reads the bytes
    /// last-pair-first) reports diff 50 for the same job. Big-endian parsing
    /// would yield diff 1 and every submitted share would come back
    /// "Invalid share (low diff)". A malformed/zero target yields 0 (caller
    /// treats that as "no work").
    pub fn target_difficulty(&self) -> u64 {
        let hex = self.target_hex.trim();
        if hex.len() != 16 {
            return 0;
        }
        let mut bytes = [0u8; 8];
        for i in 0..8 {
            match u8::from_str_radix(&hex[2 * i..2 * i + 2], 16) {
                Ok(b) => bytes[i] = b,
                Err(_) => return 0,
            }
        }
        let target = u64::from_le_bytes(bytes);
        if target == 0 {
            return 0;
        }
        (u64::MAX / target).max(1)
    }
}

/// Parse a job object out of any line that contains one. Shapes seen live from
/// LuckyPool (verified live):
///   login reply:  {"result":{"id":...,"job":{...}}}
///   job push:     {"jsonrpc":"2.0","method":"job","params":{...job fields...}}
/// The push shape is why older builds never saw new work: only top-level and
/// result.job were checked, so every ~60 s push was silently dropped and the
/// miner kept working an expired blob until it began failing "Job not found".
/// Returns None when the line carries no usable job (e.g. a submit reply).
fn parse_job(v: &serde_json::Value) -> Option<PoolJob> {
    let obj = v.get("job").or_else(|| v.get("params")).unwrap_or(v);
    let job_id = obj.get("job_id")?.as_str()?.to_string();
    let blob_hex = obj.get("blob")?.as_str()?.to_string();
    // Length AND hex-ness: a non-hex blob passes nothing here and would fail
    // opaquely at the solver. Same for target/xn below, their consumers use
    // from_str_radix, where a stray character silently parses as 0.
    let is_hex = |s: &str| s.len().is_multiple_of(2) && s.chars().all(|c| c.is_ascii_hexdigit());
    if blob_hex.len() != 64 || !is_hex(&blob_hex) {
        return None;
    }
    let height = obj.get("height").and_then(|h| h.as_u64()).unwrap_or(0);
    // `target` may be absent on a push that only rotates the job id, in that
    // case the caller keeps the previous target (see PoolClient::apply_job).
    let target_hex = obj
        .get("target")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    if !target_hex.is_empty() && !is_hex(&target_hex) {
        return None;
    }
    // `xn` (nonce prefix) may also be absent on a push, same keep-previous rule.
    let xn_hex = obj
        .get("xn")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if !xn_hex.is_empty() && !is_hex(&xn_hex) {
        return None;
    }
    Some(PoolJob {
        job_id,
        blob_hex,
        height,
        target_hex,
        xn_hex,
    })
}

/// One outstanding submit: the data needed to log an honest accept/reject line.
struct PendingSubmit {
    job_id: String,
    nonce: u64,
    difficulty: u64,
}

/// The stratum protocol state (connection-independent). Owns session id, the
/// current job, and share counters; a `PoolSession` task drives one TCP stream
/// against it. Multiple sessions can be created over time (reconnects), the
/// mining loop holds this struct for its whole life.
pub struct PoolClient {
    host: String,
    port: u16,
    wallet: String,
    worker_id: String,
    /// Separator in the login string (`<wallet>`.<worker_id>). Default ".",
    /// LuckyPool's wallet validator (verified live). Empty at construction
    /// falls back to ".".
    worker_separator: String,
    pass: String,
    /// Session id from the login reply, echoed in every submit's "id" field.
    session_id: tokio::sync::Mutex<Option<String>>,
    /// Latest job (the reader updates it on pushes; the mining loop reads it).
    current_job: tokio::sync::Mutex<Option<PoolJob>>,
    /// Monotonic job sequence, a new job bumps this, which is what tells the
    /// mining loop to restart its solvers with fresh work.
    pub job_seq: AtomicU64,
    /// Last time any line arrived from the pool (silence detection).
    last_rx_at: tokio::sync::Mutex<Instant>,
    /// When the CURRENT job was applied (login reply or push). The pool
    /// rotates jobs server-side and does not always push them, a stale job
    /// eventually expires ("Job not found" rejections), so this is tracked
    /// separately from last_rx_at: submit replies keep the connection alive
    /// but never refresh the work.
    job_applied_at: tokio::sync::Mutex<Instant>,
    /// Request-id counter for submits (id-correlated share accounting; only
    /// replies matching a pending id touch stats).
    next_submit_id: AtomicU64,
    pending_submits: tokio::sync::Mutex<HashMap<u64, PendingSubmit>>,
    /// Share counters (read by the API / monitor).
    pub shares_good: Arc<AtomicU64>,
    pub shares_bad: Arc<AtomicU64>,
    /// When set, share accept/reject replies are ALSO credited into the
    /// process-wide Metrics so the console rate line and API see them. Set by
    /// mining_supervisor after construction (tests leave it None).
    metrics: Option<Arc<crate::metrics::Metrics>>,
    /// Rejections counted since the last job change (for the one-line summary
    /// flushed on job rotation, per-share warn lines spam the console when
    /// the pool's share target makes most cycles invalid).
    rejections_since_job: AtomicU64,
    /// Last rejection error text (kept for the summary line).
    last_rejection_err: tokio::sync::Mutex<Option<String>>,
}

/// How long without any traffic from the pool before silence is declared and
/// relogin. TARI.Miner uses 20 s for job waits, and these connections are verified
/// to stay open indefinitely, so this is a safety net, not a heartbeat.
const JOB_SILENCE_SECS: u64 = 120;
/// All pool I/O is bounded: TCP connect, the login handshake, and every
/// session read/write. A pool that accepts and then stalls (or streams bytes
/// forever without a newline) must fail the session and count a strike, not
/// hang the supervisor or grow an unbounded buffer. These bounds only ever
/// fire on a broken/hostile peer, normal pools answer in well under a
/// second and lines are tiny.
const CONNECT_TIMEOUT_SECS: u64 = 10;
const HANDSHAKE_TIMEOUT_SECS: u64 = 10;
/// Handshake buffer cap: 64 KiB, far above the <2 KiB observed login reply,
/// leaving headroom for pools that prepend banners; more than that means the
/// peer is not speaking stratum (or is flooding), disconnect.
const MAX_HANDSHAKE_BYTES: usize = 64 * 1024;
/// Session line cap: stratum lines are small JSON objects. A "line" longer
/// than this (no newline seen) is a flood, not protocol, disconnect.
const MAX_LINE_BYTES: usize = 1024 * 1024;
/// Write bound: shares are < 1 KiB; if the peer stops reading for this long
/// the send buffer is full and the connection is effectively dead.
const WRITE_TIMEOUT_SECS: u64 = 30;
/// How long without a new job before relogin happens anyway. The pool rotates jobs
/// server-side and does not always push them: one job can sit unpushed
/// until its shares start failing with "Job not found". Submit replies
/// keep the connection alive (silence detection never fires), so without
/// this clock an expired job would be mined forever.
const JOB_STALE_SECS: u64 = 600;
/// Cap on unanswered share submissions. Submits are correlated by id and
/// removed when the reply arrives; a pool that keeps accepting shares but
/// never answers would otherwise grow this map at the share rate for the
/// life of the session. At the cap, new shares are dropped with an error
/// (bounded memory beats unbounded state on a hostile/broken peer).
const MAX_PENDING_SUBMITS: usize = 256;

impl PoolClient {
    /// Parse `host:port`. Scheme prefixes are accepted and stripped,
    /// stratum+tcp://, tcp://, http://, https://. (http(s):// is a common
    /// copy-paste from the pool's web UI; without stripping it, the whole
    /// "http://host" string becomes the hostname and DNS resolution fails at
    /// connect time, after startup validation already passed.)
    pub fn parse_host_port(host_port: &str) -> anyhow::Result<(String, u16)> {
        let hp = host_port
            .trim()
            .trim_start_matches("stratum+tcp://")
            .trim_start_matches("tcp://")
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let (host, port) = hp
            .rsplit_once(':')
            .ok_or_else(|| anyhow::anyhow!("pool.url '{host_port}' must be host:port"))?;
        let port: u16 = port
            .parse()
            .map_err(|_| anyhow::anyhow!("pool.url '{host_port}': bad port '{port}'"))?;
        if host.is_empty() || port == 0 {
            return Err(anyhow::anyhow!("pool.url '{host_port}' must be host:port"));
        }
        Ok((host.to_string(), port))
    }

    pub fn new(
        host_port: &str,
        wallet: String,
        worker_id: String,
        worker_separator: String,
        pass: String,
    ) -> anyhow::Result<Self> {
        let (host, port) = Self::parse_host_port(host_port)?;
        Ok(Self {
            host,
            port,
            wallet,
            worker_id,
            worker_separator: if worker_separator.is_empty() {
                ".".to_string()
            } else {
                worker_separator
            },
            pass,
            session_id: tokio::sync::Mutex::new(None),
            current_job: tokio::sync::Mutex::new(None),
            job_seq: AtomicU64::new(0),
            last_rx_at: tokio::sync::Mutex::new(Instant::now()),
            job_applied_at: tokio::sync::Mutex::new(Instant::now()),
            next_submit_id: AtomicU64::new(100),
            pending_submits: tokio::sync::Mutex::new(HashMap::new()),
            shares_good: Arc::new(AtomicU64::new(0)),
            shares_bad: Arc::new(AtomicU64::new(0)),
            metrics: None,
            rejections_since_job: AtomicU64::new(0),
            last_rejection_err: tokio::sync::Mutex::new(None),
        })
    }

    /// "host:port" of the connected pool, used in log lines so multi-rig
    /// output can be attributed to a source.
    pub fn endpoint(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Credit share replies into the process-wide Metrics (console rate line +
    /// API). Called once by mining_supervisor after construction.
    pub fn set_metrics(&mut self, m: Arc<crate::metrics::Metrics>) {
        self.metrics = Some(m);
    }

    /// The login string sent to the pool: `<wallet>` + `sep` + `<worker>` via the
    /// shared nexus builder, bare wallet when the worker id is empty (some
    /// pools parse the whole field as an address). Default separator ".":
    /// LuckyPool's wallet validator rejects other forms (verified live).
    pub fn login_string(&self) -> String {
        nexus::stratum::login_string(&self.wallet, &self.worker_id, &self.worker_separator)
    }

    /// The current job (None until the first login succeeds).
    pub async fn current_job(&self) -> Option<PoolJob> {
        self.current_job.lock().await.clone()
    }

    /// Apply a job (from the login reply or a push). A missing `target` on a
    /// push keeps the previous target, the pool only omits it when nothing
    /// changed; same rule for `xn`. Bumps job_seq so the mining loop restarts
    /// its solvers with the new blob even if the height is unchanged.
    async fn apply_job(&self, mut job: PoolJob, from_login: bool) {
        let mut cur = self.current_job.lock().await;
        if !from_login
            && (job.target_hex.is_empty() || job.xn_hex.is_empty())
            && let Some(prev) = cur.as_ref()
        {
            if job.target_hex.is_empty() {
                job.target_hex = prev.target_hex.clone();
            }
            if job.xn_hex.is_empty() {
                job.xn_hex = prev.xn_hex.clone();
            }
        }
        *cur = Some(job);
        self.job_seq.fetch_add(1, Ordering::Relaxed);
        // Fresh work, reset the staleness clock (see job_is_stale).
        *self.job_applied_at.lock().await = Instant::now();
    }

    /// True when no NEW job has been applied for JOB_STALE_SECS. The pool
    /// rotates jobs server-side and does not always push them: a stale job
    /// eventually expires ("Job not found" rejections), so mining it wastes
    /// GPU. Submit replies keep the connection alive (last_rx_at) but never
    /// refresh the work, hence this separate clock.
    pub async fn job_is_stale(&self) -> bool {
        self.job_applied_at.lock().await.elapsed() > Duration::from_secs(JOB_STALE_SECS)
    }

    /// Serialize one share submission. `pow_data` is the solver's 153-byte
    /// packed proof; the 42 edge nonces are unpacked from it (LSB-first, 29
    /// bits each, same layout as solver/cleanroom/tari_c29_cleanroom.cpp) and `result` is
    /// BLAKE2b-256 of the packed bytes. Returns the JSON line to write plus
    /// the request id used for reply correlation.
    pub async fn build_submit(
        &self,
        job_id: &str,
        nonce: u64,
        difficulty: u64,
        pow_data: &[u8],
    ) -> anyhow::Result<(String, u64)> {
        // The solver's packed proof is exactly 153 bytes (42 edges × 29 bits,
        // LSB-first). Reject anything else here rather than indexing past the
        // end of a short buffer below.
        if pow_data.len() < 153 {
            anyhow::bail!("proof must be 153 bytes, got {}", pow_data.len());
        }
        let session = self
            .session_id
            .lock()
            .await
            .clone()
            .ok_or_else(|| anyhow::anyhow!("no pool session (not logged in)"))?;

        // Unpack the 153-byte proof into 42 ascending u32 edge nonces. The
        // solver sorts before packing, so this order is already canonical.
        let mut edges = [0u32; 42];
        let mut bit: usize = 0;
        for edge in edges.iter_mut() {
            let mut val: u32 = 0;
            for b in 0..29 {
                if (pow_data[bit >> 3] >> (bit & 7)) & 1 != 0 {
                    val |= 1u32 << b;
                }
                bit += 1;
            }
            *edge = val;
        }

        // result = BLAKE2b-256(packed proof), Blake2b with a 32-byte digest,
        // unkeyed: the same construction the fork's cuckaroo difficulty uses
        // (Blake2b::<U32>, where U32 is the generic-array length type).
        use blake2::Digest;
        type B2b256 = blake2::Blake2b<generic_array::typenum::U32>;
        let mut h = B2b256::new();
        h.update(pow_data);
        let result_hex = hex::encode(h.finalize());

        let id = self.next_submit_id.fetch_add(1, Ordering::Relaxed);
        // serde_json can't serialize [u32; 42] directly (arrays > 32), use a Vec.
        let req = serde_json::json!({
            "id": id,
            "jsonrpc": "2.0",
            "method": "submit",
            "params": {
                "id": session,
                "job_id": job_id,
                "nonce": format!("{nonce:016x}"),
                "pow": edges.to_vec(),
                "result": result_hex,
            }
        });
        let mut pending = self.pending_submits.lock().await;
        if pending.len() >= MAX_PENDING_SUBMITS {
            anyhow::bail!(
                "pool has {} unanswered submits; dropping share (session is stalled)",
                pending.len()
            );
        }
        pending.insert(
            id,
            PendingSubmit {
                job_id: job_id.to_string(),
                nonce,
                difficulty,
            },
        );
        Ok((req.to_string(), id))
    }

    /// Handle one line from the pool (called by the session task). Routes jobs
    /// to `job_tx` and correlates submit replies into the share counters.
    pub async fn handle_line(&self, line: &str, job_tx: &tokio::sync::mpsc::UnboundedSender<u64>) {
        *self.last_rx_at.lock().await = Instant::now();
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            debug!(%line, "pool: non-JSON line");
            return;
        };

        // A job push (top-level, under result, or in a method:"job" params).
        if let Some(job) = parse_job(&v) {
            let height = job.height;
            // Flush the rejection summary for the outgoing job before the new
            // one replaces it (one line per job instead of per-share warns).
            self.flush_rejection_summary().await;
            self.apply_job(job, false).await;
            let seq = self.job_seq.load(Ordering::Relaxed);
            info!(height, "pool pushed a new job");
            let _ = job_tx.send(seq);
            return;
        }

        // A submit reply: only count it if its id matches an outstanding
        // submit (id-correlated accounting, errors from anything else are
        // debug-logged and never touch share stats).
        let Some(id) = v.get("id").and_then(|i| i.as_u64()) else {
            return;
        };
        let mut pending = self.pending_submits.lock().await;
        let Some(sub) = pending.remove(&id) else {
            debug!(%line, "pool: reply for unknown id (ignored)");
            return;
        };
        // `error:null` = success on pools that always include the key (Kryptex).
        if v.get("error").is_some_and(|e| !e.is_null()) {
            self.shares_bad.fetch_add(1, Ordering::Relaxed);
            if let Some(m) = &self.metrics {
                m.record_share_rejected();
            }
            // Aggregate: bump the per-job counter and remember the last error;
            // one summary line is flushed when the job rotates, there is no
            // shutdown flush, so a rejection in the final job's tail is not
            // summarized, instead of a warn per share (rejections can run at
            // ~15/min).
            self.rejections_since_job.fetch_add(1, Ordering::Relaxed);
            *self.last_rejection_err.lock().await = Some(v["error"].to_string());
        } else {
            // Accepts arrive as result:true or a {"status":"OK"} object,
            // anything without an error counts (TARI.Miner accepts both).
            self.shares_good.fetch_add(1, Ordering::Relaxed);
            if let Some(m) = &self.metrics {
                m.record_share_accepted();
            }
            // Console line in every mode (an accepted share must never be
            // hidden by the display); the tracing line keeps the file log's
            // structured record when its filter allows it.
            crate::work::highlight_green(&format!(
                "share accepted by pool job={} nonce={:#018x} difficulty={} | pool: {}",
                sub.job_id,
                sub.nonce,
                sub.difficulty,
                self.endpoint()
            ));
            info!(
                job_id = %sub.job_id,
                nonce = sub.nonce,
                difficulty = sub.difficulty,
                "share accepted by pool"
            );
        }
    }

    /// Flush the per-job rejection summary (one warn line instead of one per
    /// rejected share). Called when a new job replaces the current one.
    async fn flush_rejection_summary(&self) {
        let n = self.rejections_since_job.swap(0, Ordering::Relaxed);
        if n == 0 {
            return;
        }
        let err = self.last_rejection_err.lock().await.take();
        warn!(rejected = n, last_err = ?err, "shares rejected by pool (summary for previous job)");
    }

    /// True when no line has arrived from the pool for JOB_SILENCE_SECS.
    pub async fn is_silent(&self) -> bool {
        self.last_rx_at.lock().await.elapsed() > Duration::from_secs(JOB_SILENCE_SECS)
    }
}

/// Handles the mining loop uses to talk to a live pool session.
pub struct SessionHandles {
    /// New-job notifications (carries the bumped job_seq). The mining loop
    /// restarts its solvers when this fires; it returns None when the session
    /// task exits (peer closed / I/O error / all submit senders dropped), so
    /// EOF is the disconnect signal.
    pub job_rx: tokio::sync::mpsc::UnboundedReceiver<u64>,
    /// Submit lines to write to the pool (one JSON object per line). Hold at
    /// least one sender for as long as the session should stay alive, when
    /// every sender is dropped, the session task closes the connection.
    pub submit_tx: tokio::sync::mpsc::UnboundedSender<String>,
}

/// One live TCP session against a pool. A thin edgecase wrapper around the
/// shared async session core (`nexus::stratum_async`): the generic machinery
/// (bounded connect, bounded handshake with leftover re-injection, select-loop
/// task with capped reads and bounded writes, event routing) lives there; the
/// C29 dialect (login frame, handshake reply parsing, line routing) is
/// implemented below. `SessionHandles` keeps its pre-migration shape, and the
/// error strings are byte-identical to the original session (log output is a
/// contract).
pub async fn spawn_session(client: Arc<PoolClient>) -> anyhow::Result<SessionHandles> {
    let cfg = nexus::stratum_async::SessionConfig {
        connect_timeout: Duration::from_secs(CONNECT_TIMEOUT_SECS),
        handshake_timeout: Duration::from_secs(HANDSHAKE_TIMEOUT_SECS),
        max_handshake_bytes: MAX_HANDSHAKE_BYTES,
        max_line_bytes: MAX_LINE_BYTES,
        write_timeout: Duration::from_secs(WRITE_TIMEOUT_SECS),
    };
    let handles =
        nexus::stratum_async::spawn_session(&client.host, client.port, Arc::clone(&client), cfg)
            .await
            .map_err(anyhow::Error::msg)?;
    Ok(SessionHandles {
        job_rx: handles.event_rx,
        submit_tx: handles.submit_tx,
    })
}

impl nexus::stratum_async::StratumDialect for PoolClient {
    type Event = u64;

    /// Login frame: object-form params (array form is rejected by this
    /// pool). The reply carries the session id AND the first job.
    fn login_frame(&self) -> String {
        serde_json::json!({
            "id": 1,
            "jsonrpc": "2.0",
            "method": "login",
            "params": {
                "agent": format!("edgecase/{}", env!("CARGO_PKG_VERSION")),
                "login": self.login_string(),
                "pass": self.pass.clone(),
            }
        })
        .to_string()
    }

    /// Parse the login reply. Note: Kryptex includes `"error":null` in
    /// success replies (LuckyPool omits the key entirely), so a bare `Some`
    /// check would reject every good login. An error is the key PRESENT with
    /// a non-null value.
    async fn on_handshake_reply(&self, line: &str) -> Result<(), String> {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            return Err(format!("pool rejected login: {err}"));
        }
        let session_id = v
            .get("result")
            .and_then(|r| r.get("id"))
            .and_then(|id| id.as_str())
            .ok_or_else(|| format!("login reply has no session id: {}", truncate_json(&v)))?;
        *self.session_id.lock().await = Some(session_id.to_string());

        // The login reply carries the first job.
        let job = parse_job(&v["result"])
            .ok_or_else(|| format!("login reply has no job: {}", truncate_json(&v)))?;
        self.apply_job(job, true).await;
        *self.last_rx_at.lock().await = Instant::now();
        let height = self.current_job().await.map(|j| j.height);
        info!(session_id, height, "pool login OK");
        Ok(())
    }

    /// Route a post-handshake line: job pushes and id-correlated submit
    /// replies (accept/reject classification).
    async fn on_line(&self, line: &str, events: &tokio::sync::mpsc::UnboundedSender<u64>) {
        self.handle_line(line, events).await;
    }
}

fn truncate_json(v: &serde_json::Value) -> String {
    let s = v.to_string();
    if s.len() <= 200 {
        return s;
    }
    // Pool-controlled text: cutting at a raw byte offset would panic if a
    // multi-byte UTF-8 char straddles byte 200. Truncate on a char boundary.
    let cut = s
        .char_indices()
        .take_while(|(i, _)| *i < 200)
        .map(|(i, c)| i + c.len_utf8())
        .last()
        .unwrap_or(0);
    format!("{}…", &s[..cut])
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexus::stratum_async::read_line_capped;
    use tokio::io::BufReader;

    #[test]
    fn parses_login_reply_job_shape() {
        // Exact shape from taric29-ca.luckypool.io:3110.
        let v: serde_json::Value = serde_json::from_str(
            r#"{"id":1,"jsonrpc":"2.0","result":{"id":"587a1c9157c482f3",
               "job":{"algo":"cuckaroo","blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2",
               "height":360031,"job_id":"1c7e1511544d3b13","target":"b81e85eb51b81e05","xn":"5d26"},
               "status":"OK"}}"#,
        )
        .unwrap();
        let job = parse_job(&v["result"]).expect("job parses");
        assert_eq!(job.job_id, "1c7e1511544d3b13");
        assert_eq!(job.height, 360031);
        // The job's "xn" field is a nonce prefix constraint (shares with any
        // other high bytes are rejected as low-difficulty).
        assert_eq!(job.xn_hex, "5d26");
        // b81e85eb51b81e05 read little-endian = 0x051eb851eb851eb8 = 2^64/50
        // → difficulty 50. Verified live: TARI.Miner reported
        // diff=50 for a job with exactly this target, and big-endian parsing
        // (diff 1) caused widespread "Invalid share (low diff)" rejections.
        assert_eq!(job.target_difficulty(), 50);
    }

    #[test]
    fn parses_pushed_job_at_root() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2",
               "height":360032,"job_id":"deadbeefcafe0001","target":"b81e85eb51b81e05"}"#,
        )
        .unwrap();
        let job = parse_job(&v).expect("root-level job parses");
        assert_eq!(job.job_id, "deadbeefcafe0001");
    }

    #[test]
    fn parse_job_rejects_non_hex_blob() {
        // A pool dialect sending non-hex in `blob` must yield no job at all,
        // it would pass through and fail opaquely at the solver.
        let v = serde_json::json!({
            "job_id": "j1",
            "blob": "20xx4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2",
            "height": 1,
        });
        assert!(parse_job(&v).is_none(), "non-hex blob must be rejected");
    }

    #[test]
    fn parse_job_rejects_non_hex_target() {
        // target/xn feed from_str_radix, where a stray character silently
        // parses as 0, i.e. 'no work' with a stale constraint. Reject them.
        let blob = "203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2";
        let v = serde_json::json!({
            "job_id": "j1", "blob": blob, "height": 1, "target": "b81e85eb51b81ezz",
        });
        assert!(parse_job(&v).is_none(), "non-hex target must be rejected");
        let v2 = serde_json::json!({
            "job_id": "j1", "blob": blob, "height": 1, "xn": "5q",
        });
        assert!(parse_job(&v2).is_none(), "non-hex xn must be rejected");
    }

    #[test]
    fn truncate_json_cuts_on_char_boundary() {
        // >200 bytes whose byte 200 falls inside a multi-byte UTF-8 char.
        // A raw slice would panic here; pool-controlled text must not be
        // able to crash the miner.
        let v = serde_json::json!({ "x": "a".to_string() + &"é".repeat(120) });
        let s = truncate_json(&v);
        assert!(s.chars().count() < 210);
        assert!(s.ends_with('…'));
        assert!(s.len() <= 204);
    }

    // ---- read_line_capped (the session flood guard) ----

    #[tokio::test]
    async fn read_line_capped_delivers_lines_and_eof() {
        let mut reader: BufReader<std::io::Cursor<&[u8]>> =
            BufReader::new(std::io::Cursor::new(b"line one\npartial" as &[u8]));
        let mut buf = Vec::new();
        let n = read_line_capped(&mut reader, &mut buf, 1024).await.unwrap();
        assert_eq!(&buf, b"line one");
        assert_eq!(n, 9);
        buf.clear();
        // EOF delivers the trailing partial line (no newline).
        let n = read_line_capped(&mut reader, &mut buf, 1024).await.unwrap();
        assert_eq!(&buf, b"partial");
        assert_eq!(n, 7);
        buf.clear();
        let n = read_line_capped(&mut reader, &mut buf, 1024).await.unwrap();
        assert_eq!(n, 0, "clean EOF");
    }

    #[tokio::test]
    async fn read_line_capped_errors_past_cap_without_newline() {
        // read_line must not block until a newline, or a newline-less
        // flood grew the session buffer without limit. The capped reader
        // must error out instead.
        let data = vec![b'a'; MAX_LINE_BYTES + 1];
        let mut reader: BufReader<std::io::Cursor<Vec<u8>>> =
            BufReader::new(std::io::Cursor::new(data));
        let mut buf = Vec::new();
        let err = read_line_capped(&mut reader, &mut buf, MAX_LINE_BYTES)
            .await
            .expect_err("cap must trip before the buffer grows past it");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(buf.len() <= MAX_LINE_BYTES + 4096, "buffer stayed bounded");
    }

    #[tokio::test]
    async fn login_handshake_flood_is_rejected() {
        // A peer that accepts TCP and then sprays bytes with no newline must
        // fail the login fast with a clear error (bounded handshake buffer).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 || buf[..n].contains(&b'\n') {
                    break;
                }
            }
            let flood = vec![b'x'; MAX_HANDSHAKE_BYTES + 1024];
            let _ = sock.write_all(&flood).await;
        });
        let client = Arc::new(
            PoolClient::new(
                &format!("127.0.0.1:{}", addr.port()),
                "WALLET".into(),
                "w".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        let err = match spawn_session(client).await {
            Err(e) => e,
            Ok(_) => panic!("flood must abort login"),
        };
        assert!(
            err.to_string().contains("no newline during login"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn oversized_session_line_disconnects() {
        // A hostile pool streaming >1 MiB without a newline must not
        // grow the session reader's buffer without limit. The cap
        // errors the reader, the task exits, and job_rx sees EOF.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        const LOGIN_REPLY: &str = r#"{"id":1,"jsonrpc":"2.0","result":{"id":"sess-1","job":{"algo":"cuckaroo","blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2","height":360031,"job_id":"1c7e1511544d3b13","target":"b81e85eb51b81e05"},"status":"OK"}}"#;

        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 || buf[..n].contains(&b'\n') {
                    break;
                }
            }
            // Valid login reply line first...
            let mut out = LOGIN_REPLY.as_bytes().to_vec();
            out.push(b'\n');
            // ...then a flood with no newline.
            out.extend(std::iter::repeat_n(b'x', MAX_LINE_BYTES + 1024));
            let _ = sock.write_all(&out).await;
            // Hold the connection open, the miner must disconnect on its own.
            tokio::time::sleep(Duration::from_secs(10)).await;
        });

        let client = Arc::new(
            PoolClient::new(
                &format!("127.0.0.1:{}", addr.port()),
                "WALLET".into(),
                "w".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        let mut handles = spawn_session(client).await.unwrap();
        // The flood sits in the re-injected leftover, right behind the login
        // reply: the session reader trips the cap and exits. job_rx sees EOF
        // promptly instead of the buffer growing without limit.
        let eof = tokio::time::timeout(Duration::from_secs(5), handles.job_rx.recv())
            .await
            .expect("flood did not disconnect the session")
            .is_none();
        assert!(eof, "job_rx must see EOF after the flood");
    }

    #[tokio::test]
    async fn build_submit_rejects_short_proof() {
        // The unpack loop indexes pow_data up to byte 152; a shorter proof
        // would panic the mining task instead of erroring.
        let client = PoolClient::new(
            "p:1",
            "W".to_string(),
            String::new(),
            String::new(),
            "w".to_string(),
        )
        .expect("client");
        let err = client
            .build_submit("job", 0, 1, &[0u8; 152])
            .await
            .expect_err("short proof must be rejected");
        assert!(err.to_string().contains("153 bytes"), "{err}");
    }

    #[tokio::test]
    async fn login_reply_with_trailing_bytes_in_same_segment_is_not_lost() {
        // A pool may send the login reply AND a job push in one TCP segment.
        // The handshake reads past the first newline, those trailing bytes
        // must be re-injected into the session reader, not discarded (they
        // must not be lost until the next ~60s push).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        const LOGIN_REPLY: &str = r#"{"id":1,"jsonrpc":"2.0","result":{"id":"sess-1","job":{"algo":"cuckaroo","blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2","height":360031,"job_id":"1c7e1511544d3b13","target":"b81e85eb51b81e05"},"status":"OK"}}"#;
        const PUSH: &str = r#"{"blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2","height":360032,"job_id":"deadbeefcafe0001","target":"b81e85eb51b81e05"}"#;

        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut sock, _) = listener.accept().await.unwrap();
            // Drain the login request line.
            let mut buf = [0u8; 4096];
            loop {
                let n = match sock.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => return,
                };
                if buf[..n].contains(&b'\n') {
                    break;
                }
            }
            // Reply + push in ONE write → same segment on loopback.
            let mut out = String::new();
            out.push_str(LOGIN_REPLY);
            out.push('\n');
            out.push_str(PUSH);
            out.push('\n');
            sock.write_all(out.as_bytes()).await.unwrap();
            // Hold the connection open so the session task stays alive.
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let client = Arc::new(
            PoolClient::new(
                &format!("127.0.0.1:{}", addr.port()),
                "WALLET".into(),
                "w".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        let mut handles = spawn_session(client).await.unwrap();

        // The pushed job (same segment as the login reply) must reach the
        // session task. Login applied pre-task bumps job_seq to 1; this push
        // bumps it to 2 and sends that value. The bytes must
        // not be discarded, or this times out.
        let seq = tokio::time::timeout(Duration::from_secs(5), handles.job_rx.recv())
            .await
            .expect("pushed job in same segment as login reply was lost")
            .expect("session task exited");
        assert_eq!(seq, 2);
    }

    #[test]
    fn rejects_bad_blob_lengths() {
        let v: serde_json::Value = serde_json::json!({
            "blob": "abc", "height": 1, "job_id": "x", "target": "b81e85eb51b81e05"
        });
        assert!(parse_job(&v).is_none());
    }

    #[test]
    fn target_difficulty_math() {
        // floor((2^64-1)/target), the pool's own formula (TARI.Miner's
        // target_hex_to_diff), clamped to >= 1.
        let j = PoolJob {
            job_id: String::new(),
            blob_hex: "00".repeat(32),
            height: 0,
            target_hex: "b81e85eb51b81e05".to_string(), // LE → diff 50 (see below)
            xn_hex: String::new(),
        };
        assert_eq!(j.target_difficulty(), 50);

        // Little-endian byte order: "ffffffffffffffff" LE = 2^64-1 → diff 1.
        let j = PoolJob {
            job_id: String::new(),
            blob_hex: "00".repeat(32),
            height: 0,
            target_hex: "ffffffffffffffff".to_string(),
            xn_hex: String::new(),
        };
        assert_eq!(j.target_difficulty(), 1);

        // "0100000000000000" LE = 0x01 → target 1 → diff u64::MAX (matches
        // TARI.Miner's tari_pool_protocol_test vector).
        let j = PoolJob {
            job_id: String::new(),
            blob_hex: "00".repeat(32),
            height: 0,
            target_hex: "0100000000000000".to_string(),
            xn_hex: String::new(),
        };
        assert_eq!(j.target_difficulty(), u64::MAX);

        let j = PoolJob {
            job_id: String::new(),
            blob_hex: "00".repeat(32),
            height: 0,
            target_hex: "zzz".to_string(), // malformed → 0 (no work)
            xn_hex: String::new(),
        };
        assert_eq!(j.target_difficulty(), 0);
    }

    #[test]
    fn login_string_uses_dot_separator() {
        let c = PoolClient::new(
            "h.example:1",
            "WALLET".into(),
            "worker-1".into(),
            String::new(),
            String::new(),
        )
        .unwrap();
        assert_eq!(c.login_string(), "WALLET.worker-1");
        let c = PoolClient::new(
            "h.example:1",
            "WALLET".into(),
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
        assert_eq!(c.login_string(), "WALLET");
    }

    #[test]
    fn host_port_parsing() {
        assert_eq!(
            PoolClient::parse_host_port("taric29-ca.luckypool.io:3110").unwrap(),
            ("taric29-ca.luckypool.io".to_string(), 3110)
        );
        assert_eq!(
            PoolClient::parse_host_port("stratum+tcp://h.example:4567").unwrap(),
            ("h.example".to_string(), 4567)
        );
        // http(s):// is a common copy-paste from the pool's web UI, must be
        // stripped, not treated as part of the hostname.
        assert_eq!(
            PoolClient::parse_host_port("http://taric29-ca.luckypool.io:3110").unwrap(),
            ("taric29-ca.luckypool.io".to_string(), 3110)
        );
        assert_eq!(
            PoolClient::parse_host_port("https://h.example:4567").unwrap(),
            ("h.example".to_string(), 4567)
        );
        assert!(PoolClient::parse_host_port("noport").is_err());
        assert!(PoolClient::parse_host_port("h:zzz").is_err());
    }

    #[tokio::test]
    async fn submit_reply_correlation_counts_shares() {
        let c = Arc::new(
            PoolClient::new(
                "h.example:1",
                "WALLET".into(),
                "w".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        *c.session_id.lock().await = Some("sess-1".to_string());

        // A real 153-byte packed proof: all-zero is a valid bit pattern for
        // this test (the test only checks the wire shape, not PoW validity).
        let pow_data = vec![0u8; 153];
        let (line, id) = c
            .build_submit("job-1", 0xdeadbeef, 7, &pow_data)
            .await
            .unwrap();

        // The wire line must carry the session id, job id, 16-hex nonce,
        // 42-element pow array and a 64-char result hash.
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["id"], id);
        assert_eq!(v["method"], "submit");
        assert_eq!(v["params"]["id"], "sess-1");
        assert_eq!(v["params"]["job_id"], "job-1");
        assert_eq!(v["params"]["nonce"], format!("{:016x}", 0xdeadbeefu32));
        assert_eq!(v["params"]["pow"].as_array().unwrap().len(), 42);
        assert_eq!(v["params"]["result"].as_str().unwrap().len(), 64);

        // Accept reply (id-matched) → shares_good.
        let job_tx = tokio::sync::mpsc::unbounded_channel::<u64>().0;
        c.handle_line(
            &format!("{{\"id\":{id},\"jsonrpc\":\"2.0\",\"result\":true}}"),
            &job_tx,
        )
        .await;
        assert_eq!(c.shares_good.load(Ordering::Relaxed), 1);

        // A reply for an unknown id must not touch the counters.
        c.handle_line(r#"{"id":999,"result":true}"#, &job_tx).await;
        assert_eq!(c.shares_good.load(Ordering::Relaxed), 1);

        // Reject reply (id-matched) → shares_bad.
        let (_, id2) = c.build_submit("job-1", 1, 1, &pow_data).await.unwrap();
        c.handle_line(
            &format!(r#"{{"error":{{"message":"Invalid pow"}},"id":{id2},"result":null}}"#),
            &job_tx,
        )
        .await;
        assert_eq!(c.shares_bad.load(Ordering::Relaxed), 1);

        // Kryptex-shape success reply: `"error":null` present alongside a
        // result, must count as an accept, not a rejection (LuckyPool omits
        // the key entirely; a bare `is_some()` check failed here).
        let (_, id3) = c.build_submit("job-1", 2, 1, &pow_data).await.unwrap();
        c.handle_line(
            &format!(r#"{{"id":{id3},"jsonrpc":"2.0","result":true,"error":null}}"#),
            &job_tx,
        )
        .await;
        assert_eq!(c.shares_good.load(Ordering::Relaxed), 2);
        assert_eq!(c.shares_bad.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn job_push_bumps_sequence_and_notifies() {
        let c = Arc::new(
            PoolClient::new(
                "h.example:1",
                "W".into(),
                "".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        *c.session_id.lock().await = Some("s".to_string());
        let (job_tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<u64>();

        c.handle_line(
            r#"{"blob":"203d4bad56c3272880e9c6675d64a67426f4f9b51eef89958054357934982dc2",
                "height":360032,"job_id":"j2","target":"b81e85eb51b81e05"}"#,
            &job_tx,
        )
        .await;

        assert_eq!(c.job_seq.load(Ordering::Relaxed), 1);
        let job = c.current_job().await.unwrap();
        assert_eq!(job.height, 360032);
        assert_eq!(rx.recv().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn method_job_push_in_params_parses() {
        // Exact push shape from taric29-ca.luckypool.io:3110:
        // {"method":"job","params":{...}}. A parser that checks only
        // top-level and result.job silently drops every push, so the miner works
        // one blob until it expires.
        let c = Arc::new(
            PoolClient::new(
                "h.example:1",
                "W".into(),
                "".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        *c.session_id.lock().await = Some("s".to_string());
        let (job_tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<u64>();
        c.handle_line(
            r#"{"jsonrpc":"2.0","method":"job","params":{"algo":"cuckaroo","blob":"13e321e3f00af028ce1512ae2712988e961d5b4c62d8051c9a2959ac9429c84d","height":361744,"job_id":"cc372f10fe95af26","target":"b81e85eb51b81e05"}}"#,
            &job_tx,
        )
        .await;
        let job = c.current_job().await.expect("params-shape push parses");
        assert_eq!(job.job_id, "cc372f10fe95af26");
        assert_eq!(job.height, 361744);
        assert_eq!(job.target_difficulty(), 50);
        assert_eq!(rx.recv().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn push_without_target_keeps_previous() {
        let c = Arc::new(
            PoolClient::new(
                "h.example:1",
                "W".into(),
                "".into(),
                String::new(),
                String::new(),
            )
            .unwrap(),
        );
        // Seed a current job with a target and an xn nonce prefix.
        c.apply_job(
            PoolJob {
                job_id: "j1".into(),
                blob_hex: "ab".repeat(32),
                height: 100,
                target_hex: "b81e85eb51b81e05".into(),
                xn_hex: "5d26".into(),
            },
            true,
        )
        .await;
        let job_tx = tokio::sync::mpsc::unbounded_channel::<u64>().0;
        // A push that rotates the blob but omits target and xn.
        let line = format!(
            r#"{{"blob":"{}","height":101,"job_id":"j2"}}"#,
            "cd".repeat(32)
        );
        c.handle_line(&line, &job_tx).await;
        let job = c.current_job().await.unwrap();
        assert_eq!(job.job_id, "j2");
        assert_eq!(job.target_hex, "b81e85eb51b81e05", "previous target kept");
        assert_eq!(job.xn_hex, "5d26", "previous xn kept");
    }

    #[tokio::test]
    async fn unpack_roundtrips_the_solver_packing() {
        // The solver packs 42 ascending u32 edge nonces LSB-first, 29 bits each
        // (solver/cleanroom/tari_c29_cleanroom.cpp tari_c29_pack). Reproduce that packing in
        // the test and check build_submit's unpack path recovers it, via a
        // submit line whose pow array must equal the input. The result hash is
        // pinned to an independently computed BLAKE2b-256 vector (32-byte
        // digest, unkeyed) so any change to that construction fails here.
        let edges: Vec<u32> = (0..42u32).map(|i| i * 7919 + 3).collect(); // ascending, < 2^29
        let mut packed = [0u8; 153];
        let mut bit: usize = 0;
        for &val in &edges {
            for b in 0..29 {
                if (val >> b) & 1 != 0 {
                    packed[bit >> 3] |= 1 << (bit & 7);
                }
                bit += 1;
            }
        }

        let client = PoolClient::new(
            "p:1",
            "W".to_string(),
            String::new(),
            String::new(),
            "w".to_string(),
        )
        .expect("client");
        *client.session_id.lock().await = Some("sess-1".to_string());
        let (line, _) = client.build_submit("job", 0, 1, &packed).await.unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["params"]["pow"], serde_json::json!(edges));
        // BLAKE2b-256(packed), computed independently (Python hashlib, 32-byte digest).
        assert_eq!(
            v["params"]["result"].as_str(),
            Some("21a32c11808f7ac0fc6fac2d2a1cc4d9c627c133e35cf77bfe16e2615ef57e39")
        );
    }
}
