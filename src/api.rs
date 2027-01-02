// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// xmrig-compatible HTTP status API for edgecase.
//
// Originally ported from xtminer's api.rs (same auth semantics), adapted to
// Cuckaroo metrics: the "hashrate" is graphs/s (Cuckaroo work is measured in
// cycles/graphs per second, not H/s, reporting H/s would be a category
// error). Endpoints:
//
//   GET  /1/summary, /2/summary, /api.json   miner summary
//   GET  /2/backends                         GPU backend info
//   GET  /log?lines=N                        tail of logs/miner.log (GUI log pane)
//   GET  /1/events?limit=N                   unified-vocabulary event feed
//                                            (nexus notify::Event JSON; the
//                                            ring the notifier fills)
//   GET  /1/config, /2/config                current config (masked)
//   PUT  /1/config, /2/config                validate + atomically write the
//                                            config file; the hot-reload watcher
//                                            (config_watch.rs) applies it within
//                                            its ~2s poll. Accepts TOML or JSON.
//   POST /json_rpc                           methods: pause, resume, stop,
//                                            restart (re-exec in place)
//
// The transport, routing, auth, request parsing, response writing, restart
// scheduling, and the deep-merge/mask helpers are nexus code (shared
// verbatim with xtminer; the hand-rolled thread-per-connection responder
// replaced tiny_http 0.12 after its accept-path lost-wakeup hang made the API
// unresponsive for minutes at a time on live hosts). edgecase supplies the
// edgecase-specific payloads via the `ApiHooks` impl below.

use crate::config::ApiConfig;
use crate::metrics::{CUCKAROO_CYCLE_LENGTH, Metrics};
use nexus::config_util::{
    collect_null_deletions, deep_merge_toml, delete_toml_path, json_to_toml_value,
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

/// Everything the API server thread needs to answer requests.
pub struct ApiState {
    metrics: Arc<Metrics>,
    info: ServerInfo,
    /// Live shared config from the hot-reload watcher. When present, GET
    /// /config re-serializes the current config on every request, so values
    /// applied by PUT /config show up immediately instead of staying stale
    /// until a restart.
    live_config: Option<crate::config_watch::SharedConfig>,
    /// Unified-vocabulary event ring (shared with the notification
    /// dispatcher), backs GET /1/events. A required constructor param, not
    /// a builder default: a forgotten attach would silently serve an
    /// empty ring forever. main.rs passes `notifier.event_log()`, the same
    /// Arc the Dispatcher writes to.
    event_log: Arc<nexus::notify::EventLog>,
}

/// Static miner identity captured at startup and served by /summary and
/// /backend, grouped so a swapped constructor arg compiles loudly instead
/// of silently answering requests with the wrong field.
pub struct ServerInfo {
    /// Startup `node.base_node`, kept for API stability; the live
    /// connection surface is metrics.active_work_source (the supervisor
    /// refreshes it on every selection change).
    #[allow(dead_code)]
    pub base_node: String,
    pub network: String,
    pub devices: Vec<i32>,
    /// Serialized config with secrets masked, built once at startup; used as
    /// a fallback when no hot-reload handle is attached (tests, default runs).
    pub config_json: Value,
    /// Report windows resolved from the startup config (mining.hashrate_windows),
    /// used when no hot-reload handle is attached (tests, default runs).
    /// With a live handle, `ApiState::report_windows` re-resolves per request.
    pub startup_windows: Vec<(u64, String)>,
    /// Path of the on-disk config file (`None` when running from built-in
    /// defaults), PUT /config merges into and rewrites this file; the hot-
    /// reload watcher (config_watch.rs) then applies it within its ~2s poll.
    pub config_path: Option<String>,
}

impl ApiState {
    pub fn new(
        metrics: Arc<Metrics>,
        info: ServerInfo,
        event_log: Arc<nexus::notify::EventLog>,
    ) -> Self {
        Self {
            metrics,
            info,
            live_config: None,
            event_log,
        }
    }

    /// Attach the hot-reload handle so GET /config reflects live changes.
    /// The donation percentage actually in force, live when a hot-reload
    /// handle is attached, else the startup snapshot. A supervisor showing a
    /// donation dial needs the number the miner is using NOW.
    fn donation_percent(&self) -> f64 {
        match &self.live_config {
            Some(live) => live.load().donations.percent,
            None => self
                .info
                .config_json
                .get("donations")
                .and_then(|d| d.get("percent"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
        }
    }

    pub fn with_live_config(mut self, shared: crate::config_watch::SharedConfig) -> Self {
        self.live_config = Some(shared);
        self
    }

    /// The report windows for THIS request: re-resolved from the live config
    /// when a hot-reload handle is attached (so PUT /config edits to
    /// mining.hashrate_windows apply without a restart), otherwise the startup
    /// snapshot.
    fn report_windows(&self) -> Vec<(u64, String)> {
        match &self.live_config {
            Some(live) => {
                crate::metrics::build_report_windows(&live.load().mining.hashrate_windows).windows
            }
            None => self.info.startup_windows.clone(),
        }
    }

    /// The masked config document to serve: rebuilt from the live config when
    /// a hot-reload handle is attached (so PUT /config results are visible
    /// without a restart), otherwise the startup snapshot.
    fn current_config_json(&self) -> Value {
        match &self.live_config {
            Some(live) => {
                let cfg = live.load();
                let mut v = serde_json::to_value(&**cfg).unwrap_or(Value::Null);
                mask_secrets(&mut v);
                v
            }
            None => self.info.config_json.clone(),
        }
    }
}

/// Mask every secret before it can leave the process over loopback: stratum
/// login pass and the API token. Empty values stay empty (honest state,
/// nothing to mask). xmrig masks all of these, and this matches that surface
/// so GUI/Universe clients never see a real credential in /config output.
/// Delegates to the shared nexus helper (identical semantics in
/// xtminer, dot-paths; `pool.pass` walks the array-of-tables form now that
/// the work-source section is an xmrig-style `[[pool]]` chain).
pub fn mask_secrets(v: &mut Value) {
    nexus::config_util::mask_secrets(v, &[("pool", "pass")]);
}

fn backend_info(state: &ApiState) -> Value {
    json!({
        "type": "gpu",
        "enabled": state.metrics.enabled.load(Ordering::Relaxed),
        "algorithms": ["cuckaroo29"],
        "profile_name": "cuckaroo29",
        "cuda_devices": state.info.devices,
    })
}

fn round_rate(r: f64) -> f64 {
    (r * 100.0).round() / 100.0
}

fn summary_response(state: &ApiState, version: usize) -> Value {
    let m = &state.metrics;
    let total_graphs = m.graphs_total.load(Ordering::Relaxed);

    // Honest windows over EXACT solver-reported counts (see metrics.rs): None
    // until the window has fully elapsed, rendered as null in JSON. The
    // windows come from mining.hashrate_windows (live config when a hot-reload
    // handle is attached), so the array length follows the configured list.
    let windows = state.report_windows();
    let rates: Vec<Option<f64>> = windows
        .iter()
        .map(|&(secs, _)| m.window_rate(secs))
        .collect();

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let last_template = m.last_template_ms.load(Ordering::Relaxed);
    let connection_uptime = if last_template > 0 && now_ms > last_template {
        (now_ms - last_template) / 1000
    } else {
        0
    };

    let cur = m.current.lock().unwrap();
    // Cuckaroo work is measured in graphs (each a 42-cycle). The node's own
    // cuckaroo hashrate is cycles/s, so expose both: graphs/s and the
    // equivalent cycles/s (= graphs/s × 42).
    let total_rates: Vec<Option<f64>> = rates.iter().map(|r| r.map(round_rate)).collect();
    let cycle_rates: Vec<Option<f64>> = rates
        .iter()
        .map(|r| r.map(|g| round_rate(g * CUCKAROO_CYCLE_LENGTH as f64)))
        .collect();
    let mut summary = json!({
        "id": "edgecase",
        "worker_id": "edgecase",
        "uptime": m.uptime_secs(),
        "restricted": false,
        "features": ["http"],
        "version": { "edgecase": env!("CARGO_PKG_VERSION") },
        "algo": "cuckaroo29",
        "paused": !m.enabled.load(Ordering::Relaxed),
        "hashrate": {
        "unit": "graphs/s",
        "total": total_rates,
            "cycles_per_s": {
                "unit": "cycles/s",
                "total": cycle_rates,
            },
        },
        "results": {
            "blocks_found": m.blocks_good.load(Ordering::Relaxed),
            "blocks_rejected": m.blocks_bad.load(Ordering::Relaxed),
            // Pool mode (stratum work source): shares accepted/rejected by the
            // pool. Zero in solo mode, both are always present so consumers
            // can rely on a stable shape.
            "shares_found": m.shares_good.load(Ordering::Relaxed),
            "shares_rejected": m.shares_bad.load(Ordering::Relaxed),
            "graphs_total": total_graphs,
        },
        // Donation disclosure: percentage of mining time going to the
        // developer, 0 when opted out. In the summary because that is the one
        // payload every supervisor already polls.
        "donation": {
            "percent": state.donation_percent(),
            "enabled": state.donation_percent() > 0.0,
        },
        "connection": {
            // The work source the supervisor is mining RIGHT NOW (kind +
            // endpoint; empty = nothing selected - no enabled entry).
            "pool": state.metrics.active_work_source.lock().unwrap().clone(),
            "network": state.info.network,
            "uptime": connection_uptime,
        },
        "current_template": {
            "height": cur.height,
            "target_difficulty": cur.target_difficulty,
        },
        "backends": [backend_info(state)],
    });

    // v1 keeps the xmrig per-thread array shape (one process-wide entry).
    if version == 1 {
        let per_thread = json!(total_rates.clone());
        summary["hashrate"]["threads"] = json!([per_thread]);
    }

    summary
}

/// `method` comes from the caller (nexus's router parses the body once and
/// passes it); only `id` is needed out of the body here.
fn json_rpc_response_with_method(state: &ApiState, method: &str, body: &[u8]) -> (u16, Value) {
    let parsed: Result<Value, _> = serde_json::from_slice(body);
    let parsed = match parsed {
        Ok(v) => v,
        Err(_) => {
            return (
                400,
                json!({"jsonrpc":"2.0","error":{"code":-32700,"message":"Parse error"},"id":null}),
            );
        }
    };
    let id = parsed.get("id").cloned().unwrap_or(Value::Null);

    match method {
        "pause" => {
            state.metrics.enabled.store(false, Ordering::Relaxed);
            tracing::info!("API: mining paused via json_rpc");
            (
                200,
                json!({"jsonrpc":"2.0","id":id,"result":{"status":"OK"}}),
            )
        }
        "resume" => {
            state.metrics.enabled.store(true, Ordering::Relaxed);
            tracing::info!("API: mining resumed via json_rpc");
            (
                200,
                json!({"jsonrpc":"2.0","id":id,"result":{"status":"OK"}}),
            )
        }
        "stop" => {
            tracing::info!("API: miner stop requested via json_rpc");
            state.metrics.shutdown.store(true, Ordering::Relaxed);
            (
                200,
                json!({"jsonrpc":"2.0","id":id,"result":{"status":"OK"}}),
            )
        }
        // Re-exec the process in place: same binary, same argv, fresh state,
        // how a GUI applies restart-required changes (node, solver path/
        // devices, api.*) after PUT /config has written them to disk. The
        // response is flushed before exec replaces the image.
        "restart" => {
            tracing::info!("API: restart requested via json_rpc");
            schedule_restart();
            (
                200,
                json!({"jsonrpc":"2.0","id":id,"result":{"status":"OK"}}),
            )
        }
        _ => (
            404,
            json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}}),
        ),
    }
}

/// PUT /config, merge the incoming document into the on-disk config file and
/// write it atomically; the hot-reload watcher (config_watch.rs) then applies
/// live-tier changes within its ~2s poll. Accepts TOML or JSON (xmrig-
/// compatible, same semantics as xtminer's endpoint).
///
/// Merge semantics: keys absent from the request are left untouched, so a
/// masked GET → edit → PUT round-trip never clobbers secrets that weren't
/// edited. The literal mask token "***" is treated as "unchanged" for the
/// same reason. Object-level JSON nulls delete the key (RFC 7386 merge-patch
/// semantics), this keeps GET → PUT round-trips idempotent for optional
/// fields that serialize as null. Invalid input (unknown fields included,
/// Config uses deny_unknown_fields) is rejected before anything is written to
/// disk.
fn put_config_response(state: &ApiState, body: &[u8]) -> (u16, Value) {
    let Some(path) = state.info.config_path.as_deref() else {
        return (
            501,
            json!({"error":{"code":501,"message":"running without a config file; PUT /config needs one (start with -c/--config)"}}),
        );
    };

    let text = match std::str::from_utf8(body) {
        Ok(t) => t,
        Err(e) => {
            return (
                400,
                json!({"error":{"code":400,"message":format!("body is not valid UTF-8: {e}")}}),
            );
        }
    };

    // Parse the incoming document as TOML first, then JSON. Object-level nulls
    // in a JSON body are RFC 7386 deletions: GET /config serializes absent
    // optional fields as `null`, and a masked round-trip must not turn them
    // into empty strings (which fail validation for non-string types). Nulls
    // inside arrays become "", TOML has no null.
    let mut null_deletions: Vec<Vec<String>> = Vec::new();
    let doc: toml::Value = match text.parse::<toml::Value>() {
        Ok(v) => v,
        Err(_) => match serde_json::from_str::<serde_json::Value>(text) {
            Ok(jv) => {
                collect_null_deletions(&jv, &[], &mut null_deletions);
                json_to_toml_value(&jv)
            }
            Err(e) => {
                return (
                    400,
                    json!({"error":{"code":400,"message":format!("body is neither valid TOML nor JSON: {e}")}}),
                );
            }
        },
    };

    // Read the current on-disk file as a value tree so untouched keys, and
    // secrets never echoed back in full, survive the round-trip. A missing
    // or unreadable base file is an error, not a reason to overwrite it with
    // just the request fragment.
    let mut merged: toml::Value = match std::fs::read_to_string(path) {
        Ok(base_text) => match base_text.parse::<toml::Value>() {
            Ok(v) => v,
            Err(e) => {
                return (
                    409,
                    json!({"error":{"code":409,"message":format!("on-disk config at {path} is not valid TOML ({e}); fix it before PUT /config can merge into it")}}),
                );
            }
        },
        Err(e) => {
            return (
                500,
                json!({"error":{"code":500,"message":format!("cannot read config file {path}: {e}")}}),
            );
        }
    };
    deep_merge_toml(&mut merged, &doc);

    // Apply RFC 7386 deletions (object-level nulls in a JSON body). The merge
    // above may have temporarily clobbered these keys with ""; removing them
    // restores "absent" so Config defaults apply.
    for path in &null_deletions {
        delete_toml_path(&mut merged, path);
    }

    // Validate the merged result before touching disk, a bad edit must never
    // leave an unparseable file behind (the watcher would keep the stale config
    // anyway, but then GET /config and the file would disagree).
    let cfg: crate::config::Config = match merged.clone().try_into() {
        Ok(c) => c,
        Err(e) => {
            return (
                400,
                json!({"error":{"code":400,"message":format!("merged config rejected before write: {e}")}}),
            );
        }
    };

    // Serialize the validated struct back to TOML, canonical form, no
    // comments (same trade-off as any programmatic rewrite; the file is the
    // source of truth for values, not formatting). Atomic replace so a crash
    // mid-write can't truncate it.
    let new_text = match toml::to_string_pretty(&cfg) {
        Ok(t) => t,
        Err(e) => {
            return (
                500,
                json!({"error":{"code":500,"message":format!("failed to serialize merged config: {e}")}}),
            );
        }
    };
    let tmp = format!("{path}.tmp");
    // Create the temp with mode 0600 up front: a plain std::fs::write would
    // leave it at umask (usually 0644) until permissions are copied, and if
    // that copy failed silently, the rename below would make the config's
    // secrets (pool pass, api token) world-readable. Fail
    // closed instead.
    let written = (|| -> std::io::Result<()> {
        use std::io::Write;
        #[cfg(unix)]
        use std::os::unix::fs::OpenOptionsExt;
        // Statement form: 1.98's builder methods borrow `&mut self`, so the
        // options value must outlive the chain (a one-line chain would drop
        // its temporary before `.open`).
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true);
        opts.create(true);
        opts.truncate(true);
        // The 0600 floor is Unix-only, Windows has no mode bits (ACLs).
        #[cfg(unix)]
        {
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(new_text.as_bytes())?;
        // fsync BEFORE rename: without it, a power loss right after the rename
        // can leave config.toml as a zero-length or partial file (the rename
        // is visible but the data blocks aren't). Losing the config means
        // losing the pool pass / api token / wallet.
        f.sync_all()
    })();
    if let Err(e) = written {
        return (
            500,
            json!({"error":{"code":500,"message":format!("failed writing temp file: {e}")}}),
        );
    }
    // Preserve the original file's permissions beyond the 0600 floor (e.g. if
    // the operator intentionally tightened it). Failure here is fatal: the
    // rename must not proceed with an unknown mode.
    if let Ok(meta) = std::fs::metadata(path)
        && let Err(e) = std::fs::set_permissions(&tmp, meta.permissions())
    {
        let _ = std::fs::remove_file(&tmp);
        return (
            500,
            json!({"error":{"code":500,"message":format!("failed to preserve file permissions: {e}")}}),
        );
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return (
            500,
            json!({"error":{"code":500,"message":"failed replacing config file"}}),
        );
    }

    tracing::info!("API: config PUT applied to {path}; hot-reload watcher will pick it up");
    (
        200,
        json!({"status":"OK","applied":true,
               "message":"config written; live changes apply within ~2s via the hot-reload watcher"}),
    )
}

// Deep-merge `overlay` into `base`: tables merge key-by-key, everything else
// (scalars, arrays) is replaced wholesale. The literal string "***", the
// GET /config mask token, never overwrites a real value, so masked
// round-trips can't clobber secrets.
// The deep-merge helpers (deep_merge_toml, json_to_toml_value,
// collect_null_deletions, delete_toml_path) are imported from
// `nexus::config_util`.

/// Re-exec this process with its own argv (same binary, same arguments) so a
/// restart-required config change takes effect without external supervision.
/// Shared nexus implementation, see the doc there; `edgecase:` prefix
/// preserved on the execv-failure path for log greppability.
fn schedule_restart() {
    nexus::api::schedule_restart_with_failure_prefix("edgecase");
}

/// Tail of `logs/miner.log` for the GUI log pane, xtminer parity (same
/// endpoint, same shape: `{"path": …, "lines": […]}`). The file lives in the
/// process cwd (main.rs installs the tracing file appender there). The tail
/// logic itself is nexus code.
fn log_tail_response(query: &str) -> (u16, Value) {
    let path = std::env::current_dir()
        .map(|d| d.join("logs").join("miner.log"))
        .unwrap_or_else(|_| std::path::PathBuf::from("logs/miner.log"));
    nexus::api::log_tail_of_file(query, &path)
}

impl nexus::api::ApiHooks for ApiState {
    fn summary(&self, version: usize) -> Value {
        summary_response(self, version)
    }
    fn backends(&self) -> Value {
        json!([backend_info(self)])
    }
    fn config_json(&self) -> Value {
        self.current_config_json()
    }
    fn put_config(&self, body: &[u8]) -> (u16, Value) {
        put_config_response(self, body)
    }
    fn json_rpc(&self, method: &str, body: &[u8]) -> (u16, Value) {
        // nexus already extracted `method` from the body, reuse it instead
        // of re-parsing (a second parse could disagree with the first).
        json_rpc_response_with_method(self, method, body)
    }
    fn log_tail(&self, query: &str) -> (u16, Value) {
        log_tail_response(query)
    }
    fn events(&self, query: &str) -> Value {
        let limit = nexus::api::events_limit(query);
        let events = self.event_log.tail(limit);
        serde_json::to_value(&events).unwrap_or_else(|_| json!([]))
    }
}

/// Serve until the process exits. Runs on its own dedicated std thread, the
/// mining loop must never be responsible for the API. Transport/routing/auth
/// are nexus code (rationale in the module header). Returns None when the API
/// is disabled or the bind fails (mining continues either way).
pub fn spawn_server(
    config: &ApiConfig,
    metrics: Arc<Metrics>,
    info: ServerInfo,
    live_config: crate::config_watch::SharedConfig,
    event_log: Arc<nexus::notify::EventLog>,
) -> Option<std::thread::JoinHandle<()>> {
    let state = Arc::new(ApiState::new(metrics, info, event_log).with_live_config(live_config));
    nexus::api::spawn_server(
        config.enabled,
        config.port,
        &config.token,
        state as Arc<dyn nexus::api::ApiHooks>,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexus::api::{AuthError, Request, check_auth, route};

    /// Test request builder: route's Request argument, in the shape the
    /// HTTP reader produces.
    fn req(method: &str, url: &str, headers: &[(String, String)], body: &[u8]) -> Request {
        Request {
            method: method.to_string(),
            url: url.to_string(),
            headers: headers.to_vec(),
            body: body.to_vec(),
        }
    }
    use std::time::Duration;

    /// Fresh empty event ring for ApiState::new (now a required param).
    fn ring() -> Arc<nexus::notify::EventLog> {
        Arc::new(nexus::notify::EventLog::default())
    }

    /// Report windows from the built-in defaults, tests don't care about the
    /// exact list, only that ApiState holds a valid one.
    fn default_windows() -> Vec<(u64, String)> {
        crate::metrics::build_report_windows(
            &crate::config::Config::default().mining.hashrate_windows,
        )
        .windows
    }

    fn test_info(config_json: Value, config_path: Option<String>) -> ServerInfo {
        ServerInfo {
            base_node: "http://127.0.0.1:18142".to_string(),
            network: "esmeralda".to_string(),
            devices: vec![0],
            config_json,
            startup_windows: default_windows(),
            config_path,
        }
    }

    fn state() -> ApiState {
        let m = Arc::new(Metrics::new());
        let cfg = crate::config::Config::default();
        let json = serde_json::to_value(&cfg).unwrap_or(serde_json::json!({}));
        ApiState::new(m, test_info(json, None), ring())
    }

    #[test]
    fn summary_shape_is_valid_json_with_cuckaroo_unit() {
        let s = state();
        let v = summary_response(&s, 2);
        assert_eq!(v["algo"], "cuckaroo29");
        assert_eq!(v["hashrate"]["unit"], "graphs/s");
        // Windows not yet elapsed → null (honest), not a fake rate.
        assert!(v["hashrate"]["total"][0].is_null());
    }

    #[test]
    fn v1_includes_thread_array() {
        let s = state();
        let v = summary_response(&s, 1);
        assert!(v["hashrate"]["threads"].is_array());
    }

    #[test]
    fn cycles_per_s_is_graphs_times_42() {
        let s = state();
        // Backdate so the 30 s window has elapsed and seed a sample ring that
        // yields a known rate: 168 graphs over ~40 s ≈ 4.2 g/s.
        s.metrics.backdate_start(120);
        s.metrics
            .seed_sample(std::time::Instant::now() - Duration::from_secs(40), 0);
        s.metrics.graphs_total.store(168, Ordering::Relaxed);

        let v = summary_response(&s, 2);
        assert_eq!(v["hashrate"]["cycles_per_s"]["unit"], "cycles/s");
        let graphs: f64 = v["hashrate"]["total"][0].as_f64().unwrap();
        let cycles: f64 = v["hashrate"]["cycles_per_s"]["total"][0]
            .as_f64()
            .expect("cycles/s must be populated once the window has elapsed");
        assert!((graphs - 4.2).abs() < 0.1);
        // cycles/s = graphs/s × 42 (Cuckaroo cycle length), same rounding.
        let expected = round_rate(graphs * CUCKAROO_CYCLE_LENGTH as f64);
        assert!((cycles - expected).abs() < 0.01);
    }

    #[test]
    fn auth_missing_token_is_401_wrong_is_403() {
        let h_none: Vec<(String, String)> = vec![];
        assert_eq!(check_auth(&h_none, "secret"), Err(AuthError::MissingHeader));
        let h_bad = vec![("Authorization".to_string(), "Bearer wrong".to_string())];
        assert_eq!(check_auth(&h_bad, "secret"), Err(AuthError::InvalidToken));
        let h_ok = vec![("Authorization".to_string(), "Bearer secret".to_string())];
        assert_eq!(check_auth(&h_ok, "secret"), Ok(()));
        // No token configured → always allowed.
        assert_eq!(check_auth(&h_none, ""), Ok(()));
    }

    #[test]
    fn json_rpc_pause_resume_stop_roundtrip() {
        let s = state();
        use nexus::api::ApiHooks;
        // Exercise the real entry the nexus router calls, method comes from
        // the router (extracted once), body only for id. A `method`-only-in-
        // body request must not work (that is not the parse path).
        let (st, v) = ApiHooks::json_rpc(&s, "pause", br#"{"jsonrpc":"2.0","id":1}"#);
        assert_eq!(st, 200);
        assert_eq!(v["result"]["status"], "OK");
        assert!(!s.metrics.enabled.load(Ordering::Relaxed));

        let (_, v) = ApiHooks::json_rpc(&s, "resume", br#"{"jsonrpc":"2.0","id":2}"#);
        assert_eq!(v["result"]["status"], "OK");
        assert!(s.metrics.enabled.load(Ordering::Relaxed));

        let (st, _) = ApiHooks::json_rpc(&s, "stop", br#"{"jsonrpc":"2.0","id":3}"#);
        assert_eq!(st, 200);
        assert!(s.metrics.shutdown.load(Ordering::Relaxed));

        let (st, _v) = ApiHooks::json_rpc(&s, "bogus", br#"{"jsonrpc":"2.0","id":4}"#);
        assert_eq!(st, 404);
    }

    #[test]
    fn route_dispatches_summary_and_backends() {
        let s = state();
        let h: Vec<(String, String)> = vec![];
        let (st, v) = route(&s, "", &req("GET", "/2/summary", &h, b""));
        assert_eq!(st, 200);
        assert_eq!(v["algo"], "cuckaroo29");

        let (st, v) = route(&s, "", &req("GET", "/2/backends", &h, b""));
        assert_eq!(st, 200);
        assert!(v.is_array());

        let (st, _) = route(&s, "", &req("GET", "/nope", &h, b""));
        assert_eq!(st, 404);

        let (st, _) = route(&s, "", &req("DELETE", "/2/summary", &h, b""));
        assert_eq!(st, 405);
    }

    #[test]
    fn config_get_serves_snapshot_and_put_needs_a_file() {
        let s = state();
        // GET /config returns the snapshot built at startup.
        let (st, v) = route(&s, "", &req("GET", "/2/config", &[], b""));
        assert_eq!(st, 200);
        assert!(v.is_object());

        // PUT without a config file → 501, not a guess at a path.
        let (st, v) = route(&s, "", &req("PUT", "/1/config", &[], b"[mining]\n"));
        assert_eq!(st, 501);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("config file")
        );

        // Auth still gates the config routes: missing token → 401.
        let (st, _) = route(&s, "secret", &req("GET", "/2/config", &[], b""));
        assert_eq!(st, 401);
    }

    #[test]
    fn put_config_merges_validates_and_writes_atomically() {
        // A real temp config file with a secret in it.
        let dir = std::env::temp_dir().join(format!("edgecase-api-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        let original = "[mining]\nwallet_address = \"W1\"\n[solver]\nntrims = 50\n[[pool]]\npass = \"real-secret\"\n";
        std::fs::write(&cfg_path, original).unwrap();
        // The config holds secrets, it is typically 0600. PUT /config must
        // preserve that (a fresh temp file would default to umask 0644).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&cfg_path).unwrap().permissions();
            perms.set_mode(0o600);
            std::fs::set_permissions(&cfg_path, perms).unwrap();
        }

        let m = Arc::new(Metrics::new());
        let s = ApiState::new(
            m,
            test_info(
                serde_json::json!({}),
                Some(cfg_path.to_string_lossy().to_string()),
            ),
            ring(),
        );

        // Garbage → 400, file untouched.
        let (st, _) = route(
            &s,
            "",
            &req("PUT", "/2/config", &[], b"this is { not valid"),
        );
        assert_eq!(st, 400);
        assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), original);

        // Unknown field → rejected before write (deny_unknown_fields).
        let (st, v) = route(&s, "", &req("PUT", "/2/config", &[], b"bogus_key = 1"));
        assert_eq!(st, 400);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("rejected before write")
        );

        // Mask token never clobbers the real secret; a live key applies.
        let (st, v) = route(
            &s,
            "",
            &req(
                "PUT",
                "/2/config",
                &[],
                b"[[pool]]\npass = \"***\"\n[solver]\nntrims = 80",
            ),
        );
        assert_eq!(st, 200);
        assert_eq!(v["applied"], serde_json::json!(true));
        let written = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(
            written.contains("real-secret"),
            "mask token must not overwrite: {written}"
        );
        assert!(written.contains("ntrims = 80"), "{written}");

        // The rewrite preserved the original file's permissions (secrets stay
        // private, no umask downgrade to world-readable).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cfg_path).unwrap().permissions().mode();
            assert_eq!(
                mode & 0o777,
                0o600,
                "PUT /config must preserve the original file's permissions"
            );
        }

        let (st, _) = route(
            &s,
            "",
            &req(
                "PUT",
                "/1/config",
                &[],
                b"{\"mining\":{\"hashrate_report_secs\":5}}",
            ),
        );
        assert_eq!(st, 200);

        // No temp file left behind.
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_null_resets_to_default_not_rejected() {
        // Object-level nulls in a JSON PUT body are RFC 7386 deletions:
        // they do not convert to "" and fail validation for non-string fields
        // (e.g. ntrims → 400). The key drops out of the merged
        // tree, so Config's built-in default applies on re-serialization.
        let dir = std::env::temp_dir().join(format!("edgecase-api-null-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        std::fs::write(
            &cfg_path,
            "[mining]\nwallet_address = \"W1\"\n[[pool]]\npass = \"real-secret\"\n",
        )
        .unwrap();

        let m = Arc::new(Metrics::new());
        let s = ApiState::new(
            m,
            test_info(
                serde_json::json!({}),
                Some(cfg_path.to_string_lossy().to_string()),
            ),
            ring(),
        );

        // null for an integer field: pre-fix this was 400 ("" is not i32).
        let (st, v) = route(
            &s,
            "",
            &req("PUT", "/2/config", &[], b"{\"solver\":{\"ntrims\":null}}"),
        );
        assert_eq!(st, 200, "{v}");
        // The canonical rewrite materializes the built-in default.
        let written = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(written.contains("ntrims = -1"), "{written}");

        // null for a string field: resets to empty, still valid.
        let (st, v) = route(
            &s,
            "",
            &req(
                "PUT",
                "/2/config",
                &[],
                b"{\"mining\":{\"coinbase_extra\":null}}",
            ),
        );
        assert_eq!(st, 200, "{v}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn events_hook_serves_the_shared_ring() {
        let metrics = Arc::new(Metrics::new());
        let state = ApiState::new(
            metrics,
            test_info(json!({}), None),
            Arc::new({
                let log = nexus::notify::EventLog::new(8);
                log.push(
                    nexus::notify::Event::now(nexus::notify::EventKind::SolutionAccepted)
                        .with_height(940635)
                        .with_nonce(120),
                );
                log.push(
                    nexus::notify::Event::now(nexus::notify::EventKind::WorkSourceLost)
                        .with_detail("timeout".to_string()),
                );
                log
            }),
        );

        // ApiHooks::events is the exact surface the route calls.
        let v = nexus::api::ApiHooks::events(&state, "limit=10");
        assert_eq!(v.as_array().map(|a| a.len()), Some(2));
        assert_eq!(v[0]["kind"], "solution_accepted");
        assert_eq!(v[0]["height"], 940635);
        assert_eq!(v[1]["kind"], "work_source_lost");
        assert_eq!(v[1]["detail"], "timeout");

        let v1 = nexus::api::ApiHooks::events(&state, "limit=1");
        assert_eq!(v1.as_array().map(|a| a.len()), Some(1));
        assert_eq!(v1[0]["kind"], "work_source_lost");
    }

    #[test]
    fn log_tail_reads_real_file_chronological() {
        // The tail logic is nexus code and takes the path directly, so this
        // hands it an absolute path. Going through log_tail_response would
        // mean set_current_dir, and the cwd is process-global: cargo runs the
        // tests as threads, so any test that resolves the cwd at the same
        // moment (log_route_gated_by_auth) or another cwd test could observe
        // the swap and read the wrong file.
        let dir = std::env::temp_dir().join(format!("edgecase-log-tail-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        let path = dir.join("logs").join("miner.log");
        let lines = (1..=250)
            .map(|i| format!("2026-10-12 line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, &lines).unwrap();

        let (st, v) = nexus::api::log_tail_of_file("lines=100", &path);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(st, 200);
        // Separator-agnostic: backslashes on Windows.
        assert!(
            v["path"]
                .as_str()
                .unwrap()
                .replace('\\', "/")
                .ends_with("logs/miner.log")
        );
        let arr = v["lines"].as_array().unwrap();
        assert_eq!(arr.len(), 100);
        // Chronological: the window is the last 100 lines, in file order,
        // first returned line is line 151, last is line 250.
        assert_eq!(arr[0], "2026-10-12 line 151");
        assert_eq!(arr[99], "2026-10-12 line 250");
    }

    #[test]
    fn log_tail_missing_file_is_500() {
        // Absolute path, same reason as the test above: no process-global cwd.
        let dir =
            std::env::temp_dir().join(format!("edgecase-log-tail-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("logs").join("miner.log");
        let (st, v) = nexus::api::log_tail_of_file("lines=50", &path);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(st, 500);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unreadable")
        );
    }

    #[test]
    fn log_route_gated_by_auth() {
        let s = state();
        // Missing token → 401; wrong token → 403; no token configured → OK.
        let (st, _) = route(&s, "secret", &req("GET", "/log?lines=50", &[], b""));
        assert_eq!(st, 401);
        let h_bad = vec![("Authorization".to_string(), "Bearer wrong".to_string())];
        let (st, _) = route(&s, "secret", &req("GET", "/log?lines=50", &h_bad, b""));
        assert_eq!(st, 403);
        let (st, _) = route(&s, "", &req("GET", "/log?lines=50", &[], b""));
        // Auth passed, the read itself may 500 (no log file in this cwd) or
        // 200 (a logs/miner.log exists from a same-dir run). Both are fine;
        // what must not happen is a 401/403 here.
        assert!(st == 500 || st == 200, "auth gate passed but got {st}");
    }

    #[test]
    fn deep_merge_preserves_mask_token_and_missing_keys() {
        let mut base: toml::Value = "password = \"real-secret\"\nother = 7\n".parse().unwrap();
        let overlay: toml::Value = "password = \"***\"\nnew_key = true\n".parse().unwrap();
        deep_merge_toml(&mut base, &overlay);
        assert_eq!(
            base["password"],
            toml::Value::String("real-secret".to_string())
        );
        assert_eq!(base["other"], toml::Value::Integer(7));
        assert_eq!(base["new_key"], toml::Value::Boolean(true));

        // A real (non-mask) value DOES overwrite.
        let mut base2: toml::Value = "password = \"old\"\n".parse().unwrap();
        let overlay2: toml::Value = "password = \"new\"\n".parse().unwrap();
        deep_merge_toml(&mut base2, &overlay2);
        assert_eq!(base2["password"], toml::Value::String("new".to_string()));

        // Nested tables merge key-by-key.
        let mut base3: toml::Value = "[a]\nx = 1\n".parse().unwrap();
        let overlay3: toml::Value = "[a]\ny = 2\n".parse().unwrap();
        deep_merge_toml(&mut base3, &overlay3);
        assert_eq!(base3["a"]["x"], toml::Value::Integer(1));
        assert_eq!(base3["a"]["y"], toml::Value::Integer(2));

        // Arrays replace wholesale.
        let mut base4: toml::Value = "list = [1, 2]\n".parse().unwrap();
        let overlay4: toml::Value = "list = [9]\n".parse().unwrap();
        deep_merge_toml(&mut base4, &overlay4);
        assert_eq!(base4["list"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn get_config_serves_live_config_with_secrets_masked() {
        // GET /config must reflect the LIVE shared config (so values applied
        // by PUT show up without a restart) and mask secrets on that path too.
        let mut cfg = crate::config::Config::default();
        cfg.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "h.example:3110".to_string(),
            pass: "topsecret".to_string(),
            ..Default::default()
        });
        cfg.api.token = "apitoken123".to_string();
        let shared = crate::config_watch::shared(cfg);

        // Static snapshot deliberately stale, the live handle must win.
        let m = Arc::new(Metrics::new());
        let s = ApiState::new(
            m,
            test_info(serde_json::json!({"stale_marker": true}), None),
            ring(),
        )
        .with_live_config(shared);

        let (st, v) = route(&s, "", &req("GET", "/2/config", &[], b""));
        assert_eq!(st, 200);
        // Live document served, not the stale startup snapshot.
        assert!(v.get("stale_marker").is_none());
        // Secrets masked on the live path too.
        assert_eq!(v["pool"][0]["pass"].as_str(), Some("***"));
        assert_eq!(v["api"]["token"].as_str(), Some("***"));
    }

    /// Donation disclosure: the summary carries the percentage in force, and a
    /// live config wins over the startup snapshot.
    #[test]
    fn summary_reports_the_donation_percentage() {
        let s = state();
        let v = summary_response(&s, 2);
        assert_eq!(v["donation"]["percent"], 1.0, "default is 1%");
        assert_eq!(v["donation"]["enabled"], true);

        let mut cfg = crate::config::Config::default();
        cfg.donations.percent = 0.0;
        let s = state().with_live_config(crate::config_watch::shared(cfg));
        let v = summary_response(&s, 2);
        assert_eq!(v["donation"]["percent"], 0.0, "live value wins");
        assert_eq!(v["donation"]["enabled"], false, "0 = opted out");
    }
}
