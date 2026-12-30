// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause

//! CentCom integration for edgecase.
//!
//! Enabled by a `[centcom]` section in config.toml; without it none of
//! this runs and the dependency cost is one idle module. Behavior:
//!
//! - Startup ([`startup`]): fetch the miner's managed document from the
//!   service, merge it over the local config (managed fields win), and cache
//!   the document next to config.toml. If the service is unreachable, fall
//!   back to the last cached document; with no cache either, continue on the
//!   pure local config, a dead CentCom never blocks mining.
//! - Re-poll ([`spawn_poller`]): every `poll_secs`, re-fetch and compare
//!   `updated_at`. On change: reload the CURRENT file as the base (so operator
//!   edits to unmanaged fields survive), merge the new document over it, run
//!   [`Config::validate_for_mining`], and push through the same hot-reload
//!   pipeline a file edit uses, live vs restart-required tiering included.
//!   A managed change therefore behaves exactly like an operator editing
//!   config.toml (e.g. `solver.ntrims` applies at the next solver spawn).
//! - Event posting ([`spawn_event_poster`]): every `heartbeat_secs`,
//!   snapshot the shared event ring and POST the batch to CentCom,
//!   snapshot-and-retry: a failed post keeps the batch in a local pending
//!   buffer (capped) for the next tick, so events survive an outage for both
//!   CentCom and the GET /1/events API.
//! - Heartbeat ([`spawn_heartbeat`]): every `heartbeat_secs` (floored to
//!   10 s), post
//!   version/uptime/graphs-per-second to the fleet dashboard, read from the
//!   shared `Metrics` sampler. Failures are non-fatal; the next tick
//!   retries and the dashboard shows the miner as stale.
//!
//! Field mapping (schema v1 → edgecase): pool_url/work_source/worker_id/
//! pool_password/failover_urls → `[[pool]]` chain; wallet_address,
//! coinbase_extra, mining_miner_id → `[mining]`; ntrims → `solver` (live);
//! hashrate_report_secs/hashrate_windows → `[mining]` (live); log_level and
//! hashrate_only → `[logging]` (live); api_* → `[api]`.
//! email_report_interval_secs → `mining.status_report_secs`; the remaining
//! email_* fields are ignored, this miner sends no email (CentCom owns
//! delivery), so its transport settings have no effect here.

use crate::config::{CentComConfig, Config, PoolEntry};
use nexus::centcom as cc;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Cache file name (next to config.toml): the last successfully fetched
/// managed document. Lets a miner boot with its fleet config while the
/// CentCom is down.
pub const CACHE_FILE_NAME: &str = "centcom-cache.json";

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheFile {
    updated_at: u64,
    config: cc::ManagedConfig,
}

fn save_cache(path: &Path, updated_at: u64, config: &cc::ManagedConfig) {
    let file = CacheFile {
        updated_at,
        config: config.clone(),
    };
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(dir);
    }
    let json = match serde_json::to_string_pretty(&file) {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!("CentCom: could not serialize cache: {e}");
            return;
        }
    };
    // The cache holds pool_password / api_token / email_password, open with
    // owner-only perms (a plain std::fs::write would leave it at umask), and
    // tighten any pre-existing file an older version wrote world-readable.
    let written = open_cache_file(path).and_then(|mut f| {
        use std::io::Write;
        f.write_all(json.as_bytes())
    });
    if let Err(e) = written {
        tracing::warn!("CentCom: could not write cache {}: {e}", path.display());
    }
}

/// Create the CentCom cache file with owner-only permissions on unix (the
/// managed document carries pool/email/API credentials); plain create/truncate
/// elsewhere. Also tightens a pre-existing file to 0o600, older versions
/// wrote it at umask, and `mode()` only applies at creation time.
#[cfg(unix)]
fn open_cache_file(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    if let Ok(meta) = f.metadata()
        && meta.permissions().mode() & 0o777 != 0o600
    {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(f)
}

#[cfg(not(unix))]
fn open_cache_file(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
}

fn load_cache(path: &Path) -> Option<CacheFile> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Map the fleet work-source vocabulary onto edgecase's (`node` | `stratum`).
/// "pool" is the CC spelling for an external stratum pool. Values with no
/// edgecase equivalent (xtminer's xmrig_proxy mode) are rejected loudly,
/// silently guessing a work source would send shares to the wrong endpoint.
fn map_work_source(s: &str) -> Option<&'static str> {
    match s {
        "node" => Some("node"),
        "pool" | "stratum" => Some("stratum"),
        other => {
            tracing::warn!("CentCom work_source '{other}' has no edgecase equivalent; ignored");
            None
        }
    }
}

/// Merge a managed document into the miner's config. Managed fields win over
/// local values; absent fields are left untouched. Pure function of (config,
/// doc) so it is unit-testable without any network.
pub fn apply_managed(cfg: &mut Config, doc: &cc::ManagedConfig) {
    // ── Pool chain ────────────────────────────────────────────────────────
    if let Some(url) = &doc.pool_url {
        if cfg.pool.is_empty() {
            // No local chain: materialize one. Work source comes from the
            // document when present, else edgecase's default (node).
            let ws = doc
                .work_source
                .as_deref()
                .and_then(map_work_source)
                .unwrap_or("node");
            cfg.pool.push(PoolEntry {
                work_source: ws.to_string(),
                url: url.clone(),
                ..Default::default()
            });
        } else {
            cfg.pool[0].url = url.clone();
        }
    }
    // Managed failover list REPLACES the local tail of the chain: when the
    // fleet defines failovers, they are authoritative. New entries take the
    // managed work source (stratum default, a bare node URL as failover is
    // rare and the operator can set work_source explicitly).
    if !doc.failover_urls.is_empty() {
        let ws = doc
            .work_source
            .as_deref()
            .and_then(map_work_source)
            .unwrap_or("stratum");
        cfg.pool.truncate(1);
        for url in &doc.failover_urls {
            cfg.pool.push(PoolEntry {
                work_source: ws.to_string(),
                url: url.clone(),
                ..Default::default()
            });
        }
    }
    if let Some(ws) = doc.work_source.as_deref().and_then(map_work_source)
        && !cfg.pool.is_empty()
    {
        cfg.pool[0].work_source = ws.to_string();
    }
    if let Some(w) = &doc.worker_id
        && !cfg.pool.is_empty()
    {
        cfg.pool[0].worker_id = w.clone();
    }
    if let Some(pw) = &doc.pool_password
        && !cfg.pool.is_empty()
    {
        cfg.pool[0].pass = pw.clone();
    }

    // ── Payout & identity (wallet/coinbase/miner-id are LIVE: re-read per
    // template; miner_id is startup-only, the reload pipeline says so) ────
    if let Some(w) = &doc.wallet_address {
        cfg.mining.wallet_address = w.clone();
    }
    if let Some(c) = &doc.coinbase_extra {
        cfg.mining.coinbase_extra = c.clone();
    }
    if let Some(id) = &doc.mining_miner_id {
        cfg.mining.miner_id = id.clone();
    }

    // ── Performance (solver.ntrims is LIVE: re-read at every solver spawn) ─
    if let Some(n) = doc.ntrims {
        cfg.solver.ntrims = n;
    }

    // ── Reporting / display (live tier) ───────────────────────────────────
    if let Some(secs) = doc.hashrate_report_secs {
        cfg.mining.hashrate_report_secs = secs;
    }
    if let Some(windows) = &doc.hashrate_windows {
        cfg.mining.hashrate_windows = windows.clone();
    }

    // ── Logging (live tier) ───────────────────────────────────────────────
    if let Some(level) = &doc.log_level {
        cfg.logging.level = level.clone();
    }
    if let Some(b) = doc.hashrate_only {
        cfg.logging.hashrate_only = b;
    }

    // ── Node (network + base node) ─────────────────────────────────────────
    // Network changes are restart-required, the reload pipeline tiers them
    // like any config.toml edit, so the miner announces the restart need.
    if let Some(url) = &doc.node_url {
        cfg.node.base_node = url.clone();
    }
    if let Some(net) = &doc.node_network {
        cfg.node.network = net.clone();
    }

    // ── Miner HTTP API (restart-required tier, the reload pipeline says so)
    if let Some(b) = doc.api_enabled {
        cfg.api.enabled = b;
    }
    if let Some(port) = doc.api_port {
        cfg.api.port = port;
    }
    if let Some(token) = &doc.api_token {
        cfg.api.token = token.clone();
    }

    // ── Status-report cadence (the one email_* key with an edgecase effect;
    //    CentCom owns actual email delivery and its transport settings) ────
    if let Some(secs) = doc.email_report_interval_secs {
        cfg.mining.status_report_secs = secs;
    }
}

/// Startup fetch + merge. Called from main after CLI overrides are applied,
/// so a flag still outranks the managed document for the whole run (same
/// precedence as on every reload). Returns `updated_at` of the applied
/// document (0 = nothing applied), which seeds the poller's change detection.
pub fn startup(config: &mut Config, cc_cfg: &CentComConfig, cache_path: PathBuf) -> u64 {
    let client = cc::Client::new(&cc_cfg.address, &cc_cfg.miner_id, &cc_cfg.token);
    match client.fetch_config() {
        Ok(doc) => {
            save_cache(&cache_path, doc.updated_at, &doc.config);
            apply_managed(config, &doc.config);
            // Console mirror: logging isn't initialized yet at this point in
            // main (the subscriber starts after CLI overrides), so the
            // tracing line below is invisible without this.
            eprintln!(
                "CentCom: applied managed config for '{}' (updated_at={})",
                cc_cfg.miner_id, doc.updated_at
            );
            tracing::info!(
                "CentCom: applied managed config for '{}' (updated_at={})",
                cc_cfg.miner_id,
                doc.updated_at
            );
            doc.updated_at
        }
        Err(e) => match load_cache(&cache_path) {
            Some(cached) => {
                apply_managed(config, &cached.config);
                eprintln!(
                    "CentCom: unreachable ({e}); using cached config from {}",
                    cache_path.display()
                );
                tracing::warn!(
                    "CentCom unreachable ({e}); using cached config from {}",
                    cache_path.display()
                );
                cached.updated_at
            }
            None => {
                eprintln!(
                    "CentCom: unreachable ({e}) and no local cache at {}; continuing with local config",
                    cache_path.display()
                );
                tracing::warn!(
                    "CentCom unreachable ({e}) and no local cache at {}; continuing with local config",
                    cache_path.display()
                );
                0
            }
        },
    }
}

/// Sleep in 1s slices so shutdown is honored promptly.
fn sleep_interruptible(d: Duration, shutdown: &AtomicBool) {
    let end = Instant::now() + d;
    while !shutdown.load(Ordering::Relaxed) && Instant::now() < end {
        std::thread::sleep(
            Duration::from_secs(1).min(end.saturating_duration_since(Instant::now())),
        );
    }
}

/// Periodic re-poll with hot-apply. Runs until `shutdown` is set.
#[allow(clippy::too_many_arguments)] // thread spawner: each arg is a distinct ownership handoff
pub fn spawn_poller(
    cc_cfg: CentComConfig,
    config_path: Option<String>,
    shared: crate::config_watch::SharedConfig,
    cli: crate::config::Cli,
    apply_log_level: Option<crate::config_watch::LogLevelApplier>,
    apply_hashrate_only: Option<crate::config_watch::HashrateOnlyApplier>,
    cache_path: PathBuf,
    mut last_updated_at: u64,
    shutdown: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    let client = cc::Client::new(&cc_cfg.address, &cc_cfg.miner_id, &cc_cfg.token);
    let interval = Duration::from_secs(cc_cfg.poll_secs.max(10));
    tracing::info!(
        "CentCom: polling {} every {}s for miner '{}'",
        cc_cfg.address,
        interval.as_secs(),
        cc_cfg.miner_id
    );
    std::thread::spawn(move || {
        let mut had_error = false;
        loop {
            if shutdown.load(Ordering::Relaxed) {
                break;
            }
            sleep_interruptible(interval, &shutdown);
            match client.fetch_config() {
                Ok(doc) => {
                    if doc.updated_at == last_updated_at {
                        continue; // unchanged document, nothing to apply
                    }
                    if had_error {
                        tracing::info!("CentCom reachable again");
                        had_error = false;
                    }
                    // Fresh file load is the base for UNMANAGED fields: operator
                    // edits to config.toml survive a managed update. A broken
                    // local file must not block applying the fleet document,
                    // fall back to defaults in that case (loudly).
                    let mut merged = match &config_path {
                        Some(p) => match Config::load(p) {
                            crate::config::ConfigLoad::Loaded(c) => c,
                            crate::config::ConfigLoad::NotFound => Config::default(),
                            crate::config::ConfigLoad::Error(e) => {
                                tracing::warn!(
                                    "CentCom: local config unreadable ({e}); merging over defaults"
                                );
                                Config::default()
                            }
                        },
                        None => Config::default(),
                    };
                    apply_managed(&mut merged, &doc.config);
                    if let Err(e) = merged.validate_for_mining() {
                        tracing::error!(
                            "CentCom: managed document produced an invalid config ({e}); keeping current config"
                        );
                        continue; // don't advance last_updated_at: retry next tick
                    }
                    crate::config_watch::apply_external(
                        &shared,
                        &cli,
                        apply_log_level.clone(),
                        apply_hashrate_only.clone(),
                        merged,
                    );
                    save_cache(&cache_path, doc.updated_at, &doc.config);
                    last_updated_at = doc.updated_at;
                }
                Err(e) => {
                    if !had_error {
                        tracing::warn!("CentCom unreachable ({e}); continuing on current config");
                        had_error = true;
                    } else {
                        tracing::debug!("CentCom still unreachable: {e}");
                    }
                }
            }
        }
    })
}

/// Heartbeat thread. Reads the aggregate graphs/s from the shared `Metrics`
/// sampler (the same source the console monitor and API use) and posts a
/// fleet-status report every `heartbeat_secs` (floored to 10 s). Runs until
/// `shutdown` is set.
pub fn spawn_heartbeat(
    cc_cfg: CentComConfig,
    metrics: Arc<crate::metrics::Metrics>,
    shutdown: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    let client = cc::Client::new(&cc_cfg.address, &cc_cfg.miner_id, &cc_cfg.token);
    let interval = Duration::from_secs(cc_cfg.heartbeat_secs.max(10));
    tracing::info!(
        "CentCom: heartbeats to {} every {}s",
        cc_cfg.address,
        interval.as_secs()
    );
    std::thread::spawn(move || {
        loop {
            if shutdown.load(Ordering::Relaxed) {
                break;
            }
            sleep_interruptible(interval, &shutdown);
            let hb = cc::Heartbeat {
                version: env!("CARGO_PKG_VERSION").to_string(),
                uptime_secs: metrics.uptime_secs(),
                // None while the 60 s window hasn't elapsed once, posted as
                // an omitted field, never a misleading 0.0.
                hashrate: metrics.window_rate(60),
                rate_unit: "graphs/s".into(),
                devices: vec![],
                // The supervisor refreshes this on every selection change
                // ("kind url"); empty until the first successful selection.
                active_endpoint: metrics
                    .active_work_source
                    .lock()
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            };
            match client.post_heartbeat(&hb) {
                Ok(()) => {}
                Err(e) => tracing::debug!("CentCom heartbeat failed (will retry): {e}"),
            }
        }
    })
}

/// Event-poster thread. Every `interval` seconds, takes all pending events
/// from the notification ring buffer and posts them to CentCom via
/// POST /v1/miners/{id}/events.
///
/// Snapshot-and-retry: drained events are held in a local pending buffer, so
/// a failed post keeps them for the next tick instead of losing them, they
/// survive a CentCom outage for both CentCom and the GET /1/events API
/// (the poster removes them from the ring only when the post succeeds).
/// The buffer is capped: past `MAX_PENDING_EVENTS` the oldest events are
/// dropped (a flooded ring during a long outage must not grow unboundedly;
/// fresh events are worth more than stale ones).
pub fn spawn_event_poster(
    cc_cfg: CentComConfig,
    event_log: Arc<nexus::notify::EventLog>,
    shutdown: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    const MAX_PENDING_EVENTS: usize = 10_000;
    let client = cc::Client::new(&cc_cfg.address, &cc_cfg.miner_id, &cc_cfg.token);
    // Post events at the same cadence as heartbeats (default 30s).
    let interval = Duration::from_secs(cc_cfg.heartbeat_secs.max(10));
    tracing::info!(
        "CentCom: event poster to {} every {}s for miner '{}'",
        cc_cfg.address,
        interval.as_secs(),
        cc_cfg.miner_id
    );
    std::thread::spawn(move || {
        let mut pending: Vec<nexus::notify::Event> = Vec::new();
        loop {
            if shutdown.load(Ordering::Relaxed) {
                break;
            }
            sleep_interruptible(interval, &shutdown);
            pending.extend(event_log.drain());
            if pending.is_empty() {
                continue;
            }
            if pending.len() > MAX_PENDING_EVENTS {
                let dropped = pending.len() - MAX_PENDING_EVENTS;
                pending.drain(..dropped);
                tracing::debug!("CentCom: pending-event buffer overflow, dropped {dropped} oldest");
            }
            match client.post_events(&pending) {
                Ok(()) => {
                    tracing::debug!(
                        "CentCom: posted {} events for '{}'",
                        pending.len(),
                        cc_cfg.miner_id
                    );
                    pending.clear();
                }
                Err(e) => tracing::debug!(
                    "CentCom event post failed ({} event(s) kept for retry): {e}",
                    pending.len()
                ),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> Config {
        let mut c = Config::default();
        c.mining.wallet_address = "tari:testlocal".to_string();
        // A local stratum entry so the mapping is observable.
        c.pool.push(PoolEntry {
            work_source: "stratum".to_string(),
            url: "local-pool:32765".to_string(),
            ..Default::default()
        });
        c
    }

    #[test]
    fn managed_fields_win_over_local() {
        let mut cfg = base_config();
        let doc = cc::ManagedConfig {
            pool_url: Some("fleet-pool:32765".into()),
            worker_id: Some("rig-a".into()),
            wallet_address: Some("tari:testwallet".into()),
            coinbase_extra: Some("deadbeef".into()),
            mining_miner_id: Some("rig-01".into()),
            ntrims: Some(60),
            hashrate_report_secs: Some(42),
            log_level: Some("debug".into()),
            hashrate_only: Some(true),
            api_enabled: Some(true),
            email_report_interval_secs: Some(90),
            ..Default::default()
        };
        apply_managed(&mut cfg, &doc);
        assert_eq!(cfg.pool[0].url, "fleet-pool:32765");
        assert_eq!(cfg.pool[0].worker_id, "rig-a");
        assert_eq!(cfg.mining.wallet_address, "tari:testwallet");
        assert_eq!(cfg.mining.coinbase_extra, "deadbeef");
        assert_eq!(cfg.mining.miner_id, "rig-01");
        assert_eq!(cfg.solver.ntrims, 60);
        assert_eq!(cfg.mining.hashrate_report_secs, 42);
        assert_eq!(cfg.logging.level, "debug");
        assert!(cfg.logging.hashrate_only);
        assert!(cfg.api.enabled);
        assert_eq!(cfg.mining.status_report_secs, 90);
    }

    #[test]
    fn absent_fields_are_untouched() {
        let mut cfg = base_config();
        // Local value deliberately off the shipped default (ON), so an
        // accidental apply would be visible.
        cfg.logging.hashrate_only = false;
        apply_managed(&mut cfg, &cc::ManagedConfig::default());
        // Nothing managed → nothing changed.
        assert_eq!(cfg.pool[0].url, "local-pool:32765");
        assert_eq!(cfg.mining.wallet_address, "tari:testlocal");
        assert!(!cfg.logging.hashrate_only);
    }

    #[test]
    fn pool_url_materializes_chain_when_empty() {
        let mut cfg = Config::default(); // no [[pool]] entries at all
        let doc = cc::ManagedConfig {
            pool_url: Some("stratum+tcp://fleet-pool:32765".into()),
            work_source: Some("pool".into()),
            ..Default::default()
        };
        apply_managed(&mut cfg, &doc);
        assert_eq!(cfg.pool.len(), 1);
        // "pool" maps to edgecase's stratum spelling.
        assert_eq!(cfg.pool[0].work_source, "stratum");
        assert_eq!(cfg.pool[0].url, "stratum+tcp://fleet-pool:32765");
    }

    #[test]
    fn failover_list_replaces_chain_tail() {
        let mut cfg = base_config();
        // A local standby entry that the fleet list must displace.
        cfg.pool.push(PoolEntry {
            work_source: "stratum".to_string(),
            url: "local-standby:32765".to_string(),
            ..Default::default()
        });
        let doc = cc::ManagedConfig {
            pool_url: Some("primary:32765".into()),
            failover_urls: vec!["fo1:32765".into(), "fo2:32765".into()],
            ..Default::default()
        };
        apply_managed(&mut cfg, &doc);
        assert_eq!(cfg.pool.len(), 3);
        assert_eq!(cfg.pool[0].url, "primary:32765");
        // The primary keeps its local work source (stratum), only the URL moved.
        assert_eq!(cfg.pool[0].work_source, "stratum");
        assert_eq!(cfg.pool[1].url, "fo1:32765");
        assert_eq!(cfg.pool[2].url, "fo2:32765");
    }

    #[test]
    fn fleet_work_source_vocabulary_maps() {
        let mut cfg = base_config();
        // CC's "node" spelling is edgecase-native.
        apply_managed(
            &mut cfg,
            &cc::ManagedConfig {
                work_source: Some("node".into()),
                ..Default::default()
            },
        );
        assert_eq!(cfg.pool[0].work_source, "node");
    }

    #[test]
    fn unknown_work_source_is_rejected_not_guessed() {
        let mut cfg = base_config();
        apply_managed(
            &mut cfg,
            &cc::ManagedConfig {
                work_source: Some("proxy".into()), // xtminer-only concept
                ..Default::default()
            },
        );
        assert_eq!(cfg.pool[0].work_source, "stratum"); // unchanged
    }

    #[test]
    fn cache_round_trips() {
        let dir = std::env::temp_dir().join(format!("edgecase-cc-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(CACHE_FILE_NAME);
        let doc = cc::ManagedConfig {
            ntrims: Some(60),
            ..Default::default()
        };
        save_cache(&path, 1234, &doc);
        let loaded = load_cache(&path).unwrap();
        assert_eq!(loaded.updated_at, 1234);
        assert_eq!(loaded.config.ntrims, Some(60));
        std::fs::remove_dir_all(&dir).ok();
    }
}
