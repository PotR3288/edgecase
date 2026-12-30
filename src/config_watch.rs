// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Config hot-reload: watches config.toml and swaps in reloaded values.
//
// The loop mechanics (mtime polling, debouncing, tri-state reload, atomic
// ArcSwap swap, "vanished file"/"invalid change" handling, CLI-override
// precedence) are nexus code shared with xtminer, the same design
// both miners carried as near-copies. What lives here is edgecase's reload
// TIERING and its live side effects:
//
// Reload tiering (documented behavior):
// - Live: solver.ntrims, solver.memory-plan, solver.surv_telemetry (all
//   re-read at every solver spawn, memory-plan and surv-telemetry are
//   live-tier like ntrims), mining.wallet_address + coinbase_extra (re-read
//   per template),
//   mining.hashrate_report_secs (re-read by the stdout hashrate monitor each
//   mining.hashrate_windows (the monitor, API summary and metrics retention
//   all re-resolve it from the live config), mining.status_report_secs,
//   logging.level (via the tracing reload
//   handle), logging.hashrate_only (via the shared filter flag).
// - Restart required: node.base_node, node.network, solver.path,
//   solver.device / solver.devices, api.*. A reload that changes these logs a
//   loud "restart required" line naming the keys.

use crate::config::{Cli, Config};
use arc_swap::ArcSwap;
use nexus::watch::ReloadHooks;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Loader callback for [`nexus::watch`]: parse + validate a config file.
type ConfigLoader = Arc<dyn Fn(&str) -> Result<Config, nexus::watch::LoadError> + Send + Sync>;

/// Shared handle to the live configuration. Clone the `Arc` freely; reads are
/// wait-free.
pub type SharedConfig = Arc<ArcSwap<Config>>;

/// Wrap an already-loaded config for sharing.
pub fn shared(config: Config) -> SharedConfig {
    Arc::new(ArcSwap::from_pointee(config))
}

/// Applies a new logging.level live (wired to the tracing reload handle in
/// main.rs). Called only when the level actually changed.
pub type LogLevelApplier = Arc<dyn Fn(String) + Send + Sync>;

/// Applies a new logging.hashrate_only state live (wired to the shared
/// AtomicBool that drives the tracing filter, see main.rs). The rate line
/// itself bypasses tracing, so toggling this never hides it. Called only when
/// the value actually changed.
pub type HashrateOnlyApplier = Arc<dyn Fn(bool) + Send + Sync>;

/// Build edgecase's reload tiering hooks (live log level + live hashrate-only
/// toggle). Shared by the file watcher and the CentCom poller so both
/// apply identical side effects.
fn build_hooks(
    apply_log_level: Option<LogLevelApplier>,
    apply_hashrate_only: Option<HashrateOnlyApplier>,
) -> ReloadHooks<Config> {
    ReloadHooks {
        describe_live: Arc::new(|old: &Config, new: &Config| describe_changes(old, new)),
        describe_restart: Arc::new(|old: &Config, new: &Config| {
            describe_restart_required(old, new)
        }),
        on_applied: Some(Arc::new(move |old: &Config, new: &Config| {
            // Live logging.level change (only when RUST_LOG is not pinning it).
            if old.logging.level != new.logging.level {
                match apply_log_level.as_ref() {
                    Some(apply) => apply(new.logging.level.clone()),
                    None => tracing::info!(
                        "logging.level changed to '{}' but RUST_LOG is set; \
                         environment variable wins until restart",
                        new.logging.level
                    ),
                }
            }
            // Live logging.hashrate_only change: flip the shared flag that
            // drives the tracing filter (the rate line bypasses tracing, so it
            // stays visible either way). Fires only when the key actually
            // changed in the file, a runtime `h` keypress does not touch the
            // shared config, so unrelated edits + reloads leave a keypress in
            // place; an explicit change of logging.hashrate_only overrides it.
            if old.logging.hashrate_only != new.logging.hashrate_only
                && let Some(apply) = apply_hashrate_only.as_ref()
            {
                apply(new.logging.hashrate_only);
            }
        })),
    }
}

/// Apply an EXTERNALLY produced config (a CentCom merge) through the
/// same pipeline a file reload uses: CLI overrides re-applied, live vs
/// restart-required changes logged, applier hooks run, atomic swap into
/// `shared`. The caller validates the merged config first.
pub fn apply_external(
    shared: &SharedConfig,
    cli: &Cli,
    apply_log_level: Option<LogLevelApplier>,
    apply_hashrate_only: Option<HashrateOnlyApplier>,
    new_cfg: Config,
) {
    let hooks = build_hooks(apply_log_level, apply_hashrate_only);
    nexus::watch::apply_external_reload(
        shared,
        new_cfg,
        &|c: &mut Config| {
            if let Err(e) = cli.apply_overrides(c) {
                tracing::warn!("config: failed to apply CLI overrides after CentCom reload: {e}");
            }
        },
        &hooks,
        "CentCom",
    );
}

/// Spawn the watcher thread. Runs until `shutdown` is set. Returns None when
/// the config came from defaults (no file to watch).
pub fn spawn_watcher(
    path: String,
    shared: SharedConfig,
    cli: Cli,
    apply_log_level: Option<LogLevelApplier>,
    apply_hashrate_only: Option<HashrateOnlyApplier>,
    shutdown: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<()>> {
    if !std::path::Path::new(&path).exists() {
        tracing::info!("Config hot-reload disabled: '{}' does not exist", path);
        return None;
    }

    let loader: ConfigLoader = Arc::new(|p: &str| match Config::load(p) {
        crate::config::ConfigLoad::Loaded(cfg) => Ok(cfg),
        crate::config::ConfigLoad::NotFound => Err(nexus::watch::LoadError::NotFound),
        crate::config::ConfigLoad::Error(e) => Err(nexus::watch::LoadError::Parse(e)),
    });

    // CLI flags captured at startup; re-applied after every reload so an
    // explicit flag keeps outranking the file for the whole process lifetime.
    // (apply_overrides also re-resolves solver.path, relative → absolute.)
    let apply_overrides: Arc<dyn Fn(&mut Config) + Send + Sync> =
        Arc::new(move |cfg: &mut Config| {
            // CLI values are fixed for the process lifetime and already parsed
            // at startup (main exits on error), so Err here is unreachable, a
            // log it rather than panic inside the watcher.
            if let Err(e) = cli.apply_overrides(cfg) {
                tracing::warn!("re-applying CLI overrides after reload failed: {e}");
            }
        });

    let hooks = build_hooks(apply_log_level, apply_hashrate_only);

    tracing::info!(
        "Config hot-reload enabled: watching '{}' (poll {}s)",
        path,
        nexus::watch::POLL_INTERVAL.as_secs()
    );
    nexus::watch::spawn_watcher(path, shared, loader, apply_overrides, hooks, shutdown)
}

// ─── Change description (for the reload log lines) ──────────────────────────

use nexus::watch::diff_line;

/// Human-readable summary of live-applied changes.
fn describe_changes(old: &Config, new: &Config) -> String {
    let mut out = Vec::new();
    diff_line(
        old.solver.ntrims,
        new.solver.ntrims,
        "solver.ntrims",
        &mut out,
    );
    // memory-plan is live-tier like ntrims, re-read at every solver
    // spawn, so a hot-reload applies on the next solver restart without a
    // full miner restart.
    if old.solver.memory_plan != new.solver.memory_plan {
        out.push(format!(
            "solver.memory-plan: {:?} → {:?}",
            old.solver.memory_plan, new.solver.memory_plan
        ));
    }
    // Survival telemetry is live-tier like ntrims/memory-plan, applied at
    // the next solver spawn.
    if old.solver.surv_telemetry != new.solver.surv_telemetry {
        out.push(format!(
            "solver.surv-telemetry: {} → {}",
            old.solver.surv_telemetry, new.solver.surv_telemetry
        ));
    }
    if old.mining.wallet_address != new.mining.wallet_address {
        out.push("mining.wallet_address".to_string());
    }
    if old.mining.coinbase_extra != new.mining.coinbase_extra {
        out.push("mining.coinbase_extra".to_string());
    }
    // Window list is LIVE end-to-end: the stdout monitor, API summary and
    // metrics retention all re-resolve it from the live config.
    if old.mining.hashrate_windows != new.mining.hashrate_windows {
        out.push(format!(
            "mining.hashrate_windows: {:?} → {:?}",
            old.mining.hashrate_windows, new.mining.hashrate_windows
        ));
    }
    diff_line(
        old.mining.hashrate_report_secs,
        new.mining.hashrate_report_secs,
        "mining.hashrate_report_secs",
        &mut out,
    );
    diff_line(
        old.mining.status_report_secs,
        new.mining.status_report_secs,
        "mining.status_report_secs",
        &mut out,
    );
    if old.logging.level != new.logging.level {
        out.push(format!(
            "logging.level: {} → {}",
            old.logging.level, new.logging.level
        ));
    }
    if old.logging.hashrate_only != new.logging.hashrate_only {
        out.push(format!(
            "logging.hashrate_only: {} → {}",
            old.logging.hashrate_only, new.logging.hashrate_only
        ));
    }
    if (old.donations.percent - new.donations.percent).abs() > f64::EPSILON {
        out.push(format!(
            "donations: {} → {}",
            nexus::donation::describe_percent(old.donations.percent),
            nexus::donation::describe_percent(new.donations.percent)
        ));
    }
    // The [[pool]] chain is LIVE end-to-end (manager.replace re-derives
    // selection; no restart for any pool edit).
    if old.pool != new.pool {
        out.push("[[pool]] chain (live)".to_string());
    }
    out.join(", ")
}

/// Human-readable summary of restart-required changes.
fn describe_restart_required(old: &Config, new: &Config) -> String {
    let mut out = Vec::new();
    if old.node.base_node != new.node.base_node {
        out.push(format!(
            "node.base_node: {} → {}",
            old.node.base_node, new.node.base_node
        ));
    }
    if old.node.network != new.node.network {
        out.push(format!(
            "node.network: {} → {}",
            old.node.network, new.node.network
        ));
    }
    if old.solver.path != new.solver.path {
        out.push("solver.path".to_string());
    }
    diff_line(
        old.solver.device,
        new.solver.device,
        "solver.device",
        &mut out,
    );
    if old.solver.devices != new.solver.devices {
        out.push(format!(
            "solver.devices: {:?} → {:?}",
            old.solver.devices, new.solver.devices
        ));
    }
    if old.api.enabled != new.api.enabled
        || old.api.port != new.api.port
        || old.api.token != new.api.token
    {
        out.push("api".to_string());
    }
    out.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with(ntrims: i32, wallet: &str) -> Config {
        let mut c = Config::default();
        c.solver.ntrims = ntrims;
        c.mining.wallet_address = wallet.to_string();
        c
    }

    #[test]
    fn describe_changes_lists_live_fields() {
        let mut old = cfg_with(50, "w1");
        // Hashrate-only ships on; start the other side off so the flip is visible.
        old.logging.hashrate_only = false;
        let mut new = cfg_with(80, "w2");
        new.mining.status_report_secs = 60;
        new.logging.level = "debug".to_string();
        new.logging.hashrate_only = true;
        new.mining.hashrate_windows = vec!["90".to_string(), "5m".to_string()];
        let s = describe_changes(&old, &new);
        assert!(s.contains("solver.ntrims: 50 → 80"), "{s}");
        assert!(s.contains("mining.wallet_address"), "{s}");
        assert!(s.contains("mining.status_report_secs: 3600 → 60"), "{s}");
        assert!(s.contains("logging.level: info → debug"), "{s}");
        assert!(s.contains("logging.hashrate_only: false → true"), "{s}");
        // Window-list edits are live (no restart) and named in the log line.
        assert!(s.contains("mining.hashrate_windows"), "{s}");
    }

    #[test]
    fn describe_changes_empty_when_identical() {
        let a = cfg_with(50, "w");
        assert_eq!(describe_changes(&a, &a), "");
    }

    #[test]
    fn describe_changes_lists_pool_chain_as_live() {
        let mut old = cfg_with(50, "w");
        let mut new = cfg_with(50, "w");
        old.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "a:3333".to_string(),
            ..Default::default()
        });
        new.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "b:3333".to_string(),
            ..Default::default()
        });
        let s = describe_changes(&old, &new);
        assert!(s.contains("[[pool]] chain (live)"), "{s}");
        // Pool edits are not restart-required.
        let r = describe_restart_required(&old, &new);
        assert!(r.is_empty(), "{r}");
    }

    #[test]
    fn describe_restart_required_names_keys() {
        let old = Config::default();
        let mut new = old.clone();
        new.node.base_node = "http://other:18142".to_string();
        new.solver.device = 1;
        new.api.enabled = true;
        let s = describe_restart_required(&old, &new);
        assert!(s.contains("node.base_node"), "{s}");
        assert!(s.contains("solver.device: 0 → 1"), "{s}");
        assert!(s.contains("api"), "{s}");
    }
}
