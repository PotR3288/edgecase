// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// edgecase - ground-up Cuckaroo29 (Tari) GPU miner.
//
// Work source: direct gRPC to a Tari base node (GetNewBlockTemplate ->
// GetNewBlock -> SubmitBlock), reusing the fork's crates for coinbase
// generation, key management and consensus constants, same pattern as the
// fork's own minotari_miner, which has no Cuckaroo backend.
//
// Solver: external CUDA binary (solver/bin/c29_solver_sm_XX) driven per
// template with --mining-hash <hex> --target <diff>. It iterates header
// nonces until a 42-cycle meets the target difficulty, then prints one JSONL
// line {"type":"cycle","nonce":N,"difficulty":D,"pow_data_hex":"..."} and exits.
//
// UX: TOML config file + CLI overrides + hot-reload, unified block/event
// notifications (consumed by CentCom for email delivery), and an
// xmrig-compatible HTTP status API.

mod api;
mod bench;
mod centcom;
mod config;
mod config_watch;
mod devices;
mod grpc_client;
mod metrics;
mod monitor;
mod notifications;
mod onboard;
mod planner;
mod platform;
mod pool;
mod probe;
mod verify;
mod work;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::Parser;

/// Compute the effective tracing filter from the live state: hashrate-only
/// mode forces `warn` (the rate line bypasses tracing, so it stays visible;
/// warn/error lines, pool reconnects, node outages, rejected blocks, must
/// not be hidden either, or a dead work source looks like a quiet 0.00 g/s);
/// otherwise RUST_LOG wins at startup, else logging.level.
fn effective_filter(
    level: &str,
    rust_log_set: bool,
    hashrate_only: bool,
) -> tracing_subscriber::EnvFilter {
    if hashrate_only {
        return tracing_subscriber::EnvFilter::new("warn");
    }
    if rust_log_set {
        return tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(level));
    }
    tracing_subscriber::EnvFilter::new(level)
}

/// cbreak stdin (platform.rs) makes `h` arrive without Enter; toggles the
/// shared flag, never the config file.
fn spawn_key_toggle(
    hashrate_only: Arc<AtomicBool>,
    level_source: Arc<dyn Fn() -> String + Send + Sync>,
    rust_log_set: bool,
    apply_filter: Arc<dyn Fn(tracing_subscriber::EnvFilter) + Send + Sync>,
) {
    std::thread::Builder::new()
        .name("key-toggle".to_string())
        .spawn(move || loop {
            // isatty(0): only poll stdin when a real terminal is attached,
            // otherwise read() would block forever on a pipe.
            if !crate::platform::stdin_is_tty() {
                std::thread::sleep(std::time::Duration::from_secs(1));
                continue;
            }
            let n = crate::platform::read_stdin_byte();
            if n.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            }
            match n.unwrap() {
                b'h' | b'H' => {
                    let next = !hashrate_only.load(Ordering::Relaxed);
                    hashrate_only.store(next, Ordering::Relaxed);
                    apply_filter(effective_filter(
                        &level_source(),
                        rust_log_set,
                        next,
                    ));
                    // eprintln: visible even in hashrate-only mode (it is the
                    // confirmation of the toggle itself). Routed through the
                    // coordinated console writer so a pre-data spinner frame
                    // never interleaves with it.
                    if next {
                        nexus::logging::console_line(
                            "hashrate-only ON; only solution-rate window lines + block notices will be shown (press h to restore the full log)",
                        );
                    } else {
                        nexus::logging::console_line(
                            "hashrate-only OFF; full log output restored (press h for hashrate-only)",
                        );
                    }
                }
                _ => {} // any other key is ignored
            }
        })
        .expect("failed to spawn key-toggle thread");
}

/// The config path to load, and whether it was set explicitly via -c/--config.
/// An explicit path is something the user expects to exist (missing = hard
/// error at load). The default path may be absent, that's a "run with
/// built-in defaults" case warned about loudly at load. One fallback for
/// installed tarballs: if ./config.toml doesn't exist but one sits next to
/// the executable (the wizard writes it there when run from the install
/// directory), use THAT instead of running
/// bare, users who run `edgecase` from any directory expect their config
/// to be found. Running from a dir that HAS its own config.toml is always
/// unchanged (xtminer behavior).
fn resolve_config_path(cli: &config::Cli) -> (String, bool) {
    match &cli.config {
        Some(path) => (path.clone(), true),
        None => {
            if Path::new("./config.toml").exists() {
                ("./config.toml".to_string(), false)
            } else if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    let candidate = dir.join("config.toml");
                    if candidate.exists() {
                        return (candidate.to_string_lossy().into_owned(), false);
                    }
                }
                ("./config.toml".to_string(), false)
            } else {
                ("./config.toml".to_string(), false)
            }
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = config::Cli::parse();

    // ── --list-devices: machine-readable GPU inventory, then exit ───────────
    // Deliberately before config load: a supervisor asks a fresh box what it
    // has before it writes a config, and a broken config must not stop the
    // inventory from answering. Always emits JSON (stderr stays empty).
    if cli.list_devices {
        let report = devices::probe();
        println!("{}", report.to_json());
        std::process::exit(if report.error.is_some() { 1 } else { 0 });
    }

    // ── --wizard: interactive first-run config, then exit ───────────────────
    // Runs before any config load (it *creates* the file) and never mines.
    if cli.wizard {
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        match onboard::run_wizard(&mut lock, &resolve_config_path(&cli).0) {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
    }

    let (config_path, explicit) = resolve_config_path(&cli);

    let mut config = match config::Config::load(&config_path) {
        config::ConfigLoad::Loaded(cfg) => cfg,
        config::ConfigLoad::NotFound => {
            if explicit {
                eprintln!(
                    "Error: config file '{config_path}' not found (specified via -c/--config)."
                );
                std::process::exit(1);
            }
            eprintln!(
                "WARNING: default config file '{config_path}' not found; running with built-in \
                 defaults. Copy config-sample.toml to '{config_path}' to customize."
            );
            config::Config::default()
        }
        config::ConfigLoad::Error(e) => {
            eprintln!("Error loading config '{config_path}': {e}");
            std::process::exit(1);
        }
    };

    // CLI flags override their config-file values (and keep winning over the
    // file for the whole run, see config_watch). A malformed flag value is a
    // hard startup error, never silently ignored.
    let applied = match cli.apply_overrides(&mut config) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    if !applied.is_empty() {
        eprintln!("CLI overrides: {}", applied.join(", "));
    }

    // ── CentCom: fetch the managed document BEFORE bench/validate ───
    // Managed fields win over local file values; CLI flags still outrank the
    // managed document for the whole run (same precedence as on every reload).
    // Unreachable service → last cached document if any, else pure local config.
    let cc_cache_path = {
        let dir = Path::new(&config_path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        dir.join(centcom::CACHE_FILE_NAME)
    };
    let mut cc_last_updated_at = 0u64;
    if let Some(cc_cfg) = config.centcom.clone() {
        // Clone: the poller thread takes ownership of the path later.
        cc_last_updated_at = centcom::startup(&mut config, &cc_cfg, cc_cache_path.clone());
    }

    // ── --probe-c29: run the solver on each device, then exit ───────────────
    // After config load: it needs the resolved solver path, the device list
    // and the ntrims setting. Never mines, never touches the network.
    if cli.probe_c29 {
        let devices = config.solver.active_devices();
        let report = probe::run(&config.solver.path, &devices, config.solver.ntrims);
        println!("{}", report.to_json());
        std::process::exit(report.exit_code());
    }

    // ── --check: pre-flight self-test, then exit (never mines) ──────────────
    // Runs after config load + CLI overrides (so -c and flag overrides are
    // honored), before the benchmark prompt.
    if cli.check {
        let report = onboard::run_check(&config);
        println!("{}", report.render());
        std::process::exit(if report.failures() == 0 { 0 } else { 1 });
    }

    // Whether a real config file backs this run, bench::maybe_run refuses to
    // persist results when there is no file (a defaults-only run must not
    // have a fresh config.toml created for it by the benchmark).
    let file_loaded = Path::new(&config_path).exists();

    // ── Startup ntrims benchmark (see bench.rs) ───────────────────────────
    // Offered (interactive y/N prompt) when the config has no benchmark
    // marker or the marker doesn't match this hardware (CPU/GPU changed);
    // forced by --bench. Always after config load + CLI overrides, it drives
    // the solver, which detects the actual GPUs, and before validate/mining
    // so an unconfigured wallet can't block a benchmark-only run. On success
    // it has already written the winning ntrims + marker into the config.
    if cli.bench {
        bench::maybe_run(&cli, &mut config, &config_path, file_loaded).await?;
        eprintln!("Benchmark complete; re-run without --bench to mine.");
        std::process::exit(0);
    }
    bench::maybe_run(&cli, &mut config, &config_path, file_loaded).await?;

    // Validate before time is spent connecting.
    if let Err(e) = config.validate_for_mining() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }

    // First-run guidance: the #1 "is it broken?" question from new miners is
    // a quiet first minutes. State the expectation up front so a normal slow
    // start is not mistaken for a dead miner. Purple ("1;35") for visibility.
    nexus::logging::stderr_colored(
        "Note: the first accepted share (pool mode) or found block (solo \
         mode) can take some time depending on difficulty. A live graphs/s \
         rate with 0 accepted shares/blocks for a few minutes is normal - \
         watch for a share/block acceptance line before troubleshooting.",
        "1;35",
    );
    if config
        .pool
        .iter()
        .any(|p| p.enabled && p.work_source == "stratum")
    {
        // Shares and money run on different clocks: a share is minutes, a
        // payout waits for the pool's minimum balance.
        nexus::logging::stderr_colored(
            "Note: pools also pay out only once your balance reaches their \
             minimum, so money arrives days after the first accepted share.",
            "1;35",
        );
    }

    // ── Logging (tracing). RUST_LOG wins at startup; otherwise the TOML
    // logging.level is used and can be changed live via hot-reload, through a
    // reload::Layer whose handle the watcher thread drives.
    // logging.hashrate_only defaults ON (or --hashrate-only) and forces the
    // filter to `warn`, only the periodic solution-rate window lines plus
    // warn/error lines remain on stdout from tracing (block
    // submission/acceptance notices bypass it); it is itself live-toggleable
    // via config hot-reload or the runtime `h` key. ──────────
    let rust_log_set = std::env::var("RUST_LOG").is_ok();
    let initial_hashrate_only = config.logging.hashrate_only;
    let initial_filter: tracing_subscriber::EnvFilter =
        effective_filter(&config.logging.level, rust_log_set, initial_hashrate_only);
    // Shared subscriber wiring (nexus::logging): ansi-free file layer only,
    // the console carries no tracing lines (curated eprintln! output is the
    // console). logging.level and hashrate_only intentionally thin/restore
    // the file; full detail returns when the filter is restored.
    let filter_handle = nexus::logging::init_file_only(initial_filter);

    // Shared hashrate-only state: the runtime `h` key and config hot-reload
    // both flip this, then re-apply the filter through the reload handle.
    let hashrate_only = Arc::new(AtomicBool::new(initial_hashrate_only));
    if initial_hashrate_only {
        // Bold mode banner. Hashrate-only is the default, so this prints on a
        // stock run, it is the one line that tells the operator how to get
        // the full log back.
        nexus::logging::stderr_colored(
            "hashrate-only mode ON; only solution-rate window lines + block notices will be shown (press h for the full log)",
            "1",
        );
        if config.mining.hashrate_report_secs == 0 {
            // hashrate-only + reporting off would leave the console silent
            // except for block notices, say so once instead of looking hung.
            nexus::logging::stderr_colored(
                "warning: hashrate-only mode with mining.hashrate_report_secs = 0 leaves the console silent; press h (or set logging.hashrate_only = false) to see the log",
                "33",
            );
        }
    }

    tracing::info!(addr = %config.node.base_node, network = %config.node.network, "starting edgecase");

    // Donation status at startup (console + log): share and recipients.
    // The addresses are hard-coded in nexus and verifiable in the binary.
    {
        let pct = config.donations.percent;
        let head = format!(
            "Donations: {}; set [donations] percent in config.toml (0 = off)",
            nexus::donation::describe_percent(pct)
        );
        nexus::logging::stderr_colored(&head, "34");
        tracing::info!("{head}");
        if pct > 0.0 && pct <= 100.0 {
            for (label, addr) in [
                ("developers (half)", nexus::donation::DEVELOPERS_ADDRESS),
                (
                    "Tari dev community (half)",
                    nexus::donation::COMMUNITY_ADDRESS,
                ),
            ] {
                let line = format!("Donation recipient; {label}: {addr}");
                nexus::logging::stderr_colored(&line, "34");
                tracing::info!("{line}");
            }
        }
    }

    // ── Shared live config + hot-reload watcher ───────────────────────────
    let shared_cfg = config_watch::shared(config.clone());
    let apply_log_level: Option<config_watch::LogLevelApplier> = if rust_log_set {
        None // RUST_LOG pins the level; a TOML change can't override it.
    } else {
        let ho_for_level = Arc::clone(&hashrate_only);
        let fh_for_level = filter_handle.clone();
        Some(Arc::new(move |level| {
            // Respect the live hashrate-only flag: a level change must not
            // silently re-enable log output while that mode is on.
            let on = ho_for_level.load(Ordering::Relaxed);
            match fh_for_level.reload(effective_filter(&level, rust_log_set, on)) {
                Ok(()) => tracing::info!("logging.level applied live: {level}"),
                Err(e) => tracing::warn!("failed to apply logging.level '{level}': {e}"),
            }
        }))
    };
    // Live logging.hashrate_only changes (config edit): flip the shared flag
    // and re-apply the filter. The rate line bypasses tracing, so it is never
    // hidden by this, only every other log line is suppressed/restored.
    let apply_hashrate_only: config_watch::HashrateOnlyApplier = {
        let ho = Arc::clone(&hashrate_only);
        let fh = filter_handle.clone();
        let level_src = shared_cfg.clone();
        Arc::new(move |on| {
            ho.store(on, Ordering::Relaxed);
            let level = level_src.load().logging.level.clone();
            if let Err(e) = fh.reload(effective_filter(&level, rust_log_set, on)) {
                nexus::logging::console_line(&format!(
                    "failed to apply logging.hashrate_only={on}: {e}"
                ));
            }
        })
    };

    // cbreak stdin (platform.rs) makes `h` arrive without Enter; toggles the
    // shared flag, never the config file.
    let _stdin_cbreak = crate::platform::cbreak_stdin();
    {
        let fh = filter_handle.clone();
        spawn_key_toggle(
            Arc::clone(&hashrate_only),
            {
                let shared_for_level = shared_cfg.clone();
                Arc::new(move || shared_for_level.load().logging.level.clone())
            },
            rust_log_set,
            Arc::new(move |f: tracing_subscriber::EnvFilter| {
                if let Err(e) = fh.reload(f) {
                    nexus::logging::console_line(&format!(
                        "failed to apply hashrate-only filter change: {e}"
                    ));
                }
            }),
        );
    }

    // ── Metrics + notifications + stop flag ───────────────────────────────
    let metrics = Arc::new(metrics::Metrics::new());
    // Rate sampler: 1 s (time, graphs_total) ring that backs the windowed
    // rates. Counts are exact, credited from each solver's progress reports
    // (work.rs), never estimated from wall time. Own std thread; lives for the
    // process lifetime. Sample retention tracks the widest LIVE
    // mining.hashrate_windows entry, so hot-reload widens/narrows it without a
    // restart.
    let _rate_sampler = metrics.start_sampler(shared_cfg.clone());
    let notifier = Arc::new(notifications::Dispatcher::build(
        // Notification identity: mining.miner_id → first enabled pool's
        // worker_id → wallet (see Config::miner_identity). Trimmed here,
        // the consumer formats bodies verbatim.
        config.miner_identity(),
    ));

    // Ctrl+C / SIGTERM → graceful stop (same flag the API's json_rpc "stop"
    // sets). SIGTERM matters for `kill`/systemd stops: without a handler the
    // host exits immediately and orphans both job-stream solvers on the GPUs
    // until manually killed.
    let shutdown = metrics.shutdown.clone();
    {
        let s = Arc::clone(&shutdown);
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                tracing::info!("Ctrl+C received; shutting down");
                s.store(true, Ordering::Relaxed);
            }
        });
    }
    #[cfg(unix)]
    {
        let s = Arc::clone(&shutdown);
        tokio::spawn(async move {
            let mut sig = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("SIGTERM signal handler");
            // recv() only completes once SIGTERM actually arrives (it then
            // yields Some(()) unconditionally), so no result check is needed.
            sig.recv().await;
            tracing::info!("SIGTERM received; shutting down");
            s.store(true, Ordering::Relaxed);
        });
    }

    // ── HTTP status API (own std thread; never blocks the mining runtime) ──
    // GET /config serves a masked view of the LIVE config: secrets are
    // replaced with "***" so a loopback client can't read them, and PUT
    // /config treats "***" as "unchanged", masked round-trips can't clobber
    // real values. Only non-empty secrets are masked (an empty password stays
    // empty, which is the honest state). The API re-reads `shared_cfg` per
    // request, so values applied by PUT /config show up without a restart.
    let config_json = serde_json::to_value(&config).unwrap_or(serde_json::json!({}));
    let mut masked_config = config_json.clone();
    api::mask_secrets(&mut masked_config);
    // PUT /config needs the on-disk path; None when running from built-in
    // defaults (the endpoint then answers 501 instead of guessing).
    let api_config_path = if std::path::Path::new(&config_path).exists() {
        Some(config_path.clone())
    } else {
        None
    };
    // Report windows from the STARTUP config (mining.hashrate_windows): bad
    // entries are warned about and skipped, an all-bad list falls back to the
    // defaults. With a live handle attached, /summary re-resolves per request,
    // so hot-reload edits apply without a restart.
    let startup_report = metrics::build_report_windows(&config.mining.hashrate_windows);
    metrics::warn_invalid_window_entries(&startup_report.invalid);
    let _api_handle = api::spawn_server(
        &config.api,
        Arc::clone(&metrics),
        api::ServerInfo {
            base_node: config.node.base_node.clone(),
            network: config.node.network.clone(),
            devices: config.solver.active_devices(),
            config_json: masked_config,
            startup_windows: startup_report.windows,
            config_path: api_config_path,
        },
        shared_cfg.clone(),   // the same handle the watcher swaps, live values
        notifier.event_log(), // unified event ring, backs GET /1/events
    );

    // ── Periodic solution-rate line on stdout (xtminer-style) ───────────────
    // Windowed graphs/s + cycles/s over exact solver-reported counts; cadence
    // is live-reloadable via mining.hashrate_report_secs (0 disables). While
    // hashrate-only mode is active the cycles/s columns are omitted, that is
    // the visible difference between the two modes on stdout.
    let _monitor_handle = monitor::spawn_monitor(
        Arc::clone(&metrics),
        shared_cfg.clone(),
        Arc::clone(&hashrate_only),
    );

    // ── Config hot-reload watcher (own std thread) ────────────────────────
    let watch_shutdown = Arc::new(AtomicBool::new(false));
    // The CentCom threads need their own copies of these before the
    // watcher takes ownership below.
    let cc_cli = cli.clone();
    let cc_apply_log_level = apply_log_level.clone();
    let cc_hashrate_only = Some(Arc::clone(&apply_hashrate_only));
    let _watch_handle = config_watch::spawn_watcher(
        config_path.clone(),
        shared_cfg.clone(), // SharedConfig is an Arc, cheap to share
        cli,
        apply_log_level,
        Some(apply_hashrate_only),
        Arc::clone(&watch_shutdown),
    );

    // ── CentCom: poller + heartbeat (mining path only) ─────────────
    let mut cc_handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
    if let Some(cc_cfg) = config.centcom.clone() {
        cc_handles.push(centcom::spawn_poller(
            cc_cfg.clone(),
            Some(config_path.clone()),
            shared_cfg.clone(),
            cc_cli,
            cc_apply_log_level,
            cc_hashrate_only,
            cc_cache_path,
            cc_last_updated_at,
            Arc::clone(&watch_shutdown),
        ));
        cc_handles.push(centcom::spawn_heartbeat(
            cc_cfg,
            Arc::clone(&metrics),
            Arc::clone(&watch_shutdown),
        ));
        // Event poster: drains the notification ring buffer and posts
        // batches to CentCom at heartbeat cadence.
        cc_handles.push(centcom::spawn_event_poster(
            config.centcom.as_ref().unwrap().clone(),
            notifier.event_log(),
            Arc::clone(&watch_shutdown),
        ));
    }

    // ── Work source dispatch ───────────────────────────────────────────────
    // Solo (default): one-shot template probe proves the full gRPC path, then
    // the solo mining loop. Pool mode ([pool].url set or --pool-url): no base
    // node is involved at all, the pool pushes work over stratum, so there is
    // nothing to probe here; the login handshake in mining_supervisor is the
    // connectivity check (and it fails fast with a clear error).
    let ctx = Arc::new(work::MiningContext {
        cfg: shared_cfg, // the same handle the watcher swaps, live values
        metrics,
        notifier,
        shutdown,
        hashrate_only, // live flag: config value or runtime `h` keypress
        blocks_found: std::sync::atomic::AtomicU64::new(0),
    });

    // Single supervisor for all work sources: the `[[pool]]` chain (node +
    // stratum entries, failover via nexus::work_source), an empty list
    // degrades to the implicit bare-solo entry ([node].base_node), so the
    // no-pool behavior is unchanged. The supervisor runs the matching driver
    // per selection and flips entries on failure (xtminer failover rules).
    //
    // While no rate window has fully elapsed, the monitor stays silent,
    // cover that gap with a console spinner (TTY-only; no-op when piped or
    // reporting is disabled). The monitor retires it permanently on the first
    // tick carrying real data, or immediately if reporting is hot-reloaded off.
    if config.mining.hashrate_report_secs != 0 {
        nexus::spinner::start("collecting rate data");
    }

    let supervisor_result = work::mining_supervisor(ctx).await;
    // Retire any in-flight spinner before the final console output (e.g. a
    // stop that lands before the first window elapsed).
    nexus::spinner::stop();
    supervisor_result?;

    // Stop the watcher + CentCom threads before exiting.
    watch_shutdown.store(true, Ordering::Relaxed);
    if let Some(h) = _watch_handle {
        let _ = h.join();
    }
    for h in cc_handles {
        let _ = h.join();
    }

    Ok(())
}
