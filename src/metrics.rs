// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Shared live metrics: graph throughput (Cuckaroo "hashrate"), block
// submission counters, current-template state, and pause/stop control flags.
//
// The mining loop writes; the HTTP API (api.rs) and the stdout hashrate
// monitor read on their own threads. All fields are atomics or small Mutexes
// so no lock is ever held across an await.
//
// Rate semantics: `graphs_total` is exact: it is credited from the solver's
// own progress reports (each solver subprocess emits its cumulative solved-
// graph count every few seconds; work.rs forwards the deltas here). A 1 s
// background sampler keeps a ring of (time, total) samples so windowed rates
// are computed over real counts, never estimated from wall time.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Historical default report windows (seconds): 30 s, 5 m, 15 m, 1 h, same
/// as xtminer's display.hashrate_windows default. Cuckaroo work is slow (one
/// graph ~130 ms), so the shortest window is 30 s rather than xmrig's 10 s,
/// a 10 s window would be dominated by template-fetch gaps and look like
/// hashrate collapse. Live configs resolve through [`build_report_windows`]
/// instead of this constant; it only backs an all-invalid config list.
pub const DEFAULT_REPORT_WINDOWS: [(u64, &str); 4] =
    [(30, "30s"), (300, "5m"), (900, "15m"), (3600, "1h")];

/// Display label for a window length: `45s`, `5m`, `2h`, `1d`.
pub fn window_label(secs: u64) -> String {
    if secs >= SECS_PER_DAY && secs.is_multiple_of(SECS_PER_DAY) {
        format!("{}d", secs / SECS_PER_DAY)
    } else if secs >= SECS_PER_HOUR && secs.is_multiple_of(SECS_PER_HOUR) {
        format!("{}h", secs / SECS_PER_HOUR)
    } else if secs >= SECS_PER_MINUTE && secs.is_multiple_of(SECS_PER_MINUTE) {
        format!("{}m", secs / SECS_PER_MINUTE)
    } else {
        format!("{}s", secs)
    }
}

/// Seconds-per-unit table shared by [`window_label`] and
/// [`crate::config::parse_window_secs`], one source, not two copies.
pub const SECS_PER_MINUTE: u64 = 60;
pub const SECS_PER_HOUR: u64 = 3600;
pub const SECS_PER_DAY: u64 = 86_400;

/// Resolved report-window set: the live (or default) windows plus the
/// configured entries that failed to parse. Replaces the former tuple
/// return whose `.0` / `.1` call sites read as raw indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportWindows {
    /// (window seconds, display label), sorted narrowest-first, deduped by length.
    pub windows: Vec<(u64, String)>,
    /// Configured entries that failed to parse, the caller warns about these.
    pub invalid: Vec<String>,
}

impl ReportWindows {
    /// Widest configured window in seconds, or the historical 1 h default
    /// when the list is empty (sample retention needs a floor).
    pub fn widest_secs(&self) -> u64 {
        self.windows
            .iter()
            .map(|&(secs, _)| secs)
            .max()
            .unwrap_or(DEFAULT_REPORT_WINDOWS[3].0)
    }
}

/// Build the report windows from configured `mining.hashrate_windows` entries
/// (durations: `90`, `"90s"`, `"5m"`, `"2h"`, `"1d"`). Unparseable or zero
/// entries come back in `invalid` for the caller to warn about; if nothing
/// valid remains, the historical default is used. The result is sorted
/// narrowest-first (display order depends on it) and deduped by length.
pub fn build_report_windows(entries: &[String]) -> ReportWindows {
    let mut invalid = Vec::new();
    let mut windows: Vec<(u64, String)> = Vec::new();
    for entry in entries {
        match crate::config::parse_window_secs(entry) {
            Some(0) => invalid.push(format!("{entry} (zero; must be > 0)")),
            Some(secs) => windows.push((secs, window_label(secs))),
            None => invalid.push(entry.clone()),
        }
    }
    if windows.is_empty() {
        return ReportWindows {
            windows: DEFAULT_REPORT_WINDOWS
                .iter()
                .map(|&(s, l)| (s, l.to_string()))
                .collect(),
            invalid,
        };
    }
    windows.sort_by_key(|&(secs, _)| secs);
    windows.dedup_by_key(|w| w.0);
    ReportWindows { windows, invalid }
}

/// The single warning text for invalid `mining.hashrate_windows` entries,
/// used at startup (main.rs) and on live reload (monitor.rs), so a bad entry
/// is described identically no matter when it is seen.
pub fn warn_invalid_window_entries(invalid: &[String]) {
    for entry in invalid {
        tracing::warn!(
            "Ignoring invalid mining.hashrate_windows entry '{}' (use 90, \"90s\", \"5m\", \"2h\", \"1d\")",
            entry
        );
    }
}

/// Cuckaroo cycle length, one graph is a 42-cycle, so cycles/s = graphs/s × 42.
pub const CUCKAROO_CYCLE_LENGTH: u32 = 42;

/// Current-template state (the Mutex is only held for nanosecond-scale reads).
#[derive(Debug, Default)]
pub struct TemplateState {
    pub height: u64,
    pub target_difficulty: u64,
    /// Unix millis of the last successful template fetch (0 = never).
    pub last_fetch_ms: u64,
}

/// Ring of (sample_time, cumulative_total) samples with honest-window rate
/// lookup. The metrics sampler drives the `Metrics.ring` instance; the
/// periodic report task (work.rs) runs its OWN SampleRing on the same
/// algorithm, neither reimplements the windowing logic. A window that has
/// not fully elapsed since `start` returns None, never a short-slice
/// estimate.
pub struct SampleRing {
    /// Process/task start: the anchor for "window fully elapsed" checks.
    start: Mutex<Instant>,
    /// (sample instant, cumulative total), appended by the writer, cloned
    /// by readers under a short lock.
    samples: Mutex<Vec<(Instant, u64)>>,
}

impl SampleRing {
    pub fn new(start: Instant) -> Self {
        Self {
            start: Mutex::new(start),
            samples: Mutex::new(Vec::new()),
        }
    }

    /// The start instant (for the API's window-elapsed checks).
    pub fn start_instant(&self) -> Instant {
        *self.start.lock().unwrap()
    }

    /// Append a sample and prune everything older than `keep_secs`, the
    /// caller derives that from the widest LIVE window so a hot-reload that
    /// widens or narrows the windows takes effect on the next sample.
    /// The lock is held only for the push/prune, never across a sleep.
    pub fn push_sample(&self, at: Instant, total: u64, keep_secs: f64) {
        let mut samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        samples.push((at, total));
        while samples.len() > 1 && at.duration_since(samples[0].0).as_secs_f64() > keep_secs {
            samples.remove(0);
        }
    }

    /// Rate over the last `window_secs`, anchored on the newest sample at or
    /// before the window boundary, honest-window logic: a window that
    /// not yet elapsed returns None rather than a short-slice rate.
    pub fn window_rate(&self, window_secs: u64, current_total: u64) -> Option<f64> {
        let now = Instant::now();
        if now.duration_since(self.start_instant()).as_secs_f64() < window_secs as f64 {
            return None;
        }
        let samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        let &(t, c) = samples
            .iter()
            .rev()
            .find(|&&(st, _)| now.duration_since(st).as_secs_f64() >= window_secs as f64)?;
        let dt = now.duration_since(t).as_secs_f64();
        Some((current_total - c) as f64 / dt)
    }

    /// Backdate the start, test-only, so windowed-rate logic can be
    /// exercised without sleeping.
    #[cfg(test)]
    pub fn backdate_start(&self, secs: u64) {
        *self.start.lock().unwrap() = Instant::now() - Duration::from_secs(secs);
    }

    /// Seed the ring directly, test-only.
    #[cfg(test)]
    pub fn seed_sample(&self, at: Instant, total: u64) {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, total));
    }
}

/// Everything the API server thread and the hashrate monitor need.
pub struct Metrics {
    /// Cumulative graphs solved, exact, credited from solver progress reports.
    pub graphs_total: AtomicU64,
    /// Solver subprocesses currently mining (one per active GPU).
    pub solvers_active: AtomicU32,
    /// Blocks submitted and accepted by the base node (no gRPC error).
    pub blocks_good: AtomicU64,
    /// Block submissions that returned a gRPC error.
    pub blocks_bad: AtomicU64,
    /// Pool mode: shares the pool accepted (id-correlated submit replies).
    pub shares_good: AtomicU64,
    /// Pool mode: share submissions the pool rejected.
    pub shares_bad: AtomicU64,
    /// Unix millis of the last successful template fetch (0 = never).
    pub last_template_ms: AtomicU64,
    /// Pool mode active, set once by mining_supervisor before any session.
    /// The monitor line shows "shares=" instead of "blocks=" when this is on.
    pub pool_mode: Arc<AtomicBool>,
    /// The work source the supervisor currently mines (pool_manager
    /// active_pool → "kind url"), refreshed by the supervisor on every
    /// selection change; the API summary surfaces it. Empty until first
    /// selection (or when no entry is enabled, honest null semantics).
    pub active_work_source: Mutex<String>,
    /// Current template height / target difficulty (for the status payload).
    pub current: Mutex<TemplateState>,
    /// pause/resume control (json_rpc), observed by the mining loop.
    pub enabled: Arc<AtomicBool>,
    /// graceful stop (json_rpc "stop"), same flag as Ctrl+C.
    pub shutdown: Arc<AtomicBool>,
    /// 1 s sample ring of (time, graphs_total) for windowed rates. Written by
    /// the sampler thread only; readers clone under a short lock.
    ring: SampleRing,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            graphs_total: AtomicU64::new(0),
            solvers_active: AtomicU32::new(0),
            blocks_good: AtomicU64::new(0),
            blocks_bad: AtomicU64::new(0),
            shares_good: AtomicU64::new(0),
            shares_bad: AtomicU64::new(0),
            last_template_ms: AtomicU64::new(0),
            pool_mode: Arc::new(AtomicBool::new(false)),
            active_work_source: Mutex::new(String::new()),
            current: Mutex::new(TemplateState::default()),
            enabled: Arc::new(AtomicBool::new(true)),
            shutdown: Arc::new(AtomicBool::new(false)),
            ring: SampleRing::new(Instant::now()),
        }
    }

    /// Start the background sampler thread (1 s cadence). Called once from
    /// main; lives for the process lifetime. Sample retention tracks the
    /// widest LIVE `mining.hashrate_windows` entry plus a margin, so a
    /// hot-reload that widens or narrows the windows takes effect on the next
    /// sample without a restart.
    pub fn start_sampler(
        self: &Arc<Self>,
        shared_config: crate::config_watch::SharedConfig,
    ) -> std::thread::JoinHandle<()> {
        let m = Arc::clone(self);
        std::thread::Builder::new()
            .name("rate-sampler".to_string())
            .spawn(move || {
                loop {
                    let total = m.graphs_total.load(Ordering::Relaxed);
                    // Retention from the live config each tick (wait-free load).
                    let cfg = shared_config.load();
                    let windows = build_report_windows(&cfg.mining.hashrate_windows);
                    let keep_secs = windows.widest_secs() as f64 + 2.0;
                    // Hold the lock only for the push/prune (inside push_sample),
                    // not across the sleep below. Holding it while sleeping
                    // made every reader (the hashrate monitor tick, API
                    // summaries) block on this mutex up to a full second per
                    // iteration; under CPU saturation that contention starved
                    // the monitor thread for minutes right after startup.
                    m.ring.push_sample(Instant::now(), total, keep_secs);
                    std::thread::sleep(Duration::from_secs(1));
                }
            })
            .expect("failed to spawn rate sampler thread")
    }

    /// A solver subprocess started mining. Called once per spawned child.
    pub fn solver_started(&self) {
        self.solvers_active.fetch_add(1, Ordering::Relaxed);
    }

    /// A solver subprocess stopped (killed on block/stale-tip or exited).
    /// Called exactly once per `solver_started`.
    pub fn solver_stopped(&self) {
        self.solvers_active.fetch_sub(1, Ordering::Relaxed);
    }

    /// Credit graphs solved by a solver progress report. `n` is the delta of
    /// that solver's cumulative count since its previous report (work.rs
    /// computes it). Exact, no estimation involved.
    pub fn record_graphs(&self, n: u64) {
        if n > 0 {
            self.graphs_total.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Record a template fetch success.
    pub fn record_template(&self, height: u64, target_difficulty: u64) {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.last_template_ms.store(now_ms, Ordering::Relaxed);
        let mut cur = self.current.lock().unwrap();
        cur.height = height;
        cur.target_difficulty = target_difficulty;
        cur.last_fetch_ms = now_ms;
    }

    pub fn record_block_accepted(&self) {
        self.blocks_good.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_block_rejected(&self) {
        self.blocks_bad.fetch_add(1, Ordering::Relaxed);
    }

    /// Pool mode: the pool accepted a share (id-correlated submit reply).
    pub fn record_share_accepted(&self) {
        self.shares_good.fetch_add(1, Ordering::Relaxed);
    }

    /// Pool mode: the pool rejected a share.
    pub fn record_share_rejected(&self) {
        self.shares_bad.fetch_add(1, Ordering::Relaxed);
    }

    /// Rate over the last `window_secs`, see [`SampleRing::window_rate`].
    pub fn window_rate(&self, window_secs: u64) -> Option<f64> {
        let current_total = self.graphs_total.load(Ordering::Relaxed);
        self.ring.window_rate(window_secs, current_total)
    }

    pub fn uptime_secs(&self) -> u64 {
        self.ring.start_instant().elapsed().as_secs()
    }

    /// Process start instant (for the API's window-elapsed checks).
    pub fn started(&self) -> Instant {
        self.ring.start_instant()
    }

    /// Backdate the process start, test-only, so windowed-rate logic can be
    /// exercised without sleeping.
    #[cfg(test)]
    pub fn backdate_start(&self, secs: u64) {
        self.ring.backdate_start(secs);
    }

    /// Seed the sample ring directly, test-only.
    #[cfg(test)]
    pub fn seed_sample(&self, at: Instant, total: u64) {
        self.ring.seed_sample(at, total);
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ApiState, ServerInfo};
    use nexus::api::ApiHooks;

    #[test]
    fn window_rate_is_none_before_window_elapses() {
        let m = Metrics::new();
        assert!(m.window_rate(30).is_none());
    }

    /// The built-in default report windows, same resolution monitor.rs uses.
    fn default_windows() -> Vec<(u64, String)> {
        build_report_windows(&crate::config::Config::default().mining.hashrate_windows).windows
    }

    /// The real API summary payload (GET /2/summary) for a Metrics instance,
    /// served through the same `ApiHooks::summary` trait method the nexus
    /// router calls, the user-facing consumer of the counters that do not
    /// appear on the stdout report line.
    fn api_summary(m: Metrics) -> serde_json::Value {
        let info = ServerInfo {
            base_node: String::new(),
            network: "esmeralda".to_string(),
            devices: vec![0],
            config_json: serde_json::json!({}),
            startup_windows: default_windows(),
            config_path: None,
        };
        let state = ApiState::new(
            Arc::new(m),
            info,
            Arc::new(nexus::notify::EventLog::default()),
        );
        ApiHooks::summary(&state, 2)
    }

    #[test]
    fn record_graphs_shows_up_in_the_report_line_rate() {
        let m = Metrics::new();
        // Same seeding pattern as monitor.rs's filled_window test, but the
        // graphs are credited through the real mutator the work loop calls.
        m.backdate_start(120);
        m.seed_sample(Instant::now() - Duration::from_secs(40), 0);
        m.record_graphs(168);
        let (line, data) = crate::monitor::build_report_line(&m, &default_windows(), true);
        assert_eq!(data, crate::monitor::TickData::Real);
        let rate: f64 = line
            .split(" | ")
            .next()
            .unwrap()
            .trim_start_matches("Solution rate: ")
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .expect("first window must lead with a bare number");
        assert!((rate - 4.2).abs() < 0.15, "{line}");
        // Zero deltas are no-ops: the credited total stays 168.
        m.record_graphs(0);
        let v = api_summary(m);
        assert_eq!(v["results"]["graphs_total"].as_u64(), Some(168));
    }

    // Note: `solver_active_count_tracks_start_stop` stays a counter-level
    // assertion on purpose: `solvers_active` has NO production reader yet
    // (only metrics.rs writes it), so there is no user-facing surface to
    // promote the assertion to. It drives the real mutators.

    #[test]
    fn block_counters_reach_the_report_line_and_api_summary() {
        let m = Metrics::new();
        m.record_block_accepted();
        m.record_block_rejected();
        // The stdout line renders the accepted count...
        let line = crate::monitor::build_report_line(&m, &default_windows(), true).0;
        assert!(line.contains("blocks=1"), "{line}");
        // ...and the API summary exposes both counters.
        let v = api_summary(m);
        assert_eq!(v["results"]["blocks_found"].as_u64(), Some(1));
        assert_eq!(v["results"]["blocks_rejected"].as_u64(), Some(1));
    }

    #[test]
    fn template_state_reaches_the_api_summary() {
        let m = Metrics::new();
        m.record_template(940_635, 232);
        let v = api_summary(m);
        assert_eq!(v["current_template"]["height"].as_u64(), Some(940_635));
        assert_eq!(
            v["current_template"]["target_difficulty"].as_u64(),
            Some(232)
        );
        // last_template_ms was set: connection uptime is now measured from it
        // (a freshly fetched template yields ~0 s, not the never-set fallback).
        assert!(v["connection"]["uptime"].is_u64());
    }

    #[test]
    fn window_label_formats() {
        assert_eq!(window_label(45), "45s");
        assert_eq!(window_label(300), "5m");
        assert_eq!(window_label(7200), "2h");
        assert_eq!(window_label(86_400), "1d");
    }

    #[test]
    fn build_report_windows_sorts_narrowest_first_and_dedupes() {
        let entries: Vec<String> = ["90", "5m", "30", "5m"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let report = build_report_windows(&entries);
        assert_eq!(report.invalid, Vec::<String>::new());
        assert_eq!(
            report.windows.iter().map(|&(s, _)| s).collect::<Vec<_>>(),
            vec![30, 90, 300]
        );
    }

    #[test]
    fn build_report_windows_reports_bad_entries_and_falls_back_when_all_bad() {
        let entries: Vec<String> = ["5x", "0"].iter().map(|s| s.to_string()).collect();
        let report = build_report_windows(&entries);
        assert_eq!(report.invalid.len(), 2);
        // All-bad → historical default.
        assert_eq!(
            report.windows.iter().map(|&(s, _)| s).collect::<Vec<_>>(),
            vec![30, 300, 900, 3600]
        );

        // Mixed: valid entries win, bad ones are reported.
        let mixed: Vec<String> = ["5x", "2h"].iter().map(|s| s.to_string()).collect();
        let report = build_report_windows(&mixed);
        assert_eq!(report.invalid, vec!["5x".to_string()]);
        assert_eq!(report.windows, vec![(7200, "2h".to_string())]);
    }

    #[test]
    fn widest_secs_falls_back_to_the_default_when_empty() {
        let report = build_report_windows(&["5x".to_string()]);
        assert_eq!(report.widest_secs(), DEFAULT_REPORT_WINDOWS[3].0);
        let report = build_report_windows(&["2h".to_string()]);
        assert_eq!(report.widest_secs(), 7200);
    }

    #[test]
    fn parse_window_secs_formats() {
        assert_eq!(crate::config::parse_window_secs("90"), Some(90));
        assert_eq!(crate::config::parse_window_secs("90s"), Some(90));
        assert_eq!(crate::config::parse_window_secs("5m"), Some(300));
        assert_eq!(crate::config::parse_window_secs("2h"), Some(7200));
        assert_eq!(crate::config::parse_window_secs("1d"), Some(86_400));
        assert_eq!(crate::config::parse_window_secs(" 5m "), Some(300));
        // Overflow must not wrap into a silently huge window.
        assert_eq!(
            crate::config::parse_window_secs("99999999999999999999d"),
            None
        );
        assert_eq!(crate::config::parse_window_secs("m"), None);
        assert_eq!(crate::config::parse_window_secs(""), None);
        assert_eq!(crate::config::parse_window_secs("5x"), None);
    }
}
