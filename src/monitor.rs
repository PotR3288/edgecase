// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Periodic solution-rate report on the console, adapted to Cuckaroo.
//
// Every `mining.hashrate_report_secs` (default 10 s; live-reloadable per tick)
// the monitor prints one line with windowed rates computed over the solver's
// exact solved-graph counts (credited from the solver's progress reports, see
// metrics.rs):
//
//   Solution rate: 4.26 graphs/s (30s) | Soon (5m) | Soon (15m) | Soon (1h) | 178.9 cycles/s (30s) | ...
//
// While hashrate-only mode is active the cycles/s columns are omitted, the
// line carries only the graphs/s windows. That omission IS the visible
// difference between the two modes on stdout: every other log line lives in
// logs/miner.log, never on the console (see nexus::logging).
//
// The windows come from `mining.hashrate_windows` (durations: bare integer =
// seconds, or an s/m/h/d suffix); the list is rebuilt live on config reload.
// While no window has fully elapsed yet the monitor stays silent entirely,
// no Soon-only lines, and a pre-data spinner (nexus::spinner, started in
// main) covers the gap; it retires permanently on the first tick carrying
// real data. Set the interval to 0 to disable the line entirely (no monitor
// thread).

use crate::config_watch::SharedConfig;
use crate::metrics::{
    CUCKAROO_CYCLE_LENGTH, Metrics, build_report_windows, warn_invalid_window_entries,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Format a graphs/s rate for display.
fn format_rate(r: f64) -> String {
    if r >= 1000.0 {
        format!("{:.2} g/s", r / 1000.0)
    } else {
        format!("{r:.2} graphs/s")
    }
}

/// One window's report part: the rate, or "Soon" while it fills.
fn window_part(rate: Option<f64>, label: &str) -> String {
    match rate {
        Some(r) => format!("{} ({})", format_rate(r), label),
        None => format!("Soon ({})", label),
    }
}

/// What one tick's rate data means for console output, drives both line
/// suppression and pre-data spinner retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickData {
    /// No window has fully elapsed yet (all `Soon`), stay silent; the
    /// pre-data spinner covers this gap.
    Filling,
    /// Windows have elapsed but every rate is 0.0, the solver hasn't
    /// produced work yet (startup, stuck GPU). Still not data: stay silent
    /// until the first positive rate lands.
    ZeroOnly,
    /// At least one window carries a positive rate, real data; print and
    /// retire the spinner permanently from here on (later zero-only ticks
    /// are meaningful and get printed too).
    Real,
}

/// Build the report line for one tick (pure, testable without threads).
/// Returns the line plus its [`TickData`] state. While no window carries a
/// positive rate yet, callers stay silent on the console, no `Soon`-only
/// lines and no meaningless startup zeros, and let the pre-data spinner
/// (started in main) cover the gap instead.
///
/// `show_cycles`: when false (hashrate-only mode is active), the cycles/s
/// columns are omitted entirely, that omission is what makes the two modes
/// visibly different on stdout, since no other log line ever reaches it.
pub fn build_report_line(
    m: &Metrics,
    windows: &[(u64, String)],
    show_cycles: bool,
) -> (String, TickData) {
    // One rate lookup per window, the graphs/s and cycles/s columns share
    // it (the first pass called window_rate twice per window per tick).
    let rates: Vec<Option<f64>> = windows
        .iter()
        .map(|&(secs, _)| m.window_rate(secs))
        .collect();
    let graphs_parts: Vec<String> = windows
        .iter()
        .zip(&rates)
        .map(|((_, label), rate)| window_part(*rate, label))
        .collect();

    // Cuckaroo cycle length, the node's own cuckaroo rate is cycles/s.
    // Omitted entirely while hashrate-only mode is active (see fn docs).
    let cycles_section: Option<String> = if show_cycles {
        Some(
            windows
                .iter()
                .zip(&rates)
                .map(|((_, label), rate)| match rate {
                    Some(g) => {
                        format!("{:.1} cycles/s ({label})", g * CUCKAROO_CYCLE_LENGTH as f64)
                    }
                    None => format!("Soon ({label})"),
                })
                .collect::<Vec<_>>()
                .join(" | "),
        )
    } else {
        None
    };

    // graphs/s windows, plus the cycles/s columns when shown.
    let rate_section = match &cycles_section {
        Some(cycles) => format!("{} | {}", graphs_parts.join(" | "), cycles),
        None => graphs_parts.join(" | "),
    };

    // Pool mode (stratum work source): "blocks" are accepted shares, label
    // them as such so a 0 isn't mistaken for solo block count.
    let pool = m.pool_mode.load(Ordering::Relaxed);
    let blocks_label = if pool { "shares" } else { "blocks" };
    let blocks = if pool {
        m.shares_good.load(Ordering::Relaxed)
    } else {
        m.blocks_good.load(Ordering::Relaxed)
    };
    let uptime = m.uptime_secs();
    let up_h = uptime / 3600;
    let up_m = (uptime % 3600) / 60;
    // Real data exists as soon as any window carries a positive rate. A
    // fully-elapsed window at 0.0 is honest but meaningless while the solver
    // hasn't produced work yet (startup, stuck GPU), those ticks stay
    // suppressed too, and the spinner keeps covering the gap.
    let data = if rates.iter().any(|r| matches!(r, Some(x) if *x > 0.0)) {
        TickData::Real
    } else if rates.iter().any(Option::is_some) {
        TickData::ZeroOnly
    } else {
        TickData::Filling
    };
    (
        format!(
            "Solution rate: {} | {blocks_label}={} | uptime={}h{:02}m",
            rate_section, blocks, up_h, up_m
        ),
        data,
    )
}

/// Spawn the monitor thread. Returns None when `hashrate_report_secs` is 0,
// the interval is re-read from live config every tick, so a hot-reload can
// both change the cadence and disable/enable the line without a restart. The
// report windows are rebuilt the same way: an edit to mining.hashrate_windows
// takes effect on the next tick (invalid entries are warned about then).
/// `hashrate_only` is the shared runtime mode flag (the `h` key and config
// hot-reload both flip it): while set, each line omits the cycles/s columns.
pub fn spawn_monitor(
    metrics: Arc<Metrics>,
    shared_config: SharedConfig,
    hashrate_only: Arc<AtomicBool>,
) -> Option<std::thread::JoinHandle<()>> {
    let initial = shared_config.load();
    if initial.mining.hashrate_report_secs == 0 {
        tracing::info!("Periodic hashrate line disabled (mining.hashrate_report_secs = 0)");
        return None;
    }

    Some(
        std::thread::Builder::new()
            .name("hashrate-monitor".to_string())
            .spawn(move || {
                let mut interval =
                    Duration::from_secs(shared_config.load().mining.hashrate_report_secs);
                let mut next_tick = Instant::now() + interval;
                // Current report windows, rebuilt live when the config changes.
                let mut current_windows =
                    build_report_windows(&shared_config.load().mining.hashrate_windows).windows;
                // Has any tick yet carried a positive rate? Gates the
                // suppression of Soon-only and zero-only startup ticks (see
                // TickData), once real data has shown, everything prints.
                let mut seen_real = false;
                loop {
                    // Sleep most of the way to the next tick instead of a
                    // fixed 100 ms poll: 10 needless wakeups/s per process.
                    // A 1 s cap keeps cadence hot-reloads responsive (the
                    // interval is re-read every tick, so a config change
                    // applies within ~1 s).
                    std::thread::sleep(
                        Duration::from_millis(1000)
                            .min(next_tick.saturating_duration_since(Instant::now())),
                    );
                    let now = Instant::now();
                    if now < next_tick {
                        continue;
                    }
                    // Live config: cadence + window changes apply on the next tick.
                    let cfg = shared_config.load();
                    let secs = cfg.mining.hashrate_report_secs;
                    if secs == 0 {
                        tracing::info!(
                            "Periodic hashrate line disabled by config (hashrate_report_secs = 0)"
                        );
                        // Reporting is gone for good, retire the pre-data
                        // spinner so it doesn't animate forever.
                        nexus::spinner::stop();
                        return;
                    }
                    interval = Duration::from_secs(secs);
                    // Rebuild the report windows when their entries changed.
                    let report_windows = build_report_windows(&cfg.mining.hashrate_windows);
                    if report_windows.windows != current_windows {
                        warn_invalid_window_entries(&report_windows.invalid);
                        tracing::info!(
                            "Hashrate report windows updated: {:?}",
                            report_windows.windows
                        );
                        current_windows = report_windows.windows;
                    }
                    // A late tick means this thread was descheduled or blocked,
                    // observed on saturated hosts, where it can stall for
                    // minutes right after startup. Tracing is file-only, so
                    // the stall needs a console companion line to be visible;
                    // then re-anchor to NOW: a missed tick is skipped, never
                    // replayed as a burst of duplicate lines.
                    let late = now.duration_since(next_tick);
                    if late > Duration::from_millis(2000) {
                        nexus::logging::stderr_colored(
                            &format!(
                                "hashrate monitor tick delayed by {}ms (thread descheduled or blocked)",
                                late.as_millis()
                            ),
                            "1;33",
                        );
                        tracing::warn!(
                            late_ms = late.as_millis(),
                            "hashrate monitor tick delayed (thread descheduled or blocked)"
                        );
                    }
                    next_tick = now + interval;
                    // Live mode flag: the `h` key or a config hot-reload can
                    // flip it between ticks, while set, cycles/s columns are
                    // omitted from this line (the visible mode difference).
                    let show_cycles = !hashrate_only.load(Ordering::Relaxed);
                    let (line, data) = build_report_line(&metrics, &current_windows, show_cycles);
                    // Once any tick has carried a positive rate, every later
                    // line is meaningful and gets printed, including honest
                    // zero-only windows (a stalled miner must stay visible).
                    if !seen_real && matches!(data, TickData::Filling | TickData::ZeroOnly) {
                        // No positive rate yet, stay silent on the console
                        // (no Soon-only lines, no meaningless startup zeros).
                        // The pre-data spinner started in main covers this gap.
                        continue;
                    }
                    if !seen_real {
                        // First tick carrying real rate data: retire the
                        // pre-data spinner permanently (idempotent when it
                        // never ran, e.g. non-tty or report-disabled runs).
                        seen_real = true;
                        nexus::spinner::stop();
                    }
                    nexus::logging::console_line(&line);
                }
            })
            .expect("failed to spawn hashrate monitor thread"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in default windows (what an absent config key resolves to).
    fn default_windows() -> Vec<(u64, String)> {
        build_report_windows(&crate::config::Config::default().mining.hashrate_windows).windows
    }

    #[test]
    fn unfilled_windows_show_soon() {
        let m = Metrics::new();
        let (line, data) = build_report_line(&m, &default_windows(), true);
        assert!(line.starts_with("Solution rate: "), "{line}");
        // No data yet, every window is Soon, blocks 0, and the caller must
        // stay silent (spinner covers this gap).
        assert_eq!(data, TickData::Filling);
        assert!(line.contains("Soon (30s)"), "{line}");
        assert!(line.contains("blocks=0"), "{line}");
    }

    #[test]
    fn elapsed_windows_at_zero_are_not_data_yet() {
        // Window has fully elapsed but the solver produced nothing: an honest
        // 0.0 rate is still not data, startup ticks like this stay
        // suppressed (the spinner keeps covering the gap) until a positive
        // rate lands.
        let m = Metrics::new();
        m.backdate_start(120);
        m.seed_sample(Instant::now() - Duration::from_secs(40), 0);
        // graphs_total stays 0 → every elapsed window rates exactly 0.0.
        let (line, data) = build_report_line(&m, &default_windows(), true);
        assert_eq!(data, TickData::ZeroOnly);
        assert!(!line.contains("Soon (30s)"), "{line}"); // window IS filled...
        assert!(line.contains("0.00 graphs/s (30s)"), "{line}"); // ...at zero
    }

    #[test]
    fn filled_window_shows_exact_rate_and_cycles() {
        let m = Metrics::new();
        // Backdate so the 30 s window has elapsed; seed a sample ring that
        // yields ~4.2 g/s (168 graphs over ~40 s).
        m.backdate_start(120);
        m.seed_sample(Instant::now() - Duration::from_secs(40), 0);
        m.graphs_total.store(168, Ordering::Relaxed);

        let (line, data) = build_report_line(&m, &default_windows(), true);
        // The 30 s window must show a real rate (not Soon) and the cycles/s
        // column must be graphs × 42. Longer windows are still filling, but
        // Any positive rate flips the state to Real (spinner retires).
        assert_eq!(data, TickData::Real);
        assert!(!line.contains("Soon (30s)"), "{line}");
        assert!(line.contains("graphs/s (30s)"), "{line}");
        assert!(line.contains("cycles/s"), "{line}");
        assert!(line.contains("Soon (1h)"), "{line}");
        let rate: f64 = line
            .split(" | ")
            .next()
            .unwrap()
            .trim_start_matches("Solution rate: ")
            // "4.26 graphs/s (30s)" → take the leading number only.
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .expect("first window must lead with a bare number");
        assert!((rate - 4.2).abs() < 0.15, "{line}");
    }

    #[test]
    fn hashrate_only_mode_omits_cycles_columns() {
        let m = Metrics::new();
        // Same seeded data as filled_window_shows_exact_rate_and_cycles, the
        // only difference between the two lines must be the cycles/s columns.
        m.backdate_start(120);
        m.seed_sample(Instant::now() - Duration::from_secs(40), 0);
        m.graphs_total.store(168, Ordering::Relaxed);

        let (full, _) = build_report_line(&m, &default_windows(), true);
        let (only, data) = build_report_line(&m, &default_windows(), false);
        assert_eq!(data, TickData::Real); // suppression logic is rate-based, unchanged
        // graphs/s windows stay...
        assert!(only.contains("graphs/s (30s)"), "{only}");
        assert!(only.contains("Soon (1h)"), "{only}");
        // ...but no cycles/s column at all, that omission is the visible
        // difference between hashrate-only and full mode on stdout.
        assert!(!only.contains("cycles/s"), "{only}");
        assert!(full.contains("cycles/s"), "{full}");
        // The rest of the line (blocks, uptime) is untouched by the flag.
        assert!(only.contains("blocks=0"), "{only}");
        assert!(only.contains("uptime="), "{only}");
    }

    #[test]
    fn custom_windows_are_used_verbatim() {
        let m = Metrics::new();
        let windows: Vec<(u64, String)> = vec![(45, "45s".to_string())];
        let (line, data) = build_report_line(&m, &windows, true);
        assert_eq!(data, TickData::Filling); // nothing sampled yet
        assert!(line.contains("Soon (45s)"), "{line}");
        // No default-window columns leak in.
        assert!(!line.contains("(30s)"), "{line}");
        assert!(!line.contains("(1h)"), "{line}");
    }

    #[test]
    fn blocks_and_uptime_are_reported() {
        let m = Metrics::new();
        m.backdate_start(3725); // 1h02m05s
        m.record_block_accepted();
        m.record_block_accepted();
        let line = build_report_line(&m, &default_windows(), true).0;
        assert!(line.contains("blocks=2"), "{line}");
        assert!(line.contains("uptime=1h02m"), "{line}");
    }

    #[test]
    fn pool_mode_labels_shares_not_blocks() {
        let m = Metrics::new();
        m.pool_mode.store(true, Ordering::Relaxed);
        m.record_share_accepted();
        m.record_share_accepted();
        m.record_share_accepted();
        // Solo block counters must not leak into the pool-mode line.
        m.record_block_accepted();
        let line = build_report_line(&m, &default_windows(), true).0;
        assert!(line.contains("shares=3"), "{line}");
        assert!(!line.contains("blocks="), "{line}");
    }
}
