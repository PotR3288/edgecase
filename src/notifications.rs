// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Channel-agnostic mining-event notifications for edgecase.
//
// The `Event` enum describes *what happened*; the
// `Dispatcher` fans an event out to every enabled channel and records every
// event into the unified event ring (GET /1/events). No channels are
// registered today, email delivery lives in CentCom; Telegram/Discord/etc.
// slot in behind the same trait (`channels/` is the placeholder) without
// touching mining code.
//
// Every event also maps onto the unified machine-readable vocabulary in
// nexus (`nexus::notify::Event` via the `From` impl below) and lands in the
// dispatcher's `EventLog` ring, which the API serves at GET /1/events.

pub mod channels;

use std::sync::Arc;

/// A mining event worth notifying about. Channel-agnostic, carriers render
/// it into their own message format.
#[derive(Debug, Clone)]
pub enum Event {
    /// A block was found and submitted to the base node.
    BlockFound {
        height: u64,
        nonce: u64,
        difficulty: u64,
        status: String, // "accepted" | "rejected: <err>"
    },
    /// Connection to the base node was lost or a mining cycle failed.
    NodeConnectionLost { error: String },
    /// Base-node connection has been restored after a failure.
    NodeConnectionRestored,
    /// Periodic status report (rate + blocks found summary).
    PeriodicReport {
        /// One entry per configured `mining.hashrate_windows` slot, in display
        /// order (narrowest first): `(window_secs, rate graphs/s)`. The rate is
        /// None while that window is still filling, honest "not measured yet",
        /// never a short-slice estimate or a fake 0.
        windows: Vec<(u64, Option<f64>)>,
        blocks_found: u64,
        uptime_secs: u64,
    },
    /// Miner has started, solver path resolved and mining loop launched.
    MiningStarted {
        base_node: String,
        network: String,
        wallet_address: String,
        devices: Vec<i32>,
    },
    /// Miner has stopped after a session (Ctrl+C / signal).
    MinerStopped { blocks_found: u64, uptime_secs: u64 },
    /// The miner switched into or out of a donation slot. Pool mode logs in
    /// with one wallet for the whole session, so a boundary crossing forces
    /// a re-login and this event marks the transition (solo mode rotates per
    /// template, no switch to announce).
    DonationSwitch {
        /// true = this session donates; false = back to the operator wallet.
        donating: bool,
        /// The wallet now in effect (donation address when donating,
        /// operator's payout wallet otherwise).
        wallet: String,
    },
}

impl Event {
    /// Short human-readable title for the event (message subjects, console).
    pub fn subject(&self) -> &'static str {
        match self {
            Event::BlockFound { status, .. } => {
                if status == "accepted" {
                    "Block Accepted!"
                } else {
                    "Block Submitted"
                }
            }
            Event::NodeConnectionLost { .. } => "Base Node Connection Lost",
            Event::NodeConnectionRestored => "Base Node Restored",
            Event::PeriodicReport { .. } => "Mining Report",
            Event::MiningStarted { .. } => "Miner Started",
            Event::MinerStopped { .. } => "Miner Stopped",
            Event::DonationSwitch { .. } => "Donation Switch",
        }
    }

    /// Plain-text rendering of the event body, the channel-neutral default.
    pub fn body(&self, miner_id: &str) -> String {
        match self {
            Event::BlockFound {
                height,
                nonce,
                difficulty,
                status,
            } => format!(
                "Cuckaroo29 block found and submitted!\n\n\
                 Miner ID: {}\n\
                 Height:   {}\n\
                 Nonce:    {}\n\
                 Difficulty: {} (target met)\n\
                 Status:   {}\n",
                miner_id, height, nonce, difficulty, status
            ),
            Event::NodeConnectionLost { error } => format!(
                "Connection to the Tari base node lost!\n\n\
                 Miner ID: {}\n\
                 Error:    {}\n\n\
                 The miner will keep retrying and resume with fresh work when \
                 the connection is restored.\n",
                miner_id, error
            ),
            Event::NodeConnectionRestored => format!(
                "Base node connection restored!\n\n\
                 Miner ID: {}\n\n\
                 Connection to the base node has been re-established. Mining \
                 will resume normally with a fresh template.\n",
                miner_id
            ),
            Event::PeriodicReport {
                windows,
                blocks_found,
                uptime_secs,
            } => {
                let hours = uptime_secs / 3600;
                let mins = (uptime_secs % 3600) / 60;
                // One line per configured window, "Soon" while it is still
                // filling (honest: no short-slice rate, no fake 0). Same
                // labels as the console monitor and API summary.
                let mut windows_str = String::new();
                for (secs, rate) in windows {
                    use std::fmt::Write;
                    let label = crate::metrics::window_label(*secs);
                    match rate {
                        Some(r) => {
                            writeln!(&mut windows_str, "  {:>10.2} graphs/s ({})", r, label).ok();
                        }
                        None => {
                            writeln!(&mut windows_str, "  {:>10} ({})", "Soon", label).ok();
                        }
                    }
                }
                format!(
                    "Periodic mining report\n\n\
                     Miner ID:      {}\n\
                     Uptime:        {}h {}m\n\
                     Blocks found:  {}\n\n\
                     Windowed rates:\n{}\n",
                    miner_id, hours, mins, blocks_found, windows_str
                )
            }
            Event::MiningStarted {
                base_node,
                network,
                wallet_address,
                devices,
            } => format!(
                "Miner started!\n\n\
                 Miner ID:         {}\n\
                 Base node:        {}\n\
                 Network:          {}\n\
                 Wallet Address:   {}\n\
                 CUDA Device(s):   {}\n",
                miner_id,
                base_node,
                network,
                wallet_address,
                devices
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Event::MinerStopped {
                blocks_found,
                uptime_secs,
            } => format!(
                "Miner stopped.\n\n\
                 Miner ID:         {}\n\
                 Uptime:           {}s\n\
                 Blocks found:     {}\n",
                miner_id, uptime_secs, blocks_found
            ),
            Event::DonationSwitch { donating, wallet } => {
                let state = if *donating {
                    "NOW DONATING"
                } else {
                    "donation ended"
                };
                format!(
                    "Donation state changed.\n\n\
                     Miner ID:         {}\n\
                     State:            {}\n\
                     Active wallet:    {}\n",
                    miner_id, state, wallet
                )
            }
        }
    }
}

/// The shared [`Channel`] trait and the channel-neutral event envelope are
/// nexus code. edgecase keeps
/// the `Event` vocabulary above and its rendering; channels adapt it into an
/// [`EmailEvent`].
pub use nexus::notify::{Channel, EmailEvent};

/// Map edgecase's internal event onto the unified machine-readable
/// vocabulary in nexus ([`nexus::notify::Event`]). This is edgecase's half
/// of the shared vocabulary contract: every variant must map, units stay
/// graphs/s (never coerced to H/s), and "unknown" stays `None`, never 0.
impl From<&Event> for nexus::notify::Event {
    fn from(e: &Event) -> Self {
        match e {
            Event::BlockFound {
                height,
                nonce,
                difficulty,
                status,
            } => {
                let (kind, detail) = if status == "accepted" {
                    (nexus::notify::EventKind::SolutionAccepted, None)
                } else {
                    // status is "rejected: <err>", split the reason out.
                    let reason = status.strip_prefix("rejected: ").unwrap_or(status);
                    (
                        nexus::notify::EventKind::SolutionRejected,
                        Some(reason.to_string()),
                    )
                };
                Self::now(kind)
                    .with_height(*height)
                    .with_nonce(*nonce)
                    .with_difficulty(*difficulty)
                    .with_detail_opt(detail)
            }
            Event::NodeConnectionLost { error } => {
                Self::now(nexus::notify::EventKind::WorkSourceLost).with_detail(error.clone())
            }
            Event::NodeConnectionRestored => {
                Self::now(nexus::notify::EventKind::WorkSourceRestored)
            }
            Event::PeriodicReport { windows, .. } => {
                let mut ev = Self::now(nexus::notify::EventKind::PeriodicReport);
                // Only measured rates enter the structured payload, a window
                // still filling is "not measured yet", never a fake 0. Each
                // carries its own window length (nexus Rate supports per-entry
                // windows).
                for &(secs, rate) in windows {
                    if let Some(r) = rate {
                        ev = ev.with_rate(nexus::notify::Rate {
                            value: r,
                            unit: nexus::notify::RateUnit::GraphsPerSecond,
                            window_secs: Some(secs),
                        });
                    }
                }
                ev
            }
            Event::MiningStarted { base_node, .. } => {
                Self::now(nexus::notify::EventKind::MiningStarted)
                    .with_work_source(base_node.clone())
            }
            Event::MinerStopped { .. } => Self::now(nexus::notify::EventKind::MinerStopped),
            Event::DonationSwitch { donating, wallet } => {
                Self::now(nexus::notify::EventKind::DonationSwitch).with_detail(format!(
                    "{}; wallet {wallet}",
                    if *donating {
                        "donating"
                    } else {
                        "donation ended"
                    }
                ))
            }
        }
    }
}

/// Render an [`Event`] into the channel-neutral [`EmailEvent`] envelope
/// (subject + body) that the shared transports carry.
pub fn email_event(event: &Event, miner_id: &str) -> EmailEvent {
    EmailEvent {
        subject: event.subject().to_string(),
        body: event.body(miner_id),
    }
}

/// Fans events out to every configured, enabled channel. Wraps the shared
/// nexus dispatcher; edgecase adds only the `Event` → `EmailEvent`
/// render step. Every event also lands in the unified `EventLog` ring
/// (nexus vocabulary) that the API serves via GET /1/events.
pub struct Dispatcher {
    inner: nexus::notify::Dispatcher,
    /// Miner identity shown in message bodies (mining.miner_id → first
    /// enabled pool's worker_id → wallet address; resolved once at startup
    /// via `Config::miner_identity()`).
    miner_id: String,
    /// Unified-vocabulary event ring, shared with the API surface.
    event_log: Arc<nexus::notify::EventLog>,
}

impl Dispatcher {
    /// Build a dispatcher. Registers no channels today, email delivery lives
    /// in CentCom; this dispatcher exists for the unified event ring (and
    /// future channels).
    pub fn build(miner_id: String) -> Self {
        let channels: Vec<Box<dyn Channel>> = Vec::new();

        Self {
            inner: nexus::notify::Dispatcher::new(miner_id.clone(), channels),
            miner_id,
            event_log: Arc::new(nexus::notify::EventLog::default()),
        }
    }

    /// True when at least one channel is active. Unused today (event
    /// generation happens regardless of channel count, events feed the
    /// unified ring even with no channels) but part of the dispatcher API
    /// for future gating decisions.
    #[allow(dead_code)]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_enabled()
    }

    /// The unified-vocabulary event ring (shared with the API's GET /1/events).
    pub fn event_log(&self) -> Arc<nexus::notify::EventLog> {
        Arc::clone(&self.event_log)
    }

    /// Send a notification for the given event to every enabled channel,
    /// and record it in the unified event ring. Non-blocking, each channel
    /// does its own async/thread dispatch, and errors are logged, never
    /// propagated.
    pub fn send(&self, event: Event) {
        // Record FIRST: the unified log captures everything the miner
        // emits, regardless of whether any channel is enabled.
        self.event_log.push(nexus::notify::Event::from(&event));
        self.inner.send(&email_event(&event, &self.miner_id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_event_renders_a_nonempty_body() {
        let events = vec![
            Event::BlockFound {
                height: 940635,
                nonce: 120,
                difficulty: 232,
                status: "accepted".to_string(),
            },
            Event::NodeConnectionLost {
                error: "timeout".to_string(),
            },
            Event::NodeConnectionRestored,
            Event::PeriodicReport {
                windows: vec![(30, Some(4.26)), (300, None)],
                blocks_found: 18,
                uptime_secs: 9420,
            },
            Event::MiningStarted {
                base_node: "http://127.0.0.1:18142".to_string(),
                network: "esmeralda".to_string(),
                wallet_address: "w".to_string(),
                devices: vec![0, 1],
            },
            Event::MinerStopped {
                blocks_found: 18,
                uptime_secs: 9420,
            },
        ];
        for e in &events {
            let body = e.body("miner-x");
            assert!(
                !body.trim().is_empty(),
                "{} produced an empty body",
                e.subject()
            );
            assert!(body.contains("miner-x"), "{} missing miner id", e.subject());
        }
    }

    #[test]
    fn block_found_subject_distinguishes_acceptance() {
        let accepted = Event::BlockFound {
            height: 1,
            nonce: 2,
            difficulty: 3,
            status: "accepted".to_string(),
        };
        assert_eq!(accepted.subject(), "Block Accepted!");

        let rejected = Event::BlockFound {
            height: 1,
            nonce: 2,
            difficulty: 3,
            status: "rejected: stale tip".to_string(),
        };
        assert_eq!(rejected.subject(), "Block Submitted");
    }

    #[test]
    fn periodic_report_shows_soon_when_window_not_full() {
        // Filled windows render a rate; filling ones render "Soon", never a
        // short-slice estimate or a fake 0.
        let e = Event::PeriodicReport {
            windows: vec![(30, Some(4.26)), (300, None)],
            blocks_found: 0,
            uptime_secs: 5,
        };
        let body = e.body("m");
        assert!(body.contains("Soon"));
        assert!(body.contains("4.26 graphs/s (30s)"));
    }

    #[test]
    fn maps_block_found_onto_unified_solution_kinds() {
        let accepted = nexus::notify::Event::from(&Event::BlockFound {
            height: 940635,
            nonce: 120,
            difficulty: 232,
            status: "accepted".to_string(),
        });
        assert_eq!(accepted.kind, nexus::notify::EventKind::SolutionAccepted);
        assert_eq!(accepted.height, Some(940635));
        assert_eq!(accepted.nonce, Some(120));
        assert_eq!(accepted.difficulty, Some(232));
        assert!(accepted.detail.is_none());

        let rejected = nexus::notify::Event::from(&Event::BlockFound {
            height: 1,
            nonce: 2,
            difficulty: 3,
            status: "rejected: stale tip".to_string(),
        });
        assert_eq!(rejected.kind, nexus::notify::EventKind::SolutionRejected);
        assert_eq!(rejected.detail.as_deref(), Some("stale tip"));
    }

    #[test]
    fn maps_connection_events_and_keeps_units_graphs_per_second() {
        let lost = nexus::notify::Event::from(&Event::NodeConnectionLost {
            error: "timeout".to_string(),
        });
        assert_eq!(lost.kind, nexus::notify::EventKind::WorkSourceLost);
        assert_eq!(lost.detail.as_deref(), Some("timeout"));

        let restored = nexus::notify::Event::from(&Event::NodeConnectionRestored);
        assert_eq!(restored.kind, nexus::notify::EventKind::WorkSourceRestored);

        // Measured rates carry the unit + their own windows.
        let measured = nexus::notify::Event::from(&Event::PeriodicReport {
            windows: vec![(30, Some(4.26)), (300, None)],
            blocks_found: 18,
            uptime_secs: 9420,
        });
        assert_eq!(measured.kind, nexus::notify::EventKind::PeriodicReport);
        // Only the filled window is reported, the filling one stays out.
        assert_eq!(measured.rates.len(), 1);
        assert_eq!(
            measured.rates[0].unit,
            nexus::notify::RateUnit::GraphsPerSecond
        );
        assert_eq!(measured.rates[0].window_secs, Some(30));

        // No window full → NO rate entries (honest "not measured yet").
        let early = nexus::notify::Event::from(&Event::PeriodicReport {
            windows: vec![(30, None)],
            blocks_found: 0,
            uptime_secs: 5,
        });
        assert!(early.rates.is_empty());
    }

    #[test]
    fn dispatcher_send_records_every_event_in_the_unified_ring() {
        let d = Dispatcher::build("id".to_string());
        assert!(!d.is_enabled());

        d.send(Event::MiningStarted {
            base_node: "http://127.0.0.1:18142".to_string(),
            network: "esmeralda".to_string(),
            wallet_address: "w".to_string(),
            devices: vec![0],
        });
        d.send(Event::NodeConnectionLost {
            error: "boom".to_string(),
        });

        // Events are recorded even with zero channels, the ring is the
        // machine surface, not a side effect of message delivery.
        let log = d.event_log();
        assert_eq!(log.len(), 2);
        let tail = log.tail(10);
        assert_eq!(tail[0].kind, nexus::notify::EventKind::MiningStarted);
        assert_eq!(
            tail[0].work_source.as_deref(),
            Some("http://127.0.0.1:18142")
        );
        assert_eq!(tail[1].kind, nexus::notify::EventKind::WorkSourceLost);
    }
}
