// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//! Notification channel implementations.
//!
//! Each module here is one carrier. New channels (Telegram, Discord, SMS, …)
//! follow the same pattern: implement the shared `Channel` trait (re-exported
//! from nexus, the transport layer is common to both miners), render
//! the event into an `EmailEvent` via `email_event`, and dispatch without
//! blocking the caller. The spawn / failure-logging plumbing lives in
//! `nexus::notify`.
//!
//! Email is not a miner channel: email delivery
//! lives in CentCom, and miners
//! only report unified events. No local channel module today.
