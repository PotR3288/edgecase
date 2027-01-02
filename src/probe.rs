// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause

//! C29 capability probe, `edgecase --probe-c29`.
//!
//! `--list-devices` reads the driver's opinion of a card. This runs the actual
//! solver for one graph on the card and reports what happened, because the two
//! questions differ in both directions:
//!
//! - The solver degrades instead of refusing when free VRAM is below the
//!   static layout's need: it selects the chunked k=4 layout (~4.6 GiB) and
//!   keeps mining. A caller applying a flat "6 GiB required" rule refuses
//!   cards that would mine fine at reduced rate.
//! - Conversely a card can report plenty of VRAM and still fail to initialise
//!   (driver mismatch, an unsupported arch in the fatbin, another process
//!   holding the memory). A memory number never answers that.
//!
//! So the payload carries the *verdict* (init + one solved graph), the layout
//! the solver chose, the allocation it actually made, and the solver's own
//! refusal line verbatim when it gave up. A supervisor should trust this over
//! any constant it shipped with.
//!
//! Cost is one graph per device (a few seconds); the probe never touches the
//! network, the wallet or the pool.

use serde::Serialize;

/// Schema tag for the emitted object. Bump only on a breaking change.
pub const SCHEMA: &str = "edgecase.c29probe/1";

/// A solver that has not answered after this long is treated as failed. One
/// graph is seconds of work; this only fires on a hung driver or a card that
/// is thrashing, both of which a caller needs to know about.
pub const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// Which memory layout the solver chose for this device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Layout {
    /// The full single-pass layout (~5.3 GiB): full speed.
    Static,
    /// The chunked multi-pass layout, selected automatically because free VRAM
    /// was below the static need. Mines at a measured speed penalty.
    Chunked,
    /// The solver never reported a layout (failed before allocating).
    Unknown,
}

/// One device's probe result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeviceProbe {
    pub device_id: u32,
    /// Init succeeded and one graph went through the pipeline.
    pub ok: bool,
    pub layout: Layout,
    /// Bytes the solver actually allocated, when it said so.
    pub alloc_bytes: Option<u64>,
    /// The same number in MiB, the unit supervisors and UIs work in.
    pub memory_required_mb: Option<u64>,
    /// Free / total VRAM the solver saw when it started (driver view).
    pub free_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    /// Graphs/s from the solver's own summary line, when it got that far.
    pub graphs_per_sec: Option<f64>,
    /// Why it failed, in the solver's words when it had any.
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

/// The whole `--probe-c29` payload.
#[derive(Debug, Serialize)]
pub struct ProbeReport {
    pub schema: &'static str,
    pub miner: &'static str,
    pub solver: String,
    /// `-1` == the solver's own per-arch auto-selection was used.
    pub ntrims: i32,
    pub count: usize,
    /// True when every probed device initialised and solved a graph.
    pub all_ok: bool,
    pub devices: Vec<DeviceProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Classify one finished solver run. Pure so the parsing is testable without a
/// GPU: the solver's output is the contract, not the hardware.
pub fn classify(
    device_id: u32,
    exit_ok: bool,
    stdout: &str,
    stderr: &str,
    elapsed_ms: u64,
) -> DeviceProbe {
    let init = parse_vprobe_init(stderr);
    let layout = detect_layout(stderr);
    let refusal = stderr
        .lines()
        .find(|l| l.contains("refusing cleanly") || l.contains("failed to init"))
        .map(|l| l.trim().trim_start_matches("[chunkalloc] ").to_string());

    let graphs_per_sec = parse_rate_line(stdout);

    let ok = exit_ok && refusal.is_none() && graphs_per_sec.is_some();
    let error = if ok {
        None
    } else if let Some(r) = refusal {
        Some(r)
    } else if !exit_ok {
        Some(
            stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .map(|l| l.trim().to_string())
                .unwrap_or_else(|| "solver exited non-zero with no output".to_string()),
        )
    } else {
        Some("solver exited cleanly but printed no graphs/s summary line".to_string())
    };

    let alloc_bytes = init.as_ref().and_then(|i| i.alloc);
    DeviceProbe {
        device_id,
        ok,
        layout,
        alloc_bytes,
        memory_required_mb: alloc_bytes.map(|b| b / (1024 * 1024)),
        free_bytes: init.as_ref().and_then(|i| i.free_after.or(i.free_before)),
        total_bytes: init.as_ref().and_then(|i| i.total),
        graphs_per_sec,
        error,
        elapsed_ms,
    }
}

#[derive(Debug, Default, PartialEq)]
struct VprobeInit {
    free_before: Option<u64>,
    free_after: Option<u64>,
    total: Option<u64>,
    alloc: Option<u64>,
}

/// The solver emits `{"type":"vprobe-init",...}` on stderr before and after
/// allocation. Two lines normally; the post-alloc one carries `alloc`.
fn parse_vprobe_init(stderr: &str) -> Option<VprobeInit> {
    let mut out = VprobeInit::default();
    let mut seen = false;
    for line in stderr.lines() {
        let line = line.trim();
        if !line.starts_with('{') || !line.contains("\"vprobe-init\"") {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        seen = true;
        if let Some(n) = v.get("free_before").and_then(|x| x.as_u64()) {
            out.free_before = Some(n);
        }
        if let Some(n) = v.get("free_after").and_then(|x| x.as_u64()) {
            out.free_after = Some(n);
        }
        if let Some(n) = v.get("total").and_then(|x| x.as_u64()) {
            out.total = Some(n);
        }
        if let Some(n) = v.get("alloc").and_then(|x| x.as_u64()) {
            out.alloc = Some(n);
        }
    }
    seen.then_some(out)
}

/// `[chunkalloc] k=4 chunked layout: …` / `auto-selected k=4 (chunked)` vs the
/// static path, which prints nothing there. Distinguishing "chose static" from
/// "never got that far" matters, hence [`Layout::Unknown`].
fn detect_layout(stderr: &str) -> Layout {
    for line in stderr.lines() {
        if line.contains("[chunkalloc]")
            && (line.contains("auto-selected k=") || line.contains("chunked layout:"))
        {
            return Layout::Chunked;
        }
        if line.contains("[chunkalloc]") && line.contains("refusing cleanly") {
            return Layout::Unknown;
        }
    }
    if parse_vprobe_init(stderr).is_some() {
        // It allocated and got past the layout decision without chunking.
        Layout::Static
    } else {
        Layout::Unknown
    }
}

/// `graphs solved  : N in X.XX s  =>  Y.YYY graphs/s`
fn parse_rate_line(stdout: &str) -> Option<f64> {
    stdout.lines().find_map(|line| {
        let idx = line.find("=>")?;
        line[idx + 2..]
            .trim()
            .trim_end_matches("graphs/s")
            .trim()
            .parse::<f64>()
            .ok()
    })
}

/// Spawns the prepared command, waits with a real deadline, and returns
/// `(exit_ok, stdout, stderr, elapsed_ms, timed_out)`.
///
/// Streams go to temporary files rather than pipes: a solver that prints more
/// than a pipe buffer while the wait is polling `try_wait` would deadlock, and this
/// runs on a user's desktop where hanging is worse than a slow answer.
fn run_solver(
    cmd: &mut std::process::Command,
    started: std::time::Instant,
) -> Result<(bool, String, String, u64, bool), String> {
    let dir = std::env::temp_dir().join(format!(
        "edgecase-probe-{}-{}",
        std::process::id(),
        started.elapsed().as_nanos()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("creating probe temp dir: {e}"))?;
    let out_path = dir.join("stdout.txt");
    let err_path = dir.join("stderr.txt");
    let out_file = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
    let err_file = std::fs::File::create(&err_path).map_err(|e| e.to_string())?;
    cmd.stdout(std::process::Stdio::from(out_file))
        .stderr(std::process::Stdio::from(err_file));

    let spawned = cmd.spawn().map_err(|e| e.to_string());
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir);
            return Err(e);
        }
    };

    let mut timed_out = false;
    let exit_ok;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_ok = status.success();
                break;
            }
            Ok(None) => {
                if started.elapsed() >= PROBE_TIMEOUT {
                    // Kill AND reap: a zombie solvers keeps the GPU context
                    // alive and the next device probe inherits the mess.
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    exit_ok = false;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(format!("polling solver: {e}"));
            }
        }
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let stdout = std::fs::read_to_string(&out_path).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    Ok((exit_ok, stdout, stderr, elapsed_ms, timed_out))
}

/// Run the solver once per device and build the report. Each device is probed
/// sequentially: two solvers on one card would fight over the same VRAM and
/// both look unsupported.
pub fn run(solver: &str, devices: &[i32], ntrims: i32) -> ProbeReport {
    let mut probes = Vec::with_capacity(devices.len());
    let mut fatal: Option<String> = None;

    for &device in devices {
        let started = std::time::Instant::now();
        let mut cmd = std::process::Command::new(solver);
        cmd.arg("--device")
            .arg(device.to_string())
            .arg("--count")
            .arg("1")
            .arg("--stride")
            .arg("1")
            .arg("--skip-recovery")
            .arg("--progress-interval")
            .arg("0");
        if ntrims >= 0 {
            cmd.arg("--ntrims").arg(ntrims.to_string());
        }
        cmd.stdin(std::process::Stdio::null());

        match run_solver(&mut cmd, started) {
            Ok((exit_ok, stdout, stderr, elapsed_ms, timed_out)) => {
                let mut probe = classify(device as u32, exit_ok, &stdout, &stderr, elapsed_ms);
                if timed_out {
                    probe.ok = false;
                    probe.error = Some(format!(
                        "solver did not finish within the {} s probe budget",
                        PROBE_TIMEOUT.as_secs()
                    ));
                }
                probes.push(probe);
            }
            Err(e) => {
                // The binary itself could not be started: same for every
                // device, so report it once and stop.
                fatal = Some(format!("could not run solver '{solver}': {e}"));
                break;
            }
        }
    }

    let all_ok = fatal.is_none() && !probes.is_empty() && probes.iter().all(|p| p.ok);
    ProbeReport {
        schema: SCHEMA,
        miner: "edgecase",
        solver: solver.to_string(),
        ntrims,
        count: probes.len(),
        all_ok,
        devices: probes,
        error: fatal,
    }
}

impl ProbeReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|e| {
            format!(
                "{{\"schema\":\"{}\",\"devices\":[],\"count\":0,\"all_ok\":false,\"error\":\"serialize failed: {e}\"}}",
                SCHEMA
            )
        })
    }

    /// Exit code: 0 only when every probed device mined a graph.
    pub fn exit_code(&self) -> i32 {
        if self.all_ok { 0 } else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real shape of the solver's stderr on a card that fits the static layout.
    const STATIC_STDERR: &str = r#"{"type":"vprobe-init","free_before":11811160064,"total":12884901888}
{"type":"vprobe-init","free_after":6100000000,"total":12884901888,"alloc":5700000000,"A":4000000000,"B":1700000000,"quarter":0}
"#;
    const RATE_STDOUT: &str = "graphs solved  : 1 in 3.42 s  =>  0.292 graphs/s\n";

    #[test]
    fn a_healthy_static_run_is_supported() {
        let p = classify(0, true, RATE_STDOUT, STATIC_STDERR, 3420);
        assert!(p.ok);
        assert_eq!(p.layout, Layout::Static);
        assert_eq!(p.alloc_bytes, Some(5_700_000_000));
        assert_eq!(p.total_bytes, Some(12_884_901_888));
        assert_eq!(p.free_bytes, Some(6_100_000_000), "post-alloc value wins");
        assert!((p.graphs_per_sec.unwrap() - 0.292).abs() < 1e-9);
        assert_eq!(p.error, None);
    }

    #[test]
    fn the_degraded_chunked_fallback_still_counts_as_supported() {
        // This is the case a flat "needs 6 GiB" rule gets wrong: the solver
        // picked the smaller layout and mined.
        let stderr = format!(
            "{STATIC_STDERR}[chunkalloc] auto-selected k=4 (chunked): free VRAM 5.10 GiB < static need 5.31 GiB; degrading instead of refusing\n"
        );
        let p = classify(1, true, RATE_STDOUT, &stderr, 8100);
        assert!(p.ok, "a degraded run is still a working device");
        assert_eq!(p.layout, Layout::Chunked);
        assert_eq!(p.error, None);
    }

    #[test]
    fn a_clean_refusal_is_reported_verbatim() {
        let stderr = "[chunkalloc] free VRAM 3.80 GiB is below even the chunked k=4 need (4.58 GiB); refusing cleanly (host reports failed init)\n";
        let p = classify(2, false, "", stderr, 900);
        assert!(!p.ok);
        assert_eq!(p.layout, Layout::Unknown);
        let err = p.error.expect("reason");
        assert!(err.contains("3.80 GiB"), "error was: {err}");
        assert!(err.contains("refusing cleanly"), "error was: {err}");
    }

    #[test]
    fn a_driver_failure_without_output_still_yields_a_reason() {
        let p = classify(0, false, "", "", 150);
        assert!(!p.ok);
        assert!(p.error.as_deref().unwrap_or("").contains("non-zero"));
    }

    #[test]
    fn a_clean_exit_without_a_rate_line_is_not_success() {
        // The solver printing nothing and exiting 0 would otherwise look like
        // a pass, and a supervisor would launch a miner that never mines.
        let p = classify(0, true, "", STATIC_STDERR, 2000);
        assert!(!p.ok);
        assert!(
            p.error
                .as_deref()
                .unwrap_or("")
                .contains("no graphs/s summary")
        );
    }

    #[test]
    fn memory_required_is_reported_in_mib_for_the_ui() {
        let p = classify(0, true, RATE_STDOUT, STATIC_STDERR, 1);
        assert_eq!(p.memory_required_mb, Some(5_700_000_000 / (1024 * 1024)));
    }

    #[test]
    fn report_exit_code_follows_the_devices() {
        let mut report = ProbeReport {
            schema: SCHEMA,
            miner: "edgecase",
            solver: "/x/c29".to_string(),
            ntrims: -1,
            count: 1,
            all_ok: true,
            devices: vec![classify(0, true, RATE_STDOUT, STATIC_STDERR, 1)],
            error: None,
        };
        assert_eq!(report.exit_code(), 0);
        report.all_ok = false;
        assert_eq!(report.exit_code(), 1);
    }

    #[test]
    fn report_serializes_the_contract_fields() {
        let report = ProbeReport {
            schema: SCHEMA,
            miner: "edgecase",
            solver: "/x/c29".to_string(),
            ntrims: 25,
            count: 1,
            all_ok: true,
            devices: vec![classify(0, true, RATE_STDOUT, STATIC_STDERR, 42)],
            error: None,
        };
        let v: serde_json::Value = serde_json::from_str(&report.to_json()).expect("JSON");
        assert_eq!(v["schema"], SCHEMA);
        assert_eq!(v["all_ok"], true);
        assert_eq!(v["ntrims"], 25);
        assert_eq!(v["devices"][0]["layout"], "static");
        assert_eq!(v["devices"][0]["ok"], true);
        assert!(v.get("error").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn run_spawns_the_solver_and_reads_its_streams() {
        use std::io::Write as _;
        use std::os::unix::fs::PermissionsExt as _;
        let dir = std::env::temp_dir().join(format!("edgecase-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmpdir");
        let stub = dir.join("fake-solver.sh");
        let mut f = std::fs::File::create(&stub).expect("stub");
        writeln!(
            f,
            "#!/bin/sh\nprintf '%s' '{RATE_STDOUT}'\nprintf '%s' '{STATIC_STDERR}' >&2\nexit 0"
        )
        .expect("write stub");
        drop(f);
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        // ETXTBSY: another test thread can fork between the write above and
        // the exec below, and that child inherits the still-open write fd, so
        // execve answers "Text file busy" (os error 26). The condition clears
        // as soon as that child execs or exits, so retry briefly instead of
        // asserting on a scheduling accident.
        let mut report = run(stub.to_str().unwrap(), &[0], -1);
        for _ in 0..40 {
            if report.count == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
            report = run(stub.to_str().unwrap(), &[0], -1);
        }
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(report.count, 1, "spawn failed: {:?}", report.error);
        assert!(report.all_ok, "stub reports a solve: {:?}", report.devices);
        assert_eq!(report.devices[0].layout, Layout::Static);
        assert!(!report.solver.is_empty());
    }

    #[test]
    fn a_missing_solver_is_one_fatal_error_not_one_per_device() {
        let report = run("/nonexistent/c29_solver", &[0, 1, 2], -1);
        assert_eq!(report.count, 0, "no device was actually probed");
        assert!(!report.all_ok);
        assert!(
            report
                .error
                .as_deref()
                .unwrap_or("")
                .contains("could not run")
        );
    }
}
