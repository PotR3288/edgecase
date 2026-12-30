// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Startup ntrims benchmark
//
// Times the CUDA solver across a set of `ntrims` candidates on every active
// GPU (sequential, one solver at a time, so VRAM never doubles up), picks the
// candidate with the best mean graphs/s, writes it into `[solver].ntrims` and
// records a hardware fingerprint in `[bench].marker`.
//
// The fingerprint covers CPU model + core count and every GPU's name + UUID
// (nvidia-smi -L): change any of those and the marker stops matching, so
// edgecase offers the benchmark again at the next start. `--bench` forces a
// run regardless of the marker. The benchmark itself drives the solver, which
// does the real hardware detection, so this always runs after the hardware
// is known, immediately before the mining loops start.
//
// Config persistence is comment-preserving: existing config.toml files are
// edited in place (only the `ntrims` and `marker` lines are touched); a fresh
// file is serialized from the in-memory config.

use anyhow::{Context, anyhow};
use blake2::Digest;
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::time::Duration;

use crate::config::{Cli, Config};

/// Per-GPU-warmup headroom (base) + per-graph wall headroom for one solver run.
const BENCH_BASE_TIMEOUT_SECS: u64 = 90;
const BENCH_SECS_PER_GRAPH: u64 = 3;

fn point_timeout(graphs: u32) -> Duration {
    Duration::from_secs(BENCH_BASE_TIMEOUT_SECS + u64::from(graphs) * BENCH_SECS_PER_GRAPH)
}

// ── Hardware fingerprint ────────────────────────────────────────────────────

fn cpu_model() -> String {
    // Linux: first "model name" in cpuinfo. Windows/other: fall through to
    // "unknown-cpu" (fingerprinting still has the GPU lines + thread count).
    #[cfg(unix)]
    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in info.lines() {
            if let Some(rest) = line.strip_prefix("model name")
                && let Some(v) = rest.trim_start().strip_prefix(':')
            {
                return v.trim().to_string();
            }
        }
    }
    "unknown-cpu".to_string()
}

/// "GPU 0: NVIDIA GeForce RTX 3060 (UUID: GPU-…)" lines, name + UUID only,
/// with the leading index stripped (indices shift with ordering; UUIDs don't).
fn gpu_lines() -> Vec<String> {
    let out = std::process::Command::new("nvidia-smi").arg("-L").output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .filter_map(|l| l.split_once(": "))
            .map(|(_, rest)| rest.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

/// Stable description of the hardware the benchmark result applies to.
pub fn fingerprint() -> String {
    let gpus = gpu_lines();
    let gpu_part = if gpus.is_empty() {
        "no-gpus-detected".to_string()
    } else {
        gpus.join("; ")
    };
    format!(
        "{} | {} threads | {}",
        cpu_model(),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        gpu_part
    )
}

// ── Solver timing ───────────────────────────────────────────────────────────

/// Run the solver for `graphs` graphs at one ntrims setting; returns graphs/s.
/// `--skip-recovery` isolates the trim→walk pipeline (recovery is orthogonal
/// to the ntrims tradeoff). The solver's own summary line carries the exact
/// rate, same source the mining hashrate uses.
async fn bench_point(solver: &str, device: i32, ntrims: i32, graphs: u32) -> anyhow::Result<f64> {
    let mut cmd = tokio::process::Command::new(solver);
    cmd.arg("--device")
        .arg(device.to_string())
        .arg("--count")
        .arg(graphs.to_string())
        .arg("--ntrims")
        .arg(ntrims.to_string())
        .arg("--stride")
        .arg("1")
        .arg("--skip-recovery")
        .arg("--progress-interval")
        .arg("0")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .stdin(std::process::Stdio::null());
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning solver '{solver}' for benchmarking"))?;

    let mut stdout = String::new();
    let mut stderr = String::new();
    let (so, se) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let (rso, rse, status) = match tokio::time::timeout(point_timeout(graphs), async {
        let (mut so, mut se) = (so, se);
        use tokio::io::AsyncReadExt;
        let rso = so.read_to_string(&mut stdout);
        let rse = se.read_to_string(&mut stderr);
        let (rso, rse) = tokio::join!(rso, rse);
        let status = child.wait().await;
        (rso, rse, status)
    })
    .await
    {
        Ok(inner) => inner,
        Err(_) => {
            // Kill AND reap: a bare start_kill leaves a zombie child until
            // the miner exits; waiting with pipes open also drains them.
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(anyhow!(
                "solver timed out after {:?} (device {device}, ntrims {ntrims})",
                point_timeout(graphs)
            ));
        }
    };
    rso.context("reading solver stdout")?;
    rse.context("reading solver stderr")?;
    let status = status.context("waiting for solver")?;

    if !status.success() {
        let tail: String = stderr.lines().rev().take(6).collect::<Vec<_>>().join("\n");
        return Err(anyhow!(
            "solver exited with {status} (device {device}, ntrims {ntrims}): {tail}"
        ));
    }

    // "graphs solved  : N in X.XX s  =>  Y.YYY graphs/s"
    stdout
        .lines()
        .find_map(parse_rate_line)
        .ok_or_else(|| anyhow!("solver produced no rate line (device {device}, ntrims {ntrims})"))
}

/// Extract the graphs/s rate from one solver output line shaped like
/// `graphs solved  : N in X.XX s  =>  Y.YYY graphs/s`. None for other lines.
fn parse_rate_line(line: &str) -> Option<f64> {
    let idx = line.find("=>")?;
    let rate_str = line[idx + 2..].trim().trim_end_matches("graphs/s").trim();
    rate_str.parse::<f64>().ok()
}

// ── Bench record (audit trail) ──────────────────────────────────────────────

/// One JSON line per completed/attempted bench run, appended to
/// `bench-history.jsonl` next to config.toml. Append-only: re-benches add a
/// line, never overwrite, so a bench-vs-sweep disagreement (e.g. why a bench
/// picked ntrims 40 when a manual sweep favored 50) can be audited after the
/// fact instead of vanishing with the process.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchRecord {
    /// Seconds since the Unix epoch (no chrono dep; integers sort fine).
    pub ts_unix: u64,
    /// Crate version (String so the record deserializes from any buffer).
    pub version: String,
    /// Hardware fingerprint written to `[bench].marker` alongside the winner.
    pub marker: String,
    /// Resolved solver binary path (the same string the spawn uses).
    pub solver: String,
    /// Blake2b-256 of the solver binary, hex, pins which binary produced the
    /// numbers so comparisons across time are honest. None if hashing failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solver_blake2b256: Option<String>,
    pub graphs_per_point: u32,
    /// nvidia-smi utilization snapshot taken before the first point: a busy
    /// other GPU at bench start flags a contended bench whose numbers cannot
    /// be compared to a quiesced sweep. Best-effort; empty if unavailable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_load_at_start: Vec<GpuLoad>,
    /// One entry per (candidate, device) attempted, in run order, including
    /// failures, so a bench that timed out half its candidates never looks
    /// like a clean sweep afterward.
    pub results: Vec<CandidateResult>,
    /// The candidate written to config (argmax of per-device means; only
    /// candidates with a point for every device are eligible). None when
    /// every point failed, no config write happens in that case.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner: Option<BenchWinner>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuLoad {
    pub uuid: String,
    /// Percent; None when nvidia-smi reported N/A.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub util: Option<u32>,
    /// MiB; None when nvidia-smi reported N/A.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_mib: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateResult {
    pub device: i32,
    pub ntrims: i32,
    /// None on a failed/timeout point (`error` carries why).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_graphs_per_s: Option<f64>,
    pub points: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchWinner {
    pub ntrims: i32,
    pub mean_graphs_per_s: f64,
    /// Winning ntrims per device index (argmax within each device).
    pub per_device: Vec<DeviceWinner>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceWinner {
    pub device: i32,
    pub ntrims: i32,
    pub mean_graphs_per_s: f64,
}

/// `<dir-of-config>/bench-history.jsonl`. A bare relative filename resolves
/// into the current directory, matching how the miner opens the config.
pub fn bench_history_path(config_path: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(config_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    dir.join("bench-history.jsonl")
}

/// Append one record as a JSON line. Never truncates; syncs before returning
/// (a bench record that survives a power cut is the point of the file).
/// Fails only if the file cannot be written, the caller decides whether a
/// telemetry failure should abort the bench (it must not).
pub fn record_bench(config_path: &str, record: &BenchRecord) -> anyhow::Result<()> {
    let path = bench_history_path(config_path);
    let mut line = serde_json::to_string(record).context("serializing bench record")?;
    line.push('\n');
    let mut f = open_append(&path).with_context(|| format!("opening {}", path.display()))?;
    f.write_all(line.as_bytes())
        .and_then(|()| f.sync_all())
        .with_context(|| format!("appending to {}", path.display()))
}

/// Append-mode open, mode 0600 on unix (the record sits next to config.toml,
/// which carries secrets). Platform split is std-only, per platform.rs policy.
#[cfg(unix)]
fn open_append(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn open_append(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

/// Blake2b-256 (hex) of the solver binary, avoids pulling a second hash
/// crate for one field.
fn solver_fingerprint(path: &str) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    type B2b256 = blake2::Blake2b<generic_array::typenum::U32>;
    let mut h = B2b256::new();
    h.update(&bytes);
    Some(hex::encode(h.finalize()))
}

/// Best-effort nvidia-smi utilization snapshot. Any parse failure yields
/// fewer entries, never an error.
fn gpu_load_snapshot() -> Vec<GpuLoad> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(o) = out else {
        return Vec::new();
    };
    if !o.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|line| {
            let mut parts = line.split(',');
            let uuid = parts.next()?.trim().to_string();
            if uuid.is_empty() {
                return None;
            }
            let util = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
            let mem_mib = parts.next().and_then(|s| s.trim().parse::<u64>().ok());
            Some(GpuLoad {
                uuid,
                util,
                mem_mib,
            })
        })
        .collect()
}

/// Truncate an error string for the record without byte-slicing (a UTF-8
/// boundary could split mid-char and panic).
fn clip_err(e: &anyhow::Error) -> String {
    let s = format!("{e:#}");
    s.chars().take(300).collect()
}

// ── Comment-preserving config edit ──────────────────────────────────────────

/// Replace (or insert) a `key = value` line inside `[section]`, keeping any
/// trailing comment on an existing line. Returns the new file text.
fn set_toml_key(text: &str, section: &str, key: &str, new_line: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut in_section = false;
    let mut inserted = false;
    let lines = text.lines().peekable();

    for line in lines {
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') {
            if in_section && !inserted {
                // Section ended without the key, insert just before the next header.
                out.push(new_line.to_string());
                inserted = true;
            }
            in_section = trimmed.starts_with(&format!("[{section}]"));
        } else if in_section && !inserted {
            let bare = trimmed.split('#').next().unwrap_or("").trim();
            if bare.starts_with(key) && bare[key.len()..].trim_start().starts_with('=') {
                // Preserve any trailing comment from the line being replaced.
                let comment = match line.find(" #") {
                    Some(i) => format!(" {}", &line[i..]),
                    None => String::new(),
                };
                out.push(format!("{new_line}{comment}"));
                inserted = true;
                continue;
            }
        }
        out.push(line.to_string());
    }
    if in_section && !inserted {
        out.push(new_line.to_string());
        inserted = true;
    }
    if !inserted {
        out.push(String::new());
        out.push(format!("[{section}]"));
        out.push(new_line.to_string());
    }
    let mut s = out.join("\n");
    if !text.ends_with('\n') && s.ends_with('\n') {
        s.pop();
    }
    s.push('\n');
    s
}

/// Persist ntrims + bench marker to the config file. Existing files keep all
/// comments/structure (two surgical line edits); a missing file is written
/// fresh from the in-memory config.
pub fn persist_bench_result(config_path: &str, cfg: &Config, marker: &str) -> anyhow::Result<()> {
    let new_text = match std::fs::read_to_string(config_path) {
        Ok(text) => {
            let ntrims_line = format!("ntrims = {}", cfg.solver.ntrims);
            let marker_line = format!("marker = \"{marker}\"");
            let t = set_toml_key(&text, "solver", "ntrims", &ntrims_line);
            set_toml_key(&t, "bench", "marker", &marker_line)
        }
        Err(_) => {
            // Fresh file: nothing to preserve. The full config serializes fine
            // (every section derives Serialize).
            let mut s = toml::to_string_pretty(cfg).context("serializing config")?;
            s.push_str(&format!("\n[bench]\n# Written by the startup benchmark; delete the marker line to re-run it.\nmarker = \"{marker}\"\n"));
            s
        }
    };
    // Write via temp + rename so a crash can't leave a half-written config.
    let tmp = format!("{config_path}.bench-tmp");
    std::fs::write(&tmp, new_text).with_context(|| format!("writing {tmp}"))?;
    // Preserve the original file's permissions (a fresh temp defaults to umask).
    if let Ok(meta) = std::fs::metadata(config_path) {
        let _ = std::fs::set_permissions(&tmp, meta.permissions());
    }
    std::fs::rename(&tmp, config_path).with_context(|| format!("replacing {config_path}"))?;
    Ok(())
}

// ── Orchestration ───────────────────────────────────────────────────────────

/// Decide (and possibly run) the startup benchmark. Called after config load,
/// CLI overrides and validation, before the mining loops start. Mutates
/// `cfg.solver.ntrims` with the winner and persists it + the marker.
pub async fn maybe_run(
    cli: &Cli,
    cfg: &mut Config,
    config_path: &str,
    file_loaded: bool,
) -> anyhow::Result<()> {
    let fp = fingerprint();

    if cli.bench {
        eprintln!("--bench: running ntrims benchmark (marker override)");
    } else {
        // A pinned --ntrims is an explicit human choice; never second-guess it.
        if cli.ntrims.is_some() {
            return Ok(());
        }
        if cfg.bench.marker == fp {
            return Ok(());
        }
        if cfg.bench.marker.is_empty() {
            eprintln!(
                "No benchmark marker in config; ntrims is the default ({}).",
                cfg.solver.ntrims
            );
        } else {
            eprintln!(
                "Benchmark marker does not match this hardware (CPU/GPU changed since it was recorded)."
            );
        }
        if !file_loaded {
            eprintln!(
                "No config file to record results into; skipping benchmark. Run `edgecase --bench` after creating one."
            );
            return Ok(());
        }
        if !crate::platform::stdin_is_tty() {
            eprintln!(
                "Not a terminal; skipping the benchmark offer. Run `edgecase --bench` to tune ntrims."
            );
            return Ok(());
        }
        eprint!(
            "Benchmark ntrims now ({} candidates × ~{} graphs/GPU, a few minutes)? [y/N] ",
            cfg.bench.ntrims_candidates.len(),
            cfg.bench.graphs_per_point
        );
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        if std::io::stdin().read_line(&mut answer).unwrap_or(0) == 0
            || !answer.trim().eq_ignore_ascii_case("y")
        {
            eprintln!("Skipped. Run `edgecase --bench` any time to tune ntrims.");
            return Ok(());
        }
    }

    run_benchmark(cfg, config_path, &fp).await
}

async fn run_benchmark(cfg: &mut Config, config_path: &str, fp: &str) -> anyhow::Result<()> {
    let devices = cfg.solver.active_devices();
    let candidates = cfg.bench.ntrims_candidates.clone();
    let graphs = cfg.bench.graphs_per_point.max(4);
    let solver = cfg.solver.path.clone();

    eprintln!(
        "Benchmarking ntrims {:?} on device(s) {:?} ({} graphs/point, solver '{}')",
        candidates, devices, graphs, solver
    );
    eprintln!("Hardware: {fp}");

    // Snapshot BEFORE the first point: utilization >0 on any GPU at bench
    // start means the numbers are contended and can't be compared to a
    // quiesced sweep, the record carries the evidence either way.
    let gpu_load_at_start = gpu_load_snapshot();
    if let Some(busy) = gpu_load_at_start
        .iter()
        .find(|g| g.util.is_some_and(|u| u > 5))
    {
        eprintln!(
            "  NOTE: GPU {} busy ({}%) at bench start; results may be contended.",
            busy.uuid,
            busy.util.unwrap_or(0)
        );
    }

    // devices_rates[k][device position], a candidate only ranks if it
    // produced a rate for every device (mixed-failure means would be biased).
    // A failed point records the error and moves on instead of aborting the
    // whole bench: partial data is exactly what the record exists to keep.
    let mut rates: Vec<Vec<Result<f64, String>>> = candidates
        .iter()
        .map(|_| devices.iter().map(|_| Err(String::new())).collect())
        .collect();
    for (d, &dev) in devices.iter().enumerate() {
        for (k, &ntrims) in candidates.iter().enumerate() {
            eprintln!("  device {dev}: ntrims = {ntrims:3} … ");
            match bench_point(&solver, dev, ntrims, graphs).await {
                Ok(rate) => {
                    eprintln!("    {rate:.3} graphs/s");
                    rates[k][d] = Ok(rate);
                }
                Err(e) => {
                    eprintln!("    FAILED: {e:#}");
                    rates[k][d] = Err(clip_err(&e));
                }
            }
        }
    }

    let results: Vec<CandidateResult> = {
        let rates_ref = &rates;
        candidates
            .iter()
            .enumerate()
            .flat_map(|(k, &ntrims)| {
                devices.iter().enumerate().map(move |(d, &dev)| {
                    let rate = &rates_ref[k][d];
                    CandidateResult {
                        device: dev,
                        ntrims,
                        mean_graphs_per_s: rate.as_ref().ok().copied(),
                        points: u32::from(rate.is_ok()),
                        error: rate.clone().err(),
                    }
                })
            })
            .collect()
    };

    // Per-device means (over successful points) and the overall winner:
    // mean across devices, argmax, ties → lower ntrims (candidates ascend,
    // strict `>` keeps the first, less GPU work for the same rate).
    let mut winner: Option<BenchWinner> = None;
    let mut best_mean = f64::NEG_INFINITY;
    for (k, per_dev) in rates.iter().enumerate() {
        if per_dev.iter().any(|r| r.is_err()) {
            eprintln!(
                "ntrims = {:3}  INCOMPLETE (failed point(s)); not eligible",
                candidates[k]
            );
            continue;
        }
        let mean = per_dev.iter().map(|r| r.as_ref().unwrap()).sum::<f64>() / per_dev.len() as f64;
        eprintln!(
            "ntrims = {:3}  mean {:.3} graphs/s  ({})",
            candidates[k],
            mean,
            per_dev
                .iter()
                .map(|r| format!("{:.3}", r.as_ref().unwrap()))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if mean > best_mean {
            best_mean = mean;
            let per_device = devices
                .iter()
                .zip(per_dev.iter())
                .map(|(&dev, r)| DeviceWinner {
                    device: dev,
                    ntrims: candidates[k],
                    mean_graphs_per_s: *r.as_ref().unwrap(),
                })
                .collect();
            winner = Some(BenchWinner {
                ntrims: candidates[k],
                mean_graphs_per_s: mean,
                per_device,
            });
        }
    }

    // Persist the record BEFORE the config write: even a config-write failure
    // (or an all-points-failed run) leaves an auditable line behind.
    let record = BenchRecord {
        ts_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        version: env!("CARGO_PKG_VERSION").to_string(),
        marker: fp.to_string(),
        solver: solver.clone(),
        solver_blake2b256: solver_fingerprint(&solver),
        graphs_per_point: graphs,
        gpu_load_at_start,
        results,
        winner: winner.clone(),
    };
    if let Err(e) = record_bench(config_path, &record) {
        eprintln!("  NOTE: could not write bench history: {e:#}");
    } else {
        eprintln!(
            "Bench record appended to {}",
            bench_history_path(config_path).display()
        );
    }

    let Some(w) = winner else {
        return Err(anyhow!(
            "all benchmark points failed; no winner to write (record kept)"
        ));
    };
    let best = w.ntrims;
    let best_mean = w.mean_graphs_per_s;
    eprintln!("Winner: ntrims = {best} ({best_mean:.3} graphs/s mean); writing config + marker");

    cfg.solver.ntrims = best;
    cfg.bench.marker = fp.to_string();
    persist_bench_result(config_path, cfg, fp)?;
    eprintln!("Config updated: solver.ntrims = {best}, bench.marker recorded.");
    Ok(())
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::set_toml_key;
    use super::{
        BenchRecord, BenchWinner, CandidateResult, DeviceWinner, GpuLoad,
        bench_history_path as history_of, record_bench,
    };

    fn sample_record(winner: bool) -> BenchRecord {
        BenchRecord {
            ts_unix: 1_769_000_000,
            version: env!("CARGO_PKG_VERSION").to_string(),
            marker: "cpu | 8 threads | GPU-abc".to_string(),
            solver: "/opt/edgecase/bin/c29_solver".to_string(),
            solver_blake2b256: Some("deadbeef".to_string()),
            graphs_per_point: 512,
            gpu_load_at_start: vec![GpuLoad {
                uuid: "GPU-abc".to_string(),
                util: Some(0),
                mem_mib: Some(15),
            }],
            results: vec![
                CandidateResult {
                    device: 0,
                    ntrims: 40,
                    mean_graphs_per_s: Some(4.118),
                    points: 1,
                    error: None,
                },
                CandidateResult {
                    device: 0,
                    ntrims: 30,
                    mean_graphs_per_s: None,
                    points: 0,
                    error: Some("solver timed out after 90s".to_string()),
                },
            ],
            winner: winner.then(|| BenchWinner {
                ntrims: 40,
                mean_graphs_per_s: 4.118,
                per_device: vec![DeviceWinner {
                    device: 0,
                    ntrims: 40,
                    mean_graphs_per_s: 4.118,
                }],
            }),
        }
    }

    fn unique_dir(tag: &str) -> String {
        let dir =
            std::env::temp_dir().join(format!("edgecase_benchhist_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("config.toml").to_string_lossy().into_owned()
    }

    #[test]
    fn record_appends_json_lines() {
        let cfg = unique_dir("append");
        record_bench(&cfg, &sample_record(true)).unwrap();
        record_bench(&cfg, &sample_record(false)).unwrap();
        let text = std::fs::read_to_string(history_of(&cfg)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        let rec: BenchRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(rec.winner.as_ref().unwrap().ntrims, 40);
        assert!(rec.results[1].error.is_some());
        let rec2: BenchRecord = serde_json::from_str(lines[1]).unwrap();
        assert!(rec2.winner.is_none());
        assert_eq!(rec2.solver_blake2b256.as_deref(), Some("deadbeef"));
        let _ = std::fs::remove_dir_all(std::path::Path::new(&cfg).parent().unwrap());
    }

    #[test]
    fn record_roundtrips_without_optional_fields() {
        // A GPU-less box (no nvidia-smi) must still produce a valid record:
        // empty load vec and None hash are skipped in JSON, parsed back fine.
        let mut rec = sample_record(true);
        rec.gpu_load_at_start.clear();
        rec.solver_blake2b256 = None;
        rec.winner.as_mut().unwrap().per_device.clear();
        let json = serde_json::to_string(&rec).unwrap();
        assert!(!json.contains("gpu_load_at_start"), "{json}");
        assert!(!json.contains("solver_blake2b256"), "{json}");
        let back: BenchRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(back, rec);
    }

    #[test]
    fn replaces_existing_key_keeping_comment() {
        let text = "[solver]\npath = \"x\"\nntrims = 50   # trim rounds; calibrate per GPU\n";
        let out = set_toml_key(text, "solver", "ntrims", "ntrims = 65");
        assert!(
            out.contains("ntrims = 65  # trim rounds; calibrate per GPU\n"),
            "{out}"
        );
        assert!(out.contains("path = \"x\""));
        assert!(!out.contains("ntrims = 50"));
    }

    #[test]
    fn inserts_into_existing_section() {
        let text = "[solver]\npath = \"x\"\n\n[mining]\nwallet = \"w\"\n";
        let out = set_toml_key(text, "solver", "ntrims", "ntrims = 65");
        let solver_part = out.split("[mining]").next().unwrap();
        assert!(solver_part.contains("ntrims = 65"), "{out}");
        assert!(out.contains("[mining]"));
    }

    #[test]
    fn appends_missing_section() {
        let text = "[solver]\nntrims = 50\n";
        let out = set_toml_key(text, "bench", "marker", "marker = \"abc\"");
        assert!(out.contains("[bench]"), "{out}");
        assert!(out.contains("marker = \"abc\""));
        assert!(out.contains("ntrims = 50"));
    }
}
