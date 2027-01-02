// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Configuration for edgecase.
//
// Precedence (lowest to highest): built-in defaults < config.toml < CLI flags.
// The file is optional, a bare run uses built-in defaults (mainnet, the
// loopback gRPC port). Hot-reload semantics live in `config_watch.rs`.

use clap::Parser;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Parse a Tari network name into the fork's Network enum.
pub fn parse_network(s: &str) -> Result<tari_common::configuration::Network, String> {
    use tari_common::configuration::Network;
    match s.to_lowercase().as_str() {
        "mainnet" | "main_net" => Ok(Network::MainNet),
        "esmeralda" => Ok(Network::Esmeralda),
        "stagenet" | "stage_net" => Ok(Network::StageNet),
        "nextnet" | "next_net" => Ok(Network::NextNet),
        "localnet" | "local_net" => Ok(Network::LocalNet),
        other => Err(format!(
            "unknown network '{other}' (use mainnet|esmeralda|stagenet|nextnet|localnet)"
        )),
    }
}

/// Splits a wallet that already carries its worker (`<wallet>.<worker>` or
/// `<wallet>/<worker>`) into the address and the worker, at the last separator.
///
/// A base58 Tari address contains neither `.` nor `/`, so the split is
/// unambiguous and the caller can hand the pool the string it was given. This
/// exists because pools disagree on the separator — LuckyPool parses the login
/// field with `.`, Kryptex documents `/` — and the caller already knows which
/// one it built the string with.
pub fn split_wallet_worker(wallet: &str) -> (&str, Option<&str>) {
    match wallet.rfind(['.', '/']) {
        // A trailing separator is not a worker; leave the string alone so the
        // address parser reports it rather than silently dropping the suffix.
        Some(index) if index + 1 < wallet.len() => (&wallet[..index], Some(&wallet[index + 1..])),
        _ => (wallet, None),
    }
}

/// Main configuration structure. Every section is optional in the file and
/// defaults to built-in values, so an empty config.toml is valid.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[derive(Default)]
pub struct Config {
    #[serde(default)]
    pub node: NodeConfig,
    #[serde(default)]
    pub solver: SolverConfig,
    #[serde(default)]
    pub mining: MiningConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    /// xmrig-style HTTP status API (see `api.rs`). Off by default; binds
    /// loopback only regardless of host.
    #[serde(default)]
    pub api: ApiConfig,
    /// Ordered work-source failover chain, node (gRPC solo) and stratum
    /// entries in one xmrig-style `[[pool]]` list. Empty (the default) =
    /// bare solo run against `node`.base_node. Live: chain edits apply via
    /// the shared PoolManager at the next selection, no restart.
    #[serde(default)]
    pub pool: Vec<PoolEntry>,
    /// Startup ntrims benchmark settings + the hardware marker (see bench.rs).
    #[serde(default)]
    pub bench: BenchConfig,
    /// CentCom connection (optional, off unless this section is
    /// present). When set, the miner fetches its managed config from the
    /// central service at startup and re-polls for changes; see
    /// `src/centcom.rs` for the merge semantics.
    #[serde(default)]
    pub centcom: Option<CentComConfig>,
    /// Donation share: `percent` of mining units (solo templates or pool
    /// login sessions) is donated; the default is 1%. Set 0 to opt out.
    /// Where the donation goes is not configurable: two hard-coded
    /// addresses in nexus, split 50/50, half to the xtminer/edgecase
    /// developers, half to the Tari development community.
    #[serde(default)]
    pub donations: DonationsConfig,
}

/// `[centcom]`, connection to a centcom instance.
/// The miner presents its per-miner token (issued by the CentCom GUI)
/// and receives only ITS OWN managed config document; unmanaged fields keep
/// their local file values. If the service is unreachable at startup, the
/// last successfully fetched document (cached next to this file) is used;
/// with no cache either, the miner runs on its local config alone.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CentComConfig {
    /// Service address, e.g. "http://192.168.1.10:8090". Plain HTTP on a
    /// trusted LAN, the client has no TLS support by design.
    pub address: String,
    /// The profile id this miner owns in the CentCom (must match the
    /// registered miner; the service rejects any other pairing).
    pub miner_id: String,
    /// Per-miner bearer token shown once when the profile is created/rotated
    /// in the CentCom GUI.
    pub token: String,
    /// Seconds between config re-polls (floor 10). Default `300`.
    #[serde(default = "default_cc_poll_secs")]
    pub poll_secs: u64,
    /// Seconds between fleet-status heartbeats (floor 10). Default `30`.
    #[serde(default = "default_cc_heartbeat_secs")]
    pub heartbeat_secs: u64,
}

fn default_cc_poll_secs() -> u64 {
    300
}

fn default_cc_heartbeat_secs() -> u64 {
    30
}

/// The operator's only donation knob: how much, as a human-readable
/// percentage. Recipients are hard-coded in nexus (see nexus::donation)
/// and cannot be changed by config, so a downstream fork cannot silently
/// redirect the funds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DonationsConfig {
    /// Percentage of mining units (templates or sessions) donated, in [0, 100].
    /// Default 1 (1%). 0 disables donations (the opt-out); values outside
    /// [0, 100] are treated as 0, the miner never donates on a nonsense
    /// percentage.
    #[serde(default = "default_donation_percent")]
    pub percent: f64,
}

fn default_donation_percent() -> f64 {
    1.0
}

impl Default for DonationsConfig {
    fn default() -> Self {
        Self {
            percent: default_donation_percent(),
        }
    }
}

/// Base-node connection. Both keys require a restart to take effect (the gRPC
/// channel and the consensus manager are built once at startup).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeConfig {
    /// Base node gRPC address, e.g. http://127.0.0.1:18142.
    #[serde(default = "default_base_node")]
    pub base_node: String,
    /// Network (mainnet|esmeralda|stagenet|nextnet|localnet). Must match the
    /// node and the wallet address. Default mainnet: pools pay mainnet.
    #[serde(default = "default_network")]
    pub network: String,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            base_node: default_base_node(),
            network: default_network(),
        }
    }
}

fn default_base_node() -> String {
    // Base node gRPC port (the node serves gRPC on 18142; 18086 is the
    // xmrig_proxy HTTP port, not gRPC).
    "http://127.0.0.1:18142".to_string()
}

fn default_network() -> String {
    "mainnet".to_string()
}

/// CUDA solver settings. `ntrims` is re-read at every solver spawn, so it can
/// be tuned live (calibrate per GPU). `path` and `device` require a restart,
/// they bind hardware.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    /// Path to the CUDA solver binary (c29_solver_sm_XX from build.sh).
    #[serde(default = "default_solver_path")]
    pub path: String,
    /// CUDA device index, the fallback when `devices` is empty.
    #[serde(default)]
    pub device: i32,
    /// CUDA device indices mined in parallel (one solver process per GPU,
    /// disjoint nonce shards; first cycle found wins). When non-empty this
    /// overrides `device`. Restart required, it binds hardware.
    #[serde(default)]
    pub devices: Vec<i32>,
    /// Trim rounds for the solver's main loop (calibrate per GPU).
    #[serde(default = "default_ntrims")]
    pub ntrims: i32,
    /// Multi-pass seed-split count k. None = k=1
    /// (byte-identical, no env set); Some(1..=4) sets C29_MULTIPASS=k at
    /// every solver spawn. Auto-k stays reserved until chunked-partial
    /// allocation lands (the footprint is currently k-invariant, so auto-k
    /// would always pick 1).
    #[serde(
        default,
        rename = "memory-plan",
        skip_serializing_if = "Option::is_none"
    )]
    pub memory_plan: Option<u8>,
    /// Survival telemetry (`C29_SURV_LOG=1`) on the solver. OFF by default:
    /// the per-stage counter reads stall the solver's async pipeline at every
    /// stage boundary (~10%), this is a diagnostic knob,
    /// not a default. When on, the host reports measured survival + overflow
    /// overflow warnings to the log every ~128 graphs. Restart-free: the env
    /// applies at the next solver spawn (each new job).
    #[serde(default)]
    pub surv_telemetry: bool,
    /// One-shot guard for the missing-tuned-build hint (see auto_select_arch):
    /// set when printed so startup's two resolve passes (config load + CLI
    /// overrides) don't double-print. Resets on hot-reload (fresh parse), which
    /// re-warns if the tuned build is still absent, a reminder while actively
    /// editing config is useful, not noise. Never serialized to disk or API.
    #[serde(skip)]
    pub warned_missing_tuned_build: bool,
}

/// The arch a per-arch solver binary is tuned for: an NVIDIA compute
/// capability (`sm_86`) or an AMD gfx target (`gfx1100`). One rig resolves to
/// at most one family here; when nvidia-smi answers, the NVIDIA path wins and
/// the AMD fallback never runs (see [`SolverConfig::auto_select_arch`]).
enum ArchTag {
    Sm(u32),
    Gfx(String),
}

impl ArchTag {
    /// The per-arch binary's file stem (`c29_solver_sm_86`, `c29_solver_gfx1100`)
    /// and matches build.sh / build.bat output naming exactly.
    fn binary_stem(&self) -> String {
        match self {
            ArchTag::Sm(cc) => format!("c29_solver_sm_{cc}"),
            ArchTag::Gfx(target) => format!("c29_solver_{target}"),
        }
    }

    /// Human form for the auto-select log line (`sm_86` / `gfx1100`).
    fn describe(&self) -> String {
        match self {
            ArchTag::Sm(cc) => format!("sm_{cc}"),
            ArchTag::Gfx(target) => target.clone(),
        }
    }

    /// What the tuned binary carries that the fatbin cannot express; `None`
    /// for archs whose flag file is intentionally empty (callers stay quiet).
    fn tuning_hint(&self) -> Option<&'static str> {
        match self {
            ArchTag::Sm(cc) => per_arch_tuning_hint(*cc),
            // gfx1100: wave32 geometry + context defaults a multi-gencode CUDA
            // fatbin cannot express (see solver/build_flags/gfx1100.flags).
            ArchTag::Gfx(_) => Some(
                "per-arch behavior defaults (wave32 geometry, C29_CONTEXTS_DEFAULT) that the \
                 multi-gencode fatbin cannot express",
            ),
        }
    }

    /// How to build it (`./build.sh sm_86` / `./build.sh hip gfx1100`).
    fn build_cmd(&self) -> String {
        let base = if crate::platform::EXE_SUFFIX.is_empty() {
            "./build.sh"
        } else {
            "build.bat"
        };
        match self {
            ArchTag::Sm(cc) => format!("{base} sm_{cc}"),
            ArchTag::Gfx(target) => format!("{base} hip {target}"),
        }
    }
}

impl SolverConfig {
    /// The resolved device list: `devices` when non-empty, else `[device]`.
    /// Never empty (validated at startup).
    pub fn active_devices(&self) -> Vec<i32> {
        if self.devices.is_empty() {
            vec![self.device]
        } else {
            self.devices.clone()
        }
    }

    /// The solver binary this config spawns: `path`, or the per-arch tuned
    /// build that [`auto_select_arch`] may have swapped in.
    pub fn solver_binary_path(&self) -> String {
        self.path.clone()
    }

    /// Prefer a per-arch tuned solver binary over the shipped fatbin. The
    /// per-arch builds (`build.sh sm_XX` / `build.bat sm_XX`, and
    /// `build.sh hip gfxNNN` for AMD, all shipped alongside the fatbin in
    /// release tarballs and by plain `./build.sh`) carry per-arch behavior
    /// defaults (e.g. C29_CONTEXTS_DEFAULT) that a single multi-gencode
    /// compile cannot express. Fires only when (a) `path` is still the shipped
    /// default, (b) every active GPU shares one arch (an NVIDIA compute
    /// capability, or, on a box with no NVIDIA tooling, an AMD gfx target from
    /// rocminfo), and (c) a matching per-arch binary sits next to it. Explicit
    /// non-default paths are never touched; mixed-arch device lists and unknown
    /// archs keep the fatbin (PTX JIT covers future cards). When no tuned build
    /// is present on an arch with non-empty tuning, prints an actionable hint
    /// instead of failing silently.
    pub fn auto_select_arch(&mut self) {
        if self.path != default_solver_path() {
            return; // explicit choice wins
        }
        let tag = match gpu_compute_caps(&self.active_devices()) {
            Some(caps) => {
                if !caps.iter().all(|&c| c == caps[0]) {
                    return; // mixed archs: only the fatbin covers all of them
                }
                ArchTag::Sm(caps[0])
            }
            None => match amd_gfx_targets() {
                Some(targets) if targets.iter().all(|t| t == &targets[0]) => {
                    ArchTag::Gfx(targets.into_iter().next().unwrap())
                }
                _ => return, // no AMD GPU visible (or mixed): nothing to select
            },
        };
        let resolved_default = crate::config::resolve_solver_path(&default_solver_path());
        let dir = match Path::new(&resolved_default).parent() {
            Some(d) => d,
            None => return,
        };
        let candidate = dir.join(format!(
            "{}{}",
            tag.binary_stem(),
            crate::platform::EXE_SUFFIX
        ));
        if !candidate.exists() {
            // No tuned build next to the fatbin, a source-build layout that
            // only ran `./build.sh fatbin`, or a hand-copied tarball. On an
            // arch with non-empty tuning, say exactly what's missing and how
            // to get it (sm_86's flag file is intentionally empty: the fatbin
            // loses nothing there, so no nag). One-shot per config instance,
            // startup resolves twice (load + CLI overrides); hot-reloads re-warn.
            if !self.warned_missing_tuned_build
                && let Some(hint) = tag.tuning_hint()
            {
                self.warned_missing_tuned_build = true;
                eprintln!(
                    "[solver] running the fatbin on a single {} rig, but {} is not present next to it. \
                     Build it with `{}` (or re-run plain `./build.sh`, which builds the full ship set). \
                     What you're missing: {hint}.",
                    tag.describe(),
                    candidate
                        .file_name()
                        .map(|f| f.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    tag.build_cmd(),
                );
            }
            return; // no tuned build shipped: the fatbin is all we have
        }
        eprintln!(
            "[solver] auto-selected per-arch binary {} (tuned for {}; set solver.path to override)",
            candidate.display(),
            tag.describe()
        );
        self.path = candidate.to_string_lossy().into_owned();
    }
}

/// What a per-arch tuned binary carries that the fatbin cannot express, i.e.
/// whether solver/build_flags/`<arch>`.flags is non-empty (see build.sh; the
/// vendored-tree tuning is not part of this tree).
/// None for archs whose flag file is intentionally empty: there the fatbin is
/// lossless, so callers stay quiet instead of nagging about a gain that isn't.
fn per_arch_tuning_hint(cc: u32) -> Option<&'static str> {
    match cc {
        89 => Some(
            "per-arch behavior defaults (C29_CONTEXTS_DEFAULT) that the multi-gencode fatbin cannot express",
        ),
        120 => Some(
            "per-arch behavior defaults (C29_CONTEXTS_DEFAULT) that the multi-gencode fatbin cannot express",
        ),
        _ => None, // sm_86: flag file intentionally empty; future archs: no tuned build yet
    }
}

/// Compute capability (major*10+minor) of each active GPU, via nvidia-smi.
/// None when nvidia-smi is missing or reports nothing parseable, callers keep
/// the fatbin in that case.
fn gpu_compute_caps(devices: &[i32]) -> Option<Vec<u32>> {
    let ids = devices
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader,nounits"])
        .arg(format!("-i {ids}"))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let caps: Vec<u32> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (maj, min) = l.split_once('.')?;
            Some(maj.parse::<u32>().ok()? * 10 + min.parse::<u32>().ok()?)
        })
        .collect::<Option<Vec<_>>>()?;
    if caps.is_empty() { None } else { Some(caps) }
}

/// AMD gfx targets (e.g. `["gfx1100"]`) of the GPU agents visible to
/// rocminfo, in HSA order. None when rocminfo is missing or reports no GPU;
/// callers keep the fatbin in that case (mirrors [`gpu_compute_caps`]).
fn amd_gfx_targets() -> Option<Vec<String>> {
    let out = std::process::Command::new("rocminfo").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let targets: Vec<String> =
        crate::devices::parse_rocminfo(&String::from_utf8_lossy(&out.stdout))
            .into_iter()
            .filter_map(|d| d.compute_capability)
            .collect();
    if targets.is_empty() {
        None
    } else {
        Some(targets)
    }
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            path: default_solver_path(),
            device: 0,
            devices: Vec::new(),
            ntrims: default_ntrims(),
            memory_plan: None,
            surv_telemetry: false,
            warned_missing_tuned_build: false,
        }
    }
}

/// Default solver location: the multi-arch fatbin shipped in release tarballs
/// (and produced by `./build.sh` with no args). Relative to THIS binary's
/// directory, see `resolve_solver_path`.
fn default_solver_path() -> String {
    // Solver binary from build.sh (Linux) / build.bat (Windows), see EXE_SUFFIX.
    format!("bin/c29_solver{}", crate::platform::EXE_SUFFIX)
}

/// Resolve a relative solver path against, in order:
/// - the edgecase executable's own directory (shipped tarball layout:
///   `edgecase` + `bin/c29_solver` side by side);
/// - the current working directory as-is (repo dev layout: run from the repo
///   root, where `./bin/…` is CWD-relative, returning the path unchanged is
///   exactly what a spawn would do against CWD);
/// - two levels above the executable's directory (cargo source-build layout:
///   the exe sits in target/release or target/debug while build.sh / build.bat
///   put `bin/` at the repo root, makes the source-built binary work from any
///   CWD, not just the repo root).
///
/// Absolute paths and `~`-prefixed paths are returned unchanged; an
/// unresolvable exe location falls back to the path as given (the spawn error
/// will surface it).
pub fn resolve_solver_path(path: &str) -> String {
    if let Some(home_rel) = path.strip_prefix("~/") {
        return match crate::platform::home_dir() {
            Some(h) => format!("{h}/{home_rel}"),
            None => path.to_string(),
        };
    }
    let p = Path::new(path);
    if p.is_absolute() {
        return path.to_string();
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.to_path_buf()));
    resolve_relative_against(p, exe_dir.as_deref())
}

/// The layout search for a relative solver path (see `resolve_solver_path`).
/// Split out so tests can drive it with synthetic directories instead of the
/// harness's own current_exe() location.
fn resolve_relative_against(p: &Path, exe_dir: Option<&Path>) -> String {
    if let Some(dir) = exe_dir {
        // 1. tarball layout: next to the executable.
        let candidate = dir.join(p);
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    // 2. repo dev layout: CWD-relative (run from the repo root).
    if p.exists() {
        return p.to_string_lossy().into_owned();
    }
    if let Some(dir) = exe_dir {
        // 3. cargo source-build layout: target/release|debug is two levels
        //    below the repo root, where build.sh / build.bat put bin/.
        let cargo_candidate = dir.join("..").join("..").join(p);
        if cargo_candidate.exists() {
            return cargo_candidate.to_string_lossy().into_owned();
        }
    }
    p.to_string_lossy().into_owned()
}

/// `-1` = let the solver pick its per-arch default (c29_solver.cu resolves a negative
/// value from the device's compute capability: 30 offline on sm_86/sm_89, 35 on
/// sm_120, 30 in pool mode on sm_86/sm_89 and 35 on sm_120, the two tables
/// converged). A concrete value here, or one written
/// by the startup bench, always wins over that table. A flat 50 would pin every
/// arch to the worst candidate (sm_89 -2.3%, sm_86 -1.2%,
/// sm_120 -0.56%).
fn default_ntrims() -> i32 {
    -1
}

/// Startup ntrims benchmark ([bench] section; logic in bench.rs).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchConfig {
    /// Hardware fingerprint of the last benchmark run (CPU model + thread
    /// count + every GPU's name/UUID from `nvidia-smi -L`). Empty = never
    /// benchmarked; a mismatch (hardware changed) re-offers the benchmark at
    /// startup. Written by edgecase, delete or edit it to force a re-run.
    #[serde(default)]
    pub marker: String,
    /// ntrims values the benchmark times (graphs/s each, best mean wins).
    #[serde(default = "default_bench_candidates")]
    pub ntrims_candidates: Vec<i32>,
    /// Graphs per timing point per GPU. Higher = less noisy, slower.
    #[serde(default = "default_bench_graphs")]
    pub graphs_per_point: u32,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            marker: String::new(),
            ntrims_candidates: default_bench_candidates(),
            graphs_per_point: default_bench_graphs(),
        }
    }
}

fn default_bench_candidates() -> Vec<i32> {
    // 30 and 35 are the per-arch optima the sweep has to be able to reach:
    // 30 wins on sm_86/sm_89 and 35 on sm_120 against the 50 default.
    vec![25, 30, 35, 40, 50, 60, 70, 80]
}

fn default_bench_graphs() -> u32 {
    24
}

/// Mining policy. `wallet_address` and `coinbase_extra` are re-read per
/// template (live).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiningConfig {
    /// Wallet payment address (base58) that receives coinbase rewards.
    /// Required to mine, an empty value is a hard startup error. A worker may
    /// be appended for pool mode — `<address>.<worker>` or `<address>/<worker>`
    /// — and the login is then sent to the pool verbatim, so the caller keeps
    /// whichever separator its pool wants; solo mode pays the address part.
    /// Setting this and a pool `worker_id` together names the worker twice.
    #[serde(default)]
    pub wallet_address: String,
    /// Human-readable miner identity used in notifications (message subjects/
    /// bodies). Empty = fall back to the wallet address. Read once at
    /// startup, changing it requires a restart.
    #[serde(default)]
    pub miner_id: String,
    /// Optional extra data embedded in the coinbase kernel (hex).
    #[serde(default)]
    pub coinbase_extra: String,
    /// Seconds between periodic hashrate report lines on stdout (windowed
    /// graphs/s + cycles/s over exact solver-reported counts; unfilled windows
    /// show "Soon"). Set 0 to disable the periodic line. Live-reloadable, a
    /// config edit takes effect on the next tick without a restart. While
    /// logging.hashrate_only is active the cycles/s columns are omitted from
    /// these lines (the visible difference between the two modes on stdout).
    #[serde(default = "default_hashrate_report_secs")]
    pub hashrate_report_secs: u64,
    /// Rolling graphs/s windows shown in every periodic report (the stdout
    /// line, the API summary, and the periodic status event). Each entry is a
    /// duration: a bare integer (seconds) or a string with an `s`/`m`/`h`/`d`
    /// suffix. Defaults to the four historical windows:
    ///   hashrate_windows = ["30", "5m", "15m", "1h"]
    /// Shorter views react faster (noisier); longer views smooth over template
    /// fetches and solver restarts. Entries are sorted narrowest-first; bad
    /// entries are warned about and skipped, an all-bad list falls back to the
    /// defaults. Live-reloadable, a config edit takes effect on the next tick.
    #[serde(default = "default_hashrate_windows")]
    pub hashrate_windows: Vec<String>,
    /// Seconds between periodic status reports on the unified event ring
    /// (GET /1/events; consumed by CentCom). Set to `0` to disable. Default
    /// `3600`. Live-reloadable, a config edit takes effect on the next tick.
    #[serde(default = "default_status_report_secs")]
    pub status_report_secs: u64,
}

impl Default for MiningConfig {
    fn default() -> Self {
        Self {
            wallet_address: String::new(),
            miner_id: String::new(),
            coinbase_extra: String::new(),
            hashrate_report_secs: default_hashrate_report_secs(),
            hashrate_windows: default_hashrate_windows(),
            status_report_secs: default_status_report_secs(),
        }
    }
}

fn default_hashrate_report_secs() -> u64 {
    10
}

fn default_status_report_secs() -> u64 {
    3600
}

/// Default report windows (seconds): 30 s, 5 m, 15 m, 1 h.
fn default_hashrate_windows() -> Vec<String> {
    vec![
        "30".to_string(),
        "5m".to_string(),
        "15m".to_string(),
        "1h".to_string(),
    ]
}

/// Parse one hashrate-window entry: bare integer (seconds) or a string with an
/// `s`/`m`/`h`/`d` suffix. Returns None on an unparseable value.
pub fn parse_window_secs(entry: &str) -> Option<u64> {
    let entry = entry.trim();
    if entry.is_empty() {
        return None;
    }
    // Pure integer first (seconds).
    if let Ok(n) = entry.parse::<u64>() {
        return Some(n);
    }
    // Then digits + unit suffix.
    let split = entry
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(entry.len());
    let (num, suffix) = entry.split_at(split);
    if num.is_empty() {
        return None;
    }
    let n: u64 = num.parse().ok()?;
    let multiplier = match suffix.to_ascii_lowercase().as_str() {
        "s" => 1,
        "m" => crate::metrics::SECS_PER_MINUTE,
        "h" => crate::metrics::SECS_PER_HOUR,
        "d" => crate::metrics::SECS_PER_DAY,
        _ => return None,
    };
    n.checked_mul(multiplier)
}

/// One entry of the ordered work-source failover chain (xmrig's `pools[]`
/// shape, same as xtminer's). Each entry is one work source + endpoint: a
/// `node` (direct gRPC to a Tari base node, solo mining) or a `stratum` pool
/// (`host:port`, shares). Entries are tried in config order; the miner starts
/// on the first enabled one and fails over sequentially to later enabled
/// entries when a prior is down, including across types (node↔stratum).
/// An empty list = bare solo run: a single implicit `node` entry pointing at
/// `node`.base_node (see `work_sources()`).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolEntry {
    /// Entry kind: `"node"` (solo gRPC against this entry's URL as the base
    /// node address) or `"stratum"` (pool `host:port`). Default `"node"`.
    #[serde(default = "default_pool_work_source")]
    pub work_source: String,
    /// The endpoint. node mode: base-node gRPC address
    /// (e.g. `http://127.0.0.1:18142`). stratum mode: pool `host:port`
    /// (a stratum+tcp:// prefix is accepted and stripped). An empty url on a
    /// node entry means `node`.base_node.
    #[serde(default)]
    pub url: String,
    /// Payout address for this entry. Empty means `mining.wallet_address`,
    /// so a chain can pay different pools different wallets; the stratum
    /// login and a node entry's coinbase both use the resolved value.
    #[serde(default)]
    pub wallet_address: String,
    /// Include this entry in the failover chain. Default `true`. Set `false`
    /// to keep an entry defined but skip it (never selected), e.g. a
    /// standby pool. Toggling this is live.
    #[serde(default = "default_pool_enabled")]
    pub enabled: bool,
    /// Worker name appended to the wallet in the stratum login string
    /// (<mining.wallet_address>.<worker_id>). Empty = bare wallet. Must not
    /// contain the separator char (validated at startup). Ignored for node
    /// entries.
    #[serde(default)]
    pub worker_id: String,
    /// Separator in the stratum login string (`<wallet>`.<worker_id>). Default
    /// ".", LuckyPool's wallet validator (verified live) parses the whole
    /// login field and other forms are rejected. xtminer uses "/" for its
    /// RandomX pools; the same shape, one key per pool. Must not occur in
    /// worker_id (validated at startup). Ignored for node entries.
    #[serde(default = "default_pool_worker_separator")]
    pub worker_separator: String,
    /// Pool password; empty works on LuckyPool C29 (verified live), TARI.Miner
    /// defaults to "x". Ignored for node entries.
    #[serde(default)]
    pub pass: String,
}

// Manual Debug: `pass` is a credential and must never reach a log line. The
// hot-reload path logs the replaced pool chain with `?prev` (work.rs), so a
// derived Debug would print every pool password in cleartext on each edit.
impl std::fmt::Debug for PoolEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolEntry")
            .field("work_source", &self.work_source)
            .field("url", &self.url)
            .field("enabled", &self.enabled)
            .field("wallet_address", &self.wallet_address)
            .field("worker_id", &self.worker_id)
            .field("worker_separator", &self.worker_separator)
            .field(
                "pass",
                &if self.pass.is_empty() {
                    ""
                } else {
                    "[REDACTED]"
                },
            )
            .finish()
    }
}

fn default_pool_work_source() -> String {
    "node".to_string()
}

fn default_pool_enabled() -> bool {
    true
}

fn default_pool_worker_separator() -> String {
    ".".to_string()
}

impl Config {
    /// The donation wallet for this unit of work, if any. `now` is unix
    /// seconds (carried for ResolveInput compatibility, the Cycle strategy
    /// does not consult it) and `rotation` is the per-miner counter:
    /// template height for solo mode, WALL-CLOCK MINUTES since the epoch
    /// for pool mode (not a login-session counter, that reset on every
    /// supervisor re-dispatch and could defer donations indefinitely at low
    /// percentages; see work.rs pool_driver). Returns None when donations
    /// are disabled (fraction = 0 or out of range) or the strategy slot is
    /// closed, the caller then uses the primary wallet.
    pub fn effective_donations(&self, now: u64, rotation: u64) -> Option<String> {
        use nexus::donation::{ResolveInput, builtin_config, resolve};
        let cfg = builtin_config(self.donations.percent / 100.0);
        if !cfg.enabled {
            return None;
        }
        let input = ResolveInput {
            now: std::time::UNIX_EPOCH
                .checked_add(std::time::Duration::from_secs(now))
                .unwrap_or(std::time::UNIX_EPOCH),
            rotation,
        };
        resolve(&cfg, &input)
    }

    /// Payout wallet for one work-source entry: its own `wallet_address`
    /// when set, otherwise the global `mining.wallet_address`.
    pub fn wallet_for<'a>(&'a self, entry: &'a PoolEntry) -> &'a str {
        if entry.wallet_address.trim().is_empty() {
            &self.mining.wallet_address
        } else {
            &entry.wallet_address
        }
    }

    /// The effective work-source chain: the `[[pool]]` list, or, when the
    /// list is empty, the implicit bare-solo entry (node at
    /// `node`.base_node). Every consumer (validation, the failover manager,
    /// main's supervisor) reads the chain through this so the empty-list
    /// case is expressed in exactly one place.
    pub fn work_sources(&self) -> Vec<PoolEntry> {
        if self.pool.is_empty() {
            vec![PoolEntry {
                work_source: "node".to_string(),
                url: self.node.base_node.clone(),
                enabled: true,
                worker_id: String::new(),
                wallet_address: String::new(),
                worker_separator: String::new(),
                pass: String::new(),
            }]
        } else {
            self.pool.clone()
        }
    }

    /// The canonical miner identity for notifications: `mining.miner_id`
    /// when set, else the first enabled pool's `worker_id`, else the
    /// wallet address. A process-level label, it does not change on
    /// failover (the active pool is surfaced separately). Additive fallback
    /// so the wizard can write one rig name to both `mining.miner_id` and
    /// `pool.worker_id` (xtminer parity) and hand-written configs that only
    /// set one of them still get a sensible rig label.
    pub fn miner_identity(&self) -> String {
        if !self.mining.miner_id.trim().is_empty() {
            return self.mining.miner_id.trim().to_string();
        }
        match self.enabled_pools().first() {
            Some(p) if !p.worker_id.is_empty() => p.worker_id.clone(),
            // A wallet that carries its worker (`<wallet>.<worker>`) names the rig just as
            // well, and the bare address does not.
            _ => {
                let (wallet, worker) = split_wallet_worker(&self.mining.wallet_address);
                worker
                    .map(str::to_string)
                    .unwrap_or_else(|| wallet.to_string())
            }
        }
    }

    /// The enabled pool entries in chain order (empty when the list is
    /// absent, the implicit bare-solo chain has no worker identity).
    pub fn enabled_pools(&self) -> Vec<&PoolEntry> {
        self.pool.iter().filter(|p| p.enabled).collect()
    }
}

impl Default for PoolEntry {
    fn default() -> Self {
        Self {
            work_source: default_pool_work_source(),
            url: String::new(),
            enabled: default_pool_enabled(),
            worker_id: String::new(),
            wallet_address: String::new(),
            worker_separator: default_pool_worker_separator(),
            pass: String::new(),
        }
    }
}

/// The shared failover manager over edgecase's `[[pool]]` chain (thresholds,
/// cooldowns, verified revert, live edits), from `nexus::work_source`.
pub type PoolManager = nexus::work_source::PoolManager<PoolEntry>;

impl nexus::work_source::WorkSourceEntry for PoolEntry {
    fn url(&self) -> &str {
        &self.url
    }

    fn work_source(&self) -> nexus::work_source::WorkSource {
        // Validated at config load to "node"|"stratum"; the fallback only
        // guards the manager's log lines.
        nexus::work_source::WorkSource::parse(
            &self.work_source,
            nexus::work_source::WorkSource::Node,
        )
        .unwrap_or(nexus::work_source::WorkSource::Node)
    }

    /// Selection-watcher identity: kind + URL + login keys. A kind switch
    /// (node↔stratum) on the same endpoint IS a selection change here (the
    /// login semantics change completely), unlike xtminer where the driver
    /// dispatch covers it, both are correct for their miners: what matters
    /// is that every field that changes what the miner connects to or logs in with
    /// fires the watcher, and no-op edits don't.
    fn identity(&self) -> String {
        format!(
            "{}\u{0}{}\u{0}{}\u{0}{}\u{0}{}",
            self.work_source, self.url, self.worker_id, self.worker_separator, self.pass
        )
    }

    /// Hot-reload carryover key: everything except `enabled`.
    fn reload_key(&self) -> String {
        self.identity()
    }

    fn enabled(&self) -> bool {
        self.enabled
    }
}

/// Logging configuration. `level` is applied live via the tracing EnvFilter
/// reload handle (see config_watch.rs). The RUST_LOG environment variable
/// still takes precedence at startup.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoggingConfig {
    #[serde(default = "default_log_level")]
    pub level: String,
    /// Show only the periodic solution-rate window lines on stdout, every
    /// info/debug log line is suppressed (the tracing filter is forced to
    /// `warn`; the rate line itself bypasses tracing). Warn/error lines stay
    /// visible so a dead work source can't masquerade as quiet 0.00 g/s, and
    /// block submission/acceptance notices always show. Live-reloadable, and
    /// toggleable at runtime with the `h` key when running in a terminal.
    /// Default `true`, the full log still goes to logs/miner.log; press `h`,
    /// pass `--no-hashrate-only`, or set this to `false` for the chatty console.
    #[serde(default = "default_hashrate_only")]
    pub hashrate_only: bool,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: default_log_level(),
            hashrate_only: default_hashrate_only(),
        }
    }
}

/// Hashrate-only is the shipped default: the console stays quiet (rate windows
/// and block notices only) and the full log goes to logs/miner.log. Opting out
/// costs one keypress (`h`), one flag (`--no-hashrate-only`) or one config line.
fn default_hashrate_only() -> bool {
    true
}

fn default_log_level() -> String {
    "info".to_string()
}

/// HTTP status API configuration. The server binds loopback only (it is a
/// local control surface, like xtminer's). Changing these requires a restart:
/// the socket is bound once at startup.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiConfig {
    /// Serve the API. Default `false`.
    #[serde(default)]
    pub enabled: bool,
    /// Listen port. Default `18090` (avoids 18086/18088 used by the proxy and
    /// xtminer on shared hosts).
    #[serde(default = "default_api_port")]
    pub port: u16,
    /// Bearer access token. Empty = no auth required (loopback only).
    #[serde(default)]
    pub token: String,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: default_api_port(),
            token: String::new(),
        }
    }
}

fn default_api_port() -> u16 {
    18090
}

/// Outcome of loading configuration from a file, the shared nexus tri-state
/// (see [`nexus::config_util::load_toml_file`]). Distinguishes "the file is
/// absent" (run with defaults) from "it exists but is broken" (hard error).
pub type ConfigLoad = nexus::config_util::LoadResult<Config>;

impl Config {
    /// Load configuration from a TOML file. The post-parse hook resolves the
    /// solver path so every consumer gets a CWD-independent path, initial
    /// load, CLI override and hot-reload all go through this wrapper.
    pub fn load(path: &str) -> ConfigLoad {
        nexus::config_util::load_toml_file(path, |cfg: &mut Config| cfg.resolve_solver_path())
    }

    /// Resolve `solver.path` (relative → absolute, see `resolve_solver_path`)
    /// so every consumer gets a CWD-independent path. Call after any
    /// change to `solver.path` (initial load, CLI override, hot-reload).
    pub fn resolve_solver_path(&mut self) {
        // Default path + a matching per-arch tuned build → prefer it (no-op for
        // explicit paths; see SolverConfig::auto_select_arch).
        self.solver.auto_select_arch();
        self.solver.path = crate::config::resolve_solver_path(&self.solver.path);
    }

    /// Validate the parts that must be right before any time is spent connecting.
    pub fn validate_for_mining(&self) -> Result<(), String> {
        // Work-source chain: every ENABLED entry must be valid for its kind.
        // An empty [[pool]] list is the implicit solo chain (work_sources()
        // synthesizes it), so a bare run validates against `node` as before.
        let sources = self.work_sources();
        // Preserve original positions: error messages reference pools[N] as
        // the operator sees them in config.toml, renumbering through the
        // enabled-filter would point at the wrong entry when some are
        // disabled.
        let enabled: Vec<(usize, &PoolEntry)> = sources
            .iter()
            .enumerate()
            .filter(|(_, p)| p.enabled)
            .collect();
        if enabled.is_empty() {
            return Err(
                "no enabled work sources; set `enabled = true` on at least one [[pool]] entry"
                    .to_string(),
            );
        }
        for (i, p) in enabled.iter().copied() {
            if self.wallet_for(p).trim().is_empty() {
                return Err(format!(
                    "pools[{}] has no payout wallet: set pools[{}].wallet_address or \
                     mining.wallet_address (a base58 Tari address), or pass \
                     --wallet-address",
                    i, i
                ));
            }
            match p.work_source.as_str() {
                "node" => {
                    // An empty url is VALID here: the node driver falls back to
                    // `node`.base_node at runtime (work.rs solo_driver), which
                    // itself has a non-empty default. Rejecting it contradicted
                    // both the PoolEntry.url docs and that fallback.
                }
                "stratum" => {
                    // Parse for validation only, bind not needed; a plain
                    // discard of the Ok arm keeps the error mapping.
                    let _ = crate::pool::PoolClient::parse_host_port(&p.url)
                        .map_err(|e| e.to_string())?;
                    let sep = if p.worker_separator.is_empty() {
                        "."
                    } else {
                        &p.worker_separator
                    };
                    // Two ways to name the worker: in `worker_id` (edgecase joins it with
                    // `sep`) or already appended to the wallet, which is passed to the pool
                    // verbatim. Both at once would name the worker twice, and the pool
                    // would mis-split the login.
                    let (wallet_body, wallet_worker) =
                        crate::config::split_wallet_worker(self.wallet_for(p));
                    if wallet_worker.is_some() && !p.worker_id.is_empty() {
                        return Err(format!(
                            "pools[{}] names the worker twice: the wallet already ends in a \
                             worker ('{}') and worker_id is '{}'; drop one of them",
                            i,
                            self.wallet_for(p),
                            p.worker_id
                        ));
                    }
                    if wallet_worker.is_some() && wallet_body.is_empty() {
                        return Err(format!(
                            "pools[{}].wallet_address '{}' is only a worker; put the address \
                             before the separator",
                            i,
                            self.wallet_for(p)
                        ));
                    }
                    if p.worker_id.contains(sep) {
                        return Err(format!(
                            "pools[{}].worker_id '{}' contains the login separator '{sep}'; \
                             use a different worker name (the pool parses \
                             <wallet>{sep}<worker> and would mis-split it)",
                            i, p.worker_id
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "pools[{}].work_source is '{}'; use \"node\" or \"stratum\"",
                        i, other
                    ));
                }
            }
        }
        // The network key feeds the consensus manager, which only the node
        // driver builds, a pure-stratum chain never talks to a base node,
        // so a bogus network value must not block pool-only mining (same
        // rule the single-[pool] era applied).
        if enabled.iter().any(|(_, p)| p.work_source == "node") {
            parse_network(&self.node.network)?;
        }
        Ok(())
    }
}

/// CLI flags. Every mining-relevant key can override its config-file value;
/// the file (and built-in defaults) fill in everything else. Precedence:
/// defaults < config.toml < CLI, for the whole process lifetime, a hot
/// reload cannot override an explicit flag (see config_watch.rs).
#[derive(Parser, Debug, Clone)]
#[command(
    name = "edgecase",
    version,
    about = "Ground-up Cuckaroo29 (Tari) GPU miner: gRPC work source + CUDA solver"
)]
pub struct Cli {
    /// Path to config file (defaults to ./config.toml). An explicitly given
    /// path that does not exist is a hard error.
    #[arg(short, long)]
    pub config: Option<String>,

    /// Base node gRPC address (overrides node.base_node)
    #[arg(long)]
    pub base_node: Option<String>,

    /// Network mainnet|esmeralda|stagenet|nextnet|localnet (overrides node.network)
    #[arg(long)]
    pub network: Option<String>,

    /// Path to the CUDA solver binary (overrides solver.path)
    #[arg(long)]
    pub solver: Option<String>,

    /// CUDA device index(es), comma-separated (overrides solver.device /
    /// solver.devices), e.g. --device 0,1,2 mines three GPUs in parallel.
    #[arg(long, value_name = "LIST")]
    pub device: Option<String>,

    /// Trim rounds for the solver's main loop (overrides solver.ntrims)
    #[arg(long, value_name = "K")]
    pub ntrims: Option<i32>,

    /// Wallet payment address, base58 (overrides mining.wallet_address). A
    /// worker may be appended for pool mode: `<address>.<worker>` or
    /// `<address>/<worker>` is sent to the pool verbatim.
    #[arg(long)]
    pub wallet_address: Option<String>,

    /// Extra data embedded in the coinbase kernel, hex (overrides mining.coinbase_extra)
    #[arg(long)]
    pub coinbase_extra: Option<String>,

    /// Pool stratum endpoint host:port, enables pool mode and overrides
    /// pool.url. Empty/absent keeps solo gRPC mode. Restart-only semantics:
    /// read once at startup like base_node.
    #[arg(long)]
    pub pool_url: Option<String>,

    /// Worker name for the pool login string `<wallet>`.`<worker>` (overrides
    /// pool.worker_id). Empty = bare wallet.
    #[arg(long)]
    pub worker_id: Option<String>,

    /// Pool password (overrides pool.pass). Empty works on LuckyPool C29.
    #[arg(long)]
    pub pool_pass: Option<String>,

    /// Donation percentage for this run (overrides donations.percent and
    /// later config-file edits of it). 0 opts out of donations entirely.
    #[arg(long, value_name = "PERCENT")]
    pub donation_percent: Option<f64>,

    /// Enable the HTTP status API (overrides api.enabled)
    #[arg(long)]
    pub api: bool,

    /// Port for the HTTP status API (overrides api.port; does not enable it,
    /// use --api or set api.enabled in the config file)
    #[arg(long, value_name = "PORT")]
    pub api_port: Option<u16>,

    /// Bearer token for the HTTP status API (overrides api.token; does not
    /// enable it)
    #[arg(long, value_name = "TOKEN")]
    pub api_token: Option<String>,

    /// Force hashrate-only mode ON for this run (it is already the default,
    /// this flag exists to override a config file that set it to false).
    /// Show only the periodic solution-rate window lines on stdout, suppress
    /// all other log output (block submission/acceptance notices stay visible;
    /// overrides logging.hashrate_only). Toggle at runtime with the `h` key
    /// when running in a terminal.
    #[arg(long, conflicts_with = "no_hashrate_only")]
    pub hashrate_only: bool,

    /// Show the full log on stdout instead of the default hashrate-only view
    /// (overrides logging.hashrate_only). The `h` key still toggles it at
    /// runtime when running in a terminal.
    #[arg(long)]
    pub no_hashrate_only: bool,

    /// Run the ntrims benchmark now (ignoring the [bench].marker), write the
    /// winning ntrims + a hardware marker into the config, then exit without
    /// mining.
    #[arg(long)]
    pub bench: bool,

    /// Run the pre-flight self-test (config, NVIDIA driver + GPUs, CUDA
    /// solver binary, endpoint reachability, wallet) and exit, never mines.
    /// Exit 1 when a check failed.
    #[arg(long)]
    pub check: bool,

    /// Interactive first-run setup: writes a minimal working config.toml,
    /// then exits. Never touches an existing config file.
    #[arg(long)]
    pub wizard: bool,

    /// Run the CR29 solver for one graph on each selected device and print the
    /// verdict as JSON (schema `edgecase.c29probe/1`), then exit. Answers what
    /// a VRAM number cannot: whether the card initialises, which memory layout
    /// the solver picked (the full one or the degraded chunked fallback), what
    /// it actually allocated, and the solver's own words when it refused.
    /// Uses --device/solver.devices; exit 0 only if every device mined.
    #[arg(long)]
    pub probe_c29: bool,

    /// Print the GPU inventory as JSON (schema `edgecase.devices/1`) and exit
    /// without mining. Needs no config file: a supervisor can ask a fresh box
    /// what it has before writing one. Exit 0 when the probe ran (an empty
    /// `devices` list means the driver sees no GPUs); exit 1 only when the
    /// probe itself failed, with the reason in the payload's `error` field.
    #[arg(long)]
    pub list_devices: bool,
}

impl Cli {
    /// Apply CLI overrides onto a freshly loaded config. Returns the set of
    /// overridden keys so the hot-reload watcher can re-apply them after each
    /// reload (a flag must keep winning over the file for the whole run).
    /// Fails on any malformed value, an explicit flag wins or fails, it is
    /// never silently ignored.
    pub fn apply_overrides(&self, cfg: &mut Config) -> Result<Vec<&'static str>, String> {
        let mut applied = Vec::new();
        if let Some(v) = &self.base_node
            && v != &cfg.node.base_node
        {
            cfg.node.base_node = v.clone();
            applied.push("node.base_node");
        }
        if let Some(v) = &self.network
            && v != &cfg.node.network
        {
            cfg.node.network = v.clone();
            applied.push("node.network");
        }
        if let Some(v) = &self.solver
            && v != &cfg.solver.path
        {
            cfg.solver.path = v.clone();
            applied.push("solver.path");
        }
        // Keep solver.path absolute after any override (see Config::resolve_solver_path).
        cfg.resolve_solver_path();
        if let Some(v) = &self.device {
            // Parse the comma-separated device list. A typo here must not be
            // silently ignored (leaving the miner on whatever the file said):
            // it is a hard startup error, so an explicit --device wins or fails.
            let devs: Vec<i32> = v
                .split(',')
                .map(|s| s.trim().parse::<i32>())
                .collect::<Result<Vec<i32>, _>>()
                .map_err(|e| {
                    format!("--device '{v}' is not a comma-separated integer list (e.g. 0,1): {e}")
                })?;
            if devs.len() == 1 {
                if devs[0] != cfg.solver.device || !cfg.solver.devices.is_empty() {
                    cfg.solver.device = devs[0];
                    cfg.solver.devices.clear();
                    applied.push("solver.device");
                }
            } else if devs != cfg.solver.devices {
                cfg.solver.devices = devs;
                applied.push("solver.devices");
            }
        }
        if let Some(v) = self.ntrims
            && v != cfg.solver.ntrims
        {
            cfg.solver.ntrims = v;
            applied.push("solver.ntrims");
        }
        if let Some(v) = &self.wallet_address
            && v != &cfg.mining.wallet_address
        {
            cfg.mining.wallet_address = v.clone();
            applied.push("mining.wallet_address");
        }
        if let Some(v) = &self.coinbase_extra
            && v != &cfg.mining.coinbase_extra
        {
            cfg.mining.coinbase_extra = v.clone();
            applied.push("mining.coinbase_extra");
        }
        // Donation percentage: like the pool overrides, this must survive
        // hot-reloads so a config edit can't silently change the share
        // mid-run against the operator's explicit flag.
        if let Some(v) = self.donation_percent
            && v != cfg.donations.percent
        {
            cfg.donations.percent = v;
            applied.push("donations.percent");
        }
        // Pool keys: override the FIRST enabled stratum entry (creating one
        // when the chain has no stratum source, a bare run with --pool-url
        // mines that pool, exactly the pre-[[pool]] flag behavior). The
        // override must survive hot-reloads so a config edit can't silently
        // flip the work source mid-run; the resulting chain edit is LIVE via
        // the shared PoolManager.
        let pool_target = |cfg: &mut Config| -> usize {
            match cfg
                .pool
                .iter()
                .position(|p| p.enabled && p.work_source == "stratum")
            {
                Some(i) => i,
                None => {
                    cfg.pool.push(PoolEntry {
                        work_source: "stratum".to_string(),
                        url: String::new(),
                        enabled: true,
                        worker_id: String::new(),
                        wallet_address: String::new(),
                        worker_separator: String::new(),
                        pass: String::new(),
                    });
                    cfg.pool.len() - 1
                }
            }
        };
        if let Some(v) = &self.pool_url {
            let i = pool_target(cfg);
            if v != &cfg.pool[i].url {
                cfg.pool[i].url = v.clone();
                applied.push("pool.url");
            }
        }
        if let Some(v) = &self.worker_id {
            let i = pool_target(cfg);
            if v != &cfg.pool[i].worker_id {
                cfg.pool[i].worker_id = v.clone();
                applied.push("pool.worker_id");
            }
        }
        if let Some(v) = &self.pool_pass {
            let i = pool_target(cfg);
            if v != &cfg.pool[i].pass {
                cfg.pool[i].pass = v.clone();
                applied.push("pool.pass");
            }
        }
        // --api is a plain flag: when present it wins over the file. The
        // port/token flags are orthogonal, they configure without enabling,
        // exactly like the file (a port with enabled=false binds nothing).
        if self.api && !cfg.api.enabled {
            cfg.api.enabled = true;
            applied.push("api.enabled");
        }
        if let Some(v) = self.api_port
            && v != cfg.api.port
        {
            cfg.api.port = v;
            applied.push("api.port");
        }
        if let Some(v) = &self.api_token
            && v != &cfg.api.token
        {
            cfg.api.token = v.clone();
            applied.push("api.token");
        }
        // --hashrate-only / --no-hashrate-only are plain flags (mutually
        // exclusive in clap): when present they win over the file for the
        // whole run. Hashrate-only is the default, so --no-hashrate-only is
        // the flag that usually changes something.
        if self.no_hashrate_only && cfg.logging.hashrate_only {
            cfg.logging.hashrate_only = false;
            applied.push("logging.hashrate_only");
        }
        if self.hashrate_only && !cfg.logging.hashrate_only {
            cfg.logging.hashrate_only = true;
            applied.push("logging.hashrate_only");
        }
        Ok(applied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_file_is_valid_and_defaults_match_docs() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.node.base_node, "http://127.0.0.1:18142");
        assert_eq!(cfg.node.network, "mainnet");
        assert_eq!(cfg.solver.ntrims, -1);
        assert_eq!(cfg.solver.device, 0);
        // Periodic stdout hashrate line is on by default (10 s), like xtminer.
        assert_eq!(cfg.mining.hashrate_report_secs, 10);
        assert!(!cfg.api.enabled);
        assert_eq!(cfg.api.port, 18090);
        assert_eq!(cfg.mining.status_report_secs, 3600);
    }

    fn donation_cfg(percent: f64) -> DonationsConfig {
        DonationsConfig { percent }
    }

    #[test]
    fn effective_donations_default_is_one_percent() {
        // Bare config: 1% donated by default; 0 opts out. Default 1% →
        // cycle_len 100, one slot per cycle, so rotation 0 (and every
        // 100th unit) is a donation slot.
        let c = Config::default();
        assert_eq!(c.donations.percent, 1.0);
        assert_eq!(
            c.effective_donations(0, 0).as_deref(),
            Some(nexus::donation::DEVELOPERS_ADDRESS)
        );
        assert!(c.effective_donations(0, 1).is_none());
    }

    #[test]
    fn effective_donations_zero_percent_opts_out() {
        let c = Config {
            donations: donation_cfg(0.0),
            ..Default::default()
        };
        assert!(c.effective_donations(0, 0).is_none());
    }

    #[test]
    fn effective_donations_percent_splits_evenly() {
        // The recipients are hard-coded in nexus and split 50/50 via equal
        // weights; the donation-slot pick alternates DEV/COMMUNITY. percent
        // 100 → every unit donates; rotations 0..4 alternate cleanly.
        let c = Config {
            donations: donation_cfg(100.0),
            ..Default::default()
        };
        let picks: Vec<&str> = (0..4)
            .map(|r| c.effective_donations(0, r).unwrap())
            .map(|s| {
                if s == nexus::donation::DEVELOPERS_ADDRESS {
                    "DEV"
                } else if s == nexus::donation::COMMUNITY_ADDRESS {
                    "COMMUNITY"
                } else {
                    "OTHER"
                }
            })
            .collect();
        assert_eq!(picks, vec!["DEV", "COMMUNITY", "DEV", "COMMUNITY"]);

        // 40% → cycle_len 3, one open slot per cycle: donation slots land
        // at rotations 0, 3, 6, 9, … and the slot-index pick still
        // alternates 50/50 between the two hard-coded recipients.
        let c = Config {
            donations: donation_cfg(40.0),
            ..Default::default()
        };
        assert_eq!(
            c.effective_donations(0, 0).as_deref(),
            Some(nexus::donation::DEVELOPERS_ADDRESS)
        );
        assert!(
            c.effective_donations(0, 1).is_none(),
            "rotation 1 closed (cycle_len 3, one open slot)"
        );
        assert!(c.effective_donations(0, 2).is_none());
        assert_eq!(
            c.effective_donations(0, 3).as_deref(),
            Some(nexus::donation::COMMUNITY_ADDRESS),
            "slot 1 goes to the community address"
        );
    }

    #[test]
    fn effective_donations_out_of_range_percent_is_treated_as_zero() {
        // The operator's knob can never misfire: nonsense percentages
        // disable donations instead of erroring (recipients are compile-time
        // constants, so there is nothing left to fail loud about).
        let c = Config {
            donations: donation_cfg(-0.01),
            ..Default::default()
        };
        assert!(c.effective_donations(0, 0).is_none());
        let c = Config {
            donations: donation_cfg(100.01),
            ..Default::default()
        };
        assert!(c.effective_donations(0, 0).is_none());
    }

    #[test]
    fn donations_section_parses_with_defaults() {
        // Bare config: 1% (the default), 0 opts out.
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.donations.percent, 1.0);

        // The section parses with just a percentage.
        let cfg: Config = toml::from_str("[donations]\npercent = 5\n").unwrap();
        assert_eq!(cfg.donations.percent, 5.0);
    }

    #[test]
    fn cli_donation_percent_overrides_and_reports() {
        // --donation-percent overrides the file value and is reported as
        // donations.percent; the reload path re-applies it, so the flag
        // survives hot-reload edits (matches the pool-override semantics).
        let cli = Cli {
            donation_percent: Some(3.0),
            ..cli_none()
        };
        let mut cfg = Config::default();
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.donations.percent, 3.0);
        assert!(applied.contains(&"donations.percent"));
        // 0 is the explicit opt-out and also applies.
        let cli = Cli {
            donation_percent: Some(0.0),
            ..cli_none()
        };
        let mut cfg = Config::default();
        cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.donations.percent, 0.0);
        assert!(cfg.effective_donations(0, 0).is_none());
    }

    #[test]
    fn hashrate_report_secs_is_optional_with_default_10() {
        // Absent → default 10 (matches xtminer's mining.hashrate_report_secs).
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.mining.hashrate_report_secs, 10);
        // Explicit value is honored; 0 disables the periodic line.
        let cfg: Config = toml::from_str("[mining]\nhashrate_report_secs = 30\n").unwrap();
        assert_eq!(cfg.mining.hashrate_report_secs, 30);
        let cfg: Config = toml::from_str("[mining]\nhashrate_report_secs = 0\n").unwrap();
        assert_eq!(cfg.mining.hashrate_report_secs, 0);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let err = toml::from_str::<Config>("bogus_key = 1").unwrap_err();
        assert!(err.to_string().contains("bogus_key"), "{err}");
    }

    #[test]
    fn legacy_notification_sections_are_rejected() {
        // Email delivery lives in CentCom; the miner accepts no mailer or
        // channel config. Old files must fail loudly rather than appear to
        // configure something that has no effect.
        for legacy in [
            "[email]\nhost = \"smtp.example.com\"\n",
            "[email]\nreport_interval_secs = 60\n",
            "[notifications]\n",
        ] {
            let err = toml::from_str::<Config>(legacy).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("email") || msg.contains("notifications"),
                "unexpected error for {legacy:?}: {msg}"
            );
        }
    }

    #[test]
    fn status_report_secs_defaults_and_parses() {
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.mining.status_report_secs, 3600);
        let cfg: Config = toml::from_str("[mining]\nstatus_report_secs = 0\n").unwrap();
        assert_eq!(cfg.mining.status_report_secs, 0);
        let cfg: Config = toml::from_str("[mining]\nstatus_report_secs = 120\n").unwrap();
        assert_eq!(cfg.mining.status_report_secs, 120);
    }

    #[test]
    fn memory_plan_parses_and_defaults_to_none() {
        // `solver` memory-plan sets the multi-pass k passed to the solver
        // at spawn (C29_MULTIPASS=k). Absent = None = k=1 byte-identical.
        let cfg: Config = toml::from_str("").unwrap();
        assert_eq!(cfg.solver.memory_plan, None);

        let cfg: Config = toml::from_str("[solver]\nmemory-plan = 3\n").unwrap();
        assert_eq!(cfg.solver.memory_plan, Some(3));
    }

    #[test]
    fn sample_config_parses() {
        // Keep in sync with config-sample.toml. Resolved from the crate root,
        // not the ambient cwd: cargo runs tests as threads in ONE process, so
        // a test that changes the process cwd (or reads through it) makes
        // every cwd-relative file lookup order-dependent.
        let toml_str =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config-sample.toml"))
                .expect("config-sample.toml missing from repo root");
        let cfg: Config = toml::from_str(&toml_str).unwrap();
        assert_eq!(cfg.node.network, "mainnet");
    }

    #[test]
    fn cli_overrides_win_and_report_keys() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "file-value".to_string();
        let cli = Cli {
            device: Some("1".to_string()),
            wallet_address: Some("cli-value".to_string()),
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.mining.wallet_address, "cli-value");
        assert_eq!(cfg.solver.device, 1);
        assert!(cfg.solver.devices.is_empty());
        assert!(applied.contains(&"solver.device"));
        // Unchanged keys are not reported.
        assert!(!applied.contains(&"mining.coinbase_extra"));
        assert!(applied.contains(&"mining.wallet_address"));
    }

    #[test]
    fn cli_api_flags_override_and_report_keys() {
        let mut cfg = Config::default();
        // File says off on the default port; flags must win for the run.
        cfg.api.enabled = false;
        cfg.api.port = 18090;
        let cli = Cli {
            api: true,
            api_port: Some(18099),
            api_token: Some("secret".to_string()),
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(cfg.api.enabled);
        assert_eq!(cfg.api.port, 18099);
        assert_eq!(cfg.api.token, "secret");
        assert!(applied.contains(&"api.enabled"));
        assert!(applied.contains(&"api.port"));
        assert!(applied.contains(&"api.token"));
    }

    #[test]
    fn cli_api_port_without_enable_does_not_flip_enabled() {
        // Orthogonal flags: configuring port/token never enables the API.
        let mut cfg = Config::default();
        let cli = Cli {
            api: false,
            api_port: Some(18099),
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(!cfg.api.enabled);
        assert_eq!(cfg.api.port, 18099);
        // Only the port changed.
        assert!(!applied.contains(&"api.enabled"));
        assert!(applied.contains(&"api.port"));
    }

    /// All-None / all-false Cli for tests that only exercise a few flags.
    fn cli_none() -> Cli {
        Cli {
            config: None,
            base_node: None,
            network: None,
            solver: None,
            device: None,
            ntrims: None,
            donation_percent: None,
            wallet_address: None,
            coinbase_extra: None,
            pool_url: None,
            worker_id: None,
            pool_pass: None,
            api: false,
            api_port: None,
            api_token: None,
            hashrate_only: false,
            no_hashrate_only: false,
            bench: false,
            check: false,
            wizard: false,
            list_devices: false,
            probe_c29: false,
        }
    }

    #[test]
    fn cli_multi_device_parses_list() {
        let mut cfg = Config::default();
        let cli = Cli {
            device: Some("0, 2,1".to_string()),
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.solver.devices, vec![0, 2, 1]);
        assert!(cfg.solver.device == 0); // fallback untouched (device default)
        assert!(applied.contains(&"solver.devices"));
        assert_eq!(cfg.solver.active_devices(), vec![0, 2, 1]);
    }

    #[test]
    fn cli_bad_device_list_is_a_hard_error() {
        // A typo in --device must not be silently ignored (leaving the miner
        // on whatever the file said). It fails loudly, so an explicit flag
        // wins or fails, never disappears.
        let mut cfg = Config::default();
        let cli = Cli {
            device: Some("0,x".to_string()),
            ..cli_none()
        };
        let err = cli.apply_overrides(&mut cfg).unwrap_err();
        assert!(err.contains("--device"), "{err}");
        assert!(err.contains("0,x"), "{err}");
        // Config untouched by the failed override.
        assert!(cfg.solver.devices.is_empty());
    }

    #[test]
    fn active_devices_falls_back_to_single() {
        let mut cfg = Config::default();
        assert_eq!(cfg.solver.active_devices(), vec![0]);
        cfg.solver.devices = vec![1, 3];
        assert_eq!(cfg.solver.active_devices(), vec![1, 3]);
    }

    #[test]
    fn network_parsing_accepts_aliases_and_rejects_garbage() {
        assert!(parse_network("esmeralda").is_ok());
        assert!(parse_network("MainNet").is_ok());
        assert!(parse_network("stage_net").is_ok());
        assert!(parse_network("bogus").is_err());
    }

    #[test]
    fn pool_wallet_overrides_global_and_falls_back() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "GLOBAL".into();
        let mut entry = PoolEntry::default();
        assert_eq!(cfg.wallet_for(&entry), "GLOBAL");
        entry.wallet_address = "POOL".into();
        assert_eq!(cfg.wallet_for(&entry), "POOL");
        entry.wallet_address = "   ".into();
        assert_eq!(cfg.wallet_for(&entry), "GLOBAL");
    }

    #[test]
    fn per_pool_wallet_satisfies_validation() {
        let cfg: Config = toml::from_str(
            "[[pool]]\nwork_source = \"stratum\"\nurl = \"p:1\"\nwallet_address = \"POOL\"\n",
        )
        .unwrap();
        assert!(cfg.validate_for_mining().is_ok());

        let cfg: Config =
            toml::from_str("[[pool]]\nwork_source = \"stratum\"\nurl = \"p:1\"\n").unwrap();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("pools[0]") && err.contains("wallet"), "{err}");
    }

    #[test]
    fn empty_wallet_fails_validation() {
        let cfg = Config::default();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("wallet_address"), "{err}");
    }

    #[test]
    fn miner_id_defaults_empty_and_parses_from_toml() {
        let cfg: Config = toml::from_str("").unwrap();
        assert!(cfg.mining.miner_id.is_empty());
        let cfg: Config = toml::from_str("[mining]\nminer_id = \"rig-0\"\n").unwrap();
        assert_eq!(cfg.mining.miner_id, "rig-0");
    }

    #[test]
    fn miner_identity_falls_back_to_pool_worker_then_wallet() {
        // Explicit miner_id wins.
        let mut cfg = Config::default();
        cfg.mining.miner_id = "named-rig".into();
        assert_eq!(cfg.miner_identity(), "named-rig");
        // Empty miner_id → first ENABLED pool's worker_id.
        cfg.mining.miner_id = String::new();
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p:1".into(),
            enabled: false,
            worker_id: "disabled-rig".into(),
            ..Default::default()
        });
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p:2".into(),
            enabled: true,
            worker_id: "live-rig".into(),
            ..Default::default()
        });
        assert_eq!(cfg.miner_identity(), "live-rig");
        // No worker anywhere → wallet address.
        cfg.pool[1].worker_id = String::new();
        cfg.mining.wallet_address = "WALLET".into();
        assert_eq!(cfg.miner_identity(), "WALLET");
    }

    #[test]
    fn worker_separator_defaults_dot_and_parses_custom() {
        let cfg: Config = toml::from_str(
            "[[pool]]\nwork_source = \"stratum\"\nurl = \"p:1\"\nworker_id = \"rig1\"\n",
        )
        .unwrap();
        assert_eq!(cfg.pool[0].worker_separator, ".");
        let cfg: Config = toml::from_str(
            "[[pool]]\nwork_source = \"stratum\"\nurl = \"p:1\"\nworker_separator = \"/\"\n",
        )
        .unwrap();
        assert_eq!(cfg.pool[0].worker_separator, "/");
    }

    #[test]
    fn worker_validation_uses_configured_separator() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "W".into();
        // Custom "/" separator: a dot in the worker is fine, a slash is not.
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p:1".into(),
            enabled: true,
            worker_id: "a.b".into(),
            wallet_address: String::new(),
            worker_separator: "/".into(),
            pass: String::new(),
        });
        assert!(cfg.validate_for_mining().is_ok());
        cfg.pool[0].worker_id = "a/b".into();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("'/'"), "{err}");
        // Default separator: dot still rejected.
        cfg.pool[0].worker_separator = ".".into();
        cfg.pool[0].worker_id = "a.b".into();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("'.'"), "{err}");
    }

    #[test]
    fn split_wallet_worker_keeps_pool_separators_verbatim() {
        assert_eq!(split_wallet_worker("WALLET"), ("WALLET", None));
        assert_eq!(
            split_wallet_worker("WALLET.Tari-universe"),
            ("WALLET", Some("Tari-universe"))
        );
        assert_eq!(
            split_wallet_worker("WALLET/Tari-universe"),
            ("WALLET", Some("Tari-universe"))
        );
        // A trailing separator is not a worker: the address parser should see it.
        assert_eq!(split_wallet_worker("WALLET."), ("WALLET.", None));
        // The last separator wins, so a dotted rig name survives.
        assert_eq!(split_wallet_worker("WALLET.a.b"), ("WALLET.a", Some("b")));
    }

    #[test]
    fn a_wallet_may_carry_its_worker_instead_of_worker_id() {
        let mut cfg = Config::default();
        // LuckyPool's separator, the shape Universe passes.
        cfg.mining.wallet_address = "WALLET.Tari-universe".into();
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p:1".into(),
            enabled: true,
            worker_id: String::new(),
            wallet_address: String::new(),
            worker_separator: ".".into(),
            pass: String::new(),
        });
        assert!(cfg.validate_for_mining().is_ok());
        // Kryptex's separator works the same way, which is the point.
        cfg.mining.wallet_address = "WALLET/Tari-universe".into();
        assert!(cfg.validate_for_mining().is_ok());
        assert_eq!(cfg.miner_identity(), "Tari-universe");

        // Naming the worker twice is rejected rather than sent to the pool.
        cfg.pool[0].worker_id = "rig2".into();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("names the worker twice"), "{err}");

        // A separator with nothing in front of it is a mistake, not a worker.
        cfg.pool[0].worker_id = String::new();
        cfg.mining.wallet_address = "/Tari-universe".into();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("only a worker"), "{err}");
    }

    #[test]
    fn hashrate_only_defaults_true_and_parses_from_toml() {
        let cfg: Config = toml::from_str("").unwrap();
        assert!(
            cfg.logging.hashrate_only,
            "hashrate-only is the shipped default"
        );
        let cfg: Config = toml::from_str("[logging]\nhashrate_only = false\n").unwrap();
        assert!(!cfg.logging.hashrate_only);
        let cfg: Config = toml::from_str("[logging]\nhashrate_only = true\n").unwrap();
        assert!(cfg.logging.hashrate_only);
    }

    #[test]
    fn cli_no_hashrate_only_flag_wins_over_file() {
        // Default is ON; the opt-out flag must turn it off for the run.
        let mut cfg = Config::default();
        assert!(cfg.logging.hashrate_only);
        let cli = Cli {
            no_hashrate_only: true,
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(!cfg.logging.hashrate_only);
        assert!(applied.contains(&"logging.hashrate_only"));

        // Flag absent → the file value is untouched (no spurious report).
        let mut cfg = Config::default();
        let cli = Cli { ..cli_none() };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(cfg.logging.hashrate_only);
        assert!(!applied.contains(&"logging.hashrate_only"));
    }

    #[test]
    fn hashrate_only_flags_conflict() {
        use clap::Parser;
        assert!(Cli::try_parse_from(["edgecase", "--hashrate-only"]).is_ok());
        assert!(Cli::try_parse_from(["edgecase", "--no-hashrate-only"]).is_ok());
        assert!(
            Cli::try_parse_from(["edgecase", "--hashrate-only", "--no-hashrate-only"]).is_err(),
            "--hashrate-only and --no-hashrate-only must be mutually exclusive"
        );
    }

    #[test]
    fn cli_hashrate_only_flag_wins_over_file() {
        // File says false, flag present → the flag must win.
        let mut cfg = Config::default();
        cfg.logging.hashrate_only = false;
        let cli = Cli {
            hashrate_only: true,
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(cfg.logging.hashrate_only);
        assert!(applied.contains(&"logging.hashrate_only"));

        // Flag absent → the file value is untouched (no spurious report).
        let mut cfg = Config::default();
        cfg.logging.hashrate_only = true;
        let cli = Cli { ..cli_none() };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert!(cfg.logging.hashrate_only);
        assert!(!applied.contains(&"logging.hashrate_only"));
    }

    #[test]
    fn pool_section_defaults_off_and_parses_from_toml() {
        // Absent [[pool]] → implicit solo chain (`node`.base_node), no
        // migration needed for old configs (the [pool] section key from the
        // single-pool era is simply dropped as unknown).
        let cfg: Config = toml::from_str("").unwrap();
        assert!(cfg.pool.is_empty());
        // Implicit solo chain points at `node`.base_node.
        let chain = cfg.work_sources();
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].work_source, "node");
        assert_eq!(chain[0].url, cfg.node.base_node);

        let cfg: Config = toml::from_str(
            "[[pool]]\nwork_source = \"stratum\"\nurl = \"taric29-ca.luckypool.io:3110\"\nworker_id = \"gpu0\"\npass = \"\"\n",
        )
        .unwrap();
        assert_eq!(cfg.pool.len(), 1);
        assert!(cfg.pool[0].work_source == "stratum");
        assert_eq!(cfg.pool[0].url, "taric29-ca.luckypool.io:3110");
        assert_eq!(cfg.pool[0].worker_id, "gpu0");
    }

    #[test]
    fn pool_mode_validation_rejects_bad_url_and_worker_separator() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "WALLET".to_string();
        cfg.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "taric29-ca.luckypool.io".to_string(), // no port → hard error
            ..Default::default()
        });
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("host:port"), "{err}");

        // Worker id containing the login separator would mis-split `<wallet>`.`<worker>`.
        cfg.pool[0].url = "h.example:3110".to_string();
        cfg.pool[0].worker_id = "a.b".to_string();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("separator"), "{err}");

        // Valid pool config passes (network key is not consulted in pool mode).
        cfg.pool[0].worker_id = "gpu0".to_string();
        cfg.node.network = "bogus-network".to_string();
        assert!(cfg.validate_for_mining().is_ok());
    }

    #[test]
    fn node_entry_with_empty_url_is_valid() {
        // An empty url on a `node` entry means "`node`.base_node", the driver
        // falls back at runtime (work.rs solo_driver), so validation must not
        // reject it: doing so would contradict both the PoolEntry.url docs and
        // that fallback.
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "WALLET".to_string();
        cfg.pool.push(crate::config::PoolEntry {
            work_source: "node".to_string(),
            url: String::new(),
            ..Default::default()
        });
        assert!(cfg.validate_for_mining().is_ok());
    }

    #[test]
    fn cli_pool_flags_override_file_values() {
        let mut cfg = Config::default();
        cfg.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "file.example:1234".to_string(),
            ..Default::default()
        });
        let cli = Cli {
            pool_url: Some("cli.example:3110".to_string()),
            worker_id: Some("rig-7".to_string()),
            pool_pass: Some("x".to_string()),
            ..cli_none()
        };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.pool[0].url, "cli.example:3110");
        assert_eq!(cfg.pool[0].worker_id, "rig-7");
        assert_eq!(cfg.pool[0].pass, "x");
        assert!(applied.contains(&"pool.url"));
        assert!(applied.contains(&"pool.worker_id"));
        assert!(applied.contains(&"pool.pass"));

        // Absent flags leave the file values untouched.
        let mut cfg = Config::default();
        cfg.pool.push(crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url: "file.example:1234".to_string(),
            ..Default::default()
        });
        let cli = Cli { ..cli_none() };
        let applied = cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.pool[0].url, "file.example:1234");
        assert!(!applied.iter().any(|k| k.starts_with("pool.")));
    }

    // ── resolve_solver_path (free function) ───────────────────────────────

    #[test]
    fn solver_path_absolute_is_unchanged() {
        let p = "/opt/edgecase/bin/c29_solver";
        assert_eq!(resolve_solver_path(p), p);
    }

    #[test]
    fn solver_path_tilde_expands_home() {
        // home_dir() is set in every test environment ($HOME on Unix,
        // %USERPROFILE% on Windows); the expansion must not touch anything
        // else. (The test does not mutate it, that would race other tests.)
        let home = crate::platform::home_dir().expect("home dir set in test env");
        assert_eq!(
            resolve_solver_path("~/bin/c29_solver"),
            format!("{home}/bin/c29_solver")
        );
    }

    #[test]
    fn solver_path_relative_falls_back_when_exe_dir_has_no_candidate() {
        // In the test harness current_exe() is target/debug/deps/edgecase-<hash>,
        // whose parent has no bin/c29_solver, so a relative path must come
        // back unchanged (CWD-relative), which is exactly what the repo dev
        // layout relies on.
        assert_eq!(resolve_solver_path("bin/c29_solver"), "bin/c29_solver");
    }

    #[test]
    fn solver_path_tarball_layout_resolves_next_to_exe() {
        let root = std::env::temp_dir().join(format!("ec-tarball-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::write(root.join("bin/c29_solver"), b"fake").unwrap();
        // exe dir with the solver next to it wins over everything else.
        assert_eq!(
            resolve_relative_against(Path::new("bin/c29_solver"), Some(&root)),
            root.join("bin/c29_solver").to_string_lossy().into_owned()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn solver_path_cargo_layout_resolves_two_levels_up() {
        // Source-build layout: exe in <repo>/target/release, solvers in
        // <repo>/bin (build.sh output). Must resolve even when CWD has no
        // bin/, use a probe name that can't exist at the harness CWD.
        let repo = std::env::temp_dir().join(format!("ec-cargo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(repo.join("target/release")).unwrap();
        std::fs::create_dir_all(repo.join("bin")).unwrap();
        std::fs::write(repo.join("bin/c29_solver_probe"), b"fake").unwrap();

        let exe_dir = repo.join("target/release");
        // The resolved path carries `..` segments (unnormalized join),
        // compare via canonicalize, which also proves it points at the file.
        let resolved = resolve_relative_against(Path::new("bin/c29_solver_probe"), Some(&exe_dir));
        assert_eq!(
            std::fs::canonicalize(&resolved).unwrap(),
            std::fs::canonicalize(repo.join("bin/c29_solver_probe")).unwrap()
        );
        // Same layout one level deeper (target/debug/deps-style) must not
        // match two levels up, the probe is three levels down there.
        let deep = exe_dir.join("deps");
        std::fs::create_dir_all(&deep).unwrap();
        assert_eq!(
            resolve_relative_against(Path::new("bin/c29_solver_probe"), Some(&deep)),
            "bin/c29_solver_probe"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn solver_path_no_exe_dir_keeps_cwd_semantics() {
        // Unresolvable exe location: CWD candidate wins if present, else the
        // path comes back unchanged (spawn error will surface it).
        assert_eq!(
            resolve_relative_against(Path::new("bin/c29_solver"), None),
            "bin/c29_solver"
        );
    }

    #[test]
    fn config_load_resolves_relative_solver_path() {
        // A config file with a relative solver.path must come out of load()
        // already resolved (absolute or CWD-fallback), never left bare.
        let dir = std::env::temp_dir().join(format!("ec-load-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        std::fs::write(&cfg_path, "[solver]\npath = \"bin/c29_solver\"\n").unwrap();

        match Config::load(cfg_path.to_str().unwrap()) {
            ConfigLoad::Loaded(c) => {
                // Either resolved against the exe dir (if a candidate exists
                // there, it doesn't in the test harness) or left CWD-relative.
                assert!(!c.solver.path.is_empty());
            }
            other => panic!("expected Loaded, got {other:?}"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pool_chain_parses_and_validates() {
        let toml = r#"
[[pool]]
work_source = "node"
url = "http://127.0.0.1:18142"

[[pool]]
work_source = "stratum"
url = "taric29-ca.luckypool.io:3110"
worker_id = "rig1"
pass = ""

[[pool]]
work_source = "stratum"
url = "backup.example.com:3333"
enabled = false
"#;
        let mut cfg: Config = toml::from_str(toml).unwrap();
        assert_eq!(cfg.pool.len(), 3);
        let chain = cfg.work_sources();
        assert_eq!(chain.len(), 3); // list present → used as-is
        assert_eq!(chain[0].work_source, "node");
        assert_eq!(chain[1].work_source, "stratum");
        assert!(!chain[2].enabled);
        assert!(
            cfg.work_sources()
                .iter()
                .any(|p| p.enabled && p.work_source == "stratum")
        );
        cfg.mining.wallet_address = "W".into(); // validate_for_mining requires it
        cfg.validate_for_mining().unwrap();
    }

    #[test]
    fn unknown_work_source_is_rejected() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "W".into();
        cfg.pool.push(PoolEntry {
            work_source: "grpc2".into(),
            ..Default::default()
        });
        cfg.pool[0].url = "x".into();
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("use \"node\" or \"stratum\""), "{err}");
    }

    #[test]
    fn validation_errors_use_original_pool_indices() {
        // The error loop iterates over the original list, so with entry 0
        // disabled and entry 1 enabled-but-bad, the message says pools[1],
        // pointing the operator at the faulty entry.
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "W".into();
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p0:3333".into(),
            worker_id: "ok0".into(),
            enabled: false,
            ..Default::default()
        });
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "p1:3333".into(),
            worker_id: "a.b".into(),
            enabled: true,
            ..Default::default()
        });
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("pools[1].worker_id"), "{err}");
    }

    #[test]
    fn all_disabled_chain_is_an_error() {
        let mut cfg = Config::default();
        cfg.mining.wallet_address = "W".into();
        cfg.pool.push(PoolEntry {
            work_source: "node".into(),
            url: "http://n:1".into(),
            enabled: false,
            ..Default::default()
        });
        let err = cfg.validate_for_mining().unwrap_err();
        assert!(err.contains("no enabled work sources"), "{err}");
    }

    #[test]
    fn cli_pool_flags_target_first_stratum_entry() {
        let mut cfg = Config::default();
        cfg.pool.push(PoolEntry {
            work_source: "node".into(),
            url: "http://n:1".into(),
            ..Default::default()
        });
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "first:3333".into(),
            worker_id: "w1".into(),
            ..Default::default()
        });
        cfg.pool.push(PoolEntry {
            work_source: "stratum".into(),
            url: "second:3333".into(),
            ..Default::default()
        });
        let cli = Cli {
            pool_url: Some("overridden:9999".into()),
            worker_id: Some("rigx".into()),
            pool_pass: Some("pw".into()),
            ..cli_none()
        };
        cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.pool[1].url, "overridden:9999");
        assert_eq!(cfg.pool[1].worker_id, "rigx");
        assert_eq!(cfg.pool[1].pass, "pw");
        assert_eq!(cfg.pool[2].url, "second:3333"); // untouched
    }

    #[test]
    fn cli_pool_url_creates_stratum_entry_when_absent() {
        let mut cfg = Config::default(); // empty chain (implicit solo)
        let cli = Cli {
            pool_url: Some("solo-flag:3333".into()),
            ..cli_none()
        };
        cli.apply_overrides(&mut cfg).unwrap();
        assert_eq!(cfg.pool.len(), 1);
        assert_eq!(cfg.pool[0].work_source, "stratum");
        assert_eq!(cfg.pool[0].url, "solo-flag:3333");
        assert!(
            cfg.work_sources()
                .iter()
                .any(|p| p.enabled && p.work_source == "stratum")
        );
    }

    #[test]
    fn per_arch_tuning_hint_covers_only_tuned_archs() {
        // sm_86's flag file is intentionally empty: fatbin is lossless there.
        assert!(per_arch_tuning_hint(86).is_none());
        // Tuned archs name their gain so the startup hint is actionable.
        // (Only the baseline-TU behavior defaults survive the
        // vendored-tree removal, the vendored kernel tuning died with it.)
        let h89 = per_arch_tuning_hint(89).expect("sm_89 has C29_CONTEXTS_DEFAULT");
        assert!(h89.contains("C29_CONTEXTS_DEFAULT"));
        let h120 = per_arch_tuning_hint(120).expect("sm_120 has the same defaults");
        assert!(h120.contains("C29_CONTEXTS_DEFAULT"));
        // Unknown/future archs: no tuned build exists, stay quiet.
        assert!(per_arch_tuning_hint(90).is_none());
    }

    #[test]
    fn arch_tag_binary_stems_match_build_sh_output() {
        use super::ArchTag;
        assert_eq!(ArchTag::Sm(86).binary_stem(), "c29_solver_sm_86");
        assert_eq!(ArchTag::Sm(120).binary_stem(), "c29_solver_sm_120");
        // build.sh hip gfxNNN emits bin/c29_solver_gfxNNN; the stem must match.
        assert_eq!(
            ArchTag::Gfx("gfx1100".into()).binary_stem(),
            "c29_solver_gfx1100"
        );
    }

    #[test]
    fn arch_tag_describe_and_build_cmd() {
        use super::ArchTag;
        let sm = ArchTag::Sm(89);
        assert_eq!(sm.describe(), "sm_89");
        assert!(sm.build_cmd().contains("sm_89"));
        let gfx = ArchTag::Gfx("gfx1100".into());
        assert_eq!(gfx.describe(), "gfx1100");
        // The hint must point at the hip build path, not a CUDA one.
        assert!(gfx.build_cmd().contains("hip gfx1100"));
    }

    #[test]
    fn arch_tag_tuning_hint_gfx_is_actionable() {
        use super::ArchTag;
        // gfx1100 ships per-arch defaults (wave32 geometry, contexts): the
        // missing-build hint must fire for it, unlike sm_86.
        assert!(ArchTag::Gfx("gfx1100".into()).tuning_hint().is_some());
        assert!(ArchTag::Sm(86).tuning_hint().is_none());
    }

    #[test]
    fn pool_entry_debug_redacts_password() {
        // The hot-reload log line dumps the replaced pool chain with `?prev`;
        // a derived Debug leaked every pool password. Never regress this.
        let e = PoolEntry {
            work_source: "stratum".into(),
            url: "pool.example:3110".into(),
            enabled: true,
            worker_id: "rig1".into(),
            wallet_address: String::new(),
            worker_separator: ".".into(),
            pass: "hunter2".into(),
        };
        let s = format!("{e:?}");
        assert!(!s.contains("hunter2"), "{s}");
        assert!(s.contains("[REDACTED]"), "{s}");

        let empty = PoolEntry {
            pass: String::new(),
            ..e
        };
        assert!(!format!("{empty:?}").contains("[REDACTED]"));
    }

    #[test]
    fn donation_percent_means_percent_of_mining_units() {
        // Parity claim, as a property: N% opens roughly N in 100 units, so
        // `--donation-percent 1` means 1% of time, the same as xmrig's
        // `--donate-level 1`, not 1% of hashes.
        for pct in [1.0_f64, 2.0, 5.0, 10.0] {
            let c = Config {
                donations: donation_cfg(pct),
                ..Default::default()
            };
            let n = 10_000u64;
            let donated = (0..n)
                .filter(|&r| c.effective_donations(0, r).is_some())
                .count();
            let observed = donated as f64 / n as f64 * 100.0;
            assert!(
                (observed - pct).abs() < 0.15,
                "percent {pct} donated {observed:.3}% over {n} units"
            );
        }
        for pct in [0.0_f64, -1.0, 1000.0] {
            let c = Config {
                donations: donation_cfg(pct),
                ..Default::default()
            };
            assert!(c.effective_donations(0, 0).is_none(), "pct {pct}");
        }
    }
}
