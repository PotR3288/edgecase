// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Onboarding for edgecase: `--check` self-test and `--wizard` first-run config.
//
// The check/wizard framework (report rendering, prompt helpers, atomic config
// write) lives in nexus::onboard; this module supplies edgecase's specific
// checks (NVIDIA driver + GPUs, CUDA solver binary, base-node/pool endpoints)
// and the question list for writing a first config.toml.

use nexus::onboard::{self, Check, Report};
use nexus::wallet::{Network, PayoutCoin};
use std::io::BufRead;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use crate::config::Config;

/// Is an existing file runnable? Unix: any execute bit set. Windows has no
/// mode bits, a file with an executable suffix runs, anything else does not.
/// (Parameters are underscore-prefixed because each target uses only one.)
fn is_executable_file(_meta: &std::fs::Metadata, _path: &str) -> bool {
    #[cfg(unix)]
    {
        _meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(windows)]
    {
        let p = _path.to_ascii_lowercase();
        p.ends_with(".exe") || p.ends_with(".bat") || p.ends_with(".cmd")
    }
}

/// Run every edgecase check against `config` and return the report.
pub fn run_check(config: &Config) -> Report {
    let mut r = Report::new("edgecase pre-flight check");

    // ── Config sanity (the same rules the miner enforces at startup) ────────
    if let Err(e) = config.validate_for_mining() {
        r.push(Check::fail(
            "config",
            format!("configuration is not runnable: {e}"),
            "Fix the key named above, or run --wizard to write a fresh config.",
        ));
        // Everything below reads the config too, bail out here so the report
        // stays honest instead of second-guessing an invalid one.
        return r;
    }
    r.push(Check::pass(
        "config",
        format!(
            "{} enabled work source(s), network '{}', {} GPU device(s) configured",
            config.work_sources().iter().filter(|p| p.enabled).count(),
            config.node.network,
            config.solver.active_devices().len()
        ),
    ));

    // ── NVIDIA driver + GPUs (the CUDA solver cannot run without them) ──────
    match nvidia_gpus() {
        Ok(gpus) if gpus.is_empty() => r.push(Check::fail(
            "NVIDIA driver",
            "nvidia-smi ran but reported no GPUs",
            "The card may not be powered/ seated, or the driver is installed without the kernel module loaded. Run `nvidia-smi` yourself and follow its error.",
        )),
        Ok(gpus) => r.push(Check::pass(
            "NVIDIA driver",
            format!("{} GPU(s) detected via nvidia-smi: {}", gpus.len(), gpus.join(", ")),
        )),
        Err(_) => r.push(Check::fail(
            "NVIDIA driver",
            "nvidia-smi not found; the CUDA solver needs an NVIDIA driver",
            "Install the driver for your card (e.g. `sudo apt install nvidia-driver-570` on Ubuntu) and reboot, then re-run --check.",
        )),
    }

    // ── CUDA solver binary present + executable? ────────────────────────────
    let solver = crate::config::resolve_solver_path(&config.solver.path);
    match std::fs::metadata(&solver) {
        Ok(m) if m.is_file() && is_executable_file(&m, &solver) => r.push(Check::pass(
            "CUDA solver",
            format!("solver binary found at {solver}"),
        )),
        Ok(_) => {
            let hint = if cfg!(unix) {
                format!("chmod +x {solver}")
            } else {
                "Windows runs .exe files directly; point solver.path at c29_solver.exe".to_string()
            };
            r.push(Check::fail(
                "CUDA solver",
                format!("{solver} exists but is not executable"),
                hint,
            ));
        }
        Err(_) => r.push(Check::fail(
            "CUDA solver",
            format!("solver binary not found at {solver}"),
            "Reinstall from the release tarball (it ships bin/c29_solver), or build one with ./build.sh and set solver.path.",
        )),
    }

    // ── Endpoints: pool chain (empty list = solo via [node].base_node) ──────
    let sources = config.work_sources();
    let enabled: Vec<&crate::config::PoolEntry> = sources.iter().filter(|p| p.enabled).collect();
    for (i, p) in enabled.iter().enumerate() {
        let (name, note, default_port) = if p.work_source == "stratum" {
            ("stratum pool", "stratum protocol", 3333u16)
        } else {
            ("base node gRPC", "the Tari gRPC service", 18142u16)
        };
        let name = if i == 0 {
            name.to_string()
        } else {
            format!("{name} (failover)")
        };
        // A node entry with an empty url defers to [node].base_node.
        let endpoint = if p.url.trim().is_empty() {
            config.node.base_node.clone()
        } else {
            p.url.clone()
        };
        r.push(onboard::endpoint_check(
            &name,
            &endpoint,
            default_port,
            note,
        ));
    }

    // ── Wallet: where the rewards go ────────────────────────────────────────
    if config.mining.wallet_address.trim().is_empty() {
        r.push(Check::fail(
            "wallet",
            "mining.wallet_address is empty; solved blocks would pay nobody",
            "Set your base58 wallet address in config.toml (or re-run --wizard).",
        ));
    } else {
        // The address is the one config value a typo turns into a silent
        // loss, so decode it. The network comes from the node config: a solo
        // miner on esmeralda pays esmeralda addresses.
        let verdict = nexus::wallet::check_address(
            &config.mining.wallet_address,
            PayoutCoin::Tari(expected_network(config)),
        );
        if verdict.is_valid() {
            r.push(Check::pass(
                "wallet",
                format!(
                    "payout wallet set ({}…) and {}",
                    short_wallet(&config.mining.wallet_address),
                    verdict.detail()
                ),
            ));
        } else {
            r.push(Check::warn("wallet", verdict.detail(), verdict.hint()));
        }
    }

    r
}

/// The Tari network this config mines on, from `[node] network`.
fn expected_network(config: &Config) -> Network {
    Network::from_name(&config.node.network).unwrap_or(Network::MainNet)
}

/// The first few characters of an address, cut on a character boundary so an
/// emoji-form address cannot panic the check.
fn short_wallet(wallet: &str) -> String {
    wallet.chars().take(12).collect()
}

/// Enumerate GPUs via nvidia-smi (best-effort; empty vec when it runs but
/// lists nothing, Err when the binary is missing or fails).
fn nvidia_gpus() -> Result<Vec<String>, ()> {
    let out = std::process::Command::new("nvidia-smi").arg("-L").output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            Ok(text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.trim().to_string())
                .collect())
        }
        _ => Err(()),
    }
}

/// Say so when the wizard's payout address does not decode as a Tari address
/// for this rig's network. It never re-asks and never stops the wizard: the
/// pool or node decides at login, and the file is easy to fix later.
fn note_wallet_verdict(config: &Config) {
    let verdict = nexus::wallet::check_address(
        &config.mining.wallet_address,
        PayoutCoin::Tari(expected_network(config)),
    );
    if verdict.is_valid() {
        return;
    }
    println!("\nNote: this address does not check out for this rig:");
    println!("  {}", verdict.detail());
    println!("  {}", verdict.hint());
    println!("Mining still starts; the pool or node decides whether it accepts the address.");
}

/// Interactive first-run config: asks only what a beginner cannot guess,
/// fills everything else from `Config::default()`, writes `path` atomically,
/// and refuses to clobber an existing file.
pub fn run_wizard(reader: &mut dyn BufRead, path: &str) -> Result<(), String> {
    let cfg_path = std::path::Path::new(path);
    if cfg_path.exists() {
        return Err(format!(
            "{} already exists; the wizard never overwrites a live config.\nDelete it first if you truly want to start over.",
            cfg_path.display()
        ));
    }

    println!("edgecase first-run setup");
    println!("------------------------");
    println!("This writes {path} with the settings a new miner needs;");
    println!("everything else keeps safe defaults. Press Enter to accept a default.\n");

    let mode = onboard::ask_with(
        reader,
        "How do you mine? [1] solo via a Tari base node you run, [2] via a mining pool (stratum)",
        "2",
    );
    let mut config = Config::default();
    // The wallet is the one answer edgecase cannot produce for the user, so
    // name its shape and the usual sources before asking.
    println!(
        "A payout address is a Tari address: a long base58 string starting\n\
         with 1 (f on esmeralda), or a tari: URI. Tari Universe includes a\n\
         wallet, and an exchange that lists XTM can withdraw to one."
    );
    config.mining.wallet_address =
        onboard::ask_required(reader, "Your payout wallet address (base58)");
    // One rig name, two destinations (xtminer parity): the stratum worker
    // part of the pool login (<wallet>.<worker>) AND the notification
    // identity. Written to both so pool stats pages and notifications agree.
    let rig_name = onboard::ask_with(
        reader,
        "Rig name (shown on pool stats pages, used as the pool worker name)",
        "Edgecase",
    );
    config.mining.miner_id = rig_name.clone();

    if mode.trim() == "1" {
        config.node.base_node = onboard::ask_with(
            reader,
            "Base node gRPC address (grpc on the node, e.g. http://192.168.1.10:18142)",
            "http://127.0.0.1:18142",
        );
        config.node.network = onboard::ask_with(
            reader,
            "Network mainnet|esmeralda|stagenet|nextnet (must match the node)",
            "mainnet",
        );
    } else {
        // Pool mode: fill the [[pool]] chain entry; [node] stays at defaults
        // except the network, which is stated here because a pool rig mines
        // mainnet and the wallet is checked against it. The rig name from
        // above is the worker part of the login string.
        config.node.network = "mainnet".to_string();
        // Default is a live mainnet C29 pool (LuckyPool's lproute front), so
        // Enter alone gets work; only the wallet is personal. The rest of the
        // entry comes from the schema default, which is what keeps the login
        // separator right: LuckyPool needs "WALLET.worker", and an empty
        // separator hands the pool "WALLETworker", which it rejects as a bad
        // address.
        let url = onboard::ask_with(reader, "Pool endpoint host:port", "ca.lproute.com:3111");
        let pass = onboard::ask_with(reader, "Pool password (empty works on most C29 pools)", "");
        config.pool = vec![crate::config::PoolEntry {
            work_source: "stratum".to_string(),
            url,
            enabled: true,
            worker_id: rig_name,
            pass,
            ..Default::default()
        }];
    }

    // Warn once about an address that does not decode for this rig, then carry
    // on. Checked after the network question so the note names the network
    // that will actually be mined.
    note_wallet_verdict(&config);

    // Serialize the full config, the wizard output is the same schema the
    // miner loads, so `edgecase --check` can immediately validate it.
    let toml_text =
        toml::to_string_pretty(&config).map_err(|e| format!("failed to serialize config: {e}"))?;
    onboard::write_config_atomic(cfg_path, &toml_text)?;

    println!("\nWrote {path}.");
    println!("Next: run  edgecase --check  to verify the GPUs, driver and endpoint are ready.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ConfigLoad;

    #[test]
    fn check_fails_without_nvidia_or_solver_but_reports_config_first() {
        let mut c = Config::default();
        c.mining.wallet_address = "tari:abcdef".to_string();
        // Force the solver to an impossible path so the test does not depend
        // on the dev tree layout.
        c.solver.path = "/nonexistent/c29_solver".to_string();
        let r = run_check(&c);
        let text = r.render();
        // On this dev box nvidia-smi may or may not exist; the solver check
        // must fail either way, and the endpoint check (loopback gRPC that
        // nothing listens on here) must fail.
        assert!(text.contains("CUDA solver"));
        assert!(r.failures() >= 1);
    }

    #[test]
    fn wallet_row_decodes_the_address_on_the_rigs_network() {
        // The address is the one value a typo turns into a silent loss, so the
        // row decodes it. A pool rig is on mainnet by default; a solo node on
        // esmeralda pays esmeralda addresses, so a mainnet one there is the
        // warning.
        let mut c = Config::default();
        c.solver.path = "/nonexistent/c29_solver".to_string();
        // A pool rig is on mainnet, which is also the config default.
        assert_eq!(c.node.network, "mainnet");
        c.mining.wallet_address = nexus::donation::DEVELOPERS_ADDRESS.to_string();
        let r = run_check(&c);
        let wallet = r
            .checks
            .iter()
            .find(|k| k.name == "wallet")
            .expect("wallet row");
        assert_eq!(
            wallet.status,
            nexus::onboard::Status::Pass,
            "detail: {}",
            wallet.detail
        );

        // A solo node on esmeralda pays esmeralda addresses, so the same
        // mainnet address is the warning there.
        c.node.network = "esmeralda".to_string();
        let r = run_check(&c);
        let wallet = r
            .checks
            .iter()
            .find(|k| k.name == "wallet")
            .expect("wallet row");
        assert_eq!(wallet.status, nexus::onboard::Status::Warn);
        assert!(
            wallet.detail.contains("esmeralda"),
            "detail: {}",
            wallet.detail
        );

        // A one-character edit is the mistake the checksum exists for.
        let address = nexus::donation::DEVELOPERS_ADDRESS;
        c.node.network = "mainnet".to_string();
        c.mining.wallet_address = format!("{}{}", &address[..40], &address[41..]);
        let r = run_check(&c);
        let wallet = r
            .checks
            .iter()
            .find(|k| k.name == "wallet")
            .expect("wallet row");
        assert_eq!(wallet.status, nexus::onboard::Status::Warn);
        assert!(
            wallet.detail.contains("checksum"),
            "detail: {}",
            wallet.detail
        );

        c.mining.wallet_address = address.to_string();
        let r = run_check(&c);
        let wallet = r
            .checks
            .iter()
            .find(|k| k.name == "wallet")
            .expect("wallet row");
        assert_eq!(wallet.status, nexus::onboard::Status::Pass);
        assert!(
            wallet.detail.contains("mainnet"),
            "detail: {}",
            wallet.detail
        );
    }

    #[test]
    fn check_rejects_empty_wallet() {
        let mut c = Config::default();
        c.mining.wallet_address = String::new();
        let r = run_check(&c);
        // validate_for_mining catches the empty wallet first and run_check
        // short-circuits on it, the failure must name the wallet either way.
        let text = r.render();
        assert!(text.contains("wallet"));
        assert_eq!(r.failures(), 1);
    }

    #[test]
    fn wizard_writes_parseable_config_and_refuses_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let path_s = path.to_str().unwrap().to_string();

        // Pool mode: wallet, rig name (worker), pool endpoint, password.
        let input = b"2\ntari:wallet123\nMyRig\npool.example.com:3333\n\n";
        run_wizard(&mut &input[..], &path_s).expect("wizard should succeed");

        let cfg = match Config::load(&path_s) {
            ConfigLoad::Loaded(c) => c,
            other => panic!("wizard output did not parse: {other:?}"),
        };
        assert_eq!(cfg.mining.wallet_address, "tari:wallet123");
        assert_eq!(cfg.pool.len(), 1);
        assert_eq!(cfg.pool[0].work_source, "stratum");
        assert_eq!(cfg.pool[0].url, "pool.example.com:3333");
        assert_eq!(cfg.pool[0].worker_id, "MyRig");
        // The login separator has to survive the wizard: an empty one sends
        // WALLETworker, which LuckyPool rejects as a bad address.
        assert_eq!(cfg.pool[0].worker_separator, ".");
        // The rig name feeds both identities (xtminer parity).
        assert_eq!(cfg.mining.miner_id, "MyRig");

        let err = run_wizard(&mut &b"2\n"[..], &path_s).unwrap_err();
        assert!(err.contains("already exists"));
    }

    #[test]
    fn wizard_pool_mode_defaults_to_a_live_pool() {
        // Enter through the pool questions must land on a real endpoint with a
        // login string LuckyPool parses: the wallet is the only answer the
        // user has to supply.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let path_s = path.to_str().unwrap().to_string();
        let input = b"2\ntari:wallet123\n\n\n\n";
        run_wizard(&mut &input[..], &path_s).expect("wizard should succeed");

        let cfg = match Config::load(&path_s) {
            ConfigLoad::Loaded(c) => c,
            other => panic!("wizard output did not parse: {other:?}"),
        };
        assert_eq!(cfg.pool[0].url, "ca.lproute.com:3111");
        assert_eq!(cfg.pool[0].worker_separator, ".");
        assert_eq!(cfg.node.network, "mainnet");
    }

    #[test]
    fn wizard_solo_mode_sets_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let input = b"1\ntari:solo\nRigOne\nhttp://10.0.0.5:18142\nmainnet\n";
        run_wizard(&mut &input[..], path.to_str().unwrap()).unwrap();
        let cfg = match Config::load(path.to_str().unwrap()) {
            ConfigLoad::Loaded(c) => c,
            other => panic!("did not parse: {other:?}"),
        };
        assert_eq!(cfg.node.base_node, "http://10.0.0.5:18142");
        assert_eq!(cfg.node.network, "mainnet");
        assert_eq!(cfg.mining.miner_id, "RigOne");
        // Solo mode: no explicit [[pool]] entries (implicit bare-solo chain).
        assert!(cfg.pool.is_empty());
    }
}
