// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// Work source + mining loop: pull templates from a Tari base node over gRPC,
// generate coinbases (tari_transaction_components), compute the pre-PoW mining
// hash locally (bit-exact reimpl, see `mining_hash` below), drive the external
// CUDA solver, and submit found blocks.
//
// Pattern follows the fork's own minotari_miner (run_miner.rs), which has no
// Cuckaroo backend, this is that flow with a GPU C29 solver in place of the
// RandomX/Sha3x threads.
//
// Live-config integration: every cycle reads its inputs from the shared
// ArcSwap config, so hot-reloaded values (ntrims, wallet_address,
// coinbase_extra) take effect on the next template without a restart.

use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// The gRPC types + client come from the vendored-proto
// module (src/grpc_client.rs), not minotari_app_grpc; the generated message
// types are field-for-field identical to upstream's because both are generated
// from the same .proto files. The remaining Tari surface is coinbase crypto +
// consensus constants from tari_transaction_components; the wallet parse,
// output/kernel conversions and mining hash below are local code.
use crate::grpc_client as grpc;
use borsh::ser::BorshSerialize;
use tari_common_types::tari_address::TariAddress;
use tari_transaction_components::{
    MicroMinotari,
    consensus::{ConsensusManager, DomainSeparatedConsensusHasher},
    generate_coinbase,
    key_manager::KeyManager,
    transaction_components::{
        CoinBaseExtra, RangeProofType, TransactionKernel, TransactionOutput,
        memo_field::{MemoField, TxType},
    },
};
// ByteArray trait: byte-array accessors (as_bytes/to_vec) on the commitment /
// public-key types in the local conversions below.
use tari_utilities::ByteArray;
use tracing::{debug, error, info, warn};

use crate::config_watch::SharedConfig;
use crate::metrics::Metrics;
use crate::notifications::{Dispatcher, Event};
use nexus::work_source::WorkSourceEntry as _;

/// Re-check the tip this often while a solver subprocess runs; if it moved,
/// the template is stale and mining restarts with fresh work.
const TIP_CHECK_INTERVAL: Duration = Duration::from_secs(60);
/// Consecutive failed cycles before the node counts as lost (one notification
/// per outage episode, not one per retry).
const NODE_LOST_THRESHOLD: u32 = 3;

/// One-shot probe: fetch a Cuckaroo template to prove the full RPC path works.
pub async fn probe_template(client: &mut grpc::BaseNodeClient) -> anyhow::Result<u64> {
    let resp = client
        .get_new_block_template(cuckaroo_request())
        .await?
        .into_inner();
    let t = resp
        .new_block_template
        .ok_or_else(|| anyhow::anyhow!("empty template"))?;
    Ok(t.header.as_ref().map(|h| h.height).unwrap_or(0))
}

fn cuckaroo_request() -> grpc::NewBlockTemplateRequest {
    grpc::NewBlockTemplateRequest {
        algo: Some(grpc::PowAlgo {
            pow_algo: i32::from(grpc::pow_algo::PowAlgos::Cuckaroo),
        }),
        max_weight: 0,
    }
}

struct Work {
    block: grpc::Block,
    target_difficulty: u64,
    mining_hash_hex: String,
    height: u64,
}

/// GetNewBlockTemplate -> coinbase -> GetNewBlock (MMR assembly) -> compute the
/// pre-PoW mining hash from the assembled header. The mining hash excludes
/// nonce and pow_data, so it is constant for every attempt on this template.
/// Wallet address + coinbase extra are read live per call (hot-reloadable).
async fn fetch_work(
    client: &mut grpc::BaseNodeClient,
    key_manager: &KeyManager,
    cfg_snapshot: &crate::config::Config,
    consensus_manager: &ConsensusManager,
    wallet: &str,
) -> anyhow::Result<Work> {
    let network =
        crate::config::parse_network(&cfg_snapshot.node.network).map_err(|e| anyhow::anyhow!(e))?;
    // Solo mode pays the wallet directly, so the worker a pool-shaped string may carry
    // (`<wallet>.<worker>`) is not part of the address; pool mode never reaches here.
    let (wallet_body, _worker) = crate::config::split_wallet_worker(wallet);
    let wallet_address = parse_wallet_address(wallet_body, network)?;

    let template_response = client
        .get_new_block_template(cuckaroo_request())
        .await?
        .into_inner();
    let mut block_template = template_response
        .new_block_template
        .ok_or_else(|| anyhow::anyhow!("empty new_block_template"))?;
    let height = block_template
        .header
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("empty header"))?
        .height;

    let miner_data = template_response
        .miner_data
        .ok_or_else(|| anyhow::anyhow!("empty miner_data"))?;
    let fee = MicroMinotari::from(miner_data.total_fees);
    let reward = MicroMinotari::from(miner_data.reward);

    debug!(height, %wallet_address, "generating coinbase");
    // Donation override: height is the solo-mode rotation counter. A donation
    // due for this template replaces the coinbase recipient entirely (spec:
    // time-share, no per-block split).
    let wallet_address = match cfg_snapshot.effective_donations(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        height,
    ) {
        Some(donation) => parse_wallet_address(&donation, network)?,
        None => wallet_address,
    };
    let (coinbase_output, coinbase_kernel) = generate_coinbase(
        fee,
        reward,
        height,
        &CoinBaseExtra::try_from(cfg_snapshot.mining.coinbase_extra.as_bytes().to_vec())
            .map_err(|e| anyhow::anyhow!(e))?,
        key_manager,
        &wallet_address,
        true,
        consensus_manager.consensus_constants(height),
        RangeProofType::RevealedValue,
        MemoField::open_unchecked(vec![], TxType::Coinbase),
    )?;

    let body = block_template
        .body
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("empty body"))?;
    body.outputs
        .push(grpc_output_with_payref(coinbase_output).map_err(|e| anyhow::anyhow!(e))?);
    body.kernels.push(coinbase_kernel.into());

    let target_difficulty = miner_data.target_difficulty;

    debug!(height, "assembling MMR roots via GetNewBlock");
    let block_result = client.get_new_block(block_template).await?.into_inner();
    let block = block_result
        .block
        .ok_or_else(|| anyhow::anyhow!("empty block"))?;

    // Compute the pre-PoW mining hash exactly as the node will (domain-separated
    // BLAKE2b over header fields, excluding nonce and pow_data), local reimpl;
    // bit-exactness was checked against upstream captures by the oracle harness,
    // which lives outside this tree.
    let grpc_header = block
        .header
        .clone()
        .ok_or_else(|| anyhow::anyhow!("block has no header"))?;
    let mining_hash =
        mining_hash(&grpc_header, network.as_byte()).map_err(|e| anyhow::anyhow!(e))?;

    Ok(Work {
        block,
        target_difficulty,
        mining_hash_hex: hex::encode(mining_hash.as_slice()),
        height,
    })
}

/// Local copy of `minotari_app_grpc::conversions::transaction_output::grpc_output_with_payref`
/// (tari-project/tari @ v6.1.0-pre.1), the one conversion edgecase needs from
/// that crate, kept here instead of adding it to `dependencies`. Field-for-
/// field identical to upstream EXCEPT two documented divergences:
/// - The `block_hash` parameter is dropped: edgecase always passed `None`, so
///   `payment_reference` is unconditionally empty (upstream only populates it
///   when a block hash is available).
/// - `sidechain_feature`: upstream maps this via `From<&SideChainFeature>`, a
///   deep nested conversion tree. Coinbase outputs from `generate_coinbase`
///   never carry one, so instead of porting that tree this fails loudly if the
///   invariant ever breaks (wrong bytes on the wire are worse than an error).
///
/// Byte-for-byte equality with upstream for every input edgecase can produce
/// was checked against upstream captures by the oracle harness, which lives
/// outside this tree.
fn grpc_output_with_payref(output: TransactionOutput) -> Result<grpc::TransactionOutput, String> {
    let output_hash = output.hash();
    if output.features.sidechain_feature.is_some() {
        return Err(
            "sidechain outputs are not supported by the local coinbase conversion".to_string(),
        );
    }
    let mut covenant = Vec::new();
    BorshSerialize::serialize(&output.covenant, &mut covenant).map_err(|err| err.to_string())?;
    let range_proof = output.proof.map(|proof| grpc::RangeProof {
        proof_bytes: proof.to_vec(),
    });
    Ok(grpc::TransactionOutput {
        hash: output_hash.to_vec(),
        // Inlined from upstream's From<OutputFeatures> for grpc::OutputFeatures
        // (conversions/output_features.rs), same field mapping, sidechain
        // pinned to None by the guard above.
        features: Some(grpc::OutputFeatures {
            version: output.features.version as u32,
            output_type: u32::from(output.features.output_type.as_byte()),
            maturity: output.features.maturity,
            coinbase_extra: output.features.coinbase_extra.to_vec(),
            sidechain_feature: None,
            range_proof_type: u32::from(output.features.range_proof_type.as_byte()),
        }),
        commitment: Vec::from(output.commitment.as_bytes()),
        range_proof,
        script: output.script.to_bytes(),
        sender_offset_public_key: output.sender_offset_public_key.as_bytes().to_vec(),
        metadata_signature: Some(grpc::ComAndPubSignature {
            ephemeral_commitment: Vec::from(
                output.metadata_signature.ephemeral_commitment().as_bytes(),
            ),
            ephemeral_pubkey: Vec::from(output.metadata_signature.ephemeral_pubkey().as_bytes()),
            u_a: Vec::from(output.metadata_signature.u_a().as_bytes()),
            u_x: Vec::from(output.metadata_signature.u_x().as_bytes()),
            u_y: Vec::from(output.metadata_signature.u_y().as_bytes()),
        }),
        covenant,
        version: output.version as u32,
        encrypted_data: output.encrypted_data.to_byte_vec(),
        minimum_value_promise: output.minimum_value_promise.into(),
        // Upstream populates this only when a block hash is available; edgecase
        // always passed None → unconditionally empty (see fn docs).
        payment_reference: vec![],
    })
}

/// Local copy of `minotari_app_grpc::conversions::transaction_kernel`'s
/// `impl From<TransactionKernel> for grpc::TransactionKernel` (tari-project/tari
/// @ v6.1.0-pre.1), verbatim field mapping, no divergences. The orphan rule
/// allows this impl here because the target type is the generated one; the
/// upstream impl only ever applied to minotari_app_grpc's own copy of the same
/// struct (nominal typing). Byte-for-byte equality with upstream for coinbase
/// kernels was checked against upstream captures by the oracle harness, which
/// lives outside this tree.
impl From<TransactionKernel> for grpc::TransactionKernel {
    fn from(kernel: TransactionKernel) -> Self {
        let hash = kernel.hash().to_vec();
        let commitment = match kernel.burn_commitment {
            Some(c) => c.as_bytes().to_vec(),
            None => vec![],
        };

        grpc::TransactionKernel {
            features: u32::from(kernel.features.bits()),
            fee: kernel.fee.0,
            lock_height: kernel.lock_height,
            excess: Vec::from(kernel.excess.as_bytes()),
            excess_sig: Some(grpc::Signature {
                public_nonce: Vec::from(kernel.excess_sig.get_compressed_public_nonce().as_bytes()),
                signature: Vec::from(kernel.excess_sig.get_signature().as_bytes()),
            }),
            hash,
            version: kernel.version as u32,
            burn_commitment: commitment,
        }
    }
}

/// Headless wallet-address parse, replaces `minotari_app_utilities`'
/// `wallet_payment_address`, which fell back to an interactive stdin prompt when
/// the configured address was missing/empty: wrong for a headless miner (a
/// hard error, the wizard owns onboarding). Same parser as before
/// (`TariAddress::from_str`) plus the same network-match check upstream applied
/// after parsing; any failure is a hard error echoing the exact input.
fn parse_wallet_address(
    s: &str,
    network: tari_common::configuration::Network,
) -> anyhow::Result<TariAddress> {
    let address = TariAddress::from_str(s)
        .map_err(|e| anyhow::anyhow!("invalid wallet address '{s}': {e}"))?;
    if address.network() != network {
        return Err(anyhow::anyhow!(
            "wallet address '{s}' is for a different network (address: {}, configured: {})",
            address.network(),
            network
        ));
    }
    Ok(address)
}

/// Local reimplementation of `tari_node_components::blocks::BlockHeader::mining_hash()`
/// (tari-project/tari @ v6.1.0-pre.1, base_layer/node_components/src/blocks/
/// block_header.rs:237), the pre-PoW hash every solver targets and the node
/// re-computes on SubmitBlock. Domain-separated BLAKE2b-256 over the header
/// fields EXCLUDING nonce and pow_data; the Tari reference extracts §1 carries the
/// verbatim upstream source, the field-order table and the domain-tag mechanics.
///
/// Two deliberate differences from calling the core method:
/// - The network byte is passed explicitly instead of resolved through
///   `Network::get_current_or_user_setting_or_default()` (static → TARI_NETWORK
///   env → build-time target default). That old path made the hash depend on how
///   the binary was built, a dev build without TARI_TARGET_NETWORK=mainnet
///   hashed with the Esmeralda byte on every network and would be rejected 100%
///   (the Tari reference extracts §1, latent-bug section). The configured network is
///   now the single source of truth.
/// - Operates directly on the vendored proto header: each 32-byte field is
///   validated exactly as upstream's TryFrom does (exactly 32 bytes) and chained
///   in fixed-size array form, so borsh emits raw bytes with no length prefix,
///   a byte-identical preimage to core's FixedHash fields.
///
/// PITFALL (found by the golden-vector gate): `total_kernel_offset` and
/// `total_script_offset` are not raw in the preimage. Core chains them as
/// PrivateKey = RistrettoSecretKey, whose BorshSerialize delegates to the `[u8]`
/// SLICE impl, which writes a u32 LE length prefix + the 32 bytes (36 total).
/// Chaining the raw proto bytes instead shifts every later field and produces a
/// hash the node rejects. `prefixed32` below reproduces that exact 36-byte form;
/// it is written explicitly (not via borsh) so this stays correct even if a
/// future borsh version changes slice serialization.
///
/// Bit-exactness against the oracle was checked by the harness that compared
/// every capture on both networks; that harness and its goldens now live
/// outside this tree.
fn mining_hash(header: &grpc::BlockHeader, network_byte: u8) -> Result<[u8; 32], String> {
    let version = u16::try_from(header.version).map_err(|_| "header version too large")?;
    // Upstream's TryFrom validates each of these as exactly 32 bytes.
    fn fixed32(v: &[u8], field: &str) -> Result<[u8; 32], String> {
        v.try_into()
            .map_err(|_| format!("{field} must be exactly 32 bytes"))
    }
    // RistrettoSecretKey's borsh form (see PITFALL above): u32 LE length + raw.
    fn prefixed32(v: &[u8]) -> [u8; 36] {
        let mut out = [0u8; 36];
        out[..4].copy_from_slice(&32u32.to_le_bytes());
        out[4..].copy_from_slice(v);
        out
    }
    let prev_hash = fixed32(&header.prev_hash, "prev_hash")?;
    let input_mr = fixed32(&header.input_mr, "input_mr")?;
    let output_mr = fixed32(&header.output_mr, "output_mr")?;
    let block_output_mr = fixed32(&header.block_output_mr, "block_output_mr")?;
    let kernel_mr = fixed32(&header.kernel_mr, "kernel_mr")?;
    let total_kernel_offset = prefixed32(&fixed32(
        &header.total_kernel_offset,
        "total_kernel_offset",
    )?);
    let total_script_offset = prefixed32(&fixed32(
        &header.total_script_offset,
        "total_script_offset",
    )?);
    let validator_node_mr = fixed32(&header.validator_node_mr, "validator_node_mr")?;

    type B2b256 = blake2::Blake2b<generic_array::typenum::U32>;
    Ok(
        DomainSeparatedConsensusHasher::<tari_hashing::BlocksHashDomain, B2b256>::new_with_network(
            "block_header",
            network_byte,
        )
        .chain(&version)
        .chain(&header.height)
        .chain(&prev_hash)
        .chain(&header.timestamp)
        .chain(&input_mr)
        .chain(&output_mr)
        // proto field name differs from core's (output_smt_size).
        .chain(&header.output_mmr_size)
        .chain(&block_output_mr)
        .chain(&kernel_mr)
        .chain(&header.kernel_mmr_size)
        .chain(&total_kernel_offset)
        .chain(&total_script_offset)
        .chain(&validator_node_mr)
        .chain(&header.validator_node_size)
        // GenericArray -> [u8; 32], exactly as upstream's mining_hash does.
        .finalize()
        .into(),
    )
}

/// A template fetched at `work_height` (= chain tip + 1 at fetch time) is
/// stale the moment the tip REACHES that height: its header's prev_hash no
/// longer matches the new tip, so a block built on it can never be accepted.
/// Tari's own miner uses exactly this rule (minotari_miner: `height <=
/// longest_height → MinerLostBlock`). A strict `>` check kept mining an
/// invalid template for one extra network-block interval after every block.
fn template_stale(tip_height: u64, work_height: u64) -> bool {
    tip_height >= work_height
}

// ---------------------------------------------------------------------------
// Solver survival telemetry (C29_SURV_LOG). The solver emits one
// {"type":"surv",...} JSON line per graph on stdout; the host keeps a rolling
// window and reports measured per-stage survival + overflow warnings.
// Planning itself (k selection, VRAM probing) lives in the solver's
// init probe, the host report is diagnostics, not control.
// ---------------------------------------------------------------------------

const SURV_WINDOW: usize = 256;
/// Report every N graphs. The first report lands after SURV_REPORT_EVERY surv
/// lines (128), with the window only half full (128 of SURV_WINDOW=256),
/// enough for stable per-stage fractions. ≈ 1 min at 3060-class rates.
const SURV_REPORT_EVERY: u64 = 128;
const SURV_STAGE_NAMES: [&str; 6] = ["seed", "r2ab", "join", "init", "trim", "tail"];

struct SurvTracker {
    window: VecDeque<crate::planner::SurvLine>,
    fed: u64,
    last_report: u64,
}

impl SurvTracker {
    fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(SURV_WINDOW),
            fed: 0,
            last_report: 0,
        }
    }

    /// Feed one solver stdout line; ignores everything that is not surv JSON.
    fn feed(&mut self, line: &str) {
        if !line.contains("\"type\":\"surv\"") {
            return;
        }
        let Some(surv) = crate::planner::SurvLine::parse(line) else {
            return;
        };
        if self.window.len() == SURV_WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(surv);
        self.fed += 1;
    }

    /// Periodic one-line summary: measured survival fractions per stage and
    /// any overflow warnings. None until the next report interval.
    fn maybe_report(&mut self) -> Option<String> {
        if self.fed < SURV_REPORT_EVERY || self.fed - self.last_report < SURV_REPORT_EVERY {
            return None;
        }
        self.last_report = self.fed;
        if self.window.len() < 32 {
            // Below 32 samples the fractions are too noisy to report. Note a
            // suppressed report still consumes the interval: last_report was
            // just bumped above.
            return None;
        }
        let lines: Vec<_> = self.window.iter().cloned().collect();
        let stats = crate::planner::aggregate(&lines);
        // vram_total = 0: the host has no VRAM knowledge (the solver's probe
        // is authoritative); with 0 the planner emits no budget warnings, only
        // the overflow ones.
        let cfg = crate::planner::PlannerConfig {
            vram_total: 0,
            ..Default::default()
        };
        let plan = crate::planner::plan(&stats, &cfg);
        let fs: Vec<String> = stats
            .stages
            .iter()
            .enumerate()
            .filter(|(_, s)| s.in_med > 0)
            .map(|(i, s)| format!("{}={:.3}", SURV_STAGE_NAMES[i], s.f_s))
            .collect();
        let warns = if plan.warnings.is_empty() {
            "none".to_string()
        } else {
            plan.warnings.join("; ")
        };
        Some(format!(
            "[memory-plan] surv n={} f_s: {} | warnings: {}",
            self.window.len(),
            fs.join(" "),
            warns
        ))
    }
}

fn parse_cycle_line(line: &str) -> Option<(u64, u64, Vec<u8>, Option<u64>)> {
    // Parse one solver cycle line. Solo/argv form (no --job-stream):
    //   {"type":"cycle","nonce":N,"difficulty":D,"pow_data_hex":"..."}
    // Job-stream form (--job-stream) gains "seq", the originating
    // job's host-chosen seq, which the pool path uses to attribute straddled
    // cycles to their own job (see the seq map in pool_session). Absent =
    // None; a present-but-malformed value fails the whole line.
    // Returns None on any malformed line, the caller skips it. One garbage
    // stdout line must never abort the mining cycle, and a parse error must
    // not count as a failure strike toward node failover (the solo and pool
    // paths both skip it, via this shared
    // helper).
    let v = serde_json::from_str::<serde_json::Value>(line).ok()?;
    if v["type"].as_str()? != "cycle" {
        return None;
    }
    let nonce = v["nonce"].as_u64()?;
    let difficulty = v["difficulty"].as_u64()?;
    let pow_hex = v["pow_data_hex"].as_str()?;
    let pow_data = hex::decode(pow_hex).ok()?;
    // "seq" is optional: absent (solo/argv solvers) → None. A present value
    // must be a u64, anything else is malformed and fails the line.
    let seq = match v.get("seq") {
        None => None,
        Some(s) => Some(s.as_u64()?),
    };
    Some((nonce, difficulty, pow_data, seq))
}

/// Parameters for spawning one solver subprocess per GPU, the shared shape
/// of the solo (`run_solver`) and pool (`pool_session`) spawn paths, which
/// were two near-copies that had already drifted (`--nonce-prefix`).
struct SolverSpec {
    solver_path: String,
    /// Active GPU device ids; process k mines nonce shard k of `devices.len()`.
    devices: Vec<i32>,
    ntrims: i32,
    mining_hash_hex: String,
    /// Pre-filter target handed to the solver as `--target`: it skips cycles
    /// below this so they never reach the wire. 0 or 1 = no filtering.
    share_target: u64,
    /// `--nonce-prefix` constraint (pool jobs carry an `xn` field that
    /// restricts the nonce space). None = full nonce space.
    nonce_prefix_hex: Option<String>,
    /// Emit valid cycles as JSONL and keep running (pool share mode) instead
    /// of exiting after the first cycle (solo mode).
    emit_shares: bool,
    /// Stderr not inherited (hashrate-only mode, only window lines console):
    /// captured into the stderr tail ring instead, so an abnormal exit can
    /// surface the solver's own error text.
    silence_stderr: bool,
    /// Multi-pass seed-split k: Some(k>1) sets C29_MULTIPASS=k on the
    /// spawned solver; None/Some(1) is byte-identical (no env).
    memory_plan: Option<u8>,
    /// Survival telemetry opt-in (`solver` surv_telemetry): sets
    /// C29_SURV_LOG=1 on the spawned solver.
    surv_telemetry: bool,
    /// --job-stream persistent mode: jobs are fed over retained
    /// stdin writers as JSONL lines; the solver re-keys per job and never
    /// exits on a cycle. The argv mining-hash/target/prefix values are then
    /// overwritten by the first stdin line before any graph launches, so they
    /// only document the spawn context. Solo/argv spawns leave this false,
    /// every path stays byte-identical to before.
    job_stream: bool,
}

/// Spawned solver set plus the stdout forwarding channel.
struct SolverChildren {
    /// (device, nonce shard, child), one entry per spawned process.
    processes: Vec<(i32, usize, tokio::process::Child)>,
    /// Retained child stdins, Some only in --job-stream mode, where jobs are
    /// fed as JSONL lines over these writers. None for solo/argv
    /// spawns (stdin inherited, exactly as before). Dropping the last writer
    /// closes stdin → the solver exits gracefully after draining its
    /// in-flight graph; kill_all() is still used on teardown.
    stdins: Option<Vec<tokio::process::ChildStdin>>,
    /// Forwarded stdout lines as (process index, line); progress lines are
    /// consumed inside the reader tasks and credited into metrics.
    lines_rx: tokio::sync::mpsc::Receiver<(usize, String)>,
    /// Last stderr lines from silenced solvers (hashrate-only mode), tagged
    /// with device id, drained on abnormal exit so the bail message says why
    /// the solver died instead of only "exited without a solution". Empty when
    /// stderr is inherited.
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

/// Arm PR_SET_PDEATHSIG(SIGTERM) for a forked solver child (orphan guard).
/// Runs in `pre_exec`, between fork and exec, where only async-signal-safe
/// operations are allowed; prctl is a plain syscall. If the host dies without
/// reaching its graceful-shutdown path (SIGKILL, OOM-kill, panic on another
/// thread), the kernel sends each child SIGTERM, the same signal the normal
/// shutdown uses, so the solver runs its usual cleanup and releases its CUDA
/// context instead of holding ~5.7 GiB per device until a human kills it.
/// Failing to arm fails the spawn: a silently unguarded child is exactly what
/// this guard exists to prevent. Known limitation (same as daemonize(3)): if
/// the parent dies in the microseconds between fork and pre_exec, the signal
/// never arms, accepted race window.
#[cfg(target_os = "linux")]
fn arm_orphan_guard() -> std::io::Result<()> {
    let rc = unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM as u64) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Non-Linux stub: no equivalent to PR_SET_PDEATHSIG exists on this platform.
/// (Windows orphan prevention is handled directly at the spawn site via
/// CREATE_BREAKAWAY_FROM_JOB, not through this fn.) Solvers may continue
/// running if the host dies unexpectedly, operator must manually terminate
/// them. This is a known limitation.
#[cfg(not(target_os = "linux"))]
#[allow(dead_code)] // no caller on non-Linux; kept as the documented stub
fn arm_orphan_guard() -> std::io::Result<()> {
    warn!("orphan guard not available on this platform; solver children may survive host death");
    Ok(())
}

/// Merge ROCm runtime lib dirs into an existing LD_LIBRARY_PATH. Append-only:
/// the WSL bridge entries on Salad nodes (`/opt/rocm-host/lib`, …) must
/// survive, so nothing is ever reordered or dropped. Pure so it is testable;
/// `None` when there was nothing to add (callers leave the env untouched).
// Only reachable on Linux via hip_ld_library_path; unit tests exercise it on all targets.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn merge_rocm_libs(existing: Option<&str>, rocm_lib_dirs: &[String]) -> Option<String> {
    let mut parts: Vec<String> = existing
        .map(|e| {
            e.split(':')
                .filter(|p| !p.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut added = false;
    for dir in rocm_lib_dirs {
        if !parts.contains(dir) {
            parts.push(dir.clone());
            added = true;
        }
    }
    added.then(|| parts.join(":"))
}

/// Existing `/opt/rocm*/lib` directories (ROCm installs), or an empty list.
#[cfg(target_os = "linux")]
fn rocm_lib_dirs() -> Vec<String> {
    let Ok(entries) = std::fs::read_dir("/opt") else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("rocm"))
                && p.join("lib").is_dir()
        })
        .map(|p| p.join("lib").to_string_lossy().into_owned())
        .collect()
}

/// LD_LIBRARY_PATH for a HIP solver child: the inherited value plus any ROCm
/// runtime dirs it is missing. `None` when there is nothing to add; callers
/// leave the environment untouched in that case. CUDA solvers never reach this
/// (the spawn site gates on the `_gfx` binary stem).
#[cfg(target_os = "linux")]
fn hip_ld_library_path() -> Option<String> {
    merge_rocm_libs(
        std::env::var("LD_LIBRARY_PATH").ok().as_deref(),
        &rocm_lib_dirs(),
    )
}

/// Non-Linux stub: ROCm-on-/opt is a Linux layout; nothing to add.
#[cfg(not(target_os = "linux"))]
fn hip_ld_library_path() -> Option<String> {
    None
}

/// Spawn one solver subprocess per device on disjoint nonce shards and wire
/// one stdout reader task per child. Progress lines (`{"type":"progress",…}`)
/// carry the solver's cumulative solved-graph count, their deltas are
/// credited into metrics as EXACT hashrate data; every other line is
/// forwarded so a silent GPU can't starve the others or the tip check. A
/// failed spawn (or a child without stdout) kills the already-running
/// siblings before returning Err. Task end == that solver's stdout closed.
async fn spawn_solver_children(
    spec: &SolverSpec,
    metrics: &Arc<Metrics>,
) -> anyhow::Result<SolverChildren> {
    let shard_count = spec.devices.len();
    let mut processes: Vec<(i32, usize, tokio::process::Child)> = Vec::with_capacity(shard_count);
    for (shard, &dev) in spec.devices.iter().enumerate() {
        let mut cmd = tokio::process::Command::new(&spec.solver_path);
        cmd.arg("--device")
            .arg(dev.to_string())
            .arg("--ntrims")
            .arg(spec.ntrims.to_string())
            .arg("--count")
            .arg("0") // unlimited: mine until the caller tears the set down
            .arg("--stride")
            .arg(shard_count.to_string())
            .arg("--nonce")
            .arg(shard.to_string());
        if spec.emit_shares {
            cmd.arg("--shares"); // emit valid cycles as JSONL, never exit
        }
        if spec.job_stream {
            // Persistent re-keyable mode: jobs arrive over stdin;
            // the argv hash/target/prefix above are overwritten by the first
            // job line before any graph launches. Implies --shares in the
            // solver itself.
            cmd.arg("--job-stream");
        }
        cmd.arg("--mining-hash")
            .arg(&spec.mining_hash_hex)
            // Pre-filter at the share target: the solver skips cycles below
            // it so they never reach the wire. 0 or 1 = no filtering.
            .arg("--target")
            .arg(spec.share_target.to_string())
            // Periodic exact progress reports (cumulative solved-graph count),
            // consumed by the reader task below and credited into metrics.
            .arg("--progress-interval")
            .arg("5");
        if let Some(prefix) = &spec.nonce_prefix_hex {
            cmd.arg("--nonce-prefix").arg(prefix.clone());
        }
        cmd.stdout(std::process::Stdio::piped());
        if spec.job_stream {
            // Piped (not inherited): jobs are fed over these retained writers
            // for the life of the session; EOF on them = graceful solver exit.
            cmd.stdin(std::process::Stdio::piped());
        }
        if spec.silence_stderr {
            // Piped, not null: stderr is captured into the tail ring below so
            // an abnormal exit can surface WHY the solver died (OOM, CUDA init).
            cmd.stderr(std::process::Stdio::piped());
        } else {
            cmd.stderr(std::process::Stdio::inherit());
        }
        // Multi-pass seed-split k. Some(k>1) sets
        // C29_MULTIPASS on the child; None/Some(1) is byte-identical (no env).
        if let Some(k) = spec.memory_plan
            && k > 1
        {
            cmd.env("C29_MULTIPASS", k.to_string());
        }
        // Survival telemetry: OPT-IN (`solver` surv_telemetry = true). The
        // solver's per-stage counter reads stall the async pipeline at every
        // stage boundary (~10% on sm_86), never force it on for the report
        // alone. When on, the host's SurvTracker reports measured survival +
        // overflow warnings to the log every ~128 graphs.
        if spec.surv_telemetry {
            cmd.env("C29_SURV_LOG", "1");
        }
        // HIP per-arch builds (c29_solver_gfxNNN) link libamdhip64 dynamically;
        // on Salad/WSL nodes the ROCm runtime dirs sit outside the inherited
        // LD_LIBRARY_PATH. Append-only: the WSL bridge entries must survive.
        // CUDA solvers never match the `_gfx` stem and keep their environment
        // untouched (byte-identical spawn).
        // Only per-arch HIP solvers need the ROCm lib path; CUDA solvers keep their
        // environment byte-identical (the stem never matches on a CUDA build).
        let rocm_ld = if spec.solver_path.contains("_gfx") {
            hip_ld_library_path()
        } else {
            None
        };
        if let Some(ld) = rocm_ld {
            cmd.env("LD_LIBRARY_PATH", ld);
        }
        // Orphan guard: prevent solver children from surviving host death.
        // Linux: arm PR_SET_PDEATHSIG via pre_exec (prctl syscall between fork+exec).
        // Windows: set CREATE_BREAKAWAY_FROM_JOB so the parent can create a job object.
        // Other platforms: log warning and proceed without protection.
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(arm_orphan_guard);
        }
        #[cfg(target_os = "windows")]
        {
            // tokio::process::Command has an inherent Windows-only
            // creation_flags, no CommandExt import needed (that trait is for
            // std::process::Command and would be an unused-import error here).
            const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x01000000;
            cmd.creation_flags(CREATE_BREAKAWAY_FROM_JOB);
        }
        match cmd.spawn() {
            Ok(child) => {
                // Track the active solver so metrics can credit hashrate
                // while it runs (the rate ticker in main reads this).
                metrics.solver_started();
                processes.push((dev, shard, child));
            }
            Err(e) => {
                // Kill already-running siblings before bailing.
                kill_all(&mut processes, metrics).await;
                return Err(anyhow::anyhow!(
                    "failed to spawn solver on device {dev}: {e}"
                ));
            }
        }
    }

    // --job-stream: retain each child's stdin writer so jobs can be
    // fed as JSONL lines for the life of the session. A missing stdin must not
    // orphan the already-spawned set (same rule as stdout below).
    let mut stdins: Option<Vec<tokio::process::ChildStdin>> = None;
    if spec.job_stream {
        let mut writers = Vec::with_capacity(processes.len());
        let mut missing_dev: Option<i32> = None;
        for (dev, _, child) in processes.iter_mut() {
            match child.stdin.take() {
                Some(w) => writers.push(w),
                // Record the first failure and keep draining the rest, the
                // kill below needs no live borrows from this loop.
                None if missing_dev.is_none() => missing_dev = Some(*dev),
                None => {}
            }
        }
        if let Some(dev) = missing_dev {
            kill_all(&mut processes, metrics).await;
            return Err(anyhow::anyhow!("solver on device {dev} has no stdin"));
        }
        stdins = Some(writers);
    }

    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::sync::mpsc;
    let (lines_tx, lines_rx) = mpsc::channel::<(usize, String)>(64);
    let mut _reader_tasks = Vec::with_capacity(processes.len());
    for idx in 0..processes.len() {
        let stdout = match processes[idx].2.stdout.take() {
            Some(s) => s,
            None => {
                // A missing stdout must not orphan the already-spawned set.
                kill_all(&mut processes, metrics).await;
                return Err(anyhow::anyhow!("solver has no stdout"));
            }
        };
        let lines_tx = lines_tx.clone();
        let metrics = Arc::clone(metrics);
        _reader_tasks.push(tokio::spawn(async move {
            // Cumulative graphs reported by this solver so far, per
            // reader-task lifetime: resets on every spawn/respawn (each solo
            // template, each pool-session spawn or in-place respawn), not
            // per pool job in --job-stream mode, where this reader persists
            // across jobs fed over stdin.
            let mut last_graphs: u64 = 0;
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if line.contains("\"type\":\"progress\"") {
                    // Malformed progress lines are simply forwarded below.
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line)
                        && let Some(graphs) = v["graphs"].as_u64()
                    {
                        metrics.record_graphs(graphs.saturating_sub(last_graphs));
                        last_graphs = graphs;
                        continue; // consumed, not forwarded
                    }
                }
                if lines_tx.send((idx, line)).await.is_err() {
                    break;
                }
            }
        }));
    }
    drop(lines_tx); // all senders live in tasks now; recv() returns None when all close

    // Silenced solvers still get their stderr captured into a small ring so an
    // abnormal exit can surface the solver's own error text (OOM, CUDA init
    // failure) instead of bailing with only "exited without a solution".
    let stderr_tail: Arc<Mutex<VecDeque<String>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(16)));
    if spec.silence_stderr {
        for (dev, _, child) in processes.iter_mut() {
            let Some(stderr) = child.stderr.take() else {
                continue;
            };
            let dev = *dev;
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if line.trim().is_empty() {
                        continue;
                    }
                    if line.starts_with("[chunkalloc]") {
                        // VRAM degradation notices must reach the console even in
                        // quiet mode: a chunked layout costs about a third of the
                        // rate, and silence would hide it. The solver is long-lived,
                        // so this fires once at init, not per template.
                        highlight(&format!("[solver dev={dev}] {line}"), "1;33");
                    }
                    let mut ring = tail.lock().unwrap_or_else(|p| p.into_inner());
                    ring.push_back(format!("[solver dev={dev}] {line}"));
                    while ring.len() > 16 {
                        ring.pop_front();
                    }
                }
            });
        }
    }

    Ok(SolverChildren {
        processes,
        stdins,
        lines_rx,
        stderr_tail,
    })
}

/// Drain the silenced-solver stderr ring: log every captured line at warn and
/// return them in order, an abnormal solver exit must surface the solver's
/// own error text, not just "exited without a solution".
fn drain_stderr_tail(tail: &Mutex<VecDeque<String>>) -> Vec<String> {
    let mut ring = tail.lock().unwrap_or_else(|p| p.into_inner());
    let lines: Vec<String> = ring.drain(..).collect();
    for line in &lines {
        warn!(%line, "solver stderr");
    }
    lines
}
async fn run_solver(
    cfg: &SharedConfig,
    client: &mut grpc::BaseNodeClient,
    work: &Work,
    metrics: &Arc<Metrics>,
    hashrate_only: bool,
    shutdown: &AtomicBool,
) -> anyhow::Result<Option<(u64, u64, Vec<u8>)>> {
    let snapshot = cfg.load();
    let devices = snapshot.solver.active_devices();
    let spec = SolverSpec {
        solver_path: snapshot.solver.solver_binary_path(),
        devices: devices.clone(),
        ntrims: snapshot.solver.ntrims,
        memory_plan: snapshot.solver.memory_plan,
        surv_telemetry: snapshot.solver.surv_telemetry,
        mining_hash_hex: work.mining_hash_hex.clone(),
        share_target: work.target_difficulty,
        nonce_prefix_hex: None,
        emit_shares: false,
        silence_stderr: hashrate_only,
        // Solo/argv mode: jobs come from argv, never stdin, the spawn stays
        // byte-identical to the non-stream spawn (no --job-stream flag, no piped stdin).
        job_stream: false,
    };
    let spawned = spawn_solver_children(&spec, metrics).await?;
    // Solo/argv mode never pipes stdin, the writers stay None and are dropped
    // here without effect.
    debug_assert!(
        spawned.stdins.is_none(),
        "solo spawn must not retain stdins"
    );
    let SolverChildren {
        processes: mut children,
        lines_rx: mut rx,
        stderr_tail,
        ..
    } = spawned;
    let mut surv = SurvTracker::new();
    if children.len() > 1 {
        info!(devices = ?devices, "multi-GPU: {} solver processes on disjoint nonce shards", children.len());
    }

    let mut last_tip_check = Instant::now();
    loop {
        let tip_deadline = tokio::time::Instant::from(last_tip_check + TIP_CHECK_INTERVAL);
        tokio::select! {
            // F-01: shutdown signal, respond within ~1 s of Ctrl+C/SIGTERM/API stop.
            _ = tokio::time::sleep(Duration::from_secs(1)) => {
                if shutdown.load(Ordering::Relaxed) {
                    warn!("shutdown requested; killing solver processes");
                    kill_all(&mut children, metrics).await;
                    return Ok(None);
                }
            }
            item = rx.recv() => match item {
                Some((_idx, line)) if line.contains("\"type\":\"cycle\"") => {
                    // Skip malformed lines, one garbage stdout line must not
                    // abort the cycle or count a failure strike (shared with
                    // the pool path via parse_cycle_line). Solo solvers never
                    // emit "seq" (no --job-stream); if one did, it is ignored.
                    let Some((nonce, difficulty, pow_data, _seq)) = parse_cycle_line(&line) else {
                        warn!(%line, "malformed cycle line from solver; skipped");
                        continue;
                    };
                    info!(height = work.height, nonce, difficulty, device = devices[_idx], "solver found a block");
                    kill_all(&mut children, metrics).await;
                    return Ok(Some((nonce, difficulty, pow_data)));
                }
                Some((idx, line)) => {
                    surv.feed(&line);
                    if let Some(summary) = surv.maybe_report() {
                        // Log-only via warn!: hashrate-only mode drops info!
                        // from both sinks (the file thins with the filter),
                        // and warn is the level that survives it. The console
                        // never carries tracing lines, so this never shows on
                        // the terminal.
                        warn!(summary, "solver survival report");
                    }
                    let (dev, shard, _) = &children[idx];
                    debug!(%line, device = dev, shard, "solver");
                }
                None => {
                    // Every solver's stdout closed, all processes exited (e.g. a
                    // zero-yield watchdog). Untrack them before bailing, and
                    // surface any captured stderr so the failure says WHY.
                    for _ in 0..children.len() { metrics.solver_stopped(); }
                    let tail = drain_stderr_tail(&stderr_tail);
                    anyhow::bail!(
                        "solver exited without a solution{}",
                        tail.last().map(|l| format!("; solver stderr: {l}")).unwrap_or_default()
                    );
                }
            },
            _ = tokio::time::sleep_until(tip_deadline) => {
                last_tip_check = Instant::now();
                // A malformed/absent metadata must not read as tip 0: that
                // would make template_stale() always false and the miner
                // would loop on a dead template, silently, exactly when the
                // node is misbehaving. Fail the probe (reconnect path),
                // and kill the solvers first: otherwise these error exits
                // leak the running solver set into the reconnect's
                // duplicate spawn.
                let tip_height = match client.get_tip_info(grpc::Empty {}).await {
                    Ok(t) => match t.into_inner().metadata.as_ref().map(|m| m.best_block_height) {
                        Some(h) => h,
                        None => {
                            kill_all(&mut children, metrics).await;
                            return Err(anyhow::anyhow!("tip probe returned no metadata"));
                        }
                    },
                    Err(e) => {
                        kill_all(&mut children, metrics).await;
                        return Err(anyhow::anyhow!("tip probe failed: {e}"));
                    }
                };
                if template_stale(tip_height, work.height) {
                    warn!(height = work.height, tip_height, "tip moved; restarting with fresh template");
                    kill_all(&mut children, metrics).await;
                    return Ok(None);
                }
            }
        }
    }
}

/// Kill every solver process and reap it (used on block found / stale tip),
/// untracking each from the active-solver count.
async fn kill_all(children: &mut [(i32, usize, tokio::process::Child)], metrics: &Metrics) {
    for (_, _, c) in children.iter_mut() {
        c.kill().await.ok();
    }
    for (_, _, c) in children.iter_mut() {
        c.wait().await.ok();
    }
    for _ in 0..children.len() {
        metrics.solver_stopped();
    }
}

// Console-only color highlight for block/share submission/acceptance/rejection
// lines. Colors unconditionally unless NO_COLOR is set, the miner typically
// runs under systemd/nohup, where stderr is not a tty but the output is still
// watched from a terminal over SSH. Writes go through nexus's coordinated
// console writer so an in-flight pre-data spinner frame is erased first and
// never interleaves with these lines.
pub(crate) fn highlight(line: &str, code: &str) {
    use std::sync::OnceLock;
    static NO_COLOR: OnceLock<bool> = OnceLock::new();
    if *NO_COLOR.get_or_init(|| std::env::var_os("NO_COLOR").is_some()) {
        nexus::logging::console_line(line);
    } else {
        nexus::logging::console_line(&format!("\x1b[{code}m{line}\x1b[0m"));
    }
}

pub(crate) fn highlight_green(line: &str) {
    highlight(line, "1;32");
}

pub(crate) fn highlight_red(line: &str) {
    highlight(line, "1;31");
}

/// Shared state for the mining loop: live config, metrics, notifications, and
// the stop flag (set by Ctrl+C or the API's json_rpc "stop").
pub struct MiningContext {
    pub cfg: SharedConfig,
    pub metrics: Arc<Metrics>,
    pub notifier: Arc<Dispatcher>,
    pub shutdown: Arc<AtomicBool>,
    /// Live hashrate-only state (config value OR runtime `h` keypress). When
    // set, solver stderr is captured (not inherited) at spawn time so an
    // abnormal exit can surface the solver's error text.
    pub hashrate_only: Arc<AtomicBool>,
    /// Blocks submitted AND accepted by the base node this run (solo mode;
    /// pool shares are not blocks). Read at MinerStopped so the shutdown
    /// event reports the real count instead of a constant 0.
    pub blocks_found: AtomicU64,
}

/// One full mining cycle: fetch work, solve, submit. Returns true if a block
/// was submitted and accepted (no gRPC error).
async fn mining_cycle(
    client: &mut grpc::BaseNodeClient,
    key_manager: &KeyManager,
    consensus_manager: &ConsensusManager,
    ctx: &MiningContext,
    entry: &crate::config::PoolEntry,
) -> anyhow::Result<bool> {
    let snapshot = ctx.cfg.load();
    let wallet = snapshot.wallet_for(entry).to_string();
    let work = fetch_work(client, key_manager, &snapshot, consensus_manager, &wallet).await?;
    info!(
        height = work.height,
        target_difficulty = work.target_difficulty,
        "mining template"
    );
    ctx.metrics
        .record_template(work.height, work.target_difficulty);

    // Graphs solved are credited continuously while solvers run, each solver
    // emits periodic progress reports with its exact cumulative count, which
    // the reader tasks forward into metrics. No per-run wall-time accounting.
    let Some((nonce, difficulty, pow_data)) = run_solver(
        &ctx.cfg,
        client,
        &work,
        &ctx.metrics,
        ctx.hashrate_only.load(Ordering::Relaxed),
        &ctx.shutdown,
    )
    .await?
    else {
        return Ok(false); // stale tip, loop will refetch
    };

    // Host-side proof verification BEFORE submission: the solver
    // is an untrusted subprocess in the threat model, a compromised or buggy
    // binary must not be able to spend gRPC round-trips on invalid proofs. The
    // verifier is this crate's own Rust port of the cleanroom oracle
    // (src/verify.rs), independent of anything inside the solver binary, and
    // proven bit-for-bit against it by verify::oracle_differential. A failed
    // proof means a solver fault: log loudly and refetch work rather than
    // submitting garbage to the node.
    let mining_hash_bytes = hex::decode(&work.mining_hash_hex)
        .ok()
        .filter(|b| b.len() == 32)
        .and_then(|b| b.try_into().ok())
        .expect("mining_hash_hex is produced by fetch_work as 64 hex chars");
    match crate::verify::check_proof(nonce, &mining_hash_bytes, &pow_data) {
        Err(e) => {
            error!(
                height = work.height,
                nonce,
                err = %e,
                "host-side proof verification FAILED; not submitting (solver fault)"
            );
            return Ok(false); // refetch; the template may be stale anyway
        }
        Ok(achieved) if achieved < work.target_difficulty => {
            warn!(
                height = work.height,
                nonce,
                solver_reported = difficulty,
                host_verified = achieved,
                target = work.target_difficulty,
                "host-verified difficulty below template target; not submitting"
            );
            return Ok(false);
        }
        _ => {}
    }

    // Write the solution into the header and submit.
    let mut block = work.block;
    if let Some(h) = block.header.as_mut() {
        h.nonce = nonce;
        h.pow = Some(grpc::ProofOfWork {
            pow_algo: 3, // Cuckaroo (proto field is uint64)
            pow_data,
        });
    }

    // Block submission/acceptance notices print to the console in every mode;
    // the tracing lines keep the file log's structured record when its filter
    // allows it. A found block can never be hidden by the quiet display.
    highlight_green(&format!(
        "submitting block height={} difficulty={}",
        work.height, difficulty
    ));
    info!(height = work.height, difficulty, "submitting block");
    match client.submit_block(block).await {
        Ok(resp) => {
            let resp = resp.into_inner();
            let block_hash = hex::encode(resp.block_hash);
            highlight_green(&format!(
                "block height={} ACCEPTED by base node hash={} | node: {}",
                work.height, block_hash, snapshot.node.base_node
            ));
            info!(height = work.height, block_hash = %block_hash, node = %snapshot.node.base_node, "base node accepted the block");
            ctx.metrics.record_block_accepted();
            ctx.blocks_found.fetch_add(1, Ordering::Relaxed);
            ctx.notifier.send(Event::BlockFound {
                height: work.height,
                nonce,
                difficulty,
                status: "accepted".to_string(),
            });
            Ok(true)
        }
        Err(e) => {
            highlight_red(&format!(
                "block height={} REJECTED by base node: {} | node: {}",
                work.height, e, snapshot.node.base_node
            ));
            error!(height = work.height, err = %e, "block submission rejected by base node");
            ctx.metrics.record_block_rejected();
            ctx.notifier.send(Event::BlockFound {
                height: work.height,
                nonce,
                difficulty,
                status: format!("rejected: {e}"),
            });
            Ok(false)
        }
    }
}

/// Periodic status-report task: samples the cumulative graph counter at 1 s
/// cadence (through the shared [`crate::metrics::SampleRing`], same ring
/// algorithm as the metrics sampler, not a reimplementation) and sends a
/// report every `mining.status_report_secs` (0 = off).
fn spawn_periodic_reporter(ctx: Arc<MiningContext>) {
    tokio::spawn(async move {
        let ring = crate::metrics::SampleRing::new(ctx.metrics.started());
        // Seconds of uptime at which the last report fired (per task instance).
        let mut last_fired_at: Option<u64> = None;
        loop {
            // Read the live config each tick so a hot-reload takes effect,
            // both the report interval and the window set.
            let cfg = ctx.cfg.load();
            let interval = cfg.mining.status_report_secs;
            // No is_enabled() gate: the periodic report is a MINER event, not
            // an email, it feeds the unified event ring (GET /1/events) even
            // when no notification channel is configured; channels decide
            // delivery, the dispatcher decides recording.
            if interval > 0 {
                let now = Instant::now();
                let total = ctx.metrics.graphs_total.load(Ordering::Relaxed);
                // Retention tracks the widest LIVE report window so every
                // configured window can be answered from this ring.
                let report_windows =
                    crate::metrics::build_report_windows(&cfg.mining.hashrate_windows);
                ring.push_sample(now, total, report_windows.widest_secs() as f64 + 2.0);

                let uptime = ctx.metrics.uptime_secs();
                // Fire when a full interval has elapsed since the last report.
                if last_fired_at.map_or(uptime >= interval, |last| uptime - last >= interval) {
                    last_fired_at = Some(uptime);
                    // One honest rate per configured window: None until that
                    // window has fully elapsed (no short-slice estimates).
                    let windows_out: Vec<(u64, Option<f64>)> = report_windows
                        .windows
                        .iter()
                        .map(|&(secs, _)| (secs, ring.window_rate(secs, total)))
                        .collect();
                    ctx.notifier.send(Event::PeriodicReport {
                        windows: windows_out,
                        blocks_found: ctx.metrics.blocks_good.load(Ordering::Relaxed),
                        uptime_secs: uptime,
                    });
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// Work-source supervisor, the failover brain (xtminer-style, via
// nexus::work_source). Both kinds of work sources live in ONE `[[pool]]`
// chain: `node` entries (solo gRPC) and `stratum` entries (pool shares). The
// supervisor keeps a PoolManager over the chain; for the ACTIVE selection it
// runs the matching driver loop (solo mining_cycle-style loop for `node`,
// mining_supervisor internals for `stratum`). Failures are reported into the
// shared manager, which flips the selection to the next enabled entry,
// 3 strikes, 60 s cooldown, verified revert.
// ─────────────────────────────────────────────────────────────────────────────

/// Run the solo-mining driver against ONE node entry until it fails or
/// shutdown. Returns Err on connectivity/mining failure (reported to the
/// manager as a strike). Successes are reported per completed cycle.
async fn solo_driver(
    ctx: Arc<MiningContext>,
    manager: Arc<crate::config::PoolManager>,
    index: usize,
) -> anyhow::Result<()> {
    let entry = ctx.cfg.load().work_sources()[index].clone();
    let addr = if entry.url.trim().is_empty() {
        ctx.cfg.load().node.base_node.clone()
    } else {
        entry.url.clone()
    };
    let mut client = grpc::BaseNodeClient::connect(&addr).await?;
    info!(%addr, "node driver: connected");

    // Probe template once per driver start (proves the gRPC path).
    match probe_template(&mut client).await {
        Ok(height) => info!(height, "node driver: template probe OK"),
        Err(e) => return Err(e),
    }
    manager.report_success(index);

    let key_manager = KeyManager::new_random()?;
    let snapshot = ctx.cfg.load();
    // transaction-components' ConsensusManager directly.
    // BaseNodeConsensusManager is a thin wrapper delegating to this
    // exact builder, same objects, same tables (the Tari reference extracts §4), so
    // the swap is a pure API rename; build() here is infallible.
    let consensus_manager = ConsensusManager::builder(
        crate::config::parse_network(&snapshot.node.network).map_err(|e| anyhow::anyhow!(e))?,
    )
    .build();

    let mut consecutive_failures = 0u32;
    loop {
        if ctx.shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }
        // Pause via API.
        while !ctx.metrics.enabled.load(Ordering::Relaxed) && !ctx.shutdown.load(Ordering::Relaxed)
        {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        if ctx.shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }
        // Selection moved, hand control back to the supervisor.
        if manager.select().map(|s| s.index) != Some(index) {
            info!("node driver: selection changed; yielding");
            return Ok(());
        }
        // Re-read the selected entry each cycle so a live wallet override
        // applies without a restart.
        let current = ctx
            .cfg
            .load()
            .work_sources()
            .get(index)
            .cloned()
            .unwrap_or_else(|| entry.clone());
        match mining_cycle(
            &mut client,
            &key_manager,
            &consensus_manager,
            &ctx,
            &current,
        )
        .await
        {
            Ok(_) => {
                consecutive_failures = 0;
                manager.report_success(index);
            }
            Err(e) => {
                consecutive_failures += 1;
                error!(err = %e, failures = consecutive_failures, "node cycle failed");
                if consecutive_failures >= NODE_LOST_THRESHOLD {
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_secs(5)).await;
                client = grpc::BaseNodeClient::connect(&addr).await?;
            }
        }
    }
}

/// The failover supervisor: owns the PoolManager over the `[[pool]]` chain
/// and runs whichever driver the current selection requires. Solo loops and
/// stratum sessions each run until they fail or shutdown; failures feed back
/// into the manager, which flips the selection, 3 strikes → next enabled
/// entry, 60 s cooldown, verified revert (shared code from nexus).
pub async fn mining_supervisor(ctx: Arc<MiningContext>) -> anyhow::Result<()> {
    let snapshot = ctx.cfg.load();
    let manager = Arc::new(crate::config::PoolManager::new(snapshot.work_sources()));

    // Hot-reload → manager.replace: live chain edits (add/remove/reorder/
    // enable/disable/url/login edits) re-derive selection without a restart.
    // The watcher thread is the same pattern xtminer's config_watch uses.
    {
        let manager = Arc::clone(&manager);
        let shared = Arc::clone(&ctx.cfg);
        std::thread::Builder::new()
            .name("pool-reload-watch".to_string())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_secs(2));
                    let want = shared.load().work_sources();
                    // Total entry count (enabled AND disabled): work_sources()
                    // returns the whole [[pool]] list, so candidate_count()
                    // (enabled-only) mismatches whenever any entry is disabled
                    // and re-replaced the chain every tick, resetting failover
                    // strikes and spamming this log line. The diff below stays
                    // authoritative for identity/enabled edits.
                    if manager.pool_identities().len() != want.len()
                        || manager_pools_differ(&manager, &want)
                    {
                        let prev = manager.replace(want);
                        info!(?prev, "pool chain reloaded; selection re-derived");
                    }
                }
            })
            .expect("spawn pool-reload watcher");
    }

    // Periodic select() tick, the REVERT_COOLDOWN failback path only runs
    // inside select() (cooldown-expiry requalification of reverted entries),
    // and xtminer's poller gets it for free because its tip poller selects
    // every tick. Here a healthy session can hold the supervisor for hours
    // without a re-select, which would lock a reverted preferred entry out
    // until the session itself fails. Cheap (lock + integer compares); any
    // actual probe happens on the NEXT real selection, not in this task.
    {
        let manager = Arc::clone(&manager);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(30)).await;
                manager.select();
            }
        });
    }

    ctx.notifier.send(Event::MiningStarted {
        base_node: manager
            .select()
            .map(|s| s.pool.url().to_string())
            .unwrap_or_default(),
        network: snapshot.node.network.clone(),
        wallet_address: snapshot.mining.wallet_address.clone(),
        devices: snapshot.solver.active_devices(),
    });

    spawn_periodic_reporter(Arc::clone(&ctx));

    let mut last_index: Option<usize> = None;
    loop {
        if ctx.shutdown.load(Ordering::Relaxed) {
            break;
        }
        let Some(sel) = manager.select() else {
            // Nothing enabled, wait for a hot-reload to enable something.
            nexus::work_source::console_error(
                "no enabled work sources; waiting for a config change",
            );
            tokio::time::sleep(Duration::from_secs(5)).await;
            continue;
        };
        if last_index != Some(sel.index) {
            // Blue selection announcement (failure/failover lines below stay
            // bold red via console_error).
            nexus::logging::stderr_colored(
                &format!(
                    "work source #{}: {} {}{}",
                    sel.index,
                    sel.pool.work_source(),
                    sel.pool.url(),
                    if sel.failed_over { " (FAILOVER)" } else { "" }
                ),
                "1;34",
            );
            last_index = Some(sel.index);
            // API summary surface: what is actually being mined right now.
            *ctx.metrics.active_work_source.lock().unwrap() =
                format!("{} {}", sel.pool.work_source(), sel.pool.url());
        }
        let index = sel.index;
        let result = match sel.pool.work_source() {
            nexus::work_source::WorkSource::Node => {
                solo_driver(Arc::clone(&ctx), Arc::clone(&manager), index).await
            }
            _ => {
                // Stratum (and any non-node kind) → the pool driver.
                pool_driver(Arc::clone(&ctx), Arc::clone(&manager), index).await
            }
        };
        if ctx.shutdown.load(Ordering::Relaxed) {
            break;
        }
        match result {
            Ok(()) => {
                // Driver exited cleanly: shutdown or it yielded because the
                // selection changed. Either way, just re-select.
                manager.report_success(index);
            }
            Err(e) => {
                // Strike against this entry; manager flips to the next one.
                nexus::work_source::console_error(&format!(
                    "work source #{} ({}) failed: {}; failing over",
                    index,
                    sel.pool.url(),
                    e
                ));
                if let Some(next) = manager.report_failure(index) {
                    info!(next, "failover: next work source");
                }
                // Pacing: when the failure exhausted the chain (report_failure
                // returned None, every other entry is on cooldown/disabled),
                // select() immediately hands the same (cooling) entry back and
                // a driver that fails before its own retry loop (e.g. the node
                // driver's connect()) would hot-spin the supervisor at µs
                // cadence: connect refused → strike → select → connect...
                // thousands of log lines per second. A driver that FAILS OVER
                // (Some(next)) needs no sleep, the next entry gets its own
                // clean start at once. Sleep only in the stuck-on-same-index
                // end state, matching the solo loop's 5 s reconnect pacing.
                if manager.select().map(|s| s.index) == Some(index) {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        }
    }

    ctx.notifier.send(Event::MinerStopped {
        blocks_found: ctx.blocks_found.load(Ordering::Relaxed),
        uptime_secs: ctx.metrics.uptime_secs(),
    });
    Ok(())
}

/// Compare the live chain against the manager's current list (content check
/// for the reload watcher, cheap, N entries).
fn manager_pools_differ(
    manager: &crate::config::PoolManager,
    want: &[crate::config::PoolEntry],
) -> bool {
    let have = manager.pool_identity_enabled();
    have.len() != want.len()
        || have
            .iter()
            .zip(want.iter())
            .any(|((h, h_en), w)| *h != w.identity() || *h_en != w.enabled)
}

// ─────────────────────────────────────────────────────────────────────────────
// Pool mode (stratum work source).
//
// The pool builds blocks server-side, so coinbase generation and GetNewBlock
// are skipped entirely: the login reply carries a job whose `blob` is exactly
// the pre-PoW mining hash the solver takes via --mining-hash. Solvers run in
// --shares mode (emit every valid cycle as JSONL, never exit); each cycle is
// submitted to the pool as a share. New jobs are pushed on tip moves, when
// one arrives the solvers are killed and restarted with the fresh blob.
// ─────────────────────────────────────────────────────────────────────────────

/// Stratum driver for ONE entry: login + mine jobs until failure/shutdown.
/// Failures return Err (→ strike in the manager). Share rejections are
/// reported via report_share_rejection (5 in a row → pool banned 300 s).
async fn pool_driver(
    ctx: Arc<MiningContext>,
    manager: Arc<crate::config::PoolManager>,
    index: usize,
) -> anyhow::Result<()> {
    let mut consecutive_failures = 0u32;
    // Solver set carried across relogins (silence / staleness /
    // donation-boundary reconnects). Lives across loop iterations so the
    // relogin adopts the running set when the next login's job is unchanged,
    // the nonce scan continues instead of restarting from 0.
    let mut carried: Option<JobStreamSession> = None;
    // Set when the previous session ended on a donation boundary, suppresses
    // the duplicate MiningStarted notification for the immediate re-login.
    let mut boundary_relogin = false;
    loop {
        if ctx.shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }
        let entry = match manager.select() {
            Some(sel) if sel.index == index => sel.pool,
            Some(_) => return Ok(()), // selection moved, yield
            None => return Ok(()),
        };
        let snapshot = ctx.cfg.load();
        let url = if entry.url().trim().is_empty() {
            // An empty stratum url can only appear via hot-reload (startup
            // validation rejects it). Return Err, not Ok, so the supervisor
            // counts a strike and applies its 5 s pacing: an Ok here is
            // reported as success and select() hands the same entry back,
            // producing a silent hot-spin.
            return Err(anyhow::anyhow!(
                "work source #{}: stratum url is empty (disabled by hot-reload?)",
                index
            ));
        } else {
            entry.url().to_string()
        };
        info!(pool_url = %url, "starting in POOL mode; stratum work source");

        // Donation override for pool mode: a donation due for this login
        // session replaces the pool login wallet entirely (spec: time-share,
        // no per-block split). `now` drives UTC cron windows. The rotation
        // is wall-clock minutes since the epoch, not the login-session
        // counter: a per-login counter resets whenever the work-source
        // supervisor re-dispatches (pool failover, hot-reload), so at low
        // percentages a run could go days without reaching the next slot.
        // 1% = 1 donation minute per ~100 minutes of wall-clock. (Same fix
        // as xtminer.)
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let donation_wallet = snapshot.effective_donations(now_secs, now_secs / 60);
        // Whether this login donates, pool_session compares the live slot
        // state against it and forces a re-login at boundaries.
        let donating = donation_wallet.is_some();
        // Per-entry payout address wins over the global [mining] wallet, so
        // a failover chain can pay different pools different addresses.
        let pool_wallet = snapshot.wallet_for(&entry).to_string();
        let effective_wallet = donation_wallet.unwrap_or(pool_wallet);

        let mut pool_client = crate::pool::PoolClient::new(
            &url,
            effective_wallet,
            entry.worker_id.clone(),
            entry.worker_separator.clone(),
            entry.pass.clone(),
        )?;
        pool_client.set_metrics(Arc::clone(&ctx.metrics));
        let pool_client = Arc::new(pool_client);
        ctx.metrics.pool_mode.store(true, Ordering::Relaxed);

        if boundary_relogin {
            // The miner never stopped, only the login wallet switched. The
            // DonationSwitch event (emitted by pool_session) is the notice; a
            // second MiningStarted would be noise (xtminer sends it once).
            info!(donating, "relogin after donation boundary; wallet switched");
        } else {
            ctx.notifier.send(Event::MiningStarted {
                base_node: format!("stratum+tcp://{}", url),
                network: "pool".to_string(),
                wallet_address: snapshot.mining.wallet_address.clone(),
                devices: snapshot.solver.active_devices(),
            });
        }
        boundary_relogin = false;

        // Verification of the entry (manager.report_success) happens inside
        // pool_session right after login, xtminer parity: the connection is
        // PROVEN while the session runs, not when it ends.
        match pool_session(
            Arc::clone(&ctx),
            Arc::clone(&pool_client),
            &manager,
            index,
            donating,
            carried.take(),
        )
        .await
        {
            Ok(PoolSessionEnd::Done) => {
                // Clean exit: shutdown, or a session that ended because the
                // selection moved on. Re-check selection: still the same → a
                // clean shutdown; otherwise yield to the supervisor.
                if ctx.shutdown.load(Ordering::Relaxed)
                    || manager.select().map(|s| s.index) != Some(index)
                {
                    // A carried set must not outlive the driver,
                    // kill it before exiting (solvers never stop alone).
                    if let Some(mut s) = carried.take() {
                        s.kill_all(&ctx.metrics).await;
                    }
                    return Ok(());
                }
                // Clean session end without shutdown or selection change,
                // treat as a soft reconnect (no strike).
                consecutive_failures = 0;
            }
            Ok(PoolSessionEnd::DonationBoundary) => {
                // Slot state changed mid-session: re-login NOW with the
                // updated wallet. Not a failure, no strike, no delay. The
                // DonationSwitch event was already emitted by pool_session.
                consecutive_failures = 0;
                boundary_relogin = true;
            }
            Ok(PoolSessionEnd::Reconnect {
                session,
                donation_boundary,
            }) => {
                // The set survives the relogin, carried into the
                // next session, which adopts it iff the login job matches.
                consecutive_failures = 0;
                if donation_boundary {
                    boundary_relogin = true;
                }
                carried = Some(*session);
            }
            Err(e) => {
                // Never leave a carried set running when the driver
                // exits, the solvers never stop on their own and would hold
                // the GPUs against the next entry's claim.
                if let Some(mut s) = carried.take() {
                    s.kill_all(&ctx.metrics).await;
                }
                consecutive_failures += 1;
                error!(err = %e, failures = consecutive_failures, "pool session failed");
                if consecutive_failures >= NODE_LOST_THRESHOLD {
                    // ctx.notifier, the supervisor logs the failover; only
                    // the connection-lost episode gets a notification.
                    return Err(e);
                }
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }
    }
}

// Pool-mode mining loop: reconnects with backoff until shutdown, mirroring
// the solo loop's failure handling (one notification per outage episode).
// Single-chain shortcut the supervisor runs when the `[[pool]]` list has
// exactly one enabled stratum entry.

/// Why a pool session ended cleanly, drives re-login semantics in
/// [`pool_driver`].
enum PoolSessionEnd {
    /// Shutdown or the selection moved on; the driver exits (no reconnect).
    Done,
    /// A donation slot opened or closed mid-session. The login wallet is
    /// fixed for the whole session, so shares would keep crediting the old
    /// wallet, re-login immediately with the updated one. Not a failure:
    /// no strike accounting, no delay (parity with xtminer).
    DonationBoundary,
    /// Session ended for a relogin (silence / job staleness / donation
    /// boundary) where the RUNNING SOLVER SET IS PRESERVED and handed back
    /// to the driver: the solvers keep their nonce scan across the relogin
    /// instead of restarting from nonce 0. The next session adopts the
    /// carried set when its login job is unchanged and the solver spec
    /// fingerprint still matches (a relogin on an UNCHANGED job must not
    /// re-key the scan, or the relogin replays rejects).
    Reconnect {
        /// Boxed: one variant holding this by value made the enum 264 bytes
        /// (clippy::large_enum_variant); the session is consumed immediately
        /// by the driver, so the allocation is free in practice.
        session: Box<JobStreamSession>,
        /// True when the relogin was forced by a donation boundary, the
        /// driver raises its `boundary_relogin` flag for the next login.
        donation_boundary: bool,
    },
}

/// Check whether the donation slot state has flipped since login. Returns
/// [`PoolSessionEnd::DonationBoundary`], after emitting the switch event,
/// when it has, else None. The login wallet is fixed for the whole session,
/// so a flip must force a re-login (parity with xtminer): not a failure,
/// so there is no strike accounting in the driver.
fn donation_boundary_check(
    ctx: &Arc<MiningContext>,
    login_donating: bool,
) -> Option<PoolSessionEnd> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let snapshot = ctx.cfg.load();
    let current = snapshot.effective_donations(now, now / 60);
    let donating = current.is_some();
    if donating != login_donating {
        let wallet = current.unwrap_or_else(|| snapshot.mining.wallet_address.clone());
        info!(donating, %wallet, "donation boundary crossed; relogging in");
        ctx.notifier
            .send(Event::DonationSwitch { donating, wallet });
        Some(PoolSessionEnd::DonationBoundary)
    } else {
        None
    }
}

/// Cap on the seq→job attribution map: pools validate a window of recent jobs,
/// so a straddled cycle submits fine against any job in it. 8 covers ~8 minutes
/// at Kryptex's ~60 s cadence, far more than one graph's switch latency can
/// straddle (a cycle is emitted within seconds of its job line).
const SEQ_MAP_CAP: usize = 8;

/// Crash guard cap: consecutive in-session solver deaths WITHOUT a single
/// cycle between them, after which respawning stops and the session ends so
/// the supervisor's re-login (and its failover strikes) take over. 3 covers
/// transient VRAM-loss blips while bounding an OOM loop to ~3 spawn costs.
const MAX_CONSECUTIVE_RESPAWNS: u32 = 3;

/// The spawn-time spec fields a LIVE config change must restart the set for
/// everything `solver_spec_for_job` reads from the config snapshot,
/// minus the per-job fields (mining hash / target / prefix, those flow over
/// stdin and never need a restart). Today's per-job rebuild picked any of
/// these up implicitly on every push; persistent mode must do it explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SolverSpecFingerprint {
    solver_path: String,
    devices: Vec<i32>,
    ntrims: i32,
    memory_plan: Option<u8>,
    surv_telemetry: bool,
    /// hashrate-only flips silence_stderr at spawn, a live toggle (config or
    /// the `h` key) must restart the set too.
    hashrate_only: bool,
}

impl SolverSpecFingerprint {
    fn from_snapshot(snapshot: &crate::config::Config, hashrate_only: bool) -> Self {
        Self {
            solver_path: snapshot.solver.solver_binary_path(),
            devices: snapshot.solver.active_devices(),
            ntrims: snapshot.solver.ntrims,
            memory_plan: snapshot.solver.memory_plan,
            surv_telemetry: snapshot.solver.surv_telemetry,
            hashrate_only,
        }
    }
}

/// One persistent --job-stream solver set for the life of a pool session
/// spawned ONCE on login and re-keyed per job over retained stdin.
/// Cycles are attributed to their originating job via the seq map, a straddled
/// cycle (mined under an old job, emitted after the switch) still submits
/// against THAT job's id and target; pools validate a recent-job window, so
/// that is accepted. The map is capped: only the newest SEQ_MAP_CAP jobs can be
/// attributed, older cycles are dropped with a warn (they would be rejected by
/// the pool anyway).
struct JobStreamSession {
    children: SolverChildren,
    /// Next host-chosen job seq (echoed verbatim on cycle lines).
    next_seq: u64,
    /// Recent jobs for straddled-cycle attribution, oldest first.
    // Oldest evicted first; older cycles are unattributable and dropped (the
    // pool would reject them anyway). The mining hash is carried so each cycle
    // can be host-side verified against ITS OWN job's template before
    // submission, a straddled cycle must verify against the old
    // job it was mined under, not the newest one.
    seq_map: VecDeque<(u64, String, u64, [u8; 32])>, // (seq, job_id, target_difficulty, mining_hash)
    /// Spawn-time spec of the running set, the 1 s tick diffs live config
    /// against this and respawns in place on any change.
    spec_fingerprint: SolverSpecFingerprint,
    /// Fingerprint of the last fed job ((job_id, blob, target, xn) + spec
    /// fingerprint at feed time): lets a relogin ADOPT the running set when
    /// the login job is identical, preserving the nonce scan.
    last_job: Option<(String, String, String, String)>,
}

impl JobStreamSession {
    /// Spawn the session's solver set (--job-stream mode) and feed `first` as
    /// its first line (seq 1). The solver waits for that line before touching
    /// VRAM, so spawn-then-feed has no idle-GPU window. A spawn failure leaves
    /// nothing to clean up (spawn_solver_children reaps on its own error
    /// paths); a feed failure kills the freshly spawned set.
    async fn spawn(ctx: &Arc<MiningContext>, first: &crate::pool::PoolJob) -> anyhow::Result<Self> {
        let snapshot = ctx.cfg.load();
        let hashrate_only = ctx.hashrate_only.load(Ordering::Relaxed);
        let spec = solver_spec_for_job(&snapshot, first, hashrate_only)?;
        let children = spawn_solver_children(&spec, &ctx.metrics).await?;
        let mut session = Self {
            children,
            next_seq: 1,
            seq_map: VecDeque::new(),
            spec_fingerprint: SolverSpecFingerprint::from_snapshot(&snapshot, hashrate_only),
            last_job: None,
        };
        if let Err(e) = session.feed_job(first).await {
            session.kill_all(&ctx.metrics).await;
            return Err(anyhow::anyhow!("failed to feed first job to solvers: {e}"));
        }
        Ok(session)
    }

    /// In-session respawn: kill + reap the running set, spawn a fresh
    /// one, and feed `job` as its FIRST line. The seq map and next_seq are
    /// preserved, attribution continuity across respawns; the new set only
    /// knows jobs it is fed from now on (its first line IS the current job).
    /// A spawn or feed failure leaves nothing running: the caller ends the
    /// session (the supervisor's re-login gets fresh work either way).
    async fn respawn(
        &mut self,
        ctx: &Arc<MiningContext>,
        job: &crate::pool::PoolJob,
    ) -> anyhow::Result<()> {
        let snapshot = ctx.cfg.load();
        let hashrate_only = ctx.hashrate_only.load(Ordering::Relaxed);
        // Kill + reap the previous set first, it must release GPU memory before
        // the fresh CUDA contexts initialize (an OOM death is exactly when
        // this path runs).
        self.kill_all(&ctx.metrics).await;
        let spec = solver_spec_for_job(&snapshot, job, hashrate_only)?;
        let children = spawn_solver_children(&spec, &ctx.metrics).await?;
        self.children = children;
        self.spec_fingerprint = SolverSpecFingerprint::from_snapshot(&snapshot, hashrate_only);
        if let Err(e) = self.feed_job(job).await {
            self.kill_all(&ctx.metrics).await;
            return Err(anyhow::anyhow!(
                "failed to feed first job after respawn: {e}"
            ));
        }
        Ok(())
    }

    /// Assign the next seq and record the job in the attribution map (capped).
    fn record_job(&mut self, job: &crate::pool::PoolJob) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        // Cap the map BEFORE inserting so the newest always fits.
        if self.seq_map.len() >= SEQ_MAP_CAP {
            self.seq_map.pop_front();
        }
        // blob_hex is validated as 64 hex chars at pool parse time (parse_job).
        let mining_hash: [u8; 32] = hex::decode(&job.blob_hex)
            .expect("blob_hex is validated hex at parse time")
            .try_into()
            .expect("blob_hex is 64 hex chars");
        self.seq_map.push_back((
            seq,
            job.job_id.clone(),
            job.target_difficulty(),
            mining_hash,
        ));
        seq
    }

    /// Record `job` and write its protocol line to every child's stdin.
    /// Returns Err on a dead writer, the caller decides what that means
    /// (session end or in-place respawn).
    async fn feed_job(&mut self, job: &crate::pool::PoolJob) -> anyhow::Result<()> {
        let seq = self.record_job(job);
        // Remember what was fed, a relogin with an identical job
        // (job_id, blob, target, xn) adopts this set and its nonce scan.
        self.last_job = Some((
            job.job_id.clone(),
            job.blob_hex.clone(),
            job.target_hex.clone(),
            job.xn_hex.clone(),
        ));
        let line = job_stream_line(seq, job);
        use tokio::io::AsyncWriteExt;
        for stdin in self.children.stdins.iter_mut().flatten() {
            stdin.write_all(line.as_bytes()).await?;
            stdin.flush().await?;
        }
        Ok(())
    }

    /// Does the running set's last-fed job exactly match `job`
    /// (job_id, blob/mining hash, target, nonce prefix)? An adopted set must
    /// be solving the identical work, any difference re-keys.
    fn job_matches(&self, job: &crate::pool::PoolJob) -> bool {
        self.last_job
            .as_ref()
            .is_some_and(|(id, blob, target, xn)| {
                *id == job.job_id
                    && *blob == job.blob_hex
                    && *target == job.target_hex
                    && *xn == job.xn_hex
            })
    }

    /// Submit context for a cycle's seq: the job_id to submit against,
    /// the target to filter with, and the mining hash to verify against, all
    /// from the cycle's OWN job. A missing seq (a non --job-stream solver;
    /// cannot happen here) falls back to the newest recorded job. An unknown
    /// seq → None: the caller drops + warns.
    fn lookup(&self, seq: Option<u64>) -> Option<(String, u64, [u8; 32])> {
        let s = match seq {
            Some(s) => s,
            None => {
                return self
                    .seq_map
                    .back()
                    .map(|(_, id, t, h)| (id.clone(), *t, *h));
            }
        };
        self.seq_map
            .iter()
            .find(|(k, _, _, _)| *k == s)
            .map(|(_, id, t, h)| (id.clone(), *t, *h))
    }

    /// Kill + reap the whole set and untrack it from metrics. Every session-
    /// ending path in pool_session goes through this, a return that skips it
    /// orphans live solvers on the GPUs (kill-and-reap rule). Safe to call on
    /// already-exited children: kill is ignored, wait reaps the zombie.
    async fn kill_all(&mut self, metrics: &Metrics) {
        kill_all(&mut self.children.processes, metrics).await;
    }
}

/// Serialize one job as a --job-stream protocol line (solver/jobstream.h):
/// {"type":"job","seq":U64,"mining_hash":"<64 hex>","nonce_prefix":"`<hex>`"}.
/// serde_json guarantees valid JSON and the solver's hand-rolled scanner is
/// field-order independent, so no post-serialization assertion is needed (the
/// Python feeder asserts because it formats by hand). nonce_prefix is always
/// present; empty string means "no constraint", exactly like absent; both
/// PoolJob fields are validated hex at pool parse time. The line is
/// newline-terminated: the protocol is JSONL and both readers are line-based
/// (the solver's std::getline, fake_solver's stdin iteration), a missing '\n'
/// concatenates jobs into one unterminated "line" and every reader blocks on
/// it forever (caught by the archived jobstream straddle gate).
fn job_stream_line(seq: u64, job: &crate::pool::PoolJob) -> String {
    let mut line = serde_json::json!({
        "type": "job",
        "seq": seq,
        "mining_hash": job.blob_hex,
        "nonce_prefix": job.xn_hex,
    })
    .to_string();
    line.push('\n');
    line
}

/// Build the spawn spec for a --job-stream session from a config snapshot and
/// the job being fed at spawn time. The argv mining-hash/target/prefix are
/// overwritten by the first stdin line before any graph launches (the solver
/// waits for it), so they only document the spawn context; per-job share
/// targets are applied HOST-SIDE via the seq map, never by the solver in this
/// mode.
fn solver_spec_for_job(
    snapshot: &crate::config::Config,
    job: &crate::pool::PoolJob,
    hashrate_only: bool,
) -> anyhow::Result<SolverSpec> {
    Ok(SolverSpec {
        solver_path: snapshot.solver.solver_binary_path(),
        devices: snapshot.solver.active_devices(),
        ntrims: snapshot.solver.ntrims,
        memory_plan: snapshot.solver.memory_plan,
        surv_telemetry: snapshot.solver.surv_telemetry,
        mining_hash_hex: job.blob_hex.clone(),
        // Pre-filter at the pool's share target (from the job's little-endian
        // target field, diff 50 today); max(1) guards a zero target. In
        // --job-stream mode the solver ignores this for emission, per-job
        // targets are applied host-side via the seq map.
        share_target: job.target_difficulty().max(1),
        nonce_prefix_hex: if job.xn_hex.is_empty() {
            None
        } else {
            Some(job.xn_hex.clone())
        },
        emit_shares: true,
        silence_stderr: hashrate_only,
        job_stream: true,
    })
}

/// One live pool session: login (the reply carries the first job), then mine
/// every pushed job until the connection dies or shutdown is requested.
///
/// --job-stream persistence: the solver set is spawned ONCE per
/// session, on the first job, and every subsequent job is fed to it over
/// retained stdin as a protocol line (solver/jobstream.h), so a new job does
/// not cost a fresh CUDA context and a ~4–5 s warm-up.
/// Cycles carry their originating job's "seq"; the seq map in JobStreamSession
/// attributes each one to ITS job's id and target, so a cycle mined under an
/// old job still submits against that job (pools validate a recent-job window).
/// Session changes, failover, donation re-login, silence, staleness, shutdown
/// still end the session; the supervisor respawns a fresh login. A fresh pool
/// login is a fresh share context: nothing here persists across re-logins.
/// In-session respawns are different: a solver-set death or a live-tier
/// config change restarts the set in place, kill + spawn + re-feed the current
/// job, without ending the session, bounded by MAX_CONSECUTIVE_RESPAWNS so an
/// OOM loop can't hot-spin.
async fn pool_session(
    ctx: Arc<MiningContext>,
    pool_client: Arc<crate::pool::PoolClient>,
    manager: &crate::config::PoolManager,
    index: usize,
    // Whether the login wallet donates (fixed at login); the boundary check
    // compares the live slot state against it.
    login_donating: bool,
    // A solver set carried from the PREVIOUS session (silence /
    // staleness / donation-boundary relogin). If its last-fed job matches
    // this session's first job AND its spec fingerprint matches the live
    // config, it is adopted, the nonce scan continues instead of
    // restarting at nonce 0. Otherwise it is killed and a fresh set spawns.
    mut carried: Option<JobStreamSession>,
) -> anyhow::Result<PoolSessionEnd> {
    let handles = crate::pool::spawn_session(Arc::clone(&pool_client)).await?;
    // Login succeeded (spawn_session Ok), the connection is proven. Mark the
    // entry verified NOW (xtminer parity): the revert rule must see a healthy
    // pool as known-good while the session runs, not after it ends.
    manager.report_success(index);
    let mut job_rx = handles.job_rx;
    // Keep a submit sender alive for the whole session, dropping every
    // sender would tear the session task down.
    let submit_tx = handles.submit_tx.clone();

    if ctx.shutdown.load(Ordering::Relaxed) {
        // Never orphan a carried set on an early exit.
        if let Some(mut s) = carried.take() {
            s.kill_all(&ctx.metrics).await;
        }
        return Ok(PoolSessionEnd::Done);
    }
    // Pause via API: wait without consuming a job (same semantics as solo).
    while !ctx.metrics.enabled.load(Ordering::Relaxed) && !ctx.shutdown.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    if ctx.shutdown.load(Ordering::Relaxed) {
        // Never orphan a carried set on an early exit.
        if let Some(mut s) = carried.take() {
            s.kill_all(&ctx.metrics).await;
        }
        return Ok(PoolSessionEnd::Done);
    }
    // Never start a job under a stale login wallet (the mid-job check is
    // the 1 s tick in the mining loop below).
    if let Some(end) = donation_boundary_check(&ctx, login_donating) {
        // Donation relogin preserves the set, but only if the next
        // session can adopt it; hand it back via Reconnect, not Done.
        return Ok(match carried.take() {
            Some(session) => PoolSessionEnd::Reconnect {
                session: Box::new(session),
                donation_boundary: true,
            },
            None => end,
        });
    }

    // The login reply already applied the first job; pushes update it.
    let Some(first_job) = pool_client.current_job().await else {
        // No work, kill the carried set rather than orphan it.
        if let Some(mut s) = carried.take() {
            s.kill_all(&ctx.metrics).await;
        }
        anyhow::bail!("no job after pool login");
    };
    info!(
        height = first_job.height,
        target_difficulty = first_job.target_difficulty(),
        "mining pool job"
    );
    ctx.metrics
        .record_template(first_job.height, first_job.target_difficulty());

    // Spawn the session's solver set ONCE: --job-stream mode,
    // fed by the first job below. A spawn failure ends the session, the
    // supervisor relogs in and retries with a fresh config read.
    // Adopt the carried set when it is solving the IDENTICAL job
    // under the same solver spec; else kill it and spawn fresh. The seq
    // map and next_seq are PRESERVED across the adoption (respawn's rule)
    // so straddled cycles still attribute correctly.
    let spec_fp = SolverSpecFingerprint::from_snapshot(
        &ctx.cfg.load(),
        ctx.hashrate_only.load(Ordering::Relaxed),
    );
    let mut session = match carried {
        Some(s) if s.job_matches(&first_job) && s.spec_fingerprint == spec_fp => {
            info!("adopting carried solver set across relogin (nonce scan preserved)");
            s
        }
        Some(mut s) => {
            s.kill_all(&ctx.metrics).await;
            JobStreamSession::spawn(&ctx, &first_job).await?
        }
        None => JobStreamSession::spawn(&ctx, &first_job).await?,
    };
    let mut surv = SurvTracker::new();
    // Crash guard: consecutive in-session deaths WITHOUT a single cycle
    // between them (see MAX_CONSECUTIVE_RESPAWNS). Any parsed cycle from
    // the running set resets it, a solver that produced work before dying
    // may have hit a transient fault (VRAM loss) and is worth another shot.
    let mut consecutive_deaths = 0u32;

    // Mine every pushed job: submit each cycle as a share until the pool
    // pushes a new job (fed over stdin, no respawn), the session ends
    // (job_rx EOF), or the pool goes silent / the job expires. Silence and
    // staleness must return an error, not just break, because breaking
    // only re-reads the same current_job() from the client; a fresh login
    // is what gets new work.
    let mut silence_tick = tokio::time::interval(Duration::from_secs(30));
    loop {
        tokio::select! {
            // 1 s tick: API stop must interrupt a live session (solver
            // children would otherwise keep mining and submitting shares
            // until the pool disconnects), AND the donation slot state is
            // re-checked, a boundary crossed mid-job forces a re-login so
            // shares credit the new wallet (parity with xtminer).
            _ = tokio::time::sleep(Duration::from_secs(1)) => {
                if ctx.shutdown.load(Ordering::Relaxed) {
                    session.kill_all(&ctx.metrics).await;
                    return Ok(PoolSessionEnd::Done);
                }
                if let Some(end) = donation_boundary_check(&ctx, login_donating) {
                    // Preserve the set across the wallet-switch
                    // relogin, the job is unchanged; only the login wallet
                    // differs. DonationBoundary end (from the pre-session
                    // check at 1971) has no session to carry and stays as-is.
                    let _ = end;
                    return Ok(PoolSessionEnd::Reconnect {
                        session: Box::new(session),
                        donation_boundary: true,
                    });
                }
                // Live-tier config changes (ntrims / memory_plan /
                // surv_telemetry, and any other spawn-time spec field) must
                // restart the set in place. Today's per-job rebuild picked
                // them up implicitly on every push; persistent mode diffs the
                // live snapshot against what is RUNNING, once a second. An
                // intentional restart is not a death: reset the crash guard.
                let fresh = SolverSpecFingerprint::from_snapshot(
                    &ctx.cfg.load(),
                    ctx.hashrate_only.load(Ordering::Relaxed),
                );
                if fresh != session.spec_fingerprint {
                    warn!(?fresh, "solver spec changed; respawning in place");
                    let Some(job) = pool_client.current_job().await else {
                        session.kill_all(&ctx.metrics).await;
                        anyhow::bail!("no current job to respawn solvers with");
                    };
                    consecutive_deaths = 0;
                    if let Err(e) = session.respawn(&ctx, &job).await {
                        anyhow::bail!("respawn after spec change failed: {e}");
                    }
                    surv = SurvTracker::new();
                }
            }
            item = session.children.lines_rx.recv() => match item {
                Some((_idx, line)) if line.contains("\"type\":\"cycle\"") => {
                    // {"type":"cycle","seq":K,"nonce":N,...}; "seq" names
                    // the job this cycle was mined under (straddled cycles
                    // carry an OLD seq; see solver/jobstream.h). Malformed
                    // lines are skipped (shared helper), one garbage stdout
                    // line must not end the session.
                    let Some((nonce, difficulty, pow_data, seq)) = parse_cycle_line(&line) else {
                        continue;
                    };
                    // A cycle from the running set proves it is alive and
                    // producing, clear any death streak (crash guard).
                    consecutive_deaths = 0;
                    // Attribute via the seq map, both the submit job_id
                    // AND the difficulty filter come from the cycle's OWN
                    // job, not the current one. A missing seq (a non-
                    // --job-stream solver, cannot happen here) falls back to
                    // the newest recorded job; an unknown seq is dropped with
                    // a warn (the solver never emits one older than its
                    // newest-completed graph).
                    let Some((job_id, target, mining_hash)) = session.lookup(seq) else {
                        warn!(?seq, "cycle with unknown job seq; dropped");
                        continue;
                    };
                    // Host-side proof verification BEFORE submission:
                    // the solver is an untrusted subprocess in the threat model.
                    // Verify against this cycle's own job template, a straddled
                    // cycle verifies against the previous job it was mined under, not
                    // the newest one. The host-computed achieved difficulty gates
                    // submission (the pool recomputes result server-side); if it
                    // diverges from the solver-reported value that is itself a
                    // solver fault worth logging.
                    let verified = crate::verify::check_proof(nonce, &mining_hash, &pow_data);
                    match &verified {
                        Err(e) => {
                            warn!(err = %e, nonce, job_id, "host-side proof verification FAILED; share not submitted (solver fault)");
                            continue;
                        }
                        Ok(achieved) if *achieved < target => {
                            debug!(nonce, difficulty = achieved, solver_reported = difficulty, target, "cycle below its job's pool target (host-verified); not submitted");
                            continue;
                        }
                        Ok(achieved) if *achieved != difficulty => {
                            warn!(nonce, host_verified = achieved, solver_reported = difficulty, "solver-reported difficulty diverges from host verification");
                        }
                        _ => {}
                    }
                    // Submit with the HOST-verified difficulty (the pool recomputes
                    // result server-side; this value is for local bookkeeping).
                    let difficulty = verified.unwrap_or(difficulty);
                    match pool_client.build_submit(&job_id, nonce, difficulty, &pow_data).await {
                        Ok((req, _id)) => {
                            // Console line in every mode, mirroring the accept
                            // notice; the tracing line keeps the file's record.
                            crate::work::highlight_green(&format!(
                                "submitting share job={} nonce={:#018x} difficulty={} | pool: {}",
                                job_id, nonce, difficulty, pool_client.endpoint()
                            ));
                            info!(%job_id, nonce, difficulty, "submitting share");
                            if submit_tx.send(req).is_err() {
                                // Session task is gone, treat as disconnect.
                                session.kill_all(&ctx.metrics).await;
                                return Err(anyhow::anyhow!("pool session ended while submitting"));
                            }
                        }
                        Err(e) => warn!(err = %e, "failed to build pool submit"),
                    }
                }
                Some((idx, line)) => {
                    surv.feed(&line);
                    if let Some(summary) = surv.maybe_report() {
                        // Log-only via warn! (see the solo-path comment).
                        warn!(summary, "solver survival report");
                    }
                    let (dev, shard, _) = &session.children.processes[idx];
                    debug!(%line, device = dev, shard, "solver");
                }
                None => {
                    // Every solver's stdout closed, the set died mid-session.
                    // Respawn IN PLACE: kill + reap, spawn fresh, re-feed
                    // the current job as its first line. A partial death (one of
                    // several GPUs) never fires this arm, the surviving readers
                    // keep the channel open and mining continues on them, same
                    // as today's per-job code. Repeated deaths without any cycle
                    // in between give up: end the session so the supervisor's
                    // re-login (and its failover strikes) take over.
                    let tail = drain_stderr_tail(&session.children.stderr_tail);
                    consecutive_deaths += 1;
                    if consecutive_deaths > MAX_CONSECUTIVE_RESPAWNS {
                        warn!(deaths = consecutive_deaths, "solvers died repeatedly without producing; ending pool session");
                        session.kill_all(&ctx.metrics).await;
                        anyhow::bail!(
                            "solvers died {} times in a row (pool mode){}",
                            consecutive_deaths,
                            tail.last().map(|l| format!("; solver stderr: {l}")).unwrap_or_default()
                        );
                    }
                    let Some(job) = pool_client.current_job().await else {
                        session.kill_all(&ctx.metrics).await;
                        anyhow::bail!("no current job to respawn solvers with");
                    };
                    warn!(
                        deaths = consecutive_deaths,
                        height = job.height,
                        "solver set died mid-session; respawning in place{}",
                        tail.last().map(|l| format!(" (last stderr: {l})")).unwrap_or_default()
                    );
                    if let Err(e) = session.respawn(&ctx, &job).await {
                        anyhow::bail!("respawn after solver death failed: {e}");
                    }
                    surv = SurvTracker::new();
                },
            },
            maybe_seq = job_rx.recv() => match maybe_seq {
                Some(_) => {
                    // New job pushed, feed it to the running set over
                    // stdin (no respawn). The pool already applied it to
                    // current_job before sending this notification.
                    let Some(job) = pool_client.current_job().await else {
                        session.kill_all(&ctx.metrics).await;
                        anyhow::bail!("job push without a job");
                    };
                    info!(
                        height = job.height,
                        target_difficulty = job.target_difficulty(),
                        "mining pool job"
                    );
                    ctx.metrics
                        .record_template(job.height, job.target_difficulty());
                    if let Err(e) = session.feed_job(&job).await {
                        // A dead stdin writer means the set died between the last
                        // cycle and now: the same respawn path as a stdout
                        // close; a blocked/dead writer must map to "solver died"
                        // handling, never a stuck session. The pushed job IS the
                        // current one, so re-feeding it after respawn is exact.
                        consecutive_deaths += 1;
                        if consecutive_deaths > MAX_CONSECUTIVE_RESPAWNS {
                            warn!(err = %e, deaths = consecutive_deaths, "solvers died repeatedly without producing; ending pool session");
                            session.kill_all(&ctx.metrics).await;
                            anyhow::bail!("pool solvers died mid-session: {e}");
                        }
                        warn!(err = %e, deaths = consecutive_deaths, height = job.height, "solver set lost on feed; respawning in place");
                        if let Err(e) = session.respawn(&ctx, &job).await {
                            anyhow::bail!("respawn after feed failure failed: {e}");
                        }
                        surv = SurvTracker::new();
                    }
                }
                None => {
                    // Reader task dropped the sender (pool disconnected).
                    // Kill the share-mode solvers FIRST: they never exit on
                    // their own and the next session will claim the same GPUs.
                    session.kill_all(&ctx.metrics).await;
                    return Err(anyhow::anyhow!("pool session ended"));
                }
            },
            _ = silence_tick.tick() => {
                if pool_client.is_silent().await {
                    warn!("pool silent for >120s; relogging in");
                    // Preserve the running set, the relogin re-keys
                    // nothing when the job is unchanged (verified at adoption).
                    return Ok(PoolSessionEnd::Reconnect {
                        session: Box::new(session),
                        donation_boundary: false,
                    });
                }
                // The connection can stay alive on submit replies alone while
                // the job itself expires server-side ("Job not found"). If no
                // NEW job has arrived for JOB_STALE_SECS, tear down and let
                // mining_supervisor relogin, a fresh login is what gets work.
                // The solver set is carried, not killed, the next
                // session adopts it if the fresh login's job is identical
                if pool_client.job_is_stale().await {
                    warn!("no new job from pool for >10m; relogging in (job may have expired)");
                    return Ok(PoolSessionEnd::Reconnect {
                        session: Box::new(session),
                        donation_boundary: false,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The orphan-guard probe below spawns a std::process::Command, whose
    // pre_exec comes from this trait (tokio's Command has an inherent one).
    #[cfg(target_os = "linux")]
    use std::os::unix::process::CommandExt;

    /// The orphan guard must actually arm PR_SET_PDEATHSIG on spawned
    /// children: spawn a probe with the same pre_exec hook production uses
    /// and have it report its own death-signal setting back. python3 is an
    /// established test dependency of this repo (the archived fake-solver harness,
    /// solver/cleanroom/parity.py); ctypes keeps the probe free of extra
    /// tooling. A missing interpreter skips loudly rather than passing blind.
    #[cfg(target_os = "linux")]
    #[test]
    fn orphan_guard_arms_pdeathsig_on_spawned_children() {
        let mut cmd = std::process::Command::new("python3");
        // PR_GET_PDEATHSIG is option 2 (option 1 is SET, calling it with a
        // pointer arg would EINVAL or arm a garbage signal). Pointer form via
        // byref: without argtypes ctypes passes the CArgObject through as-is.
        cmd.arg("-c")
            .arg("import ctypes; s=ctypes.c_int(0); r=ctypes.CDLL('libc.so.6').prctl(2, ctypes.byref(s)); print(f'{r} {s.value}')");
        unsafe {
            // Safe: same contract as the production call site, arm_orphan_guard
            // is a single prctl syscall (async-signal-safe).
            cmd.pre_exec(arm_orphan_guard);
        }
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("SKIP orphan_guard test: python3 not found on PATH");
                return;
            }
            Err(e) => panic!("spawn python3 probe: {e}"),
        };
        assert!(
            out.status.success(),
            "probe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        // Probe prints "<prctl_rc> <armed_signal>".
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut fields = stdout.split_whitespace();
        let rc: i64 = fields.next().unwrap_or("missing").parse().unwrap_or(-1);
        let armed: i64 = fields.next().unwrap_or("missing").parse().unwrap_or(-1);
        assert_eq!(rc, 0, "PR_GET_PDEATHSIG failed in probe");
        assert_eq!(
            armed,
            libc::SIGTERM as i64,
            "PR_SET_PDEATHSIG not armed on child (got {armed}, want SIGTERM)"
        );
    }

    #[test]
    fn template_stale_at_equal_height() {
        // Template fetched at tip 100 has height 101. When the chain tip
        // reaches 101, the template's prev_hash stops matching, it is
        // stale even though the tip hasn't advanced PAST the template height.
        assert!(template_stale(101, 101));
        assert!(template_stale(102, 101));
        assert!(!template_stale(100, 101));
    }

    #[test]
    fn parse_cycle_line_accepts_a_valid_cycle() {
        let line = r#"{"type":"cycle","nonce":42,"difficulty":194,"pow_data_hex":"0000ff"}"#;
        // Solo/argv solvers never emit "seq"; it parses as None.
        let (nonce, difficulty, pow, seq) = parse_cycle_line(line).expect("valid cycle parses");
        assert_eq!(nonce, 42);
        assert_eq!(difficulty, 194);
        assert_eq!(pow, vec![0x00, 0x00, 0xff]);
        assert_eq!(seq, None);
    }

    #[test]
    fn parse_cycle_line_reads_job_stream_seq() {
        // --job-stream cycle lines carry the originating job's seq,
        // the pool path attributes straddled cycles to their own job via it.
        let line = serde_json::json!({
            "type": "cycle",
            "seq": 7,
            "nonce": 42,
            "difficulty": 194,
            "pow_data_hex": "0000ff"
        })
        .to_string();
        let (nonce, difficulty, pow, seq) =
            parse_cycle_line(&line).expect("job-stream cycle parses");
        assert_eq!(nonce, 42);
        assert_eq!(difficulty, 194);
        assert_eq!(pow, vec![0x00, 0x00, 0xff]);
        assert_eq!(seq, Some(7));
    }

    #[test]
    fn parse_cycle_line_rejects_malformed_seq() {
        // A present-but-malformed seq fails the whole line (same skip rule as
        // any other field), never a silent fallback.
        let line = serde_json::json!({
            "type": "cycle",
            "seq": "seven",
            "nonce": 42,
            "difficulty": 194,
            "pow_data_hex": "0000ff"
        })
        .to_string();
        assert!(parse_cycle_line(&line).is_none(), "string seq must fail");
    }

    #[test]
    fn job_stream_line_is_valid_protocol_json() {
        // Host-side half of the --job-stream contract (solver/jobstream.h):
        // valid JSON, all four fields present, nonce_prefix always emitted
        // (empty string = no constraint, exactly like absent). The solver's
        // scanner is field-order independent; these asserts pin the shape.
        let job = crate::pool::PoolJob {
            job_id: "c29job00000001".into(),
            blob_hex: "ab".repeat(32),
            height: 1,
            target_hex: "b81e85eb51b81e05".into(),
            xn_hex: String::new(),
        };
        let line = job_stream_line(3, &job);
        let v: serde_json::Value = serde_json::from_str(&line).expect("valid JSON");
        assert_eq!(v["type"], "job");
        assert_eq!(v["seq"], 3);
        assert_eq!(v["mining_hash"], job.blob_hex);
        assert_eq!(v["nonce_prefix"], "");

        // A prefixed job carries its xn verbatim.
        let mut prefixed = job.clone();
        prefixed.xn_hex = "0a1b".into();
        let v: serde_json::Value =
            serde_json::from_str(&job_stream_line(4, &prefixed)).expect("valid JSON");
        assert_eq!(v["nonce_prefix"], "0a1b");
    }

    #[test]
    fn seq_map_lookup_attributes_straddled_cycles() {
        // A cycle's submit context comes from its own job, so an older seq
        // resolves to that job's id and target, not the newest one. The
        // mining hash travels with the entry so host-side verification checks
        // each cycle against its own job's template; distinct
        // hashes per job pin that straddled cycles get the older hash.
        let (_tx, rx) = tokio::sync::mpsc::channel::<(usize, String)>(1);
        let mut session = JobStreamSession {
            children: SolverChildren {
                processes: vec![],
                stdins: None,
                lines_rx: rx,
                stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
            },
            next_seq: 3,
            seq_map: VecDeque::from([
                (1u64, "job-1".to_string(), 50u64, [0x11u8; 32]),
                (2, "job-2".to_string(), 7, [0x22u8; 32]),
            ]),
            // Synthetic session for lookup/record_job, no real spawn, so the
            // fingerprint is just a default-snapshot value.
            spec_fingerprint: SolverSpecFingerprint::from_snapshot(
                &crate::config::Config::default(),
                false,
            ),
            last_job: None,
        };
        // Straddled cycle under the previous job → its id, target and hash.
        assert_eq!(
            session.lookup(Some(1)),
            Some(("job-1".into(), 50, [0x11u8; 32]))
        );
        assert_eq!(
            session.lookup(Some(2)),
            Some(("job-2".into(), 7, [0x22u8; 32]))
        );
        // Unknown seq (older than the capped window) → None: caller drops + warns.
        assert_eq!(session.lookup(Some(99)), None);
        // Missing seq (a non --job-stream solver) → newest recorded job.
        assert_eq!(
            session.lookup(None),
            Some(("job-2".into(), 7, [0x22u8; 32]))
        );

        // Capping: the map holds at most SEQ_MAP_CAP entries, oldest evicted
        // first, a cycle older than the window is unattributable (the pool
        // would reject it anyway).
        for i in 3..=SEQ_MAP_CAP + 2 {
            let job = crate::pool::PoolJob {
                job_id: format!("job-{i}"),
                blob_hex: "ab".repeat(32),
                height: i as u64,
                target_hex: "b81e85eb51b81e05".into(),
                xn_hex: String::new(),
            };
            session.record_job(&job);
        }
        assert_eq!(session.seq_map.len(), SEQ_MAP_CAP);
        // job-1 (seq 1) is long evicted; the newest seq resolves.
        let (newest_seq, newest_id, newest_target, newest_hash) = session.seq_map.back().unwrap();
        assert_eq!(
            session.lookup(Some(*newest_seq)),
            Some((newest_id.clone(), *newest_target, *newest_hash))
        );
        // record_job decodes blob_hex into the entry's mining hash.
        let decoded: [u8; 32] = hex::decode("ab".repeat(32)).unwrap().try_into().unwrap();
        assert_eq!(*newest_hash, decoded);
        assert_eq!(session.lookup(Some(1)), None);
    }

    #[test]
    fn parse_cycle_line_skips_malformed_lines() {
        // A malformed line must not hard-fail the whole cycle, and must not
        // leak the running solver set; the solo and pool paths both skip it.
        // both paths now skip them.
        assert!(parse_cycle_line("not json at all").is_none());
        assert!(parse_cycle_line(r#"{"type":"progress","graphs":5}"#).is_none());
        assert!(
            parse_cycle_line(r#"{"type":"cycle"}"#).is_none(),
            "no nonce"
        );
        assert!(
            parse_cycle_line(r#"{"type":"cycle","nonce":1,"difficulty":2}"#).is_none(),
            "no pow_data_hex"
        );
        assert!(
            parse_cycle_line(r#"{"type":"cycle","nonce":1,"difficulty":2,"pow_data_hex":"zz"}"#)
                .is_none(),
            "non-hex pow_data"
        );
    }

    #[test]
    fn manager_pools_differ_sees_enabled_toggle() {
        // identity() deliberately excludes `enabled` (reload_key carryover),
        // so an enable/disable-only edit must still be seen by the reload
        // diff, so an enable/disable-only edit is seen on its own, not at some
        let entry = crate::config::PoolEntry {
            work_source: "stratum".into(),
            url: "p:1".into(),
            enabled: true,
            worker_id: "w".into(),
            wallet_address: String::new(),
            worker_separator: String::new(),
            pass: String::new(),
        };
        let manager = crate::config::PoolManager::new(vec![entry.clone()]);
        let mut want = entry.clone();
        assert!(!manager_pools_differ(&manager, &[want.clone()]));

        want.enabled = false;
        assert!(
            manager_pools_differ(&manager, &[want]),
            "an enabled→disabled toggle must be detected"
        );
    }

    #[test]
    fn spec_fingerprint_tracks_live_tier_changes() {
        // Any change to a spawn-time field must produce a DIFFERENT
        // fingerprint, that diff is what triggers the in-place respawn on the
        // 1 s tick. Unrelated fields must not (no spurious respawns).
        let cfg = crate::config::Config::default();
        let base = SolverSpecFingerprint::from_snapshot(&cfg, false);

        let mut changed = cfg.clone();
        changed.solver.ntrims += 1;
        assert_ne!(
            SolverSpecFingerprint::from_snapshot(&changed, false),
            base,
            "ntrims"
        );

        let mut changed = cfg.clone();
        changed.solver.memory_plan = Some(2);
        assert_ne!(
            SolverSpecFingerprint::from_snapshot(&changed, false),
            base,
            "memory_plan"
        );

        let mut changed = cfg.clone();
        changed.solver.surv_telemetry = true;
        assert_ne!(
            SolverSpecFingerprint::from_snapshot(&changed, false),
            base,
            "surv_telemetry"
        );

        let mut changed = cfg.clone();
        changed.solver.path.push_str("-alt");
        assert_ne!(
            SolverSpecFingerprint::from_snapshot(&changed, false),
            base,
            "path"
        );

        // hashrate-only flips silence_stderr at spawn, a diff too.
        assert_ne!(
            SolverSpecFingerprint::from_snapshot(&cfg, true),
            base,
            "hashrate_only"
        );

        let mut changed = cfg.clone();
        changed.mining.wallet_address = "tari1other".into();
        assert_eq!(
            SolverSpecFingerprint::from_snapshot(&changed, false),
            base,
            "unrelated field"
        );

        // Identical snapshot → identical fingerprint.
        assert_eq!(SolverSpecFingerprint::from_snapshot(&cfg, false), base);
    }
}

#[cfg(test)]
mod surv_tracker_tests {
    use super::*;

    fn surv_line(nonce: u64, over: u64) -> String {
        let inp = 1u64 << 20;
        let outs = [inp, inp / 2, inp / 4, inp / 8, 12u64, 10u64];
        let mut inp2 = inp;
        let stages: Vec<String> = outs
            .iter()
            .enumerate()
            .map(|(sid, out)| {
                let s = format!(
                    r#"{{"id":{},"in":{},"out":{},"over":{},"maxbkt":100,"nbkts":8}}"#,
                    sid, inp2, out, over
                );
                inp2 = *out;
                s
            })
            .collect();
        format!(
            r#"{{"type":"surv","nonce":{},"nedges":{},"stages":[{}]}}"#,
            nonce,
            inp2,
            stages.join(",")
        )
    }

    #[test]
    fn tracker_ignores_non_surv_lines() {
        let mut t = SurvTracker::new();
        t.feed(r#"{"type":"progress","graphs":1}"#);
        t.feed("garbage");
        t.feed(r#"{"type":"cycle","nonce":0,"difficulty":1,"pow_data_hex":"00"}"#);
        assert_eq!(t.fed, 0);
    }

    #[test]
    fn tracker_reports_after_interval_with_fractions() {
        let mut t = SurvTracker::new();
        for n in 0..SURV_REPORT_EVERY {
            t.feed(&surv_line(n, 0));
        }
        assert_eq!(t.fed as usize, SURV_REPORT_EVERY as usize);
        let report = t.maybe_report().expect("first report fires");
        assert!(report.contains("[memory-plan] surv n=128"));
        assert!(report.contains("seed=1.000"));
        assert!(report.contains("trim="));
        assert!(report.contains("warnings: none"));
        // Not again until the next interval.
        assert!(t.maybe_report().is_none());
    }

    #[test]
    fn tracker_surfaces_p2_overflow_warnings() {
        let mut t = SurvTracker::new();
        // Stage 0 (seed) cap is DUCK_EDGES_A = 132,096; maxbkt 200_000 > cap.
        let line = surv_line(0, 0).replacen("\"maxbkt\":100", "\"maxbkt\":200000", 1);
        for n in 0..SURV_REPORT_EVERY {
            t.feed(&line.replacen("\"nonce\":0", &format!("\"nonce\":{}", n), 1));
        }
        let report = t.maybe_report().expect("report fires");
        assert!(report.contains("P2"), "expected P2 warning in {report}");
    }

    #[test]
    fn merge_rocm_libs_appends_missing_dirs_only() {
        // Salad/WSL bridge entries must survive, untouched and in place.
        let existing = "/opt/rocm-host/lib:/usr/lib/wsl/lib:/opt/rocm-wsl/lib";
        let merged = merge_rocm_libs(Some(existing), &["/opt/rocm-7.2.0/lib".to_string()])
            .expect("a new dir was added");
        assert_eq!(merged, format!("{existing}:/opt/rocm-7.2.0/lib"));

        // Already listed: nothing to add → None (env left untouched).
        let none = merge_rocm_libs(
            Some("/opt/rocm-7.2.0/lib"),
            &["/opt/rocm-7.2.0/lib".to_string()],
        );
        assert!(none.is_none());

        // No inherited value at all: the dirs become the whole list.
        let fresh = merge_rocm_libs(
            None,
            &[
                "/opt/rocm-6.4.0/lib".to_string(),
                "/opt/rocm-host/lib".to_string(),
            ],
        )
        .expect("dirs added");
        assert_eq!(fresh, "/opt/rocm-6.4.0/lib:/opt/rocm-host/lib");

        // Empty existing value behaves like None (no stray colons).
        let empty = merge_rocm_libs(Some(""), &["/opt/rocm-7.2.0/lib".to_string()]);
        assert_eq!(empty.as_deref(), Some("/opt/rocm-7.2.0/lib"));

        // No ROCm dirs found: nothing to do.
        assert!(merge_rocm_libs(Some(existing), &[]).is_none());
    }
}
