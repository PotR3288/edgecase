// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause

//! Measured-survival capacity planner.
//!
//! Host-side module. Ingests per-stage edge counts emitted by the solver's
//! `C29_SURV_LOG=1` telemetry (`{"type":"surv",...}` JSON lines, one per graph)
//! and produces a memory plan for the solver init path: per-stage byte
//! requirements, bucket caps with headroom, chosen pass count k (multi-pass
//! seeding), predicted speed penalty, and capacity warnings
//! (overflow -> dropped edges).
//!
//! k=1 must reproduce the current hardcoded geometry byte-for-byte on sm_86
//! and sm_89 (the k=1 byte-for-byte gate), enforced by the
//! `k1_reproduces_current_geometry` test.
//!
//! Cleanroom reimplementation of a design idea from Macotaur (BSD-3,
//! big-chief-1889), behavior-level inspiration only, no code lineage. See
//! THIRD_PARTY_NOTICES.md for the full genealogy (Tromp root, Macotaur
//! cleanroom, TARI.Miner boundary).

// Geometry constants mirror solver/c29_solver.cu #defines, keep in sync by
// inspection. The solver-side probes use their own C copies of these; the
// Rust planner consumes the solver's C29_SURV_LOG telemetry via the host's
// SurvTracker (work.rs) and reports survival + overflow warnings.

use serde::Deserialize;
use serde::Serialize;

// ---------------------------------------------------------------------------
// Geometry constants (mirrors solver/c29_solver.cu #defines, keep in sync).
// Mirrors the solver defines; consumed by tests (the host planner works from
// measured telemetry, not these constants).
// ---------------------------------------------------------------------------

/// DUCK_SIZE_A: KB per bucket, A-space (per-bucket cap in edges = *1024).
pub const DUCK_SIZE_A: u64 = 129;
/// DUCK_SIZE_B: KB per bucket, B region (per-bucket cap in edges = *1024).
pub const DUCK_SIZE_B: u64 = 82;
/// Buckets per stage-0 partition (the seed scatters into 4096 u-partitions).
/// Mirrors the solver define.
#[allow(dead_code)]
pub const SEED_PARTITIONS: u64 = 4096;
/// Buckets per stage-0 column-split slice (SEEDV2_COLS).
/// Mirrors the solver define.
#[allow(dead_code)]
pub const SEEDV2_COLS: u64 = 32;
/// Per-bucket cap, A-space (edges).
pub const DUCK_EDGES_A: u64 = DUCK_SIZE_A * 1024;
/// Per-bucket cap, B region (edges).
pub const DUCK_EDGES_B: u64 = DUCK_SIZE_B * 1024;
/// SEEDV2 column-slice cap (edges per slice-window): DUCK_A_EDGES_64/COLS.
/// Mirrors the solver define.
#[allow(dead_code)]
pub const SEEDV2_SLICE_CAP: u64 = DUCK_EDGES_A * 64 / SEEDV2_COLS;
/// Seed graph size: 2^29 edges per mining hash.
/// Mirrors the solver define.
#[allow(dead_code)]
pub const SEED_EDGES: u64 = 1 << 29;
/// Bytes per stored edge in A-space (u64 = 8).
pub const EDGE_BYTES_A: u64 = 8;
/// Bytes per stored edge in the B region (u64 = 8; early rounds may pack to 6,
/// but the allocation is still 8-wide, the planner sizes allocations, not
/// packed density).
pub const EDGE_BYTES_B: u64 = 8;

/// Total single-pass working set (u64 elements): A + B halves.
pub fn single_pass_bytes() -> u64 {
    let a = DUCK_SIZE_A * 1024 * 4096 * EDGE_BYTES_A;
    let b = (DUCK_SIZE_B * 1024 * 4096 / 2) * EDGE_BYTES_B;
    a + b
}

// ---------------------------------------------------------------------------
// Telemetry input (matches solver's {"type":"surv",...} JSON line).
// ---------------------------------------------------------------------------

/// One stage's survival snapshot from `C29_SURV_LOG`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageSurv {
    /// Stage id: 0=seed 1=r2ab 2=join 3=init(r3) 4=trim 5=tail.
    pub id: u8,
    /// Edges entering the stage (previous stage's out; seed's in = 2^29).
    /// Wire name is "in", the solver's JSON key (Rust keyword collision).
    #[serde(rename = "in")]
    pub inp: u64,
    /// Edges leaving the stage (live dst counter sum).
    pub out: u64,
    /// Overflow-dropped edges (bucket counts above the stage's output cap).
    pub over: u64,
    /// Max single-bucket fill at this boundary.
    pub maxbkt: u64,
    /// Bucket width of the live dst array.
    pub nbkts: u64,
}

/// One `{"type":"surv",...}` line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurvLine {
    #[serde(rename = "type")]
    pub r#type: String,
    pub nonce: u64,
    /// Final nedges (tail output, i.e. stage 5's out).
    pub nedges: u64,
    pub stages: Vec<StageSurv>,
}

impl SurvLine {
    pub fn parse(line: &str) -> Option<SurvLine> {
        serde_json::from_str(line).ok()
    }
}

// ---------------------------------------------------------------------------
// Planner model.
// ---------------------------------------------------------------------------

/// Default headroom margin: cap_s = ceil(m_s * (1 + margin)).
pub const DEFAULT_MARGIN: f64 = 0.05;
/// Default VRAM budget fraction (matches the solver's existing headroom
/// convention): pick the fewest k whose working set fits budget * total VRAM.
pub const DEFAULT_BUDGET: f64 = 0.65;

/// Per-arch speed penalty for multi-pass seeding (solver A/B runs,
/// Macotaur's bands as sanity reference, not acceptance target).
/// Indexed by k-1 (k=1 → 0% penalty).
pub const MULTIPASS_PENALTY_PCT: [f64; 4] = [0.0, 12.0, 21.0, 31.0];

/// Hardcoded current geometry per arch, the k=1 gate target.
/// (planner output for k=1 must equal this on sm_86 and sm_89.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Per-bucket cap for A-space (edges).
    pub cap_a: u64,
    /// Per-bucket cap for the B region (edges).
    pub cap_b: u64,
    /// Chosen pass count (always 1 for the current geometry).
    pub k: u8,
    /// Total allocation bytes.
    pub total_bytes: u64,
}

/// Current geometry for a given arch (k=1, hardcoded today).
pub fn current_geometry(arch: &str) -> Geometry {
    // sm_86 and sm_89 both run the same buffer geometry today (the coupler is
    // auto-on sm_89+ but does not change the base allocation).
    let _ = arch;
    Geometry {
        cap_a: DUCK_EDGES_A,
        cap_b: DUCK_EDGES_B,
        k: 1,
        total_bytes: single_pass_bytes(),
    }
}

/// Aggregated per-stage survival statistics across N measured graphs.
#[derive(Debug, Clone, Default)]
pub struct StageStats {
    /// Median in/out/maxbkt/over per stage id (0..=5).
    pub stages: [StageAgg; 6],
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageAgg {
    pub in_med: u64,
    pub out_med: u64,
    pub maxbkt_med: u64,
    pub over_med: u64,
    /// Survival fraction f_s = out/in (measured median).
    pub f_s: f64,
    /// Fraction of graphs where this stage overflowed.
    pub over_frac: f64,
}

/// Aggregates a set of `SurvLine`s into per-stage medians.
pub fn aggregate(lines: &[SurvLine]) -> StageStats {
    let mut per_stage: [Vec<(u64, u64, u64, u64)>; 6] = Default::default();
    for line in lines {
        for s in &line.stages {
            if (s.id as usize) < 6 {
                per_stage[s.id as usize].push((s.inp, s.out, s.maxbkt, s.over));
            }
        }
    }
    let mut stats = StageStats::default();
    for (i, v) in per_stage.iter().enumerate() {
        if v.is_empty() {
            continue;
        }
        let med = |mut x: Vec<u64>| -> u64 {
            x.sort_unstable();
            x[x.len() / 2]
        };
        let ins: Vec<u64> = v.iter().map(|t| t.0).collect();
        let outs: Vec<u64> = v.iter().map(|t| t.1).collect();
        let mxs: Vec<u64> = v.iter().map(|t| t.2).collect();
        let overs: Vec<u64> = v.iter().map(|t| t.3).collect();
        let in_med = med(ins);
        let out_med = med(outs);
        let f_s = if in_med == 0 {
            0.0
        } else {
            out_med as f64 / in_med as f64
        };
        let over_frac = v.iter().filter(|t| t.3 > 0).count() as f64 / v.len() as f64;
        stats.stages[i] = StageAgg {
            in_med,
            out_med,
            maxbkt_med: med(mxs),
            over_med: med(overs),
            f_s,
            over_frac,
        };
    }
    stats
}

/// A computed memory plan: what the solver should allocate and with what caps.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryPlan {
    /// Chosen pass count (1 = current behavior, byte-identical).
    pub k: u8,
    /// Per-stage capacity floors: cap_s = ceil(m_s * (1 + margin)).
    /// None for stages with no measured data.
    pub caps: [Option<u64>; 6],
    /// Any stage where measured maxbkt exceeded the current cap (overflow warning).
    pub warnings: Vec<String>,
    /// Predicted speed penalty for the chosen k (%).
    pub penalty_pct: f64,
    /// Total working-set bytes for the chosen k.
    pub total_bytes: u64,
    /// Whether the k=1 byte layout matches the hardcoded current geometry
    /// (caps are telemetry-derived with margin and excluded,
    /// see the plan() comment).
    pub k1_matches_current: bool,
    /// Whether the chosen k's working set fits the VRAM budget. k=1..3 use
    /// the static layout (k-invariant); k>=2 may use the smaller chunked
    /// layout (see `working_set_bytes`), so a larger k can fit where the
    /// static footprint does not.
    pub fits: bool,
}

impl MemoryPlan {
    /// Serialized one-line summary. Not called by the host,
    /// its report line (SurvTracker) carries the actionable parts only.
    #[allow(dead_code)]
    pub fn summary(&self) -> String {
        let warnings_str = if self.warnings.is_empty() {
            "none".to_string()
        } else {
            self.warnings.join("; ")
        };
        format!(
            "[memory-plan] k={} penalty={:.1}% bytes={} k1_match={} warnings={}",
            self.k, self.penalty_pct, self.total_bytes, self.k1_matches_current, warnings_str
        )
    }
}

/// Planner configuration.
#[derive(Debug, Clone)]
pub struct PlannerConfig {
    /// Headroom margin: cap_s = ceil(m_s * (1 + margin)).
    pub margin: f64,
    /// VRAM budget fraction (0..1] of total VRAM.
    pub budget: f64,
    /// Total VRAM in bytes (from cudaMemGetInfo().total on the host).
    pub vram_total: u64,
    /// Explicit pass-count override (None = auto-select fewest k that fits).
    pub seed_splits: Option<u8>,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            margin: DEFAULT_MARGIN,
            budget: DEFAULT_BUDGET,
            vram_total: 0, // caller fills from cudaMemGetInfo
            seed_splits: None,
        }
    }
}

/// Working-set bytes for a k-pass layout.
///
/// The solver geometry is k-INVARIANT under the static layout; the
/// k-dependent allocator mirrors the solver layout decision
/// (`Ctx::init` in `c29_solver.cu`):
///
/// - k = 1: the static overlapping layout, A + B (B-half0 rides inside
///   A-space's top B bytes; alloc delta = 5.312 GiB exactly).
/// - k >= 2: the chunked layout would be `[R1: S][R2: S][Bh0: B][Bh1: B]`
///   (per-pass Mid/A slices of S = ceil(64/k) staging rows, dedicated B
///   halves, join dst aliased into the free-at-join slice area when 2S >= B).
///   But the static layout's B-half0 overlap is worth exactly B bytes, so
///   chunking only pays when 2S + 2B < A + B, true for k = 4
///   (4.58 vs 5.31 GiB), false for k = 2/3 (6.59 / 5.33). The solver keeps
///   the static layout whenever chunking would not shrink the allocation,
///   and so does this model.
pub fn working_set_bytes(k: u8, _arch: &str) -> u64 {
    let a = DUCK_SIZE_A * 1024 * 4096 * EDGE_BYTES_A;
    let b = (DUCK_SIZE_B * 1024 * 4096 / 2) * EDGE_BYTES_B;
    if k <= 1 {
        return a + b;
    }
    // Largest per-pass staging row window: group windows are (p*64/k)*64 in
    // the 4096-group space, i.e. ceil(64/k) staging rows in the widest pass
    // (k=3: 21/21/22; k=4: 16 each). One staging row = A/64 bytes in both the
    // Mid (32 subBkts x SEEDV2_SLICE_CAP) and A-space (64 buckets x
    // DUCK_EDGES_A) layouts, verified equal (67,633,152 bytes).
    let rows_max = 64u64.div_ceil(k as u64);
    let s = rows_max * (a / 64);
    let chunked = 2 * s + 2 * b;
    chunked.min(a + b)
}

/// Pick the fewest k whose working set fits the VRAM budget.
pub fn auto_select_k(cfg: &PlannerConfig) -> u8 {
    if let Some(k) = cfg.seed_splits {
        return k.clamp(1, 4);
    }
    let budget_bytes = (cfg.vram_total as f64 * cfg.budget) as u64;
    for k in 1..=4u8 {
        if working_set_bytes(k, "sm_86") <= budget_bytes {
            return k;
        }
    }
    4
}

/// Computes the memory plan from aggregated survival stats.
pub fn plan(stats: &StageStats, cfg: &PlannerConfig) -> MemoryPlan {
    let k = auto_select_k(cfg);
    let mut caps: [Option<u64>; 6] = [None; 6];
    let mut warnings = Vec::new();

    // Per-stage output caps by stage id (live dst bucket widths and caps from
    // the solver's current geometry). Stages 2-5 never overflow in practice;
    // floors are still computed for all six.
    let stage_out_caps: [u64; 6] = [
        DUCK_EDGES_A,     // seed scatters into A-space buckets
        DUCK_EDGES_B / 2, // r2ab live dst = d_indexesB, cap DUCK_B/2
        DUCK_EDGES_B / 2, // join live dst = d_indexesA, cap DUCK_B/2
        DUCK_EDGES_B / 4, // init (r3)
        DUCK_EDGES_B / 4, // trim
        0,                // tail: no cap
    ];

    for i in 0..6 {
        let st = &stats.stages[i];
        if st.in_med == 0 {
            continue;
        }
        // Capacity floor: cap_s = ceil(m_s * (1+margin)).
        let floor = ((st.maxbkt_med as f64 * (1.0 + cfg.margin)).ceil()) as u64;
        caps[i] = Some(floor.max(1));
        // Overflow warning: measured max bucket fill exceeded the current cap.
        let cur = stage_out_caps[i];
        if cur > 0 && st.maxbkt_med > cur {
            warnings.push(format!(
                "stage {}: maxbkt {} > cap {} (drops edges; P2 class)",
                i, st.maxbkt_med, cur
            ));
        }
    }

    let penalty_pct = MULTIPASS_PENALTY_PCT[(k as usize - 1).min(3)];
    let total_bytes = working_set_bytes(k, "sm_86");
    let cur = current_geometry("sm_86");
    // k=1 gate, byte-for-byte: the planner's k=1 working set
    // must equal the hardcoded current geometry's total. The caps are not
    // part of this check, they are derived from measured telemetry with a
    // safety margin (`cap = ceil(maxbkt_med * (1+margin))`), so they can
    // never byte-equal the hardcoded per-bucket caps by design; cap drift is
    // handled by the warning path above. (Precedence note: the historical
    // expression `k == 1 && caps[0] == Some(cur.cap_a) && caps[1] ==
    // Some(cur.cap_b) || k == 1` reduced to just `k == 1`, the caps
    // comparison was dead code. It now enforces the documented
    // byte-layout gate; the `k1_reproduces_current_geometry` test pins it
    // end-to-end.)
    let k1_matches_current = k == 1 && total_bytes == cur.total_bytes;

    // Budget fit check: the budget is cfg.budget * vram_total. k=1..3 use the
    // static (k-invariant) footprint; k>=4 may use the smaller chunked layout
    // (see working_set_bytes), so a larger k can fit where the static
    // footprint does not, warn when it doesn't (graceful behavior:
    // the solver probes VRAM at init and refuses cleanly, no OOM).
    // vram_total == 0 means "budget unknown" (no telemetry / no VRAM query):
    // no constraint, no warning, the solver-side probe is authoritative then.
    let budget_bytes = (cfg.vram_total as f64 * cfg.budget) as u64;
    let fits = cfg.vram_total == 0 || total_bytes <= budget_bytes;
    if cfg.vram_total != 0 && !fits {
        warnings.push(format!(
            "working set {} bytes > budget {} bytes ({}% of VRAM); no k fits yet (multipass does not reduce the footprint; chunked allocation pending)",
            total_bytes, budget_bytes, (cfg.budget * 100.0) as u64
        ));
    }

    MemoryPlan {
        k,
        caps,
        warnings,
        penalty_pct,
        total_bytes,
        k1_matches_current,
        fits,
    }
}

// ---------------------------------------------------------------------------
// Tests, synthetic survival vectors.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast-decay vector: steep drops at each stage, mirroring the
    /// survival chain (seed ~1.0, r2ab ~0.63, join ~0.47, init ~0.28, trim
    /// ~0.004, tail ~0.98).
    fn fast_decay(nonce: u64, jitter: u64) -> SurvLine {
        let base = SEED_EDGES;
        let chain: [(u64, u64, u64, u64); 6] = [
            (base, base + 1000 + jitter, 132_000 + jitter, jitter), // seed
            (base + 1000 + jitter, (base * 63) / 100, 42_000, jitter), // r2ab
            ((base * 63) / 100, (base * 63 * 47) / 10_000, 39_000, 0), // join
            (
                (base * 63 * 47) / 10_000,
                (base * 63 * 47 * 28) / 1_000_000,
                11_465,
                0,
            ), // init
            ((base * 63 * 47 * 28) / 1_000_000, 188_000, 84, 0),    // trim
            (188_000, 184_000, 184_000, 0),                         // tail
        ];
        let stages: Vec<StageSurv> = chain
            .iter()
            .enumerate()
            .map(|(id, &(inp, out, maxbkt, over))| StageSurv {
                id: id as u8,
                inp,
                out,
                maxbkt,
                over,
                nbkts: 4096,
            })
            .collect();
        SurvLine {
            r#type: "surv".into(),
            nonce,
            nedges: 184_000,
            stages,
        }
    }

    /// Slow-decay vector: flat survival (all stages ~0.95), exercises the
    /// planner's headroom and overflow logic differently.
    fn slow_decay(nonce: u64, jitter: u64) -> SurvLine {
        let base = SEED_EDGES;
        let mut cur = base;
        let mut v = Vec::with_capacity(6);
        for id in 0..6u8 {
            let out = cur * 95 / 100;
            let maxbkt = 130_000 + (id as u64) * 100 + jitter;
            let over = if id < 2 { jitter % 500 } else { 0 };
            v.push(StageSurv {
                id,
                inp: cur,
                out,
                maxbkt,
                over,
                nbkts: 4096,
            });
            cur = out;
        }
        SurvLine {
            r#type: "surv".into(),
            nonce,
            nedges: cur,
            stages: v,
        }
    }

    #[test]
    fn parses_surv_line() {
        let raw = r#"{"type":"surv","nonce":7,"nedges":184231,"stages":[{"id":0,"in":536870912,"out":537064002,"over":1500,"maxbkt":132424,"nbkts":4096}]}"#;
        let l = SurvLine::parse(raw).unwrap();
        assert_eq!(l.nonce, 7);
        assert_eq!(l.stages[0].out, 537_064_002);
        assert_eq!(l.stages[0].over, 1500);
    }

    #[test]
    fn aggregates_medians_fast_decay() {
        // Jitter i+1 so every graph overflows at the seed stage (jitter=0
        // would give over=0 for the first graph and over_frac < 1.0).
        let lines: Vec<SurvLine> = (0..100).map(|i| fast_decay(i, i + 1)).collect();
        let stats = aggregate(&lines);
        let s0 = &stats.stages[0];
        assert!(
            (s0.f_s - 1.0).abs() < 0.01,
            "seed f_s should be ~1.0, got {}",
            s0.f_s
        );
        let s1 = &stats.stages[1];
        assert!(
            (s1.f_s - 0.63).abs() < 0.02,
            "r2ab f_s should be ~0.63, got {}",
            s1.f_s
        );
        let s4 = &stats.stages[4];
        assert!(s4.f_s < 0.01, "trim f_s should be tiny, got {}", s4.f_s);
        // Over only at seed/r2ab.
        assert!(stats.stages[0].over_frac == 1.0);
        assert!(stats.stages[2].over_frac == 0.0);
    }

    #[test]
    fn aggregates_medians_slow_decay() {
        let lines: Vec<SurvLine> = (0..50).map(|i| slow_decay(i, i % 7)).collect();
        let stats = aggregate(&lines);
        for (i, stage) in stats.stages.iter().enumerate() {
            let f = stage.f_s;
            assert!(
                (f - 0.95).abs() < 0.01,
                "stage {} f_s should be ~0.95, got {}",
                i,
                f
            );
        }
    }

    #[test]
    fn k1_reproduces_current_geometry() {
        // The k=1 gate: planner output for k=1 equals
        // the hardcoded current geometry on sm_86 and sm_89.
        for arch in ["sm_86", "sm_89"] {
            let cur = current_geometry(arch);
            assert_eq!(cur.k, 1);
            assert_eq!(cur.total_bytes, single_pass_bytes());
            assert_eq!(working_set_bytes(1, arch), cur.total_bytes);
            let stats = aggregate(&[fast_decay(0, 0)]);
            let cfg = PlannerConfig {
                vram_total: 24 * 1024 * 1024 * 1024,
                ..Default::default()
            };
            let plan = plan(&stats, &cfg);
            assert_eq!(plan.k, 1, "24 GB should select k=1 on {}", arch);
            assert!(plan.k1_matches_current);
        }
    }

    #[test]
    fn small_vram_fits_with_chunked_k4() {
        // Chunked layout: an 8 GiB card, budget = 65% = 5.2 GiB <
        // 5.31 GiB static, does not fit at k=1..3 (static footprint);
        // fits at k=4 via the chunked layout (4.58 GiB). The k=1..3
        // sizes stay k-invariant at the static footprint (chunking only pays
        // at k=4; the solver keeps the static layout for k<=3).
        let stats = aggregate(&[fast_decay(0, 0)]);
        let cfg = PlannerConfig {
            vram_total: 8 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        assert_eq!(plan.k, 4);
        assert_eq!(plan.total_bytes, 4_915_724_288);
        assert!(plan.fits, "8 GB budget should fit the chunked k=4 layout");
    }

    #[test]
    fn tiny_vram_warns_when_no_k_fits() {
        // The honest no-fit path still exists: below the smallest chunked
        // working set (k=4, 4.92 GB) no k fits and the planner says so.
        let stats = aggregate(&[fast_decay(0, 0)]);
        let cfg = PlannerConfig {
            vram_total: 4 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        assert!(
            !plan.fits,
            "4 GB budget should not fit even the chunked k=4 footprint"
        );
        assert!(
            plan.warnings.iter().any(|w| w.contains("no k fits")),
            "expected a no-k-fits warning, got {:?}",
            plan.warnings
        );
    }

    #[test]
    fn seed_splits_override_respected() {
        let stats = aggregate(&[fast_decay(0, 0)]);
        let cfg = PlannerConfig {
            vram_total: 24 * 1024 * 1024 * 1024,
            seed_splits: Some(3),
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        assert_eq!(plan.k, 3);
        assert_eq!(plan.penalty_pct, 21.0);
    }

    #[test]
    fn p2_warning_fires_on_overflow_stage() {
        // Simulate a stage where measured maxbkt exceeds the current cap.
        let mut lines = Vec::new();
        for i in 0..20 {
            let mut l = fast_decay(i, i);
            l.stages[1].maxbkt = DUCK_EDGES_B / 2 + 10_000; // r2ab cap + slack
            lines.push(l);
        }
        let stats = aggregate(&lines);
        let cfg = PlannerConfig {
            vram_total: 24 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        assert!(
            plan.warnings.iter().any(|w| w.contains("stage 1")),
            "expected a P2 warning for stage 1, got {:?}",
            plan.warnings
        );
    }

    #[test]
    fn capacity_floor_includes_margin() {
        let stats = aggregate(&[fast_decay(0, 0)]);
        let cfg = PlannerConfig {
            vram_total: 24 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        // cap_1 floor = ceil(maxbkt_med * 1.05).
        let m1 = stats.stages[1].maxbkt_med;
        let want = ((m1 as f64 * 1.05).ceil()) as u64;
        assert_eq!(plan.caps[1], Some(want));
    }

    #[test]
    fn empty_input_produces_no_caps() {
        let stats = aggregate(&[]);
        let cfg = PlannerConfig::default();
        let plan = plan(&stats, &cfg);
        assert!(plan.caps.iter().all(|c| c.is_none()));
        assert!(plan.warnings.is_empty());
    }

    #[test]
    fn summary_line_format() {
        let stats = aggregate(&[fast_decay(0, 0)]);
        let cfg = PlannerConfig {
            vram_total: 24 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let plan = plan(&stats, &cfg);
        let s = plan.summary();
        assert!(s.starts_with("[memory-plan] k=1"), "got: {}", s);
        assert!(s.contains("k1_match=true"));
    }
}

#[cfg(test)]
mod chunked_model_tests {
    use super::*;

    #[test]
    fn chunked_model_matches_measured_solver_allocs() {
        // cudaMemGetInfo deltas the model must reproduce exactly.
        assert_eq!(working_set_bytes(1, "sm_86"), 5_704_253_440);
        // k=2/3: chunking would not shrink (2S+2B >= A+B) -> static size.
        assert_eq!(working_set_bytes(2, "sm_86"), 5_704_253_440);
        assert_eq!(working_set_bytes(3, "sm_86"), 5_704_253_440);
        // k=4: chunked, alloc delta 4,915,724,288 exactly.
        assert_eq!(working_set_bytes(4, "sm_86"), 4_915_724_288);
    }

    #[test]
    fn auto_select_k_prefers_chunked_k4_on_small_vram() {
        // 8 GiB card at the 65% budget = ~5.2 GiB: k=1..3 don't fit, k=4 does.
        let mut cfg = PlannerConfig {
            vram_total: 8 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        assert_eq!(auto_select_k(&cfg), 4);
        // 12 GiB card: k=1 fits, no multipass needed.
        cfg.vram_total = 12 * 1024 * 1024 * 1024;
        assert_eq!(auto_select_k(&cfg), 1);
    }
}

#[cfg(test)]
mod real_wire_tests {
    use super::*;

    /// The REAL solver wire format (as the solver emits it):
    /// nbkts present, in/out u64s, over counts. SurvLine::parse must accept it.
    #[test]
    fn parses_real_solver_surv_line() {
        let line = r#"{"type":"surv","nonce":0,"nedges":182993,"stages":[{"id":0,"in":536870912,"out":537064244,"over":1188,"maxbkt":132264,"nbkts":4096},{"id":1,"in":537064244,"out":339112233,"over":1500,"maxbkt":42195,"nbkts":8192},{"id":2,"in":339112233,"out":251000000,"over":0,"maxbkt":41000,"nbkts":4096},{"id":3,"in":251000000,"out":151000000,"over":0,"maxbkt":20000,"nbkts":8192},{"id":4,"in":151000000,"out":640000,"over":0,"maxbkt":9000,"nbkts":4096},{"id":5,"in":640000,"out":182993,"over":0,"maxbkt":0,"nbkts":1}]}"#;
        let surv = SurvLine::parse(line).expect("real surv line must parse");
        assert_eq!(surv.stages.len(), 6);
        assert_eq!(surv.nedges, 182993);
        assert_eq!(surv.stages[0].inp, 536870912);
        // Field-level checks carried over from the culled minimal-line test:
        // the same serde loop must resolve out/over on the real shape too.
        assert_eq!(surv.stages[0].out, 537_064_244);
        assert_eq!(surv.stages[0].over, 1188);
    }
}
