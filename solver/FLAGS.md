# C29 solver environment flag ledger

Maintainer reference, not user documentation. This file is not shipped in the
release tarballs, and most of what it lists is unsupported experimental arms.
An operator who just wants to mine needs `README.md` and
`docs/supported-gpus.md`, which describe the settings worth changing (memory
plan, VRAM, arch set) without their variable names.

Authoritative inventory of every environment variable the miner reads: the C29
CUDA solver (`C29_*`, `P74*`, sites under `solver/`) and the host's own knobs
(sites under `src/`), each with its default when unset and what it does.

Maintenance rule: the curated table below carries the semantics of the
production-visible knobs; the complete inventory section under it is generated,
not hand-edited:

```sh
python3 scripts/flags_ledger.py            # check: report drift, exit 1
python3 scripts/flags_ledger.py --update   # rewrite the site lists from solver/
```

Run it in the same commit as any new `getenv`/`env_set` site under `solver/` and
CI stays green. A new flag arrives with a `?` default that a human fills in, and
every read site is rewritten from source, so the site lists cannot rot the way
hand-maintained line numbers did. Defaults are judgement calls: fix the row
whenever a default changes. Code wins over this doc on any disagreement, and a
disagreement means this file is stale.

Flags are read at process start (static initializers) or per graph; none are
hot-reloaded. "Off" means unset or empty behaves as disabled unless noted.

| Flag | Default (unset) | Effect | Where (symbol / site) |
|------|-----------------|--------|-----------------------|
| `C29_B2_DUMP` | Off | B2-path dump diagnostic. | `recovery_dump_on()`, rounds-graph capture-eligibility list |
| `C29_B2TRIM` | On (disable with `0`) | Per-pass windowed r2ab over the A-space quarters on the multi-pass path; active when `multipass_k > 1`. The code comment at the site says "default on". | per-pass window choice on the multi-pass path (`mp_k()` consumer) |
| `C29_COUPLER` | Auto: explicit `1`/non-zero forces on, `0`/`off`/`false` forces off; unset auto-enables for compute capability >= 8.9 (a measured win), otherwise off | Coupler front-end. Explicit values always win over the arch-based auto decision. Read at three sites: degrade-eligibility gate, init decision, `coupler_wanted()`. | degrade-eligibility gate, init decision, `coupler_wanted()`, `check_soa_gates()` |
| `C29_DBG_IDX` | Off | Dump index-array sums after each stage (debugging). Syncs the stream, so timing is meaningless with it on. | index-array dump gate (drain/sum path) |
| `C29_DUMP_CORE` | Off | WS-C scoping: directory to which per-nonce core dumps are written. | WS-C scoping: core-dump directory |
| `C29_DUMP_CORE_N` | Unlimited (`INT_MAX`) when unset; caps the number of core dumps written under `C29_DUMP_CORE` (which itself must be set for any dump to happen) | Dump-count cap. | dump-count cap (WS-C worker) |
| `C29_LAYOUT_V3` | Off | Not in this tree: the vendored V3 unit is out of the source and out of the build. The gate survives only to fail loudly, so setting it prints the removal message and exits 1; it does not select a layout. | `main()` removed-path guard |
| `C29_MULTIPASS` | `1`; accepts 1–4, out-of-range values fall back to `1` | Multi-pass k factor for the cleanroom multi-pass/survival planner. Read at both the allocator site and in `mp_k()`. | allocator (`mp_k()`), launch path, `check_soa_gates()` |
| `C29_NEDGES_LOG` | Off | Per-nonce edge-count JSON log (one line per nonce) emitted after the tail, a convergence/survival instrument. | post-tail nedges emitter |
| `C29_ROUNDS_P83` | Off, presence-based (`env_set`): any non-empty value enables it; value `wa` selects the production warp-aggregated scatter (`P83_MODE_WA`) instead of the default hist/reservation scatter (`P83_MODE_HIST`) | Routes r1/r2/r3/trim to the exact-granularity 6-byte split-array carried-key rounds (`p83_Adapt6B` -> `p83_Round6B` x(2+ntrims+1) -> `p83_Recon8B` before the common `p81_Tail`; solver/p83/p83_rounds.cu). The survivor set is identical to the B=15 arm at exact verdict granularity; the aliased granularities are not implemented. A lazy ~2.07 GiB split-buffer pair on first use; counts arrays stay shared, so `[surv]`/`dbg_idx`/parity counts read identically, and `p83_parity_dump` emits the same `p81parity` S4a/S4b/S4c/S5r records (byte-comparable across arms). Hard errors (exit 1): chunked layout, `C29_ROUNDSV2`, `C29_MULTIPASS`, or contexts k>=2; the CUDA-graph rounds path is forced inline (capture-incompatible). One-shot activation proof line on stderr. Default arm untouched: gate unset, byte-identical. | `Ctx::p83_on()`/`p83_mode()`, `coupler_rounds_head()`, `rounds_tail()`, `FR6()`, `check_soa_gates()` |
| `C29_ROUNDS_6B` | Off, presence-based (`env_set`): any non-empty value enables it | Routes r1/r2/r3/trim/tail to the zarr/yarr 6-byte split-payload rounds, a plain byte cut of the p81 production semantics on the same geometry (correct E0 = 339,354,964). r1 is the 8-to-6 boundary converter (join output stays 8 B); r2/r3/trim are 6 B to 6 B; the tail is a fused 6-B read plus an 8-B reconstruct (no recon pass). Records stay explicit (same 17-bit census key, seen-twice filter, reversal, 12-bit dest keying, clamps, `C29_SELFZERO`); only the encoding shrinks from 8 to 6 B, so ~25% fewer bytes pass through the rounds family (repriced: WA 26.0% plus ToA 10.7% of sm_120 end to end). Both 6-B sets are carved in place from the existing image regions (set 0 = `aDown`, set 1 = `d_bufferB`, fixed row stride 41984; VRAM delta 0). Counts arrays stay shared, so `[surv]`/`dbg_idx`/parity counts read identically, and `p84_parity_dump` emits the same `p81parity` S4a/S4b/S4c/S5r records (byte-comparable across arms). Hard errors (exit 1): chunked layout, `C29_ROUNDSV2`, `C29_MULTIPASS`, contexts k>=2, `C29_ROUNDS_P83` (same splice sites), `C29_WA`/`C29_WA4` (fixed V4 routing); the CUDA-graph rounds path is forced inline (capture-incompatible). One-shot activation proof line on stderr. Default arm untouched: gate unset, byte-identical. | `Ctx::p84_on()`, `coupler_rounds_head()`, `rounds_tail()`, `p84_r1_8to6()`/`p84_FR6()`, `check_soa_gates()` |
| `C29_ROUNDS_GRAPH` | Off, presence-based (`env_set`): any non-empty value enables it; the runtime gate additionally requires device cc >= 12.0 and the coupler arm | Captures the coupler arm's post-seed rounds sequence (R0 -> RoundToA join -> r1/r2 -> r3 -> trim xntrims -> p81_Tail) into one CUDA graph on the first eligible graph, then replays it per nonce on the ctx stream. The seed stays inline (per-nonce keys); the captured body is keys-free. Capture/instantiate/launch failure, cc < 120, or any capture-incompatible instrument (`C29_STAGE_TIMING`, `C29_DEBUG_SYNC`, `C29_SURV_LOG`, `C29_DBG_IDX`, `C29_TRIM_PARITY_DUMP`, `C29_VRAMPROBE`, `C29_R6B*`, `C29_R0GATHER_DBG`, `C29_R0_PARITY_DUMP`, `C29_TOA_DBG`, `C29_JOIN_TIMING`, `C29_B2_DUMP`, `C29_DUMP_CORE`) falls back to the byte-identical inline path, and a failed capture executes nothing. Recaptured if `--ntrims` changes. One-shot eligibility and capture proof lines on stderr. | `rounds_graph_eligible()` / `rounds_graph_launch()` (coupler branch of `launch_trim`) |
| `C29_ROUNDS_V2` | Off, presence-based (`env_set`): any non-empty value enables it. Distinct from `C29_ROUNDSV2` (no underscore, the unified-B front-end selector). | Prototype: routes the WA round sites (r1/r2/r3/trim) from `p81_RoundWA` to `p81_RoundWAv2`, the coalesced pair-unroll (one 16-B uint4 load per record pair, 4 pair-steps in flight, `__launch_bounds__`-pinned 1024-thread CTAs). Load-path change only: same warp_bucket_slot ATOMG structure and B=15 schedule. Does not affect chunked-allocation eligibility, since the prototype reuses the same buffers and the arms differ only in the kernel. One-shot activation proof line on first use. | `FR()`, the rounds-dispatch selector |
| `C29_ROUNDSV2` | `0` (disabled); accepts `1` or `2`, anything else becomes `0` | Rounds-v2 variant selector. Non-zero disables chunked allocation eligibility. | rounds-variant selector (allocator, launcher, graph path) |
| `C29_SEED_FUSED` | Off (`=1` only, experimental; coupler-TU flag, site is `solver/c29_v3.cu`, read by the file-scope `seed_fused_ready()` helper) | Fused-staged coupler seed: `SeedFusedStagedK` replaces the `SeedPackedK<1>` launch, using a per-CTA 64 KB smem bucket histogram, one global range-claim atomicAdd per touched bucket (536M per-edge atomics down to ~1M), and re-derived second walk places via an smem cursor. Same 8-B records, same packed layout, same multiset per bucket (arrival order within a bucket differs, which is order-independent downstream). Takes precedence over `C29_SEED_ILP`. | `seed_fused_ready()` (c29_v3.cu) plus the packed-seed dispatch |
| `C29_SEEDV2_GRID` | `2048`; accepts powers of two in [2048, 32768], anything else falls back to `2048` | Deepens the seedv2 queue; the chunk size is derived in-kernel from gridDim, and the column-split intermediate format and SeedB consumption are unchanged. | seedv2 grid selection (static and chunked paths) |
| `C29_SEED_NOBAR` | Off (`=1` only, probe; garbage graph, timing only) | Barrier-cost probe: `p81_Seed2A_v2_local` with both per-s-step `__syncthreads()` removed (128 per 64-edge round down to 0). An upper bound on any barrier restructuring of the seed's CTA staging protocol. Measure the kernel duration under ncu with `--launch-count 1`; never a parity arm. | `p81_Seed2A_v2_dispatch` (`solver/p81/p81_seed.h`) |
| `C29_SEED_RAW` | Off (`=1` only, experimental; the edge value differs by construction) | Inline raw emit: one rolled chain walk, each step's edge staged immediately, with no `w[64]`, no spill, and no `s ^ w[63]`. Tests whether a mask-free emitter verifies in this pipeline; if it does, the per-thread container disappears, and if it does not, the mask must be applied in-arena at block end. Never a parity arm. | `p81_Seed2A_v2_dispatch` (`solver/p81/p81_seed.h`) |
| `C29_SEED_SPILLCS` | Off (`=1` only, experimental) | Streaming-hinted explicit spill: `w[64]` lives in a per-thread global scratch region (grid x 128 x 64 x 8 B, allocated once in the dispatcher) accessed with `__stcs`/`__ldcs`, so the spill stops evicting the Mid store sectors it shares L2 with (the measured 2.00x write amplification of the local container). Same chain/emit/staging contract, ~unchanged instruction count. Never a parity arm. | `p81_Seed2A_v2_dispatch` (`solver/p81/p81_seed.h`) |
| `C29_SEED_TWOPASS` | Off (`=1` only, experimental) | Two-pass seed: pass 1 walks the chain keeping only the block's final word (the consensus `s ^ last` mask), and pass 2 re-walks from the keys and emits inline. Zero spill, 1.00x Mid writes, ~40 registers; measured 56.16 ms against the shipped 43.30 ms on sm_86 (instructions 4.72 to 7.19 G), so it is retired and kept as the documented arm. | `p81_Seed2A_v2_dispatch`; also rejected in `coupler_seed_digest_alloc` (c29_v3.cu) |
| `C29_SELFZERO` | Off | The kernel zeroes the bucket counts it just consumed, so every downstream destination memset is skipped (105 memsets per graph down to 2). Output is bit-identical either way (A/B verified on sm_86); the two initial memsets stay unconditional. | bucket-count self-zero (counts drain) |
| `C29_STAGE_TIMING` | Off | Per-stage timing telemetry (`[stage]` lines). Adds no synchronization, so it is safe at production depth. | `[stage]` telemetry gate (shares the capture-incompatible set) |
| `C29_SURV_LOG` | Off | Survival telemetry: one JSON line per graph with the per-stage survival chain threaded through `launch_trim`. | survival telemetry gate (`[surv]` lines) |
| `C29_VRAM_LIMIT` | Off (test hook): overrides the probed free-VRAM value (`strtoull`) so degraded paths are testable on roomy cards | VRAM probe override for chunked-allocation degrade testing. | allocator probe override (test hook) |
| `C29_VRAMPROBE` | Off | VRAM probe toggle. | VRAM probe toggle (init and graph path) |
| `C29_ORACLE_LIB` | Off (a path to a shared object) | Host-side test hook: points `cargo test verify::oracle_differential` at a `libtari_c29.so` built from `solver/cleanroom/tari_c29_cleanroom.cpp`, so the differential tests run against the oracle instead of skipping. Unset, they skip and a bare `cargo test` stays hermetic. Never read by the solver. | `src/verify.rs` (differential-test gate) |
| `C29_W4_DEPPROBE` | Off (`=1` only, garbage graph, timing only) | The orthogonal half of the `C29_W4_ATOMFREE` probe. Keeps the per-edge `atomicAdd` claim and the store's dependence on its return (`+ (claim >> 31)`, always 0) while linearising the destination address. ATOMFREE keeps the scatter and drops the return, and the pair isolates sectors from dependency on `p81_RoundW4`. Never a parity arm. | `w4_depprobe` dispatch (probe arm) |
| `C29_WA` | Default V4: mask 0x3f (all-sites WA plus W4) when neither `C29_WA` nor `C29_WA4` is set: the three-arch A/B measured sm_89 +4.7%, sm_120 +3.2%, neutral on sm_86. Setting either knob opts into explicit mode: substring site selection (`r2a`, `r2b`, `r1`, `r2`, `r3`, `trim`; note that `r2a` also flips the r2 bit, so use exact token lists). `C29_WA=off` restores the pure atomic baseline (mask 0x0) | A/B switch for wide-load sites. Computed and printed once, then cached. | V4 default-mask derivation and wide-load site selection (cached once) |
| `C29_WA4` | On when `C29_WA` is unset (part of the default V4), explicit otherwise: `wa4 = !env_set(C29_WA) \|\| env_set(C29_WA4)` | W4 wide loads on r2a/r2b. | W4 wide-load gate, derived from `C29_WA` |

## Complete inventory (every `getenv`/`env_set` site)

Generated by `scripts/flags_ledger.py` from `solver/**/*.{cu,cuh,h,hpp,cpp}`.
Run `--update` after touching a read site; `--check` (no flag) is the CI form
and exits 1 on drift. `Default (unset)` is the code default at the read site
(range clamps and validation noted where they change it); `Off (presence)`
means any non-empty value enables, `=1 enables` means the value is parsed by
`atoi`. Rows also present in the curated table above are the production knobs;
this table is the completeness backstop, not a substitute for those notes.
Experimental `P74*` arms and the dev-only harness (`cleanroom/cyclefind.cpp`) are
listed for discoverability; they are not supported interfaces. Flags owned by
research harnesses and alternate engines left the tree with those engines.


| Flag | Default (unset) | Read site(s) |
|------|-----------------|--------------|
| `C29_2CORE` | Off (=1 enables) | c29_solver.cu:154; c29_solver.cu:557 |
| `C29_ADAPT_NTRIMS` | On unless 0 | c29_solver.cu:4172 |
| `C29_B2TRIM` | On unless 0 | c29_solver.cu:3336 |
| `C29_B2_DUMP` | Off (presence) | c29_solver.cu:2663; c29_solver.cu:3398 |
| `C29_CHURN_DBG` | Off (=1 enables) | c29_solver.cu:4581 |
| `C29_CONTEXTS` | 1 (max 2) | c29_solver.cu:4686; c29_solver.cu:4691 |
| `C29_COUPLER` | Auto (cc >= 8.9) | c29_solver.cu:1591; c29_solver.cu:1709; c29_solver.cu:1921; c29_solver.cu:4036 |
| `C29_CTX_SERIALIZE_GPU` | On unless 0 | c29_solver.cu:4944 |
| `C29_DBG_IDX` | Off (presence) | c29_solver.cu:1989; c29_solver.cu:2659 |
| `C29_DEBUG_SYNC` | Off (presence) | c29_solver.cu:1784; c29_solver.cu:2658; c29_solver.cu:5020 |
| `C29_DEGTABLE` | Off (=1 enables; needs C29_SEED_REPLAY=1) | c29_solver.cu:2878 |
| `C29_DUMP_CLASSES` | Off (presence) | c29_solver.cu:2020; c29_v3.cu:3446 |
| `C29_DUMP_CORE` | Off (presence) | c29_solver.cu:1785; c29_solver.cu:2664 |
| `C29_DUMP_CORE_N` | INT_MAX | c29_solver.cu:3820 |
| `C29_DUMP_IT` | Off (presence) | c29_solver.cu:2016; c29_v3.cu:3438; c29_v3.cu:3474 |
| `C29_FINDER_REPLAY` | Off (presence) | c29_solver.cu:206 |
| `C29_JOIN_STCS` | 0 | c29_v3.cu:3077 |
| `C29_JOIN_TIMING` | Off (presence) | c29_solver.cu:2663; c29_v3.cu:3430 |
| `C29_LATEADAPT` | Off (removed; non-zero exits) | c29_solver.cu:2388 |
| `C29_LAYOUT_P74` | Off (presence) | c29_solver.cu:4279 |
| `C29_LAYOUT_V3` | Off (removed; exits if set) | c29_solver.cu:4535 |
| `C29_MULTIPASS` | 1 | c29_solver.cu:1572; c29_solver.cu:1907; c29_solver.cu:2768; c29_solver.cu:2791; c29_solver.cu:4026 |
| `C29_NEDGES_LOG` | Off (presence) | c29_solver.cu:3786 |
| `C29_NK1_ROUNDS` | Off (removed; non-zero exits) | c29_solver.cu:2388 |
| `C29_P140_SEED` | -1 | c29_v3.cu:2433 |
| `C29_P78` | Off (=1 enables) | p74/p74_engine.cu:552 |
| `C29_R0GATHER_DBG` | Off (presence) | c29_solver.cu:2661; c29_v3.cu:2900; c29_v3.cu:2935; c29_v3.cu:3012 |
| `C29_R0_ALIGNPROBE` | Off | p80/p80_r0.cu:354 |
| `C29_R0_GATHER` | 0 | c29_v3.cu:2863 |
| `C29_R0_ORACLE` | Off (=1 enables) | c29_solver.cu:2102; c29_solver.cu:2210; c29_solver.cu:2884 |
| `C29_R0_ORIG` | On (=0 exits) | c29_v3.cu:2989 |
| `C29_R0_PARITY_DUMP` | Off (presence) | c29_solver.cu:2662; c29_v3.cu:3034 |
| `C29_R0_THREADS` | 1024 | p80/p80_r0.cu:335 |
| `C29_R0_WAGCENSUS` | Off | p80/p80_r0.cu:349 |
| `C29_R6B` | Off (presence) | c29_solver.cu:2660; c29_v3.cu:2535 |
| `C29_R6B_DBG` | Off (presence) | c29_solver.cu:2661; c29_v3.cu:2964; c29_v3.cu:3387 |
| `C29_RECOVERY_DUMP` | Off (=1 enables) | c29_solver.cu:1243 |
| `C29_ROUND1_TPB` | 0 | c29_v3.cu:3422 |
| `C29_ROUNDSV2` | 0 | c29_solver.cu:1913; c29_solver.cu:2885; c29_solver.cu:4027 |
| `C29_ROUNDS_6B` | Off (presence) | c29_solver.cu:2314; c29_solver.cu:2886; c29_solver.cu:4030 |
| `C29_ROUNDS_GRAPH` | Off (presence) | c29_solver.cu:2653 |
| `C29_ROUNDS_P83` | Off (presence) | c29_solver.cu:2228; c29_solver.cu:2232; c29_solver.cu:2242; c29_solver.cu:2885; c29_solver.cu:4029 |
| `C29_ROUNDS_V2` | Off (presence) | c29_solver.cu:2167; c29_solver.cu:2885; c29_solver.cu:4028 |
| `C29_SC_NOWRITE` | Off (presence) | c29_v3.cu:1867 |
| `C29_SC_STORE` | 0 | c29_v3.cu:1941 |
| `C29_SEEDV2_GRID` | 2048 | c29_solver.cu:1823; c29_solver.cu:2920 |
| `C29_SEED_2WALK` | Off | p81/p81_seed.h:205 |
| `C29_SEED_ALIGNPROBE` | Off | c29_v3.cu:324 |
| `C29_SEED_APPEND` | 0 | c29_v3.cu:2068 |
| `C29_SEED_APPEND_COARSE` | Off (presence) | c29_v3.cu:1795; c29_v3.cu:1842; c29_v3.cu:1917 |
| `C29_SEED_APPEND_U` | Off (presence) | c29_v3.cu:1791; c29_v3.cu:1839; c29_v3.cu:1924; c29_v3.cu:2031 |
| `C29_SEED_BATCHF` | Off (presence) | p81/p81_seed.h:209 |
| `C29_SEED_BDUMP` | Off (presence) | c29_solver.cu:3199 |
| `C29_SEED_BFILE` | Off (presence) | c29_solver.cu:3239 |
| `C29_SEED_BM` | Off (presence) | c29_solver.cu:1643; c29_solver.cu:1682; c29_solver.cu:2961; c29_solver.cu:3183 |
| `C29_SEED_C6` | Off | p111/p111_c6_seed.cuh:182 |
| `C29_SEED_COARSE` | Off | c29_v3.cu:1175 |
| `C29_SEED_FUSED` | Off | c29_v3.cu:506; c29_v3.cu:1796; c29_v3.cu:1843; c29_v3.cu:1928 |
| `C29_SEED_ILP` | 1 | c29_v3.cu:2319 |
| `C29_SEED_INDEX` | Off (presence) | c29_v3.cu:1792; c29_v3.cu:1840; c29_v3.cu:1925; c29_v3.cu:2096 |
| `C29_SEED_INDEX_PLACE` | 1 | c29_v3.cu:2131 |
| `C29_SEED_LOCAL` | On for sm_86 only; `0`/`off`/`false` forces off, any other non-empty value forces on (arch auto default: p81_seed.h) | p81/p81_seed.h:219 |
| `C29_SEED_MDUMP` | Off (presence) | c29_solver.cu:3220 |
| `C29_SEED_MFILE` | Off (presence) | c29_solver.cu:3221 |
| `C29_SEED_NOATOMIC` | Off (presence) | c29_v3.cu:2235 |
| `C29_SEED_NOBAR` | Off (presence) | p81/p81_seed.h:215 |
| `C29_SEED_PACKED` | On (0 exits) | c29_v3.cu:1797; c29_v3.cu:2168 |
| `C29_SEED_PACKED_DBG` | Off (presence) | c29_v3.cu:1878; c29_v3.cu:1952; c29_v3.cu:2024; c29_v3.cu:2049; c29_v3.cu:2086; c29_v3.cu:2150; c29_v3.cu:2176; c29_v3.cu:2298 |
| `C29_SEED_PARITY_DUMP` | Off (presence) | p81/p81_seed.cu:1307 |
| `C29_SEED_PLACE` | 0 | c29_v3.cu:2198; c29_v3.cu:2248 |
| `C29_SEED_PLACE_WALK2` | 1 | c29_v3.cu:2287 |
| `C29_SEED_RAW` | Off (=1 only) | p81/p81_seed.h:217 |
| `C29_SEED_REBUCKET` | Off | p107/p107_rebucket.cuh:35 |
| `C29_SEED_REPLAY` | Off (presence) | c29_solver.cu:2857; c29_v3.cu:1787 |
| `C29_SEED_RUNCLAIM` | Off (presence) | c29_v3.cu:1790; c29_v3.cu:1838; c29_v3.cu:1923; c29_v3.cu:2003 |
| `C29_SEED_SMEM` | Off (presence) | c29_v3.cu:2209; p74/p74_engine.cu:537 |
| `C29_SEED_SPILLCS` | Off (presence) | p81/p81_seed.h:213 |
| `C29_SEED_STAGED_COARSE` | Off (presence) | c29_v3.cu:1794; c29_v3.cu:1832; c29_v3.cu:1927 |
| `C29_SEED_STRIP` | Off (presence) | p81/p81_seed.h:207 |
| `C29_SEED_TWIN` | Off (=1 enables) | c29_solver.cu:1814; c29_solver.cu:2859; c29_solver.cu:2861; c29_solver.cu:4031 |
| `C29_SEED_TWOPASS` | Off (presence) | c29_v3.cu:1793; c29_v3.cu:1841; c29_v3.cu:1926; c29_v3.cu:2194; p81/p81_seed.h:211 |
| `C29_SELFZERO` | Off (presence) | c29_solver.cu:2958; c29_solver.cu:3925; c29_solver.cu:3944 |
| `C29_SOA` | Off (presence) | c29_solver.cu:2197 |
| `C29_STAGE_TIMING` | Off (presence) | c29_solver.cu:1784; c29_solver.cu:5019 |
| `C29_SURV_LOG` | Off (presence) | c29_solver.cu:1854; c29_solver.cu:5019 |
| `C29_T1P` | -1 (arch auto) | p145/p145_t1p.cu:215 |
| `C29_T1P_ALIAS` | -1 | p145/p145_t1p.cu:272 |
| `C29_T1P_DBG` | Off (presence) | c29_v3.cu:2856; c29_v3.cu:3002 |
| `C29_T1P_DEV` | Off (presence) | c29_v3.cu:1768; p145/p145_t1p.cu:252 |
| `C29_T1P_TIMING` | Off (presence) | p145/p145_t1p.cu:285 |
| `C29_TOA_DBG` | Off (presence) | c29_solver.cu:2662; c29_v3.cu:3093; c29_v3.cu:3526 |
| `C29_TOA_V11` | -1 | c29_v3.cu:3057 |
| `C29_TOA_V3` | On (=0 exits) | c29_v3.cu:3392 |
| `C29_TRIM_PARITY_DUMP` | Off (presence) | c29_solver.cu:2659; p81/p81_seed.cu:1309; p81/p81_trim.cu:1162; p81/p81_trim.cu:1257; p83/p83_rounds.cu:311; p84/p84_zarr.cu:282 |
| `C29_VRAMPROBE` | Off (presence) | c29_solver.cu:1537; c29_solver.cu:2660; c29_solver.cu:4693 |
| `C29_VRAM_LIMIT` | Off (test hook) | c29_solver.cu:1580 |
| `C29_W4_ALIGNPROBE` | Off (presence) | c29_solver.cu:2106 |
| `C29_W4_ATOMFREE` | 0 | c29_solver.cu:2107 |
| `C29_W4_DEPPROBE` | 0 | c29_solver.cu:2111 |
| `C29_W4_TILEKEYSHIFT` | 0 | c29_solver.cu:2119 |
| `C29_W4_TILEPACK` | 0 | c29_solver.cu:2113 |
| `C29_W4_TILESCOPE` | 0 | c29_solver.cu:2116 |
| `C29_WA` | V4 default (mask 0x3f) | c29_solver.cu:1961; c29_solver.cu:1967; c29_solver.cu:2098; c29_solver.cu:2806; c29_solver.cu:2884; c29_solver.cu:4039 |
| `C29_WA4` | On unless C29_WA set | c29_solver.cu:1961; c29_solver.cu:2098; c29_solver.cu:2806; c29_solver.cu:2884; c29_solver.cu:4039 |
| `C29_WALKDUMP` | Off (presence) | c29_solver.cu:1123 |
| `C29_WALK_GPU` | Off (=1 enables) | c29_solver.cu:152 |
| `C29_WALK_THREADS` | 1 | c29_solver.cu:5013 |
| `C29_WSC_CAPH` | 2 | c29_solver.cu:140 |
| `C29_WSC_OMP` | 12 | c29_solver.cu:129 |
| `C29_WSC_PFD` | 32 | c29_solver.cu:504 |
| `C29_WSC_PFRW` | Off (=1 enables) | c29_solver.cu:324 |
| `C29_WSC_THREADS` | 12 | c29_solver.cu:131 |
| `CF_DUMP_CORE` | Off (presence) | cleanroom/cyclefind.cpp:122 |
| `P74DIAG` | Off (presence) | c29_solver.cu:434; c29_solver.cu:4436; c29_solver.cu:4442; c29_solver.cu:4490; c29_solver.cu:4502 |
| `P74_EDGEORDER` | On unless 0 | c29_solver.cu:4417 |
| `C29_ORACLE_LIB` | Off (unset = the differential tests skip) | src/verify.rs:684 |
| `C29_R0_NOAGG` | CUDA Off, HIP On (env wins both ways) | p80/p80_r0.cu:367 |

## Notes on semantics

- Two access patterns: most flags use raw `getenv`; a subset (`C29_VRAMPROBE`,
  `C29_STAGE_TIMING`, `C29_SURV_LOG`, `C29_SELFZERO`, `C29_B2_DUMP`, and the
  default-mode check for `C29_WA`/`C29_WA4`) go through the `env_set()` helper
  (`static bool env_set(const char*)`, c29_solver.cu), which treats "set to a
  non-empty value" as on.
- Chunked-allocation eligibility (`chunk_eligible` in the allocator) requires
  `roundsv2_on() == 0 && !coupler_wanted(device)`, so a non-default rounds
  variant or an explicit coupler disables chunking. The allocator and launcher
  share these predicates, so they cannot disagree about which path runs.

## Notes

`C29_SELFZERO` zeroes the bucket counts the kernels consume, and `C29_B2TRIM` is
on by default (disable with `0`).
