// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// c29_solver.cu - Host driver: Cuckaroo29 GPU trim + host 42-cycle finder +
// GPU nonce recovery, for Tari (XTM).
//
// Every GPU kernel this driver launches lives in its own TU under solver/p81/
// (trim rounds, seed pair, recovery trio, host-side finder walk) plus the
// coupler front-end in solver/c29_v3.cu, the R0 front-end in solver/p80/, the
// T1' emit in solver/p145/ and the p74 clean-room trim in solver/p74/. Those
// kernels were written clean-room; see THIRD_PARTY_NOTICES.md for the
// provenance record. The driver keeps the buffer layout and launch geometry:
//   - Tari key injection (BLAKE2b-derived SipHash lanes via the clean-room
//     oracle)
//   - a host-side 42-cycle finder (cyclen=42)
//   - GPU nonce recovery sized for 42 slots with sentinel encoding
//   - every candidate verified against the clean-room reference verifier
//     (solver/cleanroom/tari_c29_cleanroom.cpp) before being reported; verify
//     failures must be 0.
//
// Memory layout (all offsets in BYTES from d_buffer; total = BUFFER_SIZE_U32 u64s):
//   [0 .. A)                 A-space, four quarters of size A/4:
//     q0=[0,A/4)             SeedB_4 S=0 output  (global buckets    0..1023)
//     q1=[A/4,A/2)           SeedB_4 S=16 output (buckets 1024..2047)
//     q2=[A/2,3A/4)          SeedB_4 S=32 output (buckets 2048..3071)
//     q3=[3A/4,A)            SeedB_4 S=48 output (buckets 3072..4095)
//   d_bufferMid = +BUFFER_SIZE_B*8 : SeedA output (spans to end of allocation;
//                                    disjoint from each SeedB_4 launch's own dest)
//   B-half0 = A - BUFFER_SIZE_B*8  (~2.95 GB), B-half1 = d_bufferB = +A (4.32 GB)
//   After RoundJoin the live graph lives in [0 .. ~1.375 GB) of A-space; trim
//   rounds ping-pong between that region and B-half1; Tail compacts to [0..n).
//
// Index arrays: d_indexesA/B are device u32 arrays (INDEX_SIZE*2 each).
// Global bucket j's edge count is always at d_indexesA[j] after SeedB_4, which
// the Round_2 launches rely on (&d_indexesA[0] for [0..2048), &d_indexesA[2048]
// for [2048..4096)).

#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <climits>
#include <deque>
#include <string>
#include <iostream>   // std::cin for --job-stream stdin reader (reader thread only)

#include "cleanroom/tari_c29_cleanroom.h"  // clean-room oracle (BSD-3); see the C29 oracle specification + solver/cleanroom/parity.py evidence
#include "c29_shared.h"   // u64/ulonglong4 types + RECOVERY_SLOTS + context defaults
#include "c29_v3.h"       // coupler front-end host API (our clean-room kernels)
#include "p81/p81_trim.h"  // clean-room trim-rounds kernels + S0-S6 parity dump (C29_TRIM_PARITY_DUMP=1)
#include "p81/p81_seed.h"  // clean-room seed pair + S0/S1 parity records (C29_SEED_PARITY_DUMP=1)
#include "p81/p81_recovery.h"  // clean-room recovery trio

// Portable atomics for the host OpenMP passes: GCC/Clang __sync_* builtins do
// not exist in MSVC's cl.exe (nvcc's host compiler on Windows).
#if defined(_MSC_VER)
#include <intrin.h>
static inline bool c29_cas_u32(uint32_t *p, uint32_t cmp, uint32_t val) {
    return _InterlockedCompareExchange(reinterpret_cast<long volatile *>(p),
                                       (long)val, (long)cmp) == (long)cmp;
}
static inline uint32_t c29_fetch_add_u32(uint32_t *p, uint32_t v) {
    return (uint32_t)_InterlockedExchangeAdd(reinterpret_cast<long volatile *>(p), (long)v);
}
#else
static inline bool c29_cas_u32(uint32_t *p, uint32_t cmp, uint32_t val) {
    return __sync_bool_compare_and_swap(p, cmp, val);
}
static inline uint32_t c29_fetch_add_u32(uint32_t *p, uint32_t v) {
    return __sync_fetch_and_add(p, v);
}
#endif
// Portable cache prefetch for the WS-C home-slot pipeline: MSVC has no
// __builtin_prefetch (its intrinsic needs a compile-time hint constant, so
// keep the read/write split the gcc calls already use).
#if defined(_MSC_VER)
#include <xmmintrin.h>
static inline void c29_prefetch_read(const void *p) {
    _mm_prefetch((const char *)p, _MM_HINT_T0);
}
static inline void c29_prefetch_write(const void *p) {
    _m_prefetchw(p);   // write-intent (RFO), the closest MSVC equivalent
}
#else
static inline void c29_prefetch_read(const void *p) { __builtin_prefetch(p, 0, 3); }
static inline void c29_prefetch_write(const void *p) { __builtin_prefetch(p, 1, 3); }
#endif
#include "p81/p81_finder.h"   // clean-room host 42-cycle walk (the ONLY finder fallback)
#include "p83/p83_rounds.h"   // 6-B split-array carried-key rounds (C29_ROUNDS_P83, default OFF) + S4a/S4b/S4c/S5r parity dump
#include "p84/p84_zarr.h"     // zarr/yarr 8->6 B split-payload rounds restructure (C29_ROUNDS_6B, default OFF) + 6-B parity dump
#include "p74/p74.h"      // C29_LAYOUT_P74 (clean-room spec-derived trim) host API
#include "walk_gpu.h"     // GPU offload of the WS-C walk's comp/deg/uf/seg (C29_WALK_GPU)
#include "jobstream.h"    // --job-stream protocol: JobLine + parse_job_line (pure C++, tested GPU-less in the C++ jobstream test suite)

// ---- sizes (element counts, identical to GGM) -------------------------------
#define DUCK_SIZE_A 129LL
#define DUCK_SIZE_B 82LL
#define BUFFER_SIZE_A (DUCK_SIZE_A * 1024 * 4096)          // u64 elements; A-space = *8 bytes
#define BUFFER_SIZE_B (DUCK_SIZE_B * 1024 * 4096 / 2)      // u64 elements; B region  = *8 bytes
#define BUFFER_SIZE_U32 ((DUCK_SIZE_A + DUCK_SIZE_B / 2) * 1024 * 4096)  // total allocation (u64s)
#define DUCK_EDGES_A (DUCK_SIZE_A * 1024LL)                // per-bucket cap, A-space
#define DUCK_EDGES_B (DUCK_SIZE_B * 1024LL)                // per-bucket cap, B region
#define INDEX_SIZE (64 * 64 * 4)                           // u32s
// Column-split slice geometry (kept from the seed-batch design): mirrors
// SEEDV2_SLICE_CAP in solver/p81/p81_seed.cu (separate TUs; keep the two
// in sync).
#define SEEDV2_SLICE_CAP_DRV (DUCK_EDGES_A * 64 / 32)   // = DUCK_A_EDGES_64/SEEDV2_COLS = 264,192

static const int MAX_TRIMMED = 8 << 20;   // host copy cap for trimmed edges

// OpenMP on the WS-C walk's O(E)/O(N) passes.
// C29_WSC_OMP=0 restores the pure serial walk; C29_WSC_THREADS caps the team
// size (default 12). All parallel passes keep their OUTPUTS identical to the
// serial walk (deterministic component/segment numbering via ascending root
// scans; per-thread histograms merged in thread order), the walk's cycle
// inventory is a graph property, independent of pass schedule.
static int wsc_omp_threads() {
    const char *dis = getenv("C29_WSC_OMP");
    if (dis && strcmp(dis, "0") == 0) return 0;
    const char *te = getenv("C29_WSC_THREADS");
    int t = te && *te ? atoi(te) : 12;
    if (t < 1) t = 1;
    return t;
}

// Comp-table capacity hint multiplier (C29_WSC_CAPH, default 2 -> load <= ~0.4,
// chains covered by the home-slot prefetch pipeline).
static size_t wsc_cap_hint() {
    const char *e = getenv("C29_WSC_CAPH");
    size_t h = e && *e ? (size_t)atol(e) : 2;
    return h ? h : 2;
}

// C29_WALK_GPU=1 selects the GPU walk phases
// (solver/walk_gpu.cu). Default off, C29_WALK_GPU unset/0 is the pure host
// walk. C29_2CORE=1 (fused peel, which
// renumbers dense ids mid-walk) forces the host walk: the GPU phases are not
// wired into the peel path.
static bool walk_gpu_env() {
    static const bool on = [] {
        const char *e = getenv("C29_WALK_GPU");
        if (!e || strcmp(e, "1") != 0) return false;
        const char *tc = getenv("C29_2CORE");
        if (tc && strcmp(tc, "1") == 0) return false;
        return true;
    }();
    return on;
}

// ============================================================================
// Clean-room GGM host 42-cycle walk routing + instruments. The walk itself
// lives in solver/p81/p81_finder.{h,cpp}, re-derived from the finder
// mechanism notes only (the GPL finder region of this file was not read
// for it; the reader-vs-implementer asymmetry applies).
//
// Finder: WS-C (find_solutions_wsC, default-ON) is the only primary finder,
// and the p81 clean-room walk the only fallback (the mu > cap route in
// set_edges_impl). The GGM walk arm (ggm_path + path/reverse/find_solutions
// + their state) is not in CycleFinder, so the tree carries zero GPL-lineage
// code on this path.
//
// One-shot [finderorig] provenance banner on the p81 arm: the text says
// clean-room p81; "orig" naming is historical, the same wrinkle as
// trim/seed/recovery. Thread-safety: set_edges runs on the main thread,
// WalkPool workers (per-worker CycleFinder instances) and the p74 seam; the
// p81 walk is pure/reentrant (no statics), and the banner/replay helpers
// below are one-shot read-only after C++11 magic-static init. These helpers
// sit BEFORE the CycleFinder struct because set_edges_impl (an in-class
// member body) calls them; the p81_Solution -> CycleFinder::Solution
// conversion is inlined at the ROUTE point and the layout static_assert sits
// after the struct.
// ============================================================================

// One-shot [finderorig] banner: the text says clean-room p81, "orig" is
// historical; a provenance note.
// Thread-safe one-shot: set_edges runs on the main thread, WalkPool workers
// and the p74 seam.
static void finder_p81_banner() {
    static const bool once = [] {
        fprintf(stderr, "[finderorig] p81 clean-room 42-cycle finder (solver/p81/); WS-C is the primary finder\n");
        return true;
    }();
    (void)once;
}

// C29_FINDER_REPLAY=<file>: fixed-input instrument.
// While set, every set_edges call runs the walk on the edge vector loaded
// from <file> (the C29_DUMP_CORE format: u32 count, then count x packed u64)
// instead of the production readback vector. Default off = byte-identical
// path. One-shot load (magic-static init is thread-safe; WalkPool workers
// only READ afterwards). set_edges does not know the nonce, so the replay is
// not nonce-keyed; the dump side keys by Ctx's pending_nonce.
static const std::vector<uint64_t> *finder_replay_edges() {
    static const std::vector<uint64_t> *cached = [] () -> const std::vector<uint64_t> * {
        const char *e = getenv("C29_FINDER_REPLAY");
        if (!e || !*e) return nullptr;
        FILE *f = fopen(e, "rb");
        if (!f) {
            fprintf(stderr, "[finderreplay] cannot open %s; running the production input\n", e);
            return nullptr;
        }
        std::vector<uint64_t> v;
        uint32_t cnt = 0;
        if (fread(&cnt, sizeof(cnt), 1, f) == 1) {
            v.resize(cnt);
            if (cnt && fread(v.data(), sizeof(uint64_t), cnt, f) != cnt) v.clear();
        }
        fclose(f);
        fprintf(stderr, "[finderreplay] C29_FINDER_REPLAY=%s: %zu edges replace every set_edges input\n",
                e, v.size());
        return new std::vector<uint64_t>(std::move(v));   // process-lifetime instrument cache
    }();
    return cached;
}

// ============================================================================
// Host-side 42-cycle finder. Port of GGM CGraph.FindSolutions (cyclen=42).
// Maintains a path forest over the trimmed graph: each node has at most one
// stored incident edge per side (graphU keyed by u-endpoint, graphV by v).
// For each new edge e=(u,v): walk the paths from u and v; if they meet, the
// union is a cycle of length 1+joinA+joinB. If that equals CYCLEN, record it;
// otherwise merge the two paths (flip edges along the shorter).
//
// The naive unordered_map + O(p1*p2) join scan was slower than the GPU trim
// itself. This version keeps GGM's algorithm and decision semantics EXACTLY
// (same min-i / tiebreak-min-j join selection, same merge rules) but runs it
// over:
//   - coordinate-compressed dense arrays (no hash churn in the hot loop),
//   - an O(p1+p2) join scan via position marking with MIN-position semantics
//     (paths may contain a raw node twice at different parities; keeping the
//     earliest occurrence reproduces the nested-loop result exactly).
// ============================================================================

// Minimal open-addressing u32->u32 map for endpoint -> dense-id lookup.
struct FlatMap32 {
    std::vector<uint64_t> tab;   // 0 = empty slot; else (value << 32) | (key + 1)
    size_t size_ = 0;            // occupied slots (for rehash-on-grow)

    void build(const uint32_t *keys, size_t n) {
        size_t cap = 1;
        while (cap < n * 4) cap <<= 1;   // load factor <= 0.25 -> ~1-2 probes
        tab.assign(cap, 0);
        size_ = 0;
        for (size_t i = 0; i < n; i++) insert(keys[i], (uint32_t)i);
    }

    void insert(uint32_t key, uint32_t val) {
        const size_t mask = tab.size() - 1;
        size_t h = ((size_t)key * 2654435761ull) & mask;   // Knuth multiplicative
        for (;;) {
            uint64_t e = tab[h];
            if (e == 0 || (uint32_t)e == key + 1) {
                if (e == 0) ++size_;
                tab[h] = ((uint64_t)val << 32) | (key + 1);   // keys < 2^29, so key+1 != 0
                return;
            }
            h = (h + 1) & mask;
        }
    }

    uint32_t get(uint32_t key) const {
        const size_t mask = tab.size() - 1;
        size_t h = ((size_t)key * 2654435761ull) & mask;   // Knuth multiplicative
        for (;;) {
            uint64_t e = tab[h];
            if (e == 0) return UINT32_MAX;
            if ((uint32_t)e == key + 1) return (uint32_t)(e >> 32);
            h = (h + 1) & mask;
        }
    }

    // WS-C: incremental get-or-insert so coordinate compression needs no sort.
    // Table must be sized with reset_for_insert() first. Returns the existing
    // dense id, or allocates a new one from next_id (which is advanced).
    uint32_t get_or_insert(uint32_t key, uint32_t &next_id) {
        const size_t mask = tab.size() - 1;
        size_t h = ((size_t)key * 2654435761ull) & mask;   // Knuth multiplicative
        for (;;) {
            uint64_t e = tab[h];
            if (e == 0) {
                tab[h] = ((uint64_t)(next_id++) << 32) | (key + 1);   // keys < 2^29, so key+1 != 0
                if (++size_ > tab.size() / 8 * 7) grow();   // keep load < 0.875 -> probe terminates
                return next_id - 1;
            }
            if ((uint32_t)e == key + 1) return (uint32_t)(e >> 32);
            h = (h + 1) & mask;
        }
    }

    // Rehash to 2x capacity when the load creeps past 7/8. Pure resize,
    // every (key, id) pair is carried over verbatim, so dense-id assignment
    // (first-seen scan order) and every downstream output are unchanged.
    void grow() {
        std::vector<uint64_t> nt(tab.size() * 2, 0);
        const size_t nmask = nt.size() - 1;
        for (size_t i = 0; i < tab.size(); i++) {
            uint64_t e = tab[i];
            if (!e) continue;
            size_t h = ((size_t)((uint32_t)e - 1) * 2654435761ull) & nmask;
            while (nt[h]) h = (h + 1) & nmask;
            nt[h] = e;
        }
        tab.swap(nt);
    }

    // Prefetch the home slot for a key so the scan-side probe finds it in
    // cache. Pure performance, no state is read or written; used by the WS-C
    // comp loop PFD edges ahead of the scan. C29_WSC_PFRW=1 issues a
    // write-intent prefetch (RFO for the insert path).
    void prefetch(uint32_t key) const {
        // __builtin_prefetch's rw arg must be a COMPILE-TIME constant (gcc rejects
        // the runtime ternary under -O3 inlining on newer hosts).
        static const bool rw = [] { const char *e = getenv("C29_WSC_PFRW"); return e && strcmp(e, "1") == 0; }();
        const size_t mask = tab.size() - 1;
        const uint64_t *slot = &tab[((size_t)key * 2654435761ull) & mask];
        if (rw) c29_prefetch_write(slot);
        else    c29_prefetch_read(slot);
    }

    void reset_for_insert(size_t expected_n) {
        // Sizing is a hint: get_or_insert rehashes (grow) if the
        // load passes 7/8, so any start size is correct. The WS-C comp loop
        // passes n0*wsc_cap_hint() (default 2x -> load <= ~0.4, so the linear
        // probe chain is 1-2 slots and the home-slot prefetch pipeline covers
        // it). ids are assigned in scan order either way -> outputs unchanged.
        size_t cap = 1;
        while (cap < expected_n + expected_n / 4) cap <<= 1;
        tab.assign(cap, 0);
        size_ = 0;
    }
};

struct CycleFinder {
    static const int CYCLEN = TARI_C29_PROOFSIZE;   // 42

    FlatMap32 idmap;                                // WS-C: raw endpoint -> dense id

    struct Solution { uint64_t packed[CYCLEN]; };   // packed edges u | v<<32 (RAW ids)
    std::vector<Solution> solutions;

    void set_edges(const std::vector<uint64_t> &edges_in) {
        // C29_FINDER_REPLAY fixed-input instrument: while set, the edge
        // vector loaded from the file (C29_DUMP_CORE format: u32 count, then
        // count x packed u64) replaces the production input at every
        // set_edges call (all six call sites; set_edges does not know the
        // nonce). Default off: `edges` IS `edges_in` (byte-identical path).
        const std::vector<uint64_t> *replay = finder_replay_edges();
        const std::vector<uint64_t> &edges = replay ? *replay : edges_in;
        // No dispatch here: WS-C (default-ON, find_solutions_wsC) is the only
        // primary finder. The C29_2CORE standalone pre-pass served the
        // walk-only arm and is gone with it; WS-C fuses the peel into its own
        // degree pass when C29_2CORE=1.
        set_edges_impl(edges);
    }

    void set_edges_impl(const std::vector<uint64_t> &edges) {
        solutions.clear();
        // WS-C: chain compression + GF(2) cycle-space enumeration, the primary
        // finder. Proven equivalent to the GGM walk on a 500-core corpus:
        // exact inventory match, every emitted solution passes the production
        // oracle, and the mu > cap fallback reproduces the GGM walk's output
        // exactly. The walk is largely replaced because it dominated
        // per-graph host time; the p81 walk below remains as the fallback.
        // The p81 fallback arm. Runs the clean-room walk
        // (solver/p81/p81_finder.cpp) and APPENDS the converted Solutions to
        // `solutions` (layout-identical 42 x packed u64; the static_assert after
        // the CycleFinder struct pins it). The conversion is inlined here (a
        // file-scope helper would need the nested Solution type before the
        // struct definition).
        const auto route_p81 = [&](const std::vector<uint64_t> &ed) {
            finder_p81_banner();
            std::vector<p81_Solution> p81s;
            p81_ggm_walk(ed, p81s);
            for (const p81_Solution &s81 : p81s) {
                Solution sol;
                for (int i = 0; i < P81_FINDER_CYCLEN; i++) sol.packed[i] = s81.packed[i];
                solutions.push_back(sol);
            }
        };
        // C29_WALKDUMP coverage: dump_cycles fires on the single remaining arm
        // (WS-C + p81 fallback), and walkdump_seq() increments once per call so
        // the files pair 1:1 across runs. No-op when C29_WALKDUMP is unset
        // (wd_pfx == null). The _phases_ dumps stay WS-C-only (they fire inside
        // find_solutions_wsC; the dump_phases_fb sentinel keeps firing on the
        // fallback).
        const char *wd_pfx = walkdump_pfx();
        const unsigned wd_seq = wd_pfx ? walkdump_seq()++ : 0;
        if (!find_solutions_wsC(edges)) {   // fallback: mu > cap
            static std::atomic<unsigned> fb_cnt{0};
            if (fb_cnt.fetch_add(1) < 5 || (fb_cnt.load() % 100) == 0)
                fprintf(stderr, "[wsc-fallback] n=%zu total=%u\n", edges.size(), fb_cnt.load() + 1);
            // The mu-cap fallback always routes the p81 clean-room walk (there
            // is no other arm).
            route_p81(edges);
        }
        if (wd_pfx) dump_cycles(wd_pfx, wd_seq, solutions);
    }

private:
    // ---- WS-C: chain compression + GF(2) cycle-space enumeration -------------
    // Finds all simple undirected 42-cycles in the trimmed core. Degree-2 nodes
    // are compressed into weighted chains; per cyclic component (mu <= cap) every
    // simple cycle is a unique GF(2) XOR subset of fundamental cycles, so
    // enumerating all 2^mu subsets is exact and duplicate-free. Proven equivalent
    // to the GGM walk on the 500-core corpus (see set_edges comment).
    // Returns false if any component exceeds WSC_MU_CAP -> caller falls back
    // to the p81 clean-room walk, the only fallback in this tree.
    static const int WSC_MU_CAP = 16;
    std::vector<uint32_t> wsc_ea, wsc_eb, wsc_deg, wsc_parent, wsc_p2;

    bool find_solutions_wsC(const std::vector<uint64_t> &edges_in) {
        const size_t n0 = edges_in.size();
        if (n0 == 0) return true;   // no edges, no cycles (GGM does nothing either)

        // P74DIAG: per-phase wall timers for the WS-C walk, env-gated so the
        // production path is untouched. Phases:
        // comp = endpoint compression (FlatMap32 get-or-insert), deg = degree
        // pass, uf = union-find + component stats, cls = cyclic-component
        // classification + node/edge bucketing, seg = chain-segment grouping
        // (2nd union-find + CSR), cyc = per-component cycle search. The fused
        // 2-core peel (C29_2CORE=1) prints its own [2core-fused] line and runs
        // between the deg and uf marks (its cost shows up in the uf phase).
        static const bool wsc_diag = [] { const char *e = getenv("P74DIAG"); return e && *e; }();
        std::chrono::steady_clock::time_point wsc_mark_pt;
        double wsc_ph[6] = {0, 0, 0, 0, 0, 0};   // comp deg uf cls seg cyc
        size_t wsc_diag_N = 0, wsc_diag_ncyc = 0;
        auto wsc_tick = [&]() { wsc_mark_pt = std::chrono::steady_clock::now(); };
        auto wsc_mark = [&](int ph) {
            wsc_ph[ph] += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wsc_mark_pt).count();
            wsc_mark_pt = std::chrono::steady_clock::now();
        };
        auto wsc_print = [&](const char *tag) {
            if (!wsc_diag) return;
            fprintf(stderr, "[p74diag] wscph %s n0=%zu N=%zu ncyc=%zu comp=%.2f deg=%.2f uf=%.2f cls=%.2f seg=%.2f cyc=%.2f ms\n",
                    tag, n0, wsc_diag_N, wsc_diag_ncyc,
                    wsc_ph[0], wsc_ph[1], wsc_ph[2], wsc_ph[3], wsc_ph[4], wsc_ph[5]);
        };
        wsc_tick();
        const int wsc_nt = wsc_omp_threads();   // 0 = pure serial walk

        // ---- GPU offload of comp/deg/uf/seg (C29_WALK_GPU).
        // Kernels live in solver/walk_gpu.cu (standalone TU, own code for
        // this walk only). Dense ids are sorted-endpoint ranks and
        // components/segments carry canonical min-node-id labels, a different
        // bijection than the host walk's first-seen numbering, but the WS-C
        // cycle inventory is a graph property (the walk is order-independent
        // as a SET, proven on the 500-core corpus), so the emitted solution set
        // is unchanged. Any GPU failure or invariant violation falls back to the
        // pure host walk. C29_WALK_GPU=0 (default) restores the pure host walk
        // for A/B.
        // C29_2CORE=1 (fused peel renumbers mid-walk) forces the host walk.
        static WalkGpu wgpu_eng;
        WalkGpuResult wgpu;
        bool wgpu_ok = false;
        if (walk_gpu_env()) {
            wgpu_ok = wgpu_eng.run(edges_in.data(), n0, wgpu);
            if (wsc_diag)
                fprintf(stderr, "[wgpu] %s n0=%zu N=%u K=%zu S=%u T=%zu "
                        "comp=%.2f deg=%.2f uf=%.2f seg=%.2f d2h=%.2f ms "
                        "(uf_it=%u seg_it=%u)\n",
                        wgpu_ok ? "ok" : "FALLBACK", n0, wgpu.N,
                        wgpu.comp_label.size(), wgpu.S, wgpu.seg_oids.size(),
                        wgpu.ms.comp, wgpu.ms.deg, wgpu.ms.uf, wgpu.ms.seg,
                        wgpu.ms.d2h, wgpu.uf_iters, wgpu.seg_iters);
            if (!wgpu_ok) fprintf(stderr, "[wgpu] GPU walk failed at n0=%zu -> host walk\n", n0);
        }

        size_t N = 0;
        if (!wgpu_ok) {
        // Coordinate-compress endpoints via incremental get-or-insert: O(n) expected,
        // no sort (the GGM path's sort+unique dominates its cost).
        idmap.reset_for_insert(n0 * wsc_cap_hint());   // hint only; get_or_insert grows if needed
        uint32_t next_id = 0;
        wsc_ea.resize(n0); wsc_eb.resize(n0);
        // Consecutive edges often share their u endpoint (always true on
        // slot0-sorted input, see the p74 seam's edge-order step), so reuse
        // the previous u's dense id instead of re-probing the map. Cuts hash
        // traffic to ~n probes on sorted input; equivalence is exact (the map
        // is a pure lookup, same key, same id either way).
        uint32_t last_u = 0xFFFFFFFFu, last_uid = 0;
        // The comp scan is DRAM-latency bound: random home-slot touches into a
        // table far larger than any cache, and the probe is a load->use
        // dependency so nothing overlaps. Software-prefetch the home slots for
        // both endpoints of the edge PFD ahead: each slot is warm in L1/L2 by the
        // time the scan reaches it, so the loop runs at memory throughput instead
        // of latency. This keeps the id allocation SERIAL (a shared atomic
        // counter serializes on one cacheline; per-thread blocks change the
        // bijection), ids stay first-seen scan order, so ea/eb and every
        // downstream output are byte-identical to the unprefetched walk, OMP-on
        // and OMP-off alike. No env gate (semantics are null).
        const size_t PFD = [] {   // lookahead in edges; env-tunable for sweeps
            const char *e = getenv("C29_WSC_PFD");
            return e && *e ? (size_t)atoi(e) : (size_t)32;
        }();   // default >> one probe's miss latency
        for (size_t k = 0; k < PFD && k < n0; k++) {
            idmap.prefetch((uint32_t)(edges_in[k] & 0xFFFFFFFFu));
            idmap.prefetch((uint32_t)(edges_in[k] >> 32));
        }
        for (size_t i = 0; i < n0; i++) {
            if (i + PFD < n0) {
                uint64_t en = edges_in[i + PFD];
                idmap.prefetch((uint32_t)(en & 0xFFFFFFFFu));
                idmap.prefetch((uint32_t)(en >> 32));
            }
            uint64_t e = edges_in[i];
            uint32_t u = (uint32_t)(e & 0xFFFFFFFFu);
            if (u == last_u) wsc_ea[i] = last_uid;
            else { last_u = u; wsc_ea[i] = last_uid = idmap.get_or_insert(u, next_id); }
            wsc_eb[i] = idmap.get_or_insert((uint32_t)(e >> 32), next_id);
        }
        N = next_id;
        wsc_diag_N = N;
        wsc_mark(0);
        } else {
            // GPU comp/deg/uf/seg already ran on-device; adopt the arrays.
            // Phase wall times come from the GPU event clock; d2h folds into
            // the seg bucket. wsc_tick() restarts the host clock for cls/cyc.
            wsc_ea.swap(wgpu.ea);
            wsc_eb.swap(wgpu.eb);
            N = wgpu.N;
            wsc_ph[0] += wgpu.ms.comp;
            wsc_ph[1] += wgpu.ms.deg;
            wsc_ph[2] += wgpu.ms.uf;
            wsc_ph[4] += wgpu.ms.seg + wgpu.ms.d2h;
            wsc_tick();
        }
        wsc_diag_N = N;

        if (!wgpu_ok) {
        wsc_deg.assign(N, 0);
        for (size_t i = 0; i < n0; i++) { wsc_deg[wsc_ea[i]]++; wsc_deg[wsc_eb[i]]++; }
        wsc_mark(1);
        } else {
            wsc_deg.swap(wgpu.deg);
        }

        // ---- C29_2CORE: fused 2-core peel ----------------------------------
        // Reuses the degree pass just computed. Queue-based linear peel of
        // degree<2 to fixpoint on the dense ids; removes only provably
        // cycle-free tree structure (any cycle has min degree >= 2); the
        // surviving edge list is compacted and dense ids renumbered so the
        // rest of WS-C runs on the tiny 2-core. Self-loops carry degree 2
        // and are never removed. Cost ~1-2 ms on a ~184K-edge core.
        static const bool two_core_f = [] {
            const char *e = getenv("C29_2CORE");
            return e && strcmp(e, "1") == 0;
        }();
        std::vector<uint64_t> ekeep;
        if (two_core_f) {
            auto tp0 = std::chrono::steady_clock::now();
            std::vector<uint32_t> off(N + 1, 0);
            for (size_t i = 0; i < n0; i++) { off[wsc_ea[i]]++; off[wsc_eb[i]]++; }
            uint32_t sum = 0;
            for (uint32_t v = 0; v < N; v++) { uint32_t c = off[v]; off[v] = sum; sum += c; }
            off[N] = sum;
            std::vector<uint32_t> adjarr(sum), fillp(off.begin(), off.end() - 1);
            for (size_t i = 0; i < n0; i++) {
                adjarr[fillp[wsc_ea[i]]++] = (uint32_t)i;
                adjarr[fillp[wsc_eb[i]]++] = (uint32_t)i;
            }
            std::vector<char> ealive(n0, 1), vdead(N, 0);
            std::vector<uint32_t> q;
            q.reserve(N);
            for (uint32_t v = 0; v < N; v++) if (wsc_deg[v] == 1) q.push_back(v);
            size_t qi = 0;
            int dropped = 0;
            while (qi < q.size()) {
                uint32_t v = q[qi++];
                if (vdead[v]) continue;
                if (wsc_deg[v] == 0) { vdead[v] = 1; continue; }
                if (wsc_deg[v] != 1) continue;
                vdead[v] = 1;
                for (uint32_t k = off[v]; k < off[v + 1]; k++) {
                    uint32_t e = adjarr[k];
                    if (!ealive[e]) continue;
                    ealive[e] = 0; dropped++;
                    uint32_t w = (wsc_ea[e] == v) ? wsc_eb[e] : wsc_ea[e];
                    if (--wsc_deg[w] == 1) q.push_back(w);
                    break;   // v had exactly one alive edge
                }
            }
            // compact survivors + renumber dense ids
            std::vector<uint32_t> remap(N, 0xFFFFFFFFu);
            std::vector<uint32_t> ea2, eb2;
            ea2.reserve(n0); eb2.reserve(n0);
            ekeep.reserve(n0);
            uint32_t N2 = 0;
            for (size_t i = 0; i < n0; i++) {
                if (!ealive[i]) continue;
                uint32_t a = wsc_ea[i], b = wsc_eb[i];
                if (remap[a] == 0xFFFFFFFFu) remap[a] = N2++;
                if (remap[b] == 0xFFFFFFFFu) remap[b] = N2++;
                ea2.push_back(remap[a]); eb2.push_back(remap[b]);
                ekeep.push_back(edges_in[i]);
            }
            wsc_ea.swap(ea2); wsc_eb.swap(eb2);
            N = N2;
            wsc_deg.assign(N, 0);
            for (size_t i = 0; i < wsc_ea.size(); i++) { wsc_deg[wsc_ea[i]]++; wsc_deg[wsc_eb[i]]++; }
            double tms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tp0).count();
            fprintf(stderr, "[2core-fused] in=%zu out=%zu dropped=%d prune_ms=%.2f\n",
                    n0, ekeep.size(), dropped, tms);
        }
        const std::vector<uint64_t> &edges = two_core_f ? ekeep : edges_in;
        const size_t n = two_core_f ? wsc_ea.size() : n0;

        // Connected components via union-find over edges. With OMP on,
        // a lock-free CAS union replaces the serial link loop. Union-find is
        // confluent, the partition is identical for any schedule, and the
        // component NUMBERING below is re-derived by an ascending first-seen
        // scan, so it matches the serial walk exactly (the numbering scan only
        // consumes the partition, not the forest shape).
        // (find is hoisted out of the host-only union block so the numbering
        // scan below, also host-only, can reuse it.)
        auto find = [&](uint32_t x) {
            while (wsc_parent[x] != x) { wsc_parent[x] = wsc_parent[wsc_parent[x]]; x = wsc_parent[x]; }
            return x;
        };
        if (!wgpu_ok) {
        wsc_parent.resize(N);
        if (wsc_nt > 1) {
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)N; i++) wsc_parent[i] = (uint32_t)i;
        } else {
            for (int64_t i = 0; i < (int64_t)N; i++) wsc_parent[i] = (uint32_t)i;
        }
        if (wsc_nt > 1) {
            auto wsc_union = [&](uint32_t a, uint32_t b) {
                for (;;) {
                    a = find(a); b = find(b);
                    if (a == b) return;
                    if (b < a) std::swap(a, b);   // link the larger root id under the smaller
                    if (c29_cas_u32((uint32_t *)&wsc_parent[a], a, b)) return;
                }
            };
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)n; i++) wsc_union(wsc_ea[i], wsc_eb[i]);
        } else {
            for (size_t i = 0; i < n; i++) {
                uint32_t ra = find(wsc_ea[i]), rb = find(wsc_eb[i]);
                if (ra != rb) wsc_parent[ra] = rb;
            }
        }
        }   // !wgpu_ok (host union-find)

        std::vector<uint32_t> comp_of(N, 0xFFFFFFFFu);
        std::vector<std::pair<size_t,size_t>> comp_stats;   // (nodes, edges)
        if (!wgpu_ok) {
        if (wsc_nt > 1) {
            // The expensive part is one find() per node (random chain
            // walks), run that in parallel into a root array; the numbering +
            // stats scans below stay serial ascending (identical numbering to
            // the serial walk, trivially deterministic).
            std::vector<uint32_t> croot(N);
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)N; i++) croot[i] = find((uint32_t)i);
            std::vector<uint32_t> root2comp(N, 0xFFFFFFFFu);
            size_t nc = 0;
            for (int64_t i = 0; i < (int64_t)N; i++) {
                uint32_t r = croot[i];
                if (root2comp[r] == 0xFFFFFFFFu) { root2comp[r] = (uint32_t)nc; nc++; comp_stats.push_back({0,0}); }
                uint32_t c = root2comp[r];
                comp_of[i] = c;
                comp_stats[c].first++;
            }
            for (size_t i = 0; i < n; i++) comp_stats[comp_of[wsc_ea[i]]].second++;
        } else {
            for (size_t i = 0; i < N; i++) {
                uint32_t r = find((uint32_t)i);
                if (comp_of[r] == 0xFFFFFFFFu) { comp_of[r] = (uint32_t)comp_stats.size(); comp_stats.push_back({0,0}); }
                comp_of[i] = comp_of[r];
                comp_stats[comp_of[i]].first++;
            }
            for (size_t i = 0; i < n; i++) comp_stats[comp_of[wsc_ea[i]]].second++;
        }
        } else {
            // GPU components: comp_of already carries the canonical ascending-
            // label rank per node; stats come from the GPU per-component counts.
            comp_of = std::move(wgpu.comp_of);
            comp_stats.resize(wgpu.comp_label.size());
            for (size_t c = 0; c < comp_stats.size(); c++)
                comp_stats[c] = { wgpu.comp_ncnt[c], wgpu.comp_ecnt[c] };
        }
        wsc_mark(2);

        // Cyclic components only (mu > 0); anything over the cap forces fallback.
        std::vector<char> cyc(comp_stats.size(), 0);
        for (size_t c = 0; c < comp_stats.size(); c++) {
            long mu = (long)comp_stats[c].second - (long)comp_stats[c].first + 1;
            if (mu <= 0) continue;
            if (mu > WSC_MU_CAP) {
                wsc_print("fb-mu");
                if (const char *p = walkdump_pfx()) dump_phases_fb(p, walkdump_seq() - 1);
                return false;
            }   // pathological core -> GGM fallback
            cyc[c] = 1;
        }

        // Compact storage for cyclic components only (few per core): map global
        // component id -> small local index, then bucket nodes/edges in one pass.
        std::vector<uint32_t> cyc_ids;
        std::vector<int32_t> cyc_idx(comp_stats.size(), -1);
        for (size_t c = 0; c < comp_stats.size(); c++) if (cyc[c]) { cyc_idx[c] = (int32_t)cyc_ids.size(); cyc_ids.push_back((uint32_t)c); }

        std::vector<std::vector<uint32_t>> comp_nodes(cyc_ids.size());
        for (size_t i = 0; i < N; i++) { int32_t ci = cyc_idx[comp_of[i]]; if (ci >= 0) comp_nodes[ci].push_back((uint32_t)i); }
        std::vector<std::vector<uint32_t>> comp_edges(cyc_ids.size());
        for (size_t eid = 0; eid < n; eid++) { int32_t ci = cyc_idx[comp_of[wsc_ea[eid]]]; if (ci >= 0) comp_edges[ci].push_back((uint32_t)eid); }
        wsc_diag_ncyc = cyc_ids.size();
        wsc_mark(3);

        // Union-find over deg-2 nodes -> chain segments. Same CAS-union
        // treatment as the component pass (partition schedule-independent;
        // segment NUMBERING below is the ascending first-seen scan, identical
        // to the serial walk). GPU path (wgpu_ok): all of this ran on-device.
        std::vector<uint32_t> seg_of(N, 0xFFFFFFFFu);
        size_t S = 0;
        std::vector<uint32_t> seg_internal, bnd_cnt, seg_oid_off, seg_oids;
        std::vector<uint64_t> bnd;   // packed (branch_node << 32) | eid
        std::vector<std::vector<uint32_t>> comp_segs(cyc_ids.size());
        if (!wgpu_ok) {
        wsc_p2.assign(N, 0xFFFFFFFFu);
        if (wsc_nt > 1) {
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)N; i++) wsc_p2[i] = wsc_deg[i] == 2 ? (uint32_t)i : 0xFFFFFFFFu;
        } else {
            for (size_t i = 0; i < N; i++) if (wsc_deg[i] == 2) wsc_p2[i] = (uint32_t)i;
        }
        auto find2 = [&](uint32_t x) {
            while (wsc_p2[x] != x) { wsc_p2[x] = wsc_p2[wsc_p2[x]]; x = wsc_p2[x]; }
            return x;
        };
        if (wsc_nt > 1) {
            auto wsc_union2 = [&](uint32_t a, uint32_t b) {
                for (;;) {
                    a = find2(a); b = find2(b);
                    if (a == b) return;
                    if (b < a) std::swap(a, b);
                    if (c29_cas_u32((uint32_t *)&wsc_p2[a], a, b)) return;
                }
            };
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t eid = 0; eid < (int64_t)n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                if (wsc_deg[a] == 2 && wsc_deg[b] == 2) wsc_union2(a, b);
            }
        } else {
            for (size_t eid = 0; eid < n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                if (wsc_deg[a] == 2 && wsc_deg[b] == 2) {
                    uint32_t ra = find2(a), rb = find2(b);
                    if (ra != rb) wsc_p2[ra] = rb;
                }
            }
        }

        // Group deg-2 nodes into segments (seg_of[i] = segment index).
        if (wsc_nt > 1) {
            std::vector<uint32_t> sroot(N);
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)N; i++) sroot[i] = wsc_deg[i] == 2 ? find2((uint32_t)i) : 0;
            for (int64_t i = 0; i < (int64_t)N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t r = sroot[i];
                if (seg_of[r] == 0xFFFFFFFFu) seg_of[r] = S++;
                seg_of[i] = seg_of[r];
            }
        } else {
            for (size_t i = 0; i < N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t r = find2((uint32_t)i);
                if (seg_of[r] == 0xFFFFFFFFu) seg_of[r] = S++;
                seg_of[i] = seg_of[r];
            }
        }

        // Flat per-segment storage: internal-edge counts, boundary endpoints, and a CSR
        // array of original edge ids (count -> prefix -> fill; no per-segment heap).
        seg_internal.assign(S, 0);
        bnd_cnt.assign(S, 0);
        bnd.assign(2 * (size_t)S, 0);
        std::vector<uint32_t> seg_oid_cnt(S, 0);
        if (wsc_nt > 1) {
            // Counting pass in parallel; the increments commute (values
            // are schedule-independent), atomics keep them race-free.
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t eid = 0; eid < (int64_t)n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                bool da = wsc_deg[a] == 2, db = wsc_deg[b] == 2;
                if (!da && !db) continue;
                uint32_t s = da ? seg_of[a] : seg_of[b];
                if (da && db) c29_fetch_add_u32(&seg_internal[s], 1u);
                else c29_fetch_add_u32(&bnd_cnt[s], 1u);
                c29_fetch_add_u32(&seg_oid_cnt[s], 1u);
            }
        } else {
            for (size_t eid = 0; eid < n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                bool da = wsc_deg[a] == 2, db = wsc_deg[b] == 2;
                if (!da && !db) continue;
                uint32_t s = da ? seg_of[a] : seg_of[b];
                if (da && db) seg_internal[s]++;
                else bnd_cnt[s]++;
                seg_oid_cnt[s]++;
            }
        }
        std::vector<uint32_t> seg_oid_off_h(S + 1, 0);
        for (size_t s = 0; s < S; s++) seg_oid_off_h[s + 1] = seg_oid_off_h[s] + seg_oid_cnt[s];
        seg_oid_off.swap(seg_oid_off_h);
        seg_oids.assign(seg_oid_off[S], 0);
        if (wsc_nt > 1) {
            // Fill pass in parallel with atomic slot claims. Within a
            // segment the oids/boundary entries land in schedule order, the
            // SET is schedule-independent, and every consumer below treats
            // them as a set (cycle enumeration reads all of a compressed
            // edge's oids; boundary endpoints are matched pairwise
            // undirected), so the emitted cycle inventory is unchanged.
            std::vector<uint32_t> fill_pos(seg_oid_off.begin(), seg_oid_off.end());
            std::vector<uint32_t> bnd_pos(S, 0);
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t eid = 0; eid < (int64_t)n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                bool da = wsc_deg[a] == 2, db = wsc_deg[b] == 2;
                if (!da && !db) continue;
                uint32_t s = da ? seg_of[a] : seg_of[b];
                seg_oids[c29_fetch_add_u32(&fill_pos[s], 1u)] = (uint32_t)eid;
                if (!(da && db)) bnd[(size_t)2 * s + c29_fetch_add_u32(&bnd_pos[s], 1u)] = ((uint64_t)(da ? b : a) << 32) | eid;
            }
        } else {
            std::vector<uint32_t> fill_pos(seg_oid_off.begin(), seg_oid_off.end());
            std::vector<uint32_t> bnd_pos(S, 0);
            for (size_t eid = 0; eid < n; eid++) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                bool da = wsc_deg[a] == 2, db = wsc_deg[b] == 2;
                if (!da && !db) continue;
                uint32_t s = da ? seg_of[a] : seg_of[b];
                seg_oids[fill_pos[s]++] = (uint32_t)eid;
                if (!(da && db)) bnd[(size_t)2 * s + bnd_pos[s]++] = ((uint64_t)(da ? b : a) << 32) | eid;
            }
        }

        if (wsc_nt > 1) {
            // Segment->component lookup in parallel (a segment lies in
            // exactly one component), then the same ascending first-seen
            // dedupe scan as the serial walk, comp_segs order is identical.
            std::vector<uint32_t> seg_comp(S, 0xFFFFFFFFu);
#pragma omp parallel for num_threads(wsc_nt) schedule(static)
            for (int64_t i = 0; i < (int64_t)N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t s = seg_of[i];
                int32_t ci = cyc_idx[comp_of[i]];
                if (ci >= 0) seg_comp[s] = (uint32_t)ci;
            }
            std::vector<char> seg_seen(S, 0);
            for (size_t i = 0; i < N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t s = seg_of[i];
                if (seg_seen[s]) continue;
                seg_seen[s] = 1;
                uint32_t ci = seg_comp[s];
                if (ci != 0xFFFFFFFFu) comp_segs[ci].push_back(s);
            }
        } else {
            std::vector<int32_t> seg_ci(S, -1);
            for (size_t i = 0; i < N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t s = seg_of[i];
                int32_t ci = cyc_idx[comp_of[i]];
                if (ci >= 0 && seg_ci[s] < 0) { seg_ci[s] = ci; comp_segs[ci].push_back(s); }
            }
        }
        } else {
            // GPU segments: adopt the on-device results and run the same
            // ascending first-seen comp_segs scan as the serial walk.
            seg_of = std::move(wgpu.seg_of);
            S = wgpu.S;
            seg_internal = std::move(wgpu.seg_internal);
            bnd_cnt = std::move(wgpu.seg_bndcnt);
            bnd = std::move(wgpu.seg_bnd);
            seg_oid_off = std::move(wgpu.seg_oid_off);
            seg_oids = std::move(wgpu.seg_oids);
            std::vector<int32_t> seg_ci(S, -1);
            for (size_t i = 0; i < N; i++) {
                if (wsc_deg[i] != 2) continue;
                uint32_t s = seg_of[i];
                int32_t ci = cyc_idx[comp_of[i]];
                if (ci >= 0 && seg_ci[s] < 0) { seg_ci[s] = ci; comp_segs[ci].push_back(s); }
            }
        }
        wsc_mark(4);

        // Per-component cycle search.
        for (size_t ci = 0; ci < cyc_ids.size(); ci++) {
            size_t c = cyc_ids[ci];
            size_t Vc = comp_stats[c].first, Ec = comp_stats[c].second;
            long mu = (long)Ec - (long)Vc + 1;
            if (mu <= 0) continue;                       // tree: no cycles

            std::vector<uint32_t> branch;
            for (uint32_t i : comp_nodes[ci]) if (wsc_deg[i] != 2) branch.push_back(i);
            if (wsc_diag) {
                std::vector<uint32_t> sv;
                for (uint32_t i : comp_nodes[ci]) if (wsc_deg[i] == 2 && seg_of[i] != 0xFFFFFFFFu) sv.push_back(seg_of[i]);
                std::sort(sv.begin(), sv.end());
                sv.erase(std::unique(sv.begin(), sv.end()), sv.end());
                fprintf(stderr, "[wsc-cyc] ci=%zu c=%zu Vc=%zu Ec=%zu mu=%ld branch=%zu segs=%zu d2=%zu uniq_segs=%zu smin=%u smax=%u\n",
                        ci, c, Vc, Ec, mu, branch.size(), comp_segs[ci].size(),
                        sv.empty() ? 0 : comp_nodes[ci].size() - branch.size(), sv.size(),
                        sv.empty() ? 0u : sv.front(), sv.empty() ? 0u : sv.back());
            }

            if (branch.empty()) {
                // Pure ring component: a single cycle of Ec edges.
                if (Ec == CYCLEN) {
                    Solution s;
                    for (size_t k = 0; k < Ec; k++) s.packed[k] = edges[comp_edges[ci][k]];
                    solutions.push_back(s);
                }
                continue;
            }

            // Compressed multigraph on branch nodes: direct branch-branch edges
            // (weight 1) + two-boundary segments (weight internal+2). Each
            // compressed edge carries its original edge ids for expansion.
            std::vector<std::pair<uint32_t,uint32_t>> ce;
            std::vector<uint32_t> cw;
            std::vector<std::vector<uint32_t>> ce_oids;   // original edge ids per compressed edge
            auto bidx = [&](uint32_t g) -> uint32_t { return (uint32_t)(std::lower_bound(branch.begin(), branch.end(), g) - branch.begin()); };

            for (uint32_t eid : comp_edges[ci]) {
                uint32_t a = wsc_ea[eid], b = wsc_eb[eid];
                if (wsc_deg[a] != 2 && wsc_deg[b] != 2) {
                    ce.push_back({bidx(a), bidx(b)}); cw.push_back(1);
                    std::vector<uint32_t> o; o.push_back(eid); ce_oids.push_back(std::move(o));
                }
            }
            for (uint32_t s : comp_segs[ci]) {
                if (bnd_cnt[s] != 2) continue;   // closed deg-2 ring in branched comp: impossible
                uint32_t b1 = (uint32_t)(bnd[(size_t)2 * s] >> 32);
                uint32_t b2 = (uint32_t)(bnd[(size_t)2 * s + 1] >> 32);
                ce.push_back({bidx(b1), bidx(b2)}); cw.push_back(seg_internal[s] + 2);
                std::vector<uint32_t> oids(seg_oids.begin() + seg_oid_off[s], seg_oids.begin() + seg_oid_off[s + 1]);
                ce_oids.push_back(std::move(oids));
            }

            // Exact enumeration via cycle space: every simple cycle is the GF(2) sum of a
            // unique subset of fundamental cycles (independent -> no double counting).
            long mu_c = (long)ce.size() - (long)branch.size() + 1;   // connected component
            if (mu_c < 0 || mu_c > WSC_MU_CAP) {
                wsc_print("fb-muc");
                if (wsc_diag)
                    fprintf(stderr, "[wsc-fbmuc] ci=%zu/%u ce=%zu branch=%zu mu_c=%ld (S=%zu segs=%zu)\n",
                            ci, (uint32_t)comp_stats.size(), ce.size(), branch.size(), mu_c,
                            S, comp_segs[ci].size());
                if (const char *p = walkdump_pfx()) dump_phases_fb(p, walkdump_seq() - 1);
                return false;
            }   // defensive: GGM fallback
            const size_t nce = ce.size();
            const size_t words = (nce + 63) / 64;

            // Spanning forest over branch nodes using non-self-loop edges.
            std::vector<std::vector<std::pair<uint32_t,uint32_t>>> tnbr(branch.size());
            for (size_t i = 0; i < nce; i++) {
                uint32_t a = ce[i].first, b = ce[i].second;
                if (a == b) continue;
                tnbr[a].push_back({b, (uint32_t)i});
                tnbr[b].push_back({a, (uint32_t)i});
            }
            std::vector<char> tvis(branch.size(), 0);
            std::vector<uint32_t> par(branch.size(), 0xFFFFFFFFu), pare(branch.size(), 0xFFFFFFFFu);
            {
                std::vector<uint32_t> q;
                for (uint32_t s = 0; s < branch.size(); s++) {
                    if (tvis[s]) continue;
                    tvis[s] = 1; par[s] = 0xFFFFFFFFu;
                    q.clear(); q.push_back(s);
                    size_t qi = 0;
                    while (qi < q.size()) {
                        uint32_t x = q[qi++];
                        for (auto &pr : tnbr[x]) {
                            if (!tvis[pr.first]) { tvis[pr.first] = 1; par[pr.first] = x; pare[pr.first] = (uint32_t)pr.second; q.push_back(pr.first); }
                        }
                    }
                }
            }

            // Fundamental cycle bitsets: for each non-tree edge e=(u,v): {e} + TREE path u..v.
            // The path walk must traverse spanning-tree edges only, walking the full
            // adjacency lets a non-tree edge shortcut its own endpoints and degenerates
            // the fundamental cycle.
            std::vector<std::vector<std::pair<uint32_t,uint32_t>>> ttree(branch.size());
            for (uint32_t v = 0; v < branch.size(); v++) {
                if (par[v] == 0xFFFFFFFFu) continue;
                uint32_t p = par[v], e = pare[v];
                ttree[p].push_back({v, e});
                ttree[v].push_back({p, e});
            }

            std::vector<std::vector<uint64_t>> fund(mu_c, std::vector<uint64_t>(words, 0));
            auto setbit = [](std::vector<uint64_t> &bs, size_t i) { bs[i >> 6] |= (1ULL << (i & 63)); };
            long fi = 0;
            for (size_t e = 0; e < nce; e++) {
                uint32_t a = ce[e].first, b = ce[e].second;
                bool is_tree_edge = false;
                if (a != b) {   // tree edge iff it was used to discover one endpoint from the other
                    if (par[b] == a && pare[b] == e) is_tree_edge = true;
                    else if (par[a] == b && pare[a] == e) is_tree_edge = true;
                }
                if (is_tree_edge) continue;
                std::vector<uint64_t> &bs = fund[fi++];
                setbit(bs, e);
                if (a != b) {
                    // BFS on the TREE from a until b found.
                    std::vector<uint32_t> tpar(branch.size(), 0xFFFFFFFFu), tpe(branch.size(), 0xFFFFFFFFu);
                    {
                        std::vector<uint32_t> q; q.push_back(a); tpar[a] = a;
                        size_t qi = 0; bool found = false;
                        while (qi < q.size() && !found) {
                            uint32_t x = q[qi++];
                            for (auto &pr : ttree[x]) {   // TREE edges only
                                if (tpar[pr.first] != 0xFFFFFFFFu) continue;
                                tpar[pr.first] = x; tpe[pr.first] = pr.second;
                                if (pr.first == b) { found = true; break; }
                                q.push_back(pr.first);
                            }
                        }
                    }
                    uint32_t cur = b;
                    while (cur != a) { setbit(bs, tpe[cur]); cur = tpar[cur]; }
                }
            }

            if (fi != mu_c) {
                wsc_print("fb-fi");
                if (const char *p = walkdump_pfx()) dump_phases_fb(p, walkdump_seq() - 1);
                return false;
            }   // defensive: fund count mismatch -> GGM fallback

            // Enumerate all non-empty subsets of fundamental cycles.
            for (long mask = 1; mask < (1L << mu_c); mask++) {
                std::vector<uint64_t> acc(words, 0);
                long total_w = 0; bool ok = true;
                for (long k = 0; k < mu_c && ok; k++) if ((mask >> k) & 1L) {
                    for (size_t wi = 0; wi < words; wi++) acc[wi] ^= fund[k][wi];
                }
                // Decode edge set, check single simple cycle of weight CYCLEN.
                std::vector<long> ndeg(branch.size(), 0);
                bool any = false;
                for (size_t e = 0; e < nce; e++) {
                    if (!((acc[e >> 6] >> (e & 63)) & 1ULL)) continue;
                    any = true;
                    uint32_t a = ce[e].first, b = ce[e].second;
                    ndeg[a] += (a == b) ? 2 : 1;
                    if (b != a) ndeg[b]++;
                    total_w += cw[e];
                }
                if (!any || total_w != CYCLEN) continue;
                for (uint32_t i = 0; i < branch.size(); i++) {
                    if (ndeg[i] != 0 && ndeg[i] != 2) { ok = false; break; }
                }
                if (!ok) continue;
                // Connectivity of nonzero-degree nodes over selected edges.
                std::vector<char> cv(branch.size(), 0);
                uint32_t start = 0xFFFFFFFFu, cnt = 0;
                for (uint32_t i = 0; i < branch.size(); i++) if (ndeg[i] == 2) { if (start == 0xFFFFFFFFu) start = i; cnt++; }
                std::vector<uint32_t> q; q.push_back(start); cv[start] = 1; long seen_cnt = 1; size_t qi = 0;
                while (qi < q.size()) {
                    uint32_t x = q[qi++];
                    for (size_t e = 0; e < nce; e++) {
                        if (!((acc[e >> 6] >> (e & 63)) & 1ULL)) continue;
                        uint32_t a = ce[e].first, b = ce[e].second;
                        uint32_t y = 0xFFFFFFFFu;
                        if (a == x) y = b; else if (b == x) y = a;
                        if (y != 0xFFFFFFFFu && !cv[y]) { cv[y] = 1; seen_cnt++; q.push_back(y); }
                    }
                }
                if (seen_cnt != cnt) continue;

                // Valid simple CYCLEN-cycle: expand compressed edges to original packed u64s.
                Solution s; int k2 = 0; bool bad = false;
                for (size_t e = 0; e < nce && !bad; e++) {
                    if (!((acc[e >> 6] >> (e & 63)) & 1ULL)) continue;
                    for (uint32_t oid : ce_oids[e]) s.packed[k2++] = edges[oid];
                }
                if (k2 == CYCLEN) solutions.push_back(s);   // weight check guarantees this
            }
        }
        wsc_mark(5);
        if (const char *p = walkdump_pfx())
            dump_phases(p, walkdump_seq() - 1, n, N, edges, wsc_ea, wsc_eb, wsc_deg, comp_of, seg_of);
        wsc_print("ok");
        return true;
    }

    // ---- Walk parity harness (C29_WALKDUMP=<prefix>) -----------------------
    // Env-gated, default OFF, zero cost otherwise. Per set_edges call (sequence-
    // indexed, host and GPU arms traverse the same nonce sequence, so files pair
    // up 1:1) it dumps:
    //   <prefix>_cycles_%03u.bin  canonical cycle inventory (solutions sorted
    //                             within and across, packed u64 edges), must
    //                             be byte-identical host vs GPU, det x2.
    //   <prefix>_phases_%03u.bin  canonical phase signature: per unique raw
    //                             endpoint (sorted), the component key and
    //                             segment key (min raw endpoint id of the
    //                             set), identical iff the comp/seg partitions
    //                             match despite different dense-id numbering.
    //                             magic 2 = WS-C fallback sentinel (same on both
    //                             arms).
    static const char *walkdump_pfx() {
        const char *e = getenv("C29_WALKDUMP");
        return e && *e ? e : nullptr;
    }
    static unsigned &walkdump_seq() { static unsigned s = 0; return s; }

    static void dump_cycles(const char *pfx, unsigned seq, const std::vector<Solution> &sols) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s_cycles_%03u.bin", pfx, seq);
        FILE *f = fopen(fn, "wb");
        if (!f) return;
        std::vector<std::vector<uint64_t>> v;
        v.reserve(sols.size());
        for (const auto &sol : sols) {
            std::vector<uint64_t> e(sol.packed, sol.packed + CYCLEN);
            std::sort(e.begin(), e.end());
            v.push_back(std::move(e));
        }
        std::sort(v.begin(), v.end());
        uint32_t magic = 1;
        uint64_t nsol = v.size();
        fwrite(&magic, 4, 1, f);
        fwrite(&nsol, 8, 1, f);
        for (const auto &e : v) fwrite(e.data(), 8, CYCLEN, f);
        fclose(f);
    }

    static void dump_phases_fb(const char *pfx, unsigned seq) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s_phases_%03u.bin", pfx, seq);
        FILE *f = fopen(fn, "wb");
        if (!f) return;
        uint32_t magic = 2;   // WS-C mu-cap fallback sentinel
        fwrite(&magic, 4, 1, f);
        fclose(f);
    }

    static void dump_phases(const char *pfx, unsigned seq, size_t n, size_t N,
                            const std::vector<uint64_t> &edges,
                            const std::vector<uint32_t> &ea, const std::vector<uint32_t> &eb,
                            const std::vector<uint32_t> &deg,
                            const std::vector<uint32_t> &comp_of,
                            const std::vector<uint32_t> &seg_of) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s_phases_%03u.bin", pfx, seq);
        FILE *f = fopen(fn, "wb");
        if (!f) return;
        struct Ent { uint32_t raw, c, s; };
        std::vector<Ent> ents(N);
        if (N) {
            std::vector<uint32_t> raw_of(N, 0), ck(N, 0xFFFFFFFFu), sk(N, 0xFFFFFFFFu);
            for (size_t i = 0; i < n; i++) {
                raw_of[ea[i]] = (uint32_t)(edges[i] & 0xFFFFFFFFu);
                raw_of[eb[i]] = (uint32_t)(edges[i] >> 32);
            }
            for (size_t i = 0; i < N; i++) {
                uint32_t c = comp_of[i];
                if (raw_of[i] < ck[c]) ck[c] = raw_of[i];
                if (deg[i] == 2) { uint32_t s = seg_of[i]; if (raw_of[i] < sk[s]) sk[s] = raw_of[i]; }
            }
            for (size_t i = 0; i < N; i++)
                ents[i] = { raw_of[i], ck[comp_of[i]], deg[i] == 2 ? sk[seg_of[i]] : 0xFFFFFFFFu };
            std::sort(ents.begin(), ents.end(), [](const Ent &a, const Ent &b) { return a.raw < b.raw; });
        }
        uint32_t magic = 1, m = (uint32_t)N;
        fwrite(&magic, 4, 1, f);
        fwrite(&m, 4, 1, f);
        if (N) fwrite(ents.data(), sizeof(Ent), N, f);
        fclose(f);
    }

    // The GGM walk core (MAX_PATH, path(), reverse(), find_solutions(), the
    // nodes/graphU/graphV/mark/path_scratch state and the ggm_path driver)
    // is not in this tree: it was GPL-3.0 lineage (GGM CGraph.FindSolutions
    // port, kept in git history). Its clean-room re-derivation lives in
    // solver/p81/p81_finder.cpp and is routed unconditionally as the WS-C
    // mu-cap fallback: WS-C (find_solutions_wsC, default on) is the only
    // primary finder, with no other arm.
};

// ============================================================================
// Clean-room GGM host 42-cycle walk, layout check. The walk lives in
// solver/p81/p81_finder.{h,cpp} (re-derived from the finder mechanism notes
// only; two-person clean-room rule). The banner/replay helpers sit BEFORE
// the CycleFinder struct (set_edges_impl, an in-class member body, calls
// them, so they must be declared first); the p81_Solution ->
// CycleFinder::Solution conversion is inlined at the single ROUTE point of
// set_edges_impl. Routing: WS-C (default on) is the only primary finder and
// the p81 clean-room walk the only fallback. The GGM walk arm is not in this
// file (kept only in git history).
// ============================================================================
static_assert(sizeof(p81_Solution) == sizeof(CycleFinder::Solution),
              "p81_Solution must stay layout-identical "
              "to CycleFinder::Solution");

// ============================================================================
// Clean-room GGM recovery trio routing.
// Route: the recovery trio (constant upload + 0xFF memset + scan launch) at
// the RecoveryWorker loop (which also routes the p74-layout worker, same
// RecoveryWorker struct) and the Ctx::recover inline fallback go to the p81_
// re-derivation (solver/p81/p81_recovery.{h,cu}, written from the recovery
// mechanism notes only). Default on and the only recovery implementation.
// At the inline fallback the async upload also fixes the blocking-upload race:
// the upload lands on the Ctx stream, ordered before the memset/kernel below.
// Recovery runs after the trim/seed stages and shares no state with them
// except the constant (worker-serialized).
// One-shot [recovorig] banner: the text says clean-room p81, not "original";
// "orig" naming is historical, same wrinkle as trim/seed.
// Thread-safe one-shot: called from the worker loop and the inline fallback.
static void recovery_p81_banner() {
    static const bool once = [] {
        fprintf(stderr, "[recovorig] p81 clean-room recovery (solver/p81/)\n");
        return true;
    }();
    (void)once;
}

// Parity instrument: C29_RECOVERY_DUMP=1 dumps the sorted 42 recovered
// indices at both consumers (handle74 + handle_cycle). Diagnostic only;
// default off.
static bool recovery_dump_on() {
    const char *e = getenv("C29_RECOVERY_DUMP");
    return e && strcmp(e, "1") == 0;
}

// ============================================================================
// RecoveryWorker: runs the recovery scan on a DEDICATED stream + buffer, off
// the main pipeline's critical path. The main loop submits candidate cycles after
// walking graph r-1; the worker resolves them concurrently with trim(r).
//
// Contention note: recovery kernels DO steal bandwidth from a concurrent
// trim, but solutions are rare (~1/42 per graph), so the aggregate cost is
// negligible and the worker simply runs free on its own stream. The
// pipeline's real ceiling is sustained-load GPU throttling (SM clocks drop
// under 100% duty vs bursty serial mode).
//
// Safety: the candidate upload writes a single global __constant__ array, so
// at most one recovery job may be in flight, the worker processes jobs
// strictly sequentially. Trim kernels never read that constant, so no
// cross-stream race.
// This is the only mutable
// device-global in the per-graph path, and it stays single-flight under
// C29_CONTEXTS=2 because the RecoveryWorker is one thread on one stream,
// two contexts' recoveries queue behind each other on it. If recovery ever
// goes multi-threaded/multi-stream, this constant must become per-context
// state passed as a kernel argument FIRST (scripts/check_no_globals.sh
// guards against new mutable globals, not this audited one).
// ============================================================================
struct RecoveryWorker {
    std::thread thread;
    cudaStream_t stream = nullptr;
    int32_t *d_idx = nullptr;
    bool running = false;
    int worker_device = 0;   // device the solver is bound to; pinned in loop()

    struct Job {
        uint64_t nonce = 0;
        uint8_t mining_hash[32];
        unsigned long long seq = 0;   // --job-stream: originating job's seq (cycle attribution)
        CycleFinder::Solution sol;
        std::vector<uint32_t> result;   // filled by worker (empty on failure)
        bool done = false;
    };

    std::mutex mtx;
    std::condition_variable cv_job, cv_done;
    Job *cur = nullptr;
    std::vector<Job *> backlog;   // overflow queue: submit() may outrun worker pickup
                                  // when one graph yields multiple cycles (a second submit()
                                  // would otherwise overwrite the queued job in cur, leaking
                                  // its pending credit -> drain_all() deadlock)
    bool stopping = false;
    int pending = 0;
    int recovery_count = 0;   // worker-thread only (diagnostics)

    void start() {
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return;
        if (cudaMalloc((void **)&d_idx, TARI_C29_PROOFSIZE * sizeof(int32_t)) != cudaSuccess) return;
        running = true;
        thread = std::thread([this] { loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!running) return;
            stopping = true;   // worker drains backlog, then exits
            cv_job.notify_all();
        }
        thread.join();
        running = false;
        if (d_idx) cudaFree(d_idx);
        if (stream) cudaStreamDestroy(stream);
    }

    void submit(uint64_t nonce, const uint8_t mining_hash[32], unsigned long long seq,
                const CycleFinder::Solution &sol) {
        Job j;
        j.nonce = nonce;
        memcpy(j.mining_hash, mining_hash, 32);
        j.seq = seq;
        j.sol = sol;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!running) return;   // worker failed to start; caller handles inline
            if (!cur) cur = new Job(std::move(j));
            else backlog.push_back(new Job(std::move(j)));   // never overwrite a queued job
            pending++;
        }
        cv_job.notify_one();
    }

    // Non-blocking: pop all COMPLETED jobs (in submission order). Jobs still in
    // flight stay queued, call again on a later iteration.
    std::vector<Job *> poll() {
        std::lock_guard<std::mutex> lk(mtx);
        std::vector<Job *> out;
        for (auto *j : done_list) out.push_back(j);
        done_list.clear();
        return out;
    }

    // Block until every submitted job has completed; returns the last batch of
    // results (jobs may have been consumed earlier via poll()).
    std::vector<Job *> drain_all() {
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [this] { return pending == 0; });
        }
        return poll();
    }

private:
    std::vector<Job *> done_list;   // guarded by mtx

    void loop() {
        // The worker thread runs its own CUDA stream; it must also pin the
        // device context. Without this, the context defaults to device 0, so
        // benchmark runs on --device 1 executed every recovery on GPU 0
        // (slowing the miner) and the miner's own recoveries ran on ITS
        // device-0 context while GPU 1 was supposedly solving.
        cudaSetDevice(worker_device);
        for (;;) {
            Job *job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_job.wait(lk, [this] { return stopping || cur || !backlog.empty(); });
                if (cur) { job = cur; cur = nullptr; }
                else if (!backlog.empty()) { job = backlog.front(); backlog.erase(backlog.begin()); }
                else     { job = nullptr; }   // stopping with nothing queued: exit
            }
            if (!job) break;

            bool ok = false;
            auto rj0 = std::chrono::steady_clock::now();
            {
                tari_siphash_keys keys;
                std::vector<int32_t> h_idx(TARI_C29_PROOFSIZE, -1);
                tari_c29_derive_keys(job->nonce, job->mining_hash, &keys);
                // Stream-ordered constant upload: a plain cudaMemcpyToSymbol
                // lands on the default stream, which this non-blocking
                // stream does not synchronize with, the kernel could read the
                // constant before the copy lands (observed as 100% misses when
                // device 0 was busy). Uploading on the same stream orders it.
                // The trio routes to the p81 clean-room re-derivation (this
                // loop also serves the p74-layout worker).
                recovery_p81_banner();
                cudaError_t rc = p81_recovery_set_async(job->sol.packed, stream);
                if (rc == cudaSuccess) {
                    rc = cudaMemsetAsync(d_idx, 0xFF, TARI_C29_PROOFSIZE * sizeof(int32_t), stream);
                    if (rc == cudaSuccess) {
                        p81_Recovery<<<1024, 512, 0, stream>>>(keys.k0, keys.k1, keys.k2, keys.k3, (int *)d_idx);
                        rc = cudaStreamSynchronize(stream);
                    }
                }
                if (rc == cudaSuccess) {
                    rc = cudaMemcpy(h_idx.data(), d_idx, TARI_C29_PROOFSIZE * sizeof(int32_t), cudaMemcpyDeviceToHost);
                }
                if (rc == cudaSuccess) {
                    for (int i = 0; i < TARI_C29_PROOFSIZE; i++) {
                        if (h_idx[i] < 0) break;
                        job->result.push_back((uint32_t)h_idx[i]);
                    }
                    ok = (job->result.size() == (size_t)TARI_C29_PROOFSIZE);
                }
            }
            double rj_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rj0).count();
            if (recovery_count < 8) {
                printf("  [diag] recovery %d: %.1f ms (ok=%d)\n", ++recovery_count, rj_ms, ok ? 1 : 0);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                job->done = true;
                done_list.push_back(job);
                pending--;
                cv_done.notify_all();
            }
        }
    }
};

// ============================================================================
// Solver context: device buffers + one-attempt solve.
// ============================================================================
// ---- CUDA-graph rounds capture (C29_ROUNDS_GRAPH) -------------------------
// State per solver Ctx (file-scope POD; one Ctx = one captured graph, so the
// C29_CONTEXTS=2 pipelined loop captures two independent execs). The captured
// sequence is the PRODUCTION coupler arm's post-seed rounds body (r0 -> join
// -> r1/r2 -> r3 -> trim x ntrims -> tail): keys only enter via the seed
// (which stays inline, it takes the per-nonce siphash keys), and every
// captured op's inputs flow through device buffers the seed wrote, so a
// replay is semantically identical to the inline launch order. There is no
// per-round kept fetch or ovf check to hoist, launch_trim is already fully
// async; the win is pure launch-overhead removal (per-round launches +
// memsets collapse into 1 graph launch).
struct C29RoundsGraph {
    cudaStream_t cap_stream = nullptr;   // capture-only stream; never executes
    cudaGraphExec_t exec = nullptr;
    int captured_ntrims = -1;            // recapture key (ntrims is run-fixed)
};

// C29_DUMP_IT dumps go straight D2H per bucket (see Ctx::it_dump_class).

struct Ctx {
    uint8_t *d_buffer = nullptr;      // total allocation (A-space + B region)
    uint8_t *d_bufferMid = nullptr;   // SeedA output
    uint8_t *d_bufferB = nullptr;     // B-half1
    uint32_t *d_indexesA = nullptr;
    uint32_t *d_indexesB = nullptr;
    unsigned long long *d_seed_masks = nullptr;
    void *d_bufferMid_sep = nullptr;   // disjoint Mid for C29_SEED_BM; one mask per 64-edge block, PER CONTEXT
    coupler_ctx *g_coupler = nullptr;   // C29_COUPLER=1: coupler front-end region (~5.6 GB)
    // ---- C29_SEED_REPLAY -----------------------------------------------
    // Seed-ceiling probe, INLINE head (coupler head's gate lives in the coupler
    // TU's phase_seed). Fixed nonce => Seed2B's output set {d_buffer[0..A_bytes)
    // + the full d_indexesA array} is byte-identical every graph: graph 1 runs
    // the real seed and D2D-snapshots into these per-ctx backups; graphs 2+
    // restore and skip seedA/seedB/memsets. d_bufferMid + d_indexesB are
    // seed-internal (r2ab re-memsets d_indexesB). Parity-clean by construction:
    // replay arms must verify 0; nonzero verify = probe defect.
    // sr_state 0 off / 1 armed / 2 replaying. Env unset => byte-identical path.
    uint8_t *sr_bufA = nullptr;
    uint32_t *sr_idxA = nullptr;
    int sr_state = 0;
    // ---- C29_DEGTABLE census snapshot/restore -------------------------
    // 64 MiB table = two per-site 32 MiB regions (r2a words [0,2048*4096),
    // r2b [2048*4096, 2*2048*4096)), 2048 buckets x 16 KB (4096 words of the
    // seen-twice bank) each. dt_state: 0 off (env unset = byte-identical
    // path) / 1 snapshot graph (pass-1 runs + flush) / 2 replay graphs
    // (pass-1 skipped, bank D2D-restored). Requires C29_SEED_REPLAY=1, the
    // census is a pure function of the source image + live counts, both of
    // which are only identical across graphs under the seed replay; the arm
    // gate below hard-errors every other configuration.
    uint32_t *d_degtable = nullptr;
    int dt_state = 0;
    // ---- 6-B split-array image pair (C29_ROUNDS_P83) -------
    // set 0 = the "A" image (aDown / d_buffer role), set 1 = the "B" image
    // (d_bufferB role). Both sized at the r1/r2 cap DUCK_EDGES_B/2 per
    // bucket x 4096 buckets (the r3/trim /4 cap reuses the same rows);
    // ~1.03 GiB per set, ~2.07 GiB total, allocated lazily on first p83 use.
    uint32_t *p83_w[2] = {nullptr, nullptr};
    uint16_t *p83_h[2] = {nullptr, nullptr};
    bool p83_adapted = false;   // head ran p83_enter for the current graph
    int32_t *h_edges_pinned = nullptr;
    cudaStream_t stream = nullptr;

    // Per-context pipelining state. Each Ctx already owns its
    // stream/buffers/events; these additions give the 2-context loop its
    // count/edges readback plumbing. Everything here only engages when
    // contexts_on is set (C29_CONTEXTS >= 2 granted); the k=1 path stays
    // byte-identical. Events are timing-free (DisableTiming): they only
    // order, they never measure.
    bool contexts_on = false;
    cudaEvent_t ev_count_done = nullptr;   // after this graph's count D2H
    cudaEvent_t ev_rb_done = nullptr;      // after this graph's edges D2H
    uint32_t *h_count_pinned = nullptr;    // pinned 4-byte count readback

    // Pinned-buffer handoff. With W>=2 walk
    // workers the main thread may not issue this context's NEXT edges D2H
    // until the worker that took the previous graph's item has copied out of
    // h_edges_pinned. rb_busy is set by the main thread when the D2H is
    // issued (readback_begin) and cleared by the worker after readback_end
    // has copied the edges into its own vector and captured the ctx stats.
    std::mutex rb_mtx;
    std::condition_variable rb_cv;
    bool rb_busy = false;
    // Count-wait measured by readback_begin on the main thread; consumed by
    // readback_end on the worker (same ctx, serialized by the handoff).
    double rb_count_wait_ms = 0.0;

    size_t A_bytes, B_bytes, quarter_bytes;
    static uint8_t *s_probe_base;   // C29_VRAMPROBE: base for region-offset logs
    static uint64_t s_probe_nonce;  // C29_VRAMPROBE: nonce of the in-flight graph

    // ---- Chunked layout ---------------------------------------------------
    // k>=4 allocates per-pass slices + dedicated B halves + a cap-sized
    // downstream A region instead of the static overlapping A+B buffer:
    //   [R1: S][R2: S][Bh0: B][Bh1: B] (+ [Aout: B] when 2S < B)
    // R1/R2 hold the per-pass Mid / A-space slices (seedA_p -> seedB_p ->
    // r2ab_p consume them in stream order, so each pass reuses the same
    // bytes); Bh0/Bh1 accumulate r2ab dst across passes; aDown is the
    // downstream A-side base (join dst onward + finish_trim readback).
    // k<=3 keeps the static layout (its B-half0 overlap beats chunking).
    bool chunked = false;
    int eff_k = 1;                  // effective pass count (env k, or auto-selected 4)
    size_t free_before_init = 0;    // free VRAM right after cudaSetDevice (Phase 2 probe)
    uint8_t *aDown = nullptr;       // downstream A-space base (static: == d_buffer)
    uint8_t *R1 = nullptr, *R2 = nullptr;
    int32_t *d_indexesMid = nullptr;   // chunked only: per-pass seed staging counters
    size_t slice_bytes = 0;         // S = maxRows * (A_bytes/64)
    int pass_g0[4], pass_g1[4];     // per-pass group windows (4096-group space)
    int pass_rows_max = 0;
    // One JSON line per buffer-region touch. Region id: 0=A-space, 1=B-half0,
    // 2=B-half1/Mid, -1=outside allocation (host/other).
    static void probe(const char *site, const void *p, int b0, int b1) {
        static const bool on = env_set("C29_VRAMPROBE");
        if (!on || !s_probe_base) return;
        long long off = (const uint8_t *)p - s_probe_base;
        fprintf(stderr, "{\"type\":\"vprobe\",\"nonce\":%llu,\"site\":\"%s\",\"off\":%lld,\"b0\":%d,\"b1\":%d}\n",
                (unsigned long long)s_probe_nonce, site, off, b0, b1);
    }

    bool init(int device, bool with_contexts = false) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            free_before_init = free_b;
            fprintf(stderr, "{\"type\":\"vprobe-init\",\"free_before\":%zu,\"total\":%zu}\n", free_b, total_b);
        }
        A_bytes = BUFFER_SIZE_A * 8;
        B_bytes = BUFFER_SIZE_B * 8;
        quarter_bytes = A_bytes / 4;
        // Chunked layout: only when the
        // per-pass pipeline actually SHRINKS the allocation. The static
        // layout's B-half0 rides inside A-space's top B bytes; chunking needs
        // it dedicated (+B), so chunked wins only when 2S + 2B < A + B,
        // true for k=4 (4.58 vs 5.31 GiB), false for k<=3. Exotic
        // seed modes and the coupler front-end keep the static layout.
        //
        // VRAM probe + graceful fallback. An EXPLICIT
        // C29_MULTIPASS always wins (the host config's memory plan flows
        // through it). When it is UNSET and the static layout would not fit
        // the free VRAM, auto-select chunked k=4 instead of refusing; if even
        // that doesn't fit, report and fail cleanly (no OOM crash). The probe
        // only ever engages on a card that would otherwise REFUSE, so every
        // card that works today keeps its exact current behavior. The
        // C29_VRAM_LIMIT test hook overrides the probed free value so the
        // degraded paths are testable on roomy cards.
        int mk = mp_k();
        const char *mk_env = getenv("C29_MULTIPASS");
        const bool explicit_k = mk_env != nullptr && *mk_env != '\0';
        const bool chunk_eligible = roundsv2_on() == 0 && !coupler_wanted(device);
        chunked = mk >= 4 && chunk_eligible;
        size_t total;
        const size_t static_total = BUFFER_SIZE_U32 * 8;
        constexpr size_t VRAM_HEADROOM = 256ull << 20;   // context + indexes + pinned + safety
        size_t free_probe = free_before_init;            // captured right after cudaSetDevice
        if (const char *l = getenv("C29_VRAM_LIMIT")) {  // TEST HOOK: simulate a smaller card
            free_probe = strtoull(l, nullptr, 10);
            fprintf(stderr, "[chunkalloc] C29_VRAM_LIMIT test hook: probing with free=%zu instead of %zu\n",
                    free_probe, free_before_init);
        }
        // Degrade path: an AUTO-enabled coupler front-end can
        // never fit when free_probe < static_total (~5.6 GB extra on top of the
        // base layout), so it must not block the chunked fallback, only an
        // EXPLICIT C29_COUPLER=1 does (user asked for it: hard fail below).
        // Without this, cc>=8.9 cards with low free VRAM refuse to init instead
        // of degrading.
        const char *cp_env = getenv("C29_COUPLER");
        bool coupler_explicit_on = false;
        if (cp_env && *cp_env) {
            coupler_explicit_on = !(strcmp(cp_env, "0") == 0 || strcmp(cp_env, "off") == 0 || strcmp(cp_env, "false") == 0);
        }
        const bool degrade_eligible = roundsv2_on() == 0 && !coupler_explicit_on;
        if (!chunked && !explicit_k && degrade_eligible && free_probe < static_total) {
            // free_probe < static_total: static won't fit. Try chunked k=4.
            const size_t k4_slice = (size_t)(A_bytes / 4);          // 16 rows x A/64
            const size_t k4_total = 2 * k4_slice + 2 * B_bytes
                                    + (2 * k4_slice < B_bytes ? B_bytes : 0);
            if (k4_total + VRAM_HEADROOM <= free_probe) {
                mk = 4;
                chunked = true;
                fprintf(stderr, "[chunkalloc] auto-selected k=4 (chunked): free VRAM %.2f GiB < static need %.2f GiB; degrading instead of refusing; set C29_MULTIPASS=1 to force the full-rate static path instead (it will fail to init on this card)\n",
                        free_probe / 1073741824.0, static_total / 1073741824.0);
            } else {
                fprintf(stderr, "[chunkalloc] free VRAM %.2f GiB is below even the chunked k=4 need (%.2f GiB); refusing cleanly (host reports failed init)\n",
                        free_probe / 1073741824.0, k4_total / 1073741824.0);
                return false;
            }
        }
        if (chunked) {
            int maxRows = 0;
            for (int p = 0; p < mk; p++) {
                pass_g0[p] = (p * 64 / mk) * 64;
                pass_g1[p] = ((p + 1) * 64 / mk) * 64;
                const int r = (pass_g1[p] - pass_g0[p]) / 64;
                if (r > maxRows) maxRows = r;
            }
            pass_rows_max = maxRows;
            slice_bytes = (size_t)maxRows * (A_bytes / 64);   // bytes per staging row * max rows
            const bool aout_sep = 2 * slice_bytes < B_bytes;  // join dst needs B bytes
            total = 2 * slice_bytes + 2 * B_bytes + (aout_sep ? B_bytes : 0);
            if (cudaMalloc((void **)&d_buffer, total) != cudaSuccess) return false;
            R1 = d_buffer;
            R2 = d_buffer + slice_bytes;
            d_bufferB = R2 + slice_bytes + B_bytes;   // Bh1; Bh0 = d_bufferB - B_bytes
            aDown = aout_sep ? (d_bufferB + B_bytes) : R1;   // A_down aliases the (free-at-join) slice area
            d_bufferMid = nullptr;                    // unused on this path
            fprintf(stderr, "[chunkalloc] k=%d chunked layout: slices %.2f GiB x2 + B halves %.2f GiB x2%s = %.2f GiB total (static %.2f GiB); maxRows=%d\n",
                    mk, slice_bytes / 1073741824.0, B_bytes / 1073741824.0,
                    aout_sep ? " + Aout 1.28 GiB" : "", total / 1073741824.0,
                    (A_bytes + B_bytes) / 1073741824.0, maxRows);
        } else {
        total = BUFFER_SIZE_U32 * 8;
        if (cudaMalloc((void **)&d_buffer, total) != cudaSuccess) return false;
        // C29_SEED_BM reads Mid sequentially while scattering A-space writes, so it needs Mid
        // DISJOINT from the A-space: the shipped layout places Mid at [B_bytes, alloc) which overlaps the
        // A-space by 2.75 GiB, and only Seed2B's constant 1.376 GB read-behind-write lag makes that safe.
        d_bufferMid = d_buffer + B_bytes;      // SeedA staging region (shipped, aliased)
        {
            const char *bm = getenv("C29_SEED_BM");
            if (bm && *bm && atoi(bm)) {
                void *midsep = nullptr;
                const size_t mid_bytes = (size_t)2048ull * 264192ull * 8ull;
                if (cudaMalloc(&midsep, mid_bytes) == cudaSuccess) {
                    d_bufferMid = (uint8_t *)midsep;
                    d_bufferMid_sep = midsep;
                    fprintf(stderr, "separate Mid allocation (%.2f GiB) - arm runs disjoint\n",
                            (double)mid_bytes / 1073741824.0);
                } else {
                    fprintf(stderr, "separate Mid alloc FAILED - arm keeps the aliased tail (expect races)\n");
                }
            }
        }
        d_bufferB   = d_buffer + A_bytes;      // B-half1; B-half0 = d_bufferB - B_bytes
        aDown = d_buffer;
        }
        eff_k = mk;
        // Chunked layout (explicit OR auto-selected on low VRAM) is
        // not converted, hard error rather than a silent AoS fallback.
        if (soa_on() && chunked) {
            fprintf(stderr, "[soa] C29_SOA=1 set but the chunked multi-pass layout was selected (C29_MULTIPASS or VRAM auto-degrade); not converted in the P4b prototype; hard exit\n");
            exit(1);
        }
        s_probe_base = d_buffer;
        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            fprintf(stderr, "{\"type\":\"vprobe-init\",\"free_after\":%zu,\"total\":%zu,\"alloc\":%zu,\"A\":%zu,\"B\":%zu,\"quarter\":%zu}\n",
                    free_b, total_b, total, A_bytes, B_bytes, quarter_bytes);
        }
        if (cudaMalloc((void **)&d_indexesA, INDEX_SIZE * 2 * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc((void **)&d_indexesB, INDEX_SIZE * 2 * sizeof(uint32_t)) != cudaSuccess) return false;
        // C29_SEED_BM mask sidecar: must be per context. A process-wide static was shared by both
        // pipelined contexts, so one context's seed clobbered the other's masks and the consumer applied a
        // neighbouring graph's mask to a share of records.
        // 67 MB sidecar: allocate only for the research arm, so the default path's low-VRAM
        // footprint is unchanged (a card at the chunked floor must not lose 67 MB x contexts to a gate
        // nobody has enabled).
        if (const char *bmv = getenv("C29_SEED_BM"); bmv && *bmv && atoi(bmv)) {
            if (cudaMalloc((void **)&d_seed_masks, (size_t)(((unsigned long long)1 << 29) / 64ull) * sizeof(unsigned long long)) != cudaSuccess) return false;
        }
        if (chunked) {
            // Chunked per-pass pipeline: the seed staging (Mid) counters get
            // their own 2048-entry array because d_indexesB[0..2048) doubles
            // as r2b's dst counters, which must ACCUMULATE across passes while
            // each pass's seedA counters start from zero.
            if (cudaMalloc((void **)&d_indexesMid, 2048 * sizeof(uint32_t)) != cudaSuccess) return false;
        }
        if (cudaHostAlloc(&h_edges_pinned, MAX_TRIMMED * 2 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        // Readback plumbing for the 2-context pipeline. Timing-free events + a
        // 4-byte pinned count buffer, owned by this context; the loop's edges
        // D2H reuses h_edges_pinned.
        if (with_contexts) {
            contexts_on = true;
            if (cudaEventCreateWithFlags(&ev_count_done, cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&ev_rb_done, cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaHostAlloc(&h_count_pinned, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        }
        // Coupled front-end: their SeedA+SeedB+R0+R1 replaces the
        // [seed + pass B + r2ab + join] region. ~5.6 GB extra VRAM when active.
        // Default is AUTO by compute capability: enabled where it measured
        // faster than the baseline, disabled where it did not. Explicit
        // C29_COUPLER=1/0 always wins.
        {
            const char *e = getenv("C29_COUPLER");
            bool explicit_set = e && *e;
            bool explicit_off = explicit_set &&
                (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "false") == 0);
            cudaDeviceProp prop;
            int cc = 0;
            if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
                cc = prop.major * 10 + prop.minor;
            bool on = explicit_set ? !explicit_off : cc >= 89;
            // The coupler front-end replaces [seed+r2ab+join] with
            // its own kernels (AoS layout), not converted; hard error whether
            // it was explicitly requested or auto-enabled by arch.
            if (on && soa_on()) {
                fprintf(stderr, "[soa] C29_SOA=1 set but the coupler front-end is %s on this arch; the coupler path is not converted in the P4b prototype; hard exit\n",
                        explicit_set ? "requested" : "auto-enabled");
                exit(1);
            }
            if (on) {
                g_coupler = coupler_create(device);
                if (!g_coupler) {
                    if (explicit_set) return false;   // user asked for it: hard fail
                    fprintf(stderr, "[coupler] auto-enabled but VRAM alloc failed; falling back to legacy front-end\n");
                } else {
                    fprintf(stderr, "[coupler] %s on sm_%d%d: TARI.Miner coupled front-end replaces [seed+passB+r2ab+join]; r1/r2/init/trim/tail unchanged (~5.6 GB extra VRAM)\n",
                            explicit_set ? "C29_COUPLER=1 active" : "auto-enabled (measured win on this arch)", prop.major, prop.minor);
                }
            } else if (!explicit_set) {
                fprintf(stderr, "[coupler] auto-disabled on sm_%d%d (measured below baseline; set C29_COUPLER=1 to force)\n", prop.major, prop.minor);
            }
        }
        return true;
    }

    void destroy() {
        if (d_buffer) cudaFree(d_buffer);
        if (d_indexesA) cudaFree(d_indexesA);
        if (d_indexesB) cudaFree(d_indexesB);
        if (d_seed_masks) cudaFree(d_seed_masks);
        if (d_bufferMid_sep) cudaFree(d_bufferMid_sep);
        if (d_indexesMid) cudaFree(d_indexesMid);
        if (d_degtable) cudaFree(d_degtable);   // [p95-legA] census snapshot table
        if (g_coupler) coupler_destroy(g_coupler);
        if (h_edges_pinned) cudaFreeHost(h_edges_pinned);
        if (h_count_pinned) cudaFreeHost(h_count_pinned);   // Phase 1 contexts
        if (ev_count_done) cudaEventDestroy(ev_count_done);
        if (ev_rb_done) cudaEventDestroy(ev_rb_done);
        if (ev_launch) cudaEventDestroy(ev_launch);
        if (ev_done) cudaEventDestroy(ev_done);
        for (int i = 0; i < 7; i++) if (ev_stage[i]) cudaEventDestroy(ev_stage[i]);
        if (ev_twin_seed) cudaEventDestroy(ev_twin_seed);   // C29_SEED_TWIN (P3)
        if (stream) cudaStreamDestroy(stream);
    }

    static void check(cudaError_t rc, const char *what) {
        if (rc != cudaSuccess) {
            fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(rc));
            exit(1);
        }
    }

    // Phase timing (benchmark diagnostics): accumulated over solve() calls.
    double t_trim_ms = 0;      // host-side: stream sync wait in finish_trim
    double t_copy_ms = 0;      // D2H count + edges copy
    double t_gpu_trim_ms = 0;  // GPU-side trim duration (cuda events)
    int32_t n_solved = 0;
    uint64_t sum_nedges = 0, max_nedges = 0;
    uint64_t pending_nonce = 0;   // nonce of the in-flight trim (launch->finish)
    cudaEvent_t ev_launch = nullptr, ev_done = nullptr;   // GPU-side trim timing

    // Per-stage GPU timing (C29_STAGE_TIMING=1): events recorded on the stream
    // between stage groups; consecutive deltas are exclusive per-stage times.
    // Unlike TARI.Miner's TRIM_STAGE_TIMING this adds NO synchronization, so it
    // does not serialize or inflate anything, safe to run at production depth.
    // C29_DEBUG_SYNC=1 (sync-hygiene mode) implies stage timing: the per-graph
    // gtiming lines are its host-side audit trail.
    bool stage_timing = env_set("C29_STAGE_TIMING") || env_set("C29_DEBUG_SYNC");
    const char *dump_core_dir = getenv("C29_DUMP_CORE");   // WS-C scoping: core dump dir (off by default)
    cudaEvent_t ev_stage[7] = {};   // [0]=start; 1=seed 2=r2ab 3=join 4=init 5=trim 6=tail
    double st_sum[6] = {0}; int32_t st_n = 0;
    int ntrims_last = 0;            // last launch_trim depth (for [stage] lines)
    C29RoundsGraph rg;              // C29_ROUNDS_GRAPH state

    // ---- C29_SEED_TWIN: split-launch + twin state --------------------------
    // launch_trim = launch_seed_stage() + launch_rest(); these r_* members
    // carry the round knobs across the split (set by the seed half, consumed
    // by the rest half, the monolithic body kept them in locals).
    // Defaults never matter: every path sets them before launch_rest runs.
    unsigned r_wa_mask = 0;
    int r_zs = 0;
    bool r_selfzero = false;
    bool r_graph_ran = false;
    uint64_t r_sprev = 0;
    int r_roundsv2 = 0;
    bool r_seedv2 = true;
    int r_mp_k = 1;
    // Twin-pair role for stage-timing attribution (0 = solo launch, 1 = this
    // ctx's stream RAN the fused seed launch, 2 = partner graph whose seed
    // was fused); consumed+cleared by stage_accumulate (C29_SEED_TWIN note
    // there). Process-wide defaults: the twin gate is env-driven and OFF by
    // default, every code path with it unset is byte-identical to the solo path.
    int twin_role = 0;
    cudaEvent_t ev_twin_seed = nullptr;  // stage timing: end of the fused seedA
    static double s_twin_seedA_ms;       // role 1 -> role 2 credit handoff
    static bool seed_twin_env() {
        static const bool on = [] {
            const char *e = getenv("C29_SEED_TWIN");
            return e && strcmp(e, "1") == 0;
        }();
        return on;
    }
    // Solo seedv2 grid depth (the twin launcher launches 2x this; must
    // match the static in seed_stage_banners exactly).
    static int seedv2_grid_val() {
        static const int g = [] {
            const char *e = getenv("C29_SEEDV2_GRID");
            if (!e || !*e) return 2048;
            long g = strtol(e, nullptr, 10);
            if (g < 2048 || g > 32768 || (g & (g - 1))) return 2048;
            return (int)g;
        }();
        return g;
    }

    // Gate-timing capture. Measurement only: finish_trim fills these per graph
    // when stage_timing is on; the solve() loop turns them into the per-graph
    // gtiming JSON line and the end-of-run [gate-timing]/[gate-sync] summary
    // (means over the timed window with the first 5 graphs excluded). No
    // gating/synchronization is added.
    double st_gpu_ms = 0;             // this graph's six-stage GPU event sum
    double last_gpu_ms = 0;           // this graph's GPU time (events; always set)
    double st_sync_stream_ms = 0;     // cudaStreamSynchronize(stream) blocked ms
    double st_sync_mcpy_count_ms = 0; // sync D2H count copy, blocked ms
    double st_sync_mcpy_edges_ms = 0; // sync D2H edges copy, blocked ms

    // Survival telemetry (cleanroom multi-pass/survival planner). C29_SURV_LOG=1
    // emits one JSON line per graph in finish_trim: per-stage edges_in/out,
    // overflow-dropped edges (bucket counts above the stage's output cap), and
    // the max bucket fill. Per-stage survival fractions replace hardcoded cap
    // tables. Diagnostic only; each read is a synchronizing cudaMemcpy so the
    // pipeline stalls while on (same tradeoff as C29_DBG_IDX). Default off =
    // byte-identical path.
    struct StageSurv { uint64_t in = 0, out = 0, over = 0; uint32_t maxbkt = 0; int nbkts = 0; };
    StageSurv surv[6];   // 0=seed 1=r2ab 2=join 3=init 4=trim 5=tail
    // C29_SURV_LOG gate (cached; mining runs launch_trim per graph).
    static bool surv_on() {
        static const bool on = env_set("C29_SURV_LOG");
        return on;
    }
    // Read the LIVE destination counter array at one stage boundary. Only one
    // array holds the live dst counts at any boundary (B after r2ab/r3/trim,
    // A after seed/join), the other holds consumed source counts, so reading
    // both would double-count. launch_trim queues the whole graph async on one
    // non-blocking stream, so the read must be an ASYNC copy on that stream +
    // a partial sync: it waits for exactly the kernels queued before the copy
    // point (this boundary), not the whole graph, a plain cudaMemcpy would
    // hit the default stream and race/read post-tail state.
    static void surv_read(cudaStream_t s, const uint32_t *d, int n, uint32_t cap, StageSurv &st) {
        // This file-local static is HOST-side scratch shared by all Ctx instances.
        // Safe under C29_CONTEXTS=2 only because finish_trim/readback run
        // sequentially on the single host driver thread, each read's stream sync
        // completes before the next call. Never share it across threads.
        static uint32_t h[8192];
        cudaMemcpyAsync(h, d, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        uint64_t sum = 0, over = 0; uint32_t mx = 0;
        for (int i = 0; i < n; i++) {
            sum += h[i];
            if (h[i] > mx) mx = h[i];
            if (cap && h[i] > cap) over += (uint64_t)h[i] - cap;
        }
        st.out = sum; st.maxbkt = mx; st.over = over;
        st.nbkts = n;
    }
    // One stage boundary: `in` = previous boundary's out (threaded via the
    // r_sprev member across the launch_seed_stage/launch_rest split), `d` =
    // live dst counter array, `n` = its
    // live bucket width, `cap` = per-bucket output cap (0 = no cap check).
    // Diagnostic: pipeline stalls at each boundary while C29_SURV_LOG is on.
    // Returns the stage's out (the next boundary's in); 0 when telemetry is off.
    uint64_t surv_stage(int id, uint64_t in, cudaStream_t s, const uint32_t *d, int n, uint32_t cap) {
        if (!surv_on()) return 0;
        surv[id].in = in;
        surv_read(s, d, n, cap, surv[id]);
        return surv[id].out;
    }

    // One full trim for a given nonce, SPLIT for pipeline overlap:
    //   launch_trim()  : key derivation + all kernel launches (async on stream)
    //   finish_trim()  : sync the stream, D2H-copy count+edges, parse to host
    // The main loop interleaves launch(r) / walk(r-1) / finish(r).

    // Env-var helper: set means non-null AND non-empty (C29_WA= counts as unset).
    // ---- Shared mode gates -------------------------------------------------
    // Single source of truth for the seed/multipass mode gates: Ctx::init
    // picks the buffer LAYOUT from these and launch_trim dispatches launches
    // from these, so the allocator can never disagree with the launcher about
    // which path will run. All default to the shipped behavior.
    static int mp_k() {
        const char *e = getenv("C29_MULTIPASS");
        if (!e || !*e) return 1;
        int v = atoi(e);
        return (v >= 1 && v <= 4) ? v : 1;
    }
    static int roundsv2_on() {
        const char *e = getenv("C29_ROUNDSV2");
        if (!e || !*e) return 0;
        if (strcmp(e, "1") == 0) return 1;
        if (strcmp(e, "2") == 0) return 2;
        return 0;
    }
    // True when the coupler front-end will run (explicit=1, or auto cc>=8.9).
    static bool coupler_wanted(int device) {
        const char *e = getenv("C29_COUPLER");
        bool explicit_set = e && *e;
        bool explicit_off = explicit_set &&
            (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "false") == 0);
        if (explicit_set) return !explicit_off;
        cudaDeviceProp prop;
        int cc = 0;
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
            cc = prop.major * 10 + prop.minor;
        return cc >= 89;
    }

    static bool env_set(const char *name) {
        const char *v = getenv(name);
        return v != nullptr && *v != '\0';
    }

    // Clean-room GGM trim-rounds back-end. The p81 clean-room rounds are the
    // shipped path. Route: round-family launches (r2a/r2b via the W4 variant,
    // r1/r2/r3/trim via WA or the atomic baseline per the same site mask,
    // join, tail) go to the p81_ kernels in solver/p81/, re-derived from the
    // rounds mechanism notes only.

    // Clean-room GGM seed-pair: the p81 seed pair is the DEFAULT seed path.
    // Route: every seedv2 launch site (static k=1, multipass windows, chunked
    // per-pass) goes to the p81_ kernels re-derived from the seed mechanism
    // notes only. Chunked/degrade eligibility is evaluated from the raw env
    // gates (roundsv2 + coupler only).

    // V4, all-sites WA with W4 wide loads on r2a/r2b, is the default when
    // neither C29_WA nor C29_WA4 is set. Setting either knob opts into
    // explicit mode, where C29_WA selects sites by substring ("r2a" also
    // flips the r2 bit, use exact token lists); C29_WA4=1 enables W4 on
    // r2a/r2b. C29_WA=off restores the pure atomic baseline for A/B.
    static unsigned wa_mask_init() {
        // Computed + printed ONCE: launch_trim calls this per graph, and mining
        // runs solve continuously, a per-call fprintf would spam stderr.
        static unsigned cached = 0;
        static bool done = false;
        if (done) return cached;
        if (!env_set("C29_WA") && !env_set("C29_WA4")) {
            fprintf(stderr, "[wa] enabled sites mask=0x3f (default V4: all-sites WA + W4)\n");
            cached = 0x3f;
            done = true;
            return cached;
        }
        const char *e = getenv("C29_WA");
        if (!e || !*e) {
            fprintf(stderr, "[wa] enabled sites mask=0x0 (explicit mode: C29_WA unset)\n");
            done = true;
            return 0;
        }
        unsigned m = 0;
        auto has = [&](const char *t) { return strstr(e, t) != nullptr; };
        if (has("r2a")) m |= 1u << 0;
        if (has("r2b")) m |= 1u << 1;
        if (has("r1"))  m |= 1u << 2;
        if (has("r2"))  m |= 1u << 3;
        if (has("r3"))  m |= 1u << 4;
        if (has("trim"))m |= 1u << 5;
        fprintf(stderr, "[wa] enabled sites mask=0x%x from C29_WA=%s\n", m, e);
        cached = m;
        done = true;
        return m;
    }
    // C29_DBG_IDX=1: dump index-array sums after each stage (debugging).
    // Syncs the stream, timing is meaningless with it on.
    static void dbg_idx(const char *tag, const uint32_t *idxA, const uint32_t *idxB, cudaStream_t s) {
        const char *e = getenv("C29_DBG_IDX");
        if (!e || !*e) return;
        static uint32_t h_a[4096], h_b[8192];
        cudaStreamSynchronize(s);
        cudaMemcpy(h_a, idxA, 4096 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b, idxB, 8192 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint64_t sa = 0, sb = 0;
        for (int i = 0; i < 4096; i++) sa += h_a[i];
        for (int i = 0; i < 8192; i++) sb += h_b[i];
        // max bucket + count of oversized buckets, to spot pathological concentration
        int ma = 0, mb = 0; uint32_t na = 0, nb = 0; long oa = 0, ob = 0;
        for (int i = 1; i < 4096; i++) if (h_a[i] > h_a[ma]) ma = i;
        na = h_a[ma];
        for (int i = 0; i < 4096; i++) if (h_a[i] > 100000) oa++;
        for (int i = 1; i < 8192; i++) if (h_b[i] > h_b[mb]) mb = i;
        nb = h_b[mb];
        for (int i = 0; i < 8192; i++) if (h_b[i] > 100000) ob++;
        fprintf(stderr, "[dbgidx] %s: A_sum=%llu B_sum=%llu A_max=bkt%d:%u(>100K:%ld) B_max=bkt%d:%u(>100K:%ld)\n",
                tag, (unsigned long long)sa, (unsigned long long)sb, ma, na, oa, mb, nb, ob);
    }

    // C29_DUMP_IT=<dir>: one-time dump of one ROUND-class INPUT
    // image (compact: header {u32 magic=0x49544332, u32 nbk=4096, u32 capIn,
    // u64 total} + counts[4096] + records) so a replay can diff round inputs.
    // Syncs the stream, diagnostic only, off by default (no production path).
    static void it_dump_class(int cls, const void *src, const uint32_t *cnt,
                              int capIn, cudaStream_t s) {
        static const char *dir = getenv("C29_DUMP_IT");
        if (!dir || !*dir) return;
        // C29_DUMP_CLASSES="0,103,104": optional whitelist, when
        // set, only the listed classes dump (full runs write every class).
        static const char *only = getenv("C29_DUMP_CLASSES");
        if (only && *only) {
            char spec[128] = {};
            strncpy(spec, only, sizeof spec - 1);
            bool found = false;
            for (char *tok = strtok(spec, ","); tok; tok = strtok(nullptr, ","))
                if (atoi(tok) == cls) { found = true; break; }
            if (!found) return;
        }
        static bool once[512] = {};
        if (cls < 0 || cls >= 512 || once[cls]) return;
        once[cls] = true;
        uint32_t hc[4096];
        cudaStreamSynchronize(s);
        if (cudaMemcpy(hc, cnt, 4096 * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            fprintf(stderr, "[itdump] cls%03d cnt D2H failed\n", cls); return;
        }
        unsigned long long off[4097]; off[0] = 0;
        unsigned long long tot = 0;
        for (int i = 0; i < 4096; i++) { off[i + 1] = off[i] + hc[i]; tot += hc[i]; }
        // no device staging (cls000 needs 1.27 GB and the solver holds VRAM):
        // D2H per bucket straight from the source rows.
        void *h = malloc((size_t)(tot ? tot : 1) * 8);
        if (!h) { fprintf(stderr, "[itdump] cls%03d host malloc failed\n", cls); return; }
        const uint2 *simg = (const uint2 *)src;
        for (int b = 0; b < 4096; b++) {
            if (hc[b]
                && cudaMemcpy((char *)h + (size_t)off[b] * 8,
                              simg + (unsigned long long)b * (unsigned long long)capIn,
                              (size_t)hc[b] * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                fprintf(stderr, "[itdump] cls%03d bkt %d D2H failed\n", cls, b);
                free(h); return;
            }
        }
            char path[512];
            snprintf(path, sizeof path, "%s/cls%03d.bin", dir, cls);
            FILE *f = fopen(path, "wb");
            if (f) {
                uint32_t hdr[3] = { 0x49544332u, 4096u, (uint32_t)capIn };
                fwrite(hdr, 4, 3, f);
                fwrite(&tot, 8, 1, f);
                fwrite(hc, 4, 4096, f);
                fwrite(h, 8, (size_t)tot, f);
                fclose(f);
                fprintf(stderr, "[itdump] %s capIn=%d total=%llu\n",
                        path, capIn, (unsigned long long)tot);
            } else fprintf(stderr, "[itdump] fopen %s failed\n", path);
        free(h);
    }

    static void FR(const char *site, unsigned wa_mask, int grid,
                   const uint2 *src, uint2 *dst, const int *sidx, int *didx,
                   int bktIn, int bktOut, cudaStream_t s, int zeroSrc,
                   int bktBegin = 0, int bktEnd = 2147483647,
                   uint32_t *degtable = nullptr, int degmode = 0) {
        // Optional bucket-window launch. (0, INT_MAX)
        // = full range, the default behavior. Windowed launches
        // gate blocks outside [bktBegin,bktEnd) with an early return.
        // The baseline >=2 filter is the only trim filter path.
        // VRAM probe: log src+dst region
        // offsets (relative to d_buffer) + bucket window. Default OFF.
        probe(site, src, bktBegin, bktEnd);
        probe(site, dst, bktBegin, bktEnd);
        unsigned bit = 0;
        if (!strcmp(site, "r2a")) bit = 1u << 0;
        else if (!strcmp(site, "r2b")) bit = 1u << 1;
        else if (!strcmp(site, "r1")) bit = 1u << 2;
        else if (!strcmp(site, "r2")) bit = 1u << 3;
        else if (!strcmp(site, "r3")) bit = 1u << 4;
        else bit = 1u << 5; // trim
        // Every round form routes to the clean-room p81_ round family
        // (default on; the only round path).
        static bool printed_trimorig = false;
        if (!printed_trimorig) {
            printed_trimorig = true;
            fprintf(stderr, "[trimorig] p81 clean-room round family (solver/p81/)\n");
        }
        // W4 follows the V4 default (on when C29_WA is unset) or explicit C29_WA4.
        static const bool wa4 = !env_set("C29_WA") || env_set("C29_WA4");
        if (wa4 && (bit & ((1u << 0) | (1u << 1)))) {   // r2a/r2b: the wide sparse-read rounds
            // R0 oracle probe: C29_R0_ORACLE=1 replays pass-2 reads
            // from registers, garbage output, perf ceiling probe only.
            static const int r0oracle = [] { const char *e = getenv("C29_R0_ORACLE"); return e && strcmp(e, "1") == 0; }();
            // Price the scatter on the SHIPPING r2ab. Same census, reads,
            // atomic claims and store count/size; only the store address becomes
            // linear warp-contiguous. Garbage graph, timing only, never a parity arm.
            static const bool w4_probe = [] { const char *e = getenv("C29_W4_ALIGNPROBE"); return e && atoi(e); }();
            static const bool w4_atomfree = [] { const char *e = getenv("C29_W4_ATOMFREE"); return e && atoi(e); }();
            // The orthogonal pair. ATOMFREE keeps the scatter and drops the
            // atomic's return (sectors only); DEPPROBE keeps the return and
            // linearises the address (dependency only). Same census/reads/claims.
            static const bool w4_depprobe = [] { const char *e = getenv("C29_W4_DEPPROBE"); return e && atoi(e); }();
            // Tile-packed store through a REAL cursor. GARBAGE graph.
            static const bool w4_tilepack = [] { const char *e = getenv("C29_W4_TILEPACK"); return e && atoi(e); }();
            // TILE-SCOPED census, storage and consumer UNCHANGED.
            // not a garbage probe: a candidate production path. Value = pairs per tile.
            static const int w4_tilescope = [] { const char *e = getenv("C29_W4_TILESCOPE"); return e ? atoi(e) : 0; }();
            // Key width for the tile-local census. KEY WIDTH AND SCOPE ARE COUPLED: production's 17-bit
            // key inside a 1536-edge tile (lambda=0.0117) decays the graph to ZERO edges. 0 = production key.
            static const int w4_tilekeyshift = [] { const char *e = getenv("C29_W4_TILEKEYSHIFT"); return e ? atoi(e) : 0; }();
            if (w4_tilescope > 0) {
                static bool w4ts_warned = false;
                if (!w4ts_warned) {
                    fprintf(stderr, "[p123tile] C29_W4_TILESCOPE=%d pairs/tile (%d edges) keyshift=%s -- tile-scoped census, storage+consumer UNCHANGED (candidate production path)\n",
                            w4_tilescope, 2 * w4_tilescope, w4_tilekeyshift > 0 ? "tile-local" : "PRODUCTION");
                    w4ts_warned = true;
                }
                p81_RoundW4_tilescope<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd, w4_tilescope, w4_tilekeyshift);
            } else if (w4_probe) {
                static bool w4_warned = false;
                if (!w4_warned) {
                    fprintf(stderr, "[p119probe] C29_W4_ALIGNPROBE=1; linear destination, GARBAGE graph, timing only\n");
                    w4_warned = true;
                }
                p81_RoundW4_alignprobe<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
            } else if (w4_atomfree) {
                static bool w4af_warned = false;
                if (!w4af_warned) {
                    fprintf(stderr, "[p119probe] C29_W4_ATOMFREE=1; per-thread slot, GARBAGE graph, timing only\n");
                    w4af_warned = true;
                }
                p81_RoundW4_atomfreeprobe<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
            } else if (w4_depprobe) {
                static bool w4dp_warned = false;
                if (!w4dp_warned) {
                    fprintf(stderr, "[p158probe] C29_W4_DEPPROBE=1; real claim kept, linear destination, GARBAGE graph, timing only\n");
                    w4dp_warned = true;
                }
                p81_RoundW4_depprobe<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
            } else if (w4_tilepack) {
                static bool w4tp_warned = false;
                if (!w4tp_warned) {
                    fprintf(stderr, "[p6probe] C29_W4_TILEPACK=1 -- tile-packed store via a real cursor, GARBAGE graph, timing only\n");
                    w4tp_warned = true;
                }
                p81_RoundW4_tilepack<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
            } else
            p81_RoundW4<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd, r0oracle, degtable, degmode);
        }
        else if (wa_mask & bit) {
            // C29_ROUNDS_V2 prototype (default OFF): routes the WA sites to the
            // coalesced pair-unroll form (p81_RoundWAv2, the v2 form transcribed
            // onto the uint2 record layout).
            // Load-path change only: same warp_bucket_slot ATOMG structure,
            // same B=15 schedule. Chunked-allocation eligibility is not
            // touched (unlike C29_ROUNDSV2), the prototype reuses the same
            // buffers, so the A/B differs only in the kernel.
            static const bool rounds_v2 = env_set("C29_ROUNDS_V2");
            static bool printed_v2 = false;   // one-shot activation proof
            if (rounds_v2 && !printed_v2) {
                printed_v2 = true;
                fprintf(stderr, "[rounds_v2] C29_ROUNDS_V2 set; WA sites routed to p81_RoundWAv2 (coalesced pair unroll, 1024-thread CTAs)\n");
            }
            if (rounds_v2)
                p81_RoundWAv2<<<grid, P81_V2_TPB, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
            else
                p81_RoundWA<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
        }
        else {
            p81_Round<<<grid, 512, 0, s>>>(src, dst, sidx, didx, bktIn, bktOut, zeroSrc, bktBegin, bktEnd);
        }
    }

    // ---- SoA(x,y) split-record rounds (C29_SOA=1, default OFF) ------------
    // Rationale: the WA rounds read 16 B/edge
    // from DRAM (pass-1 census reads 8 B but uses only the 4-B x half; pass-2
    // re-reads 8 B, exactly 2.00x logical), and the early rounds run at
    // near DRAM peak. C29_SOA=1 splits each rounds image region into two
    // parallel u32 arrays (x at the region base, y at +B_bytes/2, same total
    // bytes, same bktOutSize caps, same d_indexesA/B machinery), so pass-1
    // reads the dense x-array at 4 B/edge (uint4 = 4 records). Seed output
    // stays AoS; the tail re-emits AoS for the finder contract. Incompatible
    // configurations hard-error at startup (check_soa_gates in main), this
    // prototype converts only the default sm_86 single-context static-layout
    // arm (chunked multipass / C29_ROUNDSV2 / C29_ROUNDS_V2 / p83 / p84 /
    // seed-twin / coupler / non-default C29_WA* selection are all refused).
    static bool soa_on() {
        static const bool on = env_set("C29_SOA");
        static bool printed = false;
        if (on && !printed) {
            printed = true;
            fprintf(stderr, "[soa] C29_SOA=1 active: rounds record layout split SoA(x,y); "
                            "r2ab W4 boundary converters (AoS in, SoA out), SoA join/WA rounds, "
                            "SoA digests at the S2-S5 parity boundaries; seed + tail contract untouched (p85 P4b prototype)\n");
        }
        return on;
    }
    // R0 oracle probe value, hoisted for the SoA W4 sites (FR keeps
    // its own copy, byte-identical AoS path).
    static int r0_oracle_val() {
        static const int v = [] { const char *e = getenv("C29_R0_ORACLE"); return e && strcmp(e, "1") == 0; }();
        return v;
    }

    // ---- 6-B split-array carried-key rounds --------------------
    // C29_ROUNDS_P83 (default OFF) re-routes r1/r2/r3/trim to the 6-B
    // split-array carried-key rounds (solver/p83/p83_rounds.cu): the EXACT-
    // granularity reparameterization that is survivor-set identical to the
    // B=15 arm (aliased granularities are dead and not implemented). Set 0 mirrors
    // the A image (aDown/d_buffer), set 1 the B image (d_bufferB); the counts
    // arrays (d_indexesA/B) stay shared, so every count-based instrument
    // ([surv], dbg_idx, parity counts) reads identically across arms.
    // C29_ROUNDS_P83=wa A/B-selects the production warp-aggregated claim
    // (P83_MODE_WA) instead of the hist/reservation scatter (P83_MODE_HIST,
    // default). p83_parity_dump emits the same p81parity JSON records at the
    // S4a/S4b/S4c/S5r boundaries, so the canonical parity diff vs the
    // default arm is byte-identical on parity (the canonical parity diff).
    static bool p83_on() {
        static const bool on = env_set("C29_ROUNDS_P83");
        static bool printed = false;
        if (on && !printed) {
            printed = true;
            const char *v = getenv("C29_ROUNDS_P83");
            fprintf(stderr, "C29_ROUNDS_P83 set; r1/r2/r3/trim routed to the 6-B "
                            "split-array carried-key rounds (exact granularity, scatter "
                            "mode=%s; solver/p83/p83_rounds.cu)\n",
                    (v && strcmp(v, "wa") == 0) ? "wa" : "hist");
        }
        return on;
    }
    static int p83_mode() {
        static const int m = [] {
            const char *e = getenv("C29_ROUNDS_P83");
            return (e && strcmp(e, "wa") == 0) ? P83_MODE_WA : P83_MODE_HIST;
        }();
        return m;
    }
    void p83_alloc() {
        if (p83_w[0]) return;
        const size_t rows = (size_t)P83_NBKTS * (size_t)(DUCK_EDGES_B / 2);
        check(cudaMalloc(&p83_w[0], rows * 4), "p83 alloc w0");
        check(cudaMalloc(&p83_h[0], rows * 2), "p83 alloc h0");
        check(cudaMalloc(&p83_w[1], rows * 4), "p83 alloc w1");
        check(cudaMalloc(&p83_h[1], rows * 2), "p83 alloc h1");
        fprintf(stderr, "split-buffer pair allocated: 2 x (4096 x %d u32 words + "
                        "4096 x %d u16 halves) = %.2f GiB total\n",
                (int)(DUCK_EDGES_B / 2), (int)(DUCK_EDGES_B / 2),
                2.0 * (double)rows * 6.0 / (1024.0 * 1024.0 * 1024.0));
    }
    // 8-B image -> 6-B set 0 (1:1 slot map, counts untouched). Run by the
    // active head (coupler_rounds_head or the inline default head) BEFORE
    // r1; rounds_tail's p83 branch asserts p83_adapted.
    void p83_enter(cudaStream_t s, const uint2 *src8, const uint32_t *counts, int cap) {
        p83_alloc();
        p83_Adapt6B<<<P83_NBKTS, P83_TPB, 0, s>>>(src8, p83_w[0], p83_h[0],
            (const int *)counts, cap);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "Adapt6B launch failed: %s; exit\n", cudaGetErrorString(e));
            exit(1);
        }
        p83_adapted = true;
    }
    // 6-B set -> 8-B image (full endpoints) before the common p81_Tail.
    void p83_recon(cudaStream_t s, int set, uint2 *dst8, const uint32_t *counts, int cap) {
        p83_Recon8B<<<P83_NBKTS, P83_TPB, 0, s>>>(p83_w[set], p83_h[set], dst8,
            (const int *)counts, cap);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "Recon8B launch failed: %s; exit\n", cudaGetErrorString(e));
            exit(1);
        }
    }
    // 6-B round launch (grid 4096 x P83_TPB, matching FR's geometry). Every
    // launch is cudaGetLastError-checked: a silent launch rejection reads
    // as "ran, found nothing".
    void FR6(const char *site, int sset, int dset, const uint32_t *sidx, uint32_t *didx,
             int bktIn, int bktOut, cudaStream_t s, int zeroSrc) {
        p83_Round6B<<<P83_NBKTS, P83_TPB, 0, s>>>(p83_w[sset], p83_h[sset],
            p83_w[dset], p83_h[dset], (const int *)sidx, (int *)didx,
            bktIn, bktOut, zeroSrc, p83_mode());
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "%s (6-B) launch failed: %s; exit\n", site, cudaGetErrorString(e));
            exit(1);
        }
    }

    // ---- zarr/yarr 8->6 B split-payload rounds ----------------
    // C29_ROUNDS_6B (default OFF) re-routes r1/r2/r3/
    // trim + the tail to the 6-B split-array form: a PLAIN BYTE CUT of the
    // production p81_RoundWA semantics (records stay explicit; same census
    // key, same filter, same reversal, same clamps, same zeroSrc, only the
    // per-slot encoding shrinks, 8 -> 6 B). The join and everything upstream
    // (seed, R0, r2a/r2b, Round_J/RoundToA) stay 8-B: r1 is the boundary
    // converter (8-B in, 6-B out). Both 6-B sets are carved IN PLACE from the
    // existing image regions (set 0 = aDown, set 1 = d_bufferB; 6 B/slot <=
    // the 8 B/slot regions; VRAM delta 0), so there is no
    // lazy alloc, no adapt pass, and no recon pass (the tail reconstructs).
    // Counts arrays stay shared, so [surv]/dbg_idx/parity counts read
    // identically across arms; p84_parity_dump emits the same p81parity JSON
    // records at S4a/S4b/S4c/S5r. Gate matrix (launch_trim) hard-errors on
    // every incompatible geometry, incl. C29_ROUNDS_P83 (same sites).
    bool p84_on() {
        static const bool on = env_set("C29_ROUNDS_6B");
        static bool printed = false;
        if (on && !printed) {
            printed = true;
            p84_check_regions();   // in-place sets must fit (still checked)
            fprintf(stderr, "C29_ROUNDS_6B set; r1/r2/r3/trim/tail routed to the "
                            "zarr/yarr 6-B split-payload rounds (plain byte cut; in-place "
                            "sets; solver/p84/p84_zarr.cu)\n");
        }
        return on;
    }
    // In-place set pointers: fixed row stride P84_ROWSTRIDE.
    uint32_t *p84_w(int set) { return (uint32_t *)(set == 0 ? aDown : d_bufferB); }
    uint16_t *p84_h(int set) {
        return (uint16_t *)((set == 0 ? aDown : d_bufferB) + P84_ROWS * 4);
    }
    void p84_check_regions() {
        // Each set needs ROWS*6 bytes inside
        // its region (A region 4.03 GiB, B region 1.28 GiB, both hold with
        // wide margin on the static layout). Checked at activation, not
        // assumed, because chunked remaps aDown (chunked is hard-gated).
        const size_t need = P84_ROWS * 6;
        if (A_bytes < need || B_bytes < need) {
            fprintf(stderr, "region too small for in-place 6-B sets (need %zu, A=%zu, B=%zu); exit\n",
                    need, A_bytes, B_bytes);
            exit(1);
        }
    }
    // 6-B round launches (grid 4096 x P84_TPB, matching FR's geometry). Every
    // launch is cudaGetLastError-checked: a silent launch rejection reads as
    // "ran, found nothing".
    void p84_r1_8to6(const char *site, const uint2 *src8, int sset_unused,
                     const uint32_t *sidx, uint32_t *didx,
                     int bktIn, int bktOut, cudaStream_t s, int zeroSrc) {
        (void)sset_unused;
        p84_RoundWA8to6<<<P84_NBKTS, P84_TPB, 0, s>>>(src8, p84_w(1), p84_h(1),
            (const int *)sidx, (int *)didx, bktIn, bktOut, zeroSrc);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "%s (8->6) launch failed: %s; exit\n", site, cudaGetErrorString(e));
            exit(1);
        }
    }
    void p84_FR6(const char *site, int sset, int dset, const uint32_t *sidx, uint32_t *didx,
                 int bktIn, int bktOut, cudaStream_t s, int zeroSrc) {
        p84_RoundWA6B<<<P84_NBKTS, P84_TPB, 0, s>>>(p84_w(sset), p84_h(sset),
            p84_w(dset), p84_h(dset), (const int *)sidx, (int *)didx,
            bktIn, bktOut, zeroSrc);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "%s (6-B) launch failed: %s; exit\n", site, cudaGetErrorString(e));
            exit(1);
        }
    }

    // ---- Rounds-sequence helpers (C29_ROUNDS_GRAPH) -------------------------
    // The coupler arm's post-seed rounds body and the common r3/trim/tail
    // block, factored verbatim out of launch_trim (byte-identical refactor)
    // with only the stream parameterized: the same function bodies serve the
    // inline path and the CUDA-graph capture (the `p4_rounds_sequence`
    // pattern), so a replay and an inline launch are the same op sequence on
    // the same buffers by construction. Every original hard-error gate
    // (check() exits) and gated instrument (no-op when its env is unset)
    // survives verbatim.

    // Coupler arm head: R0 -> fused RoundToA join -> r1 -> r2 (post phase_seed).
    void coupler_rounds_head(cudaStream_t s, uint64_t nonce, unsigned wa_mask,
                             int zs, bool selfzero, uint64_t &sprev) {
        if (coupler_phase_r0(g_coupler, s)) { fprintf(stderr, "C29_COUPLER: phase_r0 failed\n"); exit(1); }
        if (stage_timing) check(cudaEventRecord(ev_stage[2], s), "ev r2ab");
        // C29_LATEADAPT / C29_NK1_ROUNDS (the TARI native R1+shrinks
        // join via vendored Round kernels) are not in this tree: setting either
        // is a hard error; the fused RoundToA join runs.
        {
            const char *la = getenv("C29_LATEADAPT"), *nk = getenv("C29_NK1_ROUNDS");
            if ((la && *la && strcmp(la, "0") != 0) || (nk && *nk && strcmp(nk, "0") != 0)) {
                fprintf(stderr, "C29_LATEADAPT/C29_NK1_ROUNDS: the vendored native-round "
                                "join arm was removed; the fused RoundToA "
                                "join is the only path.\n");
                exit(1);
            }
        }
        check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A coupler-join");
        if (coupler_phase_r1_adapter(g_coupler, d_buffer, (unsigned *)d_indexesA, DUCK_EDGES_B / 2, s)) { fprintf(stderr, "C29_COUPLER: phase_r1 failed\n"); exit(1); }
        if (stage_timing) check(cudaEventRecord(ev_stage[3], s), "ev join");
        dbg_idx("post-join", d_indexesA, d_indexesB, s);
        // [surv] coupler chain starts here: the front-end consumed the
        // 2^29 seed edges, so seed/r2ab slots stay empty (zeroed).
        if (surv_on()) { surv[0] = StageSurv{}; surv[1] = StageSurv{}; }
        sprev = surv_stage(2, sprev, s, d_indexesA, 4096, (uint32_t)(DUCK_EDGES_B / 2));
        // S1': coupler join out, A-space @ cap
        // DUCK_EDGES_B/2, counts indexesA[0..4096).
        p81_parity_dump(s, (unsigned long long)nonce, "S1p", (unsigned)(DUCK_EDGES_B / 2), (const void *)d_buffer, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0);

        {
            // Baseline r1/r2 follow, same contract as post-join. The adapter
            // doesn't touch d_indexesB (unlike the join's self-zero), so the
            // pre-r1 memset is unconditional here even under C29_SELFZERO.
            check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset B r1");
            if (p83_on()) {
                // adapt the coupler join's 8-B A image to the
                // 6-B split arrays (counts untouched), then the carried-key
                // r1/r2. Parity records identical to the 8-B arm (S4a/S4b).
                p83_enter(s, (const uint2 *)d_buffer, (const uint32_t *)d_indexesA, DUCK_EDGES_B / 2);
                FR6("r1", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
                p83_parity_dump(s, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2),
                                p83_w[1], p83_h[1], d_indexesB, 4096);
                if (!selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                    check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A r1");
                FR6("r2", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
                p83_parity_dump(s, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2),
                                p83_w[0], p83_h[0], d_indexesA, 4096);
            } else if (p84_on()) {
                // r1 is the 8->6 boundary converter (the join's
                // 8-B A image -> set 1), r2 the first 6-B round (set 1 -> set
                // 0). Join, bufferB and every count stay untouched, so the
                // S1p/S4a/S4b records and [surv] read identically across arms.
                p84_r1_8to6("r1", (const uint2 *)d_buffer, 0, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
                p84_parity_dump(s, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2),
                                p84_w(1), p84_h(1), d_indexesB, 4096);
                if (!selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                    check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A r1");
                p84_FR6("r2", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
                p84_parity_dump(s, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2),
                                p84_w(0), p84_h(0), d_indexesA, 4096);
            } else {
            // C29_DUMP_IT: class-000 input (r1), coupler head.
            it_dump_class(0, (const void *)d_buffer, (const uint32_t *)d_indexesA,
                          DUCK_EDGES_B / 2, s);
            FR("r1", wa_mask, 4096, (const uint2 *)d_buffer, (uint2 *)d_bufferB, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
            // env-gated (C29_DBG_IDX) per-round volume probe, r2's
            // measured input = r1's output sum. No-op in production runs.
            dbg_idx("post-r1", d_indexesA, d_indexesB, s);
            // S4a (coupler): r1 out, B image @ cap
            // DUCK_EDGES_B/2, counts indexesB[0..4096).
            p81_parity_dump(s, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2), (const void *)d_bufferB, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, 0);
            if (!selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A r1");
            // C29_DUMP_IT: class-001 input (r2 = r1 out), coupler head.
            it_dump_class(1, (const void *)d_bufferB, (const uint32_t *)d_indexesB,
                          DUCK_EDGES_B / 2, s);
            FR("r2", wa_mask, 4096, (const uint2 *)d_bufferB, (uint2 *)d_buffer, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, s, zs);
            // env-gated per-round volume probe, r3's measured input.
            dbg_idx("post-r2", d_indexesA, d_indexesB, s);
            // S4b (coupler): r2 out, A image @ cap
            // DUCK_EDGES_B/2, counts indexesA[0..4096).
            p81_parity_dump(s, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2), (const void *)d_buffer, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0);
            }
        }
    }

    // Common tail (both arms): r3 -> trim x ntrims -> p81_Tail compact.
    void rounds_tail(cudaStream_t s, uint64_t nonce, int ntrims, unsigned wa_mask,
                     int zs, bool selfzero, uint64_t &sprev) {
        // SoA region split (C29_SOA=1), same halves as launch_rest.
        const size_t soaHalf = B_bytes / 2;
        uint32_t * const adX = (uint32_t *)aDown, * const adY = (uint32_t *)(aDown + soaHalf);
        uint32_t * const b0X = (uint32_t *)(d_bufferB - B_bytes), * const b0Y = (uint32_t *)(d_bufferB - soaHalf);
        uint32_t * const b1X = (uint32_t *)d_bufferB, * const b1Y = (uint32_t *)(d_bufferB + soaHalf);
        (void)adX; (void)adY; (void)b0X; (void)b0Y; (void)b1X; (void)b1Y;   // AoS arm: unused
        if (!selfzero)   // else r2 already zeroed d_indexesB[0..4096)
            check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset B r1b");
        if (p83_on()) {
            // the head (coupler_rounds_head or the inline
            // default head) adapted the post-r2 8-B A image into 6-B set 0
            // and ran 6-B r1/r2; r3 consumes set 0 at the /2 cap and emits
            // set 1 at the /4 cap (the B=15 schedule's r3 width halving).
            if (!p83_adapted) {
                fprintf(stderr, "rounds_tail: head did not adapt (p83_adapted == false); exit\n");
                exit(1);
            }
            FR6("r3", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 4, s, zs);
            p83_parity_dump(s, (unsigned long long)nonce, "S4c", (unsigned)(DUCK_EDGES_B / 4),
                            p83_w[1], p83_h[1], d_indexesB, 4096);
        } else if (p84_on()) {
            // 6-B r3 consumes set 0 (post-r2) at the /2 cap and
            // emits set 1 at the /4 cap, same fixed-stride rows, same counts.
            p84_FR6("r3", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 4, s, zs);
            p84_parity_dump(s, (unsigned long long)nonce, "S4c", (unsigned)(DUCK_EDGES_B / 4),
                            p84_w(1), p84_h(1), d_indexesB, 4096);
        } else {
        // C29_SOA=1: r3 runs the fully-SoA WA round (cap /2 -> /4).
        if (soa_on())
            p81_RoundWA_soa<<<4096, 512, 0, s>>>(adX, adY, b1X, b1Y, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 4, zs, 0, 2147483647);
        else { // braces: it_dump_class must not dangle the else (F1)
        // C29_DUMP_IT: class-002 input (r3 = r2 out, A image).
        it_dump_class(2, (const void *)aDown, (const uint32_t *)d_indexesA,
                      DUCK_EDGES_B / 2, s);
        FR("r3", wa_mask, 4096, (const uint2 *)aDown, (uint2 *)d_bufferB, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 4, s, zs);
        }
        // S4c: r3 out, B image @ cap DUCK_EDGES_B/4 (r3 halves
        // the bucket width), counts indexesB[0..4096).
        if (soa_on())
            p81_parity_dump_soa(s, (unsigned long long)nonce, "S4c", (unsigned)(DUCK_EDGES_B / 4), (const void *)b1X, (const void *)b1Y, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, nullptr, 0);
        else
        p81_parity_dump(s, (unsigned long long)nonce, "S4c", (unsigned)(DUCK_EDGES_B / 4), (const void *)d_bufferB, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, 0);
        }
        if (stage_timing) check(cudaEventRecord(ev_stage[4], s), "ev init");
        dbg_idx("post-init", d_indexesA, d_indexesB, s);
        // [surv] init boundary (r3): live dst = d_indexesB, per-bucket cap
        // DUCK_EDGES_B / 4 (r3 halves the bucket width).
        sprev = surv_stage(3, sprev, s, d_indexesB, 8192, (uint32_t)(DUCK_EDGES_B / 4));

        // Trim rounds: ping-pong B-half1 <-> A-space[0..). With selfzero each FR
        // zeroes the counts it consumed, so both per-iteration memsets elide.
        // This loop is the only trim path.
        for (int i = 0; i < ntrims; i++) {
            if (!selfzero)   // else r3 / previous FR#2 already zeroed d_indexesA[0..4096)
                check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A trim");
            if (p83_on()) {
                // 6-B ping-pong set 1 <-> set 0 at the /4 cap
                // (the B=15 trim schedule's alternating reversal, carried
                // keys; last round of the loop leaves set 1 live).
                FR6("trim", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
                { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i);
                  p83_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4),
                                  p83_w[0], p83_h[0], d_indexesA, 4096); }
            } else if (p84_on()) {
                // 6-B ping-pong set 1 <-> set 0 at the /4 cap
                // (the B=15 schedule's alternating reversal; last round of
                // the loop leaves set 1 live).
                p84_FR6("trim", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
                { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i);
                  p84_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4),
                                  p84_w(0), p84_h(0), d_indexesA, 4096); }
            } else {
            // C29_SOA=1: trim ping-pong runs fully SoA at the /4 cap.
            if (soa_on())
                p81_RoundWA_soa<<<4096, 512, 0, s>>>(b1X, b1Y, adX, adY, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, zs, 0, 2147483647);
            else { // braces: it_dump_class must not dangle the else (F1)
            // C29_DUMP_IT: class-(3+2i) input (trim odd leg, B image).
            it_dump_class(3 + 2 * i, (const void *)d_bufferB, (const uint32_t *)d_indexesB,
                          DUCK_EDGES_B / 4, s);
            FR("trim", wa_mask, 4096, (const uint2 *)d_bufferB, (uint2 *)aDown, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
            }
            { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i);
              // S5 odd round out, A image @ cap DUCK_EDGES_B/4
              // dump A + indexesA[0..4096).
              if (soa_on())
                p81_parity_dump_soa(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4), (const void *)adX, (const void *)adY, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, nullptr, 0);
              else
              p81_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4), (const void *)aDown, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0); }
            }
            { char tagbuf[32]; snprintf(tagbuf, sizeof(tagbuf), "trim-iter%d", i); dbg_idx(tagbuf, d_indexesA, d_indexesB, s); }
            if (!selfzero)   // else FR#1 above already zeroed d_indexesB[0..4096)
                check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset B trim");
            if (p83_on()) {
                FR6("trim", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
                { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i + 1);
                  p83_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4),
                                  p83_w[1], p83_h[1], d_indexesB, 4096); }
            } else if (p84_on()) {
                p84_FR6("trim", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
                { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i + 1);
                  p84_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4),
                                  p84_w(1), p84_h(1), d_indexesB, 4096); }
            } else {
            if (soa_on())
                p81_RoundWA_soa<<<4096, 512, 0, s>>>(adX, adY, b1X, b1Y, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, zs, 0, 2147483647);
            else { // braces: it_dump_class must not dangle the else (F1)
            // C29_DUMP_IT: class-(4+2i) input (trim even leg, A image).
            it_dump_class(4 + 2 * i, (const void *)aDown, (const uint32_t *)d_indexesA,
                          DUCK_EDGES_B / 4, s);
            FR("trim", wa_mask, 4096, (const uint2 *)aDown, (uint2 *)d_bufferB, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 4, DUCK_EDGES_B / 4, s, zs);
            }
            { char tag[16]; snprintf(tag, sizeof tag, "S5r%d", 2 * i + 1);
              // S5 even round out, B image @ cap DUCK_EDGES_B/4
              // dump B + indexesB[0..4096).
              if (soa_on())
                p81_parity_dump_soa(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4), (const void *)b1X, (const void *)b1Y, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, nullptr, 0);
              else
              p81_parity_dump(s, (unsigned long long)nonce, tag, (unsigned)(DUCK_EDGES_B / 4), (const void *)d_bufferB, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, 0); }
            }
        }
        if (stage_timing) check(cudaEventRecord(ev_stage[5], s), "ev trim");
        // [surv] trim boundary (after all ntrims): live dst = d_indexesA,
        // per-bucket cap DUCK_EDGES_B / 4 (trim keeps the same width).
        sprev = surv_stage(4, sprev, s, d_indexesA, 4096, (uint32_t)(DUCK_EDGES_B / 4));
        dbg_idx("post-trim", d_indexesA, d_indexesB, s);

        // reconstruct the 8-B B image (full endpoints) from the
        // live 6-B set before the common p81_Tail, the tail/walk contract
        // (the tail/walk contract is unchanged), so S6 and the edge readback are
        // byte-identical across arms. set 1 is live (ntrims pairs end with
        // FR#2 writing set 1; ntrims == 0 leaves r3's set 1 live). Counts
        // (d_indexesB) are already the live dst counters, untouched here.
        if (p83_on())
            p83_recon(s, 1, (uint2 *)d_bufferB, d_indexesB, DUCK_EDGES_B / 4);

        // Tail: compact to contiguous prefix at d_buffer[0..count). Needs
        // d_indexesA zeroed; the last FR#2 self-zeroed it (when ntrims > 0).
        if (!selfzero || ntrims == 0)
            check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), s), "memset A tail");
        if (p84_on()) {
            // the FUSED tail reads the live 6-B set 1 at the
            // fixed P84_ROWSTRIDE and reconstructs full 8-B endpoints into
            // the contiguous aDown prefix (the p83_Recon8B pattern fused
            // into p81_Tail, no separate recon pass). set 1 is live
            // (ntrims pairs end with FR#2 writing set 1; ntrims == 0 leaves
            // r3's set 1 live); counts (d_indexesB) untouched, d_indexesA
            // zeroed above exactly as the 8-B tail expects.
            p84_Tail6B<<<P84_NBKTS, 1024, 0, s>>>(p84_w(1), p84_h(1),
                (uint2 *)aDown, (const int *)d_indexesB, (int *)d_indexesA);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                fprintf(stderr, "tail (6-B) launch failed: %s; exit\n", cudaGetErrorString(e));
                exit(1);
            }
        } else {
        // The clean-room tail is the only tail path in this tree.
        // C29_SOA=1: the tail reads the LAST round's SoA image and
        // re-emits the contiguous AoS uint2 prefix the finder/readback
        // contract requires (input SoA, output AoS, the boundary site).
        if (soa_on())
            p81_Tail_soa<<<4096, 1024, 0, s>>>(b1X, b1Y, (uint2 *)aDown, (int *)d_indexesB, (int *)d_indexesA);
        else
        p81_Tail<<<4096, 1024, 0, s>>>((const uint2 *)d_bufferB, (uint2 *)aDown, (int *)d_indexesB, (int *)d_indexesA);
        }
        probe("tail", d_bufferB, 0, 4096);
        probe("tail", aDown, 0, 4096);
        // S6: MAX_TRIMMED readback, the tail's
        // contiguous A prefix with count indexesA[0]. One synthetic bucket:
        // cap MAX_TRIMMED, count indexesA[0] (device-side; the digest kernel
        // and the raw-count copy both read it), data aDown[0..count).
        p81_parity_dump(s, (unsigned long long)nonce, "S6", (unsigned)MAX_TRIMMED, (const void *)aDown, (const unsigned *)d_indexesA, 1, nullptr, nullptr, 0);
        if (stage_timing) check(cudaEventRecord(ev_stage[6], s), "ev tail");
        // [surv] tail boundary (tail compaction): live dst = d_indexesA[0],
        // no per-bucket cap (final compacted prefix; count is read back D2H).
        sprev = surv_stage(5, sprev, s, d_indexesA, 1, 0);
    }

    // C29_ROUNDS_GRAPH eligibility (decided ONCE per process, cached):
    //   * env C29_ROUNDS_GRAPH set (presence-based; default OFF), AND
    //   * runtime device cc >= 12.0 (below that the flag is a logged NO-OP:
    //     byte-identical inline path), AND
    //   * no capture-incompatible instrument set (anything that host-syncs or
    //     D2H-copies mid-sequence would make the capture illegal; those win
    //     over the graph and the run stays inline with instruments live).
    bool rounds_graph_eligible() {
        static const bool want = env_set("C29_ROUNDS_GRAPH");
        if (!want) return false;
        static bool decided = false, eligible = false;
        if (!decided) {
            decided = true;
            if (stage_timing || env_set("C29_DEBUG_SYNC") || surv_on()
                || env_set("C29_DBG_IDX") || env_set("C29_TRIM_PARITY_DUMP")
                || env_set("C29_VRAMPROBE") || env_set("C29_R6B")
                || env_set("C29_R6B_DBG") || env_set("C29_R0GATHER_DBG")
                || env_set("C29_R0_PARITY_DUMP") || env_set("C29_TOA_DBG")
                || env_set("C29_JOIN_TIMING") || env_set("C29_B2_DUMP")
                || env_set("C29_DUMP_CORE")
                || p83_on()      // lazy buffer alloc + parity dumps are capture-hostile; inline path
                || p84_on()) {   // p84-zarr: parity dumps host-sync (capture-hostile); no lazy allocs, but inline is the safe default (p83 precedent)
                eligible = false;
                fprintf(stderr, "[rounds_graph] C29_ROUNDS_GRAPH set but a capture-incompatible "
                                "instrument is active; inline path (instruments win)\n");
            } else {
                int dev = 0, major = 0, minor = 0;
                eligible = cudaGetDevice(&dev) == cudaSuccess
                    && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
                    && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess
                    && major * 10 + minor >= 120;
                fprintf(stderr, "[rounds_graph] C29_ROUNDS_GRAPH set; %s\n",
                        eligible
                            ? "cc>=120: CUDA-graph rounds replay ACTIVE (capture failure falls back to the byte-identical inline path)"
                            : "arch-ineligible (cc<120): NO-OP, byte-identical inline path");
            }
        }
        return eligible;
    }

    // Capture (once, keyed on ntrims) + replay per graph, on THIS Ctx's main
    // stream so the inline seed and any queued readback keep their stream
    // order around the replay. Returns false whenever the graph path cannot
    // be taken (ineligible, or any capture/instantiate/launch API error),
    // the caller then runs the identical sequence inline; a failed capture
    // executes nothing, so the inline rerun is exact. Every CUDA return is
    // checked (an unchecked rejection reads as 'ran, found nothing').
    bool rounds_graph_launch(uint64_t nonce, int ntrims, unsigned wa_mask,
                             int zs, bool selfzero) {
        if (!rounds_graph_eligible()) return false;
        if (rg.captured_ntrims != ntrims || !rg.exec) {
            if (rg.exec) {
                cudaGraphExecDestroy(rg.exec);
                rg.exec = nullptr;
                rg.captured_ntrims = -1;
            }
            if (!rg.cap_stream) {
                cudaError_t ec = cudaStreamCreateWithFlags(&rg.cap_stream,
                                                           cudaStreamNonBlocking);
                if (ec != cudaSuccess) {
                    rg.cap_stream = nullptr;
                    fprintf(stderr, "[rounds_graph] capture stream create failed: %s; inline fallback\n",
                            cudaGetErrorString(ec));
                    return false;
                }
            }
            cudaError_t ec = cudaStreamBeginCapture(rg.cap_stream,
                                                    cudaStreamCaptureModeThreadLocal);
            if (ec != cudaSuccess) {
                fprintf(stderr, "[rounds_graph] begin capture failed: %s; inline fallback\n",
                        cudaGetErrorString(ec));
                return false;
            }
            uint64_t sprev = 0;   // surv is off on the graph path; unused
            coupler_rounds_head(rg.cap_stream, nonce, wa_mask, zs, selfzero, sprev);
            rounds_tail(rg.cap_stream, nonce, ntrims, wa_mask, zs, selfzero, sprev);
            cudaGraph_t g = nullptr;
            ec = cudaStreamEndCapture(rg.cap_stream, &g);
            if (ec != cudaSuccess || !g) {
                if (g) cudaGraphDestroy(g);
                fprintf(stderr, "[rounds_graph] end capture failed: %s; inline fallback\n",
                        cudaGetErrorString(ec));
                return false;
            }
            cudaGraphExec_t ex = nullptr;
            ec = cudaGraphInstantiate(&ex, g, 0ULL);
            cudaGraphDestroy(g);
            if (ec != cudaSuccess || !ex) {
                if (ex) cudaGraphExecDestroy(ex);
                fprintf(stderr, "[rounds_graph] instantiate failed: %s; inline fallback\n",
                        cudaGetErrorString(ec));
                return false;
            }
            rg.exec = ex;
            rg.captured_ntrims = ntrims;
            fprintf(stderr, "[rounds_graph] rounds sequence captured (ntrims=%d); replaying per graph\n",
                    ntrims);
        }
        cudaError_t ec = cudaGraphLaunch(rg.exec, stream);
        if (ec != cudaSuccess) {
            fprintf(stderr, "[rounds_graph] graph launch failed: %s; inline fallback\n",
                    cudaGetErrorString(ec));
            return false;
        }
        return true;
    }

    void launch_trim(uint64_t nonce, const uint8_t mining_hash[32], int ntrims) {
        ntrims_last = ntrims;
        s_probe_nonce = nonce;
        // Hard gate matrix for the 6-B arm. The p83 rounds
        // replace r1/r2/r3/trim only (fixed full-range, k=1, B=15 schedule);
        // every other geometry arm's assumptions are void in 6-B space, so
        // combining them is a hard error, not a silent no-op.
        if (p83_on()) {
            if (chunked) {
                fprintf(stderr, "C29_ROUNDS_P83 is incompatible with the chunked layout (C29_CHUNKS>=4); exit\n");
                exit(1);
            }
            if (roundsv2_on() != 0) {
                fprintf(stderr, "C29_ROUNDS_P83 is incompatible with C29_ROUNDSV2; exit\n");
                exit(1);
            }
            if (env_set("C29_MULTIPASS")) {
                fprintf(stderr, "C29_ROUNDS_P83 is incompatible with C29_MULTIPASS; exit\n");
                exit(1);
            }
            if (contexts_on) {
                fprintf(stderr, "C29_ROUNDS_P83 requires k=1 (C29_CONTEXTS<2); exit\n");
                exit(1);
            }
        }
        // The same hard-gate discipline for C29_ROUNDS_6B. The
        // 6-B zarr/yarr restructure splices the same r1/r2/r3/trim/tail sites
        // as the default p81 arm, so every geometry that
        // reroutes those sites, or remaps the carved image regions, is a
        // hard error, not a silent no-op.
        if (p84_on()) {
            if (chunked) {
                fprintf(stderr, "C29_ROUNDS_6B is incompatible with the chunked layout (C29_CHUNKS>=4; aDown remaps to a slice region, so the in-place set carving is void); exit\n");
                exit(1);
            }
            if (roundsv2_on() != 0) {
                fprintf(stderr, "C29_ROUNDS_6B is incompatible with C29_ROUNDSV2; exit\n");
                exit(1);
            }
            if (env_set("C29_MULTIPASS")) {
                fprintf(stderr, "C29_ROUNDS_6B is incompatible with C29_MULTIPASS; exit\n");
                exit(1);
            }
            if (contexts_on) {
                fprintf(stderr, "C29_ROUNDS_6B requires k=1 (C29_CONTEXTS<2); exit\n");
                exit(1);
            }
            if (p83_on()) {
                // Both gates restructure the same rounds sites; p83 is
                // default-OFF, but a user setting both is
                // a configuration error, not an arm choice.
                fprintf(stderr, "C29_ROUNDS_6B is incompatible with C29_ROUNDS_P83 (same splice sites; p83 is not the default); exit\n");
                exit(1);
            }
            if (env_set("C29_WA") || env_set("C29_WA4")) {
                // C29_ROUNDS_6B fixes the default V4 routing (r1 8->6 + r2/r3/trim
                // 6-B); the W4 r2a/r2b sites stay 8-B and untouched. An
                // explicit WA/WA4 override implies a different schedule.
                fprintf(stderr, "C29_ROUNDS_6B fixes the default V4 routing (r1 8->6 + 6-B r2/r3/trim); C29_WA/C29_WA4 overrides are not composable; exit\n");
                exit(1);
            }
        }
        // Survival-chain input (C29_SURV_LOG): 2^29 edges enter the seed (or,
        // under C29_COUPLER, the coupler front-end). Each boundary rewrites this to
        // the stage's out, so the next boundary's in is the true edge count.
        //
        // C29_SEED_TWIN: launch_trim is now the SOLO
        // composition launch_seed_stage() + launch_rest(), pure code motion
        // out of the monolithic body, byte-identical in
        // every code path. The k=2 twin path replaces only the seed half
        // with one fused two-graph seed launch (Ctx::launch_seed_twin) and
        // reuses launch_rest unchanged on each context's own stream.
        r_sprev = 1ULL << 29;
        r_wa_mask = wa_mask_init();

        if (!ev_launch) { cudaEventCreate(&ev_launch); cudaEventCreate(&ev_done); }
        check(cudaEventRecord(ev_launch, stream), "event launch");
        if (stage_timing) {
            for (int i = 0; i < 7; i++) if (!ev_stage[i]) cudaEventCreate(&ev_stage[i]);
            check(cudaEventRecord(ev_stage[0], stream), "ev stage start");
        }
        launch_seed_stage(nonce, mining_hash);
        launch_rest(nonce, ntrims);
    }

    // ---- C29_SEED_TWIN split half 1: keys + memsets + seed stage ------------
    // Verbatim code motion out of the monolithic launch_trim body:
    // key derivation, the two index memsets, the one-shot mode banners
    // ([seedv2]/[roundsv2]/[selfzero], same statics, so they print once per
    // process exactly as before), and the seed arm dispatch (coupler
    // phase_seed / chunked per-pass pipeline / static seedA launches incl.
    // multipass windows). Sets the r_* knobs launch_rest consumes (and
    // r_zs/r_selfzero/r_roundsv2/r_seedv2 here; r_sprev/r_wa_mask in the
    // caller). The twin path does not call this half, it fuses only the
    // seedA launch across two contexts (Ctx::launch_seed_twin) while keeping
    // every other effect (memsets, banners, knobs) identical.
    void launch_seed_stage(uint64_t nonce, const uint8_t mining_hash[32]) {
        twin_role = 0;   // solo launch (the twin pair launcher sets 1/2)
        // ---- C29_SEED_REPLAY arm + gate ----------------------------------------
        // INLINE head only (the coupler head's replay gate is inside the
        // coupler TU's coupler_phase_seed). Fixed nonce => the seed output set
        // is byte-identical every graph, so graph 1 snapshots and graphs 2+
        // restore + skip all seed work. Fail closed on the arms the restore
        // set was not enumerated for (chunked windows, multipass, twin).
        if (!g_coupler && sr_state == 0) {
            const char *sre = getenv("C29_SEED_REPLAY");
            if (sre && strcmp(sre, "1") == 0) {
                if (env_set("C29_SEED_TWIN") || chunked || mp_k() > 1) {
                    fprintf(stderr, "C29_SEED_REPLAY=1 is incompatible with %s\n",
                                        env_set("C29_SEED_TWIN") ? "C29_SEED_TWIN" : (chunked ? "chunked seed" : "multipass k>1"));
                    exit(1);
                }
                sr_state = 1;
                fprintf(stderr, "[seedreplay] inline armed (A_bytes=%zu idxA=%zu B): graph 1 snapshots, graphs 2+ D2D-restore\n",
                                    A_bytes, (size_t)INDEX_SIZE * 2 * sizeof(uint32_t));
            }
        }
        // ---- C29_DEGTABLE arm + gate -----------------------------------------
        // Fail-closed: the census snapshot/restore is parity-clean
        // only over the seed-replayed fixed image (nonces vary per graph on
        // the default count path, a bare table restore would feed graph r
        // graph 0's census and void the arm). Requires the replay arm ABOVE
        // to have engaged on this same first call (sr_state==1), and refuses
        // every non-default rounds/contexts arm the table was not sized or
        // sequenced for.
        if (!g_coupler && dt_state == 0) {
            const char *dte = getenv("C29_DEGTABLE");
            if (dte && strcmp(dte, "1") == 0) {
                if (sr_state != 1) {
                    fprintf(stderr, "C29_DEGTABLE=1 requires C29_SEED_REPLAY=1 (the census restore is parity-clean only over the seed-replayed fixed image); hard exit\n");
                    exit(1);
                }
                if (env_set("C29_WA") || env_set("C29_WA4") || env_set("C29_R0_ORACLE") ||
                    env_set("C29_ROUNDS_V2") || env_set("C29_ROUNDSV2") || env_set("C29_ROUNDS_P83") ||
                    env_set("C29_ROUNDS_6B") || contexts_on) {
                    fprintf(stderr, "C29_DEGTABLE=1 is incompatible with a non-default rounds/contexts arm; hard exit\n");
                    exit(1);
                }
                if (!d_degtable && cudaMalloc((void **)&d_degtable, (size_t)2 * 2048 * 4096 * sizeof(uint32_t)) != cudaSuccess) {
                    fprintf(stderr, "[degtable] 64 MiB table alloc failed; hard exit\n");
                    exit(1);
                }
                dt_state = 1;
                fprintf(stderr, "[degtable] armed (2x32 MiB per-site tables): graph 1 r2a/r2b flush seen-twice banks, graphs 2+ D2D-restore + skip the census pass\n");
            }
        }
        const bool sr_replay = !g_coupler && sr_state == 2;
        tari_siphash_keys keys;
        tari_c29_derive_keys(nonce, mining_hash, &keys);
        if (!sr_replay) {   // replay: counts come from the restore, not a memset
            check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A");
            check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B");
        }

        // Seed: all 2^29 edges -> bucketed (by u & 63) into d_bufferMid.
        // The column-split seed path
        // is the DEFAULT. Verify failures are 0 on all runs.
        // The clean-room p81 pair is the only seed arm.
        static const bool seedv2 = true;
        static bool printed_seedv2 = false;   // one-shot activation proof (mining runs solve continuously)
        // Seed-A grid depth is tunable. The
        // fixed 2048-block grid under-occupies Blackwell's 170 SMs (~1 wave of
        // blocks), so per-edge barrier stalls can't be hidden and the kernel
        // scales poorly across architectures while the identical emit
        // in a 32768-block grid scales ~linearly with SM count. C29_SEEDV2_GRID
        // deepens the queue (chunk size is derived in-kernel from gridDim; the
        // column-split intermediate format and SeedB consumption are unchanged).
        static const int seedv2_grid = [] {
            const char *e = getenv("C29_SEEDV2_GRID");
            if (!e || !*e) return 2048;   // default: original behavior
            long g = strtol(e, nullptr, 10);
            if (g < 2048 || g > 32768 || (g & (g - 1))) return 2048;
            return (int)g;
        }();
        // The p81 clean-room pair is the only seed arm.
        if (!printed_seedv2) {
            printed_seedv2 = true;
            fprintf(stderr, "[seedv2] column-split seed path active, grid=%d\n", seedv2_grid);
            fprintf(stderr, "[seedorig] p81 clean-room seed pair (solver/p81/)\n");
        }
        // C29_ROUNDSV2: unified-B initial rounds. Experimental,
        // CONVERGENCE FAILURE, do not enable in production:
        // the shared r2ab counter + joinp scatter order change WHICH edges
        // survive initial-round clamping vs baseline, and that flips the trim
        // pipeline into a giant stable-core regime: nonces plateau
        // at cap-clamped millions of trimmed edges instead of a small core;
        // CPU cycle-finding then takes minutes per graph. Baseline lands in the
        // small-core regime on all nonces tested. The two-image /2-cap design's
        // edge selection is load-bearing for convergence, not incidental.
        //   =1: unification only; r1/r2 kept (isolation A/B step).
        //   =2: also drop r1+r2, three initial filter rounds instead of five.
        static const int roundsv2 = roundsv2_on();   // shared gate
        static bool printed_roundsv2 = false;   // one-shot activation proof (mining runs solve continuously)
        if (!printed_roundsv2) {
            printed_roundsv2 = true;
            fprintf(stderr, "[roundsv2] unified-B initial rounds mode=%d\n", roundsv2);
        }

        // C29_SELFZERO: self-zeroing source indexes. Each round
        // kernel zeroes the bucket counts it just consumed (one block per
        // bucket; no other reader exists), so every destination memset in the
        // chain below becomes redundant and is skipped.
        // Output is BIT-IDENTICAL with or without this: zeroing happens
        // after the count was consumed into edgesInBucket at kernel start, so
        // no computation ever sees it.
        // seed stage's slice counters when r2ab starts.
        static const bool selfzero = env_set("C29_SELFZERO");
        // Raw block-major seed pair: Seed2A emits RAW + a 67 MB mask sidecar, the
        // consumer applies ^ mask[b] and scatters 8 B records with no staging.
        static const bool seed_bm = env_set("C29_SEED_BM");
        static bool printed_selfzero = false;
        if (!printed_selfzero) {
            printed_selfzero = true;
            fprintf(stderr, "[selfzero] %s\n", selfzero ? "active (memsets elided)" : "off (all memsets)");
        }
        // C29_SEED_TWIN: the split-half knobs; the monolithic body read
        // these as locals; the rest half reads the r_* members.
        r_seedv2 = seedv2;
        r_roundsv2 = roundsv2;
        r_selfzero = selfzero;
        r_zs = selfzero ? 1 : 0;

        // True when the C29_ROUNDS_GRAPH replay already executed
        // the common r3/trim/tail (it is captured inside the graph); the
        // inline path leaves it false and runs rounds_tail() below, exactly
        // where it ran for both arms.
        r_graph_ran = false;
        if (g_coupler) {
            // Coupled front-end: their SeedA+SeedB ("seed"),
            // R0×2 ("r2ab"), R1+adapter ("join") replace [seed + pass B + r2ab +
            // join]; baseline r1/r2/init/trim/tail follow unchanged.
            if (coupler_phase_seed(g_coupler, keys.k0, keys.k1, keys.k2, keys.k3, stream)) { fprintf(stderr, "C29_COUPLER: phase_seed failed\n"); exit(1); }
            if (stage_timing) check(cudaEventRecord(ev_stage[1], stream), "ev seed");
            // C29_ROUNDS_GRAPH (default OFF, cc>=12.0-gated): the
            // post-seed rounds sequence runs either as ONE captured CUDA-graph
            // replay (head + common tail, captured together below) or the
            // byte-identical inline path (capture failure / arch ineligibility
            // / capture-incompatible instruments all fall back here). The seed
            // stays INLINE: it takes the per-nonce keys; the rounds body is
            // keys-free (all inputs flow through device buffers the seed wrote), so
            // graph replay and inline launches are the same op sequence on the same
            // stream. When the replay ran, the common rounds_tail() after the
            // if/else is SKIPPED (the tail is inside the graph); the inline path
            // runs it there exactly as before.
            r_graph_ran = rounds_graph_launch(nonce, ntrims_last, r_wa_mask, r_zs, r_selfzero);
            if (!r_graph_ran)
                coupler_rounds_head(stream, nonce, r_wa_mask, r_zs, r_selfzero, r_sprev);
        } else {
        // Multipass geometry is hoisted to launch_trim scope so both the seed
        // stage and the r2ab stage see the same k.
        // Windows are row-aligned, partitioning the 64 staging rows, not raw
        // dbkt, so each staging row belongs to exactly one pass and per-slice
        // round-0 trimming sees each subBkt's full edge set (the block-local
        // 2b filter is then identical to whole-buffer round 0). k=1 keeps the
        // the single-launch behavior.
        static const int multipass_k = mp_k();   // shared gate (see Ctx::init)
        r_mp_k = multipass_k;   // C29_SEED_TWIN (P3): split-half knob
        static bool printed_mp = false;
        if (!printed_mp)
        {
            printed_mp = true;
            if (r_mp_k > 1)
            {
                fprintf(stderr, "[multipass] k=%d row-windows=", r_mp_k);
                for (int p = 0; p < r_mp_k; p++)
                    fprintf(stderr, "rows[%d:%d)%s", p * 64 / r_mp_k, (p + 1) * 64 / r_mp_k,
                            p + 1 < r_mp_k ? " " : "\n");
            }
            else
                fprintf(stderr, "[multipass] off (k=1 single seed pass)\n");
        }
        if (chunked)
        {
            // Chunked per-pass pipeline.
            // Per pass p: seedA_p stages its ROW window into R1 (base shifted
            // down by r0 rows so the kernel's GLOBAL subBkt indexing lands
            // inside [R1, R1+S)); seedB_p re-keys it into the pass's A-space
            // slice in R2 (LOCAL bucket ids, startBlock = r0, global counters
            // in d_indexesA); r2a_p/r2b_p trim that slice into the dedicated
            // B halves. Stream-ordered, so pass p+1 may reuse R1/R2 once pass
            // p's consumers are queued. B halves accumulate across passes;
            // their dst counters live in d_indexesB (memset once below, never
            // per pass, same contract as the windowed path).
            check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B r2");
            check(cudaMemsetAsync(d_indexesMid, 0, 2048 * sizeof(uint32_t), stream), "memset Mid");
            for (int p = 0; p < eff_k; p++)
            {
                const int g0 = pass_g0[p], g1 = pass_g1[p];
                const int rows = (g1 - g0) / 64;
                // seedA: base shifted down by r0 rows of staging (32 subBkts per
                // row, SEEDV2_SLICE_CAP_DRV uint2 each). The shifted pointer is
                // below the allocation start for p>0; only addresses inside
                // [R1, R1+S) are dereferenced.
                ulonglong4 *midBase = (ulonglong4 *)(R1 - (long long)(g0 / 64) * 32LL * (long long)SEEDV2_SLICE_CAP_DRV * 8LL);
                // The chunked per-pass launches route to the clean-room pair, same
                // geometry, same arguments (base-shifted Mid base, d_indexesMid
                // counters, window [g0,g1)); the p81_ kernels are base-agnostic.
                p81_Seed2A_v2_dispatch(seedv2_grid, stream, keys.k0, keys.k1, keys.k2, keys.k3,
                                                      midBase, (int *)d_indexesMid, g0, g1);
                probe("seedA", R1, g0, g1);
                // seedB: rows*32 blocks (kernel derives myBucket = group/32 in
                // [0,rows)), startBlock = r0 (row units, matches the static
                // quarter launches at startBlock in {0,16,32,48}).
                p81_Seed2B_v2<<<rows * 32, 128, 0, stream>>>((const uint2 *)midBase, (ulonglong4 *)R2,
                                                      (int *)d_indexesMid, (int *)d_indexesA, g0 / 64);
                probe("seedB", R2, g0, g1);
                // r2a: this pass's slice buckets in [2048,4096) -> B-half1.
                // Kernel src index = group * bktIn from the base pointer, with
                // group in the q2q3-LOCAL space, base shifted so local id 0 is
                // global bucket 2048: R2 + (2048 - g0) bucket strides.
                {
                    const int a0 = g0 > 2048 ? g0 - 2048 : 0;
                    const int a1 = g1 > 2048 ? (g1 - 2048 < 2048 ? g1 - 2048 : 2048) : 0;
                    if (a1 > a0)
                        FR("r2a", r_wa_mask, 2048, (const uint2 *)(R2 + (long long)(2048 - g0) * (long long)(DUCK_EDGES_A * 8)),
                           (uint2 *)d_bufferB, (int *)d_indexesA + 2048, (int *)d_indexesB + 4096,
                           DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, a0, a1);
                }
                // r2b: slice buckets in [g0, min(g1,2048)) -> B-half0. Window in
                // GLOBAL ids (kernel reads source[group*bktIn]; base shifted so
                // global id g0 is at R2[0): R2 - g0 strides).
                {
                    const int c1 = g1 < 2048 ? g1 : 2048;
                    if (c1 > g0)
                        FR("r2b", r_wa_mask, 2048, (const uint2 *)(R2 - (long long)g0 * (long long)(DUCK_EDGES_A * 8)),
                           (uint2 *)(d_bufferB - B_bytes), (int *)d_indexesA, (int *)d_indexesB,
                           DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, g0, c1);
                }
            }
        }
        else if (seedv2)
        {
            // Slice-window seed: C29_MULTIPASS=K
            // runs the seed K times with disjoint ROW-ALIGNED windows (each
            // staging row belongs to exactly one pass) that partition [0,4096).
            // Each pass only stages edges whose destination A-space bucket
            // falls in its window, appending into the same intermediate,
            // indexes accumulate across passes (no reset: the pre-seed memsets
            // happen upstream, once per graph). k=1 (env unset) is a single
            // launch with the full window, the default behavior. The r2ab stage
            // runs per-pass windows when multipass is active.
            if (r_mp_k <= 1)
            {
                // The clean-room seedA is the only seed arm in this tree.
                // C29_SEED_REPLAY: skip the seedA launch on replay
                // graphs, d_bufferMid/d_indexesB are seed-internal and the
                // restore puts back what SeedB's consumers read.
                if (!(sr_state == 2)) {
                    if (seed_bm)
                        p81_Seed2A_bm<<<seedv2_grid, 128, 0, stream>>>(keys.k0, keys.k1, keys.k2, keys.k3,
                                                                      (uint2 *)d_bufferMid, d_seed_masks);
                    else
                        p81_Seed2A_v2_dispatch(seedv2_grid, stream, keys.k0, keys.k1, keys.k2, keys.k3,
                                                (ulonglong4 *)d_bufferMid, (int *)d_indexesB, 0, 4096);
                }
                if (!(sr_state == 2))
                    probe("seedA", d_bufferMid, 0, 4096);
            }
            else
            {
                for (int p = 0; p < r_mp_k; p++)
                {
                    const int b0 = (p * 64 / r_mp_k) * 64;       // row-aligned: row p*64/k .. (p+1)*64/k
                    const int b1 = ((p + 1) * 64 / r_mp_k) * 64;
                    // Same routing for the row-aligned multipass windows.
                    p81_Seed2A_v2_dispatch(seedv2_grid, stream, keys.k0, keys.k1, keys.k2, keys.k3,
                                                          (ulonglong4 *)d_bufferMid, (int *)d_indexesB, b0, b1);
                    probe("seedA", d_bufferMid, b0, b1);
                }
            }
        }
        }   // !g_coupler (seed arm dispatch)
    }

    // ---- C29_SEED_TWIN split half 2: S0 dump -> tail + readback ------------
    // Verbatim code motion out of the monolithic launch_trim body:
    // everything from the S0 parity dump to the count D2H enqueue. Consumes
    // the r_* knobs the seed half set. The coupler arm recorded ev_stage[1]
    // and ran its rounds head in the seed half, so its rest is only the
    // common tail (the g_coupler case SKIPS this body's if). The twin path
    // calls this unchanged on each context's own stream (the partner
    // context first waits the twin seed event + the serialize chain, and
    // its S0 dump below therefore sees the fused kernel's output).
    void launch_rest(uint64_t nonce, int ntrims) {
        ntrims_last = ntrims;
        // SoA region split (C29_SOA=1): x-array at each image region
        // base, y-array at +B_bytes/2. Regions: aDown (the A-space rounds
        // span, cap DUCK_EDGES_B/2 = exactly B_bytes), B-half0 (base
        // d_bufferB - B_bytes) and B-half1 (base d_bufferB). Same bytes as
        // today's uint2 spans, only the in-region record layout differs.
        const size_t soaHalf = B_bytes / 2;
        uint32_t * const adX = (uint32_t *)aDown, * const adY = (uint32_t *)(aDown + soaHalf);
        uint32_t * const b0X = (uint32_t *)(d_bufferB - B_bytes), * const b0Y = (uint32_t *)(d_bufferB - soaHalf);
        uint32_t * const b1X = (uint32_t *)d_bufferB, * const b1Y = (uint32_t *)(d_bufferB + soaHalf);
        (void)adX; (void)adY; (void)b0X; (void)b0Y; (void)b1X; (void)b1Y;   // AoS arm: unused
        if (!g_coupler) {
        // S0: SeedA out, the 2048-subBkt slice intermediate
        // counts at d_indexesB[0..2048),
        // cap SEEDV2_SLICE_CAP_DRV (staging depth 264,192 u64/subBkt; layout
        // stride = cap; never decouple them).
        // The SEED gate owns S0/S1;
        // C29_SEED_PARITY_DUMP=1 or C29_TRIM_PARITY_DUMP=1 lights them,
        // "orig" mirrors the seed routing, and the dump's boundary sync is
        // checked + stage-labeled.
        // Gated !chunked: d_bufferMid is
        // null on the chunked path (live counters = d_indexesMid), so the
        // static record would null-deref p81_Digest. Chunked is skipped (the
        // per-pass S0p/S1p alternative is not implemented; chunked cannot be
        // parity-swept against the static layout anyway).
        // These canonical p81 parity records are the seed parity instruments.
        if (!chunked)
            p81_seed_parity_dump(stream, (unsigned long long)nonce, "S0", (unsigned)SEEDV2_SLICE_CAP_DRV, (const void *)d_bufferMid, (const unsigned *)d_indexesB, 2048, nullptr, nullptr, 0);

        // Redistribute into the four A-quarters. Launch S handles source buckets
        // [S..S+15] and writes global buckets [S*64 .. S*64+1024) at quarter S/16.
        // Chunked mode did its per-pass seedB inside the pipeline above (into
        // R2 slices); d_bufferMid is null there, so the static launches below
        // must not run.
        if (!chunked) if (r_seedv2) {
            if (sr_state == 2) {
                // C29_SEED_REPLAY restore:
                // graph 1's real seed output set, byte-identical every graph
                // (fixed nonce). Restored INSIDE the [seed] stage window so
                // the stage map prices the replay arm honestly (the D2D copy
                // is the arm's whole seed-stage cost).
                check(cudaMemcpyAsync(d_buffer, (const void *)sr_bufA, A_bytes, cudaMemcpyDeviceToDevice, stream), "sr restore buf");
                check(cudaMemcpyAsync((void *)d_indexesA, (const void *)sr_idxA, INDEX_SIZE * 2 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream), "sr restore idxA");
            } else {
            // v2 intermediate is column-split: grid 512, one block per column
            // slice (myBucket = group/32 over [0,16), sliceNo = group%32).
            // The clean-room pass B is the only seed-B arm (same geometry, same
            static const bool seed_bm_rest = env_set("C29_SEED_BM");
            if (seed_bm_rest) {
                p81_Seed2C_bm<<<2048, 256, 0, stream>>>((const uint2 *)d_bufferMid, d_seed_masks,
                                                        (uint2 *)d_buffer, (int *)d_indexesA, 0, 4096);
                p81_Seed2C_pad<<<32, 128, 0, stream>>>((uint2 *)d_buffer, (int *)d_indexesA, 4096);
            }
            else {
                p81_Seed2B_v2<<<512, 128, 0, stream>>>((const uint2 *)d_bufferMid, (ulonglong4 *)(d_buffer + quarter_bytes * 0), (int *)d_indexesB, (int *)d_indexesA, 0);
                p81_Seed2B_v2<<<512, 128, 0, stream>>>((const uint2 *)d_bufferMid, (ulonglong4 *)(d_buffer + quarter_bytes * 1), (int *)d_indexesB, (int *)d_indexesA, 16);
                p81_Seed2B_v2<<<512, 128, 0, stream>>>((const uint2 *)d_bufferMid, (ulonglong4 *)(d_buffer + quarter_bytes * 2), (int *)d_indexesB, (int *)d_indexesA, 32);
                p81_Seed2B_v2<<<512, 128, 0, stream>>>((const uint2 *)d_bufferMid, (ulonglong4 *)(d_buffer + quarter_bytes * 3), (int *)d_indexesB, (int *)d_indexesA, 48);
            }
            probe("seedB", d_buffer, 0, 64);
            // Diagnostic (env-gated, default off): dump one A-space bucket's count and first 16
            // edges so the shipped pair and C29_SEED_BM can be diffed on identical content.
            {
                const char *bd = getenv("C29_SEED_BDUMP");
                if (bd && *bd) {
                    const int bdump = atoi(bd);
                    if (bdump >= 0 && bdump < 4096) {
                        check(cudaStreamSynchronize(stream), "bdump sync");
                        int bcnt = 0;
                        check(cudaMemcpy(&bcnt, (const int *)d_indexesA + bdump, sizeof(int),
                                         cudaMemcpyDeviceToHost), "bdump count");
                        uint2 be[16];
                        const int bn16 = bcnt < 16 ? (bcnt < 0 ? 0 : bcnt) : 16;
                        if (bn16)
                            check(cudaMemcpy(be, (const uint2 *)d_buffer + (size_t)bdump * (size_t)DUCK_EDGES_A,
                                             (size_t)bn16 * sizeof(uint2), cudaMemcpyDeviceToHost), "bdump edges");
                        int sB[4] = {0,0,0,0};
                        check(cudaMemcpy(sB, (const int *)d_indexesB, 4 * sizeof(int),
                                         cudaMemcpyDeviceToHost), "bdump idxB");
                        fprintf(stderr, "[bdump] cmp=%d bkt=%d count=%d idxB[0..3]=%d,%d,%d,%d\n",
                                (int)(seed_bm_rest ? 1 : 0), bdump, bcnt, sB[0], sB[1], sB[2], sB[3]);
                        // Dump 8 raw Mid blocks (block-major, 64 x 8 B each) so two runs can be
                        // compared at the seed boundary, separates a seed-side race from a consumer-side one.
                        {
                            const char *md = getenv("C29_SEED_MDUMP");
                            const char *mf = getenv("C29_SEED_MFILE");
                            if (md && *md && mf && *mf) {
                                const int mb = atoi(md);
                                const int nblocks = 8;
                                const size_t nb = (size_t)nblocks * 64ull * 8ull;
                                void *tmpm = malloc(nb);
                                if (tmpm) {
                                    check(cudaMemcpy(tmpm, (const uint2 *)d_bufferMid + (size_t)mb * 64ull,
                                                     nb, cudaMemcpyDeviceToHost), "mdump");
                                    FILE *fp = fopen(mf, "wb");
                                    if (fp) { fwrite(tmpm, 1, nb, fp); fclose(fp); }
                                    free(tmpm);
                                    fprintf(stderr, "[mdump] blocks %d..%d (%zu bytes) -> %s\n",
                                            mb, mb + nblocks - 1, nb, mf);
                                }
                            }
                        }
                        // Full-bucket binary dump for a multiset diff (C29_SEED_BFILE=<path>).
                        const char *bfp = getenv("C29_SEED_BFILE");
                        if (bfp && *bfp && bcnt > 0) {
                            const int nn = bcnt > DUCK_EDGES_A ? DUCK_EDGES_A : bcnt;
                            uint2 *tmpEdge = (uint2 *)malloc((size_t)nn * sizeof(uint2));
                            if (tmpEdge) {
                                check(cudaMemcpy(tmpEdge, (const uint2 *)d_buffer + (size_t)bdump * (size_t)DUCK_EDGES_A,
                                                 (size_t)nn * sizeof(uint2), cudaMemcpyDeviceToHost), "bdump file");
                                FILE *fp = fopen(bfp, "wb");
                                if (fp) { fwrite(tmpEdge, sizeof(uint2), (size_t)nn, fp); fclose(fp); }
                                free(tmpEdge);
                                fprintf(stderr, "[bdump] wrote %d edges (%d bytes) to %s\n", nn, nn * 8, bfp);
                            }
                        }
                        for (int t = 0; t < bn16; t++)
                            fprintf(stderr, "[bdump]   %08x %08x\n", be[t].x, be[t].y);
                    }
                }
            }
            if (sr_state == 1) {
                // snapshot: graph 1's real seed output -> per-ctx
                // backups. Stream-ordered after the Seed2B launches above.
                if (!sr_bufA && cudaMalloc((void **)&sr_bufA, A_bytes) != cudaSuccess) {
                    fprintf(stderr, "[seedreplay] inline backup alloc failed (A_bytes=%zu)\n", A_bytes);
                    exit(1);
                }
                if (!sr_idxA && cudaMalloc((void **)&sr_idxA, INDEX_SIZE * 2 * sizeof(uint32_t)) != cudaSuccess) {
                    fprintf(stderr, "[seedreplay] idxA backup alloc failed\n");
                    exit(1);
                }
                check(cudaMemcpyAsync((void *)sr_bufA, (const void *)d_buffer, A_bytes, cudaMemcpyDeviceToDevice, stream), "sr snap buf");
                check(cudaMemcpyAsync((void *)sr_idxA, (const void *)d_indexesA, INDEX_SIZE * 2 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream), "sr snap idxA");
                sr_state = 2;
                fprintf(stderr, "[seedreplay] inline snapshot done (A_bytes=%zu): replay engages next graph\n", A_bytes);
            }
            }
        }
        if (stage_timing) check(cudaEventRecord(ev_stage[1], stream), "ev seed");
        dbg_idx("post-seed", d_indexesA, d_indexesB, stream);
        // [surv] seed boundary: live dst counters = d_indexesA[0..4096),
        // per-bucket cap DUCK_EDGES_A (SeedB_4 scatter cap).
        r_sprev = surv_stage(0, r_sprev, stream, d_indexesA, 4096, (uint32_t)DUCK_EDGES_A);
        // S1: SeedB out, A-space @ cap DUCK_EDGES_A, counts
        // indexesA[0..4096). Chunked is skipped (R2 slices
        // built per pass; also the !chunked gate, d_buffer is not a
        // valid S1 record base there). Seed gate owns the record;
        // the boundary sync is checked + stage-labeled.
        if (!chunked)
            p81_seed_parity_dump(stream, (unsigned long long)nonce, "S1", (unsigned)DUCK_EDGES_A, (const void *)d_buffer, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0);

        const uint2 *b_unified = (const uint2 *)(d_bufferB - B_bytes);   // start of the whole B region
        // Chunked mode: r2ab already ran per pass inside the chunked seed
        // pipeline above (r2a_p completes before r2b_p on the same stream,
        // the stream ordering invariant, and Bh0/Bh1 are dedicated regions,
        // so the static layout's src/dst overlap doesn't exist here). The
        // "memset B r2" the baseline branch does ran once before the pass
        // loop; dst counters accumulated across passes since. The chunked
        // path falls into the shared join + initial-rounds section below,
        // only the r2ab launches are skipped.
        if (r_roundsv2) {
            check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B r2u");
            FR("r2a", r_wa_mask, 2048, (const uint2 *)(d_buffer + quarter_bytes * 2), (uint2 *)b_unified, (int *)d_indexesA + 2048, (int *)d_indexesB, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs);
            FR("r2b", r_wa_mask, 2048, (const uint2 *)d_buffer, (uint2 *)b_unified, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs);
            if (stage_timing) check(cudaEventRecord(ev_stage[2], stream), "ev r2ab");
        dbg_idx("post-r2ab", d_indexesA, d_indexesB, stream);
            // [surv] r2ab boundary (r_roundsv2 path): live dst = d_indexesB,
            // per-bucket cap DUCK_EDGES_B / 2.
            r_sprev = surv_stage(1, r_sprev, stream, d_indexesB, 8192, (uint32_t)(DUCK_EDGES_B / 2));

            // joinp: plain round over unified B -> A. Same filter + scatter as
            // round join kernel; dispatched through FR so it gets the V4 WA/W4
            // treatment like every other round.
            if (!r_selfzero)   // else r2a/r2b already zeroed d_indexesA[0..4096)
                check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A joinp");
            FR("joinp", r_wa_mask, 4096, b_unified, (uint2 *)d_buffer, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
            if (stage_timing) check(cudaEventRecord(ev_stage[3], stream), "ev join");
        dbg_idx("post-join", d_indexesA, d_indexesB, stream);
            // [surv] join boundary (r_roundsv2/joinp path): live dst = d_indexesA,
            // per-bucket cap DUCK_EDGES_B / 2.
            r_sprev = surv_stage(2, r_sprev, stream, d_indexesA, 4096, (uint32_t)(DUCK_EDGES_B / 2));

            if (r_roundsv2 == 1) {
                // Unification only: keep the full round sequence.
                if (!r_selfzero)   // else joinp already zeroed d_indexesB[0..4096)
                    check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B r1");
                FR("r1", r_wa_mask, 4096, (const uint2 *)d_buffer, (uint2 *)d_bufferB, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
                if (!r_selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                    check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A r1");
                FR("r2", r_wa_mask, 4096, (const uint2 *)d_bufferB, (uint2 *)d_buffer, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
            }
        } else {
            // Round_2 x2: A-space -> two B-halves. Grid 2048 covers 2048 buckets each;
            // together they consume all 4096 global buckets (counts at &d_indexesA[0]
            // and &d_indexesA[2048]). Chunked mode skips straight to the join:
            // its per-pass r2ab ran in the seed pipeline above.
            if (!chunked) {
                check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B r2");
                static const bool b2trim = [] {
                    const char *e = getenv("C29_B2TRIM");
                    return !(e && strcmp(e, "0") == 0);   // default ON
                }();
                if (r_mp_k > 1 && b2trim)   // C29_SEED_TWIN (P3): split-half knob
                {
                    // Per-pass windowed
                    // r2ab over the A-space quarters. Row-aligned seed windows put
                    // each A-bucket's full edge set in exactly one pass, so the
                    // bucket-local filter outcome equals whole-buffer round 0.
                    // Destination counters (d_indexesB) accumulate across passes,
                    // the memset above runs once per graph, never per pass.
                    // Hazard: r2b's dest (B-half0 =
                    // d_bufferB - B_bytes) overlaps r2a's source (A-space
                    // q2/q3) by ~1.37 GB. Full-range is safe because r2a runs
                    // first; the per-pass loop interleaved r2b(pass0) before
                    // r2a(pass1), corrupting r2a's input and yielding
                    // 0 cycles. Reorder: every r2a launch completes before any
                    // r2b launch. Empty windows are skipped (same net effect
                    // as the all-blocks-return early exit).
                    for (int p = 0; p < r_mp_k; p++)
                    {
                        const int b0 = (p * 64 / r_mp_k) * 64;
                        const int b1 = ((p + 1) * 64 / r_mp_k) * 64;
                        const int gA0 = b0 > 2048 ? b0 - 2048 : 0;
                        const int gA1 = b1 > 2048 ? (b1 - 2048 < 2048 ? b1 - 2048 : 2048) : 0;
                        const int a0 = gA0 < gA1 ? gA0 : 0, a1 = gA0 < gA1 ? gA1 : 0;
                        if (a1 > a0)
                            FR("r2a", r_wa_mask, 2048, (const uint2 *)(d_buffer + quarter_bytes * 2), (uint2 *)d_bufferB, (int *)d_indexesA + 2048, (int *)d_indexesB + 4096, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, a0, a1);
                    }
                    for (int p = 0; p < r_mp_k; p++)
                    {
                        const int b0 = (p * 64 / r_mp_k) * 64;
                        const int b1 = ((p + 1) * 64 / r_mp_k) * 64;
                        const int bB0 = b0 < 2048 ? b0 : 2048;
                        const int bB1 = b1 < 2048 ? b1 : 2048;
                        const int c0 = bB0 < bB1 ? bB0 : 0, c1 = bB0 < bB1 ? bB1 : 0;
                        if (c1 > c0)
                            FR("r2b", r_wa_mask, 2048, (const uint2 *)d_buffer, (uint2 *)(d_bufferB - B_bytes), (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, c0, c1);
                    }
                }
                else
                {
                // C29_SOA=1: r2a/r2b stay AoS-read (seed A-space
                // quarters) but scatter SoA into the split B images
                // (x-array at the image base, y at +B_bytes/2, the region
                // split; caps/counters unchanged).
                if (soa_on()) {
                    const int r0o = r0_oracle_val();
                    p81_RoundW4_soa<<<2048, 512, 0, stream>>>((const uint2 *)(d_buffer + quarter_bytes * 2), b1X, b1Y, (int *)d_indexesA + 2048, (int *)d_indexesB + 4096, DUCK_EDGES_A, DUCK_EDGES_B / 2, r_zs, 0, 2147483647, r0o);
                    p81_RoundW4_soa<<<2048, 512, 0, stream>>>((const uint2 *)d_buffer, b0X, b0Y, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_A, DUCK_EDGES_B / 2, r_zs, 0, 2147483647, r0o);
                } else {
                // default path: thread the per-site census table +
                // degmode (0 unless C29_DEGTABLE armed; r2b uses the second
                // 32 MiB region, the kernel indexes its own 2048 buckets).
                FR("r2a", r_wa_mask, 2048, (const uint2 *)(d_buffer + quarter_bytes * 2), (uint2 *)d_bufferB, (int *)d_indexesA + 2048, (int *)d_indexesB + 4096, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, 0, 2147483647, d_degtable, dt_state);
                FR("r2b", r_wa_mask, 2048, (const uint2 *)d_buffer, (uint2 *)(d_bufferB - B_bytes), (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_A, DUCK_EDGES_B / 2, stream, r_zs, 0, 2147483647, d_degtable + (size_t)2048 * 4096, dt_state);
                }
                }
            if (stage_timing) check(cudaEventRecord(ev_stage[2], stream), "ev r2ab");
        dbg_idx("post-r2ab", d_indexesA, d_indexesB, stream);
        // Dump the r2ab destination counter array so
        // the windowed vs full-range distributions can be diffed per bucket.
        if (env_set("C29_B2_DUMP")) {
            static uint32_t h_b2[8192];
            check(cudaMemcpyAsync(h_b2, d_indexesB, sizeof(h_b2), cudaMemcpyDeviceToHost, stream), "b2dump");
            check(cudaStreamSynchronize(stream), "b2dump sync");
            printf("{\"type\":\"b2dest\",\"nonce\":%llu,\"cnt\":[", (unsigned long long)nonce);
            for (int i = 0; i < 8192; i++) printf("%u%s", h_b2[i], i + 1 < 8192 ? "," : "");
            printf("]}\n");
            fflush(stdout);
        }
        // S2: post-r2ab, the two B images @ cap DUCK_EDGES_B/2,
        // counts indexesB[0..8192) (image-0 then image-1).
        if (soa_on())
            p81_parity_dump_soa(stream, (unsigned long long)nonce, "S2", (unsigned)(DUCK_EDGES_B / 2), (const void *)b0X, (const void *)b0Y, (const unsigned *)d_indexesB, 4096, (const void *)b1X, (const void *)b1Y, (const unsigned *)(d_indexesB + 4096), 4096);
        else
        p81_parity_dump(stream, (unsigned long long)nonce, "S2", (unsigned)(DUCK_EDGES_B / 2), (const void *)(d_bufferB - B_bytes), (const unsigned *)d_indexesB, 4096, (const void *)d_bufferB, (const unsigned *)(d_indexesB + 4096), 4096);
        }   // !chunked: skip the static r2ab stage (ran per pass above)
            // [surv] r2ab boundary (baseline path): live dst = d_indexesB,
            // per-bucket cap DUCK_EDGES_B / 2.
            r_sprev = surv_stage(1, r_sprev, stream, d_indexesB, 8192, (uint32_t)(DUCK_EDGES_B / 2));

            // Join the two B-halves back into A-space [0 .. ).
            if (!r_selfzero)   // else r2a/r2b already zeroed d_indexesA[0..4096)
                check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A join");
            // join dst: aDown (static: == d_buffer; chunked: cap-sized A region)
            // The clean-room join is the only join arm.
            // C29_SOA=1: the join reads the W4 SoA B images and
            // scatters SoA into aDown (counts unchanged).
            if (soa_on())
                p81_Round_J_soa<<<4096, 512, 0, stream>>>(b0X, b0Y, b1X, b1Y, adX, adY, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, r_zs);
            else {
            // C29_DUMP_IT: class-103/104 = the INLINE-HEAD JOIN INPUTS
            // (the two B-half images, counts d_indexesB[0..4096)/[4096..8192),
            // per-half cap DUCK_EDGES_B/2). Diagnostic only, env-gated, one dump
            // per class per process. Braces: the SoA arm (C29_SOA=1, non-default)
            // must stay untouched (the F1 dangling-else rule).
            it_dump_class(103, (const void *)(d_bufferB - B_bytes),
                          (const uint32_t *)d_indexesB, DUCK_EDGES_B / 2, stream);
            it_dump_class(104, (const void *)d_bufferB,
                          (const uint32_t *)(d_indexesB + 4096), DUCK_EDGES_B / 2, stream);
            p81_Round_J<<<4096, 512, 0, stream>>>((const uint2 *)(d_bufferB - B_bytes), (const uint2 *)d_bufferB, (uint2 *)aDown, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, r_zs);
            }
            probe("join", aDown, 0, 4096);
            probe("join", d_bufferB - B_bytes, 0, 2048);
            probe("join", d_bufferB, 0, 2048);
            // S3: post-join A, aDown prefix, counts
            // indexesA[0..4096), cap DUCK_EDGES_B/2.
            if (soa_on())
                p81_parity_dump_soa(stream, (unsigned long long)nonce, "S3", (unsigned)(DUCK_EDGES_B / 2), (const void *)adX, (const void *)adY, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, nullptr, 0);
            else
            p81_parity_dump(stream, (unsigned long long)nonce, "S3", (unsigned)(DUCK_EDGES_B / 2), (const void *)aDown, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0);
            if (stage_timing) check(cudaEventRecord(ev_stage[3], stream), "ev join");
        dbg_idx("post-join", d_indexesA, d_indexesB, stream);
            // C29_DUMP_IT: dump class-000 input (r1) for replay
            // diffing. Diagnostic only, env-gated, one dump per class per process.
            it_dump_class(0, (const void *)aDown, (const uint32_t *)d_indexesA,
                          DUCK_EDGES_B / 2, stream);
            // [surv] join boundary (baseline path): live dst = d_indexesA,
            r_sprev = surv_stage(2, r_sprev, stream, d_indexesA, 4096, (uint32_t)(DUCK_EDGES_B / 2));

            // Initial rounds.
            if (!r_selfzero)   // else the join already zeroed both image counts
                check(cudaMemsetAsync(d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset B r1");
            if (p83_on()) {
                // adapt the join's 8-B A image (aDown) to the
                // 6-B split arrays (counts untouched), then the carried-key
                // r1/r2. rounds_tail's p83 branch consumes set 0 (the r2
                // output) exactly like the coupler head.
                p83_enter(stream, (const uint2 *)aDown, (const uint32_t *)d_indexesA, DUCK_EDGES_B / 2);
                FR6("r1", 0, 1, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
                p83_parity_dump(stream, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2),
                                p83_w[1], p83_h[1], d_indexesB, 4096);
                if (!r_selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                    check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A r1");
                FR6("r2", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
                p83_parity_dump(stream, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2),
                                p83_w[0], p83_h[0], d_indexesA, 4096);
            } else if (p84_on()) {
                // r1 is the 8->6 boundary converter (the join's
                // 8-B A image -> set 1), r2 the first 6-B round (set 1 -> set
                // 0). Join, both B images and every count stay untouched, so
                // the S2/S3/S4a/S4b records and [surv] read identically.
                p84_r1_8to6("r1", (const uint2 *)aDown, 0, d_indexesA, d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
                p84_parity_dump(stream, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2),
                                p84_w(1), p84_h(1), d_indexesB, 4096);
                if (!r_selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                    check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A r1");
                p84_FR6("r2", 1, 0, d_indexesB, d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
                p84_parity_dump(stream, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2),
                                p84_w(0), p84_h(0), d_indexesA, 4096);
            } else {
            // C29_SOA=1: r1/r2 run the fully-SoA WA round
            // (x-dense census, x+y pass-2, SoA scatter, counts/caps/filter
            // unchanged).
            if (soa_on()) {
                p81_RoundWA_soa<<<4096, 512, 0, stream>>>(adX, adY, b1X, b1Y, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, r_zs, 0, 2147483647);
            } else {
            FR("r1", r_wa_mask, 4096, (const uint2 *)aDown, (uint2 *)d_bufferB, (int *)d_indexesA, (int *)d_indexesB, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
            }
            // env-gated (C29_DBG_IDX) per-round volume probe, r2's
            // measured input = r1's output sum. No-op in production runs.
            dbg_idx("post-r1", d_indexesA, d_indexesB, stream);
            // S4a: r1 out, B image @ cap DUCK_EDGES_B/2,
            // counts indexesB[0..4096).
            if (soa_on())
                p81_parity_dump_soa(stream, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2), (const void *)b1X, (const void *)b1Y, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, nullptr, 0);
            else
            p81_parity_dump(stream, (unsigned long long)nonce, "S4a", (unsigned)(DUCK_EDGES_B / 2), (const void *)d_bufferB, (const unsigned *)d_indexesB, 4096, nullptr, nullptr, 0);
            if (!r_selfzero)   // else r1 already zeroed d_indexesA[0..4096)
                check(cudaMemsetAsync(d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), stream), "memset A r1");
            if (soa_on()) {
                p81_RoundWA_soa<<<4096, 512, 0, stream>>>(b1X, b1Y, adX, adY, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, r_zs, 0, 2147483647);
            } else {
            // C29_DUMP_IT: class-001 input (r2 = r1 out, B image).
            it_dump_class(1, (const void *)d_bufferB, (const uint32_t *)d_indexesB,
                          DUCK_EDGES_B / 2, stream);
            FR("r2", r_wa_mask, 4096, (const uint2 *)d_bufferB, (uint2 *)aDown, (int *)d_indexesB, (int *)d_indexesA, DUCK_EDGES_B / 2, DUCK_EDGES_B / 2, stream, r_zs);
            }
            // env-gated per-round volume probe, r3's measured input.
            dbg_idx("post-r2", d_indexesA, d_indexesB, stream);
            // S4b: r2 out, A image @ cap DUCK_EDGES_B/2,
            // counts indexesA[0..4096).
            if (soa_on())
                p81_parity_dump_soa(stream, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2), (const void *)adX, (const void *)adY, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, nullptr, 0);
            else
            p81_parity_dump(stream, (unsigned long long)nonce, "S4b", (unsigned)(DUCK_EDGES_B / 2), (const void *)aDown, (const unsigned *)d_indexesA, 4096, nullptr, nullptr, 0);
            }
        }
        }   // closes the launch_rest if (!g_coupler) (the pre-P3 C29_COUPLER else branch)

        // The common r3/trim/tail block is factored into
        // rounds_tail() so the C29_ROUNDS_GRAPH capture can record the same
        // op sequence both arms run inline (byte-identical refactor). Skipped
        // only when the graph replay already executed it (r_graph_ran).
        if (!r_graph_ran)
            rounds_tail(stream, nonce, ntrims, r_wa_mask, r_zs, r_selfzero, r_sprev);

        // DEGTABLE boundary: the snapshot graph's rounds are done,
        // every later graph D2D-restores the bank instead of re-running the
        // census pass (the seed replay has already restored the image + counts
        // the snapshot was taken over).
        if (dt_state == 1) {
            dt_state = 2;
            fprintf(stderr, "[degtable] snapshot graph complete; replay engages next graph\n");
        }

        if (!ev_launch) { cudaEventCreate(&ev_launch); cudaEventCreate(&ev_done); }
        check(cudaEventRecord(ev_done, stream), "event done");
        // Enqueue this graph's count D2H + readback event
        // right behind the tail, so the pipelined loop can walk the previous
        // graph while the GPU drains this one. Stream-ordered after every
        // kernel above. The k=1 path never enqueues this (contexts_on false):
        // the reference arm stays byte-identical.
        if (contexts_on) {
            check(cudaMemcpyAsync(h_count_pinned, d_indexesA, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream), "count d2h async");
            check(cudaEventRecord(ev_count_done, stream), "ev count done");
        }
        pending_nonce = nonce;
    }

    // Sync the in-flight trim and bring its edges back to the host.
    int32_t finish_trim(std::vector<uint64_t> &out_edges) {
        auto ts0 = std::chrono::steady_clock::now();
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
        auto ts1 = std::chrono::steady_clock::now();
        t_trim_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        if (stage_timing)
            st_sync_stream_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        // GPU-side duration of the trim work (events recorded on the stream),
        // independent of when the host happened to call sync.
        if (ev_launch) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev_launch, ev_done);
            t_gpu_trim_ms += ms;
            last_gpu_ms = ms;
        }

        // Per-stage exclusive GPU times (C29_STAGE_TIMING=1). Events were all
        // recorded on the stream before this sync, so deltas are valid here.
        if (stage_timing) stage_accumulate();

        uint32_t count = 0;
        auto tm0 = std::chrono::steady_clock::now();
        check(cudaMemcpy(&count, d_indexesA, sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy count");
        auto tm1 = std::chrono::steady_clock::now();
        if (count > MAX_TRIMMED) {
            fprintf(stderr, "warning: trimmed edge count %u exceeds cap %d\n", count, MAX_TRIMMED);
            count = MAX_TRIMMED;
        }
        check(cudaMemcpy(h_edges_pinned, aDown, (size_t)count * 8, cudaMemcpyDeviceToHost), "copy edges");
        auto tm2 = std::chrono::steady_clock::now();
        // Per-sync-point blocked ms (measurement only). The stream
        // sync above (ts0->ts1) and these two sync D2H memcpys are the only
        // host-blocking calls in the steady loop; the recover() path and the
        // RecoveryWorker have their own syncs but only run on candidate cycles.
        if (stage_timing) {
            st_sync_mcpy_count_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            st_sync_mcpy_edges_ms = std::chrono::duration<double, std::milli>(tm2 - tm1).count();
        }
        auto ts2 = tm2;
        t_copy_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        double diag_sync_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        double diag_copy_ms = std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        finish_parse(count, out_edges, diag_sync_ms, diag_copy_ms);
        return (int32_t)out_edges.size();
    }

    // Per-graph stage-timing accumulation. finish_trim (k=1)
    // and the k=2 pipelined readback both call this once per graph, after all
    // of the graph's stage events have completed on the stream.
    void stage_accumulate() {
        if (!stage_timing) return;
        st_gpu_ms = 0;   // per-graph capture: this graph's stage sum
        for (int i = 0; i < 6; i++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev_stage[i], ev_stage[i + 1]);
            if (i == 0 && twin_role) {
                // C29_SEED_TWIN stage attribution: the fused seed
                // kernel's wall is credited HALF to each graph of the pair
                // (per-graph stage averages stay
                // directly comparable to the solo arm; the pair's total is
                // exact, the two half-credits sum to the twin wall).
                // Role 1 (the ctx whose stream RAN the twin launch) measures
                // the twin seedA wall via the dedicated ev_twin_seed event
                // (memsets + twin kernel) and publishes it via
                // s_twin_seedA_ms; its raw stage[0] delta counts both
                // graphs' seedA plus its own seedB, so half the twin wall is
                // subtracted. Role 2's ev_stage[0] was recorded AFTER the
                // twin-seed + serialize waits, so its raw seed stage is its
                // seedB only, half the twin wall is added. Role 1's
                // accumulate always runs first (its graph is read back one
                // iteration before its partner's).
                if (twin_role == 1) {
                    float t = 0;
                    if (ev_twin_seed && cudaEventElapsedTime(&t, ev_stage[0], ev_twin_seed) == cudaSuccess)
                        s_twin_seedA_ms = (double)t;
                    ms -= (float)(s_twin_seedA_ms * 0.5);
                    fprintf(stderr, "[seedtwin] fused seedA wall: %.1f ms (memsets + twin kernel, TWO graphs)\n", s_twin_seedA_ms);
                } else {
                    ms += (float)(s_twin_seedA_ms * 0.5);
                }
            }
            st_sum[i] += ms;
            st_gpu_ms += ms;
        }
        twin_role = 0;   // consumed
        st_n++;
        if (st_n % 32 == 0) {
            fprintf(stderr, "[stage] avg per graph over %d: seed=%.1f r2ab=%.1f join=%.1f init=%.1f trim(ntrims=%d)=%.1f tail=%.1f ms\n",
                    st_n, st_sum[0]/st_n, st_sum[1]/st_n, st_sum[2]/st_n,
                    st_sum[3]/st_n, ntrims_last, st_sum[4]/st_n, st_sum[5]/st_n);
        }
    }

    // Pipelined readback of one completed graph. Blocks
    // only on this context's own events (never the whole stream, never the
    // other context); the edges D2H is enqueued on this context's stream once
    // the count arrives. Event/stat accounting mirrors finish_trim exactly.
    // Returns the trimmed edge count; out_edges gets the parsed edge list.
    uint32_t readback(std::vector<uint64_t> &out_edges) {
        auto ts0 = std::chrono::steady_clock::now();
        check(cudaEventSynchronize(ev_count_done), "ctx count wait");
        auto ts_count = std::chrono::steady_clock::now();
        uint32_t count = *h_count_pinned;
        if (count > MAX_TRIMMED) {
            fprintf(stderr, "warning: trimmed edge count %u exceeds cap %d\n", count, MAX_TRIMMED);
            count = MAX_TRIMMED;
        }
        check(cudaMemcpyAsync(h_edges_pinned, aDown, (size_t)count * 8,
                              cudaMemcpyDeviceToHost, stream), "edges d2h async");
        check(cudaEventRecord(ev_rb_done, stream), "ev rb done");
        check(cudaEventSynchronize(ev_rb_done), "ctx rb wait");
        auto ts1 = std::chrono::steady_clock::now();
        if (stage_timing) {
            // Gate-sync capture for the k=2 path: count wait, then the rb wait
            // (the edges D2H itself is async, its device time is inside the
            // rb wait when the GPU is otherwise idle, overlapped otherwise).
            st_sync_stream_ms = std::chrono::duration<double, std::milli>(ts_count - ts0).count();
            st_sync_mcpy_count_ms = 0.0;
            st_sync_mcpy_edges_ms = std::chrono::duration<double, std::milli>(ts1 - ts_count).count();
        }
        if (ev_launch) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev_launch, ev_done);
            t_gpu_trim_ms += ms;
            last_gpu_ms = ms;
        }
        if (stage_timing) stage_accumulate();
        finish_parse(count, out_edges,
                     std::chrono::duration<double, std::milli>(ts1 - ts0).count(), 0.0);
        return count;
    }

    // Split readback for the W>=2 walk-worker path.
    // readback_begin runs on the MAIN thread right before the walk item is
    // handed off: it waits for the count D2H (already enqueued at launch
    // time), reads the count, enqueues the edges D2H + rb event, and marks
    // rb_busy. It does not wait for the edges D2H. The W=1 path keeps using
    // readback() above, byte-identical.
    // Caller must hold the handoff (rb_busy == false) for this ctx.
    uint32_t readback_begin() {
        {
            std::unique_lock<std::mutex> lk(rb_mtx);
            rb_cv.wait(lk, [this] { return !rb_busy; });
            rb_busy = true;
        }
        auto ts0 = std::chrono::steady_clock::now();
        check(cudaEventSynchronize(ev_count_done), "ctx count wait");
        auto ts_count = std::chrono::steady_clock::now();
        rb_count_wait_ms =
            std::chrono::duration<double, std::milli>(ts_count - ts0).count();
        uint32_t count = *h_count_pinned;
        if (count > MAX_TRIMMED) {
            fprintf(stderr, "warning: trimmed edge count %u exceeds cap %d\n", count, MAX_TRIMMED);
            count = MAX_TRIMMED;
        }
        check(cudaMemcpyAsync(h_edges_pinned, aDown, (size_t)count * 8,
                              cudaMemcpyDeviceToHost, stream), "edges d2h async");
        check(cudaEventRecord(ev_rb_done, stream), "ev rb done");
        last_begin_count = count;
        return count;
    }

    // readback_end runs on a WALK WORKER: waits for the edges D2H, copies the
    // edges into the caller's vector (releasing the pinned buffer), captures
    // the ctx stats exactly as readback() does, then clears rb_busy.
    uint32_t readback_end(std::vector<uint64_t> &out_edges) {
        auto ts0 = std::chrono::steady_clock::now();
        check(cudaEventSynchronize(ev_rb_done), "ctx rb wait");
        auto ts1 = std::chrono::steady_clock::now();
        const double count_wait = rb_count_wait_ms;   // captured on main
        const double rb_ms =
            std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        if (stage_timing) {
            st_sync_stream_ms = count_wait;
            st_sync_mcpy_count_ms = 0.0;
            st_sync_mcpy_edges_ms = rb_ms;
        }
        if (ev_launch) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev_launch, ev_done);
            t_gpu_trim_ms += ms;
            last_gpu_ms = ms;
        }
        if (stage_timing) stage_accumulate();
        uint32_t count = 0;
        {
            // Copy under the rb lock's scope: finish_parse reads
            // h_edges_pinned; the pinned buffer is free once this returns.
            // finish_parse itself needs no lock (ctx-local, this ctx's next
            // begin cannot run until rb_busy clears below).
            std::unique_lock<std::mutex> lk(rb_mtx);
            // Handoff still held here (rb_busy==true until it clears below),
            // so h_edges_pinned still holds THIS graph's edges and no new
            // begin can race the copy.
            count = last_begin_count;
            finish_parse(count, out_edges, count_wait, rb_ms);
            rb_busy = false;
        }
        rb_cv.notify_all();
        return count;
    }
    uint32_t last_begin_count = 0;   // set by readback_begin, consumed by readback_end

    // Shared count->edges parse/log tail: identical behavior on
    // the k=1 finish_trim path and the k=2 pipelined readback, so stats,
    // nedges/surv logging and core dumps cannot drift between the two
    // paths. diag_* feed the first-8 [diag]
    // line; pass <0 to skip it (not measured on this path).
    void finish_parse(uint32_t count_in, std::vector<uint64_t> &out_edges,
                      double diag_sync_ms = -1.0, double diag_copy_ms = -1.0) {
        uint32_t count = count_in;
        if (count > MAX_TRIMMED) count = MAX_TRIMMED;   // defensive: caller already warned+capped
        n_solved++;

        out_edges.clear();
        out_edges.reserve(count);
        for (uint32_t i = 0; i < count; i++) {
            uint32_t u = (uint32_t)h_edges_pinned[2 * i];
            uint32_t v = (uint32_t)h_edges_pinned[2 * i + 1];
            if (u == 0 && v == 0) continue;
            out_edges.push_back(((uint64_t)v << 32) | u);
        }
        sum_nedges += count;
        if (count > max_nedges) max_nedges = count;
        // Per-nonce edge-count log (machine-readable, one line per nonce;
        // kept for cross-layout diffing).
        if (getenv("C29_NEDGES_LOG")) {
            printf("{\"type\":\"nedges\",\"layout\":\"baseline\",\"nonce\":%llu,\"nedges\":%u}\n",
                   (unsigned long long)pending_nonce, count);
            fflush(stdout);
        }
        // [surv] JSON dump (C29_SURV_LOG=1): one line per graph with the
        // per-stage survival chain threaded through launch_trim's sprev
        // edges in/out at each boundary, overflow-dropped edges above the
        // stage's per-bucket cap, and max bucket fill. This is the planner's
        // input (survival fractions + overflow counts).
        if (surv_on()) {
            printf("{\"type\":\"surv\",\"nonce\":%llu,\"nedges\":%u,\"stages\":[",
                   (unsigned long long)pending_nonce, count);
            for (int i = 0; i < 6; i++) {
                const StageSurv &s = surv[i];
                printf("%s{\"id\":%d,\"in\":%llu,\"out\":%llu,\"over\":%llu,\"maxbkt\":%u,\"nbkts\":%d}",
                       i ? "," : "", i,
                       (unsigned long long)s.in, (unsigned long long)s.out,
                       (unsigned long long)s.over, s.maxbkt, s.nbkts);
            }
            printf("]}\n");
            fflush(stdout);
        }
        if (n_solved <= 8 && diag_sync_ms >= 0) {
            printf("  [diag] nonce %llu: nedges=%u trim=%.1fms copy=%.1fms\n",
                   (unsigned long long)pending_nonce, count, diag_sync_ms, diag_copy_ms);
        }

        // C29_DUMP_CORE=<dir> writes each graph's trimmed
        // core, the exact edge list set_edges() receives, to <dir>/core_<nonce>.bin
        // (u32 count, then packed u64 edges v<<32|u). C29_DUMP_CORE_N caps how many
        // graphs are dumped. Diagnostic only; default off = byte-identical path.
        if (dump_core_dir) {
            static int dump_n = 0;
            const char *en = getenv("C29_DUMP_CORE_N");
            int cap = en ? atoi(en) : INT_MAX;
            if (dump_n < cap) {
                char fn[512];
                snprintf(fn, sizeof(fn), "%s/core_%llu.bin", dump_core_dir,
                         (unsigned long long)pending_nonce);
                FILE *f = fopen(fn, "wb");
                if (f) {
                    uint32_t n = (uint32_t)out_edges.size();
                    fwrite(&n, sizeof(n), 1, f);
                    fwrite(out_edges.data(), sizeof(uint64_t), n, f);
                    fclose(f);
                    dump_n++;
                } else {
                    fprintf(stderr, "[dumpcore] cannot open %s\n", fn);
                }
            }
        }
    }

    // Recover edge indices for a candidate cycle's packed edges via GPU scan.
    bool recover(uint64_t nonce, const uint8_t mining_hash[32],
                 const CycleFinder::Solution &sol, std::vector<uint32_t> *out_nonces) {
        tari_siphash_keys keys;
        tari_c29_derive_keys(nonce, mining_hash, &keys);

        // Constant upload (the helper lives in the TU that owns the constant).
        // The p81 clean-room trio is the only recovery arm.
        // This also fixes the upload race: the
        // blocking recovery_set lands on the default stream, which
        // this Ctx cudaStreamNonBlocking stream does not synchronize with,
        // sol.packed is pageable host memory, so the copy may still be in
        // flight when the kernel launches (the same race class that produced
        // misses on the worker path). The async helper uploads on THIS
        // stream, ordered before the memset/kernel below.
        recovery_p81_banner();
        check(p81_recovery_set_async(sol.packed, stream), "recovery_set_async");
        // Unresolved slots are left untouched by the kernel; memset so they read -1.
        check(cudaMemsetAsync(d_indexesB, 0xFF, TARI_C29_PROOFSIZE * sizeof(int32_t), stream), "memset B recov");

        // Contiguous per-thread chunking over all 2^29 edges (not grid-stride
        // Contiguous per-thread chunking over all 2^29 edges (not grid-stride):
        // 1024 blocks x 512 threads = 1024 edges per thread, last thread
        // absorbs any remainder.
        p81_Recovery<<<1024, 512, 0, stream>>>(keys.k0, keys.k1, keys.k2, keys.k3, (int *)d_indexesB);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        std::vector<int32_t> h_idx(TARI_C29_PROOFSIZE, -1);
        check(cudaMemcpy(h_idx.data(), d_indexesB, TARI_C29_PROOFSIZE * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy recov");
        out_nonces->clear();
        for (int i = 0; i < TARI_C29_PROOFSIZE; i++) {
            if (h_idx[i] < 0) return false;   // unresolved slot -> candidate invalid
            out_nonces->push_back((uint32_t)h_idx[i]);
        }
        return true;
    }

    // ---- C29_SEED_TWIN: fused two-graph seed launch -------------------------
    // One p81_Seed2A_v2_twin launch computes both graphs' pass-A stages on
    // A's stream (A = this iteration's cur ctx; B = the partner ctx that runs
    // graph r+1's launch_rest next iteration). The seed kernel is
    // LATENCY-BOUND (a second co-resident seed costs
    // ~nothing), so fusing halves the seed wall per graph. Outputs are
    // byte-identical to two solo launches: same keys, same destinations
    // (each ctx's own Mid staging + own slice counters), same per-block
    // chunk geometry (the twin kernel replicates the solo launch per half).
    // Safety: the k=2 loop enqueues A's stream behind B's ev_done
    // (serialize_gpu), so B's buffers are quiescent when the memsets + the
    // twin kernel run; B's launch_rest next iteration waits the twin seed
    // event (and the serialize chain), closing the cross-stream ordering.
    // The twin only replaces the seed stage, everything from the S0 dump
    // on runs per-graph via launch_rest on each ctx's own stream (rounds
    // are DRAM-bound: full co-run is worse, which is why only the
    // seed is fused).
    static void launch_seed_twin(Ctx &A, Ctx &B, uint64_t nonceA, const uint8_t hashA[32],
                                 uint64_t nonceB, const uint8_t hashB[32]) {
        A.twin_role = 1;   // this ctx's stream carries the fused launch
        B.twin_role = 2;   // partner graph (seed already computed)
        A.s_probe_nonce = nonceA;
        tari_siphash_keys kA, kB;
        tari_c29_derive_keys(nonceA, hashA, &kA);
        tari_c29_derive_keys(nonceB, hashB, &kB);   // each graph's OWN keys: different jobs/mining hashes are fine
        // both graphs' seed staging counters zeroed here, on A's stream,
        // before the twin kernel (B's launch_rest never memsets: its seed
        // stage is this fused launch). Ordering: B's buffers are idle, and its
        // A's stream waits B's ev_done via serialize_gpu.
        A.check(cudaMemsetAsync(A.d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), A.stream), "memset A");
        A.check(cudaMemsetAsync(A.d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), A.stream), "memset B");
        A.check(cudaMemsetAsync(B.d_indexesA, 0, INDEX_SIZE * 2 * sizeof(uint32_t), A.stream), "memset A twin");
        A.check(cudaMemsetAsync(B.d_indexesB, 0, INDEX_SIZE * 2 * sizeof(uint32_t), A.stream), "memset B twin");
        if (!A.ev_launch) { cudaEventCreate(&A.ev_launch); cudaEventCreate(&A.ev_done); }
        A.check(cudaEventRecord(A.ev_launch, A.stream), "event launch");
        if (A.stage_timing) {
            for (int i = 0; i < 7; i++) if (!A.ev_stage[i]) cudaEventCreate(&A.ev_stage[i]);
            A.check(cudaEventRecord(A.ev_stage[0], A.stream), "ev stage start");
            if (!A.ev_twin_seed) cudaEventCreate(&A.ev_twin_seed);
        }
        // One-shot mode banners for the twin arm (the solo statics in
        // launch_seed_stage never fire when every graph pairs; same facts,
        // twin pins the plain k=1 seedv2 geometry by eligibility).
        static bool printed = false;
        if (!printed) {
            printed = true;
            fprintf(stderr, "[seedtwin] fused twin seed active: seedv2 grid=%d (twin launches %d blocks), "
                            "window [0,4096), multipass k=1, roundsv2=0, selfzero=%d\n",
                    seedv2_grid_val(), 2 * seedv2_grid_val(), (int)env_set("C29_SELFZERO"));
        }
        const int grid = seedv2_grid_val();
        p81_Seed2A_v2_twin<<<2 * grid, 128, 0, A.stream>>>(
            kA.k0, kA.k1, kA.k2, kA.k3, (ulonglong4 *)A.d_bufferMid, (int *)A.d_indexesB,
            kB.k0, kB.k1, kB.k2, kB.k3, (ulonglong4 *)B.d_bufferMid, (int *)B.d_indexesB,
            0, 4096, grid);
        // ev_seed_twin (static, timing-enabled): orders B's stream behind the
        // fused seed AND (under stage timing) bounds the twin seedA wall for
        // the half/half per-graph attribution in stage_accumulate.
        A.check(cudaEventRecord(ev_seed_twin(), A.stream), "ev seed twin");
        if (A.stage_timing)
            A.check(cudaEventRecord(A.ev_twin_seed, A.stream), "ev twin seed");
        A.probe("seedA", A.d_bufferMid, 0, 4096);
        // Rest-half knobs for both graphs (launch_rest consumes them):
        A.r_sprev = B.r_sprev = 1ULL << 29;
        B.r_wa_mask = A.r_wa_mask = wa_mask_init();
        B.r_seedv2 = A.r_seedv2 = true;   // eligibility pinned: plain seedv2 arm
        B.r_roundsv2 = A.r_roundsv2 = 0;
        B.r_zs = A.r_zs = env_set("C29_SELFZERO") ? 1 : 0;
        B.r_selfzero = A.r_selfzero = (A.r_zs != 0);
        B.r_mp_k = A.r_mp_k = 1;
        A.r_graph_ran = B.r_graph_ran = false;
    }
    // Process-wide twin seed event (timing-enabled; re-recorded per pair).
    // Safe: pairs are enqueued strictly in loop order by the single driver
    // thread, B's cudaStreamWaitEvent at iteration r+1 always captures the
    // pair instance recorded at iteration r (the next pair's record is
    // enqueued strictly later on the host).
    static cudaEvent_t ev_seed_twin() {
        static cudaEvent_t ev = nullptr;
        if (!ev) cudaEventCreate(&ev);
        return ev;
    }
};

uint8_t *Ctx::s_probe_base = nullptr;
uint64_t Ctx::s_probe_nonce = 0;
double Ctx::s_twin_seedA_ms = 0;   // C29_SEED_TWIN (P3): role 1 -> role 2 credit

// ============================================================================
// main: benchmark-mode solver. Emits the TARI.Miner summary block so it drops
// straight into the edge-case harness (bench/run_bench.sh). In mining mode
// (--target D > 1) it stops at the first cycle meeting target difficulty and
// emits a JSONL line {"type":"cycle","nonce":N,"difficulty":D} for the host.
//   --device N      CUDA device index
//   --stride S      nonce shard stride: mine nonces base + S, base + 2S, ...
//                   (multi-GPU: device k uses --nonce k --stride numGPUs;
//                   shards are disjoint so no work is duplicated)
//   --count M       number of nonces to attempt (default 512)
//   --nonce X       starting nonce (default 0)
//   --mining-hash H 64-hex pre-PoW hash (default: bytes 0..31, same as the
//                    TARI.Miner benchmark default -> directly comparable rates)
//   --ntrims K      trim rounds in the main loop (default: per-arch auto, 25
//                    on sm_89, 35 on sm_120, 50 elsewhere)
//   --target D      stop at first cycle with difficulty >= D (default 1 = report all).
//                   In --shares mode the meaning shifts: D is the pool's SHARE
//                   target (derived from the job's target field) and cycles
//                   below it are skipped instead of emitted, the pool would
//                   reject them as "Invalid share (low diff)".
//   --shares        POOL SHARE MODE: emit valid 42-cycles as JSONL lines and
//                   keep mining forever (never exits on a solution). The
//                   host submits each line to the pool as a share. Implies
//                   unlimited nonce iteration; use with --count 0 semantics.
//   --progress-interval S
//                   every S seconds, emit {"type":"progress","graphs":N} on
//                   stdout (N = cumulative graphs solved this run). The host
//                   uses these deltas as EXACT hashrate data. Default 0 = off
//                   (benchmark runs keep their original single-summary output).
//   --nonce-prefix HEX
//                   POOL NONCE PREFIX: the job's "xn" field, hex bytes that
//                   must equal the nonce's high bytes, or the pool rejects the
//                   share as low-diff. The counter is confined to the free low
//                   bits (e.g. xn=5d26 → nonces 0x5d26_????_????_????).
//   --job-stream    PERSISTENT RE-KEYABLE SOLVER: read jobs
//                   from stdin as JSONL, one line per job:
//                     {"type":"job","seq":U64,"mining_hash":HEX64,"nonce_prefix":HEX}
//                   On a job line the in-flight graph is allowed to finish (its
//                   cycles are still valid shares for that job), then the mining
//                   hash + nonce prefix swap and the nonce counter restarts inside
//                   the new job's prefix space. Every cycle line gains "seq" so
//                   the host maps each share back to its originating job. EOF on
//                   stdin = graceful exit (host teardown). Implies --shares
//                   semantics (never exits on a solution); per-job share targets
//                   are applied host-side, not here. Without this flag every
//                   path is byte-identical to before. See solver/jobstream.h.
// ============================================================================

// C29_SOA=1: the SoA(x,y) split-record prototype converts only the
// default static-layout rounds arm. Any configuration that would route the
// rounds through an unconverted path is a startup error, no silent fallback,
// no banner-and-continue. Chunked layout selection
// (auto-degrade on low VRAM) and coupler auto-enable (cc>=89) are additionally
// checked at runtime in Ctx::init, where those decisions are made.
static void check_soa_gates()
{
    if (!Ctx::soa_on()) return;
    auto soa_err = [](const char *why) {
        fprintf(stderr, "[soa] C29_SOA=1 set but incompatible (%s); the P4b prototype converts only the default static-layout rounds arm; this configuration is not converted; hard exit\n", why);
        exit(1);
    };
    if (Ctx::env_set("C29_MULTIPASS")) soa_err("C29_MULTIPASS (chunked / static multi-pass r2ab)");
    if (Ctx::env_set("C29_ROUNDSV2")) soa_err("C29_ROUNDSV2 (unified-B rounds path)");
    if (Ctx::env_set("C29_ROUNDS_V2")) soa_err("C29_ROUNDS_V2 (WAv2 routing)");
    if (Ctx::env_set("C29_ROUNDS_P83")) soa_err("C29_ROUNDS_P83");
    if (Ctx::env_set("C29_ROUNDS_6B")) soa_err("C29_ROUNDS_6B (p84)");
    if (Ctx::env_set("C29_SEED_TWIN")) soa_err("C29_SEED_TWIN");
    // C29_COUPLER=0 forces the plain path; an
    // explicit OFF must not trip this gate. Auto-enable (cc>=89) is caught
    // at runtime in Ctx::init (see the coupler on && soa_on() hard error).
    {
        const char *cv = getenv("C29_COUPLER");
        if (cv && *cv && strcmp(cv, "0") != 0) soa_err("C29_COUPLER front-end");
    }
    if (Ctx::env_set("C29_WA") || Ctx::env_set("C29_WA4"))
        soa_err("C29_WA/C29_WA4 non-default scatter-site selection");
}

int main(int argc, char **argv) {
    // Fail fast on unconverted C29_SOA configurations.
    check_soa_gates();

    int device = 0, count = 512, ntrims = -1;   // -1 = auto-select per arch (below)
    bool ntrims_explicit = false;               // --ntrims given (any value, incl. -1 = auto)
    bool ntrims_pinned = false;                 // --ntrims given with a concrete value: always wins
    uint64_t stride = 1;   // nonce shard stride (multi-GPU: stride = numGPUs)
    bool skip_recovery = false;   // benchmark: isolate trim throughput (no recovery kernels)
    bool shares_mode = false;     // pool share mode: emit JSONL for EVERY valid cycle, never exit
    bool job_stream = false;      // --job-stream: persistent re-keyable solver (jobs over stdin)
    uint64_t start_nonce = 0, target_diff = 1;   // 1 = benchmark mode (report all cycles)
    // Pool nonce-prefix constraint (job "xn" field): the pool only accepts
    // nonces whose high bytes equal xn, every other share is rejected as
    // "low diff". base has the prefix in its top bits, mask selects the free
    // low bits; mined nonce = base | ((shard + r*stride) & mask). Default
    // (0, ~0) = no constraint, exactly the earlier behavior.
    uint64_t nonce_base = 0, nonce_mask = ~0ULL;
    double progress_interval_s = 0;   // >0: emit {"type":"progress","graphs":N} every S seconds
    uint8_t mining_hash[32];
    for (int i = 0; i < 32; i++) mining_hash[i] = (uint8_t)i;   // deterministic default

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--count") && i + 1 < argc) count = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i + 1 < argc) stride = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--nonce") && i + 1 < argc) start_nonce = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--ntrims") && i + 1 < argc) { ntrims = atoi(argv[++i]); ntrims_explicit = true; ntrims_pinned = (ntrims >= 0); }
        else if (!strcmp(argv[i], "--skip-recovery")) skip_recovery = true;
        else if (!strcmp(argv[i], "--shares")) shares_mode = true;
        else if (!strcmp(argv[i], "--job-stream")) job_stream = true;
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) target_diff = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--progress-interval") && i + 1 < argc) progress_interval_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--nonce-prefix") && i + 1 < argc) {
            // Pool job "xn" field: hex bytes that must equal the nonce's high
            // bytes. "5d26" → base=0x5d26_0000_0000_0000, mask=0x0000_FFFF_FFFF_FFFF.
            const char *xn = argv[++i];
            if (!parse_nonce_prefix(xn, nonce_base, nonce_mask)) { fprintf(stderr, "bad --nonce-prefix '%s'\n", xn); return 2; }
        } else if (!strcmp(argv[i], "--mining-hash") && i + 1 < argc) {
            // parse_hex32 returns true on success; bail only when it FAILS.
            if (parse_hex32(argv[++i], mining_hash) == false) { fprintf(stderr, "bad --mining-hash\n"); return 2; }
        } else {
            printf("usage: %s [--device N] [--count M] [--nonce X] [--stride S] [--ntrims K] [--target D] [--shares] [--job-stream] [--progress-interval S] [--nonce-prefix HEX] [--mining-hash HEX64]\n", argv[0]);
            return 2;
        }
    }

    if (stride == 0) { fprintf(stderr, "--stride must be >= 1\n"); return 2; }

    // --job-stream implies share semantics: never exit on a cycle, jobs keep
    // coming over stdin for the life of the session. (Also makes the V3 branch
    // below reject the combination with its existing clear error.)
    if (job_stream) shares_mode = true;

    bool mining_mode = target_diff > 1;

    cudaSetDevice(device);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) { fprintf(stderr, "no CUDA device %d\n", device); return 1; }
    // Per-arch optimal trim depth. Curve is flat across 25..50 on both
    // archs and cliffs hard below
    // ~25 (survivor explosion -> CPU-bound walk). Explicit --ntrims still wins.
    if (ntrims < 0) {
        int cc = prop.major * 10 + prop.minor;
        if (job_stream) {
            // Pool mode: trim depth from the per-arch pool measurements.
            // sm_120 has an interior optimum at 35; below that,
            // deeper trimming does not buy the walk back, so the pool and
            // offline tables have converged and this branch is intentionally
            // the same as the offline one below.
            if (cc >= 120) ntrims = 35;      // sm_120 pool: 35, interior peak measured out (p181)
            else ntrims = 30;                // sm_86/sm_89 pool: 30 (sm_89 25 floors it at +0.6 % over 40;
                                             // sm_86 25-vs-30 is inside the noise floor)
        } else {
            if (cc >= 120) ntrims = 35;      // sm_120: peak at 35 (+0.6% vs 50)
            else if (cc >= 89) ntrims = 30;  // sm_89 offline: 30 (+2.3% vs 50, p179 replicated)
            else ntrims = 30;                // sm_86 and below offline: 30 (+1.2% vs 50, p179)
        }
    }

    // ========================================================================
    // Host-CPU classification + weak-host ntrims bump.
    //
    // On CPU-bound hosts the walk dominates the wall, and the trim-depth
    // optimum moves: deeper trimming trades cheap GPU time for
    // SUPERLINEARLY less walk (on a weak host the default trim
    // depth left the walk bound and ran well below TARI's rate; deeper
    // trimming flipped it above). cgroup v2/v1
    // quota decides the class (eff_cpus >= 8 = strong).
    // Explicit --ntrims always wins (ntrims_explicit). Windows/no-cgroup
    // hosts classify strong (reads fail -> unlimited).
    double eff_cpus = -1.0;
    {
        FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");   // cgroup v2
        if (f) {
            char q[32]; unsigned long long p = 0;
            if (fscanf(f, "%31s %llu", q, &p) == 2 && strcmp(q, "max") != 0 && p > 0)
                eff_cpus = atof(q) / (double)p;
            fclose(f);
        }
        if (eff_cpus < 0) {                               // cgroup v1
            FILE *fq = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
            FILE *fp = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
            if (fq && fp) {
                long long q = -1; unsigned long long p = 0;
                if (fscanf(fq, "%lld", &q) == 1 && fscanf(fp, "%llu", &p) == 1 && q > 0 && p > 0)
                    eff_cpus = (double)q / (double)p;
            }
            if (fq) fclose(fq);
            if (fp) fclose(fp);
        }
    }
    const bool host_weak = eff_cpus >= 0 && eff_cpus < 8.0;
    {
        char effbuf[16];
        if (eff_cpus < 0) snprintf(effbuf, sizeof(effbuf), "%s", "unlimited");
        else snprintf(effbuf, sizeof(effbuf), "%.2f", eff_cpus);
        fprintf(stderr, "[hostcpu] class=%s eff_cpus=%s\n", host_weak ? "weak" : "strong", effbuf);
    }
    if (host_weak && !ntrims_pinned && ntrims < 35) {
        fprintf(stderr, "[hostcpu] weak host: auto ntrims %d -> 35 (walk-bound host; a lower "
                                   "count starves the host walk)\n", ntrims);
        ntrims = 35;
    }
    // Runtime adaptive bump (C29_ADAPT_NTRIMS=0 to disable): covers hosts the
    // startup quota misses (per-core slowness, post-start contention). Rolling
    // 32-graph window; fires only when the walk BINDS (walk > 1.05x gpu) and
    // never past 50, on GPU-bound hosts it stays silent forever.
    const bool adapt_off = [] {
        const char *e = getenv("C29_ADAPT_NTRIMS");
        return e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "false") == 0);
    }();
    printf("edge-case C29 solver on %s (%.0f GB, sm_%d%d)\n", prop.name, prop.totalGlobalMem / 1e9, prop.major, prop.minor);

    char mh_hex[65];
    for (int i = 0; i < 32; i++) sprintf(mh_hex + 2 * i, "%02x", mining_hash[i]);
    mh_hex[64] = 0;
    if (!job_stream) {
        printf("mining_hash = %s\n", mh_hex);
    } else {
        // The hash is per-job and arrives over stdin, the placeholder default
        // above would be misleading. apply_job() prints each real one.
        printf("job-stream: waiting for first job on stdin\n");
        fflush(stdout);
    }


// ============================================================================
// P74TrimWorker: the frozen p74 engine (solver/p74/)
// is synchronous on the default stream, so the async boundary for the
// launch(r)/walk(r-1) interleave is a dedicated trim thread: it calls
// p74_trim() for graph r (kernels + survivor D2H) while the main thread
// host-walks graph r-1. Two alternating pinned survivor buffers keep the
// worker's D2H of r disjoint from the main thread's decode of r-1. The
// engine itself is untouched; CUDA work still serializes on the default
// stream, so the GPU schedule and all trim outputs are identical to the
// serial flow, only when the host walks changes (it overlaps the GPU).
// ============================================================================
struct P74TrimWorker {
    p74_ctx *ctx = nullptr;
    int device = 0;
    const uint8_t *mh = nullptr;   // caller-owned, stable for the run
    int nt = 50;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv_req, cv_res;
    bool has_req = false, stop_req = false;
    uint64_t req_nonce = 0;
    uint64_t *req_buf = nullptr;
    int req_slot = 0;
    struct Res { int n = -1; bool done = false; } res[2];

    void start(p74_ctx *c, int dev, const uint8_t *mining_hash, int ntrims) {
        ctx = c; device = dev; mh = mining_hash; nt = ntrims;
        th = std::thread([this] { loop(); });
    }
    // Queue trim(nonce) -> buf (slot 0/1). Never blocks (depth-1 handshake:
    // the main thread only ever has one trim in flight plus the one queued).
    void submit(uint64_t nonce, uint64_t *buf, int slot) {
        {
            std::lock_guard<std::mutex> lk(mu);
            req_nonce = nonce; req_buf = buf; req_slot = slot;
            has_req = true;
        }
        cv_req.notify_one();
    }
    // Block until trim(slot) completed; returns its edge count (-1 = failure).
    int reap(int slot) {
        std::unique_lock<std::mutex> lk(mu);
        cv_res.wait(lk, [this, slot] { return res[slot].done; });
        int n = res[slot].n;
        res[slot].done = false;
        return n;
    }
    // Join the worker (an in-flight trim finishes first; the GPU default
    // stream drains before the caller destroys the p74 context).
    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_req = true;
        }
        cv_req.notify_all();
        if (th.joinable()) th.join();
    }
    void loop() {
        cudaSetDevice(device);   // pin this thread's CUDA context to the device
        for (;;) {
            uint64_t nonce; uint64_t *buf; int slot;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_req.wait(lk, [this] { return has_req || stop_req; });
                if (!has_req) break;   // stop with nothing queued
                nonce = req_nonce; buf = req_buf; slot = req_slot;
                has_req = false;
            }
            int n = p74_trim(ctx, nonce, mh, nt, buf, (uint32_t)MAX_TRIMMED);
            {
                std::lock_guard<std::mutex> lk(mu);
                res[slot].n = n; res[slot].done = true;
            }
            cv_res.notify_all();
        }
    }
};

    // ========================================================================
    // C29_LAYOUT_P74: the ORIGINAL spec-derived
    // C29_LAYOUT_P74: the ORIGINAL spec-derived clean-room trim engine
    // (solver/p74/p74_engine.cu, written from the mechanism notes only, the
    // vendored unit was not read) replaces the trim for this invocation.
    // the production host flow: CycleFinder host walk, RecoveryWorker GPU
    // nonce recovery, clean-room oracle verification, --shares JSONL
    // emission (the gap the V3 arm could not close) and the standard summary
    // block. Same CLI; per-nonce nedges lines are emitted with layout:"p74".
    // (C29_LAYOUT_V3 is not part of this tree.)
    // ========================================================================
    if (getenv("C29_LAYOUT_P74")) {
        if (job_stream) { fprintf(stderr, "C29_LAYOUT_P74: --job-stream not supported\n"); return 2; }
        // This layout's parity records were taken on the ntrims=50 schedule; keep 50 as this
        // layout's default regardless of the per-arch baseline auto-select.
        const int nt74 = ntrims_explicit ? ntrims : 50;

        p74_ctx *p74 = p74_create(device);
        if (!p74) { fprintf(stderr, "failed to init P74 solver (~6.7 GB VRAM)\n"); return 1; }
        uint64_t *h_edges74[2] = {nullptr, nullptr};   // W1: alternating survivor buffers
        for (int b = 0; b < 2; b++)
            if (cudaHostAlloc(&h_edges74[b], (size_t)MAX_TRIMMED * 8, cudaHostAllocDefault) != cudaSuccess) {
                fprintf(stderr, "P74: pinned edge buffer alloc failed\n");
                for (int j = 0; j < b; j++) cudaFreeHost(h_edges74[j]);
                p74_destroy(p74);
                return 1;
            }
        // Production recovery flow: dedicated worker thread + stream, exactly
        // as the baseline loop (recovery scan, sorted 42 edge indices).
        RecoveryWorker recov74;
        recov74.worker_device = device;
        recov74.start();

        // Pipelining: trim(r) runs on a dedicated worker thread while the
        // main thread walks r-1 (frozen engine called as-is; see P74TrimWorker).
        P74TrimWorker trimmer74;
        trimmer74.start(p74, device, mining_hash, nt74);

        uint64_t graphs74 = 0, cycles74 = 0, verify_failures74 = 0;
        auto t074 = std::chrono::steady_clock::now();
        auto last_progress74 = t074;

        // Verify + emit one recovered cycle, same contract as the baseline
        // handle_cycle: sorted proof, clean-room oracle verify, --shares
        // JSONL (never terminal) or the block-found line.
        auto handle74 = [&](uint64_t nonce, std::vector<uint32_t> &nonces) -> bool {
            std::sort(nonces.begin(), nonces.end());
            if (recovery_dump_on()) {
                fprintf(stderr, "RECOVDUMP %llu:", (unsigned long long)nonce);
                for (uint32_t n : nonces) fprintf(stderr, " %u", n);
                fprintf(stderr, "\n");
            }
            int rc = tari_c29_verify(nonce, mining_hash, nonces.data());
            if (rc != TARI_C29_OK) {
                verify_failures74++;
                printf("  nonce %llu: recovered cycle FAILED oracle verify (rc=%d)\n",
                       (unsigned long long)nonce, rc);
                return false;
            }
            uint64_t diff = tari_c29_check(nonce, mining_hash, nonces.data());
            cycles74++;
            if (shares_mode) {
                if (mining_mode && diff < target_diff) return false;   // below share target, keep mining
                uint8_t packed[TARI_C29_PACKED_BYTES];
                tari_c29_pack(nonces.data(), packed);
                char hexbuf[2 * TARI_C29_PACKED_BYTES + 1];
                for (int i = 0; i < TARI_C29_PACKED_BYTES; i++)
                    sprintf(hexbuf + 2 * i, "%02x", packed[i]);
                hexbuf[2 * TARI_C29_PACKED_BYTES] = 0;
                printf("{\"type\":\"cycle\",\"nonce\":%llu,\"difficulty\":%llu,\"pow_data_hex\":\"%s\"}\n",
                       (unsigned long long)nonce, (unsigned long long)diff, hexbuf);
                fflush(stdout);
                return false;   // pool share mode: nothing is terminal
            }
            if (mining_mode && diff >= target_diff) {
                uint8_t packed[TARI_C29_PACKED_BYTES];
                tari_c29_pack(nonces.data(), packed);
                char hexbuf[2 * TARI_C29_PACKED_BYTES + 1];
                for (int i = 0; i < TARI_C29_PACKED_BYTES; i++)
                    sprintf(hexbuf + 2 * i, "%02x", packed[i]);
                hexbuf[2 * TARI_C29_PACKED_BYTES] = 0;
                printf("{\"type\":\"cycle\",\"nonce\":%llu,\"difficulty\":%llu,\"pow_data_hex\":\"%s\"}\n",
                       (unsigned long long)nonce, (unsigned long long)diff, hexbuf);
                fflush(stdout);
                return true;   // found a block, caller cleans up and exits
            }
            if (!mining_mode) {
                printf("  nonce %llu: 42-cycle verified OK, difficulty %llu\n",
                       (unsigned long long)nonce, (unsigned long long)diff);
            }
            return false;
        };
        auto cleanup74 = [&]() {
            trimmer74.stop_and_join();   // drain any in-flight trim first
            recov74.stop();
            p74_destroy(p74);
            cudaFreeHost(h_edges74[0]);
            cudaFreeHost(h_edges74[1]);
        };
        // Process completed recovery jobs (returns true on block found).
        auto process74 = [&](std::vector<RecoveryWorker::Job *> &jobs) -> bool {
            for (auto *job : jobs) {
                if (job->result.size() != (size_t)TARI_C29_PROOFSIZE) verify_failures74++;
                else if (handle74(job->nonce, job->result)) { delete job; return true; }
                delete job;
            }
            return false;
        };

        CycleFinder finder74;
        std::vector<uint64_t> edges74;
        uint64_t prev_nonce74 = 0;
        bool have_prev74 = false;
        // Trim/walk interleave: the p74 engine runs on the default stream and
        // is synchronous per call, so
        // the async boundary is the P74TrimWorker thread: trim(r) (kernels +
        // survivor D2H into this graph's pinned buffer) overlaps the main
        // thread's host walk of graph r-1. GPU work still serializes on the
        // default stream exactly as before, trim outputs, nedges lines and
        // the recovery-worker handoff semantics are unchanged; only WHEN the
        // host walks moves (overlapped, not after). Wall = max(GPU, host)
        // instead of GPU + host.
        for (int r = 0; count == 0 || r < count; r++) {
            uint64_t nonce = nonce_base | ((start_nonce + (uint64_t)r * stride) & nonce_mask);
            const int slot = r & 1;

            // (a) launch trim(r) on the worker (non-blocking); the GPU runs
            //     graph r while the main thread walks graph r-1 in (b).
            trimmer74.submit(nonce, h_edges74[slot], slot);

            // (b) poll recovery jobs from earlier graphs, then host-walk
            //     graph r-1 on the production CycleFinder (same edge decoding
            //     as before: slot0=u, slot1=v, (0,0) dropped at decode time).
            {
                auto jobs = recov74.poll();
                if (!jobs.empty() && process74(jobs)) { cleanup74(); return 0; }
            }
            const auto t_pre0 = std::chrono::steady_clock::now(); // P74DIAG (walk r-1)
            if (have_prev74) {
            // The p74 fused-final emits survivors in atomic-ticket order
            // (scrambled). The WS-C walk is edge-order
            // sensitive (the P74_EDGEORDER probe), so the seam sorts the edge list by slot0
            // (u) before set_edges: 2x16-bit LSD radix, stable, deterministic.
            // The walk is order-independent for the SET of 42-cycles (WS-C
            // enumerates the cycle space; the GGM fallback reproduces GGM's
            // result on any order, proven on the 500-core corpus), so this is
            // a pure locality fix. P74_EDGEORDER=0 restores the raw engine
            // order for A/B.
            static const int edgeorder_probe = [] {
                const char *e = getenv("P74_EDGEORDER");
                return !e || strcmp(e, "0") != 0;   // default ON (probe paid)
            }();
            if (edgeorder_probe && edges74.size() > 1) {
                auto tr0 = std::chrono::steady_clock::now();
                const size_t pn = edges74.size();
                static std::vector<uint64_t> p_tmp;
                static std::vector<uint32_t> p_hist;
                p_tmp.resize(pn);
                p_hist.assign(65536, 0);
                for (size_t i = 0; i < pn; i++) p_hist[(uint32_t)(edges74[i] & 0xFFFFu)]++;
                uint32_t psum = 0;
                for (size_t b = 0; b < 65536; b++) { uint32_t c = p_hist[b]; p_hist[b] = psum; psum += c; }
                for (size_t i = 0; i < pn; i++) p_tmp[p_hist[(uint32_t)(edges74[i] & 0xFFFFu)]++] = edges74[i];
                p_hist.assign(65536, 0);
                for (size_t i = 0; i < pn; i++) p_hist[(uint32_t)((edges74[i] >> 16) & 0xFFFFu)]++;
                psum = 0;
                for (size_t b = 0; b < 65536; b++) { uint32_t c = p_hist[b]; p_hist[b] = psum; psum += c; }
                for (size_t i = 0; i < pn; i++) edges74[p_hist[(uint32_t)((p_tmp[i] >> 16) & 0xFFFFu)]++] = p_tmp[i];
                if (getenv("P74DIAG"))
                    fprintf(stderr, "[p74diag] probe-reorder slot0-sort %.2f ms n=%zu\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count(), pn);
            }
                finder74.set_edges(edges74);
                const auto t_pre2 = std::chrono::steady_clock::now(); // P74DIAG
                if (getenv("P74DIAG")) fprintf(stderr, "[p74diag] walk=%.2f ms n=%zu (graph r-1)\n",
                    std::chrono::duration<double, std::milli>(t_pre2 - t_pre0).count(), edges74.size());

                // hand candidate cycles of graph r-1 to the recovery worker.
                if (!skip_recovery) {
                    for (const auto &sol : finder74.solutions) {
                        if (recov74.running) recov74.submit(prev_nonce74, mining_hash, 0, sol);
                        else {
                            verify_failures74++;   // no worker: candidate unrecovered
                            fprintf(stderr, "P74: recovery worker unavailable\n");
                        }
                    }
                }
            }

            // (c) reap trim(r): its survivor D2H completed on the worker
            //     (single copy into h_edges74[slot], fused-final compaction
            //     on device, as before); decode into edges74 for next
            //     iteration's walk. Same nedges line, same nonce order.
            int n74 = trimmer74.reap(slot);
            if (n74 < 0) {
                fprintf(stderr, "P74 trim failed at nonce %llu\n", (unsigned long long)nonce);
                cleanup74();
                return 1;
            }
            graphs74++;

            if (progress_interval_s > 0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - last_progress74).count() >= progress_interval_s) {
                last_progress74 = std::chrono::steady_clock::now();
                printf("{\"type\":\"progress\",\"graphs\":%llu}\n", (unsigned long long)graphs74);
                fflush(stdout);
            }

            // Per-nonce edge-count log (layout "p74").
            printf("{\"type\":\"nedges\",\"layout\":\"p74\",\"nonce\":%llu,\"nedges\":%d}\n",
                   (unsigned long long)nonce, n74);

            edges74.clear();
            const auto t_dec0 = std::chrono::steady_clock::now(); // P74DIAG (decode r)
            edges74.reserve((size_t)n74);
            for (int i = 0; i < n74; i++) {
                const uint32_t u = (uint32_t)(h_edges74[slot][i] & 0xFFFFFFFFu);
                const uint32_t v = (uint32_t)(h_edges74[slot][i] >> 32);
                if (u == 0 && v == 0) continue;
                edges74.push_back(h_edges74[slot][i]);
            }
            const auto t_dec1 = std::chrono::steady_clock::now(); // P74DIAG
            if (getenv("P74DIAG")) fprintf(stderr, "[p74diag] decode=%.2f ms n=%d\n",
                std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count(), n74);
            prev_nonce74 = nonce;
            have_prev74 = true;
        }

        // Final walk of the last graph (its trim was reaped in the last loop
        // iteration; the loop walks r-1, so graph count-1 is walked here).
        if (have_prev74) {
            const auto t_pre0 = std::chrono::steady_clock::now(); // P74DIAG
            finder74.set_edges(edges74);
            const auto t_pre2 = std::chrono::steady_clock::now(); // P74DIAG
            if (getenv("P74DIAG")) fprintf(stderr, "[p74diag] walk(final)=%.2f ms n=%zu\n",
                std::chrono::duration<double, std::milli>(t_pre2 - t_pre0).count(), edges74.size());
            if (!skip_recovery) {
                for (const auto &sol : finder74.solutions) {
                    if (recov74.running) recov74.submit(prev_nonce74, mining_hash, 0, sol);
                    else {
                        verify_failures74++;
                        fprintf(stderr, "P74: recovery worker unavailable\n");
                    }
                }
            }
        }

        // Drain: wait for all in-flight recovery jobs and process them.
        {
            auto jobs = recov74.drain_all();
            if (!jobs.empty() && process74(jobs)) { cleanup74(); return 0; }
        }

        double secs74 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t074).count();
        printf("graphs solved  : %llu in %.2f s  =>  %.3f graphs/s\n",
               (unsigned long long)graphs74, secs74, graphs74 / secs74);
        printf("42-cycles found: %llu  (expected ~%.1f at 1/42 per graph)\n",
               (unsigned long long)cycles74, graphs74 / 42.0);
        printf("verify failures: %llu  (must be 0)\n", (unsigned long long)verify_failures74);
        cleanup74();
        return verify_failures74 ? 1 : 0;
    }

    // ========================================================================
    // C29_LAYOUT_V3 is not part of this tree: the vendored TARI.Miner
    // trimmer (solver/v3/) is not in the source or the build. The gate stays
    // only to fail loudly instead of silently running a different layout.
    if (getenv("C29_LAYOUT_V3")) {
        fprintf(stderr, "C29_LAYOUT_V3: the vendored TARI.Miner unit is not part "
                        "of this tree; the coupler sub-path runs our own clean-room "
                        "kernels.\n");
        return 1;
    }

    // ========================================================================
    // --job-stream:
    // persistent re-keyable solver. The host spawns this binary once per pool session and
    // feeds jobs over stdin as JSONL, see jobstream.h for the line format. On a
    // job line the solver finishes the in-flight graph (its cycles are still valid shares
    // for that job, emitted with the previous seq), then swap mining hash + nonce
    // prefix and restart the nonce counter inside the new job's prefix space.
    // No mid-graph cancellation: switch latency is bounded by one graph. EOF on
    // stdin = graceful exit (host teardown). Without --job-stream this whole
    // block is dead code and every path below stays byte-identical to before.
    // ========================================================================
    std::deque<JobLine> job_q;
    std::mutex job_mtx;
    std::condition_variable job_cv;
    bool job_eof = false;
    unsigned long long current_seq = 0;   // seq of the job being mined (job-stream only)
    uint64_t job_counter = 0;             // per-job graph counter: nonce space restarts each job

    // ------------------------------------------------------------------------
    // C29_CHURN_DBG: env-gated template-churn instrumentation for
    // --job-stream. Diagnostic question: does the pool
    // feed jobs faster than graphs complete (churn-bound, graphs/job near 1,
    // queue grows), or does the loop wait on templates (starvation,
    // feed jobs faster than graphs complete (churn-bound, graphs/job near 1,
    // queue grows), or does the loop wait on templates (starvation,
    // graphs/job large, queue empty at swap)? Also measures the swap itself
    // (apply_job CPU cost) and the queue-overflow drop rate.
    // Default OFF; no behavior change. Emits stderr JSON, one line per job
    // swap + a final summary line:
    //   {"type":"job_churn","seq":N,"q_depth":D,"graphs_prev":G,
    //    "apply_ms":M,"overflow_drops":O,"jobs":J,"avg_gpj":X,"avg_qd":Y}
    //   {"type":"job_churn_summary","jobs":J,"graphs":G,"min_gpj":..,
    //    "max_gpj":..,"avg_gpj":..,"avg_qd":..,"max_qd":..,"overflow_drops":O}
    // q_depth = pending jobs remaining after this swap (0 = loop is keeping
    // pace with the pool; >0 = pool ahead of the solver). graphs_prev =
    // graphs mined under the job being replaced (1 = every graph is a fresh
    // template, full churn; large = slow template cadence).
    // ------------------------------------------------------------------------
    static const bool churn_dbg = [] {
        const char *e = getenv("C29_CHURN_DBG");
        if (!e || !*e) return false;
        return !(strcmp(e, "0") == 0 || strcmp(e, "off") == 0);
    }();
    struct ChurnDbg {
        long long jobs = 0;        // jobs consumed (apply_job calls)
        long long gpj_min = -1, gpj_max = 0, gpj_sum = 0;   // graphs-per-job
        long long qd_sum = 0, qd_max = 0;                   // queue depth at swap
        long long overflow_drops = 0;
    } churn;

    auto apply_job = [&](const JobLine &j) {
        auto ts_apply0 = std::chrono::steady_clock::now();
        memcpy(mining_hash, j.mining_hash, 32);
        nonce_base = j.nonce_base;
        nonce_mask = j.nonce_mask;
        const long long graphs_prev = (long long)job_counter;
        current_seq = j.seq;
        job_counter = 0;
        char mh[65];
        for (int i = 0; i < 32; i++) sprintf(mh + 2 * i, "%02x", mining_hash[i]);
        mh[64] = 0;
        printf("job-stream: seq=%llu mining_hash=%s\n", (unsigned long long)j.seq, mh);
        fflush(stdout);
        if (churn_dbg) {
            auto ts_apply1 = std::chrono::steady_clock::now();
            double apply_ms = std::chrono::duration<double, std::milli>(ts_apply1 - ts_apply0).count();
            long long qd = 0;
            { std::lock_guard<std::mutex> lk(job_mtx); qd = (long long)job_q.size(); }
            churn.jobs++;
            if (churn.gpj_min < 0 || graphs_prev < churn.gpj_min) churn.gpj_min = graphs_prev;
            if (graphs_prev > churn.gpj_max) churn.gpj_max = graphs_prev;
            churn.gpj_sum += graphs_prev;
            churn.qd_sum += qd;
            if (qd > churn.qd_max) churn.qd_max = qd;
            fprintf(stderr, "{\"type\":\"job_churn\",\"seq\":%llu,\"q_depth\":%lld,\"graphs_prev\":%lld,\"apply_ms\":%.3f,\"overflow_drops\":%lld,\"jobs\":%lld,\"avg_gpj\":%.2f,\"avg_qd\":%.2f}\n",
                    (unsigned long long)j.seq, qd, graphs_prev, apply_ms,
                    churn.overflow_drops, churn.jobs,
                    churn.jobs ? (double)churn.gpj_sum / churn.jobs : 0.0,
                    churn.jobs ? (double)churn.qd_sum / churn.jobs : 0.0);
            fflush(stderr);
        }
    };

    if (job_stream) {
        // Reader thread owns stdin; the main loop consumes at most one job per
        // iteration boundary. Malformed lines are warned + skipped, a garbage
        // line must not kill the miner (the host is the only writer). Detached:
        // it touches shared state only under job_mtx and terminates on EOF, so
        // process exit can never race it on main's stack.
        std::thread([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();   // CRLF tolerance
                if (line.empty()) continue;
                JobLine j;
                if (!jobstream::parse_job_line(line, j)) {
                    fprintf(stderr, "job-stream: malformed job line ignored: %.200s\n", line.c_str());
                    fflush(stderr);
                    continue;
                }
                {
                    std::unique_lock<std::mutex> lk(job_mtx);
                    if (job_q.size() >= 64) {   // bound memory; cannot happen at stratum cadence
                        job_q.pop_front();
                        churn.overflow_drops++;   // diagnostic only (C29_CHURN_DBG)
                        fprintf(stderr, "job-stream: queue overflow; dropped oldest pending job\n");
                    }
                    job_q.push_back(j);
                }
                job_cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(job_mtx);
                job_eof = true;
            }
            job_cv.notify_all();
        }).detach();

        // Wait for the first job before allocating VRAM, an EOF before any job
        // means the host tore down without work: exit clean with nothing held.
        {
            std::unique_lock<std::mutex> lk(job_mtx);
            job_cv.wait(lk, [&] { return !job_q.empty() || job_eof; });
            if (job_q.empty()) {   // EOF before any job
                printf("job-stream: stdin closed before first job; exiting\n");
                fflush(stdout);
                return 0;
            }
            JobLine first = job_q.front();
            job_q.pop_front();
            lk.unlock();
            apply_job(first);
        }
    }

    // ========================================================================
    // Context count + VRAM-adaptive init.
    // C29_CONTEXTS env wins; else the flag file's
    // C29_CONTEXTS_DEFAULT (c29_shared.h fallback = 1). Default 1 runs the
    // single-context loop byte-identically. Context 2 is granted only if
    // context A's footprint F leaves free >= F + 512 MB margin after A's init;
    // otherwise clean fallback with a clear banner (never silent, never waived).
    // ========================================================================
    int contexts_requested = C29_CONTEXTS_DEFAULT;
    if (const char *e = getenv("C29_CONTEXTS")) {
        if (*e) contexts_requested = atoi(e);
    }
    if (contexts_requested < 1) contexts_requested = 1;
    if (contexts_requested > 2) contexts_requested = 2;   // k>2 is not supported
    const char *contexts_env = getenv("C29_CONTEXTS");
    const bool contexts_explicit = contexts_env && *contexts_env;
    if (contexts_requested > 1 && Ctx::env_set("C29_VRAMPROBE")) {
        // s_probe_base/s_probe_nonce are Ctx statics: two contexts would
        // interleave two buffer bases into one probe log, cap at k=1.
        fprintf(stderr, "[contexts] C29_VRAMPROBE logs assume one buffer base; capping at k=1\n");
        contexts_requested = 1;
    }
    Ctx ctxs[2];
    size_t free_before_ctx = 0, total_vram = 0;
    cudaMemGetInfo(&free_before_ctx, &total_vram);
    if (!ctxs[0].init(device, contexts_requested > 1)) {
        fprintf(stderr, "failed to init solver (need ~5.7 GB VRAM)\n");
        return 1;
    }
    int contexts_granted = 1;
    size_t free_after_a = free_before_ctx, ctx_footprint = 0;
    if (contexts_requested > 1) {
        cudaMemGetInfo(&free_after_a, &total_vram);
        ctx_footprint = free_before_ctx - free_after_a;      // task 1.4: F
        const size_t need = ctx_footprint + (512ull << 20);  // 512 MB margin
        if (free_after_a >= need) {
            if (ctxs[1].init(device, true)) contexts_granted = 2;
        }
        fprintf(stderr, "[contexts] requested=%d granted=%d F=%.0f MB free=%.0f MB reason=%s\n",
                contexts_requested, contexts_granted,
                ctx_footprint / 1048576.0, free_after_a / 1048576.0,
                contexts_granted == 2 ? "ok" : "vram");
    } else if (contexts_explicit && strcmp(contexts_env, "1") != 0) {
        // Explicit request clamped/refused down to 1, state it.
        fprintf(stderr, "[contexts] requested=%s granted=1 reason=clamped\n", contexts_env);
    }
    Ctx &ctx = ctxs[0];   // k=1 path: every reference below stays unchanged

    // ========================================================================
    // Pipelined main loop. One context, one stream:
    //   iteration r:
    //     (a) LAUNCH trim(r) async on the stream          [GPU]
    //     (b) WALK graph r-1's edges on the host CPU      [overlaps with GPU]
    //     (c) sync(stream); D2H-copy graph r's edges
    //     (d) recover/verify solutions of graph r-1       [stream idle here]
    // Steady-state per-graph time = max(trim, walk+copy), not their sum.
    // Correctness: the host walk for graph r-1 only touches host memory
    // (h_edges_pinned was copied in iteration r-1's step c); recover() runs
    // after the stream sync of step (c), so it never races an in-flight trim.
    // ========================================================================
    std::vector<uint64_t> prev_edges;      // graph r-1 edges, host-side
    uint64_t prev_nonce = 0;
    bool have_prev = false;
    // --job-stream: the hash + job seq UNDER WHICH the previous graph was
    // launched. A job swap at an iteration boundary must not re-key the
    // in-flight graph, its walk/recovery/verify keep using these captured
    // values, so a cycle found just before a switch is still verified (and
    // emitted) against the previous job's hash and seq. In non-job-stream
    // mode mining_hash never changes, so prev_hash always equals it.
    uint8_t prev_hash[32] = {0};
    unsigned long long prev_seq = 0;

    CycleFinder finder;
    uint64_t graphs = 0, cycles_found = 0, verify_failures = 0, recovered_ok = 0;
    double t_walk_ms = 0;      // host cycle-finding (set_edges) time
    double t_launch_ms = 0;    // launch_trim() CPU cost (kernel launches + memsets)
    double t_recover_ms = 0;   // GPU recovery scans for candidate cycles
    double t_finish_ms = 0;    // finish_trim(): stream sync wait + D2H copy
    auto t0 = std::chrono::steady_clock::now();

    // Gate-timing accumulators. Means are
    // computed over the timed window with the first 5 graphs excluded.
    // Measurement only: no added sync.
    double g_total = 0, g_gpu = 0, g_walk = 0, g_exp = 0;
    double g_sync_stream = 0, g_sync_mcount = 0, g_sync_medges = 0;
    long long g_n = 0;                    // graphs seen under stage_timing
    std::chrono::steady_clock::time_point ts_prev_it{};
    bool have_prev_it = false;
    const bool gate_emit = ctx.stage_timing;   // per-graph gtiming JSON line

    // Recovery runs on a dedicated worker thread + stream so it never blocks
    // the trim pipeline (see RecoveryWorker). If it fails to start, this falls
    // back to inline blocking recovery on the main stream.
    RecoveryWorker recov;
    recov.worker_device = device;
    recov.start();

    // Verify + report one recovered cycle. `hash` is the mining hash under
    // which THIS graph was launched (== global mining_hash except across a
    // --job-stream job swap, where in-flight graphs keep their old key); `seq`
    // is that job's seq for cycle attribution. Returns true if mining mode found a block.
    auto handle_cycle = [&](uint64_t nonce, const uint8_t *hash, unsigned long long seq,
                            std::vector<uint32_t> &nonces) -> bool {
        // Canonical form: the node's generate_edges() rejects non-ascending
        // proofs (NoncesNotAscending) and difficulty is defined on the sorted
        // packing. GGM sorts here too (s.nonces.OrderBy). Sort before verify/pack.
        std::sort(nonces.begin(), nonces.end());
        // Parity instrument: sorted 42-tuple dump.
        if (recovery_dump_on()) {
            fprintf(stderr, "RECOVDUMP %llu:", (unsigned long long)nonce);
            for (uint32_t n : nonces) fprintf(stderr, " %u", n);
            fprintf(stderr, "\n");
        }

        int rc = tari_c29_verify(nonce, hash, nonces.data());
        if (rc != TARI_C29_OK) {
            verify_failures++;
            printf("  nonce %llu: recovered cycle FAILED oracle verify (rc=%d)\n", (unsigned long long)nonce, rc);
            return false;
        }
        uint64_t diff = tari_c29_check(nonce, hash, nonces.data());
        cycles_found++;
        recovered_ok++;

        if (shares_mode) {
            // Pool share mode: emit valid cycles as JSONL and keep mining,
            // the host submits each one to the pool; nothing here is terminal.
            // When the pool sent a share target (--target D > 1, derived from
            // the job's little-endian target field), cycles below it are
            // skipped here so they never reach the wire, the pool rejects
            // sub-target shares as "Invalid share (low diff)". Default
            // --target 1 emits every cycle (pool target = minimum).
            // --job-stream: per-job targets are applied HOST-SIDE via its
            // seq→(job_id, target) map, so the solver emits every valid cycle.
            if (!job_stream && mining_mode && diff < target_diff) {
                return false;   // below the pool's share target, keep mining
            }
            uint8_t packed[TARI_C29_PACKED_BYTES];
            tari_c29_pack(nonces.data(), packed);
            char hexbuf[2 * TARI_C29_PACKED_BYTES + 1];
            for (int i = 0; i < TARI_C29_PACKED_BYTES; i++)
                sprintf(hexbuf + 2 * i, "%02x", packed[i]);
            hexbuf[2 * TARI_C29_PACKED_BYTES] = 0;
            if (job_stream) {
                // "seq" echoes the job line this cycle was mined against; the
                // host maps it to the submit context. Without
                // --job-stream the line format is byte-identical to before.
                printf("{\"type\":\"cycle\",\"seq\":%llu,\"nonce\":%llu,\"difficulty\":%llu,\"pow_data_hex\":\"%s\"}\n",
                       seq, (unsigned long long)nonce, (unsigned long long)diff, hexbuf);
            } else {
                printf("{\"type\":\"cycle\",\"nonce\":%llu,\"difficulty\":%llu,\"pow_data_hex\":\"%s\"}\n",
                       (unsigned long long)nonce, (unsigned long long)diff, hexbuf);
            }
            fflush(stdout);
            return false;   // not terminal, keep mining the next nonce
        }

        if (mining_mode && diff >= target_diff) {
            // Pack the 153-byte proof for the host to write into header.pow.
            uint8_t packed[TARI_C29_PACKED_BYTES];
            tari_c29_pack(nonces.data(), packed);
            char hexbuf[2 * TARI_C29_PACKED_BYTES + 1];
            for (int i = 0; i < TARI_C29_PACKED_BYTES; i++)
                sprintf(hexbuf + 2 * i, "%02x", packed[i]);
            hexbuf[2 * TARI_C29_PACKED_BYTES] = 0;
            printf("{\"type\":\"cycle\",\"nonce\":%llu,\"difficulty\":%llu,\"pow_data_hex\":\"%s\"}\n",
                   (unsigned long long)nonce, (unsigned long long)diff, hexbuf);
            fflush(stdout);
            recov.stop();
            ctxs[0].destroy();
            if (contexts_granted >= 2) ctxs[1].destroy();   // Phase 1: both contexts
            return true;   // found a block, host will submit and fetch the next template
        }

        if (!mining_mode) {
            printf("  nonce %llu: 42-cycle verified OK, difficulty %llu\n", (unsigned long long)nonce, diff);
        }
        return false;
    };

    // Process completed recovery jobs. Returns true on block found.
    auto process_jobs = [&](std::vector<RecoveryWorker::Job *> &jobs) -> bool {
        for (auto *job : jobs) {
            if (job->result.size() != (size_t)TARI_C29_PROOFSIZE) { verify_failures++; }
            else if (handle_cycle(job->nonce, job->mining_hash, job->seq, job->result)) return true;
            delete job;
        }
        return false;
    };

    // Submit a graph's candidate cycles for recovery. `hash`/`seq` are the key
    // and job identity under which THIS graph was launched (see prev_hash).
    // `rctx` is the context the graph ran on, the inline fallback recovery
    // must use ITS stream/buffers (Phase 1: the k=2 loop passes the graph's
    // own context; the k=1 loop passes ctxs[0] as before). Returns true on
    // block found.
    auto submit_solutions = [&](uint64_t nonce, const uint8_t *hash, unsigned long long seq,
                                const std::vector<CycleFinder::Solution> &sols,
                                Ctx *rctx) -> bool {
        if (skip_recovery) return false;   // benchmark: isolate trim throughput
        for (const auto &sol : sols) {
            if (recov.running) {
                recov.submit(nonce, hash, seq, sol);
            } else {
                // Fallback: inline blocking recovery on the graph context's stream.
                std::vector<uint32_t> nonces;
                if (!rctx->recover(nonce, hash, sol, &nonces)) verify_failures++;
                else if (handle_cycle(nonce, hash, seq, nonces)) return true;
            }
        }
        return false;
    };

    auto last_progress = std::chrono::steady_clock::now();   // progress-report clock (both loops)

    // Adaptive ntrims controller: rolling
    // 32-graph window; bumps +5 (cap 50) only when the walk BINDS
    // (walk > 1.05x gpu). Silent forever on GPU-bound hosts. Startup
    // classification handles known-weak hosts; this covers the rest.
    // C29_ADAPT_NTRIMS=0 disables.
    int adapt_n = 0; double adapt_walk = 0, adapt_gpu = 0;
    auto maybe_adapt_ntrims = [&](double walk_ms, double gpu_ms) {
        if (adapt_off || ntrims_pinned) return;     // a pinned --ntrims always wins; -1 = auto still adapts
        adapt_walk += walk_ms; adapt_gpu += gpu_ms; adapt_n++;
        if (adapt_n < 32) return;
        if (adapt_walk > 1.05 * adapt_gpu && ntrims < 50) {
            ntrims += 5;
            fprintf(stderr, "[ntrims-adapt] walk=%.1f gpu=%.1f ms/g over %d graphs -> ntrims=%d\n",
                    adapt_walk / adapt_n, adapt_gpu / adapt_n, adapt_n, ntrims);
        }
        adapt_n = 0; adapt_walk = 0; adapt_gpu = 0;
    };

    // ========================================================================
    // 2-CONTEXT PIPELINED LOOP
    // (runs only when C29_CONTEXTS granted 2; the k=1 loop below stays
    // byte-identical).
    //
    // Graph r runs on context c = r % 2; p = 1 - c is the other context.
    // launch(r, c) is FULLY enqueued before the host blocks on graph r-1's
    // readback, so the GPU always has graph r queued while the CPU walks
    // r-1, up to the limit max(T_gpu, T_walk).
    //
    // Ordering rules:
    // - Same-context dependencies are stream FIFO: graph r-2's edges D2H was
    //   enqueued on stream[c] (in iteration r-1's readback) before launch(r,c),
    //   so buffers are never reused in flight; no cross-stream event needed.
    // - C29_CTX_SERIALIZE_GPU=1 (default) chains stream[c] behind the other
    //   context's ev_done so the two contexts' kernels do not interleave,
    //   per-kernel stage times stay comparable to k=1 and the change adds
    //   only CPU/GPU overlap. =0 is an A/B knob.
    // - The host blocks only on the graph it is about to walk (ev_count_done /
    //   ev_rb_done of ctx p); it never syncs the whole stream or the device.
    // - Per-context launch metadata (hash/seq/nonce) is captured at launch:
    //   a --job-stream swap at an iteration boundary must not re-key the
    //   in-flight graph (straddle semantics identical to the baseline loop).
    // - Error path: check() exits the process on CUDA error (pre-existing
    //   solver behavior, k=1 identical); both contexts are reclaimed by
    //   process teardown, no per-stream drain step is added.
    // ========================================================================
    if (contexts_granted >= 2) {
        // Serialize AUTO: always on. serialize=1 wins count mode on both
        // strong and weak hosts; explicit
        // C29_CTX_SERIALIZE_GPU=1/0 always wins. cc < 89 unchanged (ON, sm_86
        // k=1 default).
        static const bool serialize_auto = true;
        const bool serialize_gpu = [&] {
            const char *e = getenv("C29_CTX_SERIALIZE_GPU");
            if (!e || !*e) return serialize_auto;
            if (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "false") == 0) return false;
            return true;
        }();
        fprintf(stderr, "[contexts] pipelined loop: contexts=2 serialize_gpu=%d\n", serialize_gpu ? 1 : 0);

        struct GraphMeta { uint64_t nonce = 0; uint8_t hash[32]; unsigned long long seq = 0;
                           std::chrono::steady_clock::time_point launch_ts; };
        GraphMeta gmeta[2] = {};
        int last_ctx = -1;   // context of the most recently LAUNCHED graph (drain)

        // ====================================================================
        // C29_SEED_TWIN: twin-nonce fused seed.
        // Gate: C29_SEED_TWIN=1 (default off, with the env unset every
        // code path below is byte-identical to the solo loop). Eligibility:
        // the k=2 pipelined loop with the serialize chain ON (the twin
        // kernel + its memsets write the PARTNER ctx's seed staging, which
        // is only quiescent behind serialize_gpu), and the plain seedv2 k=1
        // geometry (no multipass windows, no chunked layout, no coupler
        // front-end, no p83/p84/roundsv2 rounds restructure, the fused
        // launch replicates exactly the solo static seedA call).
        // ====================================================================
        const bool twin_active = [&] {
            if (!Ctx::seed_twin_env()) return false;
            const char *why = nullptr;
            if (!serialize_gpu)
                why = "C29_CTX_SERIALIZE_GPU=0 (the twin seed writes the partner ctx's staging; it requires the serialize chain)";
            else if (Ctx::mp_k() > 1)
                why = "C29_MULTIPASS (per-pass seed windows)";
            else if (ctxs[0].chunked)
                why = "chunked layout (per-pass seed pipeline)";
            else if (ctxs[0].g_coupler)
                why = "C29_COUPLER front-end";
            else if (ctxs[0].p83_on() || ctxs[0].p84_on())
                why = "C29_ROUNDS_P83/C29_ROUNDS_6B";
            else if (Ctx::roundsv2_on() != 0)
                why = "C29_ROUNDSV2";
            if (why) {
                fprintf(stderr, "[seedtwin] C29_SEED_TWIN=1 set but incompatible (%s); running the solo seed path\n", why);
                return false;
            }
            fprintf(stderr, "[seedtwin] C29_SEED_TWIN=1 active: back-to-back graphs' Seed2A stages are fused into one twin launch\n");
            return true;
        }();
        // Graph r+1 reserved at iteration r of a twin pair (its seed ran in
        // the fused launch; its launch_rest is enqueued next iteration).
        struct TwinNext { bool valid = false; uint64_t nonce = 0; uint8_t hash[32] = {0};
                          unsigned long long seq = 0; };
        TwinNext twin_next;

        // ====================================================================
        // W>=2 PARALLEL WALK behind C29_WALK_THREADS.
        // W=1 keeps the loop below byte-identical.
        // With W>=2 the readback-wait + edge copy + walk + solution submit of
        // graph r-1 move onto worker threads; the main thread only enqueues
        // launches and hands off items. Design notes:
        //   #1 verify_failures stays main-thread (workers never increment)
        //   #2 inline fallback recovery re-queued to the main thread
        //   #3 gate stats ride the item; main aggregates at completion
        //   #4 maybe_adapt_ntrims runs on the main thread per completed item
        //   #5 per-Ctx pinned-buffer handoff (Ctx::readback_begin/end)
        // Diagnostics that use file-local static host buffers on the walk
        // path (C29_STAGE_TIMING/C29_SURV_LOG/C29_DEBUG_SYNC -> stage_accum-
        // ulate/surv_read) are single-threaded, W>=2
        // refuses to start under them (banner), W=1 keeps them working.
        // ====================================================================
        int walk_threads = 1;
        {
            const char *e = getenv("C29_WALK_THREADS");
            if (e && *e) walk_threads = atoi(e);
            if (walk_threads < 1) walk_threads = 1;
            if (walk_threads > 2) walk_threads = 2;   // contexts_granted caps in-flight graphs
        }
        if (walk_threads >= 2) {
            if (Ctx::env_set("C29_STAGE_TIMING") || Ctx::env_set("C29_SURV_LOG") ||
                Ctx::env_set("C29_DEBUG_SYNC")) {
                fprintf(stderr, "[walkthreads] diagnostic modes (C29_STAGE_TIMING/C29_SURV_LOG/C29_DEBUG_SYNC) are single-thread; forcing W=1\n");
                walk_threads = 1;
            } else if (!recov.running) {
                fprintf(stderr, "[walkthreads] RecoveryWorker failed to start (inline fallback is main-thread-only); forcing W=1\n");
                walk_threads = 1;
            } else {
                fprintf(stderr, "[walkthreads] C29_WALK_THREADS=2: parallel walk pool active\n");
            }
        }

        struct WalkItem {
            Ctx *ctx = nullptr;
            GraphMeta meta;
            double gpu_ms = 0;                       // ctx last_gpu_ms snapshot
            double sync_stream = 0, mcpy_count = 0, mcpy_edges = 0;
            double walk_ms = 0;
            std::vector<uint64_t> edges;             // owned by the item end-to-end
            std::vector<CycleFinder::Solution> unsolved;   // audit #2: fallback re-queue
        };

        struct WalkPool {
            int W = 1;
            bool skip_recov = false;                 // --skip-recovery passthrough
            std::vector<std::thread> threads;
            std::mutex mtx;
            std::condition_variable cv_work, cv_done_q;
            std::deque<WalkItem *> work;
            std::vector<WalkItem *> done;
            bool stopping = false;
            RecoveryWorker *recov = nullptr;

            void start(int w, RecoveryWorker *r, bool skip) {
                W = w; recov = r; skip_recov = skip;
                for (int i = 0; i < W; i++)
                    threads.emplace_back([this] { loop(); });
            }
            void push(WalkItem *it) {
                { std::lock_guard<std::mutex> lk(mtx); work.push_back(it); }
                cv_work.notify_one();
            }
            // Non-blocking: pop all completed items (main thread).
            std::vector<WalkItem *> pop_done() {
                std::lock_guard<std::mutex> lk(mtx);
                std::vector<WalkItem *> out;
                for (auto *it : done) out.push_back(it);
                done.clear();
                return out;
            }
            void finish() {   // main thread: stop accepting, join all
                { std::lock_guard<std::mutex> lk(mtx); stopping = true; }
                cv_work.notify_all();
                for (auto &t : threads) t.join();
                threads.clear();
            }
            ~WalkPool() { for (auto *it : done) delete it; for (auto *it : work) delete it; }
        private:
            void loop() {
                // Walk workers never issue CUDA calls on the solver ctx (the
                // readback_end wait/copy is event+memcpy on the ctx's own
                // stream, already enqueued by main; no device-context pinning
                // is needed for event sync + host memcpy of pinned memory).
                CycleFinder finder;   // per-worker state (audit: no statics)
                for (;;) {
                    WalkItem *it = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [this] { return stopping || !work.empty(); });
                        if (!work.empty()) { it = work.front(); work.pop_front(); }
                        else if (stopping) return;
                        else continue;
                    }
                    // (i) wait for the edges D2H and copy out of the pinned
                    // buffer (releases the ctx handoff, design note #5).
                    it->ctx->readback_end(it->edges);
                    it->gpu_ms = it->ctx->last_gpu_ms;
                    it->sync_stream = it->ctx->st_sync_stream_ms;
                    it->mcpy_count = it->ctx->st_sync_mcpy_count_ms;
                    it->mcpy_edges = it->ctx->st_sync_mcpy_edges_ms;
                    // (ii) walk on this worker's own finder.
                    auto ts0 = std::chrono::steady_clock::now();
                    finder.set_edges(it->edges);
                    it->walk_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ts0).count();
                    // (iii) submit candidate cycles. Workers only enqueue to
                    // the RecoveryWorker (design notes #2/#1: no CUDA, no shared
                    // counters); the inline fallback would need the ctx's
                    // stream while launch(r+1) may be queued on it, re-queue
                    // those to the main thread instead.
                    if (!skip_recov) {
                        for (const auto &sol : finder.solutions) {
                            if (recov && recov->running) recov->submit(it->meta.nonce, it->meta.hash, it->meta.seq, sol);
                            else it->unsolved.push_back(sol);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        done.push_back(it);
                        cv_done_q.notify_one();
                    }
                }
            }
        };
        WalkPool pool;
        if (walk_threads >= 2) pool.start(walk_threads, &recov, skip_recovery);
        auto pool_drain_done = [&]() -> bool {
            // Main thread: process completed walk items, gate stats (design note
            // #3), gtiming emit, adaptive ntrims (design note #4), fallback
            // re-queue (design note #2). Returns true on block-found exit.
            // Called every iteration (non-blocking) and after pool.finish()
            // (all items are in `done` once the workers are joined).
            std::vector<WalkItem *> items = pool.pop_done();
            for (WalkItem *it : items) {
                double wall = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - it->meta.launch_ts).count();
                t_finish_ms += it->sync_stream + it->mcpy_count + it->mcpy_edges;
                t_walk_ms += it->walk_ms;
                if (gate_emit) {
                    double t_gpu = it->gpu_ms;
                    double t_exp = wall - t_gpu;
                    fprintf(stderr, "{\"type\":\"gtiming\",\"graph\":%llu,\"nonce\":%llu,"
                                    "\"t_total_ms\":%.3f,\"t_gpu_ms\":%.3f,\"t_walk_ms\":%.3f,"
                                    "\"t_exp_ms\":%.3f,\"sync\":{\"stream_finish\":%.3f,"
                                    "\"memcpy_count\":%.3f,\"memcpy_edges\":%.3f}}\n",
                            (unsigned long long)graphs, (unsigned long long)it->meta.nonce,
                            wall, t_gpu, it->walk_ms, t_exp,
                            it->sync_stream, it->mcpy_count, it->mcpy_edges);
                    if (g_n >= 5) {
                        g_total += wall; g_gpu += t_gpu; g_walk += it->walk_ms; g_exp += t_exp;
                    }
                    g_n++;
                }
                // Audit #2: inline fallback runs on the MAIN thread; the ctx's
                // stream may hold launch(r+1), recovery kernels queue behind
                // it (correct, just slow; degenerate path only).
                for (const auto &sol : it->unsolved) {
                    std::vector<uint32_t> nonces;
                    if (!it->ctx->recover(it->meta.nonce, it->meta.hash, sol, &nonces)) verify_failures++;
                    else if (handle_cycle(it->meta.nonce, it->meta.hash, it->meta.seq, nonces)) {
                        delete it;
                        pool.finish();   // join workers before any exit path
                        return true;
                    }
                }
                maybe_adapt_ntrims(it->walk_ms, it->gpu_ms);
                delete it;
            }
            return false;
        };

        for (int r = 0; count == 0 || r < count; r++) {
            const int c = r % 2, p = 1 - c;
            Ctx &cur = ctxs[c], &prv = ctxs[p];

            // --job-stream: identical semantics to the baseline loop (one
            // pending job per iteration boundary; in-flight graph finishes
            // under its OLD key; EOF + empty queue = graceful exit).
            // C29_SEED_TWIN: when the PREVIOUS iteration fused this graph's
            // seed as the partner of a twin pair (twin_next.valid), its job
            // was already applied + accounted then, skip the pop.
            if (job_stream && !twin_next.valid) {
                bool eof_now = false;
                JobLine pending;
                bool have_pending = false;
                {
                    std::lock_guard<std::mutex> lk(job_mtx);
                    if (!job_q.empty()) {
                        pending = job_q.front();
                        job_q.pop_front();
                        have_pending = true;
                    } else {
                        eof_now = job_eof;
                    }
                }
                if (have_pending) {
                    apply_job(pending);
                } else if (eof_now) {
                    break;
                }
            }

            uint64_t nonce;
            uint8_t ghash[32];
            unsigned long long gseq;
            if (twin_next.valid) {
                // C29_SEED_TWIN: partner graph of the pair reserved at
                // iteration r-1 (keys/mining hash/seq captured there).
                nonce = twin_next.nonce;
                memcpy(ghash, twin_next.hash, 32);
                gseq = twin_next.seq;
            } else {
                if (job_stream) {
                    nonce = nonce_base | ((start_nonce + job_counter * stride) & nonce_mask);
                    job_counter++;
                } else {
                    nonce = nonce_base | ((start_nonce + (uint64_t)r * stride) & nonce_mask);
                }
                memcpy(ghash, mining_hash, 32);
                gseq = current_seq;
            }
            auto ts_it = std::chrono::steady_clock::now();
            double wall_ms = 0;
            if (have_prev_it)
                wall_ms = std::chrono::duration<double, std::milli>(ts_it - ts_prev_it).count();
            ts_prev_it = ts_it;
            have_prev_it = true;

            // (1) Enqueue graph r on ctx c, fully, before any blocking below.
            // C29_SEED_TWIN: when active and graph r+1 is ALREADY known
            // (count-mode arithmetic, or a second queued job-stream job),
            // the SEED stages of graph r (ctx c) and graph r+1 (ctx p) are
            // fused into one twin launch on ctx c's stream, the seed kernel
            // is latency-bound, so the second graph's seedA rides along at
            // ~no extra wall. Graph r+1's launch_rest is enqueued NEXT
            // iteration behind the twin seed event + the serialize chain
            // (rounds are DRAM-bound: full co-run is worse, which
            // is why only the seed is fused). When the next graph is not
            // yet knowable (job-stream with an empty queue) or the twin path
            // is off, graph r launches solo, byte-identical to the solo
            // loop (launch_trim = launch_seed_stage + launch_rest).
            bool paired = false;
            if (twin_active && !twin_next.valid) {
                if (!job_stream) {
                    if (count == 0 || r + 1 < count) {
                        twin_next.nonce = nonce_base | ((start_nonce + (uint64_t)(r + 1) * stride) & nonce_mask);
                        memcpy(twin_next.hash, ghash, 32);   // count mode: one mining hash
                        twin_next.seq = gseq;
                        twin_next.valid = true;
                        paired = true;
                    }
                } else {
                    JobLine j2;
                    bool have2 = false;
                    {
                        std::lock_guard<std::mutex> lk(job_mtx);
                        if (!job_q.empty()) {
                            j2 = job_q.front();
                            job_q.pop_front();
                            have2 = true;
                        }
                    }
                    if (have2) {
                        // Apply the next job NOW: graph r+1's seed keys are
                        // needed by this iteration's twin launch (each graph
                        // keeps its own keys, different mining hashes pair
                        // fine). Graph r keeps THIS iteration's key
                        // (captured in ghash above), so the straddle
                        // semantics match the baseline loop exactly.
                        apply_job(j2);
                        twin_next.nonce = nonce_base | ((start_nonce + job_counter * stride) & nonce_mask);
                        job_counter++;
                        memcpy(twin_next.hash, mining_hash, 32);
                        twin_next.seq = current_seq;
                        twin_next.valid = true;
                        paired = true;
                    }
                    // else: only one nonce available, graph r launches
                    // solo this iteration (its seed is not fused); the queue
                    // is re-polled at the next iteration boundary.
                }
            }
            if (serialize_gpu && prv.ev_done)
                Ctx::check(cudaStreamWaitEvent(cur.stream, prv.ev_done, 0), "ctx serialize wait");
            if (paired) {
                // Twin pair head: fused seed for both graphs (memsets +
                // p81_Seed2A_v2_twin) on cur's stream, then graph r's rest.
                Ctx::launch_seed_twin(cur, prv, nonce, ghash, twin_next.nonce, twin_next.hash);
                cur.launch_rest(nonce, ntrims);
            } else if (twin_next.valid) {
                // Partner graph of the pair reserved at iteration r-1: its
                // seed already ran in the fused launch, only the rest
                // remains, on its OWN ctx stream, behind the twin seed
                // event (cross-pair ordering) and the serialize chain
                // (rounds stay serialized behind graph r).
                Ctx::check(cudaStreamWaitEvent(cur.stream, Ctx::ev_seed_twin(), 0), "twin seed wait");
                if (!cur.ev_launch) { cudaEventCreate(&cur.ev_launch); cudaEventCreate(&cur.ev_done); }
                Ctx::check(cudaEventRecord(cur.ev_launch, cur.stream), "event launch");
                if (cur.stage_timing) {
                    for (int i = 0; i < 7; i++) if (!cur.ev_stage[i]) cudaEventCreate(&cur.ev_stage[i]);
                    Ctx::check(cudaEventRecord(cur.ev_stage[0], cur.stream), "ev stage start");
                }
                cur.launch_rest(nonce, ntrims);
                twin_next.valid = false;
            } else {
                cur.launch_trim(nonce, ghash, ntrims);
            }
            gmeta[c] = GraphMeta{};
            memcpy(gmeta[c].hash, ghash, 32);
            gmeta[c].nonce = nonce;
            gmeta[c].seq = gseq;
            gmeta[c].launch_ts = ts_it;   // T1b: per-graph wall anchor for the W>=2 path
            last_ctx = c;
            auto ts_a = std::chrono::steady_clock::now();
            t_launch_ms += std::chrono::duration<double, std::milli>(ts_a - ts_it).count();
            graphs++;

            // (a1) Periodic progress report (identical contract to baseline).
            if (progress_interval_s > 0 &&
                std::chrono::duration<double>(ts_a - last_progress).count() >= progress_interval_s) {
                last_progress = ts_a;
                printf("{\"type\":\"progress\",\"graphs\":%llu}\n", (unsigned long long)graphs);
                fflush(stdout);
            }

            // (a2) Process any recovery jobs that completed while the loop was busy.
            {
                auto jobs = recov.poll();
                if (!jobs.empty() && process_jobs(jobs)) {
                    if (walk_threads >= 2) pool.finish();   // join before exit
                    return 0;
                }
            }

            // (a3) W>=2: process completed walk items. Must run BEFORE
            // the readback_begin below: draining a completed item releases
            // that ctx's pinned buffer for the next edges D2H (handoff #5).
            if (walk_threads >= 2 && pool_drain_done()) return 0;

            // (2) Host walk of graph r-1, overlapping GPU work of r. Blocks
            // only on ctx p's own readback events.
            if (r >= 1) {
                if (walk_threads >= 2) {
                    // W>=2: enqueue the edges D2H on ctx p (its graph
                    // finished long ago under serialize_gpu=1) and hand the
                    // item to a worker. The D2H is stream-ordered before ctx
                    // p's next kernels (launch r+1 on ctx p), and the handoff
                    // inside readback_begin holds the pinned buffer until the
                    // worker has copied it out, ctx p's next D2H (iteration
                    // r+2's readback_begin) waits on the worker via rb_busy.
                    prv.readback_begin();
                    WalkItem *it = new WalkItem();
                    it->ctx = &prv;
                    it->meta = gmeta[p];
                    pool.push(it);
                } else {
                std::vector<uint64_t> edges_p;
                auto ts_rb0 = std::chrono::steady_clock::now();
                prv.readback(edges_p);
                auto ts_b = std::chrono::steady_clock::now();
                t_finish_ms += std::chrono::duration<double, std::milli>(ts_b - ts_rb0).count();
                double walk_iter_ms = 0;
                {
                    finder.set_edges(edges_p);
                    auto ts_b2 = std::chrono::steady_clock::now();
                    walk_iter_ms = std::chrono::duration<double, std::milli>(ts_b2 - ts_b).count();
                    t_walk_ms += walk_iter_ms;
                }
                // Gate timing for the pipelined loop: T_gpu from the
                // graph just read back (ctx p), T_walk from this iteration.
                if (gate_emit && wall_ms > 0) {
                    double t_gpu = prv.st_gpu_ms;
                    double t_exp = wall_ms - t_gpu;
                    fprintf(stderr, "{\"type\":\"gtiming\",\"graph\":%llu,\"nonce\":%llu,"
                                    "\"t_total_ms\":%.3f,\"t_gpu_ms\":%.3f,\"t_walk_ms\":%.3f,"
                                    "\"t_exp_ms\":%.3f,\"sync\":{\"stream_finish\":%.3f,"
                                    "\"memcpy_count\":%.3f,\"memcpy_edges\":%.3f}}\n",
                            (unsigned long long)graphs, (unsigned long long)gmeta[p].nonce,
                            wall_ms, t_gpu, walk_iter_ms, t_exp, prv.st_sync_stream_ms,
                            prv.st_sync_mcpy_count_ms, prv.st_sync_mcpy_edges_ms);
                    if (g_n >= 5) {   // first 5 graphs excluded (plan Stage-timing quantities)
                        g_total += wall_ms; g_gpu += t_gpu; g_walk += walk_iter_ms; g_exp += t_exp;
                        g_sync_stream += prv.st_sync_stream_ms;
                        g_sync_mcount += prv.st_sync_mcpy_count_ms;
                        g_sync_medges += prv.st_sync_mcpy_edges_ms;
                    }
                    g_n++;
                }
                if (submit_solutions(gmeta[p].nonce, gmeta[p].hash, gmeta[p].seq,
                                     finder.solutions, &prv)) return 0;
                // Feed the controller this iteration's
                // walk (graph r-1) and that graph's GPU time.
                maybe_adapt_ntrims(walk_iter_ms, prv.last_gpu_ms);
                }   // end W=1 walk arm (T1b: the W>=2 arm handed the item off above)
            }
        }

        // Drain: walk the last launched graph after the loop (its readback has
        // not been consumed yet, every earlier graph was walked in-loop).
        if (last_ctx >= 0) {
            Ctx &last = ctxs[last_ctx];
            if (walk_threads >= 2) {
                // the last graph goes through the pool too, then the
                // workers are joined and every completed item is processed.
                last.readback_begin();
                WalkItem *it = new WalkItem();
                it->ctx = &last;
                it->meta = gmeta[last_ctx];
                pool.push(it);
                pool.finish();          // joins workers; all items land in done
                if (pool_drain_done()) return 0;   // block-found exit
            } else {
                std::vector<uint64_t> edges_last;
                last.readback(edges_last);
                finder.set_edges(edges_last);
                submit_solutions(gmeta[last_ctx].nonce, gmeta[last_ctx].hash,
                                 gmeta[last_ctx].seq, finder.solutions, &last);
            }
        } else if (walk_threads >= 2) {
            pool.finish();
            if (pool_drain_done()) return 0;
        }

        // Wait for all in-flight recovery jobs to finish and process them.
        {
            auto jobs = recov.drain_all();
            if (!jobs.empty() && process_jobs(jobs)) return 0;
        }
        recov.stop();

        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();

        printf("graphs solved  : %llu in %.2f s  =>  %.3f graphs/s\n",
               (unsigned long long)graphs, secs, graphs / secs);
        if (churn_dbg) {
            fprintf(stderr, "{\"type\":\"job_churn_summary\",\"jobs\":%lld,\"graphs\":%llu,\"min_gpj\":%lld,\"max_gpj\":%lld,\"avg_gpj\":%.2f,\"avg_qd\":%.2f,\"max_qd\":%lld,\"overflow_drops\":%lld}\n",
                    churn.jobs, (unsigned long long)graphs,
                    churn.gpj_min, churn.gpj_max,
                    churn.jobs ? (double)churn.gpj_sum / churn.jobs : 0.0,
                    churn.jobs ? (double)churn.qd_sum / churn.jobs : 0.0,
                    churn.qd_max, churn.overflow_drops);
            fflush(stderr);
        }
        long long n_solved_all = ctxs[0].n_solved + ctxs[1].n_solved;
        if (n_solved_all > 0) {
            double per_graph_ms = 1000.0 * secs / n_solved_all;
            printf("phase breakdown: launch %.2f + walk %.2f + recover-submit %.2f + finish(sync+copy) %.2f ms/graph => wall %.2f ms\n",
                   t_launch_ms / n_solved_all, t_walk_ms / n_solved_all,
                   t_recover_ms / n_solved_all, t_finish_ms / n_solved_all, per_graph_ms);
            printf("gpu-side trim (events): %.2f ms/graph; host sync-wait: %.2f ms/graph\n",
                   (ctxs[0].t_gpu_trim_ms + ctxs[1].t_gpu_trim_ms) / n_solved_all,
                   (ctxs[0].t_trim_ms + ctxs[1].t_trim_ms) / n_solved_all);
        }
        if (gate_emit && g_n > 5) {
            double n = (double)(g_n - 5);
            fprintf(stderr, "[gate-timing] n=%lld (first 5 excluded): T_total=%.2f T_gpu=%.2f T_walk=%.2f T_exp=%.2f ms/g\n",
                    g_n - 5, g_total / n, g_gpu / n, g_walk / n, g_exp / n);
            fprintf(stderr, "[gate-sync] blocked ms/g: stream_sync(finish_trim)=%.2f memcpy_count=%.2f memcpy_edges=%.2f\n",
                    g_sync_stream / n, g_sync_mcount / n, g_sync_medges / n);
        }
        printf("42-cycles found: %llu  (expected ~%.1f at 1/42 per graph)\n",
               (unsigned long long)cycles_found, graphs / 42.0);
        printf("verify failures: %llu  (must be 0)\n", (unsigned long long)verify_failures);

        ctxs[0].destroy();
        ctxs[1].destroy();
        return verify_failures ? 1 : 0;
    }

    // count == 0 means unlimited (mining mode). Strided sharding: this process
    // mines start_nonce, start_nonce + stride, start_nonce + 2*stride, ...
    // (multi-GPU: device k gets --nonce k --stride N, disjoint shards). With a
    // pool nonce prefix (--nonce-prefix), the counter is confined to the free
    // low bits and base carries the xn prefix in its high bytes; sharding stays
    // disjoint because the mask never collapses two different counters.
    for (int r = 0; count == 0 || r < count; r++) {
        // --job-stream: consume at most one pending job per iteration boundary.
        // The in-flight graph (launched last iteration under the PREVIOUS job)
        // is not cancelled, it finishes and its cycles are emitted with the
        // OLD seq via prev_hash/prev_seq captured when it was recorded. No
        // mid-graph cancellation machinery exists; switch latency is bounded by
        // one graph (~0.25 s at 3060 rates). EOF + empty queue = graceful exit:
        // break and let the drain path below finish the in-flight graph.
        if (job_stream) {
            bool eof_now = false;
            JobLine pending;
            bool have_pending = false;
            {
                std::lock_guard<std::mutex> lk(job_mtx);
                if (!job_q.empty()) {
                    pending = job_q.front();
                    job_q.pop_front();
                    have_pending = true;
                } else {
                    eof_now = job_eof;
                }
            }
            if (have_pending) {
                apply_job(pending);   // swap key + nonce space for the NEXT launch
            } else if (eof_now) {
                break;
            }
        }

        uint64_t nonce;
        if (job_stream) {
            // Per-job counter: each job restarts its nonce space at the shard
            // offset inside that job's prefix mask. Sharding stays disjoint
            // across processes because the mask never collapses two counters.
            nonce = nonce_base | ((start_nonce + job_counter * stride) & nonce_mask);
            job_counter++;
        } else {
            nonce = nonce_base | ((start_nonce + (uint64_t)r * stride) & nonce_mask);
        }
        auto ts_it = std::chrono::steady_clock::now();   // per-iteration wall clock
        // Per-iteration wall time = this top vs the previous top.
        // Steady-state T_total for the gate quantities.
        double wall_ms = 0;
        if (have_prev_it)
            wall_ms = std::chrono::duration<double, std::milli>(ts_it - ts_prev_it).count();
        ts_prev_it = ts_it;
        have_prev_it = true;

        // (a) Launch this graph's trim asynchronously.
        std::vector<uint64_t> edges;   // filled in step (c) below
        ctx.launch_trim(nonce, mining_hash, ntrims);
        auto ts_a = std::chrono::steady_clock::now();
        t_launch_ms += std::chrono::duration<double, std::milli>(ts_a - ts_it).count();
        graphs++;

        // (a1) Periodic progress report: the host credits these deltas as EXACT
        // hashrate data. Cumulative count for this run, it resets per template,
        // and the host tracks per-solver baselines accordingly.
        if (progress_interval_s > 0 &&
            std::chrono::duration<double>(ts_a - last_progress).count() >= progress_interval_s) {
            last_progress = ts_a;
            printf("{\"type\":\"progress\",\"graphs\":%llu}\n", (unsigned long long)graphs);
            fflush(stdout);
        }

        // (a2) Process any recovery jobs that completed while the loop was busy.
        {
            auto jobs = recov.poll();
            if (!jobs.empty() && process_jobs(jobs)) return 0;
        }

        // (b) Walk the previous graph while the GPU trims this one, then hand
        // its candidate cycles to the recovery worker (non-blocking). The walk
        // uses prev_hash/prev_seq, the key under which that graph was launched
        // (a job swap since then does not re-key it; see prev_hash comment).
        auto ts_b = ts_a;   // default when there is no previous graph yet
        double walk_iter_ms = 0;   // task 1.0: this iteration's walk (graph r-1)
        if (have_prev) {
            finder.set_edges(prev_edges);
            ts_b = std::chrono::steady_clock::now();
            walk_iter_ms = std::chrono::duration<double, std::milli>(ts_b - ts_a).count();
            t_walk_ms += walk_iter_ms;

            if (submit_solutions(prev_nonce, prev_hash, prev_seq, finder.solutions, &ctx)) return 0;
        }
        auto ts_c = std::chrono::steady_clock::now();
        t_recover_ms += std::chrono::duration<double, std::milli>(ts_c - ts_b).count();

        // (c) Wait for this graph's trim and copy its edges to the host.
        int32_t nedges = ctx.finish_trim(edges);
        auto ts_d = std::chrono::steady_clock::now();
        t_finish_ms += std::chrono::duration<double, std::milli>(ts_d - ts_c).count();
        if (nedges < 0) { fprintf(stderr, "trim failed at nonce %llu\n", (unsigned long long)nonce); return 1; }

        // Gate timing: T_gpu = this graph's stage sum (filled by
        // finish_trim above), T_walk = the walk this iteration performed
        // (graph r-1), T_exp = T_total - T_gpu. JSON line per graph plus
        // window means (first 5 excluded) printed in the end-of-run summary.
        if (gate_emit && wall_ms > 0) {
            double t_gpu = ctx.st_gpu_ms;
            double t_exp = wall_ms - t_gpu;
            fprintf(stderr, "{\"type\":\"gtiming\",\"graph\":%llu,\"nonce\":%llu,"
                            "\"t_total_ms\":%.3f,\"t_gpu_ms\":%.3f,\"t_walk_ms\":%.3f,"
                            "\"t_exp_ms\":%.3f,\"sync\":{\"stream_finish\":%.3f,"
                            "\"memcpy_count\":%.3f,\"memcpy_edges\":%.3f}}\n",
                    (unsigned long long)graphs, (unsigned long long)nonce, wall_ms, t_gpu,
                    walk_iter_ms, t_exp, ctx.st_sync_stream_ms,
                    ctx.st_sync_mcpy_count_ms, ctx.st_sync_mcpy_edges_ms);
            if (g_n >= 5) {   // first 5 graphs excluded (plan Stage-timing quantities)
                g_total += wall_ms; g_gpu += t_gpu; g_walk += walk_iter_ms; g_exp += t_exp;
                g_sync_stream += ctx.st_sync_stream_ms;
                g_sync_mcount += ctx.st_sync_mcpy_count_ms;
                g_sync_medges += ctx.st_sync_mcpy_edges_ms;
            }
            g_n++;
        }
        // Feed the controller this iteration's walk
        // (graph r-1; 0 on the first iteration) and this graph's GPU time.
        maybe_adapt_ntrims(walk_iter_ms, ctx.last_gpu_ms);

        prev_edges.swap(edges);
        prev_nonce = nonce;
        // Capture the key + job identity under which THIS graph was launched, so
        // next iteration's walk/recovery/verify of it survive a later job swap.
        memcpy(prev_hash, mining_hash, 32);
        prev_seq = current_seq;
        have_prev = true;
    }

    // Drain: walk the final graph after the loop.
    if (have_prev) {
        auto tw0 = std::chrono::steady_clock::now();
        finder.set_edges(prev_edges);
        t_walk_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        submit_solutions(prev_nonce, prev_hash, prev_seq, finder.solutions, &ctx);   // block-found exit handled inside
    }

    // Wait for all in-flight recovery jobs to finish and process them.
    {
        auto jobs = recov.drain_all();
        if (!jobs.empty() && process_jobs(jobs)) return 0;
    }
    recov.stop();

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    printf("graphs solved  : %llu in %.2f s  =>  %.3f graphs/s\n",
           (unsigned long long)graphs, secs, graphs / secs);
    if (churn_dbg) {
        fprintf(stderr, "{\"type\":\"job_churn_summary\",\"jobs\":%lld,\"graphs\":%llu,\"min_gpj\":%lld,\"max_gpj\":%lld,\"avg_gpj\":%.2f,\"avg_qd\":%.2f,\"max_qd\":%lld,\"overflow_drops\":%lld}\n",
                churn.jobs, (unsigned long long)graphs,
                churn.gpj_min, churn.gpj_max,
                churn.jobs ? (double)churn.gpj_sum / churn.jobs : 0.0,
                churn.jobs ? (double)churn.qd_sum / churn.jobs : 0.0,
                churn.qd_max, churn.overflow_drops);
        fflush(stderr);
    }
    if (ctx.n_solved > 0) {
        double per_graph_ms = 1000.0 * secs / ctx.n_solved;
        printf("phase breakdown: launch %.2f + walk %.2f + recover-submit %.2f + finish(sync+copy) %.2f ms/graph => wall %.2f ms\n",
               t_launch_ms / ctx.n_solved, t_walk_ms / ctx.n_solved,
               t_recover_ms / ctx.n_solved, t_finish_ms / ctx.n_solved, per_graph_ms);
        printf("gpu-side trim (events): %.2f ms/graph; host sync-wait: %.2f ms/graph\n",
               ctx.t_gpu_trim_ms / ctx.n_solved, ctx.t_trim_ms / ctx.n_solved);
    }
    // Stage-timing summary (C29_STAGE_TIMING=1): the timing quantities
    // over the timed window (first 5 graphs excluded) and the per-sync-point
    // blocked means. stderr, same convention as the [stage] lines.
    if (gate_emit && g_n > 5) {
        double n = (double)(g_n - 5);
        fprintf(stderr, "[gate-timing] n=%lld (first 5 excluded): T_total=%.2f T_gpu=%.2f T_walk=%.2f T_exp=%.2f ms/g\n",
                g_n - 5, g_total / n, g_gpu / n, g_walk / n, g_exp / n);
        fprintf(stderr, "[gate-sync] blocked ms/g: stream_sync(finish_trim)=%.2f memcpy_count=%.2f memcpy_edges=%.2f\n",
                g_sync_stream / n, g_sync_mcount / n, g_sync_medges / n);
    }
    printf("42-cycles found: %llu  (expected ~%.1f at 1/42 per graph)\n",
           (unsigned long long)cycles_found, graphs / 42.0);
    printf("verify failures: %llu  (must be 0)\n", (unsigned long long)verify_failures);

    ctx.destroy();
    return verify_failures ? 1 : 0;
}
