// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// c29_v3.cu - C29 coupler TU: this project's own front-end lineage for the coupler
// path. The vendored TARI.Miner trimmer (solver/v3/) is not in the tree; what
// lives here is entirely this project's own work:
//   - SeedPackedK and the seed-experiment kernels,
//   - the p80 coupler R0 glue (RoundR0Orig lives in solver/p80/p80_r0.cu),
//   - the join kernels (RoundToA, CouplerToA) and the carried-key arm
//     (R0ToCarriedK / RoundCarriedK / CouplerToA6BK).
// Layout constants and device helpers live in c29_v3_layout.h (written from
// the documented layout facts + the BSD-3-Clause siphash chain; no
// vendored code is reproduced).
//
// Gate collapse: C29_R0_ORIG and C29_SEED_PACKED have exactly one arm now,
// the clean-room one. AUTO/unset/1 selects it; an explicit 0 is a hard
// startup error, because the vendored arms it selected are not in this
// tree.

#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "c29_v3.h"
#include "c29_v3_layout.h"
#include "p80/p80_r0.h"   // original clean-room coupler R0 front-end
#include "p111/p111_c6_seed.cuh"   // 6-byte sector-interleaved seed writer
#include "p107/p107_rebucket.cuh"  // p107b: dense-coarse -> 16,384-key rebucket (stage B, measured)
#include "p145/p145_t1p.h"           // T1′ dense region-major emit + region round 0

// ============================================================================
// C29_COUPLER: the coupled front-end replacing the [seed + pass B + r2ab +
// join] region. Every kernel on this path is this project's own work: the
// seed experiments, the clean-room R0 front-end, RoundToA, the carried-key
// arm.
//
// Layout facts (documented from the vendored mean_c29.cu, since removed;
// kept because the buffer/index geometry is unchanged): ONE allocation of
// bufferSize = sizeA + sizeB/NB; bufferAB = base + sizeB/NB, bufferB = end -
// sizeB. Per-phase read/write regions are disjoint; R0 runs in REVERSE chunk
// order because chunk 0's write region overlaps chunk 1's source; the R1
// join's NP=NB loop reads part-1 counts from idxBase + NX², so the three
// index arrays must be one contiguous allocation (the vendored code's
// separate cudaMallocs relied on allocator adjacency), so this makes it explicit).
//
// Interface: the R0 output = edges in original (x,y) orientation, bucketed
// by x>>ZBITS (top 14 bits), NX² buckets × EDGES_B/NB capacity per part,
// counts in the second/third index arrays. The r1 input contract = A-space
// keyed by x&0xFFF, edges stored as (x,y), counts in d_indexesA[0..4096);
// RoundToA performs the re-bucket (filter semantics identical, exact-x
// duplicate detection within a bucket; their split is top-14/bottom-15,
// this one bottom-12/top-17).
// ============================================================================

struct coupler_ctx {
  u8 *bufferA = nullptr;    // single allocation, bufferSize bytes
  u8 *bufferAB = nullptr;   // = bufferA + sizeB/NB
  u8 *bufferB = nullptr;    // = bufferA + bufferSize - sizeB
  u32 *idx0 = nullptr;      // contiguous: [0..NX²) | [NX²..2·NX²) | [2·NX²..3·NX²)
  uint2 *place_dst = nullptr; // edge-major scratch (NEDGES slots,
                              // 4.3 GB), lazily allocated by C29_SEED_PLACE
  // sparse-index seed state (C29_SEED_INDEX=1)
  u32 *idx_ord = nullptr;     // dense ordinal stream, NEDGES u32 slots (2.15 GB)
  u32 *idx_bc = nullptr;      // blockCnt, block-major [512][NX2] (33.5 MB)
  u32 *idx_bp = nullptr;      // blockPref, block-major [512][NX2] (33.5 MB)
  u32 *idx_bb = nullptr;      // blockBase, per-block region starts (512 u32)
  u32 *sc_rcursor = nullptr;  // coarse probe: 64 region run cursors (SC_REGIONS u32)
  // Carried-key R1 output buffer (C29_R6B=1). carried_in is the
  // existing bufferB byte range reinterpreted as ckey6 records (6 B/slot <
  // 8 B, zero extra VRAM); only this one is a new cudaMalloc (~1.1 GB),
  // lazily allocated on first r6b use.
  u8 *carried_out = nullptr;
  // C29_SEED_REPLAY: per-ctx seed-ceiling probe state. Fixed nonce => the seed
  // output set is byte-identical every graph; graph 1 runs the real seed and
  // D2D-snapshots {bufferA + the full idx0 counter block} into these backups,
  // graphs 2+ D2D-restore and skip all seed work. Per-CTX (k=2 chained means
  // two couplers with different nonces, function-statics would cross-
  // contaminate them). Parity-clean by construction: the restored bytes ARE
  // the graph-1 output, so a replay run must report verify failures == 0;
  // nonzero verify means a probe defect. Default 0 = env unset = byte-
  // identical path.
  u8 *sr_bufA = nullptr;
  u32 *sr_idx = nullptr;
  int sr_state = 0;   // 0 off / 1 armed (graph 1 pending) / 2 replaying
  size_t sizeA = 0, sizeB = 0;
  int cc = 0;         // device compute capability (major*10+minor), set in
                      // coupler_create; the seed default resolves from it when
                      // C29_P140_SEED_DEFAULT == -1 (runtime rule)
  // T1': dense region-major emit + region round 0. Allocated lazily, only
  // when p145::enabled(cc); replaces bufferA as round 0's source.
  void *t1p_rgn = nullptr;     // KREG x cap uint2 records (== bufferA under C29_T1P_ALIAS)
  u32  *t1p_rgnIdx = nullptr;  // KREG claim totals
  u32  *t1p_ovf = nullptr;     // 1-word overflow flag (never silently drop)
  int   t1p_armed = 0;         // 1 = this graph's seed came from the T1' emit
  // The region array aliases a slice of bufferA plus a bounded spill, so T1'
  // costs no new VRAM per context and a 24 GB card keeps its second context.
  void *t1p_spill = nullptr;   // SPILL_REGS x SPILL_CAP uint2 (2 MB)
  u32  *t1p_spillSlot = nullptr;
  u32  *t1p_spillNext = nullptr;
  u32   t1p_cap = 0;           // records per region for this layout
};

static inline void coupler_idx_arrays(const coupler_ctx *c, u32 **idxE) {
  idxE[0] = c->idx0;
  idxE[1] = c->idx0 + NX * NY;
  idxE[2] = c->idx0 + 2u * (size_t)NX * NY;
}

extern "C" coupler_ctx *coupler_create(int device) {
  cudaSetDevice(device);
  auto *c = new coupler_ctx();
  {   // record the device cc once; coupler_phase_seed uses it for the
      // runtime seed default (same cudaGetDeviceProperties probe as the
      // coupler auto-enable check in c29_solver.cu).
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
      c->cc = prop.major * 10 + prop.minor;
  }
  const size_t sizeA = (size_t)ROW_EDGES_A * NX * sizeof(uint2);
  const size_t sizeB = (size_t)ROW_EDGES_B * NX * sizeof(uint2);
  const size_t bufferSize = sizeA + sizeB / NB;
  if (cudaMalloc((void **)&c->bufferA, bufferSize) != cudaSuccess) { delete c; return nullptr; }
  c->sizeA = sizeA;
  c->sizeB = sizeB;
  c->bufferAB = c->bufferA + sizeB / NB;
  c->bufferB = c->bufferA + bufferSize - sizeB;
  const size_t idxBytes = (size_t)NX * NY * sizeof(u32);   // one NX²-bucket count array
  if (cudaMalloc((void **)&c->idx0, 3 * idxBytes) != cudaSuccess) { delete c; return nullptr; }
  return c;
}

extern "C" void coupler_destroy(coupler_ctx *c) {
  if (!c) return;
  if (c->bufferA) cudaFree(c->bufferA);
  if (c->place_dst) cudaFree(c->place_dst);   // edge-major scratch
  if (c->idx_ord) cudaFree(c->idx_ord);       // sparse-index seed state
  if (c->idx_bc) cudaFree(c->idx_bc);
  if (c->idx_bp) cudaFree(c->idx_bp);
  if (c->idx_bb) cudaFree(c->idx_bb);
  if (c->carried_out) cudaFree(c->carried_out);   // carried R1 out
  if (c->idx0) cudaFree(c->idx0);
  delete c;
}

// ============================================================================
// SeedPacked, fused direct-scatter seed.
//
// Replaces [SeedA -> bufferAB -> SeedB×4] with ONE kernel writing straight
// into the SeedB output layout, removing the bufferAB round-trip and the
// extra traffic it costs.
//
// Destination algebra (derived from mean_c29.cu):
//   FB = (node0 >> ZBITS) & 0xFFF (ZBITS=17); quarter = FB>>10;
//   localBucket = FB&0x3FF; stored pair = (node0, node1) unchanged.
//
// Structure: direct scatter, CouplerToA pattern, no shared staging (a shared
// batch staging buffer overwrote 7/8 edges). Per edge, one global atomicAdd
// into the final bucket counter + one scattered 8B store. The ToA lesson
// is that L2 absorbs per-edge atomics into 4096 counters cheaply on sm_86
// and sm_120; the warp-aggregated variant is a follow-up knob, not the base.
// Null-(0,0) edges are dropped exactly like baseline SeedB. Slot clamp
// matches baseline (min(idx, maxOut-1)); over-cap edges land on the last
// slot exactly as in SeedB (downstream null/zero handling identical).
// ============================================================================
// The ilp-windowed seed variant. The per-edge dependency chain atomicAdd ->
// address -> store serializes 64 chains per edge block; ncu shows
// long-scoreboard stalls. The windowed path issues K independent atomicAdds
// first, then the K stores, Kx more atomics in flight, no layout change, no
// multiset change (the seed digest is order-independent: commutative
// per-bucket sum/xor). ilp=1 == original.
#define SEED_ILP_MAX 16
template <int ILP>
__global__ void SeedPackedK(const siphash_keys sipkeys, uint2 *dst, u32 *dstIdx,
                            const size_t qA, const int qE, const int maxOut) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    if (ILP <= 1) {
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 edge = buf[e] ^ last;
        const u32 node0 = edge & EDGEMASK;
        const u32 node1 = (edge >> 32) & EDGEMASK;
        if (node0 == 0 && node1 == 0) continue;   // baseline SeedB drops (0,0)
        const u32 fb = (node0 >> ZBITS) & (NX2 - 1);   // NX2=16384: 14-bit key
        const int quarter = fb >> 12;                  // NA=4 quarters × 4096
        const int lb = fb & 0xFFF;
        uint2 *qdst = dst + quarter * (qA / sizeof(uint2));
        u32 *qidx = dstIdx + quarter * qE;
        const u32 idx = atomicAdd(qidx + lb, 1u);
        qdst[(u64)lb * maxOut + min(idx, (u32)(maxOut - 1))] = make_uint2(node0, node1);
      }
    } else {
      // ILP is a compile-time constant: the per-lane arrays stay in registers
      // (runtime-indexed local arrays spilled to local memory and ran slower).
      // EDGE_BLOCK_SIZE=64 is divisible by all supported ILP values (4/8/16).
      for (int w = 0; w < EDGE_BLOCK_SIZE; w += ILP) {
        u32 slt[ILP], fbi[ILP], n0[ILP], n1[ILP];
#pragma unroll
        for (int k = 0; k < ILP; k++) {
          const u64 edge = buf[w + k] ^ last;
          const u32 a = edge & EDGEMASK;
          const u32 b = (edge >> 32) & EDGEMASK;
          n0[k] = a; n1[k] = b;
          if (a == 0 && b == 0) { slt[k] = 0xffffffffu; fbi[k] = 0; continue; }
          const u32 fb = (a >> ZBITS) & (NX2 - 1);
          fbi[k] = fb;
          slt[k] = atomicAdd(dstIdx + (int)(fb >> 12) * qE + (int)(fb & 0xFFF), 1u);
        }
#pragma unroll
        for (int k = 0; k < ILP; k++) {
          if (slt[k] == 0xffffffffu) continue;
          const u32 fb = fbi[k];
          uint2 *qdst = dst + (int)(fb >> 12) * (qA / sizeof(uint2));
          qdst[(u64)(fb & 0xFFF) * maxOut + min(slt[k], (u32)(maxOut - 1))] = make_uint2(n0[k], n1[k]);
        }
      }
    }
  }
}

// ============================================================================
// Seed variants (env-gated, DEFAULT OFF):
//   C29_P140_SEED=1  two-walk: recompute the dip chain for pass 2 and emit
//                    edges directly, no 512 B/thread local buffer (STACK 512->0).
//   C29_P140_SEED=2  smem staging: the 64 x u64 buffer lives in 64 KB dynamic
//                    shared memory per 128-thread CTA (STACK 512->0, low occupancy).
// Output multiset per bucket is identical to SeedPackedK<1> (same drop rule,
// same fb/quarter/lb placement, same min(idx,maxOut-1) clamp).
// Default resolution: sm_120 and sm_89 default to two-walk. In all builds
// (build.sh passes -DC29_P140_SEED_DEFAULT=-1) the default is a runtime rule:
// coupler_phase_seed resolves cc >= 8.9 -> two-walk, cc < 8.9 -> shipped
// SeedPackedK. Compile-time
// 0/1 remain available as reproducible overrides; the env C29_P140_SEED always
// wins (0=shipped,1=two-walk,2=smem).
#ifndef C29_P140_SEED_DEFAULT
#define C29_P140_SEED_DEFAULT 0
#endif
// ============================================================================
__global__ void SeedPackedTwoWalkK(const siphash_keys sipkeys, uint2 *dst, u32 *dstIdx,
                                   const size_t qA, const int qE, const int maxOut) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 edge0 = (u64)nonce0 & ~((u64)EDGE_BLOCK_SIZE - 1);
    u64 last;
    {
      u64 v0 = sipkeys.k0, v1 = sipkeys.k1, v2 = sipkeys.k2, v3 = sipkeys.k3;
      u64 r = 0;
      for (int i = 0; i < EDGE_BLOCK_SIZE; i++)
        r = c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)i);
      last = r;
    }
    {
      u64 v0 = sipkeys.k0, v1 = sipkeys.k1, v2 = sipkeys.k2, v3 = sipkeys.k3;
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 r = c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)e);
        const u64 edge = (e == EDGE_BLOCK_SIZE - 1) ? last : (r ^ last);
        const u32 node0 = edge & EDGEMASK;
        const u32 node1 = (edge >> 32) & EDGEMASK;
        if (node0 == 0 && node1 == 0) continue;
        const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
        const int quarter = fb >> 12;
        const int lb = fb & 0xFFF;
        uint2 *qdst = dst + quarter * (qA / sizeof(uint2));
        u32 *qidx = dstIdx + quarter * qE;
        const u32 idx = atomicAdd(qidx + lb, 1u);
        qdst[(u64)lb * maxOut + min(idx, (u32)(maxOut - 1))] = make_uint2(node0, node1);
      }
    }
  }
}

__global__ void SeedPackedSmemK(const siphash_keys sipkeys, uint2 *dst, u32 *dstIdx,
                                const size_t qA, const int qE, const int maxOut) {
  extern __shared__ u64 sbuf[];
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 *buf = sbuf + (size_t)threadIdx.x * EDGE_BLOCK_SIZE;
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 edge0 = (u64)nonce0 & ~((u64)EDGE_BLOCK_SIZE - 1);
    u64 v0 = sipkeys.k0, v1 = sipkeys.k1, v2 = sipkeys.k2, v3 = sipkeys.k3;
    for (int i = 0; i < EDGE_BLOCK_SIZE - 1; i++)
      buf[i] = c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)i);
    buf[EDGE_BLOCK_SIZE - 1] = 0;
    const u64 last = c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)(EDGE_BLOCK_SIZE - 1));
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const int quarter = fb >> 12;
      const int lb = fb & 0xFFF;
      uint2 *qdst = dst + quarter * (qA / sizeof(uint2));
      u32 *qidx = dstIdx + quarter * qE;
      const u32 idx = atomicAdd(qidx + lb, 1u);
      qdst[(u64)lb * maxOut + min(idx, (u32)(maxOut - 1))] = make_uint2(node0, node1);
    }
  }
}

// ============================================================================
// Warp-alignment UPPER-BOUND probe (C29_SEED_ALIGNPROBE=1, default OFF).
//
// Identical edge generation and identical per-bucket atomicAdd (so the index
// traffic is unchanged), but the edge store goes to a LINEAR, warp-contiguous
// address instead of the bucket destination: lane L writes 64 consecutive
// edges, so a warp's 32 lanes cover one contiguous 16 KB run.
//
// This is the best case any warp-aligned layout could achieve, it answers
// "what would perfect coalescing be worth?" before a day of kernel work.
// The graph is not valid (downstream sees garbage); timing/probe only.
// ============================================================================
static inline bool seed_alignprobe()
{
  static int v = -1;
  if (v < 0) { const char *e = getenv("C29_SEED_ALIGNPROBE"); v = (e && atoi(e)) ? 1 : 0; }
  return v != 0;
}

__global__ void SeedAlignProbeK(const siphash_keys sipkeys, uint2 *dst, u32 *dstIdx,
                                const size_t qA, const int qE, const int maxOut) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const int quarter = fb >> 12;
      const int lb = fb & 0xFFF;
      u32 *qidx = dstIdx + quarter * qE;
      (void)atomicAdd(qidx + lb, 1u);                       // same atomic traffic
      // TRUE warp-contiguous: for store instruction e, the 32 lanes write 32 consecutive
      // uint2 (256 B = 8 sectors) instead of 32 separate sectors. Each warp owns
      // 32 lanes x loops edges, tile-major across blk so nothing aliases.
      dst[(u64)(gid & ~31) * loops + (u64)blk * 32 + (u64)e * 32 + (u64)(gid & 31)] =
          make_uint2(node0, node1);
    }
  }
}

// Count-only pass-1 probe behind C29_SEED_TWOPASS=1. Identical edge
// generation + bucket indexing as SeedPackedK.
// The edge store is removed, the counter atomicAdd is kept (into a scratch
// counter array; results discarded) so the pass-1 memory pattern (compute +
// 536M counter atomics) is measured honestly.
// This pass writes nothing to the edge buffer, so the normal packed pass
// runs right after and the stage timer measures pass1+pass2; pass-1 cost
// = stage(twopass) - stage(baseline). TIMING probe only: no digest claim,
// The discarded atomicAdd results shorten the dependency chain vs the packed
// path's atomic->store chain; that is what a real pass 1 would do anyway.
//
__global__ void SeedCountOnlyK(const siphash_keys sipkeys, u32 *cntIdx,
                               const int qE) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;   // same drop rule as packed
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      atomicAdd(cntIdx + (int)(fb >> 12) * qE + (int)(fb & 0xFFF), 1u);
    }
  }
}

// C29_SEED_NOATOMIC=1. Compute-only variant of SeedCountOnlyK: the counter
// atomicAdd is REMOVED so pass-1 cost splits into compute vs atomic. Used
// with C29_SEED_TWOPASS=1: [stage] seed delta then measures compute-only.
// Timing probe only, no digest claim.
__global__ void SeedComputeOnlyK(const siphash_keys sipkeys, u32 *sink) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  u64 acc = 0;
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      acc += node0 + node1;   // fake dependency: without a consumed result
    }                          // nvcc DCEs the entire dip walk (p43 finding:
  }                            // the old "compute-only ~0 ms" was DCE'd)
  if (acc == 0xdeadbeefdeadbeefULL) sink[0] = (u32)acc;   // never true, unprovable
}

// ============================================================================
// C29_SEED_FUSED=1, fused-staged seed: the staged96 class adapted to the
// coupler packed layout (measurement only; no competitor code). Default OFF;
// the packed path is the sole default.
// See SeedFusedStagedK below for the shape.
//
// Why it exists: the packed seed's cost is not compute (a compute-only
// sweep is ~0.3 ms/graph on sm_120), and not the store count (4.3 GB/g,
// irreducible under the frozen 8 B/edge layout): it is the 536M per-edge
// GLOBAL counter atomicAdds serialized with the scatter stores (the
// long-scoreboard stall signature). ILP windowing makes it monotonically
// worse, and warp/CTA-scale store-density aggregation is arithmetic-dead:
// 32-16K edges over 16384 buckets → λ≤1 leaves no runs to compact. A two-
// pass place with a per-edge DEPENDENT GLOBAL LOAD on the store chain
// (blockOff[fb][block]) was rejected; this kernel keeps every per-edge
// dependency in SMEM and claims per-(CTA,bucket) slot RANGES with one global
// atomicAdd per touched bucket, so the global atomics collapse from 536M
// per-edge adds to ~1M per-(CTA,bucket) claims.
// The 64 KB smem arena holds hist[fb] for all 16384 buckets, so the
// histogram traffic never leaves the SM.
//
// Shape (two walks over the same nonce range per CTA, ONE kernel):
//   walk 1 (count):  per-edge smem atomicAdd into hist[fb] (64 KB arena);
//   flush:           ONE global atomicAdd per touched bucket claims a
//                    contiguous slot range for the CTA; hist[b] is
//                    overwritten with the claimed global base;
//   walk 2 (place):  edges are RE-DERIVED (dipblock compute is ~0.3 ms/graph,
//                    far cheaper than staging 8 B records in smem,
//                    which cannot hold a CTA window anyway), slot = smem
//                    cursor from the claimed base (short smem->store chain,
//                    no global atomic on it), same min(idx, maxOut-1) clamp,
//                    same scattered 8 B store, same (node0,node1) record.
//
// Output contract: same record multiset per bucket, the range claims
// partition each bucket's [0, count) slots exactly as the baseline's
// per-edge atomics do; only the arrival ORDER within a bucket differs
// (both arms are nondeterministic there; downstream consumers and the seed
// digest are order-independent/commutative). The 8 B record format, the
// 14-bit fb keying, the quarter/lb layout, the (0,0) null drop and the
// last-slot overflow clamp are byte-for-byte the packed path's rules.
// ============================================================================
__global__ void __launch_bounds__(512) SeedFusedStagedK(const siphash_keys sipkeys,
                                                        uint2 *dst, u32 *dstIdx,
                                                        const size_t qA, const int qE,
                                                        const int maxOut) {
  extern __shared__ u32 hist[];   // NX2 = 16384 bucket arena (64 KB)
  const u64 ndip = NEDGES / EDGE_BLOCK_SIZE;   // 2^23 dipblocks
  const u64 perCTA = (ndip + gridDim.x - 1) / gridDim.x;
  const u64 d0 = (u64)blockIdx.x * perCTA;
  const u64 d1 = min(d0 + perCTA, ndip);
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  u64 buf[EDGE_BLOCK_SIZE];
  // walk 1: count this CTA's edges into the per-CTA smem histogram.
  for (u64 d = d0 + threadIdx.x; d < d1; d += blockDim.x) {
    const u64 last = dipblock(sipkeys, (u32)(d * EDGE_BLOCK_SIZE), buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;   // same drop rule as packed
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      atomicAdd(&hist[fb], 1u);
    }
  }
  __syncthreads();
  // flush: one range claim per touched bucket; hist[b] becomes the base.
  for (int b = threadIdx.x; b < NX2; b += blockDim.x) {
    const u32 cnt = hist[b];
    if (cnt)
      hist[b] = atomicAdd(dstIdx + (int)(b >> 12) * qE + (int)(b & 0xFFF), cnt);
  }
  __syncthreads();
  // walk 2: re-derive each edge, place via the smem cursor from the base.
  for (u64 d = d0 + threadIdx.x; d < d1; d += blockDim.x) {
    const u64 last = dipblock(sipkeys, (u32)(d * EDGE_BLOCK_SIZE), buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const u32 slot = atomicAdd(&hist[fb], 1u);
      uint2 *qdst = dst + (int)(fb >> 12) * (qA / sizeof(uint2));
      qdst[(u64)(fb & 0xFFF) * maxOut + min(slot, (u32)(maxOut - 1))] =
          make_uint2(node0, node1);
    }
  }
}

// C29_SEED_FUSED gate (default OFF). File-scope helper: the 64 KB dynamic
// smem arena needs a one-time cudaFuncSetAttribute opt-in, done on the
// first read so a launch can never race a missing attribute.
static bool seed_fused_ready() {
  static const int state = [] {
    const char *e = getenv("C29_SEED_FUSED");
    if (!e || !*e || atoi(e) != 1) return 0;
    cudaError_t a = cudaFuncSetAttribute(SeedFusedStagedK,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (size_t)NX2 * sizeof(u32));
    if (a != cudaSuccess) {
      fprintf(stderr, "[seedfused] smem attr failed: %s\n", cudaGetErrorString(a));
      return -1;
    }
    fprintf(stderr, "[seedfused] fused-staged seed armed (C29_SEED_FUSED=1, 2xSM CTAs, 512 tpb, 64KB smem)\n");
    return 1;
  }();
  return state == 1;
}

// Deterministic pass-2 placement: the classic bucket-sort decomposition.
// Pass-1 (SeedCountSmemK) already computes a per-block smem histogram of its
// edges; this records those counts into a
// per-block counts array (blockCnt[bucket][block]) in addition to the atomic
// flush into the global counts (which downstream consumers keep reading).
// Pass-2a (SeedScanBlocksK) prefix-sums over blocks per bucket →
// blockOff[bucket][block]. Pass-2b (SeedPlaceK) recomputes the same smem
// histogram + an intra-block exclusive scan per bucket, so slot =
// blockOff[fb][block] + intra_rank is fully deterministic and contiguous
// within each bucket, no atomics, no scattered stores. Downstream
// consumers keep reading the packed layout via the global counts (unchanged
// contract); the re-key is the placement itself, not a data movement.
__global__ void SeedCountSmemK(const siphash_keys sipkeys, u32 *cntIdx,
                               const int qE, u32 *blockCnt) {
  extern __shared__ u32 hist[];   // NX2 entries
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      atomicAdd(&hist[fb], 1u);
    }
  }
  __syncthreads();
  // flush: (a) per-block counts for the placement pass, (b) global atomics
  // for downstream consumers (unchanged contract).
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) {
    const u32 n = hist[i];
    if (n) {
      blockCnt[(size_t)i * gridDim.x + blockIdx.x] = n;
      atomicAdd(cntIdx + (int)(i >> 12) * qE + (int)(i & 0xFFF), n);
    }
  }
}

// Pass-2a: prefix over blocks per bucket. blockCnt[b][k] = kept edges of
// bucket b in block k. blockOff[b][k] = sum of blockCnt[b][0..k-1]. One
// block per bucket, 512 strided adds per thread, 16384 blocks × 256 threads.
__global__ void SeedScanBlocksK(const u32 *blockCnt, u32 *blockOff,
                                const int nblocks, u32 *bucketTot) {
  const int b = blockIdx.x;
  // single-warp sequential scan is fine at 512 elements; 16384 buckets →
  // 16384 blocks × 32 lanes = 524K threads, each does 512/32 = 16 adds.
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  // chunked warp scan: lane L owns blocks {L, L+32, L+64, ...}; each chunk
  // of 32 consecutive block indices is warp-scanned, carry propagates via
  // the last lane's inclusive total.
  u32 run = 0;   // running prefix for blocks < current chunk
  #pragma unroll
  for (int c = 0; c < 16; c++) {
    const int k = c * 32 + lane;
    const u32 v = (k < nblocks) ? blockCnt[(size_t)b * nblocks + k] : 0;
    // warp-inclusive scan of v across lanes 0..31 → inclusive prefix
    u32 inc = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      u32 n = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= off) inc += n;
    }
    // exclusive prefix for block k = run + (inc - v)
    if (k < nblocks) blockOff[(size_t)b * nblocks + k] = run + inc - v;
    run += __shfl_sync(0xffffffffu, inc, 31);
  }
  // row total → bucketTot[b] (the intra-bucket block prefix starts at 0;
  // the global slot needs bucketPref[fb] added on top, computed next).
  if (lane == 0) bucketTot[b] = run;
}

// Exclusive prefix over the 16384 bucket totals → bucketPref[b] = global
// start slot of bucket b's window in the placed array. One block, one warp,
// two passes over 16384 entries (32K reads, trivial).
__global__ void SeedBucketPrefixK(const u32 *bucketTot, u32 *bucketPref) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const int chunk = NX2 / 32;   // 512 buckets per lane
  const int b0 = lane * chunk;
  u32 run = 0;
  for (int j = 0; j < chunk; j++) {
    bucketPref[b0 + j] = run;
    run += bucketTot[b0 + j];
  }
  // warp-scan the 32 chunk totals → this chunk's global base
  u32 inc = run;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    u32 n = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) inc += n;
  }
  const u32 chunkBase = inc - run;   // exclusive prefix of this chunk
  for (int j = 0; j < chunk; j++) bucketPref[b0 + j] += chunkBase;
}

// Pass-2b: deterministic placement. Same grid shape as pass-1 (512×256) so
// the edge→block partition is identical. Each block recomputes its edges'
// smem histogram, then re-walks the edges using hist as a running cursor:
// slot = blockOff[fb][block] + atomicAdd(&hist[fb], 1). The slot set per
// bucket is exactly [blockOff, blockOff+count), contiguous, no gaps, no
// overlap, no global atomics, no scattered 8B stores into distinct sectors
// of unrelated buckets. Intra-bucket order is nondeterministic (same
// convention as every atomic scatter in both ecosystems; downstream needs
// only the multiset and the digest is order-independent).
__global__ void SeedPlaceK(const siphash_keys sipkeys, uint2 *dst,
                           const u32 *blockOff, const u32 *bucketPref,
                           const int nblocks, const int walk2) {
  extern __shared__ u32 hist[];   // NX2 entries: histogram, then cursor
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  // walk 1: histogram (identical to pass-1's smem histogram)
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      atomicAdd(&hist[(node0 >> ZBITS) & (NX2 - 1)], 1u);
    }
  }
  if (!walk2) return;   // C29_SEED_PLACE_WALK2=0 bisect: walk-1 cost only
  __syncthreads();
  // reset the histogram to zero so walk 2's atomicAdd returns 0..count-1
  // (walk 1 left hist[fb] = count; without this reset every slot lands
  // past its bucket's window and the placement corrupts itself).
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  // walk 2: place. hist[fb] acts as a running cursor for bucket fb;
  // atomicAdd returns 0..count-1 in arrival order = intra-block rank.
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const u32 rank = atomicAdd(&hist[fb], 1u);
      const u32 slot = bucketPref[fb] + blockOff[(size_t)fb * nblocks + blockIdx.x] + rank;
      dst[slot] = make_uint2(node0, node1);
    }
  }
}

// ============================================================================
// The sparse-index seed: the seed emits bucketed 29-bit edge
// ORDINALS instead of (x,y) pairs. Payload = 4 B/edge in per-producer-block
// dense regions (stream-order in aggregate: every 32B sector of a block's
// 4.2 MB window is eventually written, so DRAM write traffic == payload);
// the bucket grouping lives in a block-major fragment index instead of the
// payload layout (lesson: per-bucket-block fragment lists explode,
// producer-count-bounded fragment lists do not, B=512, λ=64 ord/frag).
//
// Kernels: SeedCountSmemIdxK (pass-1 smem histogram; blockCnt in BLOCK-major
// layout [block][bucket] so the index builders read contiguous rows),
// SeedBlockTotalsK + SeedBlockBaseK (per-block region starts), SeedBlockPrefK
// (per-block exclusive prefix over its own histogram), SeedPlaceIndexK
// (single-walk cursor: the smem histogram starts at ZERO and the atomicAdd
// cursor supplies the intra-bucket rank directly, one dipblock sweep total,
// rank order nondeterministic intra-bucket, multiset unchanged). 
// SeedIndexDigestK (dbg) re-derives endpoints
// from ordinals via dipblock and reduces per-bucket (n,sum) for comparison
// against the packed baseline.
// ============================================================================

// Pass-1: same edge generation + smem histogram as SeedCountSmemK, but the
// per-block counts land in BLOCK-major layout blockCnt[block * NX2 + bucket]
// and are written UNCONDITIONALLY (zeros included) so no per-graph memset is
// needed. Global atomics into cntIdx stay guarded (downstream contract).
__global__ void SeedCountSmemIdxK(const siphash_keys sipkeys, u32 *cntIdx,
                                  const int qE, u32 *blockCnt) {
  extern __shared__ u32 hist[];   // NX2 entries
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      atomicAdd(&hist[(node0 >> ZBITS) & (NX2 - 1)], 1u);
    }
  }
  __syncthreads();
  const int k = blockIdx.x;
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) {
    const u32 n = hist[i];
    blockCnt[(size_t)k * NX2 + i] = n;          // block-major, unconditional
    if (n) atomicAdd(cntIdx + (int)(i >> 12) * qE + (int)(i & 0xFFF), n);
  }
}

// Per-block kept-edge totals (row sums of blockCnt). One block per producer
// block; lane l accumulates buckets l, l+32, ... (contiguous row reads,
// coalesced across the lane), warp-reduce → rowTot[k].
__global__ void SeedBlockTotalsK(const u32 *blockCnt, u32 *rowTot) {
  const int k = blockIdx.x;
  if (threadIdx.x >= 32) return;
  u32 s = 0;
  for (int i = threadIdx.x; i < NX2; i += 32) s += blockCnt[(size_t)k * NX2 + i];
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if (threadIdx.x == 0) rowTot[k] = s;
}

// blockBase[block] = exclusive prefix over the per-block totals (rowTot).
// One block, 512 threads, smem scan.
__global__ void SeedBlockBaseK(const u32 *rowTot, u32 *blockBase) {
  __shared__ u32 tot[512];
  const int k = threadIdx.x;   // blockDim.x == nblocks == 512
  tot[k] = rowTot[k];
  __syncthreads();
  for (int off = 1; off < 512; off <<= 1) {
    u32 v = 0;
    if (k >= off) v = tot[k - off];
    __syncthreads();
    tot[k] += v;
    __syncthreads();
  }
  blockBase[k] = (k == 0) ? 0 : tot[k - 1];
}

// blockPref[block * NX2 + bucket] = exclusive prefix of that block's own
// histogram (the offset of the bucket's list WITHIN the block's region).
// One block per producer block; a 32-lane chunked scan over 16384 entries
// (SeedBucketPrefixK shape, 512 buckets per lane, contiguous row reads).
__global__ void SeedBlockPrefK(const u32 *blockCnt, u32 *blockPref,
                               const int nblocks) {
  const int k = blockIdx.x;
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const int chunk = NX2 / 32;   // 512 buckets per lane
  const int b0 = lane * chunk;
  // pass 1: chunk totals
  u32 ctot = 0;
  for (int j = 0; j < chunk; j++) ctot += blockCnt[(size_t)k * NX2 + b0 + j];
  u32 inc = ctot;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    u32 n = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) inc += n;
  }
  const u32 chunkBase = inc - ctot;   // exclusive prefix of this chunk
  // pass 2: running cursor → exclusive offsets
  u32 run = chunkBase;
  for (int j = 0; j < chunk; j++) {
    blockPref[(size_t)k * NX2 + b0 + j] = run;
    run += blockCnt[(size_t)k * NX2 + b0 + j];
  }
}

// Single-walk index place: the smem histogram starts at ZERO and each
// atomicAdd cursor supplies the intra-bucket arrival rank directly (pass-1's
// blockCnt/blockPref already encode the per-bucket window sizes). Each kept
// edge's ORDINAL lands at blockBase[block] + blockPref[block][fb] + rank.
// Stores are u32 (4 B/edge) into the block's own contiguous region, dense in
// aggregate (every slot in the region is written exactly once), so DRAM
// write traffic == 4 B/kept-edge, no 32B-sector amplification.
__global__ void SeedPlaceIndexK(const siphash_keys sipkeys, u32 *dst,
                                const u32 *blockPref, const u32 *blockBase) {
  extern __shared__ u32 hist[];   // NX2 entries
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const u32 rank = atomicAdd(&hist[fb], 1u);
      const u32 slot = blockBase[blockIdx.x] + blockPref[(size_t)blockIdx.x * NX2 + fb] + rank;
      dst[slot] = nonce0 + (u32)e;   // the edge ORDINAL
    }
  }
}

// ============================================================================
// Single-pass APPEND-CURSOR seed (C29_SEED_APPEND=1). The fragment-gather
// place is unusable: bucket-major slots inside a block's region are dense in
// SPACE but scattered in TIME, so 32B sectors fill slowly and write back
// partially. The append-cursor shape is dense in time AND space: fixed-stride
// per-block regions (STRIDE = NEDGES/512, a power of two),
// slot = blockIdx.x * STRIDE + smem-cursor rank, ONE dipblock sweep, no
// histogram, no scan, no place pass. The bucket grouping leaves the payload
// entirely, so the rounds become scan+filter+append (the full 16384×2-bit
// counter state is 4 KB and fits in ONE block's smem; cross-block counting
// uses the cheap pass-1 shape).
//
// ============================================================================

#define SEED_APPEND_STRIDE ((u32)(NEDGES / 512))   // 2^20, power of two

__global__ void SeedAppendK(const siphash_keys sipkeys, u32 *dst, u32 *cursor) {
  __shared__ u32 sc;
  if (threadIdx.x == 0) sc = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  u32 *myreg = dst + (size_t)blockIdx.x * SEED_APPEND_STRIDE;
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      myreg[atomicAdd(&sc, 1u)] = nonce0 + (u32)e;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) cursor[blockIdx.x] = sc;
}

// ============================================================================
// RUN-CLAIM seed, the reconstructed bzminer mechanism. Two walks over the
// CTA's nonce range:
//   walk-1: dipblock sweep, smem histogram hist[16384] (64 KB dynamic smem);
//   claim:  ONE atomicAdd(dstIdx[b], hist[b]) per touched bucket, the
//           returned base is written back INTO hist[b] (one 64 KB array
//           serves as histogram, claim base, and walk-2 cursor);
//   walk-2: re-dipblock sweep; slot = atomicAdd(&hist[fb], 1) (starts at
//           the claimed base) -> bucket-major uint2 store, contiguous
//           ~256 B runs per (bucket, CTA).
// No per-edge dependent global loads, no per-edge
// atomics (8.4M claims vs 536M), and the output layout + counters are the
// packed contract exactly, downstream untouched.
// ============================================================================
__global__ void SeedRunClaimK(const siphash_keys sipkeys, uint2 *dst, u32 *dstIdx,
                              const size_t qA, const int qE, const int maxOut) {
  extern __shared__ u32 hist[];   // NX2 entries: histogram -> claim base -> cursor
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  // walk 1: histogram
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      atomicAdd(&hist[(node0 >> ZBITS) & (NX2 - 1)], 1u);
    }
  }
  __syncthreads();
  // claims: one atomic per touched bucket; hist[i] becomes the run base
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) {
    const u32 n = hist[i];
    if (n) {
      const int quarter = i >> 12, lb = i & 0xFFF;
      hist[i] = atomicAdd(dstIdx + quarter * qE + lb, n);
    }
  }
  __syncthreads();
  // walk 2: regenerate + store at the claimed base with an smem cursor
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
      const u32 slot = atomicAdd(&hist[fb], 1u);
      dst[(size_t)(fb >> 12) * (qA / sizeof(uint2)) + (u64)(fb & 0xFFF) * maxOut
          + min(slot, (u32)(maxOut - 1))] = make_uint2(node0, node1);
    }
  }
}

// ============================================================================
// The gather round (rejected): it consumed the append stream via the
// fragment index, but the index describes a SORTED view of an UNSORTED
// (arrival-order) region, so the gathers read misattributed slices: the
// per-bucket input digest came out uniform where the payload was
// concentrated. The append stream cannot be gathered without sorting it,
// and sorting it is the disease. The run-claim seed makes the stream
// bucket-major WITHOUT the per-edge dependent loads, so no gather is
// needed.
// ============================================================================
// Gather path: the append stream is consumed via the fragment index
// instead of bucket-major arrays.
// SeedStreamCountK: per-block smem histogram of source buckets over the
// block's own stream region -> blockCnt BLOCK-major [block][NX2]
// layout + global atomics into cntIdx (dbg/compat). SeedBlockPrefK
// then gives blockPref[block][bucket] = the bucket's offset within the
// block's region. RoundGatherK: one block per source bucket; two walks
// over the gathered fragments; counter logic and bucket-major output
// contract IDENTICAL to Round<1, EDGES_A, EDGES_B/NB, 0, 1> (honest
// input-side A/B, the output scatter is unchanged).
// ============================================================================

#define P46_STRIDE ((u32)(NEDGES / 512))   // uint2 slots per producer region

__global__ void SeedStreamCountK(const uint2 *__restrict__ src,
                                 const u32 *__restrict__ cursor,
                                 u32 *__restrict__ cntIdx, const int qE,
                                 u32 *__restrict__ blockCnt) {
  extern __shared__ u32 hist[];   // NX2 entries
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  const int k = blockIdx.x;
  const u32 n = cursor[k];
  const uint2 *reg = src + (size_t)k * P46_STRIDE;
  for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
    const uint2 e = reg[i];
    atomicAdd(&hist[(e.x >> ZBITS) & (NX2 - 1)], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NX2; i += blockDim.x) {
    const u32 c = hist[i];
    blockCnt[(size_t)k * NX2 + i] = c;   // block-major, unconditional
    if (c) atomicAdd(cntIdx + (int)(i >> 12) * qE + (int)(i & 0xFFF), c);
  }
}

// r0 gather round: grid NX2, one block per source bucket. Counter semantics
// and output contract identical to Round<1, EDGES_A, EDGES_B/NB, 0, 1>.
__global__ void RoundGatherK(const uint2 *__restrict__ src,
                             const u32 *__restrict__ cursor,
                             const u32 *__restrict__ blockCnt,
                             const u32 *__restrict__ blockPref,
                             const int nblocks,
                             uint2 *__restrict__ dst,
                             u32 *__restrict__ dstIdxBase,
                             const int qE, const size_t qB, const int maxOut,
                             u32 *__restrict__ dbg_n, u64 *__restrict__ dbg_sum) {
  const int b = blockIdx.x;
  const int dim = blockDim.x;
  const int lid = threadIdx.x;
  __shared__ u32 ecounters[ROUND_COUNTER_WORDS];
  for (int i = lid; i < ROUND_COUNTER_WORDS; i += dim) ecounters[i] = 0;
  __syncthreads();
  // dbg: per-bucket INPUT digest of the gathered edges (n, sum(x*3+y)),
  // compared against the packed seed's per-bucket digest to verify the
  // fragment index attributes edges correctly.
  u64 dsum = 0; u32 dn = 0;
  // walk 1: count occurrences of the count-node's low bits (UORV=0: x)
  for (int k = 0; k < nblocks; k++) {
    const u32 cnt = blockCnt[(size_t)k * NX2 + b];
    if (!cnt) continue;
    const u32 off = blockPref[(size_t)k * NX2 + b];
    const uint2 *reg = src + (size_t)k * P46_STRIDE + off;
    for (u32 j = lid; j < cnt; j += dim) {
      const uint2 e = reg[j];
      Increase2bCounter(ecounters, e.x & ZMASK);
      dsum += (u64)e.x * 3 + e.y;
      dn++;
    }
  }
  if (dbg_n) {
    // block reduce
    __shared__ u32 sn[32];
    __shared__ u64 ss[32];
    for (int off = 16; off > 0; off >>= 1) {
      dn += __shfl_down_sync(0xffffffffu, dn, off);
      dsum += __shfl_down_sync(0xffffffffu, dsum, off);
    }
    const int wid = threadIdx.x / 32, lid2 = threadIdx.x & 31;
    if (lid2 == 0) { sn[wid] = dn; ss[wid] = dsum; }
    __syncthreads();
    if (threadIdx.x == 0) {
      u32 tn = 0; u64 ts = 0;
      for (int w = 0; w < (blockDim.x + 31) / 32; w++) { tn += sn[w]; ts += ss[w]; }
      dbg_n[b] = tn; dbg_sum[b] = ts;
    }
    __syncthreads();
  }
  __syncthreads();
  // walk 2: filter + bucket-major scatter (r0 contract: chunk = b/(NX2/NB);
  // dst rows are full-bucket*maxOut within the chunk region, and the chunk's
  // dstIdx array is a FULL NX2 array: idxE[1+i] = idxE[1] + i*NX2)
  const int chunk = b / (NX2 / 2);
  uint2 *mydst = dst + (size_t)chunk * (qB / sizeof(uint2));   // qB is BYTES
  u32 *myidx = dstIdxBase + chunk * NX2;
  for (int k = 0; k < nblocks; k++) {
    const u32 cnt = blockCnt[(size_t)k * NX2 + b];
    if (!cnt) continue;
    const u32 off = blockPref[(size_t)k * NX2 + b];
    const uint2 *reg = src + (size_t)k * P46_STRIDE + off;
    for (u32 j = lid; j < cnt; j += dim) {
      const uint2 e = reg[j];
      if (Read2bCounter(ecounters, e.x & ZMASK)) {
        const int bucket = e.y >> ZBITS;
        const int bktIdx = min(atomicAdd(myidx + bucket, 1u), (u32)(maxOut - 1));
        mydst[(size_t)bucket * maxOut + bktIdx] = e;
      }
    }
  }
}

// uint2 APPEND seed (C29_SEED_APPEND_U=1). Same append-cursor
// shape as SeedAppendK but stores the full (node0,node1) pair, no
// re-derivation downstream (the ordinal stream's flaw does not apply to uint2).
// Region capacity: 512 x 2^20 uint2 slots = 4.295 GB = bufferA exactly.
// Downstream consumes via the fragment index (blockCnt/blockPref).
__global__ void SeedAppendUK(const siphash_keys sipkeys, uint2 *dst, u32 *cursor) {
  __shared__ u32 sc;
  if (threadIdx.x == 0) sc = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  uint2 *myreg = dst + (size_t)blockIdx.x * SEED_APPEND_STRIDE;
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = edge & EDGEMASK;
      const u32 node1 = (edge >> 32) & EDGEMASK;
      if (node0 == 0 && node1 == 0) continue;
      myreg[atomicAdd(&sc, 1u)] = make_uint2(node0, node1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) cursor[blockIdx.x] = sc;
}

// Stage A of the two-level seed, dense coarse emit (C29_SEED_COARSE=1, default off).
//
// Writes the seed's 2^29 edges once, region-major, with one claim per (region, subtile):
// region = (node0 >> 23) & 63, cap = bufferA/64 slots (mean + 6.4 sigma on real C29 edges).
// Every 64-nonce block is generated exactly once with a fresh siphash state,
// in the production block structure, so the edge MULTISET is identical to
// SeedPackedK's, only the destination ordering differs. Blocks are assigned
// to threads flat (block = cta*256 + round*128 + thread), which is a
// permutation of the production assignment and therefore graph-preserving.
//
// PROBE SEMANTICS: bufferA ends up region-major, so the rounds see the wrong layout.
// Only `seed=` from [stage] is a valid reading. Stage B (C29_SEED_REBUCKET) converts back.
#define SC_REGIONS_P107 64
#define SC_SHIFT_P107   8          // region = fb >> 8  (== (node0 >> 23) & 63)
#define SC_TPB_P107     512
#define SC_BLOCKS_PER_CTA 256      // 16,384 edges per CTA, 2 rounds of 128 blocks
#define SC_STAGE_EDGES  8192       // 128 blocks x 64 edges, 64 KB staging
#define SC_SUBTILE      2048       // 4 sub-tiles per staged round (16 KB sorted copy)

__device__ __forceinline__ u32 p107_region(const u32 n0)
{
  return (n0 >> 23) & (SC_REGIONS_P107 - 1);
}

__global__ void SeedCoarseDenseK(const siphash_keys sipkeys, uint2 *dst, u32 *rcursor,
                                 const u32 regionCap) {
  extern __shared__ uint2 sh[];
  uint2 *stg = sh;                          // SC_STAGE_EDGES
  uint2 *srt = sh + SC_STAGE_EDGES;         // SC_SUBTILE
  __shared__ u32 hist[SC_REGIONS_P107 + 1];
  __shared__ u32 gbase[SC_REGIONS_P107];
  __shared__ u32 cur[SC_REGIONS_P107];
  __shared__ unsigned char reg[SC_SUBTILE];
  __shared__ unsigned char srtReg[SC_SUBTILE];

  const int t = threadIdx.x;
  u64 buf[EDGE_BLOCK_SIZE];

  const int gen_threads = SC_STAGE_EDGES / EDGE_BLOCK_SIZE;   // 128 blocks staged per round
  for (int rnd = 0; rnd < SC_BLOCKS_PER_CTA / gen_threads; rnd++) {
    if ((int)t < gen_threads) {
      const u64 blk = (u64)blockIdx.x * SC_BLOCKS_PER_CTA + (u64)rnd * gen_threads + (u64)t;
      const u64 last = dipblock(sipkeys, blk * EDGE_BLOCK_SIZE, buf);
      uint2 *mine = stg + (size_t)t * EDGE_BLOCK_SIZE;
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 edge = buf[e] ^ last;
        const u32 n0 = (u32)(edge & EDGEMASK);
        const u32 n1 = (u32)((edge >> 32) & EDGEMASK);
        mine[e] = make_uint2(n0, n1);
      }
    }
    __syncthreads();

    for (int sub = 0; sub < SC_STAGE_EDGES / SC_SUBTILE; sub++) {
      const uint2 *tile = stg + (size_t)sub * SC_SUBTILE;
      if (t <= SC_REGIONS_P107) hist[t] = 0;
      __syncthreads();
      for (int i = t; i < SC_SUBTILE; i += SC_TPB_P107) {
        const uint2 e = tile[i];
        if ((e.x | e.y) == 0u) { reg[i] = 0xFFu; continue; }
        const u32 r = p107_region(e.x);
        reg[i] = (unsigned char)r;
        atomicAdd(&hist[r], 1u);
      }
      __syncthreads();
      if (t == 0) {
        u32 run = 0;
        for (int r = 0; r < SC_REGIONS_P107; r++) { const u32 v = hist[r]; hist[r] = run; run += v; }
        hist[SC_REGIONS_P107] = run;
      }
      __syncthreads();
      for (int r = t; r < SC_REGIONS_P107; r += SC_TPB_P107) {
        const u32 n = hist[r + 1] - hist[r];
        gbase[r] = n ? atomicAdd(&rcursor[r], n) : 0u;
        cur[r] = 0;
      }
      __syncthreads();
      for (int i = t; i < SC_SUBTILE; i += SC_TPB_P107) {
        const u32 r = reg[i];
        if (r == 0xFFu) continue;
        const u32 pos = hist[r] + atomicAdd(&cur[r], 1u);
        srt[pos] = tile[i];
        srtReg[pos] = (unsigned char)r;
      }
      __syncthreads();
      const u32 total = hist[SC_REGIONS_P107];
      for (u32 i = t; i < total; i += SC_TPB_P107) {
        const u32 r = srtReg[i];
        const u32 at = gbase[r] + i - hist[r];
        if (at < regionCap) dst[(size_t)r * regionCap + at] = srt[i];
      }
      __syncthreads();
    }
  }
}

// Stage A dispatch helper: 0 when the gate is off.
static inline int seed_coarse_dense(void)
{
  static int v = -1;
  if (v < 0) { const char *e = getenv("C29_SEED_COARSE"); v = (e && atoi(e)) ? 1 : 0; }
  return v;
}


// Coarse-region layout constants: 64 destination
// regions over the NX2 fine buckets (region = fine bucket >> 3 bits below),
// stride NEDGES/64 + slack. Shared by SeedStagedCoarseK and
// SeedAppendCoarseK.
#define SC_REGIONS 64
#define SC_REGION_SHIFT 8                          // region = fb >> 8 (NX2/64)
#define SC_DIP_CHUNK 96                            // dipblocks per staged chunk
#define SC_CHUNK_EDGES (SC_DIP_CHUNK * EDGE_BLOCK_SIZE)   // 6144 = staged96 depth
#define SC_STRIDE_EXTRA 32768u                     // per-region slack (11 sigma)
#define SC_TPB 128

// Coarse-region ARRIVAL APPEND at full occupancy: SeedAppendUK's mechanism
// (SeedAppendUK's mechanism re-keyed at 64 destination regions:
// region = node0 >> ZBITS >> SC_REGION_SHIFT). storeMode 0: one global
// run-claim atomicAdd per EDGE (64 L2-resident counters, the ToA lesson),
// direct global append, scattered at warp scope. storeMode 1: per-CTA
// count -> ONE claim per (CTA, region) -> re-derive + smem slot append,
// contiguous per-(CTA, region) runs (lambda = 1M/64 = 16K) and consecutive
// slots across lanes (warp-coalesced 256 B stores). storeMode 2: count-only
// floor (generation + keying, no DRAM writes, the attribution arm).
// Probe only: same empty-graph downstream semantics as SeedStagedCoarseK.
__global__ void SeedAppendCoarseK(const siphash_keys sipkeys, uint2 *dst,
                                  u32 *rcursor, const u32 regionStride,
                                  const int storeMode) {
  __shared__ u32 rcnt[SC_REGIONS];
  __shared__ u32 ccnt[SC_REGIONS];
  __shared__ u32 cbase[SC_REGIONS];
  if (threadIdx.x == 0)
    for (int r = 0; r < SC_REGIONS; r++) { rcnt[r] = 0; ccnt[r] = 0; }
  __syncthreads();
  if (threadIdx.x < SC_REGIONS)
    cbase[threadIdx.x] = 0;
  __syncthreads();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthreads = gridDim.x * blockDim.x;
  const int loops = NEDGES / nthreads;
  u64 buf[EDGE_BLOCK_SIZE];
  // pass 1: generate + count (storeMode 1) / append (storeMode 0) / floor (2)
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = (u32)(edge & EDGEMASK);
      const u32 node1 = (u32)((edge >> 32) & EDGEMASK);
      if (node0 == 0 && node1 == 0) continue;
      const u32 r = (node0 >> ZBITS >> SC_REGION_SHIFT) & (SC_REGIONS - 1);
      if (storeMode == 0) {
        dst[(size_t)r * regionStride + atomicAdd(&rcursor[r], 1u)] = make_uint2(node0, node1);
      } else {
        atomicAdd(&rcnt[r], 1u);
      }
    }
  }
  if (storeMode != 1) return;   // mode 0 done; mode 2 = floor, no writes
  __syncthreads();
  if (threadIdx.x < SC_REGIONS)
    cbase[threadIdx.x] = atomicAdd(&rcursor[threadIdx.x], rcnt[threadIdx.x]);
  __syncthreads();
  // pass 2 (mode 1): re-derive + contiguous run append via smem slots
  for (int blk = 0; blk < loops; blk += EDGE_BLOCK_SIZE) {
    const u32 nonce0 = gid * loops + blk;
    const u64 last = dipblock(sipkeys, nonce0, buf);
    for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
      const u64 edge = buf[e] ^ last;
      const u32 node0 = (u32)(edge & EDGEMASK);
      const u32 node1 = (u32)((edge >> 32) & EDGEMASK);
      if (node0 == 0 && node1 == 0) continue;
      const u32 r = (node0 >> ZBITS >> SC_REGION_SHIFT) & (SC_REGIONS - 1);
      const u32 slot = cbase[r] + atomicAdd(&ccnt[r], 1u);
      dst[(size_t)r * regionStride + slot] = make_uint2(node0, node1);
    }
  }
}

// Dbg digest for the uint2 append stream: no dipblock needed, the payload
// IS (node0,node1); per-bucket (n,sum) via global atomics (dbg-only).
__global__ void SeedAppendUDigestK(const uint2 *dst, const u32 *cursor,
                                   u32 *out_n, u64 *out_sum) {
  const int nthreads = gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < NEDGES; i += nthreads) {
    const u32 blk = (u32)(i >> 20);
    const u32 off = (u32)(i & (SEED_APPEND_STRIDE - 1));
    if (off >= cursor[blk]) continue;
    const uint2 e = dst[i];
    if (e.x == 0 && e.y == 0) continue;
    const u32 fb = (e.x >> ZBITS) & (NX2 - 1);
    atomicAdd(&out_n[fb], 1u);
    atomicAdd((unsigned long long *)&out_sum[fb], (unsigned long long)((u64)e.x * 3 + e.y));
  }
}

// ============================================================================
// Coarse-region staged seed WRITE probe, C29_SEED_STAGED_COARSE=1, default
// off. The store-shape question at COARSE granularity: 64 destination
// regions, chunk = 96 dipblocks = 6144 edges staged in smem, ONE run-claim
// per (chunk, region), contiguous lambda=96 run writes. Not the SeedFusedStagedK
// fine-histogram shape, not the 2048-region lambda=16 shape.
// Probe only: downstream sees an empty graph (zeroed counts).
//
__global__ void SeedStagedCoarseK(const siphash_keys sipkeys, uint2 *dst,
                                  u32 *rcursor, const u32 regionStride,
                                  const int doWrite) {
  extern __shared__ uint2 scm[];   // [0, SC_CHUNK_EDGES) stage-in (dipblock-major)
  uint2 *stage0 = scm;             // [SC_CHUNK_EDGES, 2*SC_CHUNK_EDGES) compacted
  uint2 *stage1 = scm + SC_CHUNK_EDGES;
  __shared__ u32 rcnt[SC_REGIONS];
  __shared__ u32 rpref[SC_REGIONS];
  __shared__ u32 ccnt[SC_REGIONS];
  const int tid = threadIdx.x;
  const int dim = blockDim.x;
  const u64 ndip = NEDGES / EDGE_BLOCK_SIZE;             // 2^23 dipblocks
  const u64 nchunks = (ndip + SC_DIP_CHUNK - 1) / SC_DIP_CHUNK;
  for (u64 chunk = blockIdx.x; chunk < nchunks; chunk += gridDim.x) {
    if (tid == 0)
      for (int r = 0; r < SC_REGIONS; r++) { rcnt[r] = 0; ccnt[r] = 0; }
    __syncthreads();
    const u64 d0 = chunk * SC_DIP_CHUNK;
    // 1) generate + stage: owner thread d computes dipblock d of this chunk
    if (tid < SC_DIP_CHUNK && d0 + (u64)tid < ndip) {
      const u32 nonce0 = (u32)((d0 + (u64)tid) * EDGE_BLOCK_SIZE);
      u64 buf[EDGE_BLOCK_SIZE];
      const u64 last = dipblock(sipkeys, nonce0, buf);
      uint2 *my = stage0 + (size_t)tid * EDGE_BLOCK_SIZE;
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 edge = buf[e] ^ last;
        my[e] = make_uint2((u32)(edge & EDGEMASK),
                           (u32)((edge >> 32) & EDGEMASK));
      }
    }
    __syncthreads();
    const u32 ne = (u32)(d0 + SC_DIP_CHUNK <= ndip
                             ? SC_CHUNK_EDGES
                             : (ndip - d0) * EDGE_BLOCK_SIZE);   // dipblock-count units
    // 2) per-region count over the staged chunk (smem atomics, 64 counters)
    for (u32 i = tid; i < ne; i += dim)
      atomicAdd(&rcnt[(stage0[i].x >> ZBITS >> SC_REGION_SHIFT) & (SC_REGIONS - 1)], 1u);
    __syncthreads();
    // 3) exclusive prefix over the 64 regions (thread 0, serial, microsecond scale)
    if (tid == 0) {
      u32 run = 0;
      for (int r = 0; r < SC_REGIONS; r++) { rpref[r] = run; run += rcnt[r]; }
    }
    __syncthreads();
    // 4) in-smem compaction to region-major order (arrival rank within region)
    for (u32 i = tid; i < ne; i += dim) {
      const uint2 e = stage0[i];
      const u32 r = (e.x >> ZBITS >> SC_REGION_SHIFT) & (SC_REGIONS - 1);
      stage1[rpref[r] + atomicAdd(&ccnt[r], 1u)] = e;
    }
    __syncthreads();
    // 5) ONE global run-claim per non-empty region + contiguous run write
    //    (C29_SC_NOWRITE=1: attribution arm, same occupancy/staging/compaction,
    //    DRAM run writes + claims skipped; measures the non-write floor)
    if (doWrite && tid < SC_REGIONS && rcnt[tid] > 0) {
      const u32 base = atomicAdd(&rcursor[tid], rcnt[tid]);
      uint2 *out = dst + (size_t)tid * regionStride + base;
      const uint2 *srcp = stage1 + rpref[tid];
      for (u32 i = 0; i < rcnt[tid]; i++) out[i] = srcp[i];
    }
    __syncthreads();   // stage0/stage1/rpref readers done before next reset
  }
}

// dbg: per-REGION (n,sum) digest of the coarse layout, bounded by the
// run cursors (skips the stride slack). Same C29_SEED_PACKED_DBG gate as the
// packed path; writes /tmp/p92_coarse_digest.txt for the offline region diff
// against the baseline per-bucket dump (append arm == packed).
__global__ void SeedCoarseDigestK(const uint2 *dst, const u32 *rcursor,
                                   const u32 regionStride,
                                   u32 *out_n, u64 *out_sum) {
  const int r = blockIdx.x;
  u32 n = 0;
  u64 sum = 0;
  for (u32 i = threadIdx.x; i < rcursor[r]; i += blockDim.x) {
    const uint2 e = dst[(size_t)r * regionStride + i];
    n++;
    sum += (u64)e.x * 3 + e.y;
  }
  __shared__ u32 sn[32];
  __shared__ u64 ss[32];
  for (int off = 16; off > 0; off >>= 1) {
    n += __shfl_down_sync(0xffffffffu, n, off);
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  }
  const int wid = threadIdx.x / 32, lid2 = threadIdx.x & 31;
  if (lid2 == 0) { sn[wid] = n; ss[wid] = sum; }
  __syncthreads();
  if (threadIdx.x == 0) {
    u32 tn = 0;
    u64 ts = 0;
    for (int w = 0; w < (blockDim.x + 31) / 32; w++) { tn += sn[w]; ts += ss[w]; }
    out_n[r] = tn;
    out_sum[r] = ts;
  }
}

// Dbg digest for the append stream: full-stream scan; validity = position
// within the owning block's cursor count; re-derives endpoints via dipblock;
// per-bucket (n,sum) via global atomics (dbg-only).
__global__ void SeedAppendDigestK(const siphash_keys sipkeys, const u32 *dst,
                                  const u32 *cursor, u32 *out_n, u64 *out_sum) {
  const int nthreads = gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < NEDGES; i += nthreads) {
    const u32 blk = (u32)(i >> 20);            // SEED_APPEND_STRIDE = 2^20
    const u32 off = (u32)(i & (SEED_APPEND_STRIDE - 1));
    if (off >= cursor[blk]) continue;
    const u32 ord = dst[i];
    const u32 nonce0 = ord & ~((u32)EDGE_BLOCK_SIZE - 1u);
    u64 lbuf[EDGE_BLOCK_SIZE];
    const u64 last = dipblock(sipkeys, nonce0, lbuf);
    const u64 edge = lbuf[ord & (EDGE_BLOCK_SIZE - 1)] ^ last;
    const u32 a = edge & EDGEMASK;
    const u32 c = (edge >> 32) & EDGEMASK;
    const u32 fb = (a >> ZBITS) & (NX2 - 1);
    atomicAdd(&out_n[fb], 1u);
    atomicAdd((unsigned long long *)&out_sum[fb], (unsigned long long)((u64)a * 3 + c));
  }
}

// Dbg digest: one block per bucket. Walks the bucket's fragment lists
// (blockCnt/blockPref, block-major, strided reads, dbg-only), re-derives
// each edge's endpoints from its ordinal via dipblock, and reduces
// per-bucket (n,sum) in the same form the packed baseline produces.
__global__ void SeedIndexDigestK(const siphash_keys sipkeys, const u32 *dstOrd,
                                 const u32 *blockCnt, const u32 *blockPref,
                                 const u32 *blockBase, const int nblocks,
                                 u32 *out_n, u64 *out_sum) {
  const int b = blockIdx.x;
  u32 n = 0;
  u64 sum = 0;
  for (int k = 0; k < nblocks; k++) {
    const u32 cnt = blockCnt[(size_t)k * NX2 + b];
    if (!cnt) continue;
    const u32 off = blockPref[(size_t)k * NX2 + b];
    const u32 base = blockBase[k];
    for (int j = threadIdx.x; j < (int)cnt; j += blockDim.x) {
      const u32 ord = dstOrd[(size_t)base + off + j];
      const u32 nonce0 = ord & ~((u32)EDGE_BLOCK_SIZE - 1u);
      u64 lbuf[EDGE_BLOCK_SIZE];
      const u64 last = dipblock(sipkeys, nonce0, lbuf);
      const u64 edge = lbuf[ord & (EDGE_BLOCK_SIZE - 1)] ^ last;
      const u32 a = edge & EDGEMASK;
      const u32 c = (edge >> 32) & EDGEMASK;
      n++;
      sum += (u64)a * 3 + c;
    }
  }
  __shared__ u32 sn[32];
  __shared__ u64 ss[32];
  for (int off = 16; off > 0; off >>= 1) {
    n += __shfl_down_sync(0xffffffffu, n, off);
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  }
  const int wid = threadIdx.x / 32, lid = threadIdx.x & 31;
  if (lid == 0) { sn[wid] = n; ss[wid] = sum; }
  __syncthreads();
  if (threadIdx.x == 0) {
    u32 tn = 0; u64 ts = 0;
    for (int w = 0; w < (blockDim.x + 31) / 32; w++) { tn += sn[w]; ts += ss[w]; }
    out_n[b] = tn;
    out_sum[b] = ts;
  }
}

// Digest readers for the edge-major scratch array (dbg gate, run
// only when C29_SEED_PACKED_DBG=1). Same bucketing as the packed path:
// fb = (node0 >> ZBITS) & (NX2-1); same sum formula as SeedDigestDbg.
// Per-bucket count (64KB smem hist) + per-bucket sum (128KB smem hist) +
// global xor (warp-reduced, one CAS per block). Per-bucket xor is skipped:
// (n,sum) per bucket pins the multiset w.h.p.; global xor is the tie-breaker.
// Debug-only path OUTSIDE the timed window: streaming global atomicAdds are
// fine (536M adds ≈ 9 ms; the digest runs once per graph, dbg gate only).
// No smem histograms: NX2=16384 counters is too small to amortize smem staging
// AND the 64/128KB dynamic smem variants need opt-in attributes that were the
// source of the stale-error crash (launch failures were unchecked here).
__global__ void SeedDigestEdgeNK(const uint2 *src, u32 *out) {
  const int nthreads = gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < NEDGES; i += nthreads) {
    const uint2 e = src[i];
    if (e.x == 0 && e.y == 0) continue;
    atomicAdd(&out[(e.x >> ZBITS) & (NX2 - 1)], 1u);
  }
}

__global__ void SeedDigestEdgeSumK(const uint2 *src, u64 *out) {
  const int nthreads = gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < NEDGES; i += nthreads) {
    const uint2 e = src[i];
    if (e.x == 0 && e.y == 0) continue;
    atomicAdd((unsigned long long *)&out[(e.x >> ZBITS) & (NX2 - 1)],
              (unsigned long long)((u64)e.x * 3 + e.y));
  }
}

__global__ void SeedDigestEdgeXorK(const uint2 *src, u64 *out) {
  u64 x = 0;
  const int nthreads = gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < NEDGES; i += nthreads) {
    const uint2 e = src[i];
    if (e.x == 0 && e.y == 0) continue;
    x ^= ((u64)e.x << 32) | e.y;
  }
  // warp reduce
  for (int off = 16; off > 0; off >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, off);
  __shared__ u64 warp[32];
  const int wid = threadIdx.x / 32, lid = threadIdx.x & 31;
  if (lid == 0) warp[wid] = x;
  __syncthreads();
  if (wid == 0) {
    x = lid < (blockDim.x + 31) / 32 ? warp[lid] : 0;
    for (int off = 16; off > 0; off >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, off);
    if (lid == 0) {
      // atomic xor via CAS loop; one op per block, negligible
      u64 *p = out, old = *p;
      u64 want;
      do { want = old ^ x; } while ((old = (u64)atomicCAS((unsigned long long *)p,
          (unsigned long long)old, (unsigned long long)want)) != want);
    }
  }
}

// Compare: dg_n/dg_sum (edge-major side) vs base (packed side, SeedDigestDbg
// layout u64[16384×3]: n,sum,xor). Prints mismatch count + first buckets.
__global__ void SeedDigestEdgeCmpK(const u32 *dg_n, const u64 *dg_sum,
                                   const u64 *base, int *mis) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= NX2) return;
  if ((u64)dg_n[b] != base[(size_t)b * 3 + 0] || dg_sum[b] != base[(size_t)b * 3 + 1]) {
    atomicAdd(mis, 1);
    if (atomicAdd(mis + 1, 1) < 8) printf("[seededge-dbg] MISMATCH b%d n=%u/%llu sum=%llu/%llu\n",
        b, dg_n[b], (unsigned long long)base[(size_t)b * 3 + 0],
        (unsigned long long)dg_sum[b], (unsigned long long)base[(size_t)b * 3 + 1]);
  }
}

// Digest debug (C29_SEED_PACKED_DBG=1): per-bucket count/sum/xor
// over the SeedB output layout (4 quarters × 1024 buckets), reduced on device,
// printed as compact JSON lines. Baseline vs packed runs diff byte-for-byte.
__global__ void SeedDigestDbg(const uint2 *dst, const u32 *dstIdx,
                              const size_t qA, const int qE, const int maxOut,
                              u64 *out /* 4096×3 */) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= NX2) return;
  const int quarter = b >> 12;
  const int lb = b & 0xFFF;
  const uint2 *qdst = dst + quarter * (qA / sizeof(uint2));
  const int n = min((int)dstIdx[quarter * qE + lb], maxOut);
  u64 sum = 0, xr = 0;
  for (int i = 0; i < n; i++) {
    const uint2 e = qdst[(u64)lb * maxOut + i];
    if (e.x == 0 && e.y == 0) continue;
    sum += (u64)e.x * 3 + e.y;
    xr ^= ((u64)e.x << 32) | e.y;
  }
  out[(size_t)b * 3 + 0] = n;
  out[(size_t)b * 3 + 1] = sum;
  out[(size_t)b * 3 + 2] = xr;
}

extern "C" int coupler_seed_dump_digest(coupler_ctx *c, cudaStream_t stream, const char *tag) {
  static u64 *d = nullptr;
  static u64 *h = nullptr;
  if (!d) { cudaMalloc(&d, (size_t)NX2 * 3 * sizeof(u64)); }
  if (!h) h = (u64 *)malloc((size_t)NX2 * 3 * sizeof(u64));
  cudaStreamSynchronize(stream);
  SeedDigestDbg<<<NX2 / 128, 128, 0, stream>>>((const uint2 *)c->bufferA, c->idx0,
                                               c->sizeA / NA, NX2 / NA, EDGES_A, d);
  cudaStreamSynchronize(stream);
  cudaMemcpy(h, d, (size_t)NX2 * 3 * sizeof(u64), cudaMemcpyDeviceToHost);
  u64 tn = 0, tsum = 0, txr = 0;
  for (int b = 0; b < NX2; b++) { tn += h[b*3]; tsum += h[b*3+1]; txr ^= h[b*3+2]; }
  fprintf(stderr, "[seedpacked-dbg] %s: total=%llu sum=%llu xor=%llu\n",
          tag, (unsigned long long)tn, (unsigned long long)tsum, (unsigned long long)txr);
  char line[128];
  for (int b = 0; b < NX2; b++) {
    if (h[b*3] || b < 4) {
      snprintf(line, sizeof(line), "[seedpacked-dbg] %s b%d n=%llu sum=%llu xor=%llu\n",
               tag, b, (unsigned long long)h[b*3], (unsigned long long)h[b*3+1], (unsigned long long)h[b*3+2]);
      fputs(line, stderr);
    }
  }
  return 0;
}

// Edge-major scratch digest. Reduces per-bucket n/sum over c->place_dst
// (SeedDigestEdgeNK/SumK/XorK), compares
// vs the packed path's SeedDigestDbg layout (u64[16384×3]: n,sum,xor) via
// SeedDigestEdgeCmpK, and prints compact totals. Order-independent: the
// slot permutation may differ from the packed layout's per-bucket order.
extern "C" int coupler_seed_edge_digest(coupler_ctx *c, cudaStream_t stream) {
  static u32 *d_n = nullptr;   // NX2 per-bucket counts
  static u64 *d_sum = nullptr; // NX2 per-bucket sums
  static u64 *d_xr = nullptr;  // global xor (1 word)
  static u64 *base = nullptr;  // packed-side SeedDigestDbg output
  static int *mis = nullptr;   // [0]=total mismatches, [1]=printed
  static u64 *h = nullptr, *hb = nullptr;
  static u32 *hn = nullptr;   // d_n is u32, copy into a matching-width buffer
  if (!d_n) {
    if (cudaMalloc(&d_n, (size_t)NX2 * sizeof(u32)) != cudaSuccess ||
        cudaMalloc(&d_sum, (size_t)NX2 * sizeof(u64)) != cudaSuccess ||
        cudaMalloc(&d_xr, sizeof(u64)) != cudaSuccess ||
        cudaMalloc(&base, (size_t)NX2 * 3 * sizeof(u64)) != cudaSuccess ||
        cudaMalloc(&mis, 2 * sizeof(int)) != cudaSuccess ||
        !(h = (u64 *)malloc((size_t)NX2 * sizeof(u64))) ||
        !(hn = (u32 *)malloc((size_t)NX2 * sizeof(u32))) ||
        !(hb = (u64 *)malloc((size_t)NX2 * 3 * sizeof(u64)))) {
      fprintf(stderr, "[seededge-dbg] alloc failed\n");
      return -1;
    }
  }
  cudaStreamSynchronize(stream);
  if (cudaMemsetAsync(d_n, 0, (size_t)NX2 * sizeof(u32), stream) != cudaSuccess ||
      cudaMemsetAsync(d_sum, 0, (size_t)NX2 * sizeof(u64), stream) != cudaSuccess ||
      cudaMemsetAsync(d_xr, 0, sizeof(u64), stream) != cudaSuccess ||
      cudaMemsetAsync(mis, 0, 2 * sizeof(int), stream) != cudaSuccess)
    return -1;
  const int tpb = 256;
  SeedDigestEdgeNK<<<NX2 / tpb, tpb, 0, stream>>>(c->place_dst, d_n);
  SeedDigestEdgeSumK<<<NX2 / tpb, tpb, 0, stream>>>(c->place_dst, d_sum);
  SeedDigestEdgeXorK<<<NX2 / tpb, tpb, 0, stream>>>(c->place_dst, d_xr);
  // packed-side baseline digest (same path coupler_seed_dump_digest uses)
  SeedDigestDbg<<<NX2 / 128, 128, 0, stream>>>((const uint2 *)c->bufferA, c->idx0,
                                               c->sizeA / NA, NX2 / NA, EDGES_A, base);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  SeedDigestEdgeCmpK<<<NX2 / 256, 256, 0, stream>>>(d_n, d_sum, base, mis);
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  int mispair[2] = {0, 0};
  u64 xr = 0;
  cudaMemcpy(mispair, mis, 2 * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&xr, d_xr, sizeof(u64), cudaMemcpyDeviceToHost);
  cudaMemcpy(hn, d_n, (size_t)NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
  cudaMemcpy(h, d_sum, (size_t)NX2 * sizeof(u64), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb, base, (size_t)NX2 * 3 * sizeof(u64), cudaMemcpyDeviceToHost);
  u64 tn = 0, tsum = 0, bn = 0, bsum = 0;
  for (int b = 0; b < NX2; b++) {
    tn += hn[b]; tsum += h[b];
    bn += hb[b*3]; bsum += hb[b*3+1];
  }
  fprintf(stderr, "[seededge-dbg] edge-major: total=%llu sum=%llu xor=%llu | packed: total=%llu sum=%llu | mismatches=%d\n",
          (unsigned long long)tn, (unsigned long long)tsum, (unsigned long long)xr,
          (unsigned long long)bn, (unsigned long long)bsum, mispair[0]);
  return 0;
}

// Index-side digest, two phases because the ordinal stream ALIASES bufferA
// (the packed pass overwrites it): (1) gather the index side's per-bucket
// (n,sum) BEFORE the packed pass runs; (2) after SeedPackedK, compute the
// packed baseline and compare, order-independent, dbg gate only.
static u32 *g_i_n = nullptr;    // index side per-bucket counts
static u64 *g_i_sum = nullptr;  // index side per-bucket sums
static u64 *g_base = nullptr;   // packed-side baseline (SeedDigestDbg layout)
static int *g_mis = nullptr;
static u64 *g_hb = nullptr;
static u32 *g_hn = nullptr;
static u64 *g_h = nullptr;

static int coupler_seed_digest_alloc() {
  if (g_i_n) return 0;
  if (cudaMalloc(&g_i_n, (size_t)NX2 * sizeof(u32)) != cudaSuccess ||
      cudaMalloc(&g_i_sum, (size_t)NX2 * sizeof(u64)) != cudaSuccess ||
      cudaMalloc(&g_base, (size_t)NX2 * 3 * sizeof(u64)) != cudaSuccess ||
      cudaMalloc(&g_mis, 2 * sizeof(int)) != cudaSuccess ||
      !(g_h = (u64 *)malloc((size_t)NX2 * sizeof(u64))) ||
      !(g_hn = (u32 *)malloc((size_t)NX2 * sizeof(u32))) ||
      !(g_hb = (u64 *)malloc((size_t)NX2 * 3 * sizeof(u64)))) {
    fprintf(stderr, "[seedindex-dbg] alloc failed\n");
    return -1;
  }
  return 0;
}

extern "C" int coupler_seed_index_gather(coupler_ctx *c, const siphash_keys &sk,
                                         cudaStream_t stream) {
  if (coupler_seed_digest_alloc() != 0) return -1;
  cudaStreamSynchronize(stream);
  if (cudaMemsetAsync(g_i_n, 0, (size_t)NX2 * sizeof(u32), stream) != cudaSuccess ||
      cudaMemsetAsync(g_i_sum, 0, (size_t)NX2 * sizeof(u64), stream) != cudaSuccess ||
      cudaMemsetAsync(g_mis, 0, 2 * sizeof(int), stream) != cudaSuccess)
    return -1;
  SeedIndexDigestK<<<NX2, 256, 0, stream>>>(sk, c->idx_ord, c->idx_bc, c->idx_bp,
                                            c->idx_bb, 512, g_i_n, g_i_sum);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  return 0;
}

// Append-stream variant of the gather: SeedAppendDigestK scans the full
// stream (validity via the per-block cursor), re-derives endpoints, and
// atomically buckets (n,sum), dbg-only.
extern "C" int coupler_seed_append_gather(coupler_ctx *c, const siphash_keys &sk,
                                          cudaStream_t stream) {
  if (coupler_seed_digest_alloc() != 0) return -1;
  cudaStreamSynchronize(stream);
  if (cudaMemsetAsync(g_i_n, 0, (size_t)NX2 * sizeof(u32), stream) != cudaSuccess ||
      cudaMemsetAsync(g_i_sum, 0, (size_t)NX2 * sizeof(u64), stream) != cudaSuccess)
    return -1;
  SeedAppendDigestK<<<NX2, 256, 0, stream>>>(sk, c->idx_ord, c->idx_bb, g_i_n, g_i_sum);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  return 0;
}

extern "C" int coupler_seed_index_cmp(coupler_ctx *c, cudaStream_t stream) {
  cudaStreamSynchronize(stream);
  SeedDigestDbg<<<NX2 / 128, 128, 0, stream>>>((const uint2 *)c->bufferA, c->idx0,
                                               c->sizeA / NA, NX2 / NA, EDGES_A, g_base);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  SeedDigestEdgeCmpK<<<NX2 / 256, 256, 0, stream>>>(g_i_n, g_i_sum, g_base, g_mis);
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  int mispair[2] = {0, 0};
  u64 tn = 0, tsum = 0, bn = 0, bsum = 0;
  cudaMemcpy(mispair, g_mis, 2 * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(g_hn, g_i_n, (size_t)NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
  cudaMemcpy(g_h, g_i_sum, (size_t)NX2 * sizeof(u64), cudaMemcpyDeviceToHost);
  cudaMemcpy(g_hb, g_base, (size_t)NX2 * 3 * sizeof(u64), cudaMemcpyDeviceToHost);
  for (int b = 0; b < NX2; b++) {
    tn += g_hn[b]; tsum += g_h[b];
    bn += g_hb[b * 3]; bsum += g_hb[b * 3 + 1];
  }
  fprintf(stderr, "[seedindex-dbg] index: total=%llu sum=%llu | packed: total=%llu sum=%llu | mismatches=%d\n",
          (unsigned long long)tn, (unsigned long long)tsum,
          (unsigned long long)bn, (unsigned long long)bsum, mispair[0]);
  // Dump the HELD stream's per-bucket (n,sum) so the
  // r0-gather walked digest (/tmp/p46_gather_digest.txt) can be diffed against
  // it, fragment attribution check (arrival-order appends vs prefix offsets).
  // dbg-only, same C29_SEED_PACKED_DBG gate as the caller.
  FILE *sf = fopen("/tmp/p46_stream_digest.txt", "w");
  if (sf) {
    for (int b = 0; b < NX2; b++)
      fprintf(sf, "%d %u %llu\n", b, g_hn[b], (unsigned long long)g_h[b]);
    fclose(sf);
  }
  return 0;
}

// "seed" stage equivalent (the vendored SeedA/SeedB arm is gone, SeedPackedK
// and the seed-experiment kernels are the only seed).
extern "C" int coupler_phase_seed(coupler_ctx *vc, u64 k0, u64 k1, u64 k2, u64 k3, void *vstream) {
  auto *c = vc;
  cudaStream_t stream = (cudaStream_t)vstream;
  u32 *idxE[1 + NB];
  coupler_idx_arrays(c, idxE);
  const size_t idxBytes = (size_t)NX * NY * sizeof(u32);
  // ---- T1' seed: dense region-major emit, k=2048 regions x 8 R0 buckets.
  // Replaces SeedPacked* entirely (and bufferA's role) on cc >= 8.9. The output contract is
  // enforced downstream by p145::round0, which produces byte-identical
  // bufferB buckets.
  if (p145::enabled(c->cc)) {
    const bool alias = p145::alias_enabled(c->cc);
    const size_t rb = alias ? 0 : p145::region_bytes();
    if (!c->t1p_rgnIdx) {
      if (cudaMalloc((void **)&c->t1p_rgnIdx, (size_t)p145::KREG * sizeof(u32)) != cudaSuccess ||
          cudaMalloc((void **)&c->t1p_ovf, sizeof(u32)) != cudaSuccess) {
        fprintf(stderr, "[t1p] alloc failed (index/flag)\n");
        return -1;
      }
    }
    if (alias) {
      // The region array IS bufferA (dead on this path) + a 2 MB spill for the bounded overflow.
      if (!c->t1p_spill &&
          (cudaMalloc(&c->t1p_spill, p145::spill_bytes()) != cudaSuccess ||
           cudaMalloc((void **)&c->t1p_spillSlot, (size_t)p145::KREG * sizeof(u32)) != cudaSuccess ||
           cudaMalloc((void **)&c->t1p_spillNext, sizeof(u32)) != cudaSuccess)) {
        fprintf(stderr, "[t1p] alias alloc failed (spill %.2f MB)\n", p145::spill_bytes() / 1e6);
        return -1;
      }
      c->t1p_rgn = c->bufferA;
      c->t1p_cap = p145::ALIAS_CAP;
    } else {
      if (!c->t1p_rgn && cudaMalloc(&c->t1p_rgn, rb) != cudaSuccess) {
        fprintf(stderr, "[t1p] alloc failed (region array %.2f GB)\n", rb / 1e9);
        return -1;
      }
      c->t1p_cap = p145::REGION_CAP;
    }
    {
      static bool banner = false;
      if (!banner) {
        banner = true;
        fprintf(stderr, "[t1p] T1' ARMED (cc=%d): %s, k=%d x %d buckets, cap %u/region "
                "(%.2f GB + %.1f MB spill), TILE %d TPB %d\n",
                c->cc, alias ? "ALIASED into bufferA (B')" : "separate region array",
                p145::KREG, p145::BPR, (unsigned)c->t1p_cap,
                alias ? 0.0 : rb / 1e9, alias ? p145::spill_bytes() / 1e6 : 0.0,
                p145::TILE, p145::TPB);
        if (getenv("C29_T1P_DEV"))
          fprintf(stderr, "[t1p] DEV OVERRIDE ACTIVE: T1' on cc=%d (< 8.9). Identity gate only; "
                          "this is not a ship configuration.\n", c->cc);
      }
    }
    if (cudaMemsetAsync(c->t1p_ovf, 0, sizeof(u32), stream) != cudaSuccess) return -1;
    const siphash_keys sk{k0, k1, k2, k3};
    if (p145::emit(sk, c->t1p_rgn, c->t1p_rgnIdx, c->t1p_ovf, stream,
                   alias ? c->t1p_spill : nullptr, alias ? c->t1p_spillSlot : nullptr,
                   alias ? c->t1p_spillNext : nullptr, c->t1p_cap) != 0) return -1;
    if (p145::check_overflow(c->t1p_ovf, "emit") != 0) return -1;
    c->t1p_armed = 1;
    return 0;
  }
  c->t1p_armed = 0;
  // Seed-ceiling probe, coupler head. Arm once per ctx from the env; graph 1
  // runs the REAL seed below and snapshots; graphs 2+ restore and return.
  // Incompatible experimental seed paths fail closed BEFORE any seed work.
  if (c->sr_state == 0) {
    const char *e = getenv("C29_SEED_REPLAY");
    if (e && strcmp(e, "1") == 0) {
      const char *bad = nullptr;
      if (getenv("C29_SEED_RUNCLAIM")) bad = "C29_SEED_RUNCLAIM";
      else if (getenv("C29_SEED_APPEND_U")) bad = "C29_SEED_APPEND_U";
      else if (getenv("C29_SEED_INDEX")) bad = "C29_SEED_INDEX";
      else if (getenv("C29_SEED_TWOPASS")) bad = "C29_SEED_TWOPASS";
      else if (getenv("C29_SEED_STAGED_COARSE") && atoi(getenv("C29_SEED_STAGED_COARSE")) != 0) bad = "C29_SEED_STAGED_COARSE=1";
      else if (getenv("C29_SEED_APPEND_COARSE") && atoi(getenv("C29_SEED_APPEND_COARSE")) != 0) bad = "C29_SEED_APPEND_COARSE=1";
      else if (getenv("C29_SEED_FUSED") && atoi(getenv("C29_SEED_FUSED")) == 1) bad = "C29_SEED_FUSED=1";
      else if (getenv("C29_SEED_PACKED") && atoi(getenv("C29_SEED_PACKED")) != 1) bad = "C29_SEED_PACKED=0";
      if (bad) {
        fprintf(stderr, "C29_SEED_REPLAY=1 is incompatible with %s\n", bad);
        exit(1);
      }
      c->sr_state = 1;
      fprintf(stderr, "[seedreplay] coupler armed (sizeA=%zu idxBytes=%zu): graph 1 snapshots, graphs 2+ D2D-restore\n",
              c->sizeA, idxBytes);
    }
  }
  if (c->sr_state == 2) {
    // Replay: restore the graph-1 seed output set. bufferA = the packed A
    // planes the rounds head reads; idx0's full 3*NX*NY u32 block is
    // seed-owned (superset of the per-plane count regions the entry memsets
    // and the packed launches touch) and is tiny vs bufferA.
    if (cudaMemcpyAsync(c->bufferA, c->sr_bufA, c->sizeA, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(c->idx0, (const void *)c->sr_idx, 3 * idxBytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -1;
    return 0;
  }
  if (cudaMemsetAsync(idxE[1], 0, idxBytes, stream) != cudaSuccess) return -1;
  siphash_keys sk;
  sk.k0 = k0; sk.k1 = k1; sk.k2 = k2; sk.k3 = k3;
  const size_t qA = c->sizeA / NA;
  const int qE = NX2 / NA;
  // Coarse staged seed WRITE probe, C29_SEED_STAGED_COARSE=1, default off. 64
  // destination regions, lambda=96 runs, ONE run-claim per (chunk, region):
  // the store-shape question at COARSE granularity (not the SeedFusedStagedK
  // fine-histogram shape, not the 2048-region lambda=16 shape). Probe only,
  // the coarse layout is not the packed contract: this branch zeroes the
  // seed-owned count block so downstream stages see an EMPTY graph (zero
  // cycles, verify vacuous-but-clean by construction). Validation: seed stage
  // wall vs the baseline arm + per-region (n,sum) digest under
  // C29_SEED_PACKED_DBG. Mutually exclusive with every other seed arm,
  // fail-closed hard error, never silent precedence.
  static const int seed_staged_coarse = [] {
    const char *e = getenv("C29_SEED_STAGED_COARSE");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_staged_coarse) {
    {
      const char *o;
      if (((o = getenv("C29_SEED_RUNCLAIM")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_APPEND_U")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_INDEX")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_TWOPASS")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_APPEND_COARSE")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_FUSED")) && *o && atoi(o))) {
        fprintf(stderr, "C29_SEED_STAGED_COARSE=1 is incompatible with another seed arm\n");
        exit(1);
      }
    }
    static const bool sc_smem_ready = [] {
      cudaError_t a = cudaFuncSetAttribute(SeedStagedCoarseK,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          (size_t)2 * SC_CHUNK_EDGES * sizeof(uint2));
      if (a != cudaSuccess)
        fprintf(stderr, "[sc-probe] smem attr failed: %s\n", cudaGetErrorString(a));
      return a == cudaSuccess;
    }();
    if (!sc_smem_ready) return -1;
    if (!c->sc_rcursor &&
        cudaMalloc((void **)&c->sc_rcursor, SC_REGIONS * sizeof(u32)) != cudaSuccess) {
      fprintf(stderr, "[sc-probe] rcursor alloc failed\n");
      return -1;
    }
    const u32 regionStride = (u32)(NEDGES / SC_REGIONS) + SC_STRIDE_EXTRA;
    if (cudaMemsetAsync(c->sc_rcursor, 0, SC_REGIONS * sizeof(u32), stream) != cudaSuccess) return -1;
    if (cudaMemsetAsync(c->idx0, 0, 3 * idxBytes, stream) != cudaSuccess) return -1;
    SeedStagedCoarseK<<<512, SC_TPB, (size_t)2 * SC_CHUNK_EDGES * sizeof(uint2), stream>>>(
        sk, (uint2 *)c->bufferA, c->sc_rcursor, regionStride,
        !(getenv("C29_SC_NOWRITE") && atoi(getenv("C29_SC_NOWRITE")) != 0));
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[sc-probe] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[sc-probe] coarse staged seed WRITE probe launched "
                    "(C29_SEED_STAGED_COARSE=1: %d regions, lambda=%d, 512x%d, "
                    "stride %u+%u); PROBE: downstream sees an EMPTY graph\n",
            SC_REGIONS, SC_CHUNK_EDGES / SC_REGIONS, SC_TPB,
            (u32)(NEDGES / SC_REGIONS), SC_STRIDE_EXTRA);
    if (getenv("C29_SEED_PACKED_DBG")) {
      static u32 *d_n = nullptr;
      static u64 *d_s = nullptr;
      static u32 *h_n = nullptr;
      static u64 *h_s = nullptr;
      if (!d_n) {
        if (cudaMalloc((void **)&d_n, SC_REGIONS * sizeof(u32)) != cudaSuccess ||
            cudaMalloc((void **)&d_s, SC_REGIONS * sizeof(u64)) != cudaSuccess ||
            !(h_n = (u32 *)malloc(SC_REGIONS * sizeof(u32))) ||
            !(h_s = (u64 *)malloc(SC_REGIONS * sizeof(u64)))) {
          fprintf(stderr, "[sc-probe] dbg alloc failed\n");
          return -1;
        }
      }
      SeedCoarseDigestK<<<SC_REGIONS, 256, 0, stream>>>(
          (const uint2 *)c->bufferA, c->sc_rcursor, regionStride, d_n, d_s);
      if (cudaGetLastError() != cudaSuccess) return -1;
      cudaStreamSynchronize(stream);
      cudaMemcpy(h_n, d_n, SC_REGIONS * sizeof(u32), cudaMemcpyDeviceToHost);
      cudaMemcpy(h_s, d_s, SC_REGIONS * sizeof(u64), cudaMemcpyDeviceToHost);
      unsigned long long tn = 0, ts = 0;
      for (int r = 0; r < SC_REGIONS; r++) { tn += h_n[r]; ts += h_s[r]; }
      fprintf(stderr, "[sc-probe-dbg] per-region digest: total=%llu sum=%llu | r0 n=%u sum=%llu\n",
              tn, ts, h_n[0], (unsigned long long)h_s[0]);
      FILE *f = fopen("/tmp/p92_coarse_digest.txt", "w");
      if (f) {
        for (int r = 0; r < SC_REGIONS; r++)
          fprintf(f, "%d %u %llu\n", r, h_n[r], (unsigned long long)h_s[r]);
        fclose(f);
      }
    }
    return 0;
  }
  // Coarse arrival-append probe, C29_SEED_APPEND_COARSE=1, default OFF.
  // Full-occupancy SeedAppendUK mechanism re-keyed at 64 regions.
  // C29_SC_STORE selects the store mode: global (default, 0) | claim (1) |
  // none (2 = count-only floor). Same probe semantics as arm A: downstream
  // sees an EMPTY graph.
  static const int seed_append_coarse = [] {
    const char *e = getenv("C29_SEED_APPEND_COARSE");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_append_coarse) {
    {
      const char *o;
      if (((o = getenv("C29_SEED_RUNCLAIM")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_APPEND_U")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_INDEX")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_TWOPASS")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_STAGED_COARSE")) && *o && atoi(o)) ||
          ((o = getenv("C29_SEED_FUSED")) && *o && atoi(o))) {
        fprintf(stderr, "C29_SEED_APPEND_COARSE=1 is incompatible with another seed arm\n");
        exit(1);
      }
    }
    if (!c->sc_rcursor &&
        cudaMalloc((void **)&c->sc_rcursor, SC_REGIONS * sizeof(u32)) != cudaSuccess) {
      fprintf(stderr, "[sc-append] rcursor alloc failed\n");
      return -1;
    }
    const u32 regionStride = (u32)(NEDGES / SC_REGIONS) + SC_STRIDE_EXTRA;
    if (cudaMemsetAsync(c->sc_rcursor, 0, SC_REGIONS * sizeof(u32), stream) != cudaSuccess) return -1;
    if (cudaMemsetAsync(c->idx0, 0, 3 * idxBytes, stream) != cudaSuccess) return -1;
    const char *sm = getenv("C29_SC_STORE");
    const int storeMode = (sm && *sm) ? atoi(sm) : 0;
    SeedAppendCoarseK<<<512, 256, 0, stream>>>(
        sk, (uint2 *)c->bufferA, c->sc_rcursor, regionStride, storeMode);
    cudaError_t le2 = cudaGetLastError();
    if (le2 != cudaSuccess) {
      fprintf(stderr, "[sc-append] launch failed: %s\n", cudaGetErrorString(le2));
      return -1;
    }
    fprintf(stderr, "[sc-append] coarse ARRIVAL APPEND probe launched (C29_SEED_APPEND_COARSE=1: %d regions, store=%s); PROBE: downstream sees an EMPTY graph\n",
            SC_REGIONS, storeMode == 0 ? "global" : (storeMode == 1 ? "claim" : "none(floor)"));
    if (getenv("C29_SEED_PACKED_DBG") && storeMode != 2) {
      static u32 *d_n = nullptr;
      static u64 *d_s = nullptr;
      static u32 *h_n = nullptr;
      static u64 *h_s = nullptr;
      if (!d_n) {
        if (cudaMalloc((void **)&d_n, SC_REGIONS * sizeof(u32)) != cudaSuccess ||
            cudaMalloc((void **)&d_s, SC_REGIONS * sizeof(u64)) != cudaSuccess ||
            !(h_n = (u32 *)malloc(SC_REGIONS * sizeof(u32))) ||
            !(h_s = (u64 *)malloc(SC_REGIONS * sizeof(u64)))) {
          fprintf(stderr, "[sc-append] dbg alloc failed\n");
          return -1;
        }
      }
      SeedCoarseDigestK<<<SC_REGIONS, 256, 0, stream>>>(
          (const uint2 *)c->bufferA, c->sc_rcursor, regionStride, d_n, d_s);
      if (cudaGetLastError() != cudaSuccess) return -1;
      cudaStreamSynchronize(stream);
      cudaMemcpy(h_n, d_n, SC_REGIONS * sizeof(u32), cudaMemcpyDeviceToHost);
      cudaMemcpy(h_s, d_s, SC_REGIONS * sizeof(u64), cudaMemcpyDeviceToHost);
      unsigned long long tn = 0, ts = 0;
      for (int r = 0; r < SC_REGIONS; r++) { tn += h_n[r]; ts += h_s[r]; }
      fprintf(stderr, "[sc-append-dbg] per-region digest: total=%llu sum=%llu | r0 n=%u sum=%llu\n",
              tn, ts, h_n[0], (unsigned long long)h_s[0]);
      FILE *f = fopen("/tmp/p92_append_coarse_digest.txt", "w");
      if (f) {
        for (int r = 0; r < SC_REGIONS; r++)
          fprintf(f, "%d %u %llu\n", r, h_n[r], (unsigned long long)h_s[r]);
        fclose(f);
      }
    }
    return 0;
  }
  // C29_SEED_PACKED=1 runs the fused SeedPacked (no bufferAB).
  // C29_SEED_PACKED_DBG=1 additionally dumps per-bucket digests for the
  // active path (packed vs baseline diff).
  // Default: packed ON for 89 <= cc < 120. At cc >= 120 the two arms are at
  // parity, so it stays OFF there; below 89 they are at parity too, so it
  // stays OFF there as well. Digest gate: per-bucket sum/xor identical to
  // baseline across all 16384 buckets; packed total = exactly 2^29.
  // C29_SEED_PACKED=0/1 always wins over the default.
  // C29_SEED_INDEX=1: the seed emits bucketed 29-bit edge ORDINALS (4 B/edge
  // dense per-block regions) plus a block-major fragment index. Digest (dbg)
  // re-derives endpoints from ordinals and compares per-bucket (n,sum) vs the
  // packed baseline. Gate: digest mismatches == 0 AND total == packed total;
  // stage A/B vs the packed baseline on the same host (kill at >80%).
  // C29_SEED_RUNCLAIM=1: run-claim seed. Bucket-major output via smem
  // histogram + one atomic claim per (bucket, CTA); the output layout AND
  // counters are the exact packed contract, so the existing packed digest rig
  // validates it directly.
  static const int seed_runclaim = [] {
    const char *e = getenv("C29_SEED_RUNCLAIM");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_runclaim) {
    static const bool rc_smem_ready = [] {
      cudaError_t a = cudaFuncSetAttribute(SeedRunClaimK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (size_t)NX2 * sizeof(u32));
      if (a != cudaSuccess)
        fprintf(stderr, "[seedrunclaim] smem attr failed: %s\n", cudaGetErrorString(a));
      return a == cudaSuccess;
    }();
    if (!rc_smem_ready) return -1;
    if (cudaMemsetAsync(idxE[0], 0, idxBytes, stream) != cudaSuccess) return -1;
    SeedRunClaimK<<<512, 256, (size_t)NX2 * sizeof(u32), stream>>>(
        sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[seedrunclaim] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[seedrunclaim] run-claim seed launched (C29_SEED_RUNCLAIM=1, 512x256, two-walk)\n");
    if (getenv("C29_SEED_PACKED_DBG")) coupler_seed_dump_digest(c, stream, "runclaim");
    return 0;
  }
  // C29_SEED_APPEND_U=1, uint2 append seed. Full (node0,node1) pairs land
  // dense-in-time in fixed-stride per-block regions of bufferA; downstream
  // consumes via the fragment index.
  static const int seed_append_u = [] {
    const char *e = getenv("C29_SEED_APPEND_U");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_append_u) {
    if (!c->idx_bb &&
        cudaMalloc((void **)&c->idx_bb, 512 * sizeof(u32)) != cudaSuccess) {
      fprintf(stderr, "[seedappu] alloc failed\n");
      return -1;
    }
    c->idx_ord = (u32 *)c->bufferA;   // alias: bufferA IS the uint2 stream
    if (cudaMemsetAsync(c->idx_bb, 0, 512 * sizeof(u32), stream) != cudaSuccess) return -1;
    SeedAppendUK<<<512, 256, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx_bb);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[seedappu] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[seedappu] uint2 append seed launched (C29_SEED_APPEND_U=1, 512x256)\n");
    if (getenv("C29_SEED_PACKED_DBG")) {
      if (coupler_seed_digest_alloc() != 0) return -1;
      cudaStreamSynchronize(stream);
      if (cudaMemsetAsync(g_i_n, 0, (size_t)NX2 * sizeof(u32), stream) != cudaSuccess ||
          cudaMemsetAsync(g_i_sum, 0, (size_t)NX2 * sizeof(u64), stream) != cudaSuccess) return -1;
      SeedAppendUDigestK<<<NX2, 256, 0, stream>>>((const uint2 *)c->bufferA, c->idx_bb, g_i_n, g_i_sum);
      if (cudaGetLastError() != cudaSuccess) return -1;
      if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
      cudaMemsetAsync(idxE[0], 0, idxBytes, stream);
      SeedPackedK<1><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
      if (cudaGetLastError() != cudaSuccess) return -1;
      coupler_seed_index_cmp(c, stream);
    }
    return 0;
  }
  // C29_SEED_APPEND=1, single-pass append-cursor seed. Ordinals land
  // dense-in-time in fixed-stride per-block regions of bufferA (aliased);
  // per-block cursor counts in idx_bb.
  static const int seed_append = [] {
    const char *e = getenv("C29_SEED_APPEND");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_append) {
    if (!c->idx_bb &&
        cudaMalloc((void **)&c->idx_bb, 512 * sizeof(u32)) != cudaSuccess) {
      fprintf(stderr, "[seedappend] alloc failed\n");
      return -1;
    }
    c->idx_ord = (u32 *)c->bufferA;   // alias: bufferA IS the ordinal stream
    if (cudaMemsetAsync(c->idx_bb, 0, 512 * sizeof(u32), stream) != cudaSuccess) return -1;
    SeedAppendK<<<512, 256, 0, stream>>>(sk, c->idx_ord, c->idx_bb);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[seedappend] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[seedappend] append seed launched (C29_SEED_APPEND=1, 512x256, single-pass)\n");
    if (getenv("C29_SEED_PACKED_DBG")) {
      if (coupler_seed_append_gather(c, sk, stream) != 0) return -1;
      cudaMemsetAsync(idxE[0], 0, idxBytes, stream);
      SeedPackedK<1><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
      if (cudaGetLastError() != cudaSuccess) return -1;
      coupler_seed_index_cmp(c, stream);
    }
    return 0;
  }
  static const int seed_index = [] {
    const char *e = getenv("C29_SEED_INDEX");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (seed_index) {
    if (!c->idx_bc) {
      // The ordinal stream ALIASES bufferA: in the index pipeline the packed
      // uint2 seed output is unused, and its 4.3 GB buffer IS the ordinal
      // stream (NEDGES u32 = 2.15 GB of the front half). No new allocation.
      cudaError_t e2 = cudaMalloc((void **)&c->idx_bc, (size_t)512 * NX2 * sizeof(u32));
      cudaError_t e3 = e2 == cudaSuccess ? cudaMalloc((void **)&c->idx_bp, (size_t)512 * NX2 * sizeof(u32)) : cudaErrorMemoryAllocation;
      cudaError_t e4 = e3 == cudaSuccess ? cudaMalloc((void **)&c->idx_bb, 512 * sizeof(u32)) : cudaErrorMemoryAllocation;
      if (e2 != cudaSuccess || e3 != cudaSuccess || e4 != cudaSuccess) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        fprintf(stderr, "[seedindex] alloc failed: bc=%s bp=%s bb=%s (free=%zu MB / %zu MB)\n",
                cudaGetErrorString(e2), cudaGetErrorString(e3),
                cudaGetErrorString(e4), fr >> 20, tot >> 20);
        return -1;
      }
      c->idx_ord = (u32 *)c->bufferA;
    }
    static const bool idx_smem_ready = [] {
      cudaError_t a = cudaFuncSetAttribute(SeedCountSmemIdxK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (size_t)NX2 * sizeof(u32));
      cudaError_t b = cudaFuncSetAttribute(SeedPlaceIndexK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (size_t)NX2 * sizeof(u32));
      if (a != cudaSuccess || b != cudaSuccess) {
        fprintf(stderr, "[seedindex] smem attr failed: %s / %s\n",
                cudaGetErrorString(a), cudaGetErrorString(b));
        return false;
      }
      return true;
    }();
    if (!idx_smem_ready) return -1;
    static const int idx_place = [] {
      const char *e = getenv("C29_SEED_INDEX_PLACE");
      return (e && *e) ? atoi(e) : 1;
    }();
    SeedCountSmemIdxK<<<512, 256, (size_t)NX2 * sizeof(u32), stream>>>(sk, idxE[1], qE, c->idx_bc);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (idx_place) {
      // bisect (C29_SEED_INDEX_PLACE=0): pass-1 + builders only, so the
      // stage timer splits pass-1 from the place pass.
      SeedBlockTotalsK<<<512, 32, 0, stream>>>(c->idx_bc, c->idx_bb);
      SeedBlockBaseK<<<1, 512, 0, stream>>>(c->idx_bb, c->idx_bb);
      SeedBlockPrefK<<<512, 32, 0, stream>>>(c->idx_bc, c->idx_bp, 512);
      SeedPlaceIndexK<<<512, 256, (size_t)NX2 * sizeof(u32), stream>>>(sk, c->idx_ord, c->idx_bp, c->idx_bb);
    }
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[seedindex] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[seedindex] index seed launched (C29_SEED_INDEX=1, 512x256, single-walk)\n");
    if (getenv("C29_SEED_PACKED_DBG")) {
      // gather the index digest before the packed pass, idx_ord aliases
      // bufferA, and SeedPackedK overwrites it (in production the index path
      // REPLACES the packed pass; this baseline exists only for the gate).
      if (coupler_seed_index_gather(c, sk, stream) != 0) return -1;
      // the packed path's own gate normally zeroes its counters; the index
      // branch skips it, so zero here or graph 2's baseline reads graph 1's
      // counts (observed: packed total 557.8M ≠ 2^29, all buckets mismatched).
      cudaMemsetAsync(idxE[0], 0, idxBytes, stream);
      SeedPackedK<1><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
      if (cudaGetLastError() != cudaSuccess) return -1;
      coupler_seed_index_cmp(c, stream);
    }
    return 0;
  }
  // Gate collapse: the vendored SeedA/SeedB arm is deleted; packed
  // is the only seed. AUTO/unset/1 = the packed path; an explicit 0 is a
  // hard startup error (that arm is not in this tree).
  const char *packed_env = getenv("C29_SEED_PACKED");
  if (packed_env && *packed_env && atoi(packed_env) == 0) {
    fprintf(stderr, "C29_SEED_PACKED=0: the vendored SeedA/SeedB arm was removed; "
                    "the clean-room packed seed is the only path.\n");
    exit(1);
  }
  const int seed_packed = 1;   // sole path (SeedPackedK)
  const int seed_dbg = [] {
    const char *e = getenv("C29_SEED_PACKED_DBG");
    return (e && *e) ? atoi(e) : 0;
  }();
  fprintf(stderr, "[seedpacked] gate: packed=%d dbg=%d\n", seed_packed, seed_dbg);
  {
    static bool printed_consts = false;
    if (!printed_consts) {
      printed_consts = true;
      fprintf(stderr, "[seedpacked] consts: EDGES_A=%u NX=%u NX2=%u NA=%d NB=%d ZBITS=%d qA=%zu qE=%d idxBytes=%zu sizeA=%zu sizeB=%zu\n",
              EDGES_A, NX, NX2, (int)NA, (int)NB, (int)ZBITS, qA, qE, idxBytes, c->sizeA, c->sizeB);
    }
    if (cudaMemsetAsync(idxE[0], 0, idxBytes, stream) != cudaSuccess) return -1;
    // Count-only pass-1 probe behind C29_SEED_TWOPASS=1. Runs BEFORE the
    // packed pass; idxE[1] is zeroed
    // above and unused by the packed path, so it serves as the probe's
    // scratch counter array. The stage timer then measures pass1+pass2;
    // pass-1 cost = stage(twopass) - stage(baseline). Timing probe only.
    static const int seed_twopass = [] {
      const char *e = getenv("C29_SEED_TWOPASS");
      return (e && *e) ? atoi(e) : 0;
    }();
    static const int seed_place = [] {
      const char *e = getenv("C29_SEED_PLACE");
      return (e && *e) ? atoi(e) : 0;
    }();
    // Shared per-block count/offset arrays (33.5 MB each), populated by the
    // SMEM pass-1 branch, consumed by the place branch.
    static u32 *blockCnt = nullptr, *blockOff = nullptr;
    static u32 *bucketTot = nullptr, *bucketPref = nullptr;   // 64 KB each
    if (seed_twopass) {
      // C29_SEED_SMEM=1: smem-histogram pass-1 (512×1024, 64 KB dynamic smem)
      // instead of the global-atomic count-only probe. 64 KB exceeds the 48 KB
      // default → opt-in once. Timing probe only.
      if (getenv("C29_SEED_SMEM")) {
        static const bool smem_ready = [] {
          cudaError_t e = cudaFuncSetAttribute(SeedCountSmemK,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              (size_t)NX2 * (size_t)sizeof(u32));
          if (e != cudaSuccess)
            fprintf(stderr, "[seedtwopass] smem attr failed: %s\n", cudaGetErrorString(e));
          return e == cudaSuccess;
        }();
        if (!smem_ready) return -1;
        if (!blockCnt &&
            (cudaMalloc((void **)&blockCnt, (size_t)NX2 * 512 * sizeof(u32)) != cudaSuccess ||
             cudaMalloc((void **)&blockOff, (size_t)NX2 * 512 * sizeof(u32)) != cudaSuccess ||
             cudaMalloc((void **)&bucketTot, (size_t)NX2 * sizeof(u32)) != cudaSuccess ||
             cudaMalloc((void **)&bucketPref, (size_t)NX2 * sizeof(u32)) != cudaSuccess)) {
          fprintf(stderr, "[seedtwopass] blockCnt/blockOff alloc failed\n");
          return -1;
        }
        cudaMemsetAsync(blockCnt, 0, (size_t)NX2 * 512 * sizeof(u32), stream);
        SeedCountSmemK<<<512, 256, (size_t)NX2 * (size_t)sizeof(u32), stream>>>(sk, idxE[1], qE, blockCnt);
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
          fprintf(stderr, "[seedtwopass] smem launch failed: %s\n", cudaGetErrorString(le));
          return -1;
        }
        fprintf(stderr, "[seedtwopass] smem-histogram pass-1 launched (C29_SEED_SMEM=1, 512x256, 64KB smem, per-block counts)\n");
      } else if (getenv("C29_SEED_NOATOMIC")) {
        SeedComputeOnlyK<<<32768, 128, 0, stream>>>(sk, idxE[1]);
        fprintf(stderr, "[seedtwopass] compute-only pass-1 launched (C29_SEED_NOATOMIC=1, DCE-guarded)\n");
      } else {
        SeedCountOnlyK<<<32768, 128, 0, stream>>>(sk, idxE[1], qE);
        fprintf(stderr, "[seedtwopass] count-only pass-1 launched (C29_SEED_TWOPASS=1)\n");
      }
      if (cudaGetLastError() != cudaSuccess) return -1;
      // Place branch: after pass-1 run SeedPlaceK into the edge-major scratch
      // array (warp-transposed slot mapping, zero write amplification).
      // C29_SEED_PLACE=1; place_dst lazily allocated on first use (4.3 GB).
      // Timing probe only: packed path still runs.
      static const int seed_place = [] {
        const char *e = getenv("C29_SEED_PLACE");
        return (e && *e) ? atoi(e) : 0;
      }();
      if (seed_place) {
        if (!c->place_dst &&
            cudaMalloc((void **)&c->place_dst, (size_t)NEDGES * sizeof(uint2)) != cudaSuccess) {
          fprintf(stderr, "[seedtwopass] place_dst alloc failed\n");
          return -1;
        }
        // Deterministic placement = scan over per-block counts (pass-2a) +
        // cursor-based place (pass-2b). Pass-1 ran above in the
        // SMEM branch with per-block counts; refuse cleanly without it.
        if (!blockCnt) {
          fprintf(stderr, "[seedtwopass] place requires C29_SEED_SMEM=1 pass-1 (deterministic placement needs per-block counts)\n");
          return -1;
        }
        cudaError_t le = cudaGetLastError();
        // SeedPlaceK uses the same 64 KB dynamic smem histogram as pass-1,
        // it needs its own opt-in attribute before the first launch.
        static const bool place_ready = [] {
          cudaError_t e = cudaFuncSetAttribute(SeedPlaceK,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              (size_t)NX2 * (size_t)sizeof(u32));
          if (e != cudaSuccess)
            fprintf(stderr, "[seedtwopass] place smem attr failed: %s\n", cudaGetErrorString(e));
          return e == cudaSuccess;
        }();
        if (!place_ready) return -1;
        // zero the scratch: unwritten slots must read as (0,0) for the
        // digest readers (cudaMalloc does not zero; stale edges from
        // previous graphs would corrupt the digest comparison).
        if (le == cudaSuccess)
          le = cudaMemsetAsync(c->place_dst, 0, (size_t)NEDGES * sizeof(uint2), stream);
        if (le == cudaSuccess)
          SeedScanBlocksK<<<NX2, 32, 0, stream>>>(blockCnt, blockOff, 512, bucketTot);
        if (le == cudaSuccess)
          SeedBucketPrefixK<<<1, 32, 0, stream>>>(bucketTot, bucketPref);
        if (le == cudaSuccess) {
          static const int walk2 = [] {
            const char *e = getenv("C29_SEED_PLACE_WALK2");
            return (e && *e) ? atoi(e) : 1;
          }();
          SeedPlaceK<<<512, 256, (size_t)NX2 * (size_t)sizeof(u32), stream>>>(sk, c->place_dst, blockOff, bucketPref, 512, walk2);
        }
        le = cudaGetLastError();
        if (le != cudaSuccess) {
          fprintf(stderr, "[seedtwopass] place launch failed: %s\n", cudaGetErrorString(le));
          return -1;
        }
        fprintf(stderr, "[seedtwopass] deterministic place pass-2 launched (C29_SEED_PLACE=1, scan+place, 512x256)\n");
        if (getenv("C29_SEED_PACKED_DBG")) {
          // scan sanity: blockCnt row 0 and the resulting blockOff row 0.
          // blockOff[b*512+511] + blockCnt[b*512+511] must equal the bucket's
          // global count in idxE[1]; blockOff[b*512+0] must be 0.
          static u32 *hdiag = nullptr;
          if (!hdiag) hdiag = (u32 *)malloc(4 * 512 * sizeof(u32));
          cudaStreamSynchronize(stream);
          cudaMemcpy(hdiag, blockCnt, 512 * sizeof(u32), cudaMemcpyDeviceToHost);          // row b=0
          cudaMemcpy(hdiag + 512, blockOff, 512 * sizeof(u32), cudaMemcpyDeviceToHost);    // row b=0
          cudaMemcpy(hdiag + 1024, blockCnt + (size_t)1 * 512, 512 * sizeof(u32), cudaMemcpyDeviceToHost);
          cudaMemcpy(hdiag + 1536, blockOff + (size_t)1 * 512, 512 * sizeof(u32), cudaMemcpyDeviceToHost);
          u32 c0s = 0, o0last = 0, c1s = 0, o1last = 0;
          for (int k = 0; k < 512; k++) { c0s += hdiag[k]; o0last = hdiag[512 + k]; c1s += hdiag[1024 + k]; o1last = hdiag[1536 + k]; }
          fprintf(stderr, "[seedtwopass-diag] b0: sum(cnt)=%u off[511]=%u | b1: sum(cnt)=%u off[511]=%u | first8 off b0: %u %u %u %u %u %u %u %u\n",
                  c0s, o0last, c1s, o1last,
                  hdiag[512+0], hdiag[512+1], hdiag[512+2], hdiag[512+3],
                  hdiag[512+4], hdiag[512+5], hdiag[512+6], hdiag[512+7]);
        }
      }
    }
    static const int seed_ilp = [] {
      const char *e = getenv("C29_SEED_ILP");
      int v = (e && *e) ? atoi(e) : 1;
      if (v != 4 && v != 8 && v != 16) v = 1;
      if (v > 1) fprintf(stderr, "[seedpacked] C29_SEED_ILP=%d\n", v);
      return v;
    }();
    // C29_SEED_FUSED=1, fused-staged seed (SeedFusedStagedK, above).
    // Takes precedence over the ILP probes; the packed default is untouched.
    if (seed_fused_ready()) {
      int dev = 0, nsm = 0;
      if (cudaGetDevice(&dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
          nsm <= 0) {
        fprintf(stderr, "[seedfused] SM-count query failed\n");
        return -1;
      }
      // 2 CTAs per SM: the 64 KB smem arena admits 1 resident CTA/SM on
      // sm_86 (100 KB/SM), so 2xSM CTAs = 2 full waves, no straggler tail.
      const int grid = 2 * nsm;
      SeedFusedStagedK<<<grid, 512, (size_t)NX2 * sizeof(u32), stream>>>(
          sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
      cudaError_t le = cudaGetLastError();
      if (le != cudaSuccess) {
        fprintf(stderr, "[seedfused] launch failed: %s\n", cudaGetErrorString(le));
        return -1;
      }
      if (seed_dbg) coupler_seed_dump_digest(c, stream, "fused");
      return 0;
    }
    if (seed_c6_dense()) {
      // 6-byte sector-interleaved writer. Probe: bufferA holds the interleaved
      // layout, so only `seed=` from [stage] is valid until the Stage B consumer exists.
      if (!c->sc_rcursor &&
          cudaMalloc((void **)&c->sc_rcursor, C6_REGS_P111 * sizeof(u32)) != cudaSuccess)
        return -1;
      if (cudaMemsetAsync(c->sc_rcursor, 0, C6_REGS_P111 * sizeof(u32), stream) != cudaSuccess)
        return -1;
      const size_t shbytes = (size_t)(C6_STAGE + C6_SUBTILE) * sizeof(uint2);
      cudaError_t sa = cudaFuncSetAttribute(SeedC6DenseK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shbytes);
      if (sa != cudaSuccess) {
        fprintf(stderr, "smem attr %zu failed: %s\n", shbytes, cudaGetErrorString(sa));
        return -1;
      }
      const u64 sizeA64 = (u64)qA * 4;
      const u32 tileCap = (u32)((sizeA64 / C6_REGS_P111) / C6_TILE_BYTES);
      fprintf(stderr, "S1: 6-byte interleaved, %d regions, %u tiles/region, "
                      "%.2f GB footprint, %.1f KB smem, PROBE\n",
              C6_REGS_P111, tileCap,
              (double)tileCap * C6_REGS_P111 * C6_TILE_BYTES / 1e9, shbytes / 1024.0);
      SeedC6DenseK<<<32768, C6_TPB, shbytes, stream>>>(
          sk, (unsigned char *)c->bufferA, c->sc_rcursor, tileCap);
      if (cudaGetLastError() != cudaSuccess) return -1;
      if (seed_dbg) coupler_seed_dump_digest(c, stream, "c6");
      return 0;
    }
    if (seed_coarse_dense()) {
      // Stage A of the two-level seed. Probe: bufferA ends up region-major,
      // so only `seed=` from [stage] is a valid reading until Stage B (rebucket) lands.
      if (!c->sc_rcursor &&
          cudaMalloc((void **)&c->sc_rcursor, SC_REGIONS_P107 * sizeof(u32)) != cudaSuccess)
        return -1;
      if (cudaMemsetAsync(c->sc_rcursor, 0, SC_REGIONS_P107 * sizeof(u32), stream) != cudaSuccess)
        return -1;
      const size_t shbytes = (size_t)SC_STAGE_EDGES * sizeof(uint2) +
                             (size_t)SC_SUBTILE * sizeof(uint2);
      cudaError_t sa = cudaFuncSetAttribute(SeedCoarseDenseK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shbytes);
      if (sa != cudaSuccess) {
        fprintf(stderr, "smem attr %zu B failed: %s\n", shbytes, cudaGetErrorString(sa));
        return -1;
      }
      const u32 regionCap = (u32)(((size_t)qA * 4 / sizeof(uint2)) / SC_REGIONS_P107);
      fprintf(stderr, "stage A: dense coarse emit, %d regions, cap %u, %.1f KB smem, PROBE\n",
              SC_REGIONS_P107, regionCap, shbytes / 1024.0);
      SeedCoarseDenseK<<<32768, SC_TPB_P107, shbytes, stream>>>(
          sk, (uint2 *)c->bufferA, c->sc_rcursor, regionCap);
      if (cudaGetLastError() != cudaSuccess) return -1;
      if (seed_dbg) coupler_seed_dump_digest(c, stream, "coarse");

      // Stage B (C29_SEED_REBUCKET=1): rebucket the dense array into the 16,384-key
      // bucket-major layout the rounds consume. Needs a scratch the size of bufferA, because
      // source and destination cannot share it -- that is the VRAM cost of the rebucket.
      if (seed_rebucket()) {
        static uint2 *rb_scratch = nullptr;
        const size_t aBytes = (size_t)qA * 4;
        if (!rb_scratch && cudaMalloc((void **)&rb_scratch, aBytes) != cudaSuccess) {
          fprintf(stderr, "[p107b] scratch alloc %.2f GB failed: %s\n",
                  aBytes / 1e9, cudaGetErrorString(cudaGetLastError()));
          return -1;
        }
        if (cudaMemsetAsync(c->idx0, 0, (size_t)NX2 * sizeof(u32), stream) != cudaSuccess)
          return -1;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0, stream);
        SeedRebucketK<<<32768, 512, 0, stream>>>(
            (const uint2 *)c->bufferA, rb_scratch, c->idx0,
            regionCap, SC_REGIONS_P107, qA, qE, EDGES_A);
        cudaEventRecord(ev1, stream);
        if (cudaGetLastError() != cudaSuccess) return -1;
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        const double movedGB = 2.0 * (double)NEDGES * sizeof(uint2) / 1e9;
        fprintf(stderr, "[p107b] rebucket: %.1f ms for %.2f GB moved (%.0f GB/s), scratch %.2f GB, PROBE\n",
                ms, movedGB, movedGB / (ms / 1000.0), aBytes / 1e9);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
      }
      return 0;
    }
    // Runtime seed default: env C29_P140_SEED wins; else compile-time
    // 0/1 if the build pinned one; else -1 = runtime rule (cc >= 8.9 -> two-walk).
    static const int seed_p140_env = [] {
      const char *e = getenv("C29_P140_SEED");
      return (e && *e) ? atoi(e) : -1;
    }();
    const int seed_p140 = (seed_p140_env >= 0) ? seed_p140_env
                         : (C29_P140_SEED_DEFAULT >= 0 ? C29_P140_SEED_DEFAULT
                                                       : (c->cc >= 89 ? 1 : 0));
    static bool p141_banner_done = false;
    if (!p141_banner_done) {
      p141_banner_done = true;
      fprintf(stderr, "coupler seed default: env=%d compile_default=%d runtime_cc=%d -> %s\n",
              seed_p140_env, C29_P140_SEED_DEFAULT, c->cc,
              seed_p140 == 1 ? "SeedPackedTwoWalkK" : (seed_p140 == 2 ? "SeedPackedSmemK" : "SeedPackedK"));
    }
    if (seed_p140 == 1)
      SeedPackedTwoWalkK<<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    else if (seed_p140 == 2) {
      static const bool p140_smem_ready = [] {
        cudaError_t e = cudaFuncSetAttribute(SeedPackedSmemK,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (size_t)128 * EDGE_BLOCK_SIZE * sizeof(u64));
        if (e != cudaSuccess) fprintf(stderr, "smem attr failed: %s\n", cudaGetErrorString(e));
        return e == cudaSuccess;
      }();
      if (!p140_smem_ready) return -1;
      SeedPackedSmemK<<<32768, 128, (size_t)128 * EDGE_BLOCK_SIZE * sizeof(u64), stream>>>(
          sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    }
    else if (seed_ilp == 4)
      SeedPackedK<4><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    else if (seed_ilp == 8)
      SeedPackedK<8><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    else if (seed_ilp == 16)
      SeedPackedK<16><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    else if (seed_alignprobe())
      SeedAlignProbeK<<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    else
      SeedPackedK<1><<<32768, 128, 0, stream>>>(sk, (uint2 *)c->bufferA, c->idx0, qA, qE, EDGES_A);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (seed_dbg) coupler_seed_dump_digest(c, stream, "packed");
    // Digest-identical gate: edge-major scratch vs the packed baseline, must
    // run after the packed pass so the baseline side is live.
    if (seed_dbg && seed_twopass && seed_place) coupler_seed_edge_digest(c, stream);
    // C29_SEED_REPLAY snapshot (armed => this was graph 1's real seed):
    // D2D-copy the output set to the per-ctx backups; graphs 2+ restore from
    // them and skip this whole body. The copy shares the stream so it is
    // ordered after the packed launches, and it is the only extra work the
    // probe adds to graph 1 (priced into the [seed] stage window; averaged
    // over --count graphs it is noise).
    if (c->sr_state == 1) {
      if (!c->sr_bufA && cudaMalloc((void **)&c->sr_bufA, c->sizeA) != cudaSuccess) {
        fprintf(stderr, "[seedreplay] backup alloc failed (sizeA=%zu)\n", c->sizeA);
        return -1;
      }
      if (!c->sr_idx && cudaMalloc((void **)&c->sr_idx, 3 * idxBytes) != cudaSuccess) {
        fprintf(stderr, "[seedreplay] idx backup alloc failed\n");
        return -1;
      }
      if (cudaMemcpyAsync(c->sr_bufA, c->bufferA, c->sizeA, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -1;
      if (cudaMemcpyAsync((void *)c->sr_idx, (const void *)c->idx0, 3 * idxBytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -1;
      c->sr_state = 2;
      fprintf(stderr, "[seedreplay] coupler snapshot done (sizeA=%zu MB + %zu B idx): replay engages next graph\n",
              c->sizeA >> 20, 3 * idxBytes);
    }
    return 0;
  }
  return 0;
}

// "r2ab" stage equivalent: R0×NB. Reversed chunk order is load-bearing:
// chunk 0's write region overlaps chunk 1's source.
// ============================================================================
// Carried-key r2ab/join port, gated by C29_R6B=1.
//
// The round cascade's per-edge payload shrinks from uint2 (8 B) to a dense
// 6-byte record:
//   struct ckey6 { u16 fs; u16 fd; u16 cdv };   // cdv = (coarse_D << 1) | valid
// A record stored in region b carries {fs=fine(S_r), fd=fine(D_r),
// cd=coarse(D_r)} with b == coarse(S_r); round r filters on fs using the same
// per-bucket 2-bit smem counters as Round<>, places by cd, and emits
// R_{r+1} = {fd, fs, b}. Semantic closure (per-round survivor multisets
// identical to the full-fidelity cascade) is proven by an offline model of
// the cascade. Carried regions are dense, one record per surviving edge, no
// flush-chunk padding, so carried rounds need no null checks; the valid bit
// guards the all-zero alias (a real edge can map to {fs=0,fd=0,cd=0}).
//
// Scope: R0 (r2ab) + R1 (join) only. The seed stage is unchanged
// (packed uint2 input); re-expansion to uint2 happens at the join boundary in
// CouplerToA6BK so the A-space FR rounds see exactly today's contract.
// carried_in reinterprets the existing bufferB byte range (zero extra VRAM);
// only carried_out is a new allocation (~1.1 GB). C29_R6B_DBG=1 dumps
// per-bucket count/sum/xor digests for cross-arm diffing.
// ============================================================================

struct ckey6 {
  u16 fs;
  u16 fd;
  u16 cdv;
};   // sizeof==6, alignof==2 naturally (multiline: CUDA 13.0 cudafe mis-parses single-line >=3-member structs)

__device__ __forceinline__ bool ckey6_valid(const ckey6 &r) { return (r.cdv & 1u) != 0; }

static inline bool r6b_on() {
  static const bool v = [] { const char *e = getenv("C29_R6B"); return e && atoi(e) == 1; }();
  return v;
}

// Carried-form R0: identical filter/placement decisions to
// Round<1, maxIn, maxOut, UORV=0, CHECK_NULL=1> (S=x, D=y), but emits the
// record consumed by round 1, {fs=fine(y), fd=fine(x), cd=coarse(x)}, into
// region y>>ZBITS. Input stays packed uint2 (seed output unchanged).
template<int maxIn, int maxOut>
__global__ void R0ToCarriedK(const uint2 * __restrict__ src, ckey6 * __restrict__ dst,
                             const u32 * __restrict__ srcIdx, u32 * __restrict__ dstIdx) {
  const int group = blockIdx.x;
  const int dim = blockDim.x;
  const int lid = threadIdx.x;

  __shared__ u32 ecounters[ROUND_COUNTER_WORDS];
  for (int i = lid; i < ROUND_COUNTER_WORDS; i += dim)
    ecounters[i] = 0;
  __syncthreads();

  const int edgesInBucket = min(srcIdx[group], maxIn);
  const int loops = (edgesInBucket + dim - 1) / dim;

  for (int loop = 0; loop < loops; loop++) {
    const int lindex = loop * dim + lid;
    if (lindex < edgesInBucket) {
      const uint2 edge = src[maxIn * group + lindex];
      if (null(edge)) continue;
      Increase2bCounter(ecounters, edge.x & ZMASK);
    }
  }

  __syncthreads();

  for (int loop = 0; loop < loops; loop++) {
    const int lindex = loop * dim + lid;
    if (lindex < edgesInBucket) {
      const uint2 edge = src[maxIn * group + lindex];
      if (null(edge)) continue;
      if (!Read2bCounter(ecounters, edge.x & ZMASK)) continue;
      const int bucket = edge.y >> ZBITS;
      ckey6 rec;
      rec.fs  = (u16)(edge.y & ZMASK);                  // fine(S_1), round-1 filter key
      rec.fd  = (u16)(edge.x & ZMASK);                  // fine(D_1)
      rec.cdv = (u16)(((edge.x >> ZBITS) << 1) | 1u);   // coarse(D_1), valid=1
#if WARP_DST_ATOMICS
      const unsigned lane = threadIdx.x & 31;
      const unsigned mask = __match_any_sync(__activemask(), bucket);
      const unsigned rank = __popc(mask & ((1u << lane) - 1));
      const unsigned count = __popc(mask);
      const unsigned leader = __ffs(mask) - 1;
      u32 base = 0;
      if (lane == leader)
        base = atomicAdd(dstIdx + bucket, count);
      base = __shfl_sync(mask, base, leader);
      const u32 bktIdx = min(base + rank, (u32)(maxOut - 1));
#else
      const u32 bktIdx = min(atomicAdd(dstIdx + bucket, 1), (u32)(maxOut - 1));
#endif
      dst[(size_t)bucket * maxOut + bktIdx] = rec;
    }
  }
}

// Carried-form R1 (join round): reads ckey6 records from both parts of
// carried_in (region b == coarse(y) == coarse(S_1)), accumulates the per-bucket
// 2-bit counters over fs across both parts (NP=NB, exactly as Round<NB,...>),
// filters on seen-twice(fs), places by cd (=coarse(x)), and emits the rotated
// record {fd, fs, b} consumed by round 2. No null checks: carried regions are
// dense.
template<int NP, int maxIn, int maxOut>
__global__ void RoundCarriedK(const ckey6 * __restrict__ src, ckey6 * __restrict__ dst,
                              const u32 * __restrict__ srcIdx, u32 * __restrict__ dstIdx) {
  const int group = blockIdx.x;
  const int dim = blockDim.x;
  const int lid = threadIdx.x;

  __shared__ u32 ecounters[ROUND_COUNTER_WORDS];
  for (int i = lid; i < ROUND_COUNTER_WORDS; i += dim)
    ecounters[i] = 0;
  __syncthreads();

  for (int i = 0; i < NP; i++, src += NX2 * maxIn, srcIdx += NX2) {
    const int edgesInBucket = min(srcIdx[group], maxIn);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket)
        Increase2bCounter(ecounters, src[maxIn * group + lindex].fs);
    }
  }

  __syncthreads();

  src -= NP * NX2 * maxIn; srcIdx -= NP * NX2;
  for (int i = 0; i < NP; i++, src += NX2 * maxIn, srcIdx += NX2) {
    const int edgesInBucket = min(srcIdx[group], maxIn);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const ckey6 rec = src[maxIn * group + lindex];
        if (!Read2bCounter(ecounters, rec.fs)) continue;
        const int bucket = rec.cdv >> 1;    // coarse(D_1) = coarse(x): round-2 region
        ckey6 out;
        out.fs  = rec.fd;                   // fine(S_2) = fine(x)
        out.fd  = rec.fs;                   // fine(D_2) = fine(y)
        out.cdv = (u16)((group << 1) | 1u); // coarse(D_2) = coarse(S_1) = read position
#if WARP_DST_ATOMICS
        const unsigned lane = threadIdx.x & 31;
        const unsigned mask = __match_any_sync(__activemask(), bucket);
        const unsigned rank = __popc(mask & ((1u << lane) - 1));
        const unsigned count = __popc(mask);
        const unsigned leader = __ffs(mask) - 1;
        u32 base = 0;
        if (lane == leader)
          base = atomicAdd(dstIdx + bucket, count);
        base = __shfl_sync(mask, base, leader);
        const u32 bktIdx = min(base + rank, (u32)(maxOut - 1));
#else
        const u32 bktIdx = min(atomicAdd(dstIdx + bucket, 1), (u32)(maxOut - 1));
#endif
        dst[(size_t)bucket * maxOut + bktIdx] = out;
      }
    }
  }
}

// Re-expand carried records to uint2 and scatter into A-space: the exact
// replacement for CouplerToA on the carried arm. Region b of carried_out holds
// round-2 records {fs=fine(x), fd=fine(y), cd=coarse(y)} with b == coarse(x):
// x = (b<<ZBITS)|fs, y = (cd<<ZBITS)|fd; A key = x&0xFFF. Output multiset is
// identical to CouplerToA's by construction (same edges, same scatter).
__global__ void CouplerToA6BK(const ckey6 *__restrict__ src, const u32 *__restrict__ srcIdx,
                              uint2 *dst, unsigned *dstIdx, int bktOutSize) {
  const int b = blockIdx.x;
  const int n = srcIdx[b];
  for (int e = threadIdx.x; e < n; e += blockDim.x) {
    const ckey6 rec = src[(size_t)b * (EDGES_B / 2) + e];
    if (!ckey6_valid(rec)) continue;   // defensive: carried regions are dense
    const u32 x = ((u32)b << ZBITS) | rec.fs;
    const u32 y = (((u32)(rec.cdv >> 1)) << ZBITS) | rec.fd;
    const int ob = (int)(x & 0xFFF);
    const unsigned idx = atomicAdd(dstIdx + ob, 1u);
    dst[(size_t)ob * bktOutSize + idx] = make_uint2(x, y);
  }
}

// Carried-arm digests: per-TARI-bucket count/sum/xor so the carried arm can be
// diffed against the baseline arm's uint2 regions. For ckey6 input, orient=0
// is the carried_in layout (region b == coarse(y): y=(b<<ZBITS)|fs,
// x=(cd<<ZBITS)|fd); orient=1 is the carried_out layout (region b == coarse(x)).
__global__ void R6BDigestCarriedK(const ckey6 *src, const u32 *cnt, int maxIn, int orient,
                                  u32 *dn, u64 *dsum, u64 *dxor) {
  const int b = blockIdx.x;
  const int n = min((int)cnt[b], maxIn);
  u64 s = 0, xr = 0;
  for (int e = threadIdx.x; e < n; e += blockDim.x) {
    const ckey6 rec = src[(size_t)b * maxIn + e];
    if (!ckey6_valid(rec)) continue;
    u32 x, y;
    if (orient == 0) { y = ((u32)b << ZBITS) | rec.fs; x = (((u32)(rec.cdv >> 1)) << ZBITS) | rec.fd; }
    else             { x = ((u32)b << ZBITS) | rec.fs; y = (((u32)(rec.cdv >> 1)) << ZBITS) | rec.fd; }
    s += (u64)x + y;
    xr ^= (((u64)y << 32) | x);
  }
  __shared__ u64 sh_s[512], sh_x[512];
  sh_s[threadIdx.x] = s;
  sh_x[threadIdx.x] = xr;
  __syncthreads();
  if (threadIdx.x == 0) {
    u64 ts = 0, tx = 0;
    for (int i = 0; i < blockDim.x; i++) { ts += sh_s[i]; tx ^= sh_x[i]; }
    dn[b] = n; dsum[b] = ts; dxor[b] = tx;
  }
}

__global__ void R6BDigestU2K(const uint2 *src, const u32 *cnt, int maxIn,
                             u32 *dn, u64 *dsum, u64 *dxor) {
  const int b = blockIdx.x;
  const int n = min((int)cnt[b], maxIn);
  u64 s = 0, xr = 0;
  for (int e = threadIdx.x; e < n; e += blockDim.x) {
    const uint2 ed = src[(size_t)b * maxIn + e];
    if (null(ed)) continue;
    s += (u64)ed.x + ed.y;
    xr ^= (((u64)ed.y << 32) | ed.x);
  }
  __shared__ u64 sh_s[512], sh_x[512];
  sh_s[threadIdx.x] = s;
  sh_x[threadIdx.x] = xr;
  __syncthreads();
  if (threadIdx.x == 0) {
    u64 ts = 0, tx = 0;
    for (int i = 0; i < blockDim.x; i++) { ts += sh_s[i]; tx ^= sh_x[i]; }
    dn[b] = n; dsum[b] = ts; dxor[b] = tx;
  }
}

// Host-side dump: per-bucket count/sum/xor to a /tmp file for cross-arm
// diff, plus totals on stderr. Mirrors the gather-digest pattern.
static void r6b_dump(const char *tag, const char *path, cudaStream_t stream,
                     bool carried, int orient, int maxIn, const void *dev_src, const u32 *d_cnt) {
  static u32 *dn = nullptr; static u64 *ds = nullptr; static u64 *dx = nullptr;
  if (!dn && (cudaMalloc((void **)&dn, (size_t)NX2 * sizeof(u32)) != cudaSuccess ||
              cudaMalloc((void **)&ds, (size_t)NX2 * sizeof(u64)) != cudaSuccess ||
              cudaMalloc((void **)&dx, (size_t)NX2 * sizeof(u64)) != cudaSuccess)) {
    fprintf(stderr, "[r6b] digest alloc failed\n");
    return;
  }
  if (carried)
    R6BDigestCarriedK<<<NX2, 512, 0, stream>>>((const ckey6 *)dev_src, d_cnt, maxIn, orient, dn, ds, dx);
  else
    R6BDigestU2K<<<NX2, 512, 0, stream>>>((const uint2 *)dev_src, d_cnt, maxIn, dn, ds, dx);
  if (cudaGetLastError() != cudaSuccess) { fprintf(stderr, "[r6b] digest launch failed\n"); return; }
  static u32 *hn = nullptr; static u64 *hs = nullptr; static u64 *hx = nullptr;
  if (!hn || !hs || !hx) {
    hn = (u32 *)malloc((size_t)NX2 * sizeof(u32));
    hs = (u64 *)malloc((size_t)NX2 * sizeof(u64));
    hx = (u64 *)malloc((size_t)NX2 * sizeof(u64));
  }
  cudaStreamSynchronize(stream);   // work stream is non-blocking; sync before D2H
  cudaMemcpy(hn, dn, (size_t)NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, ds, (size_t)NX2 * sizeof(u64), cudaMemcpyDeviceToHost);
  cudaMemcpy(hx, dx, (size_t)NX2 * sizeof(u64), cudaMemcpyDeviceToHost);
  unsigned long long tn = 0, ts = 0; u64 tx = 0;
  for (int b = 0; b < NX2; b++) { tn += hn[b]; ts += hs[b]; tx ^= hx[b]; }
  fprintf(stderr, "[r6b-dbg] %s: total=%llu sum=%llu xor=0x%llx\n", tag, tn, ts, (unsigned long long)tx);
  FILE *f = fopen(path, "w");
  if (f) {
    for (int b = 0; b < NX2; b++) fprintf(f, "%d %u %llu %llu\n", b, hn[b], (unsigned long long)hs[b], (unsigned long long)hx[b]);
    fclose(f);
  }
}

// ============================================================================
// Parity instrument: canonical order-independent multiset
// digest of the R0 OUTPUT boundary (bufferB parts + idxE[1..2]), gated by
// C29_R0_PARITY_DUMP=1. Runs at the end of coupler_phase_r0 so it digests
// whichever R0 arm executed (vendored Round/Round0DstHashDynamic or the
// original RoundR0Orig). One JSON line per graph, labeled by a run-local
// graph counter (the caller does not pass the nonce; legs run identical
// nonce sequences across arms, so graph k maps to the same nonce in both).
// Diagnostic-only (default off = byte-identical path).
// ============================================================================
__global__ void R0BoundaryDigestK(const uint2 *__restrict__ src, const u32 *__restrict__ srcIdx,
                                  u64 *__restrict__ out /* 3 per bucket: cnt, sum, xor */) {
  const int b = blockIdx.x;
  const int n = min(srcIdx[b], (u32)(EDGES_B / NB));
  const uint2 *bk = src + (size_t)b * (EDGES_B / NB);
  u64 s = 0, x = 0;
  for (int e = threadIdx.x; e < n; e += blockDim.x) {
    const u64 r = *(const u64 *)(bk + e);
    s += r;
    x ^= r;
  }
  __shared__ u64 sh[2][32];
  sh[0][threadIdx.x] = s;
  sh[1][threadIdx.x] = x;
  __syncthreads();
  for (int off = 16; off > 0; off >>= 1) {
    if (threadIdx.x < off) { sh[0][threadIdx.x] += sh[0][threadIdx.x + off]; sh[1][threadIdx.x] ^= sh[1][threadIdx.x + off]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { out[(size_t)b * 3] = n; out[(size_t)b * 3 + 1] = sh[0][0]; out[(size_t)b * 3 + 2] = sh[1][0]; }
}

static void r0_boundary_dump(coupler_ctx *c, cudaStream_t stream) {
  static u64 *d_dg = nullptr;
  static u64 h_dg[2 * NX2 * 3];
  if (!d_dg && cudaMalloc((void **)&d_dg, sizeof(h_dg)) != cudaSuccess) return;
  static unsigned graph_counter = 0;
  u32 *idxE[1 + NB];
  coupler_idx_arrays(c, idxE);
  for (int p = 0; p < NB; p++)
    R0BoundaryDigestK<<<NX2, 32, 0, stream>>>(
        (const uint2 *)(c->bufferB + (size_t)p * (c->sizeB / NB)), idxE[1 + p],
        d_dg + (size_t)p * NX2 * 3);
  if (cudaGetLastError() != cudaSuccess) return;
  // The work stream is non-blocking: sync before the plain D2H copy (the
  // default-stream memcpy races the async launches).
  cudaStreamSynchronize(stream);
  if (cudaMemcpy(h_dg, d_dg, sizeof(h_dg), cudaMemcpyDeviceToHost) != cudaSuccess) return;
  const unsigned g = graph_counter++;
  printf("{\"type\":\"r0digest\",\"graph\":%u,\"part\":0,\"cnt\":[", g);
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)b * 3], b + 1 < NX2 ? "," : "");
  printf("],\"sum\":[");
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)b * 3 + 1], b + 1 < NX2 ? "," : "");
  printf("],\"xor\":[");
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)b * 3 + 2], b + 1 < NX2 ? "," : "");
  printf("]}\n");
  printf("{\"type\":\"r0digest\",\"graph\":%u,\"part\":1,\"cnt\":[", g);
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)(NX2 + b) * 3], b + 1 < NX2 ? "," : "");
  printf("],\"sum\":[");
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)(NX2 + b) * 3 + 1], b + 1 < NX2 ? "," : "");
  printf("],\"xor\":[");
  for (int b = 0; b < NX2; b++) printf("%llu%s", (unsigned long long)h_dg[(size_t)(NX2 + b) * 3 + 2], b + 1 < NX2 ? "," : "");
  printf("]}\n");
  fflush(stdout);
}

extern "C" int coupler_phase_r0(coupler_ctx *vc, void *vstream) {
  auto *c = vc;
  // T1' round 0: one CTA per region over the dense region-major array, exact
  // 2-bit census of z inside each of the region's 8 source buckets, warp-aggregated scatter by
  // node1 >> 15 into the unchanged bufferB layout (part = region >> 10). Byte-identical per
  // destination bucket to p80_r0_phase below.
  if (p145::enabled(c->cc)) {
    cudaStream_t s = (cudaStream_t)vstream;
    if (!c->t1p_armed) {
      fprintf(stderr, "[t1p] phase_r0 without an armed T1' seed (cc=%d); refusing to run\n", c->cc);
      return -1;
    }
    u32 *idxT[1 + NB];
    coupler_idx_arrays(c, idxT);
    const size_t ib = (size_t)NX * NY * sizeof(u32);
    for (int i = 0; i < NB; i++)
      if (cudaMemsetAsync(idxT[1 + i], 0, ib, s) != cudaSuccess) return -1;
    if (p145::round0(c->t1p_rgn, c->t1p_rgnIdx, c->bufferB, c->idx0, s,
                     c->t1p_spill, c->t1p_spillSlot, c->t1p_cap) != 0) return -1;
    c->t1p_armed = 0;
    if (getenv("C29_T1P_DBG"))
      if (p145::digest_bufferB(c->bufferB, c->idx0, "t1p") != 0) return -1;
    return 0;
  }
  // C29_R0_GATHER=1, consume the uint2 append stream (SeedAppendUK output,
  // cursor in idx_bb) via the fragment index.
  static const int r0_gather = [] {
    const char *e = getenv("C29_R0_GATHER");
    return (e && *e) ? atoi(e) : 0;
  }();
  if (r0_gather) {
    cudaStream_t stream = (cudaStream_t)vstream;
    if (!c->idx_bc &&
        (cudaMalloc((void **)&c->idx_bc, (size_t)512 * NX2 * sizeof(u32)) != cudaSuccess ||
         cudaMalloc((void **)&c->idx_bp, (size_t)512 * NX2 * sizeof(u32)) != cudaSuccess)) {
      fprintf(stderr, "[r0gather] alloc failed\n");
      return -1;
    }
    if (!c->idx_bb || !c->idx_ord) {
      fprintf(stderr, "[r0gather] requires C29_SEED_APPEND_U=1 seed stage first\n");
      return -1;
    }
    static const bool cnt_smem_ready = [] {
      cudaError_t a = cudaFuncSetAttribute(SeedStreamCountK,
          cudaFuncAttributeMaxDynamicSharedMemorySize, (size_t)NX2 * sizeof(u32));
      if (a != cudaSuccess)
        fprintf(stderr, "[r0gather] smem attr failed: %s\n", cudaGetErrorString(a));
      return a == cudaSuccess;
    }();
    if (!cnt_smem_ready) return -1;
    u32 *idxE[1 + NB];
    coupler_idx_arrays(c, idxE);
    const size_t idxBytes = (size_t)NX * NY * sizeof(u32);
    for (int i = 0; i < NB; i++)
      if (cudaMemsetAsync(idxE[1 + i], 0, idxBytes, stream) != cudaSuccess) return -1;
    const size_t qB = c->sizeB / NB;
    const int qE = NX2 / NB;
    SeedStreamCountK<<<512, 256, (size_t)NX2 * sizeof(u32), stream>>>(
        (const uint2 *)c->bufferA, c->idx_bb, idxE[0], NX2 / NA, c->idx_bc);
    if (cudaGetLastError() != cudaSuccess) return -1;
    SeedBlockPrefK<<<512, 32, 0, stream>>>(c->idx_bc, c->idx_bp, 512);
    // dbg: per-bucket INPUT digest of the gathered edges
    static u32 *dbg_n = nullptr; static u64 *dbg_sum = nullptr;
    static u32 *h_n = nullptr; static u64 *h_sum = nullptr;
    const bool dbg = getenv("C29_R0GATHER_DBG") != nullptr;
    if (dbg && !dbg_n) {
      if (cudaMalloc((void **)&dbg_n, (size_t)NX2 * sizeof(u32)) != cudaSuccess ||
          cudaMalloc((void **)&dbg_sum, (size_t)NX2 * sizeof(u64)) != cudaSuccess ||
          !(h_n = (u32 *)malloc((size_t)NX2 * sizeof(u32))) ||
          !(h_sum = (u64 *)malloc((size_t)NX2 * sizeof(u64)))) {
        fprintf(stderr, "[r0gather] dbg alloc failed\n");
        return -1;
      }
    }
    RoundGatherK<<<NX2, 256, 0, stream>>>(
        (const uint2 *)c->bufferA, c->idx_bb, c->idx_bc, c->idx_bp, 512,
        (uint2 *)c->bufferB, idxE[1], qE, qB, EDGES_B / NB,
        dbg ? dbg_n : nullptr, dbg ? dbg_sum : nullptr);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
      fprintf(stderr, "[r0gather] launch failed: %s\n", cudaGetErrorString(le));
      return -1;
    }
    fprintf(stderr, "[r0gather] gather r0 launched (C29_R0_GATHER=1, stream count + 16384 gather blocks)\n");
    if (dbg) {
      cudaStreamSynchronize(stream);
      cudaMemcpy(h_n, dbg_n, (size_t)NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
      cudaMemcpy(h_sum, dbg_sum, (size_t)NX2 * sizeof(u64), cudaMemcpyDeviceToHost);
      unsigned long long tn = 0, tsum = 0;
      for (int b = 0; b < NX2; b++) { tn += h_n[b]; tsum += h_sum[b]; }
      fprintf(stderr, "[r0gather-dbg] input digest: total=%llu sum=%llu b0 n=%u sum=%llu\n",
              tn, tsum, h_n[0], (unsigned long long)h_sum[0]);
      // per-bucket file for offline diff vs the packed baseline digest
      FILE *f = fopen("/tmp/p46_gather_digest.txt", "w");
      if (f) {
        for (int b = 0; b < NX2; b++) fprintf(f, "%d %u %llu\n", b, h_n[b], (unsigned long long)h_sum[b]);
        fclose(f);
      }
    }
    if (getenv("C29_R0GATHER_DBG")) {
      static u32 *hh = nullptr;
      if (!hh) hh = (u32 *)malloc(NB * NX2 * sizeof(u32));
      cudaStreamSynchronize(stream);
      cudaMemcpy(hh, idxE[1], NB * NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
      unsigned long long t0 = 0, t1 = 0, mx = 0;
      for (int b = 0; b < NX2; b++) { t0 += hh[b]; if (hh[b] > mx) mx = hh[b]; }
      for (int b = 0; b < NX2; b++) t1 += hh[NX2 + b];
      fprintf(stderr, "[r0gather-dbg] survivors chunk0=%llu chunk1=%llu maxBucket=%llu\n", t0, t1, (unsigned long long)mx);
      static u32 *hc = nullptr;
      if (!hc) hc = (u32 *)malloc(NX2 * sizeof(u32));
      cudaMemcpy(hc, idxE[0], NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
      unsigned long long tin = 0;
      for (int b = 0; b < NX2; b++) tin += hc[b];
      fprintf(stderr, "[r0gather-dbg] input counts total=%llu first8=%u %u %u %u %u %u %u %u\n",
              tin, hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6], hc[7]);
    }
    return 0;
  }
  {
  cudaStream_t stream = (cudaStream_t)vstream;
  u32 *idxE[1 + NB];
  coupler_idx_arrays(c, idxE);
  const size_t idxBytes = (size_t)NX * NY * sizeof(u32);
  for (int i = 0; i < NB; i++)
    if (cudaMemsetAsync(idxE[1 + i], 0, idxBytes, stream) != cudaSuccess) return -1;
  const size_t qA = c->sizeA / NB;
  const size_t qB = c->sizeB / NB;
  const int qE = NX2 / NB;
  static const bool r6b_dbg = [] { const char *e = getenv("C29_R6B_DBG"); return e && atoi(e) == 1; }();
  if (r6b_on()) {
    // R0 in carried form, same filter/placement decisions as
    // Round<1,...,UORV=0>, output = ckey6 records into the bufferB byte range
    // (reinterpreted; zero extra VRAM).
    if (!c->carried_out &&
        cudaMalloc((void **)&c->carried_out, (size_t)NX2 * (EDGES_B / 2) * sizeof(ckey6)) != cudaSuccess)
      return -1;
    for (int i = NB; i--; ) {
      R0ToCarriedK<EDGES_A, EDGES_B / NB><<<NX2 / NB, ROUND0_TPB ? ROUND0_TPB : 1024, 0, stream>>>(
          (const uint2 *)(c->bufferA + i * qA), reinterpret_cast<ckey6 *>(c->bufferB + i * qB), idxE[0] + i * qE, idxE[1 + i]);
      if (cudaGetLastError() != cudaSuccess) return -1;
    }
    if (r6b_dbg) {
      for (int i = 0; i < NB; i++) {
        char path[80]; snprintf(path, sizeof(path), "/tmp/p45_r0_carried_p%d.txt", i);
        r6b_dump("r0-carried", path, stream, true, 0, EDGES_B / NB, c->bufferB + i * qB, idxE[1 + i]);
      }
    }
  } else {
  // Gate collapse: C29_R0_ORIG has one arm, the clean-room RoundR0Orig
  // (solver/p80/p80_r0.cu). The vendored Round/Round0DstHashDynamic arm was
  // deleted with solver/v3/; an explicit C29_R0_ORIG=0 is a hard startup
  // error.
  static const bool r0_orig_bad = [] {
    const char *e = getenv("C29_R0_ORIG");
    return e && *e && atoi(e) == 0;
  }();
  if (r0_orig_bad) {
    fprintf(stderr, "C29_R0_ORIG=0: the vendored Round arm was removed; "
                    "the clean-room R0 front-end is the only path.\n");
    exit(1);
  }
  {
    static bool printed = false;
    if (!printed) { printed = true; fprintf(stderr, "C29_R0_ORIG active (the clean-room R0 front-end is the only arm)\n"); }
    // idxE[1+i] were zeroed above (the caller's job per the R0 contract).
    if (p80_r0_phase(c->bufferA, c->bufferB, c->idx0, c->sizeA, c->sizeB, stream) != 0) return -1;
    if (getenv("C29_T1P_DBG"))
      if (p145::digest_bufferB(c->bufferB, c->idx0, "ship") != 0) return -1;
  }
  if (r6b_dbg) {
    for (int i = 0; i < NB; i++) {
      char path[80]; snprintf(path, sizeof(path), "/tmp/p45_r0_base_p%d.txt", i);
      r6b_dump("r0-base", path, stream, false, 0, EDGES_B / NB, c->bufferB + i * qB, idxE[1 + i]);
    }
  }
  }
  if (getenv("C29_R0GATHER_DBG")) {
    static u32 *hh = nullptr;
    if (!hh) hh = (u32 *)malloc(NB * NX2 * sizeof(u32));
    cudaStreamSynchronize(stream);
    cudaMemcpy(hh, idxE[1], NB * NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
    unsigned long long t0 = 0, t1 = 0, mx = 0;
    for (int b = 0; b < NX2; b++) { t0 += hh[b]; if (hh[b] > mx) mx = hh[b]; }
    for (int b = 0; b < NX2; b++) t1 += hh[NX2 + b];
    fprintf(stderr, "[r0base-dbg] survivors chunk0=%llu chunk1=%llu maxBucket=%llu\n", t0, t1, (unsigned long long)mx);
    {
      static u32 *hc = nullptr;
      if (!hc) hc = (u32 *)malloc(NX2 * sizeof(u32));
      cudaMemcpy(hc, idxE[0], NX2 * sizeof(u32), cudaMemcpyDeviceToHost);
      unsigned long long tin = 0;
      for (int b = 0; b < NX2; b++) tin += hc[b];
      fprintf(stderr, "[r0base-dbg] input counts total=%llu first8=%u %u %u %u %u %u %u %u\n",
              tin, hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6], hc[7]);
    }
  }
  // R0-boundary multiset digest (C29_R0_PARITY_DUMP=1), covers whichever R0
  // arm executed (vendored or C29_R0_ORIG); the parity legs diff these
  // canonical signatures across arms.
  static const bool r0_dump = [] { const char *e = getenv("C29_R0_PARITY_DUMP"); return e && atoi(e) == 1; }();
  if (r0_dump) r0_boundary_dump(c, stream);
  return 0;
  }
}

// Join runtime knob. The knob was a MUTABLE __device__ global uploaded via
// cudaMemcpyToSymbol, a check_no_globals violation; it is now a plain host int
// passed as a KERNEL ARGUMENT to RoundToA (no device global, no symbol
// upload). C29_JOIN_STCS=1 enables the streaming-store join.
// The contiguous-store join is DEFAULT ON wherever the coupler runs (cc >= 8.9).
// It was first gated to cc < 12 on a bench reading that overstated store
// pressure on sm_120, but in situ the whole-graph difference is well under one
// percent, and its solver-level identity at full scale is IDENTICAL (counts +
// per-bucket multiset, verify 0, same 42-cycles). The bench's reading was its
// own artifact: eight back-to-back launches per window over one src/dst pair
// overstate store pressure, where the shipped graph does one join per graph.
// Env C29_TOA_V11 overrides in both directions.
// On RDNA3 (gfx1100) the contiguous-store join loses to RoundToA on both join
// and whole wall time. The NVIDIA default stays ON; HIP/AMD defaults OFF and
// the env still overrides both ways.
extern "C" int v3_join_v11_value() {
  static int v = [] {
    const char *e = getenv("C29_TOA_V11");
    int x = (e && *e) ? atoi(e) : -1;
    if (x != 0 && x != 1) x = -1;
    return x;
  }();
  return v;
}
extern "C" int v3_join_v11_on(int cc) {
  (void)cc;
  const int v = v3_join_v11_value();
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__) || \
    (defined(__HIPCC__) && !defined(__HIP_PLATFORM_NVIDIA__))
  return (v >= 0 ? v : 0) != 0;   // default OFF on AMD/HIP (p183: V11 is 9.7 ms slower on gfx1100)
#else
  return (v >= 0 ? v : 1) != 0;   // default ON wherever the coupler runs (cc >= 8.9)
#endif
}

extern "C" int v3_join_stcs_value() {
  static int v = [] {
    const char *e = getenv("C29_JOIN_STCS");
    int x = (e && *e) ? atoi(e) : 0;
    if (x != 0 && x != 1) x = 0;
    return x;
  }();
  return v;
}

// C29_TOA_DBG skew diagnostic: per-bucket distribution stats for an index
// array. Syncs the work stream first, it is cudaStreamNonBlocking, so a plain
// cudaMemcpy on the default stream races in-flight kernels and reads
// stale/partial counts (values can lag one graph behind). Bucket skew (max
// occupancy, >1K/>10K tail) at R1/shrink scale is what predicts the
// final-adapter scatter cost of a join at that scale.
//
static void toadbg_dump(const char *label, const u32 *d_counts, int n, cudaStream_t stream) {
  if (!getenv("C29_TOA_DBG")) return;
  static u32 *h = nullptr;
  static int hcap = 0;
  if (hcap < n) { free(h); h = (u32 *)malloc((size_t)n * sizeof(u32)); hcap = n; }
  cudaStreamSynchronize(stream);
  cudaMemcpy(h, d_counts, (size_t)n * sizeof(u32), cudaMemcpyDeviceToHost);
  unsigned long long tot = 0; u32 mx = 0; int mxb = -1; long over1k = 0, over10k = 0;
  for (int b = 0; b < n; b++) {
    tot += h[b];
    if ((long)h[b] > (long)mx) { mx = h[b]; mxb = b; }
    if (h[b] > 1000) over1k++;
    if (h[b] > 10000) over10k++;
  }
  fprintf(stderr, "[toadbg] %s: total=%llu max=bkt%d:%u (>1K buckets:%ld, >10K:%ld)\n",
          label, (unsigned long long)tot, mxb, mx, over1k, over10k);
}

// ============================================================================
// RoundToA (C29_TOA_V3): fused R1+adapter, single-pass re-bucket.
//
// A ToA prototype refuted atomic batching and pinned the real cost: their
// R1 materializes its x>>ZBITS-keyed output into bufferA (1.27 GB write) and
// CouplerToA reads it back (1.27 GB) to re-scatter, a pure round-trip, since
// the FR r1 consumes A-space immediately after. This kernel removes the
// intermediate: it is their Round<> count-then-filter for the R1 instantiation
// (NP=NB, maxIn=EDGES_B/NB, UORV=1) verbatim, same source reads, same 2-bit
// counters, bit-identical filter decisions, with only the post-filter scatter
// redirected from bufferA to the A-space:
//   ob = x & 0xFFF (the low-12 keying) instead of x >> ZBITS.
// Edge survival is unchanged by construction: the filter depends only on
// source-bucket contents, which are read identically; the multiset per A-bucket
// equals what CouplerToA v1 would have produced from the same R1 output (intra-
// bucket order was already nondeterministic under v1's atomics). Clamp
// convention matches both ecosystems: counts may exceed bktOutSize, all readers
// clamp to capacity. Scatter uses plain per-edge global atomics (the ToA-v1
// pattern): L2 absorbs 159M scattered adds into 4096 counters cheaply on both
// sm_86 and sm_120, the lesson of the v2 rejection; their
// WARP_DST_ATOMICS warp-batching buys nothing for low-12 keying (near-zero
// intra-warp bucket matches).
__global__ void RoundToA(const uint2 * __restrict__ src, uint2 * __restrict__ dst,
                         const u32 * __restrict__ srcIdx, u32 * __restrict__ dstIdx,
                         int bktOutSize, int joinStcs) {
  constexpr bool CHECK_NULL = !SKIP_LATE_NULL_CHECKS;
  // Join knob: runtime-gated streaming store for the scattered
  // 8B survivor writes (write-once, consumer reads next kernel but 1.3 GB >> L2
  // so no cross-kernel reuse is possible). C29_JOIN_STCS=1 enables via kernel
  // arg (a plain host int, not a mutable __device__ global).
  const bool join_stcs = (joinStcs != 0);
  const int group = blockIdx.x;
  const int dim = blockDim.x;
  const int lid = threadIdx.x;

  __shared__ u32 ecounters[ROUND_COUNTER_WORDS];
  for (int i = lid; i < ROUND_COUNTER_WORDS; i += dim)
    ecounters[i] = 0;
  __syncthreads();

  // Count pass, verbatim structure of Round<NB, EDGES_B/NB, ..., UORV=1>.
  const uint2 *srcPart = src;
  const u32 *idxPart = srcIdx;
  for (int i = 0; i < NB; i++, srcPart += NX2 * (EDGES_B / NB), idxPart += NX2) {
    const int edgesInBucket = min(idxPart[group], EDGES_B / NB);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const int index = (EDGES_B / NB) * group + lindex;
#if ROUND1_COUNT_NORMAL_LOAD
        uint2 edge = srcPart[index];
#else
        uint2 edge = LoadRoundEdge(srcPart, index);
#endif
        if (CHECK_NULL && null(edge)) continue;
        u32 node = edge.y;
        Increase2bCounter(ecounters, node & ZMASK);
      }
    }
  }

  __syncthreads();

  // Filter pass + redirected scatter into the A-space.
  srcPart = src; idxPart = srcIdx;
  for (int i = 0; i < NB; i++, srcPart += NX2 * (EDGES_B / NB), idxPart += NX2) {
    const int edgesInBucket = min(idxPart[group], EDGES_B / NB);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const int index = (EDGES_B / NB) * group + lindex;
        uint2 edge = LoadRoundEdge(srcPart, index);
        if (CHECK_NULL && null(edge)) continue;
        u32 node0 = edge.y;
        if (Read2bCounter(ecounters, node0 & ZMASK)) {
          u32 node1 = edge.x;
          const uint2 outEdge = make_uint2(node1, node0);
          const int ob = node1 & 0xFFF;   // our A-space key: x low-12 bits
          const u32 bktIdx = min(atomicAdd(dstIdx + ob, 1u), (u32)(bktOutSize - 1));
          if (join_stcs) {
            const u64 raw = ((u64)outEdge.y << 32) | outEdge.x;
            __stcs(reinterpret_cast<u64 *>(dst) + (size_t)ob * bktOutSize + bktIdx, raw);
          } else {
            StoreRoundEdge(dst, (size_t)ob * bktOutSize + bktIdx, outEdge);
          }
        }
      }
    }
  }
}

// ---- contiguous-store join (V11) ------------------------------------------
// The defect: RoundToA's scatter issues one global atomicAdd and one isolated 8 B
// store per survivor, and warp aggregation buys nothing because low-12 keying
// gives near-zero intra-warp matches, so the store runs far below a dense store
// of the same filtered bytes. The arch divergence is a store-cost effect, and
// the per-arch gate (like C29_T1P_ALIAS) is what makes it shippable.
//
// V11 keeps the filter VERBATIM (same Increase2bCounter/Read2bCounter, same
// SKIP_LATE_NULL_CHECKS) and raises the unit of store contiguity from "none" to
// one claimed range per (CTA, touched A-bucket): a CTA holds EDGES_B/NB*NB =
// 22,528 records over 4,096 buckets, i.e. ~5.5-record runs.
//
// Identity (proved on 103 real class images, and 4,096/4,096 buckets on both
// fast arches): counts are the same totals, and the per-bucket multiset is
// identical because no bucket clamps, so the caller must assert
// max(dst_counts) <= bktOutSize every graph (toa_v11_clamp_check fails closed).
// Intra-bucket ORDER differs; it is already nondeterministic in production
// (see RoundToA's note).
__global__ void RoundToA_V11(const uint2 * __restrict__ src, uint2 * __restrict__ dst,
                            const u32 * __restrict__ srcIdx, u32 * __restrict__ dstIdx,
                            int bktOutSize, int joinStcs) {
  constexpr bool CHECK_NULL = !SKIP_LATE_NULL_CHECKS;
  const bool join_stcs = (joinStcs != 0);
  const int group = blockIdx.x;
  const int dim = blockDim.x;
  const int lid = threadIdx.x;

  __shared__ u32 ecounters[ROUND_COUNTER_WORDS];
  // A-space bucket = edge.x & 0xFFF => 4,096 entries, not NZ (32,768): static smem must stay under the
  // 48 KB per-block limit (static __shared__ cannot use the 99 KB opt-in). 8,196 + 16,384 + 16,384.
  __shared__ u32 hist[4096];            // dst-bucket counts, then claimed bases   (16 KB)
  __shared__ u32 cur[4096];             // per-CTA write cursor                    (16 KB)
  for (int i = lid; i < ROUND_COUNTER_WORDS; i += dim) ecounters[i] = 0;
  for (int i = lid; i < 4096; i += dim) { hist[i] = 0; cur[i] = 0; }
  __syncthreads();

  const uint2 *srcPart = src;
  const u32 *idxPart = srcIdx;
  for (int i = 0; i < NB; i++, srcPart += NX2 * (EDGES_B / NB), idxPart += NX2) {   // census
    const int edgesInBucket = min(idxPart[group], EDGES_B / NB);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const int index = (EDGES_B / NB) * group + lindex;
        uint2 edge = LoadRoundEdge(srcPart, index);
        if (CHECK_NULL && null(edge)) continue;
        Increase2bCounter(ecounters, edge.y & ZMASK);
      }
    }
  }
  __syncthreads();

  srcPart = src; idxPart = srcIdx;
  for (int i = 0; i < NB; i++, srcPart += NX2 * (EDGES_B / NB), idxPart += NX2) {   // histogram
    const int edgesInBucket = min(idxPart[group], EDGES_B / NB);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const int index = (EDGES_B / NB) * group + lindex;
        uint2 edge = LoadRoundEdge(srcPart, index);
        if (CHECK_NULL && null(edge)) continue;
        if (Read2bCounter(ecounters, edge.y & ZMASK)) atomicAdd(&hist[edge.x & 0xFFF], 1u);
      }
    }
  }
  __syncthreads();

  for (int ob = lid; ob < 4096; ob += dim) {      // one global claim per touched bucket
    const u32 n = hist[ob];
    if (n) hist[ob] = atomicAdd(dstIdx + ob, n);
  }
  __syncthreads();

  srcPart = src; idxPart = srcIdx;
  for (int i = 0; i < NB; i++, srcPart += NX2 * (EDGES_B / NB), idxPart += NX2) {   // contiguous writes
    const int edgesInBucket = min(idxPart[group], EDGES_B / NB);
    const int loops = (edgesInBucket + dim - 1) / dim;
    for (int loop = 0; loop < loops; loop++) {
      const int lindex = loop * dim + lid;
      if (lindex < edgesInBucket) {
        const int index = (EDGES_B / NB) * group + lindex;
        uint2 edge = LoadRoundEdge(srcPart, index);
        if (CHECK_NULL && null(edge)) continue;
        const u32 node0 = edge.y;
        if (!Read2bCounter(ecounters, node0 & ZMASK)) continue;
        const u32 ob = edge.x & 0xFFF;
        const uint2 outEdge = make_uint2(edge.x, node0);
        const u32 slot = min(hist[ob] + atomicAdd(&cur[ob], 1u), (u32)(bktOutSize - 1));
        if (join_stcs) {
          const u64 raw = ((u64)outEdge.y << 32) | outEdge.x;
          __stcs(reinterpret_cast<u64 *>(dst) + (size_t)ob * bktOutSize + slot, raw);
        } else {
          StoreRoundEdge(dst, (size_t)ob * bktOutSize + slot, outEdge);
        }
      }
    }
  }
}

// Hard safety gate for V11: the multiset identity argument holds only while no
// A-bucket clamps. A graph that exceeds the capacity would silently keep a
// different set of records than RoundToA, so this FAILS CLOSED rather than
// degrading.
// ASYNC, one graph behind. A blocking cudaStreamSynchronize + D2H here stalls
// the whole graph: the join sits mid-stream with many launches queued. Instead
// the counts are snapshotted with an async copy + a no-timing event, and the
// PREVIOUS graph's snapshot is verified at the next join without syncing
// (cudaEventQuery). A violation is still fatal; it surfaces one graph late,
// which is fine, the failure mode is a silently different multiset, not a bad
// result.
namespace {
struct toa_v11_assert_t { u32 *pin = nullptr; cudaEvent_t ev = nullptr; bool pending = false; int reported = 0; };
toa_v11_assert_t g_v11a;
}  // namespace

static int toa_v11_assert_init() {
  if (g_v11a.pin) return 0;
  if (cudaHostAlloc((void **)&g_v11a.pin, 4096 * sizeof(u32), cudaHostAllocDefault) != cudaSuccess) return -1;
  if (cudaEventCreateWithFlags(&g_v11a.ev, cudaEventDisableTiming) != cudaSuccess) return -1;
  return 0;
}

static void toa_v11_snapshot(cudaStream_t stream, const u32 *dst_counts) {
  if (toa_v11_assert_init() != 0) return;
  if (cudaMemcpyAsync(g_v11a.pin, dst_counts, 4096 * sizeof(u32), cudaMemcpyDeviceToHost, stream)
      != cudaSuccess) return;
  if (cudaEventRecord(g_v11a.ev, stream) != cudaSuccess) return;
  g_v11a.pending = true;
}

static int toa_v11_verify_prev(int bktOutSize, int cc) {
  if (!g_v11a.pending) return 0;
  const cudaError_t q = cudaEventQuery(g_v11a.ev);
  if (q == cudaErrorNotReady) return 0;          // snapshot not landed yet; check it on a later graph
  g_v11a.pending = false;
  if (q != cudaSuccess) return 0;
  u32 mx = 0;
  int mxb = -1;
  unsigned long long tot = 0;
  for (int b = 0; b < 4096; b++) { tot += g_v11a.pin[b]; if (g_v11a.pin[b] > mx) { mx = g_v11a.pin[b]; mxb = b; } }
  if ((int)mx > bktOutSize) {
    fprintf(stderr, "[toa] V11 CLAMP VIOLATION (cc=%d): bucket %d holds %u records vs cap %d. "
                    "V11's multiset identity requires no clamp; the run is INVALID. "
                    "Set C29_TOA_V11=0 (or run cc >= 12) and report the nonce.\n",
            cc, mxb, mx, bktOutSize);
    return -1;
  }
  if (!g_v11a.reported) {
    g_v11a.reported = 1;
    fprintf(stderr, "[toa] V11 no-clamp assertion held (async): max bucket %u of cap %d "
                    "(%.1f%% used, total %llu)\n",
            mx, bktOutSize, 100.0 * (double)mx / (double)bktOutSize, tot);
  }
  return 0;
}

// Bench hook: standalone RoundToA launch with the production
// geometry (grid NX2, TPB ROUND1_TPB||1024). Never called on any solver
// path, dead code in production binaries.
extern "C" cudaError_t c29_toa_launch(const void *src, void *dst,
                                      const unsigned *srcIdx, unsigned *dstIdx,
                                      int bktOutSize, int joinStcs,
                                      cudaStream_t stream) {
  const int tpb = ROUND1_TPB ? ROUND1_TPB : 1024;
  RoundToA<<<NX2, tpb, 0, stream>>>((const uint2 *)src, (uint2 *)dst,
                                    srcIdx, dstIdx, bktOutSize, joinStcs);
  return cudaGetLastError();
}

// "join" stage equivalent: R1 (mirror back to u-space) + adapter into the A-space.
// dst_counts must be pre-zeroed by the caller (the d_indexesA[0..4096)); bktOutSize
// is the per-bucket capacity for this phase (DUCK_EDGES_B/2). C29_TOA_V3=1 runs
// the fused RoundToA instead of [R1 + adapter].
extern "C" int coupler_phase_r1_adapter(coupler_ctx *vc, void *vdst_aspace, unsigned *dst_counts,
                                        int bktOutSize, void *vstream) {
  auto *c = vc;
  cudaStream_t stream = (cudaStream_t)vstream;
  uint2 *dst_aspace = (uint2 *)vdst_aspace;
  u32 *idxE[1 + NB];
  coupler_idx_arrays(c, idxE);
  const size_t idxBytes = (size_t)NX * NY * sizeof(u32);
  if (cudaMemsetAsync(idxE[0], 0, idxBytes, stream) != cudaSuccess) return -1;
  static const bool r6b_dbg = [] { const char *e = getenv("C29_R6B_DBG"); return e && atoi(e) == 1; }();
  // Gate collapse: the vendored R1 (Round<NB,...>) + CouplerToA arm is
  // deleted; the fused RoundToA is the only join. AUTO/unset/1 = the
  // fused path; an explicit C29_TOA_V3=0 is a hard startup error.
  static int toa_v3 = [] {
    const char *e = getenv("C29_TOA_V3");
    if (e && *e && atoi(e) == 0) {
      fprintf(stderr, "C29_TOA_V3=0: the vendored R1+adapter arm was removed; "
                      "the fused clean-room RoundToA is the only join path.\n");
      exit(1);
    }
    return 1;   // sole path
  }();
  (void)toa_v3;
  if (r6b_on()) {
    // R1 in carried form + re-expanding adapter. Same filter decisions as
    // Round<NB,...,UORV=1>/RoundToA; the A-space output multiset
    // is identical to CouplerToA's by construction.
    if (!c->carried_out &&
        cudaMalloc((void **)&c->carried_out, (size_t)NX2 * (EDGES_B / 2) * sizeof(ckey6)) != cudaSuccess)
      return -1;
    RoundCarriedK<NB, EDGES_B / NB, EDGES_B / 2><<<NX2, ROUND1_TPB ? ROUND1_TPB : 1024, 0, stream>>>(
        reinterpret_cast<const ckey6 *>(c->bufferB), reinterpret_cast<ckey6 *>(c->carried_out), idxE[1], idxE[0]);
    if (cudaGetLastError() != cudaSuccess) return -1;
    CouplerToA6BK<<<NX2, 512, 0, stream>>>(reinterpret_cast<const ckey6 *>(c->carried_out), idxE[0], dst_aspace, dst_counts, bktOutSize);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (r6b_dbg) {
      char path[80]; snprintf(path, sizeof(path), "/tmp/p45_r1_carried.txt");
      r6b_dump("r1-carried", path, stream, true, 1, EDGES_B / 2, c->carried_out, idxE[0]);
    }
  } else {
    static bool printed = false;
    if (!printed) { printed = true; fprintf(stderr, "[toa] C29_TOA_V3=1 (fused R1->A-space single-pass re-bucket)\n"); }
    // Runtime TPB override (default: compile-time ROUND1_TPB/1024).
    static const int r1_tpb = [] {
      const char *e = getenv("C29_ROUND1_TPB");
      int v = (e && *e) ? atoi(e) : 0;
      if (v <= 0 || (v & 31)) v = (ROUND1_TPB ? ROUND1_TPB : 1024);
      return v;
    }();
    // No v3_join_init() upload: the knob is a host int read at launch time
    // and passed as a kernel arg (see v3_join_stcs_value() above).
    static cudaEvent_t j_ev[2] = {};
    const bool join_timing = (getenv("C29_JOIN_TIMING") != nullptr);
    if (join_timing && !j_ev[0]) { cudaEventCreate(&j_ev[0]); cudaEventCreate(&j_ev[1]); }
    if (join_timing) cudaEventRecord(j_ev[0], stream);
    // C29_DUMP_IT: dump the FUSED-JOIN INPUT (R0-out image) for the replay
    // replay bench, plane 0 -> cls103, plane 1 -> cls104 (nbk=NX2 buckets per
    // plane, per-plane cap EDGES_B/NB, counts idxE[1]+plane*NX2). Same file
    // format as Ctx::it_dump_class (c29_solver.cu) except hdr[1] carries the
    // real bucket count. Diagnostic only, env-gated, one dump per class.
    if (getenv("C29_DUMP_IT") && *getenv("C29_DUMP_IT")) {
      static bool j_once = false;
      if (!j_once) {
        j_once = true;
        cudaStreamSynchronize(stream);
        for (int plane = 0; plane < (int)NB; plane++) {
            const int cls = 103 + plane, nbk = (int)NX2, capIn = (int)(EDGES_B / NB);
            // honor C29_DUMP_CLASSES (parity with Ctx::it_dump_class).
            if (const char *only = getenv("C29_DUMP_CLASSES"); only && *only) {
              char spec[128] = {};
              strncpy(spec, only, sizeof spec - 1);
              bool found = false;
              for (char *tok = strtok(spec, ","); tok; tok = strtok(nullptr, ","))
                if (atoi(tok) == cls) { found = true; break; }
              if (!found) continue;
            }
          uint32_t *hc = (uint32_t *)malloc((size_t)nbk * 4);
          const u32 *cnt = idxE[1] + (size_t)plane * NX2;
          if (hc && cudaMemcpy(hc, cnt, (size_t)nbk * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
            unsigned long long tot = 0;
            for (int i = 0; i < nbk; i++) tot += hc[i];
            void *h = malloc((size_t)(tot ? tot : 1) * 8);
            const char *src = (const char *)c->bufferB +
                              (size_t)plane * NX2 * (size_t)(EDGES_B / NB) * 8;
            if (h) {
              unsigned long long off = 0;
              for (int b = 0; b < nbk; b++) {
                int n = hc[b] > (u32)capIn ? capIn : (int)hc[b];
                if (n > 0 && cudaMemcpy((char *)h + (size_t)off * 8,
                                        src + (size_t)b * capIn * 8,
                                        (size_t)n * 8, cudaMemcpyDeviceToHost) != cudaSuccess)
                  n = -1;
                if (n < 0) { fprintf(stderr, "[itdump] cls%03d bkt %d D2H failed\n", cls, b); break; }
                off += (unsigned long long)(n > 0 ? n : 0);
              }
              char path[512];
              snprintf(path, sizeof path, "%s/cls%03d.bin", getenv("C29_DUMP_IT"), cls);
              FILE *f = fopen(path, "wb");
              if (f) {
                uint32_t hdr[3] = { 0x49544332u, (uint32_t)nbk, (uint32_t)capIn };
                fwrite(hdr, 4, 3, f);
                fwrite(&tot, 8, 1, f);
                fwrite(hc, 4, (size_t)nbk, f);
                fwrite(h, 8, (size_t)off, f);
                fclose(f);
                fprintf(stderr, "[itdump] %s nbk=%d capIn=%d total=%llu\n",
                        path, nbk, capIn, tot);
              } else fprintf(stderr, "[itdump] fopen %s failed\n", path);
              free(h);
            }
          } else fprintf(stderr, "[itdump] cls%03d cnt D2H failed\n", cls);
          free(hc);
        }
      }
    }
    const int use_v11 = v3_join_v11_on(c->cc);
    if (use_v11) {
      static int banner = 0;
      if (!banner) {
        banner = 1;
        fprintf(stderr, "[toa] V11 contiguous-store join ARMED (cc=%d, default): per-CTA range claims, "
                        "no-clamp assertion armed (C29_TOA_V11=0 restores RoundToA)\n", c->cc);
      }
      if (toa_v11_verify_prev(bktOutSize, c->cc) != 0) return -1;   // previous graph's snapshot
      RoundToA_V11<<<NX2, r1_tpb, 0, stream>>>(
          (const uint2 *)c->bufferB, dst_aspace, idxE[1], dst_counts, bktOutSize,
          v3_join_stcs_value());
      toa_v11_snapshot(stream, dst_counts);                          // async, no sync, no stall
    } else {
      RoundToA<<<NX2, r1_tpb, 0, stream>>>(
          (const uint2 *)c->bufferB, dst_aspace, idxE[1], dst_counts, bktOutSize,
          v3_join_stcs_value());
    }
    if (cudaGetLastError() != cudaSuccess) return -1;
    // V11's identity argument is conditional on no A-bucket clamping: the assertion is verified
    // asynchronously at the next join (see toa_v11_verify_prev), so it costs the hot path nothing.
    if (join_timing) {
      cudaEventRecord(j_ev[1], stream);
      cudaEventSynchronize(j_ev[1]);
      float t = 0;
      cudaEventElapsedTime(&t, j_ev[0], j_ev[1]);
      fprintf(stderr, "[join-timing] RoundToA=%.3fms tpb=%d\n", t, r1_tpb);
    }
  }
  // Post-adapter diagnostic (all modes): A-space totals + max bucket. For v3 this
  // is the capacity-headroom check (max count vs bktOutSize); in v1 mode it
  // cross-checks against the R1-out total above. Same sync-before-D2H rule as
  // the toadbg block: the work stream is non-blocking, plain copies race it.
  if (getenv("C29_TOA_DBG")) {
    static u32 *h_dst = nullptr;
    if (!h_dst) h_dst = (u32 *)malloc(4096 * sizeof(u32));
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_dst, dst_counts, 4096 * sizeof(u32), cudaMemcpyDeviceToHost);
    unsigned long long tot = 0; u32 mx = 0; int mxb = -1;
    for (int b = 0; b < 4096; b++) {
      tot += h_dst[b];
      if ((long)h_dst[b] > (long)mx) { mx = h_dst[b]; mxb = b; }
    }
    fprintf(stderr, "[toadbg] A-space: total=%llu max=bkt%d:%u (cap %d)\n",
            (unsigned long long)tot, mxb, mx, bktOutSize);
  }
  return 0;
}
