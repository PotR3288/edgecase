// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_seed.h: clean-room Cuckaroo29 seed pair.
//
// This implementation was written from this project's mechanism notes alone: the
// GPL-licensed solver sources it corresponds to were not read (two-person
// clean-room rule, the spec writer read them to transcribe the mechanism, the
// implementer may not). Provenance record and the full clean-room statement:
// THIRD_PARTY_NOTICES.md.
//
// Kernel mapping:
//   p81_Seed2A_v2  pass A: generate edges + column-split staging into Mid
//   p81_Seed2B_v2  pass B: redistribute Mid into the final A-space
// The p81_ seed pair is the only seed implementation; every launch site routes
// through it (static k=1, multipass windows, chunked per-pass).
//
// Driver gate (solver/c29_solver.cu):
//   C29_SEED_PARITY_DUMP=1  emit the S0/S1 seed stage-boundary records via the
//                           canonical p81_Digest recipe. The seed stage owns
//                           S0/S1 and the trim stage keeps S2-S6;
//                           C29_TRIM_PARITY_DUMP continues to enable everything
//                           it did (either gate lights these records).
//                           Arm-independent; the "orig" field is always 1
//                           (clean-room arm). The boundary sync is checked and
//                           stage-labelled.

#ifndef P81_SEED_H
#define P81_SEED_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>    // fprintf for the p135 C29_SEED_LOCAL engagement banner
#include <stdlib.h>   // getenv/atoi for the C29_SEED_2WALK dispatch gate (p86 Step 1)
#include <string.h>   // strcmp for the p135 C29_SEED_LOCAL gate
#include "../c29_shared.h"   // u64/uint2 shared types

#ifdef __cplusplus
extern "C" {
#endif

// Pass A: regenerate all 2^29 edges (SipHash-2-4 64-edge block
// chain, normative) and stage them into the column-split "Mid"
// intermediate: 64 coarse rows x 32 column slices x 264,192 slots, one slice
// counter per (row, col) sub-bucket (row = u & 63, col = blockIdx.x % 32,
// subBkt = row*32 + col). sliceBegin/sliceEnd is the driver's dbkt window
// (default [0,4096); row-aligned under C29_MULTIPASS, dbkt-range under the
// chunked k=4 path, the kernel only ever computes addresses for in-window
// rows, so base-shifted pointers below the allocation start stay legal).
// Launch: seedv2_grid (default 2048) x 128 threads; chunksPerThread
// is derived in-kernel from gridDim.
__global__ void p81_Seed2A_v2(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Pass A twin (C29_SEED_TWIN): fused two-graph variant of
// p81_Seed2A_v2, computes both graphs' pass-A stages in one launch. Blocks
// [0,halfGrid) map to graph A (keys a*i -> midA/idxA) with the IDENTICAL block
// geometry of a solo halfGrid-block launch; blocks [halfGrid, 2*halfGrid) the
// same mapping for graph B (keys b*i -> midB/idxB). The two destinations are
// DISJOINT (each Ctx's own Mid staging + slice counters), so each graph's
// output is byte-identical to a separate solo launch, the fusion only
// changes scheduling (the seed kernel is latency-bound). Driver gate:
// C29_SEED_TWIN=1, k=2 pipelined loop only; launched 2*seedv2_grid x 128.
__global__ void p81_Seed2A_v2_twin(
    const u64 a0i, const u64 a1i, const u64 a2i, const u64 a3i,
    ulonglong4 *midA /* graph A Mid */, int *idxA /* graph A slice counters */,
    const u64 b0i, const u64 b1i, const u64 b2i, const u64 b3i,
    ulonglong4 *midB /* graph B Mid */, int *idxB /* graph B slice counters */,
    const int sliceBegin, const int sliceEnd, const int halfGrid);

// Pass B: read each sub-bucket back and re-bucket its edges into
// the FINAL A-space (4096 buckets x 132,096 cap, counts at
// destinationIndexes[0..4096)), the exact input r2a/r2b expect. One block per
// (source row within this launch, column) slice: myBucket = blockIdx.x/32,
// sliceNo = blockIdx.x%32, srcBkt = (myBucket + startBlock)*32 + sliceNo.
// dstBkt = myBucket*64 + ((edge.x >> 6) & 63) is LOCAL to the passed
// destination base (quarter base on the static path, the pass's R2 slice on
// the chunked path, base-agnostic); the count slot
// destinationIndexes[startBlock*64 + dstBkt] is the GLOBAL A-bucket id.
// Launch: 512 x 128, four times with startBlock in {0,16,32,48} (or one
// 512-block chunked pass with startBlock = 16p).
__global__ void p81_Seed2B_v2(const uint2 *source /* Mid */, ulonglong4 *destination /* A-space base */,
    const int *sourceIndexes /* slice counters */, int *destinationIndexes /* d_indexesA */,
    int startBlock);

#ifdef __cplusplus
}
#endif

// Two-walk variant of Pass A (C29_SEED_2WALK=1, default OFF).
// Eliminates the u64 w[64] register array (pass 1 captures last = w[63]
// with state-only registers; pass 2 recomputes each w[s] and XORs in
// flight), register pressure 168 -> ~40-50, occupancy ~25 % -> ~75 %.
// Staging/flush/drain protocol verbatim p81_Seed2A_v2; output contract
// byte-identical (validated by the C29_SEED_PARITY_DUMP S0 record diff).
extern "C" __global__ void p81_Seed2A_v2_w2(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Store-stripped diagnostic variant (C29_SEED_STRIP=1, default OFF).
// Same ALU and atomic claim traffic, no Mid stores. Not a valid seed, for the
// compute-vs-store split only, never for correctness or performance claims.
extern "C" __global__ void p81_Seed2A_v2_strip(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Batched-flush variant of Pass A (C29_SEED_BATCHF=1, default OFF).
// Stages a whole 64-edge chunk with no barrier inside the s-loop, then flushes
// once per chunk (one thread per row), 2 barriers per chunk instead of 128.
// Same claim, same FLUSHA2 clamp, same 32-byte store shape, same drain; the
// running-count flush rule is the base's own `counter == FLUSHA-1` trigger
// evaluated once per chunk.
extern "C" __global__ void p81_Seed2A_v2_batchf(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Local-memory single-walk variant of Pass A (C29_SEED_LOCAL=1, default
// OFF). Same chain/emit protocol as p81_Seed2A_v2, but w[64] is staged in
// local memory via rolled loops (512 B/thread spill) and __launch_bounds__(128,10).
extern "C" __global__ void p81_Seed2A_v2_local(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Two-pass variant (C29_SEED_TWOPASS=1, default OFF): no w[64] container at
// all, pass 1 keeps only the block's last word (the XOR mask), pass 2 re-walks
// the same chain and emits inline. Trades one chain pass of ALU for zero spill
// and Mid writes at parity. Output contract identical to p81_Seed2A_v2.
extern "C" __global__ void p81_Seed2A_v2_twopass(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Inline raw emit, no container (C29_SEED_RAW=1, default OFF): stages each
// chain step's edge immediately, no w[64], no spill, no mask.
extern "C" __global__ void p81_Seed2A_v2_raw(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Barrier-cost probe (C29_SEED_NOBAR=1, default OFF): the shipped local
// kernel with both per-s-step __syncthreads() removed. GARBAGE graph, timing
// only, the upper bound on any barrier restructuring.
extern "C" __global__ void p81_Seed2A_v2_nobar(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd);

// Streaming-hinted explicit spill (C29_SEED_SPILLCS=1, default OFF):
// w[64] lives in a per-thread global scratch region accessed with __stcs/__ldcs
// so the spill does not evict the Mid store sectors it shares L2 with.
extern "C" __global__ void p81_Seed2A_v2_spillcs(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd, long long *scratch);

// Raw block-major pair (C29_SEED_BM=1, default OFF): Seed2A emits RAW records block-major plus one
// u64 mask per block; Seed2C applies ^ mask[b], keys and scatters 8 B records at per-bucket cursors (no
// staging; that pattern measured DRAM-write parity); Seed2C_pad restores the even-count
// invariant. Output contract identical to p81_Seed2B_v2.
extern "C" __global__ void p81_Seed2A_bm(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    uint2 *mid, u64 *masks);
extern "C" __global__ void p81_Seed2C_bm(const uint2 *mid, const u64 *masks, uint2 *dst, int *dstIdx,
    const int sliceBegin, const int sliceEnd);
extern "C" __global__ void p81_Seed2C_pad(uint2 *dst, int *dstIdx, const int nbkt);

// Masks sidecar: 2^29/64 blocks x 8 B = 67 MB, allocated once.
static inline u64 *p81_seed_bm_masks(void)
{
    static u64 *m = nullptr;
    if (!m && cudaMalloc((void **)&m, (size_t)(((u64)1 << 29) / 64ull) * sizeof(u64)) != cudaSuccess) {
        fprintf(stderr, "masks sidecar alloc failed\n");
        exit(1);
    }
    return m;
}
static inline void p81_Seed2A_bm_launch(const dim3 grid, cudaStream_t stream,
    const u64 k0, const u64 k1, const u64 k2, const u64 k3, uint2 *mid)
{
    p81_Seed2A_bm<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, p81_seed_bm_masks());
}
static inline void p81_Seed2C_bm_launch(cudaStream_t stream, const uint2 *mid, uint2 *dst,
    int *dstIdx, const int b0, const int b1)
{
    p81_Seed2C_bm<<<2048, 256, 0, stream>>>(mid, p81_seed_bm_masks(), dst, dstIdx, b0, b1);
    p81_Seed2C_pad<<<32, 128, 0, stream>>>(dst, dstIdx, 4096);
}

// Launch dispatcher: original kernel by default, two-walk variant when
// C29_SEED_2WALK=1 (static getenv, so the check amortizes to one read).
// Grid geometry is IDENTICAL to the solo p81_Seed2A_v2 launch (the
// variant is a drop-in: same grid x 128, same arguments).
static inline void p81_Seed2A_v2_dispatch(const dim3 grid, cudaStream_t stream,
    const u64 k0, const u64 k1, const u64 k2, const u64 k3,
    ulonglong4 *mid, int *idx, const int sliceBegin, const int sliceEnd)
{
    static int w2 = -1;
    static int strip = -1;
    static int batchf = -1;
    static int localg = -1;
    static int twop = -1;
    static int spillcs = -1;
    static int nobar = -1;
    static int rawg = -1;
    static long long *scratch = nullptr;
    static size_t scratch_sz = 0;
    static int local_explicit = 0;
    static bool carve_set = false;
    if (w2 < 0) {
        const char *e = getenv("C29_SEED_2WALK");
        w2 = (e && atoi(e)) ? 1 : 0;
        const char *s = getenv("C29_SEED_STRIP");
        strip = (s && atoi(s)) ? 1 : 0;
        const char *b = getenv("C29_SEED_BATCHF");
        batchf = (b && atoi(b)) ? 1 : 0;
        const char *tp = getenv("C29_SEED_TWOPASS");
        twop = (tp && atoi(tp)) ? 1 : 0;
        const char *sc = getenv("C29_SEED_SPILLCS");
        spillcs = (sc && atoi(sc)) ? 1 : 0;
        const char *nb = getenv("C29_SEED_NOBAR");
        nobar = (nb && atoi(nb)) ? 1 : 0;
        const char *rw = getenv("C29_SEED_RAW");
        rawg = (rw && atoi(rw)) ? 1 : 0;
        const char *l = getenv("C29_SEED_LOCAL");
        if (l && (strcmp(l, "0") == 0 || strcmp(l, "off") == 0 || strcmp(l, "false") == 0)) {
            localg = 0;            // explicit rollback / A-B control
        } else if (l && *l) {
            localg = 1;            // explicit force-on (any other non-empty value)
            local_explicit = 1;
        } else {
            // Default ON on sm_86 only. Cross-arch A/B showed regressions
            // on the inline seed path at sm_89 and sm_120, so those archs
            // stay OFF.
            int dev = 0, maj = 0, mn = 0;
            localg = (cudaGetDevice(&dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                      maj == 8 && mn == 6) ? 1 : 0;
        }
    }
    if (strip)   // diagnostic wins over everything; see p100 S0
        p81_Seed2A_v2_strip<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else if (rawg) p81_Seed2A_v2_raw<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else if (nobar) p81_Seed2A_v2_nobar<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else if (twop) p81_Seed2A_v2_twopass<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else if (spillcs) {
        const size_t need = (size_t)grid.x * 128u * 64u * sizeof(long long);
        if (scratch_sz < need) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc(&scratch, need) != cudaSuccess) {
                fprintf(stderr, "spillcs: cudaMalloc(%zu) failed\n", need);
                exit(1);
            }
            scratch_sz = need;
            fprintf(stderr, "p81_Seed2A_v2_spillcs active (scratch %.1f MB, streaming spill)\n",
                    (double)need / 1048576.0);
        }
        p81_Seed2A_v2_spillcs<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd, scratch);
    }
    else if (localg) {
        if (!carve_set) {
            fprintf(stderr, "p81_Seed2A_v2_local active (local-memory single-walk seed; %s)\n",
                    local_explicit ? "C29_SEED_LOCAL set" : "sm_86 default");
            cudaFuncSetAttribute((const void *)p81_Seed2A_v2_local,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carve_set = true;
        }
        p81_Seed2A_v2_local<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    }
    else if (batchf)
        p81_Seed2A_v2_batchf<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else if (w2)
        p81_Seed2A_v2_w2<<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
    else
        p81_Seed2A_v2  <<<grid, 128, 0, stream>>>(k0, k1, k2, k3, mid, idx, sliceBegin, sliceEnd);
}

// Seed stage-boundary parity record (C29_SEED_PARITY_DUMP=1; also
// enabled by C29_TRIM_PARITY_DUMP). Same record
// shape and canonical p81_Digest recipe as p81_parity_dump (p81_trim.h):
//   {"type":"p81parity","nonce":N,"stage":TAG,"cap":C,"nbkts":n,
//    "orig":F,"cnt":[...],"sum":[...],"xor":[...]}
// The cap doubles as the data stride (the S0 erratum: never
// decouple them). "orig" is always 1. Internally gated: no-op when
// neither parity gate is set. The boundary cudaStreamSynchronize return is
// CHECKED and the stage label logged. Main-thread only
// (launch_trim); the static scratch is not shared with the RecoveryWorker.
void p81_seed_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *data0, const unsigned *counts0, int nbkts0,
    const void *data1, const unsigned *counts1, int nbkts1);

#endif // P81_SEED_H
