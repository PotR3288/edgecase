// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_seed.cu: clean-room re-derivation of
// the GGM seed pair (FluffySeed2A_v2 / FluffySeed2B_v2), written from
// this project's own mechanism notes only. The GPL sources
// (solver/c29_kernels.cu, solver/ggm_reference_kernel.cu, GGM upstream) were
// not read for this implementation; constants are transcribed from the notes,
// which pin them exactly. See p81_seed.h for the
// kernel mapping and driver gates.
//
// Mechanism pins:
//   -    Edge derivation (normative): 64-edge sipblock chain, SipHash state
//        initialized from the four key lanes at the start of each 64-edge
//        block, then carried sequentially over the 64 indices; per index b:
//        v3 ^= b; 2 SIPROUNDs; v0 ^= b; v2 ^= 0xFF; 4 SIPROUNDs; out =
//        (v0^v1)^(v2^v3). lookup = sipblock[s] ^ sipblock[63] (s < 63), the
//        XOR-with-last chain. u = lookup & EDGEMASK, v = (lookup >> 32) &
//        EDGEMASK; stored as one uint2/8-byte word (x = u, y = v). This
//        matches the clean-room Tari oracle chain (solver/c29_siphash.cuh,
//        verified against reference_edge.py), the block chain is normative.
//   -    Pass A keys the staging row by u & 63; the FINAL A-space bucket id is
//        dbkt = (u & 63) * 64 + ((u >> 6) & 63), a bit-swapped low-12 keying,
//        not u & 0xFFF. Load-bearing downstream; do not "simplify".
//   -    Emit structure: shared tmp[64][16] + u32 counters[64]; slot claim
//        clamps at FLUSHA2-1 = 15 while the shared COUNTER keeps counting;
//        flush triggered by the unique claim == 7; global claim
//        cnt = min(atomicAdd(gctr, nflush), gCap - nflush), the global counter
//        also keeps counting past the cap (S0 cnt exactness);
//        32-byte ulonglong4 stores in TMPPERLL4 = 4-edge steps (erratum:
//        sizeof(ulonglong4)=32B, the notes' "2" miscomputed the ratio);
//        compaction +
//        counter reset by the unique flusher (race-free between the barriers).
//   -    Padded drain (NORMATIVE): the residual is padded to a multiple
//        of TMPPERLL4=4 with zero edges (0,0); the pad slots are WRITTEN and COUNTED
//        (per-chunk atomicAdd of 2). Every destination count comes out even,
//        the W4 invariant. Do not "fix" the pad-counting away.
//   -    Base-agnostic addressing: every global address is computed from
//        the passed pointers + GLOBAL ids (no hidden allocation-relative
//        arithmetic), the chunked path passes base-shifted Mid pointers below
//        the allocation start; out-of-window rows never dereference.
//   -    Linux u64 discipline (u64 = unsigned long long via c29_shared.h).
//
// Implementation-forced deviations the mechanism notes do not spell out
// (both are barrier-schedule details, no output effect):
//   1. Pass B adds ONE __syncthreads() between the main loop and the final
//        drain: the transcribed per-iteration barrier order (sync, stage, sync,
//        flush) leaves the last iteration's flush un-separated from the drain
//        (threads 0..63 read counters[] that the last flusher may still be
//        resetting). Pass A needs no extra barrier, its second per-s-step
//        barrier already separates the last flush from the drain.
//   2. The shared staging arrays are declared __align__(32): the emit's
//        ulonglong4 32-byte reads from tmp[][] require 32-byte alignment a
//        plain uint2 shared array does not guarantee (16 would leave the
//        cast UB on 32B vector loads).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "p81_seed.h"
#include "p81_trim.h"   // p81_Digest (canonical parity recipe)

// ---- constants (transcribed from the mechanism notes; exact) ---------------
#define P81S_NEDGES      (1ull << 29)   // 536,870,912
#define P81S_EDGEMASK    0x1FFFFFFFull   // 2^29 - 1
#define P81S_COLS        32              // SEEDV2_COLS
#define P81S_SLICE_CAP   264192          // SEEDV2_SLICE_CAP = DUCK_A_EDGES_64/32
#define P81S_A_EDGES     132096          // DUCK_A_EDGES (A-space per-bucket cap)
#define P81S_TPB         128             // threads per block, both passes
#define P81S_FLUSHA2     16              // staging depth per row (load-bearing)
#define P81S_FLUSHA      8               // flush trigger slot
#define P81S_TMPPERLL4   4               // edges per 32-byte ulonglong4 store
                                        // ERRATUM: sizeof(ulonglong4)=32B, uint2=8B
                                        // -> 32/8 = 4 edges per store, not 2, the
                                        // notes' stated value miscomputed the sizeof
                                        // ratio; /2 doubled the byte stride and put
                                        // every flush/drain write past Mid
#define P81S_MAX_BKTS_DUMP 8192          // widest count array the dump supports

// ---- SipHash-2-4 block chain (normative) --------------------------------

__device__ __forceinline__ u64 p81s_rotl64(const u64 x, const unsigned b)
{
    return (x << b) | (x >> (64 - b));
}

// One SIPROUND (the Grin/Tari rotation order, rot_e = 21):
__device__ __forceinline__ void p81s_sipround(u64 &v0, u64 &v1, u64 &v2, u64 &v3)
{
    v0 += v1;
    v2 += v3;
    v1 = p81s_rotl64(v1, 13);
    v3 = p81s_rotl64(v3, 16);
    v1 ^= v0;
    v3 ^= v2;
    v0 = p81s_rotl64(v0, 32);
    v2 += v1;
    v0 += v3;
    v1 = p81s_rotl64(v1, 17);
    v3 = p81s_rotl64(v3, 21);
    v1 ^= v2;
    v3 ^= v0;
    v2 = p81s_rotl64(v2, 32);
}

// One chain step over index b (state CARRIES between steps within the block;
// initialized from the keys once per 64-edge block):
// v3 ^= b; 2 rounds; v0 ^= b; v2 ^= 0xFF; 4 rounds; out = (v0^v1)^(v2^v3).
__device__ __forceinline__ u64 p81s_sipstep(u64 &v0, u64 &v1, u64 &v2, u64 &v3, const u64 b)
{
    v3 ^= b;
    p81s_sipround(v0, v1, v2, v3);
    p81s_sipround(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xFFull;
    p81s_sipround(v0, v1, v2, v3);
    p81s_sipround(v0, v1, v2, v3);
    p81s_sipround(v0, v1, v2, v3);
    p81s_sipround(v0, v1, v2, v3);
    return (v0 ^ v1) ^ (v2 ^ v3);
}

// =========================================================================
// Pass A
// =========================================================================

extern "C" __global__ void p81_Seed2A_v2(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = blockIdx.x % 32;   // column slice within the coarse row
    // Work partition: chunksPerThread derived in-kernel from gridDim
    // (grid-depth tunability); legal grids divide NEDGES exactly.
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        // 64-edge sipblock: state re-initialized from the keys at the
        // start of each block, carried chain over the 64 indices, then the
        // XOR-with-last lookup (kept in registers, the s-loop is unrolled).
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int j = 0; j < 64; j++)
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        const u64 last = w[63];
#pragma unroll
        for (int j = 0; j < 63; j++)
            w[j] ^= last;

#pragma unroll
        for (int s = 0; s < 64; s++) {
            const u64 lookup = w[s];
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            // FINAL A-space destination bucket, bit-swapped low-12 keying
            // (load-bearing); window filter below (default [0,4096), row-aligned
            // multipass windows, per-pass chunked windows).
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;   // out-of-window threads: no claim, no flush
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                // Slot claim: clamps at 15 (last-writer-wins
                // at slot 15 = the accepted staging-collision loss class);
                // the shared COUNTER keeps counting unclamped.
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                // Flush trigger: this thread's claim landed at slot 7, the unique
                // flusher for this row this epoch (atomicAdd results unique).
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;   // u64 slots
                // Global claim: the COUNTER keeps counting past the cap; the
                // WRITE POSITION clamps (late arrivals overwrite the slice
                // tail, the accepted cap-clamp loss class).
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)   // 32-byte stores
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)                 // residual compaction
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain: threads 0..63 own rows; pad the residual
    // to a multiple of TMPPERLL4=4 with zero edges (0,0), pads are written
    // and COUNTED (atomicAdd of 2 per chunk), so every slice count comes out
    // EVEN (the W4 invariant). Zero pads are skipped downstream by the
    // null-edge check. Clamp anchors the last chunk inside the slice.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {      // pad to a whole 32-byte store
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Local-memory single-walk variant (C29_SEED_LOCAL=1, default off)
// =========================================================================
// Target signature: one chain walk per 64-edge sipblock,
// w[64] held in LOCAL memory (not registers, not shared): exactly 512 B/thread
// written once and read once per chunk, 39-48 regs, 10 blocks/SM, instructions
// The chain loop and the emit loop are both kept rolled
// (#pragma unroll 1) so w[j]/w[s] use runtime indexing -> ptxas must place
// w[64] in local memory and cannot hoist all 64 words back into registers.
// Output contract identical to p81_Seed2A_v2: same edge derivation, same
// bit-swapped low-12 dbkt, same staging/flush/drain protocol and s=63 no-XOR
// quirk (only s < 63 gets ^ last).

extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_v2_local(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = blockIdx.x % 32;   // column slice within the coarse row
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        // 64-edge sipblock: one rolled chain walk writing each raw w[j] to
        // local memory (512 B/thread/chunk), then one rolled emit pass
        // reading it back and applying the late last-XOR in flight.
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
        for (int j = 0; j < 64; j++) {
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        }
        const u64 last = w[63];
#pragma unroll 1
        for (int s = 0; s < 64; s++) {
            u64 lookup = w[s];
            if (s < 63) lookup ^= last;   // s=63 takes the raw w[63]
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain, verbatim p81_Seed2A_v2.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Raw block-major seed + container-free consumer (C29_SEED_BM=1, default off)
// =========================================================================
// The raw inline emitter runs at DRAM-write parity with no spill; a bucket-major
// 8 B scatter runs at DRAM parity with *no staging at all* (L2 merges; density is
// lost only to the writer's own L2 pressure). Together those make the mask
// deferral expressible: Seed2A emits RAW
// records block-major and one mask per block, and this consumer applies `^ mask[b]`, keys and scatters.
// Contract identical to the shipped pair: null (0,0) dropped, the A-space window applied here (a raw
// emitter cannot evaluate a masked-key predicate), s=63 no-XOR quirk preserved, counts padded to a
// multiple of 4 so the downstream "A-space counts come out EVEN" invariant holds as in Seed2B.
extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_bm(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    uint2 *mid /* block-major, block*64 + j */, u64 *masks)
{
    const u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 nthr = (u64)gridDim.x * (u64)blockDim.x;
    const u64 nblocks = P81S_NEDGES / 64ull;
    // STRIDED block ownership. A contiguous chunk per thread puts a warp's lanes 16 KB apart, so
    // every 32 B store still opened its own sector pair (sector amplification);
    // striding by nthreads makes the warp's lanes cover one contiguous 16 KB run.
    for (u64 block = gid; block < nblocks; block += nthr) {
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
        const u64 bn = block * 64ull;
        uint2 *out = mid + block * 64;
        u64 last = 0;
        // 32 B stores. An 8 B store per edge leaves 24 of every 32 B sector unused because a warp's
        // lanes own blocks 512 B apart.
        ulonglong4 *o4 = (ulonglong4 *)out;
        u64 w4[4];
#pragma unroll 1
        for (int j = 0; j < 64; j += 4) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                w4[k] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)(j + k));
                last = w4[k];
            }
            o4[j >> 2] = make_ulonglong4(w4[0], w4[1], w4[2], w4[3]);
        }
        masks[block] = last;                      /* the consensus mask, 8 B per 64 edges */
    }
}

extern "C" __global__ void __launch_bounds__(256, 8)
p81_Seed2C_bm(const uint2 *mid, const u64 *masks, uint2 *dst, int *dstIdx,
    const int sliceBegin, const int sliceEnd)
{
    const u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    const u64 nthr = (u64)gridDim.x * (u64)blockDim.x;
    const u64 nblocks = P81S_NEDGES / 64ull;
    // 32 B loads AND strided block ownership, so a warp's 32 lanes cover one contiguous 16 KB run.
    const ulonglong4 *m4 = (const ulonglong4 *)mid;
    for (u64 block = gid; block < nblocks; block += nthr) {
        const u64 base = block * 16ull;                 /* 16 quads of 4 records per block */
        const u64 mask = masks[block];
#pragma unroll 1
        for (u64 q = 0; q < 16; q++) {
        const ulonglong4 raw4 = m4[base + q];
        const u64 rw[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const u64 j = q * 4ull + (u64)k;
            u64 lookup = rw[k];
            if (j < 63) lookup ^= mask;           /* consensus quirk: s=63 takes the raw word */
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK), (u32)((lookup >> 32) & P81S_EDGEMASK));
            if (edge.x == 0u && edge.y == 0u) continue;           /* null edge, dropped like Seed2B */
            const int row = (int)(edge.x & 63u);
            const int dbkt = row * 64 + (int)((edge.x >> 6) & 63u);
            if (dbkt < sliceBegin || dbkt >= sliceEnd) continue;
            const int slot = atomicAdd(dstIdx + dbkt, 1);
            // Overflow policy must match p81_Seed2B_v2: its cursor clamps to (cap - nflush) and every late
            // arrival then overwrites the tail (last-writer-wins).
            const int at = slot < P81S_A_EDGES ? slot : (P81S_A_EDGES - 1);
            dst[(u64)dbkt * (u64)P81S_A_EDGES + (u64)at] = edge;
        }
        }
    }
}

// Pad every bucket to a multiple of 4 with (0,0) so the A-space counts stay EVEN (Seed2B's drain does
// the same thing); the padded slots are counted, exactly as downstream expects.
extern "C" __global__ void p81_Seed2C_pad(uint2 *dst, int *dstIdx, const int nbkt)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nbkt) return;
    int n = dstIdx[b];
    if (n > P81S_A_EDGES) n = P81S_A_EDGES;
    while ((n & 3) != 0 && n < P81S_A_EDGES) {
        dst[(u64)b * (u64)P81S_A_EDGES + (u64)n] = make_uint2(0u, 0u);
        n++;
    }
    dstIdx[b] = n;
}

// =========================================================================
// Inline raw emit, no container (C29_SEED_RAW=1, default off)
// =========================================================================
// The competitor's seed performs no `s ^ w[63]` anywhere (the
// staging value is a 4-input XOR of chain state and the flush is a pure copy),
// computes exactly one 64-step block per thread with no carry-in from a
// previous block, and therefore never holds a block. This arm is the minimal
// test of that shape in this project's pipeline: one rolled chain walk, each step's edge
// staged immediately, no w[64], no spill, no mask. If the graph still verifies,
// the mask is not required at emit time in this pipeline either and the
// container disappears. If it does not, the mask must be applied in-arena at
// block end (which is where the competitor's 48 KB arena differs from this one).
// Same staging/flush/drain protocol; the edge VALUE differs by construction.
extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_v2_raw(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;
    __syncthreads();

    const int col = blockIdx.x % 32;
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
        for (int s = 0; s < 64; s++) {
            const u64 lookup = p81s_sipstep(v0, v1, v2, v3, bn + (u64)s);
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Barrier-cost probe (C29_SEED_NOBAR=1, default off, garbage graph)
// =========================================================================
// Timing only. The shipped local kernel issues two CTA-wide __syncthreads()
// per s-step (128 per 64-edge round, 8,192 block rendezvous per CTA); the
// competitor's flush does 13 per 6,144 edges. This probe is byte-identical to
// p81_Seed2A_v2_local with both barriers removed, which races the shared
// staging (output is garbage, never a parity arm) and therefore measures the
// upper bound of what any barrier restructuring could ever return. Measure it
// under ncu with --launch-count 1 on the kernel duration, never as a graph.
extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_v2_nobar(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;
    __syncthreads();   // initial zero, kept: it is not part of the per-step pair

    const int col = blockIdx.x % 32;
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
        for (int j = 0; j < 64; j++)
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        const u64 last = w[63];
#pragma unroll 1
        for (int s = 0; s < 64; s++) {
            u64 lookup = w[s];
            if (s < 63) lookup ^= last;
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            // NO BARRIER 1
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            // NO BARRIER 2
        }
    }

    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Two-pass variant (C29_SEED_TWOPASS=1, default off)
// =========================================================================
// The local-memory staging above exists only because the late last-XOR
// needs w[63] before the first emit: 512 B/thread is forced into local memory,
// whose DRAM reads then evict half-filled store sectors and double the Mid
// write. This variant keeps no array at all: pass 1 walks the chain and keeps
// only the final word (the mask), pass 2
// walks the same chain again from the keys and emits each edge inline. Cost is
// one extra chain pass (ALU only, no traffic); the payoff is zero spill,
// DRAM-write parity and ~40 registers (10 blocks/SM at 128 threads).
// Output contract identical to p81_Seed2A_v2 (staging, flush, drain,
// s=63 no-XOR quirk).
extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_v2_twopass(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = blockIdx.x % 32;   // column slice within the coarse row
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        // Pass 1: the final word of this 64-edge block is the XOR mask.
        u64 last;
        {
            u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
            for (int j = 0; j < 64; j++)
                last = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        }
        // Pass 2: recompute the same chain and emit each edge as it lands.
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
        for (int s = 0; s < 64; s++) {
            u64 lookup = p81s_sipstep(v0, v1, v2, v3, bn + (u64)s);
            if (s < 63) lookup ^= last;   // s=63 takes the raw w[63]
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain, verbatim p81_Seed2A_v2.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Streaming-hinted explicit spill (C29_SEED_SPILLCS=1, default off)
// =========================================================================
// The local container is the one that gives 80 % occupancy on sm_86
// (the register form runs at ~25 % occupancy, smem capped at ~10 % by 512 B/thread, two-pass
// is faster), and it doubles the Mid writes: the compiler-managed spill is an
// ordinary L2 allocation, so its write-back traffic evicts the
// half-merged Mid store sectors (identical L1 sectors, far more
// DRAM sectors). This variant makes the spill explicit in a per-thread
// scratch region and moves it with streaming (evict-first) hints, so the Mid
// stores keep their L2 residency and merge back to parity. Same chain, same
// emit, same staging/flush/drain contract; instructions ~unchanged.
extern "C" __global__ void __launch_bounds__(128, 10)
p81_Seed2A_v2_spillcs(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd, long long *scratch)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = blockIdx.x % 32;   // column slice within the coarse row
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;
    long long *w = scratch + ((u64)blockIdx.x * (u64)blockDim.x + (u64)tid) * 64u;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll 1
        for (int j = 0; j < 64; j++)
            __stcs(w + j, (long long)p81s_sipstep(v0, v1, v2, v3, bn + (u64)j));
        const u64 last = (u64)__ldcs(w + 63);
#pragma unroll 1
        for (int s = 0; s < 64; s++) {
            u64 lookup = (u64)__ldcs(w + s);
            if (s < 63) lookup ^= last;   // s=63 takes the raw w[63]
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain, verbatim p81_Seed2A_v2.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Store-stripped variant (C29_SEED_STRIP=1, default off)
// =========================================================================
// Diagnostic only: identical ALU, identical shared staging, identical atomic
// claim traffic, the 32-byte global stores into Mid are elided. The value is
// consumed by a comparison the compiler cannot fold (real edge data is two
// 16-bit fields, so 0xDEADBEEFDEADBEEF is unreachable), which keeps the whole
// chain live and defeats dead-code elimination without adding traffic.
// Output is deliberately not a valid seed: never use this arm for correctness,
// only for the compute-vs-store split under ncu.
__device__ __forceinline__ void p81s_strip_store(ulonglong4 *dst, ulonglong4 v)
{
    if (v.x == 0xDEADBEEFDEADBEEFull) *dst = v;
}

extern "C" __global__ void p81_Seed2A_v2_strip(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];
    __shared__ u32 counters[64];

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;
    __syncthreads();

    const int col = blockIdx.x % 32;
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int j = 0; j < 64; j++)
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        const u64 last = w[63];
#pragma unroll
        for (int j = 0; j < 63; j++)
            w[j] ^= last;

#pragma unroll
        for (int s = 0; s < 64; s++) {
            const u64 lookup = w[s];
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)     // ELIDED store
                    p81s_strip_store(&buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4],
                                     *(ulonglong4 *)&tmp[row][j]);
                for (int t = 0; t < newCount; t++)
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {               // ELIDED store
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            p81s_strip_store(&buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4],
                             *(ulonglong4 *)&tmp[row][j]);
        }
    }
}

// =========================================================================
// Pass A two-walk variant (C29_SEED_2WALK=1, default OFF)
// =========================================================================
// p81_Seed2A_v2 is LATENCY-bound at ~25 %
// occupancy, 168 registers (the u64 w[64] chain array lives in
// registers; ptxas: 0 spill bytes), which fits only 3 CTAs/SM. This variant
// eliminates w[64] entirely: pass 1 walks the 64-edge chain with
// state-only registers to capture last = w[63]; pass 2 walks the chain
// again and recomputes each w[s] on the fly, applying the XOR
// immediately. Cost: 2x sipstep ALU (there is ALU
// headroom). Benefit: register footprint drops to
// ~40-50 -> occupancy ~75%+. Staging/flush/drain protocol is VERBATIM
// p81_Seed2A_v2 including the s=63 no-XOR quirk (only
// w[j<63] ^= last), output contract byte-identical.

extern "C" __global__ void __launch_bounds__(128, 8)
p81_Seed2A_v2_w2(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = blockIdx.x % 32;   // column slice within the coarse row
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        // Pass 1: walk the chain with state-only registers, capture
        // last = w[63] (the XOR-with-last anchor).
        u64 last;
        {
            u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
            u64 s = 0;
#pragma unroll
            for (int j = 0; j < 64; j++)
                s = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
            last = s;
        }

        // Pass 2: recompute w[s] on the fly; XOR with last immediately
        // (s < 63 only, s == 63 emits the raw w[63]).
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int s = 0; s < 64; s++) {
            const u64 w_s = p81s_sipstep(v0, v1, v2, v3, bn + (u64)s);
            const u64 lookup = (s == 63) ? w_s : (w_s ^ last);
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;   // out-of-window threads: no claim, no flush
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;   // u64 slots
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)   // 32-byte stores
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)                 // residual compaction
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain: verbatim p81_Seed2A_v2.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {      // pad to a whole 32-byte store
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Pass A batched-flush variant (C29_SEED_BATCHF=1, default OFF)
// =========================================================================
// Profile: p81_Seed2A_v2 is 36 % of the shipping sm_86 graph,
// at 168 regs, 3 CTAs/SM, ~25 % occupancy, low DRAM utilization.
// Parallelism-starved, not store-bound. Its stores are under half its time and
// the rest is compute + shared staging + claims + barriers. The two-walk
// variant attacked the register half of that and lost ground; the
// barrier half was never tested, and it is the only one left.
//
// The protocol (base form) runs, for each of the 64 edges in a
// chunk: {claim -> BARRIER -> flush -> BARRIER} = 128 barriers per chunk, and
// each thread owns cpt = 2^29/(gridDim*blockDim) chunks. Warp count
// cannot shorten a barrier-serialized critical path, which is why 3x occupancy
// bought nothing.
//
// This variant stages the WHOLE chunk (64 claims, no barrier inside the loop),
// then flushes once per chunk with one thread per row: 2 barriers per chunk
// instead of 128. Everything else, the claim, the clamp at FLUSHA2-1, the
// 32-byte store shape, the residual compaction, the final drain, is verbatim,
// and the flush CONDITION is the same running-count rule the base implements
// through its `counter == FLUSHA-1` trigger (nflush = running_count rounded
// down to a multiple of 8). The edge distribution makes this safe: row = u & 63
// over 64 random edges puts ~1 edge per row per chunk, so a row's running count
// at the check is 7 + Poisson(1) at worst, and reaching the FLUSHA2=16 clamp
// needs >= 9 edges of one row in a single chunk (P ~ 1e-6 per row-chunk).
//
// Expected parity: S0 counts should be unchanged (same flush volume, no new
// clamp class) while S0 sum/xor differ, the batched claim order does not
// interleaves with mid-chunk flush resets, so edges land in different slots.
// That is inside the baseline's own run-to-run envelope (S0 counts exactly
// reproducible, S0 digests differ in a share of buckets).
// Gate: C29_SEED_BATCHF=1.
#define P118_BATCH 16   // s-steps staged per batch (p118). 64/P118_BATCH batches per chunk.
#define P118_TILE  64   // staging slots per row. Capacity must clear P118_BATCH*2 (mean edges
                        // per row per batch at 2/row/step) + the <=7 flush residual. 64 clears
                        // a mean of 32 by >4 sd, so the FLUSHA2 clamp class cannot fire.

extern "C" __global__ void p81_Seed2A_v2_batchf(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    ulonglong4 *buffer /* Mid */, int *indexes /* slice counters */,
    const int sliceBegin, const int sliceEnd)
{
    __shared__ __align__(32) uint2 tmp[64][P118_TILE];   // 32 KB at P118_TILE=64
    __shared__ u32 counters[64];                          // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;
    __syncthreads();

    const int col = blockIdx.x % 32;
    const u64 cpt = P81S_NEDGES / ((u64)gridDim.x * (u64)blockDim.x);
    const u64 chunkBase = (u64)(blockIdx.x * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int j = 0; j < 64; j++)
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        const u64 last = w[63];
#pragma unroll
        for (int j = 0; j < 63; j++)
            w[j] ^= last;

        // ---- stage P118_BATCH s-steps per batch: claim + store, no barrier inside ----
        // Both loops are fully unrolled so every w[] index stays a compile-time
        // constant (a runtime index into w would spill the register array to local
        // memory and change the register footprint this experiment holds fixed).
#pragma unroll
        for (int b0 = 0; b0 < 64; b0 += P118_BATCH) {
#pragma unroll
            for (int s = 0; s < P118_BATCH; s++) {
                const u64 lookup = w[b0 + s];
                const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                              (u32)((lookup >> 32) & P81S_EDGEMASK));
                const u32 u = edge.x;
                const int row = (int)(u & 63u);
                const int dbkt = row * 64 + (int)((u >> 6) & 63u);
                if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                    // Slot claim: clamps at the tile capacity
                    // (accepted staging-collision loss class); the shared COUNTER
                    // keeps counting unclamped.
                    const int slot = (int)min(atomicAdd(&counters[row], 1u), (u32)(P118_TILE - 1));
                    tmp[row][slot] = edge;
                }
            }
            __syncthreads();   // barrier 1 of 2 per BATCH (was 2 per s-step: 128 per chunk)

            // ---- flush: one thread per row, the base's flush rule ----
            if (tid < 64) {
                const int row = tid;
                const int localIdx = (int)min((u32)P118_TILE, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                if (nflush > 0) {
                    const int subBkt = row * P81S_COLS + col;
                    const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;   // u64 slots
                    const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                        P81S_SLICE_CAP - nflush);
                    for (int j = 0; j < nflush; j += P81S_TMPPERLL4)   // 32-byte stores
                        buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                    for (int t = 0; t < newCount; t++)                 // residual compaction
                        tmp[row][t] = tmp[row][t + nflush];
                    counters[row] = (u32)newCount;
                }
            }
            __syncthreads();   // barrier 2 of 2 per BATCH: counters/residual visible to the next batch
        }
    }

    // Final drain: verbatim p81_Seed2A_v2.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {      // pad to a whole 32-byte store
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Pass A twin (C29_SEED_TWIN)
// =========================================================================
// p81_Seed2A_v2_twin computes TWO graphs' pass-A stages in ONE launch on one
// stream: launched with 2*halfGrid blocks x 128 threads, blocks [0,halfGrid)
// replicate the solo p81_Seed2A_v2 launch's block mapping for graph A
// (keysA -> midA/idxA) and blocks [halfGrid, 2*halfGrid) the IDENTICAL mapping
// for graph B (keysB -> midB/idxB). The body is p81_Seed2A_v2 verbatim with
// only the key/pointer set selected by blockIdx.x >= halfGrid and the block
// id remapped (bx = blockIdx.x - halfGrid for graph B; the work partition cpt
// keys on halfGrid so each half reproduces the solo launch's chunk geometry
// exactly, same per-block work, same window, same barriers). The two graphs
// write DISJOINT destinations (each Ctx's own Mid staging + own slice-counter
// array), so both outputs are byte-identical to two separate launches; the
// fusion changes only WHERE the seed work is scheduled (the seed kernel is
// latency-bound, a second co-resident graph's siphash chains fill the idle
// SM slots at ~no extra wall). Driver gate: C29_SEED_TWIN=1, k=2 pipelined
// loop only.

extern "C" __global__ void p81_Seed2A_v2_twin(
    const u64 a0i, const u64 a1i, const u64 a2i, const u64 a3i,
    ulonglong4 *midA, int *idxA,
    const u64 b0i, const u64 b1i, const u64 b2i, const u64 b3i,
    ulonglong4 *midB, int *idxB,
    const int sliceBegin, const int sliceEnd, const int halfGrid)
{
    // Graph selector: the upper half of the grid is graph B (same block
    // mapping as the solo launch over halfGrid blocks).
    const bool gB = blockIdx.x >= (unsigned)halfGrid;
    const int bx = gB ? (int)(blockIdx.x - (unsigned)halfGrid) : (int)blockIdx.x;
    const u64 v0i = gB ? b0i : a0i;
    const u64 v1i = gB ? b1i : a1i;
    const u64 v2i = gB ? b2i : a2i;
    const u64 v3i = gB ? b3i : a3i;
    ulonglong4 *buffer = gB ? midB : midA;
    int *indexes = gB ? idxB : idxA;

    // ---- p81_Seed2A_v2 body verbatim (blockIdx.x -> bx, gridDim.x -> halfGrid)
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per row

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int col = bx % 32;   // column slice within the coarse row
    // Work partition: chunksPerThread derived in-kernel from the SOLO
    // grid (grid-depth tunability); legal grids divide NEDGES exactly.
    const u64 cpt = P81S_NEDGES / ((u64)halfGrid * (u64)blockDim.x);
    const u64 chunkBase = (u64)(bx * blockDim.x + tid) * cpt;

    for (u64 bn = chunkBase; bn < chunkBase + cpt; bn += 64) {
        // 64-edge sipblock: state re-initialized from the keys at the
        // start of each block, carried chain over the 64 indices, then the
        // XOR-with-last lookup (kept in registers, the s-loop is unrolled).
        u64 w[64];
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int j = 0; j < 64; j++)
            w[j] = p81s_sipstep(v0, v1, v2, v3, bn + (u64)j);
        const u64 last = w[63];
#pragma unroll
        for (int j = 0; j < 63; j++)
            w[j] ^= last;

#pragma unroll
        for (int s = 0; s < 64; s++) {
            const u64 lookup = w[s];
            const uint2 edge = make_uint2((u32)(lookup & P81S_EDGEMASK),
                                          (u32)((lookup >> 32) & P81S_EDGEMASK));
            const u32 u = edge.x;
            const int row = (int)(u & 63u);
            // FINAL A-space destination bucket, bit-swapped low-12 keying
            // (load-bearing); window filter below.
            const int dbkt = row * 64 + (int)((u >> 6) & 63u);
            int counter = 0;   // out-of-window threads: no claim, no flush
            if (dbkt >= sliceBegin && dbkt < sliceEnd) {
                // Slot claim: clamps at 15 (last-writer-wins
                // at slot 15 = the accepted staging-collision loss class);
                // the shared COUNTER keeps counting unclamped.
                counter = (int)min(atomicAdd(&counters[row], 1u), (u32)(P81S_FLUSHA2 - 1));
                tmp[row][counter] = edge;
            }
            __syncthreads();   // barrier 1 of 2 per s-step, outside conditionals
            if (counter == P81S_FLUSHA - 1) {
                // Flush trigger: this thread's claim landed at slot 7, the unique
                // flusher for this row this epoch (atomicAdd results unique).
                const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[row]);
                const int newCount = localIdx % P81S_FLUSHA;
                const int nflush = localIdx - newCount;   // multiple of 8
                const int subBkt = row * P81S_COLS + col;
                const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;   // u64 slots
                // Global claim: the COUNTER keeps counting past the cap; the
                // WRITE POSITION clamps (late arrivals overwrite the slice
                // tail, the accepted cap-clamp loss class).
                const int cnt = min(atomicAdd(indexes + subBkt, nflush),
                                    P81S_SLICE_CAP - nflush);
                for (int j = 0; j < nflush; j += P81S_TMPPERLL4)   // 32-byte stores
                    buffer[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
                for (int t = 0; t < newCount; t++)                 // residual compaction
                    tmp[row][t] = tmp[row][t + nflush];
                counters[row] = (u32)newCount;
            }
            __syncthreads();   // barrier 2 of 2 per s-step
        }
    }

    // Final drain: threads 0..63 own rows; pad the residual
    // to a multiple of TMPPERLL4=4 with zero edges (0,0), pads are written
    // and COUNTED (atomicAdd of 2 per chunk), so every slice count comes out
    // EVEN (the W4 invariant). Zero pads are skipped downstream by the
    // null-edge check. Clamp anchors the last chunk inside the slice.
    if (tid < 64) {
        const int row = tid;
        const int subBkt = row * P81S_COLS + col;
        const u64 gBase = (u64)subBkt * (u64)P81S_SLICE_CAP;
        int nc = (int)counters[row];
        while (nc % P81S_TMPPERLL4) {      // pad to a whole 32-byte store
            tmp[row][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(indexes + subBkt, P81S_TMPPERLL4),
                                P81S_SLICE_CAP - P81S_TMPPERLL4);
            buffer[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[row][j];
        }
    }
}

// =========================================================================
// Pass B
// =========================================================================

extern "C" __global__ void p81_Seed2B_v2(const uint2 *source /* Mid */, ulonglong4 *destination /* A-space base */,
    const int *sourceIndexes /* slice counters */, int *destinationIndexes /* d_indexesA */,
    int startBlock)
{
    __shared__ __align__(32) uint2 tmp[64][P81S_FLUSHA2];  // 8 KB
    __shared__ u32 counters[64];                            // one running count per destination bucket

    const int tid = threadIdx.x;
    if (tid < 64) counters[tid] = 0;   // threads 0..63 zero counters[lid]
    __syncthreads();

    const int group = blockIdx.x;
    const int myBucket = group / 32;            // source coarse row WITHIN this launch
    const int sliceNo = group % 32;
    const int srcBkt = (myBucket + startBlock) * P81S_COLS + sliceNo;
    // Read clamp: pass A kept counting past the cap.
    const int bucketEdges = min(sourceIndexes[srcBkt], P81S_SLICE_CAP);

    // Main loop: one edge per thread per iteration; barrier order per
    // the transcribed order (sync, stage, sync, flush, the load precedes the
    // first barrier; the next iteration's first barrier separates the previous
    // flush from the next stage).
    for (int i = 0; i < bucketEdges; i += P81S_TPB /* blockDim.x */) {
        const int edgeIndex = i + tid;
        uint2 edge = make_uint2(0u, 0u);
        int bucket = 0;   // skip lanes compute 0, never used
        int counter = 0;
        bool stage = false;
        if (edgeIndex < bucketEdges) {
            edge = __ldg(&source[(u64)srcBkt * (u64)P81S_SLICE_CAP + (u64)edgeIndex]);
            // Null test: pass-A zero pads (a genuine (0,0) edge has
            // p ~ 2^-56, same class as the null-edge check downstream).
            if (!(edge.x == 0u && edge.y == 0u)) {
                // Re-keying: (u >> 6) & 63 within this launch's 64
                // sub-buckets, combined with pass A's row keying this is the
                // global A-bucket id (u & 63) * 64 + ((u >> 6) & 63).
                bucket = (int)((edge.x >> 6) & 63u);
                stage = true;
            }
        }
        __syncthreads();   // barrier 1 of 2 per iteration
        if (stage) {
            counter = (int)min(atomicAdd(&counters[bucket], 1u), (u32)(P81S_FLUSHA2 - 1));
            tmp[bucket][counter] = edge;
        }
        __syncthreads();   // barrier 2 of 2 per iteration
        if (counter == P81S_FLUSHA - 1) {
            // Flush rule with pass-B destination geometry: dstBkt is
            // LOCAL to the passed base (quarter / R2 slice, base-agnostic,
            // base-agnostic); the count slot is the GLOBAL A-bucket id.
            const int localIdx = (int)min((u32)P81S_FLUSHA2, counters[bucket]);
            const int newCount = localIdx % P81S_FLUSHA;
            const int nflush = localIdx - newCount;
            const int dstBkt = myBucket * 64 + bucket;
            const u64 gBase = (u64)dstBkt * (u64)P81S_A_EDGES;
            int *gctr = destinationIndexes + startBlock * 64 + dstBkt;
            const int cnt = min(atomicAdd(gctr, nflush), P81S_A_EDGES - nflush);
            for (int j = 0; j < nflush; j += P81S_TMPPERLL4)
                destination[(gBase + (u64)cnt + (u64)j) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[bucket][j];
            for (int t = 0; t < newCount; t++)
                tmp[bucket][t] = tmp[bucket][t + nflush];
            counters[bucket] = (u32)newCount;
        }
    }
    __syncthreads();   // separates the last iteration's flush from the drain (see file header note 1)

    // Final drain: threads 0..63 own destination buckets;
    // per-bucket padded flush in 4-edge chunks (padded drain), count slot
    // destinationIndexes[startBlock*64 + dstBkt], quarter-relative address,
    // per-chunk clamp min(atomicAdd(...,2), DUCK_A_EDGES - 2). Pads counted,
    // A-space counts come out EVEN (W4 invariant).
    if (tid < 64) {
        const int bucket = tid;
        const int dstBkt = myBucket * 64 + bucket;
        int *gctr = destinationIndexes + startBlock * 64 + dstBkt;
        const u64 gBase = (u64)dstBkt * (u64)P81S_A_EDGES;
        int nc = (int)counters[bucket];
        while (nc % P81S_TMPPERLL4) {      // pad to a whole 32-byte store
            tmp[bucket][nc] = make_uint2(0u, 0u);
            nc++;
        }
        for (int j = 0; j < nc; j += P81S_TMPPERLL4) {
            const int cnt = min(atomicAdd(gctr, P81S_TMPPERLL4),
                                P81S_A_EDGES - P81S_TMPPERLL4);
            destination[(gBase + (u64)cnt) / P81S_TMPPERLL4] = *(ulonglong4 *)&tmp[bucket][j];
        }
    }
}

// =========================================================================
// Seed stage-boundary parity records (C29_SEED_PARITY_DUMP=1, and
// C29_TRIM_PARITY_DUMP)
// =========================================================================

// Host-side record emitter, mirror of p81_parity_dump (p81_trim.cu) for the
// seed-owned S0/S1 boundaries: same canonical p81_Digest recipe, same record
// shape, "orig" labels the clean-room arm (always 1).
// Either parity gate lights these records (the seed gate owns S0/S1; the
// trim gate continues to enable everything it did).
// The boundary sync is checked and the stage label is logged:
// error surfacing at a dump sync must not be misattributed to the next
// check() ("CUDA error in memset B r2").
void p81_seed_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *data0, const unsigned *counts0, int nbkts0,
    const void *data1, const unsigned *counts1, int nbkts1)
{
    static const bool on = [] {
        const char *s = getenv("C29_SEED_PARITY_DUMP");
        if (s && *s) return true;
        const char *t = getenv("C29_TRIM_PARITY_DUMP");   // A3: keeps enabling everything
        return t && *t;
    }();
    if (!on) return;
    const int n = nbkts0 + nbkts1;
    if (n <= 0 || n > P81S_MAX_BKTS_DUMP) return;

    static u64 *d_out = nullptr;         // 2 u64 per bucket
    static unsigned *h_cnt = nullptr;    // raw count array
    static u64 *h_out = nullptr;         // per-bucket sum/xor
    if (!d_out) {
        if (cudaMalloc(&d_out, (size_t)P81S_MAX_BKTS_DUMP * 2 * sizeof(u64)) != cudaSuccess) {
            d_out = nullptr;
            fprintf(stderr, "[p81parity] seed digest scratch alloc failed; dumping disabled\n");
            return;
        }
        h_cnt = (unsigned *)malloc((size_t)P81S_MAX_BKTS_DUMP * sizeof(unsigned));
        h_out = (u64 *)malloc((size_t)P81S_MAX_BKTS_DUMP * 2 * sizeof(u64));
        if (!h_cnt || !h_out) return;
    }

    if (nbkts0 > 0)
        p81_Digest<<<nbkts0, 256, 0, stream>>>((const u64 *)data0, (const int *)counts0,
                                                d_out, (int)bktCap);
    if (nbkts1 > 0)
        p81_Digest<<<nbkts1, 256, 0, stream>>>((const u64 *)data1, (const int *)counts1,
                                               d_out + 2 * (size_t)nbkts0, (int)bktCap);
    if (nbkts0 > 0)
        cudaMemcpyAsync(h_cnt, counts0, (size_t)nbkts0 * sizeof(unsigned),
                         cudaMemcpyDeviceToHost, stream);
    if (nbkts1 > 0)
        cudaMemcpyAsync(h_cnt + nbkts0, counts1, (size_t)nbkts1 * sizeof(unsigned),
                        cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out, d_out, (size_t)n * 2 * sizeof(u64), cudaMemcpyDeviceToHost, stream);
    // Check + label the dump boundary (a poisoned stream must be
    // attributed HERE, not to the next check()).
    const cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[p81parity] stage %s: boundary sync FAILED: %s; "
                        "record skipped (the boundary sync is required)\n",
                stage, cudaGetErrorString(err));
        return;
    }

    const int orig = 1;   // clean-room p81 seed pair (only implementation)
    printf("{\"type\":\"p81parity\",\"nonce\":%llu,\"stage\":\"%s\",\"cap\":%u,"
           "\"nbkts\":%d,\"orig\":%d,\"cnt\":[",
           nonce, stage, bktCap, n, orig);
    for (int i = 0; i < n; i++) printf("%u%s", h_cnt[i], i + 1 < n ? "," : "");
    printf("],\"sum\":[");
    for (int i = 0; i < n; i++) printf("%llu%s", (unsigned long long)h_out[2 * i], i + 1 < n ? "," : "");
    printf("],\"xor\":[");
    for (int i = 0; i < n; i++) printf("%llu%s", (unsigned long long)h_out[2 * i + 1], i + 1 < n ? "," : "");
    printf("]}\n");
    fflush(stdout);
}
