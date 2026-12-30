// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_trim.cu: clean-room Cuckaroo29 trim-rounds batch (round family + join +
// tail). Written from this project's own mechanism notes alone: the GPL-licensed sources it
// corresponds to were not read for this implementation; constants are
// transcribed from those notes, which pin them exactly. See p81_trim.h for the
// kernel mapping and the parity gate.
//
// Mechanism pins:
//   - every round counts the degree of the stored pair's FIRST component x via
//     key (x & EDGEMASK) >> 12 (17-bit space), keeps edges with degree >= 2,
//     and writes the survivor REVERSED as (y, x) re-bucketed by y & 4095
//     (12-bit destination keying), the reversal is what alternates u-side/
//     v-side peeling.
//   - 8192-u32 shared counter arena: low 4096 words "seen once" bitmap, high
//     4096 (offset +4096) "seen >= 2"; the warp_bucket_slot form claims
//     destination slots warp-aggregated.
//   - per-bucket caps by stage: 132,096 (A-space seed out) / 41,984 (B images,
//     post-join) / 20,992 (r3 onward).
//   - scatter clamps to min(slot, cap-1), accepted bounded loss; counts keep
//     counting past the cap.
//   - zeroSrc: the consuming block zeroes its source count cell
//     (C29_SELFZERO elides the inter-round memsets).
//
// Two implementation notes worth knowing when reading the kernels (both are
// arrival-order classes that do not affect count arrays or unclamped multisets):
//   1. W4 is only a load-width variant; its pass-2 scatter follows the baseline
//      per-edge atomicAdd form. The WA form is called out explicitly where it
//      applies.
//   2. The tail's destIdx is an atomicAdd claim, so within a bucket the output
//      is in arrival order rather than live-prefix order. The mechanism steps
//      are implemented as specified (atomicAdd, clamp, no loop); the S6 digest
//      is order-independent, so parity is unaffected.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "p81_trim.h"

// ---- constants (transcribed from the mechanism notes; exact) --------------
#define P81_EDGEMASK    0x1FFFFFFFu  // 2^29 - 1
#define P81_BKTMASK4K   4095u        // 12-bit destination bucket mask
#define P81_CTHREADS    512          // round-kernel threads per block
#define P81_ARENA_WORDS 8192         // shared counter arena, u32
#define P81_KEYSHIFT    12           // (x & EDGEMASK) >> 12 degree key

// Blocks/SM target for p81_RoundW4 (r2ab). sm_86 ships it at 46 regs, and
// 46*512*2 = 47 KB of the 64 KB register file -> ptxas allows 2 blocks of 512 =
// 1024 threads of 1536 = 66.7 % occupancy.
// 3 forces <=42 regs for 100 %. Overridable per arch from solver/build_flags/
// <arch>.flags (-DP81_W4_BLOCKS=n); the in-source default reproduces the shape
// the measurements were taken in.
#ifndef P81_W4_BLOCKS
#define P81_W4_BLOCKS 2
#endif
#define P81_TAIL_STRIDE (82 * 1024 / 4)  // 20,992: hardcoded trim-stage bucket
                                         // stride in the tail
#define P81_MAX_BKTS_DUMP 8192       // widest count array (S2: two B images)

// ---- shared device primitives --------------------------------------------

// 2-bit saturating degree counter. `key` is the 17-bit degree key
// (x & EDGEMASK) >> 12. Word = key >> 5, bit = key & 31:
//   Increase: set the low-half ("seen once") bit; if it was already set,
//   also set the high-half (word + 4096, "seen >= 2") bit.
__device__ __forceinline__ void p81_ctr_increase(u32 *arena, const u32 key)
{
    const u32 mask = 1u << (key & 31u);
    const u32 word = key >> 5;
    const u32 old = atomicOr(&arena[word], mask) & mask;
    if (old != 0u)
        atomicOr(&arena[word + 4096u], mask);
}

// Read the "seen >= 2" half (degree >= 2 -> edge survives the round).
__device__ __forceinline__ bool p81_ctr_seen_twice(const u32 *arena, const u32 key)
{
    return (arena[(key >> 5) + 4096u] & (1u << (key & 31u))) != 0u;
}

// Zero the arena at block start: thread t writes arena[t + k*512] for
// k = 0..15, 16 stores per thread, covering all 8192 words.
// Round launches are always 512 threads.
__device__ __forceinline__ void p81_arena_zero(u32 *arena)
{
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 0; k < 16; k++)
        arena[tid + k * P81_CTHREADS] = 0;
}

// =========================================================================
// Round kernels
// =========================================================================

// Baseline round: per-edge atomicAdd scatter. The null-edge test is
// "(x | y) == 0" (both components zero).
extern "C" __global__ void p81_Round(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;  // multipass bucket window
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);   // live prefix, cap-clamped
    const int nloop = (eib + P81_CTHREADS) / P81_CTHREADS;  // ceil(eib/512)
    const uint2 *src = source + (size_t)group * (size_t)bktInSize;

    // Pass 1: degree census over the block's whole source bucket. Within one
    // source bucket all edges share the low-12 bits of x, so the 17-bit key
    // identifies x uniquely, the census is x's full graph degree.
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eib) break;
        const uint2 e = __ldg(src + idx);
        if ((e.x | e.y) == 0u) continue;               // null edge (zero pad)
        p81_ctr_increase(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    // Pass 2: keep degree >= 2, write REVERSED (y, x) into destination
    // bucket y & 4095 at slot = min(atomicAdd(count,1), bktOutSize-1)
    // (the clamp is the accepted overflow loss).
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eib) break;
        const uint2 e = __ldg(src + idx);
        if ((e.x | e.y) == 0u) continue;
        if (!p81_ctr_seen_twice(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT)) continue;
        const int b = (int)(e.y & P81_BKTMASK4K);
        const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
        destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(e.y, e.x);
    }

    if (zeroSrc && threadIdx.x == 0)   // C29_SELFZERO
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO write: the array object is non-const device memory
}

// Warp-aggregated round (warp_bucket_slot form): identical filter;
// pass-2 scatter claims slots per warp-peer group. All 32 lanes reach the
// match/shuffle intrinsics converged every iteration, lanes that exited the
// loop range, hit a null edge, or failed the filter participate with the
// sentinel bucket -1.
extern "C" __global__ void p81_RoundWA(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int nloop = (eib + P81_CTHREADS) / P81_CTHREADS;
    const uint2 *src = source + (size_t)group * (size_t)bktInSize;

    // Pass 1: degree census (same as baseline).
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P81_CTHREADS + tid;
        uint2 e = make_uint2(0u, 0u);
        if (idx < eib) e = __ldg(src + idx);
        if ((e.x | e.y) != 0u)
            p81_ctr_increase(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    // Pass 2: warp-aggregated bucket-slot claim.
    const unsigned fullmask = 0xFFFFFFFFu;
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P81_CTHREADS + tid;
        uint2 e = make_uint2(0u, 0u);
        bool alive = idx < eib;
        if (alive) { e = __ldg(src + idx); if ((e.x | e.y) == 0u) alive = false; }
        int bucket = -1;
        if (alive && p81_ctr_seen_twice(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT))
            bucket = (int)(e.y & P81_BKTMASK4K);

        const unsigned peers = __match_any_sync(fullmask, bucket);
        const int leader = __ffs(peers) - 1;   // lowest set lane of the peer group
        int base = 0;
        if (lane == leader && bucket >= 0)     // sentinel leaders: guarded off
            base = atomicAdd(destinationIndexes + bucket, __popc(peers));
        base = __shfl_sync(fullmask, base, leader);
        if (bucket < 0) continue;              // sentinel lanes never write
        const int rank = __popc(peers & ((1u << lane) - 1u));   // lanes below me in the peer group
        const int slot = min(base + rank, bktOutSize - 1);
        destination[(size_t)bucket * (size_t)bktOutSize + slot] = make_uint2(e.y, e.x);
    }

    if (zeroSrc && tid == 0)
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO write: the array object is non-const device memory
}

// =========================================================================
// C29_ROUNDS_V2 prototype (default off, env-gated in FR()).
//
// Coalesced pair-unroll of the WA form
// transcribed onto the project's record layout (the rival's LDG.64 + LDG.32 pair reads a
// 6-byte record from parallel arrays; these records are 8-byte uint2
// (x, y) contiguous per bucket, see p81_trim.cu above,
// so the pair (2l, 2l+1) is ONE 16-byte uint4 load). Lane l takes record
// pair (2l, 2l+1) of pair-step p, FOUR pair-steps in flight per
// warp-iteration (8 records/lane), 1024-thread CTAs, cuts the load
// chains (long-scoreboard stalls dominate every rounds launch)
// and the loop/issue count. The atomic structure (warp_bucket_slot claim,
// warp_bucket_slot) and the B=15 schedule are unchanged, v2 is a load-path
// change only.
//
// Parity notes (vs p81_RoundWA, exact-multiset class):
//   - eib may be ODD here (W4's even-count invariant does not hold on the
//     WA sites): pairs = ceil(eib/2); the odd tail record 2p+1 == eib is
//     read (in-bucket, < bktInSize allocation) but guarded off, never
//     counted, never scattered. Bucket bases/caps are 16B-aligned and
//     every FR() bktIn is even (132096/41984/20992), so the uint4 cast is
//     legal on all WA sites.
//   - Launch geometry changes (512 -> 1024 threads); __launch_bounds__
//     pins it (a launch rejection reads as "ran, found
//     nothing"). Rounds is a pure recompute (no staging, no clamps
//     beyond the normative scatter clamp), so exact parity is expected.
extern "C" __global__ void __launch_bounds__(P81_V2_TPB)
p81_RoundWAv2(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    // Arena zero, 1024-thread form: k covers 8192/1024 = 8.
#pragma unroll
    for (int k = 0; k < P81_ARENA_WORDS / P81_V2_TPB; k++)
        arena[tid + k * P81_V2_TPB] = 0;
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;                       // ceil(eib/2)
    const int nloop = (pairs + 4 * P81_V2_TPB - 1) / (4 * P81_V2_TPB);
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);

    // Pass 1: degree census, 4 pair-steps (uint4 loads) in flight per lane.
    for (int l = 0; l < nloop; l++) {
        uint4 w[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int p = l * (4 * P81_V2_TPB) + k * P81_V2_TPB + tid;
            w[k] = (p < pairs) ? __ldg(src4 + p) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int p = l * (4 * P81_V2_TPB) + k * P81_V2_TPB + tid;
            if ((w[k].x | w[k].y) != 0u)                    // record 2p
                p81_ctr_increase(arena, (w[k].x & P81_EDGEMASK) >> P81_KEYSHIFT);
            if ((w[k].z | w[k].w) != 0u && 2 * p + 1 < eib) // record 2p+1 (odd-tail guard)
                p81_ctr_increase(arena, (w[k].z & P81_EDGEMASK) >> P81_KEYSHIFT);
        }
    }
    __syncthreads();

    // Pass 2: identical filter, warp-aggregated bucket-slot claim.
    // Every lane reaches the match/shuffle intrinsics converged for all 8
    // records of the iteration, invalid/filtered lanes carry the sentinel
    // bucket -1, exactly like p81_RoundWA.
    const unsigned fullmask = 0xFFFFFFFFu;
    for (int l = 0; l < nloop; l++) {
        uint4 w[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int p = l * (4 * P81_V2_TPB) + k * P81_V2_TPB + tid;
            w[k] = (p < pairs) ? __ldg(src4 + p) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int p = l * (4 * P81_V2_TPB) + k * P81_V2_TPB + tid;
            // record 2p (x, y) = (w.x, w.y); survivor scatters (y, x)
            int bucket = -1;
            if ((w[k].x | w[k].y) != 0u &&
                p81_ctr_seen_twice(arena, (w[k].x & P81_EDGEMASK) >> P81_KEYSHIFT))
                bucket = (int)(w[k].y & P81_BKTMASK4K);
            const unsigned peers = __match_any_sync(fullmask, bucket);
            const int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == leader && bucket >= 0)
                base = atomicAdd(destinationIndexes + bucket, __popc(peers));
            base = __shfl_sync(fullmask, base, leader);
            if (bucket >= 0) {
                const int rank = __popc(peers & ((1u << lane) - 1u));
                const int slot = min(base + rank, bktOutSize - 1);
                destination[(size_t)bucket * (size_t)bktOutSize + slot] =
                    make_uint2(w[k].y, w[k].x);
            }
            // record 2p+1 (x, y) = (w.z, w.w); odd-tail guarded off
            bucket = -1;
            if ((w[k].z | w[k].w) != 0u && 2 * p + 1 < eib &&
                p81_ctr_seen_twice(arena, (w[k].z & P81_EDGEMASK) >> P81_KEYSHIFT))
                bucket = (int)(w[k].w & P81_BKTMASK4K);
            const unsigned peers1 = __match_any_sync(fullmask, bucket);
            const int leader1 = __ffs(peers1) - 1;
            int base1 = 0;
            if (lane == leader1 && bucket >= 0)
                base1 = atomicAdd(destinationIndexes + bucket, __popc(peers1));
            base1 = __shfl_sync(fullmask, base1, leader1);
            if (bucket >= 0) {
                const int rank1 = __popc(peers1 & ((1u << lane) - 1u));
                const int slot1 = min(base1 + rank1, bktOutSize - 1);
                destination[(size_t)bucket * (size_t)bktOutSize + slot1] =
                    make_uint2(w[k].w, w[k].z);
            }
        }
    }

    if (zeroSrc && tid == 0)
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO write: the array object is non-const device memory
}

// Wide-load round (W4): 16-byte uint4 loads, two edges per load,
// both halves null-checked individually; pairs = ceil(edgesInBucket/2);
// thread handles edges 2p and 2p+1 in both passes. Pass-2 scatter is the
// baseline per-edge atomicAdd form (see the ambiguity note at the top of
// this file). Requires EVEN live counts (the W4 invariant).
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int p2oracle,
    u32 *degtable, const int degmode)
{
    // uint4 snapshot/restore of the 16 KB bank needs 16B alignment.
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    // 16B loads are legal: launch bases/caps are 16B-aligned and bktInSize
    // is even on every W4 site.
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);

    // Oracle probe: keep each thread's l=0 record in a register
    // so the oracle arm can replay pass-2 without DRAM re-reads. p2oracle is
    // host-controlled (C29_R0_ORACLE=1) and produces garbage output, it is a
    // perf ceiling probe only, never a parity arm.
    const int p0 = threadIdx.x;
    uint4 w0 = (p0 < pairs) ? __ldg(src4 + p0) : make_uint4(0u, 0u, 0u, 0u);

    // C29_DEGTABLE probe.
    // degmode==0 (env unset): byte-identical baseline. degmode==1 (snapshot
    // graph, REQUIRES C29_SEED_REPLAY): pass-1 census runs, then each CTA
    // flushes its deterministic seen-twice bank, arena words [4096,8192),
    // the only words pass-2 reads (p81_ctr_seen_twice), into its private
    // 16 KB slice of the per-site 32 MiB table. degmode==2 (replay graphs):
    // pass-1 is SKIPPED entirely and the bank is restored D2D from the
    // snapshot. Parity-clean by construction only over the seed-replayed
    // fixed image: the census is a pure function of the source bytes + live
    // counts, both restored identically every graph by the replay. The
    // driver hard-errors C29_DEGTABLE=1 without C29_SEED_REPLAY=1.
    if (degmode == 2) {
        const uint4 *tb = (const uint4 *)(degtable + (size_t)group * 4096u);
        uint4 *ab = (uint4 *)(arena + 4096u);
        for (int i = threadIdx.x; i < 1024; i += P81_CTHREADS)
            ab[i] = __ldg(tb + i);
        __syncthreads();
    } else {
        for (int l = 0; l < nloop; l++) {
            const int p = l * P81_CTHREADS + threadIdx.x;
            if (p >= pairs) break;
            const uint4 w = __ldg(src4 + p);
            if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
            if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
        }
        __syncthreads();
        if (degmode == 1) {
            // snapshot flush: post-barrier smem -> global (uint4 stores; the
            // slice base is 16B-aligned: 64 MiB alloc + group*16KB).
            uint4 *tb = (uint4 *)(degtable + (size_t)group * 4096u);
            const uint4 *ab = (const uint4 *)(arena + 4096u);
            for (int i = threadIdx.x; i < 1024; i += P81_CTHREADS)
                tb[i] = ab[i];
        }
    }

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = p2oracle ? w0 : __ldg(src4 + p);
        // edge 2p
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.y & P81_BKTMASK4K);
            const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
            destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(w.y, w.x);
        }
        // edge 2p+1
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.w & P81_BKTMASK4K);
            const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
            destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(w.w, w.z);
        }
    }

    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO write: the array object is non-const device memory
}

// --- TILE-SCOPED census (C29_W4_TILESCOPE=<pairs per tile>) ----------------------------------
//
// Measured dead end, do not re-attempt.
// A tile-scoped census destroys the graph: no surviving edges at any key width, including a
// control that changed only the scope and kept production's key. Reason: the census is x's full graph
// DEGREE (a bucket holds every edge incident to x, so the key identifies x uniquely -- see the
// comment above). The trim is exact degree-based leaf peeling, so the scope is not a free parameter: a
// tile holds a piece of a bucket, most x read degree 1, and the graph decays to nothing. A tile-scoped
// census is not a different graph -- it is not a trim. Kept behind its default-OFF gate as a negative.
//
// THE SEMANTIC HALF of the tile-packed reshape, priced before the storage half.
// not a garbage probe: the store layout, the destination bucketing and the consumer are all
// byte-identical to p81_RoundW4, so the pipeline runs end-to-end to a verifiable result. Only the
// census SCOPE moves -- from the whole source bucket to a tile of it.
//
// Faithful to the real reshape rather than an approximation of it: sourceIndexes[group] counts the
// live PREFIX of the bucket, which is the compacted survivor list (every round writes survivors
// contiguously from slot 0), so a tile of the live prefix IS a survivor run -- and in the
// tile-packed layout a survivor run is exactly what a tile holds (destination + group*bktOutSize).
// The same object, reached from either direction.
//
// Cost model: production reads the bucket twice (census, then emit) and so does this -- but each
// tile is 12 KB at T=1536 and stays L2-resident across its two passes, so DRAM traffic is
// unchanged. The only new costs are ceil(pairs/tilePairs) arena zeroings and 3x that many
// __syncthreads(), all in shared memory.
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4_tilescope(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int tilePairs, const int keyshift)
{
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;

    // KEY WIDTH AND SCOPE ARE COUPLED. Keeping production's 17-bit key inside a 1536-edge tile gives
    // lambda = 1536/131072 = 0.0117, so almost nothing is seen twice and the graph decays to ZERO edges
    // within a few rounds. A tile-local predicate needs a TILE-LOCAL key:
    // keyshift=16 => a 13-bit key => lambda = 0.19, which is the surviving configuration.
    // keyshift <= 0 means "production key" (P81_KEYSHIFT), which is the measured-dead control.
    const int ks = keyshift > 0 ? keyshift : P81_KEYSHIFT;
    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);
    const int tp = tilePairs > 0 ? tilePairs : pairs;

    for (int t0 = 0; t0 < pairs; t0 += tp) {
        const int t1 = min(t0 + tp, pairs);
        p81_arena_zero(arena);
        __syncthreads();
        // pass 1: census THIS TILE only
        for (int p = t0 + threadIdx.x; p < t1; p += P81_CTHREADS) {
            const uint4 w = __ldg(src4 + p);
            if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> ks);
            if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> ks);
        }
        __syncthreads();
        // pass 2: emit this tile's survivors (identical form to p81_RoundW4)
        for (int p = t0 + threadIdx.x; p < t1; p += P81_CTHREADS) {
            const uint4 w = __ldg(src4 + p);
            if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> ks)) {
                const int b = (int)(w.y & P81_BKTMASK4K);
                const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
                destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(w.y, w.x);
            }
            if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> ks)) {
                const int b = (int)(w.w & P81_BKTMASK4K);
                const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
                destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(w.w, w.z);
            }
        }
        __syncthreads();   // before the next tile re-zeros the arena
    }

    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// --- align probe (C29_W4_ALIGNPROBE=1, default OFF) -------------------------
//
// Upper bound for "how much of the SHIPPING r2ab (p81_RoundW4) is the scatter?".
// The earlier r2ab pricing measured the COUPLER
// kernel RoundR0Orig, which sm_86 does not ship; this is the same instrument for
// the kernel sm_86 actually runs.
//
// Identical census pass, identical reads, identical per-edge atomicAdd into
// destinationIndexes (same atomic traffic, same SLOT value), same store COUNT and
// size. Only the edge store address changes: instead of dst[b*bktOutSize + slot]
// it goes to a linear WARP-CONTIGUOUS address derived from the loop index inside
// the CTA's own window, lane l stores at tid + CTHREADS*(2l+e), so a warp's
// active lanes write consecutive 8B slots. The graph is not valid downstream
// (bufferB gets the wrong edges), timing only, never a parity arm.
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4_alignprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);
    uint2 *win = destination + (size_t)group * (size_t)bktOutSize;

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
        if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.y & P81_BKTMASK4K);
            (void)min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);   // same claim
            const size_t linA = ((size_t)threadIdx.x + (size_t)P81_CTHREADS * (size_t)(2 * l)) % (size_t)bktOutSize;
            win[linA] = make_uint2(w.y, w.x);
        }
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.w & P81_BKTMASK4K);
            (void)min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);   // same claim
            const size_t linB = ((size_t)threadIdx.x + (size_t)P81_CTHREADS * (size_t)(2 * l + 1)) % (size_t)bktOutSize;
            win[linB] = make_uint2(w.w, w.z);
        }
    }
    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}


// --- tile-packed store probe (C29_W4_TILEPACK=1, default OFF) --------------
//
// Makes the align probe's win REAL. The align probe won with a SYNTHETIC address
// ((tid + CTHREADS*(2l+e)) % bktOutSize) and no cursor at all; this stores each CTA's survivors into
// its OWN contiguous window through a REAL compacted cursor. That is a legal storage layout
// (tile-packed, arrival order) once the consumer is taught to read tiles -- which is what the rival's
// packed_tile=1536 / rebucket_tile=2048 describes, and it needs NO change to k.
//
// Everything else is held identical to the shipping r2ab: same census, same reads, same per-edge atomic
// traffic, same store count and size. GARBAGE downstream (the consumer still expects bucket-major, because
// the destination index becomes `group`) -- timing only, never a parity arm.
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4_tilepack(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);
    uint2 *win = destination + (size_t)group * (size_t)bktOutSize;   // the CTA's OWN window

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
        if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int slot = min(atomicAdd(destinationIndexes + group, 1), bktOutSize - 1);
            win[slot] = make_uint2(w.y, w.x);
        }
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int slot = min(atomicAdd(destinationIndexes + group, 1), bktOutSize - 1);
            win[slot] = make_uint2(w.w, w.z);
        }
    }
    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// --- atom-free probe (C29_W4_ATOMFREE=1, default OFF) ----------------------
//
// Separates the two candidate mechanisms behind the align probe's win:
//   (a) COALESCING: the scatter's sector amplification is the cost;
//   (b) DEPENDENCY: in the real pass 2 the store ADDRESS depends on the
//       atomicAdd's return value (`slot = atomicAdd(...)`, then
//       dst[b*bktOutSize + slot]), so every store waits a full L2 atomic
//       round-trip; the align probe's linear address did not.
//
// This probe keeps the destination BUCKET (b = w.y & BKTMASK4K) exactly as the
// real kernel, so a warp still touches ~21 distinct 32B windows and the sector
// count stays ~20/request (verified), and it still ISSUES the identical
// per-edge atomicAdd on the same counter (traffic unchanged, result discarded).
// It only replaces the atomic-derived slot with a per-thread counter, so the
// store is independent of the atomic's return.
//
//   atomfree ~= align probe  => mechanism is the DEPENDENCY
//   atomfree ~= baseline    => mechanism is the SECTORS/coalescing
//
// Garbage graph (slots are arbitrary), timing only, never a parity arm.
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4_atomfreeprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
        if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    int nst = 0;   // per-thread store counter: the slot WITHOUT the atomic's return
    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.y & P81_BKTMASK4K);
            (void)min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);   // same claim, result discarded
            destination[(size_t)b * (size_t)bktOutSize + (nst++ & (bktOutSize - 1))] = make_uint2(w.y, w.x);
        }
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.w & P81_BKTMASK4K);
            (void)min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);   // same claim, result discarded
            destination[(size_t)b * (size_t)bktOutSize + (nst++ & (bktOutSize - 1))] = make_uint2(w.w, w.z);
        }
    }
    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// --- dependency probe (C29_W4_DEPPROBE=1, default OFF) ---------------------
//
// Orthogonal complement of C29_W4_ATOMFREE above. That probe keeps the
// SCATTERED destination bucket and discards the atomic's return, so it isolates
// the sector/coalescing cost. This probe keeps the DEPENDENCY and linearises
// the address, so it isolates the atomic->store round trip. The store index is
// the same linear warp-contiguous slot the align probe uses, plus
// `claim >> 31`, always 0 for a legal claim, but not foldable by ptxas, so the
// store still waits for the L2 atomic's return value.
//
//   depprobe ~= align probe  => the DEPENDENCY is the whole cost
//   depprobe ~= baseline    => the SECTORS are the whole cost
//
// With C29_W4_ATOMFREE measured in the same session the pair is a 2x2:
//   baseline = dependency + sectors, align = neither, atomfree = sectors only,
//   depprobe = dependency only.
//
// Garbage graph (slots are arbitrary; several CTAs share a window), timing
// only, never a parity arm.
extern "C" __global__ void __launch_bounds__(P81_CTHREADS, P81_W4_BLOCKS)
p81_RoundW4_depprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __align__(16) __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);
    uint2 *win = destination + (size_t)group * (size_t)bktOutSize;

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
        if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.y & P81_BKTMASK4K);
            const int c = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);  // real claim, KEPT
            const size_t linA = ((size_t)threadIdx.x + (size_t)P81_CTHREADS * (size_t)(2 * l)) % (size_t)bktOutSize;
            win[linA + (size_t)(c >> 31)] = make_uint2(w.y, w.x);
        }
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.w & P81_BKTMASK4K);
            const int c = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);  // real claim, KEPT
            const size_t linB = ((size_t)threadIdx.x + (size_t)P81_CTHREADS * (size_t)(2 * l + 1)) % (size_t)bktOutSize;
            win[linB + (size_t)(c >> 31)] = make_uint2(w.w, w.z);
        }
    }
    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// Round-1 join (_J): two sources (the two round-0 B
// images), one shared degree table. Pass 1 runs over both images into the
// same arena, the census is over their union (node degrees are only
// correct over the union). Pass 2 filters and scatters from both sources
// into the single destination with plain per-edge atomicAdd (no WA).
// zeroSrc zeroes both consumed counts.
extern "C" __global__ void p81_Round_J(const uint2 *sourceA, const uint2 *sourceB,
    uint2 *destination, const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    p81_arena_zero(arena);
    __syncthreads();

    const int eibA = min(sourceIndexes[group], bktInSize);
    const int eibB = min(sourceIndexes[group + 4096], bktInSize);
    const uint2 *srcA = sourceA + (size_t)group * (size_t)bktInSize;
    const uint2 *srcB = sourceB + (size_t)group * (size_t)bktInSize;

    // Pass 1 over both images into the shared arena.
    for (int l = 0; l < (eibA + P81_CTHREADS) / P81_CTHREADS; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibA) break;
        const uint2 e = __ldg(srcA + idx);
        if ((e.x | e.y) != 0u)
            p81_ctr_increase(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    for (int l = 0; l < (eibB + P81_CTHREADS) / P81_CTHREADS; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibB) break;
        const uint2 e = __ldg(srcB + idx);
        if ((e.x | e.y) != 0u)
            p81_ctr_increase(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    // Pass 2 from both sources into the single destination.
    for (int l = 0; l < (eibA + P81_CTHREADS) / P81_CTHREADS; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibA) break;
        const uint2 e = __ldg(srcA + idx);
        if ((e.x | e.y) == 0u) continue;
        if (!p81_ctr_seen_twice(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT)) continue;
        const int b = (int)(e.y & P81_BKTMASK4K);
        const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
        destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(e.y, e.x);
    }
    for (int l = 0; l < (eibB + P81_CTHREADS) / P81_CTHREADS; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibB) break;
        const uint2 e = __ldg(srcB + idx);
        if ((e.x | e.y) == 0u) continue;
        if (!p81_ctr_seen_twice(arena, (e.x & P81_EDGEMASK) >> P81_KEYSHIFT)) continue;
        const int b = (int)(e.y & P81_BKTMASK4K);
        const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
        destination[(size_t)b * (size_t)bktOutSize + slot] = make_uint2(e.y, e.x);
    }

    if (zeroSrc && threadIdx.x == 0) {   // _J zeroes BOTH consumed counts
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO write: the array object is non-const device memory
        ((int *)sourceIndexes)[group + 4096] = 0;
    }
}

// Final compaction. Launch 4096 x 1024, the TPB is the copy
// clamp: one edge per thread, NO loop; a bucket with myEdges > 1024
// contributes its full count but only its first 1024 edges (bounded loss
// class; the clamp is normative, do not "fix" it into a loop without
// re-running the cycle-inventory gate). Source stride is the hardcoded
// trim-stage 20,992 slots per bucket.
extern "C" __global__ void p81_Tail(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes)
{
    __shared__ int s_dest;
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    // NO clamp on the read: counts were built by clamped scatter, so
    // myEdges <= 20,992 by construction.
    const int myEdges = sourceIndexes[group];
    if (tid == 0)
        // Running prefix; the COUNT accumulates the FULL myEdges, not what
        // is copied, indexesA[0] may exceed the edges
        // actually copied.
        s_dest = atomicAdd(destinationIndexes, myEdges);
    __syncthreads();
    const int destIdx = s_dest;
    if (tid < myEdges)
        destination[(size_t)destIdx + (size_t)tid] =
            source[(size_t)group * (size_t)P81_TAIL_STRIDE + (size_t)tid];
}

// =========================================================================
// SoA(x,y) split-record rounds prototype (C29_SOA=1, default OFF)
// =========================================================================
// Measured rationale: the WA trim rounds read 16 B/edge
// from DRAM, pass-1 census reads the 8-B uint2 but only uses the 4-B x half,
// pass-2 re-reads all 8 B (2x logical on RoundWA), and
// the early rounds run near DRAM peak, so byte cuts convert to wall time.
//
// Layout: each rounds image region (a B-half, or the aDown A-space rounds
// span) holds TWO parallel u32 arrays instead of interleaved uint2 records:
//   x-array at the region base, y-array at base + region_bytes/2,
// both bucket-major x[bkt * bktOutSize + slot] / y[same], same total bytes,
// same per-bucket caps, same d_indexesA/B counters as the AoS spans. A stored
// (post-round) record (first, second) = (y_src, x_src) lives as x-array word
// y_src and y-array word x_src, so the next round's census reads only the
// dense x-array at 4 B/edge (one uint4 = 4 records' x).
//
// Boundaries (the seed pair and the finder contract are not touched):
//   - r2a/r2b (W4 sites): input stays AoS uint2 (seed A-space quarters);
//     pass-2 scatter writes SoA (two 4-B stores per survivor).
//   - Round_J: reads the two W4 SoA images, scatters SoA.
//   - RoundWA/r1/r2/r3/trim: fully SoA (pass-1 x-dense, pass-2 x+y,
//     scatter SoA, two 4-B stores per survivor).
//   - Tail: reads the LAST round's SoA image, emits the contiguous AoS uint2
//     prefix the finder/readback contract requires.
// Null-record semantics are replicated on the split values: AoS tests
// (x|y)==0; SoA tests (x|y)==0 on the two array words. Records past eib are
// never read (idx guards preserved exactly); no region memset exists on
// either arm (only the index arrays are memset), so the split halves need no
// extra zero-fill.

// One record's census contribution under the AoS null semantics: AoS skips
// (x|y)==0 and keys on x, so x!=0 keys on x; x==0 with y!=0 (impossible for
// scatter-written survivors; defensive only) keys 0 exactly like the AoS form.
__device__ __forceinline__ void p81_soa_census(u32 *arena, const u32 x, const u32 y)
{
    if (x != 0u)
        p81_ctr_increase(arena, (x & P81_EDGEMASK) >> P81_KEYSHIFT);
    else if (y != 0u)
        p81_ctr_increase(arena, 0);
}

// x-dense census over one image's live prefix: one uint4 load = 4 records' x
// (4 B/edge). 16-B loads are legal: every launch base and bucket stride on
// the SoA sites is 16-B divisible (caps 41,984/20,992, region split at
// B_bytes/2). The tail quad (fewer than 4 live records left, or a defensive
// x==0 probe) falls back to scalar loads; the y-half is only touched on the
// x==0 path. One block's worth (512 threads) per call.
__device__ __forceinline__ void p81_soa_census_img(u32 *arena, const u32 *gx,
    const u32 *gy, const int eib)
{
    const int n4 = (eib + 3) >> 2;
    const int nloop = (n4 + P81_CTHREADS - 1) / P81_CTHREADS;
    const uint4 *gx4 = (const uint4 *)gx;
    for (int l = 0; l < nloop; l++) {
        const int i4 = l * P81_CTHREADS + threadIdx.x;
        if (i4 >= n4) break;
        const int base = i4 * 4;
        if (base + 3 < eib) {
            const uint4 vx = __ldg(gx4 + i4);
            const u32 xs[4] = { vx.x, vx.y, vx.z, vx.w };
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (xs[k] != 0u)
                    p81_ctr_increase(arena, (xs[k] & P81_EDGEMASK) >> P81_KEYSHIFT);
                else if (gy[base + k] != 0u)   // defensive x==0 path
                    p81_ctr_increase(arena, 0);
            }
        } else {
            for (int k = 0; k < 4; k++) {
                const int idx = base + k;
                if (idx >= eib) break;
                p81_soa_census(arena, gx[idx], gy[idx]);
            }
        }
    }
}

// SoA scatter of one survivor (stored record is REVERSED (y, x)):
// x-array word gets y, y-array word gets x, two 4-B stores.
__device__ __forceinline__ void p81_soa_scatter(u32 *dstX, u32 *dstY,
    const int bktOutSize, const int b, const int slot, const u32 x, const u32 y)
{
    const size_t off = (size_t)b * (size_t)bktOutSize + (size_t)slot;
    dstX[off] = y;
    dstY[off] = x;
}

// W4 boundary converter (r2a/r2b sites): AoS uint2 input (the seed's A-space
// quarters), SoA output. Pass-1 reads are byte-identical to p81_RoundW4;
// pass-2 keeps the baseline per-edge atomicAdd claim and writes SoA.
extern "C" __global__ void p81_RoundW4_soa(const uint2 *source,
    u32 *dstX, u32 *dstY, const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int p2oracle)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int pairs = (eib + 1) / 2;
    const int nloop = (pairs + P81_CTHREADS) / P81_CTHREADS;
    const uint4 *src4 = (const uint4 *)(source + (size_t)group * (size_t)bktInSize);

    const int p0 = threadIdx.x;
    uint4 w0 = (p0 < pairs) ? __ldg(src4 + p0) : make_uint4(0u, 0u, 0u, 0u);

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = __ldg(src4 + p);
        if ((w.x | w.y) != 0u) p81_ctr_increase(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT);
        if ((w.z | w.w) != 0u) p81_ctr_increase(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT);
    }
    __syncthreads();

    for (int l = 0; l < nloop; l++) {
        const int p = l * P81_CTHREADS + threadIdx.x;
        if (p >= pairs) break;
        const uint4 w = p2oracle ? w0 : __ldg(src4 + p);
        // edge 2p
        if ((w.x | w.y) != 0u && p81_ctr_seen_twice(arena, (w.x & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.y & P81_BKTMASK4K);
            const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
            p81_soa_scatter(dstX, dstY, bktOutSize, b, slot, w.x, w.y);
        }
        // edge 2p+1
        if ((w.z | w.w) != 0u && p81_ctr_seen_twice(arena, (w.z & P81_EDGEMASK) >> P81_KEYSHIFT)) {
            const int b = (int)(w.w & P81_BKTMASK4K);
            const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
            p81_soa_scatter(dstX, dstY, bktOutSize, b, slot, w.z, w.w);
        }
    }

    if (zeroSrc && threadIdx.x == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// Fully-SoA warp-aggregated round (r1/r2/r3/trim sites): pass-1 census reads
// the dense x-array (uint4 = 4 records), pass-2 loads x and y per record,
// scatter writes SoA. The warp_bucket_slot claim is
// unchanged, every lane reaches the match/shuffle intrinsics converged with
// the sentinel bucket -1 exactly like p81_RoundWA. idx guards preserved.
extern "C" __global__ void p81_RoundWA_soa(const u32 *srcX, const u32 *srcY,
    u32 *dstX, u32 *dstY, const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    if (group < bktBegin || group >= bktEnd) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    p81_arena_zero(arena);
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const u32 *gx = srcX + (size_t)group * (size_t)bktInSize;
    const u32 *gy = srcY + (size_t)group * (size_t)bktInSize;

    // Pass 1: x-dense degree census (4 B/edge, uint4 loads).
    p81_soa_census_img(arena, gx, gy, eib);
    __syncthreads();

    // Pass 2: warp-aggregated bucket-slot claim, SoA scatter.
    const unsigned fullmask = 0xFFFFFFFFu;
    const int nloop = (eib + P81_CTHREADS) / P81_CTHREADS;
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P81_CTHREADS + tid;
        u32 x = 0u, y = 0u;
        bool alive = idx < eib;
        if (alive) {
            x = __ldg(gx + idx);
            y = __ldg(gy + idx);
            if ((x | y) == 0u) alive = false;
        }
        int bucket = -1;
        if (alive && p81_ctr_seen_twice(arena, (x & P81_EDGEMASK) >> P81_KEYSHIFT))
            bucket = (int)(y & P81_BKTMASK4K);

        const unsigned peers = __match_any_sync(fullmask, bucket);
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader && bucket >= 0)
            base = atomicAdd(destinationIndexes + bucket, __popc(peers));
        base = __shfl_sync(fullmask, base, leader);
        if (bucket < 0) continue;
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int slot = min(base + rank, bktOutSize - 1);
        p81_soa_scatter(dstX, dstY, bktOutSize, bucket, slot, x, y);
    }

    if (zeroSrc && tid == 0)
        ((int *)sourceIndexes)[group] = 0;
}

// SoA join (_J): census over the UNION of the two round-0
// images (x-dense per image), pass-2 filters and scatters from both sources
// into the single SoA destination with plain per-edge atomicAdd. zeroSrc
// zeroes both consumed counts.
extern "C" __global__ void p81_Round_J_soa(const u32 *srcAX, const u32 *srcAY,
    const u32 *srcBX, const u32 *srcBY, u32 *dstX, u32 *dstY,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc)
{
    __shared__ u32 arena[P81_ARENA_WORDS];
    const int group = blockIdx.x;
    p81_arena_zero(arena);
    __syncthreads();

    const int eibA = min(sourceIndexes[group], bktInSize);
    const int eibB = min(sourceIndexes[group + 4096], bktInSize);
    const u32 *ax = srcAX + (size_t)group * (size_t)bktInSize;
    const u32 *ay = srcAY + (size_t)group * (size_t)bktInSize;
    const u32 *bx = srcBX + (size_t)group * (size_t)bktInSize;
    const u32 *by = srcBY + (size_t)group * (size_t)bktInSize;

    // Pass 1 over both images into the shared arena (x-dense).
    p81_soa_census_img(arena, ax, ay, eibA);
    p81_soa_census_img(arena, bx, by, eibB);
    __syncthreads();

    // Pass 2 from both sources into the single SoA destination.
    const int nloopA = (eibA + P81_CTHREADS) / P81_CTHREADS;
    for (int l = 0; l < nloopA; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibA) break;
        const u32 x = __ldg(ax + idx), y = __ldg(ay + idx);
        if ((x | y) == 0u) continue;
        if (!p81_ctr_seen_twice(arena, (x & P81_EDGEMASK) >> P81_KEYSHIFT)) continue;
        const int b = (int)(y & P81_BKTMASK4K);
        const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
        p81_soa_scatter(dstX, dstY, bktOutSize, b, slot, x, y);
    }
    const int nloopB = (eibB + P81_CTHREADS) / P81_CTHREADS;
    for (int l = 0; l < nloopB; l++) {
        const int idx = l * P81_CTHREADS + threadIdx.x;
        if (idx >= eibB) break;
        const u32 x = __ldg(bx + idx), y = __ldg(by + idx);
        if ((x | y) == 0u) continue;
        if (!p81_ctr_seen_twice(arena, (x & P81_EDGEMASK) >> P81_KEYSHIFT)) continue;
        const int b = (int)(y & P81_BKTMASK4K);
        const int slot = min(atomicAdd(destinationIndexes + b, 1), bktOutSize - 1);
        p81_soa_scatter(dstX, dstY, bktOutSize, b, slot, x, y);
    }

    if (zeroSrc && threadIdx.x == 0) {
        ((int *)sourceIndexes)[group] = 0;
        ((int *)sourceIndexes)[group + 4096] = 0;
    }
}

// SoA final compaction: reads the LAST round's SoA image at the hardcoded
// trim-stage stride, emits the contiguous AoS uint2 prefix the finder /
// readback contract requires (uint2.x = x-array word, uint2.y = y-array
// word, the same (first, second) the AoS tail copied verbatim).
extern "C" __global__ void p81_Tail_soa(const u32 *srcX, const u32 *srcY,
    uint2 *destination, const int *sourceIndexes, int *destinationIndexes)
{
    __shared__ int s_dest;
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int myEdges = sourceIndexes[group];
    if (tid == 0)
        s_dest = atomicAdd(destinationIndexes, myEdges);
    __syncthreads();
    const int destIdx = s_dest;
    if (tid < myEdges) {
        const size_t src = (size_t)group * (size_t)P81_TAIL_STRIDE + (size_t)tid;
        destination[(size_t)destIdx + (size_t)tid] = make_uint2(srcX[src], srcY[src]);
    }
}

// =========================================================================
// Stage-boundary parity instrumentation (C29_TRIM_PARITY_DUMP=1)
// =========================================================================

// Canonical digest: per bucket b, over the used prefix
// min(counts[b], bktCap): out[2*b] = SUM, out[2*b+1] = XOR of the packed
// u64 edge words. Order-independent, matches count arrays exactly and
// multiset digests exactly wherever no clamp fired (loss-class otherwise).
extern "C" __global__ void p81_Digest(const u64 *data, const int *counts, u64 *out,
    const int bktCap)
{
    const int b = blockIdx.x;
    const int n = min(counts[b], bktCap);
    const u64 *base = data + (size_t)b * (size_t)bktCap;
    u64 sum = 0, xr = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const u64 w = base[i];
        sum += w;
        xr ^= w;
    }
    __shared__ u64 s_sum[32], s_xor[32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        xr ^= __shfl_down_sync(0xFFFFFFFFu, xr, off);
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { s_sum[warp] = sum; s_xor[warp] = xr; }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (int)((blockDim.x + 31) >> 5);
        u64 ts = 0, tx = 0;
        for (int w = 0; w < nw; w++) { ts += s_sum[w]; tx ^= s_xor[w]; }
        out[2 * (size_t)b] = ts;
        out[2 * (size_t)b + 1] = tx;
    }
}

// Host-side record emitter. Gated on C29_TRIM_PARITY_DUMP (unset/empty =
// no-op). Arm-independent, so record streams can be diffed across
// binaries. Main-thread only
// (launch_trim); the static scratch is not shared with the RecoveryWorker.
void p81_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *data0, const unsigned *counts0, int nbkts0,
    const void *data1, const unsigned *counts1, int nbkts1)
{
    static const bool on = [] {
        const char *e = getenv("C29_TRIM_PARITY_DUMP");
        return e && *e;
    }();
    if (!on) return;
    const int n = nbkts0 + nbkts1;
    if (n <= 0 || n > P81_MAX_BKTS_DUMP) return;

    static u64 *d_out = nullptr;         // 2 u64 per bucket
    static unsigned *h_cnt = nullptr;    // raw count array
    static u64 *h_out = nullptr;         // per-bucket sum/xor
    if (!d_out) {
        if (cudaMalloc(&d_out, (size_t)P81_MAX_BKTS_DUMP * 2 * sizeof(u64)) != cudaSuccess) {
            d_out = nullptr;
            fprintf(stderr, "[p81parity] digest scratch alloc failed; dumping disabled\n");
            return;
        }
        h_cnt = (unsigned *)malloc((size_t)P81_MAX_BKTS_DUMP * sizeof(unsigned));
        h_out = (u64 *)malloc((size_t)P81_MAX_BKTS_DUMP * 2 * sizeof(u64));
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
    // Stream-ordered partial sync: waits exactly the kernels enqueued before
    // this boundary (same discipline as the surv_read instrument).
    cudaStreamSynchronize(stream);

    const int orig = 1;   // clean-room p81 trim arm (only implementation)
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

// SoA variant of the canonical digest for the C29_SOA=1
// arm, packs each split record back into the same u64 word the AoS digest
// saw ((uint2 little-endian): low 32 = x-array word, high 32 = y-array
// word), so the p81parity records diff record-for-record across arms.
__global__ void p81_Digest_soa(const u32 *dataX, const u32 *dataY,
    const int *counts, u64 *out, const int bktCap)
{
    const int b = blockIdx.x;
    const int n = min(counts[b], bktCap);
    const u32 *baseX = dataX + (size_t)b * (size_t)bktCap;
    const u32 *baseY = dataY + (size_t)b * (size_t)bktCap;
    u64 sum = 0, xr = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const u64 w = (u64)baseX[i] | ((u64)baseY[i] << 32);
        sum += w;
        xr ^= w;
    }
    __shared__ u64 s_sum[32], s_xor[32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        xr ^= __shfl_down_sync(0xFFFFFFFFu, xr, off);
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { s_sum[warp] = sum; s_xor[warp] = xr; }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nw = (int)((blockDim.x + 31) >> 5);
        u64 ts = 0, tx = 0;
        for (int w = 0; w < nw; w++) { ts += s_sum[w]; tx ^= s_xor[w]; }
        out[2 * (size_t)b] = ts;
        out[2 * (size_t)b + 1] = tx;
    }
}

// C29_TRIM_PARITY_DUMP emitter for the SoA arm, same JSON record
// shape as p81_parity_dump (counts + per-bucket SUM/XOR over the packed u64
// words), but each data segment is a split (x-array, y-array) pair.
void p81_parity_dump_soa(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *dataX0, const void *dataY0, const unsigned *counts0, int nbkts0,
    const void *dataX1, const void *dataY1, const unsigned *counts1, int nbkts1)
{
    static const bool on = [] {
        const char *e = getenv("C29_TRIM_PARITY_DUMP");
        return e && *e;
    }();
    if (!on) return;
    const int n = nbkts0 + nbkts1;
    if (n <= 0 || n > P81_MAX_BKTS_DUMP) return;

    static u64 *d_out = nullptr;
    static unsigned *h_cnt = nullptr;
    static u64 *h_out = nullptr;
    if (!d_out) {
        if (cudaMalloc(&d_out, (size_t)P81_MAX_BKTS_DUMP * 2 * sizeof(u64)) != cudaSuccess) {
            d_out = nullptr;
            fprintf(stderr, "[p81parity] SoA digest scratch alloc failed; dumping disabled\n");
            return;
        }
        h_cnt = (unsigned *)malloc((size_t)P81_MAX_BKTS_DUMP * sizeof(unsigned));
        h_out = (u64 *)malloc((size_t)P81_MAX_BKTS_DUMP * 2 * sizeof(u64));
        if (!h_cnt || !h_out) return;
    }

    if (nbkts0 > 0)
        p81_Digest_soa<<<nbkts0, 256, 0, stream>>>((const u32 *)dataX0, (const u32 *)dataY0,
                                                    (const int *)counts0, d_out, (int)bktCap);
    if (nbkts1 > 0)
        p81_Digest_soa<<<nbkts1, 256, 0, stream>>>((const u32 *)dataX1, (const u32 *)dataY1,
                                                    (const int *)counts1,
                                                    d_out + 2 * (size_t)nbkts0, (int)bktCap);
    if (nbkts0 > 0)
        cudaMemcpyAsync(h_cnt, counts0, (size_t)nbkts0 * sizeof(unsigned),
                         cudaMemcpyDeviceToHost, stream);
    if (nbkts1 > 0)
        cudaMemcpyAsync(h_cnt + nbkts0, counts1, (size_t)nbkts1 * sizeof(unsigned),
                        cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out, d_out, (size_t)n * 2 * sizeof(u64), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const int orig = 1;   // clean-room p81 trim arm (only implementation)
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
