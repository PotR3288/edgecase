// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p83_rounds.cu: exact-granularity 6-B split-array carried-key rounds.
//
// Clean-room re-derivation in the p81 house style: built from our own
// mechanism and SASS decode notes (measurement, allowed to read; nothing
// copied) plus the p81 rounds semantics (solver/p81/p81_trim.cu). The
// aliased granularities of the decoded schedule build false cores and
// stall permanently; only the survivor-set-identical EXACT
// reparameterization is implemented here.
//
// Resolutions of the inference points in the decoded schedule:
//   fragment->endpoint: f = (Kf << 12) | bucket (29 bits, lossless);
//     the tail reconstructs FULL endpoints, the oracle/proof format never
//     sees fragments.
//   slice->CTA rule: one CTA per source bucket (grid 4096). The only
//     rule that preserves exact verdicts: any census split breaks
//     survivor identity (verified in the shard experiment). The decoded
//     schedule's own rule stays decode-under-determined (colocation
//     finding) and is moot at exact granularity (order-free verdicts).
//   round count/order/kill-flag early-exit: the B=15 schedule verbatim
//     (fixed ntrims + alternating reversal, driven by the existing host
//     loop); the 2 flag bits are the LIVE/null encoding, no early-exit.
//   dense_capacity=4096 is not used; the per-bucket caps
//     (DUCK_EDGES_B/2, /4) + the NORMATIVE scatter clamp stay; the
//     decoded schedule's global overflow flag is its dense-head guard
//     and has no analog here.
//   colocation sub-checks: destination slot assignment is a pure function
//     of the edge's own fields (no re-route term); the reservation base in
//     the decoded trim is CTAID-derived (S2R SR_CTAID.X -> reservation index),
//     the overflow path sets a flag, no re-route/drop.
//
// Semantics contract vs the 8-B production arm (p81_RoundWA): the parity
// gate is BYTE-IDENTICAL survivor multisets at every stage boundary:
//   - census key (x & EDGEMASK) >> 12  == Kf (17-bit, exact in-bucket)
//   - null test (x|y)==0               == LIVE bit clear
//   - filter seen-twice, reversal (y, x), dest bucket y & 4095
//   - counts accumulate past cap; slot clamp min(., bktOut-1) (normative
//     loss class, identical to WA wherever the clamp does not fire)
//   - zeroSrc (C29_SELFZERO) count zeroing, identical.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "p83_rounds.h"

// u32/u16/u64 come from solver/c29_shared.h via p83_rounds.h.

// ---- census arena primitives (p81 semantics, verbatim) --------------------
// key is the 17-bit exact verdict key Kf: word = key >> 5, bit = key & 31;
// low half = "seen once", high half (offset +4096) = "seen >= 2".

__device__ __forceinline__ void p83_ctr_increase(u32 *arena, const u32 key)
{
    const u32 mask = 1u << (key & 31u);
    const u32 word = key >> 5;
    const u32 old = atomicOr(&arena[word], mask) & mask;
    if (old != 0u)
        atomicOr(&arena[word + 4096u], mask);
}

__device__ __forceinline__ bool p83_ctr_seen_twice(const u32 *arena, const u32 key)
{
    return (arena[(key >> 5) + 4096u] & (1u << (key & 31u))) != 0u;
}

// The carried 17-bit key from the split record.
__device__ __forceinline__ u32 p83_key(const u32 w, const u16 h)
{
    return ((w >> 29) << 14) | ((u32)h & 0x3FFFu);
}

// =========================================================================
// p83_Adapt6B: 8-B uint2 -> 6-B split adapter (1:1 slot map, counts intact)
// =========================================================================
// Record (x, y) in bucket b (b == x & 4095, the join/RoundToA invariant):
//   word = y | ((x >> 26) << 29)          // second endpoint + Kf top 3 bits
//   half = ((x >> 12) & 0x3FFF) | LIVE    // Kf low 14 bits + live flag
// Null records ((x|y)==0) map to (0, 0), live clear.
extern "C" __global__ void p83_Adapt6B(const uint2 *src, u32 *dstW, u16 *dstH,
    const int *sidx, const int bktCap)
{
    const int group = blockIdx.x;
    const int eib = min(sidx[group], bktCap);
    const uint2 *sb = src + (size_t)group * (size_t)bktCap;
    u32 *wb = dstW + (size_t)group * (size_t)bktCap;
    u16 *hb = dstH + (size_t)group * (size_t)bktCap;
    for (int i = threadIdx.x; i < eib; i += P83_TPB) {
        const uint2 e = __ldg(sb + i);
        if ((e.x | e.y) == 0u) {
            wb[i] = 0u;
            hb[i] = 0u;
        } else {
            wb[i] = (e.y & P83_EDGEMASK) | ((e.x >> 26) << 29);
            hb[i] = (u16)(((e.x >> P83_KEYSHIFT) & 0x3FFFu) | P83_LIVE);
        }
    }
}

// =========================================================================
// p83_Round6B: the carried-key round (both scatter modes)
// =========================================================================
extern "C" __global__ void __launch_bounds__(P83_TPB)
p83_Round6B(const u32 *srcW, const u16 *srcH, u32 *dstW, u16 *dstH,
    const int *sidx, int *didx,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int mode)
{
    // smem arena: census banks (8192 u32 = 32 KB), the only static smem the
    // kernel declares. The destination histogram OVERLAYS the arena's
    // "seen once" bank (low 4096 words = 16 KB = exactly P83_NBKTS u32):
    // pass 2a/2b read verdicts only from the high bank (p83_ctr_seen_twice,
    // offset +4096), so the low bank is dead the moment the census barrier
    // lifts, and both modes get the 16 KB back. 32 KB total static smem ->
    // 3 CTAs/SM on sm_86 (102400 B/SM) instead of 2 at 48 KB.
    __shared__ u32 arena[P83_ARENA_WORDS];
    const int group = blockIdx.x;
    const int tid = threadIdx.x;

    // Arena zero: 8192/512 = 16 stores per thread.
    // (hist, i.e. the low bank, is zeroed after the census, see below.)
#pragma unroll
    for (int k = 0; k < P83_ARENA_WORDS / P83_TPB; k++)
        arena[tid + k * P83_TPB] = 0;
    __syncthreads();

    const int eib = min(sidx[group], bktInSize);
    const int nloop = (eib + P83_TPB - 1) / P83_TPB;
    const u32 *swb = srcW + (size_t)group * (size_t)bktInSize;
    const u16 *shb = srcH + (size_t)group * (size_t)bktInSize;

    // Pass 1: exact degree census over the CTA's WHOLE source bucket
    // (the design invariant: one CTA owns the full bucket, so the
    // 17-bit verdict equals the endpoint's full graph degree).
    for (int l = 0; l < nloop; l++) {
        const int i = l * P83_TPB + tid;
        u32 w = 0u; u16 h = 0u;
        if (i < eib) { w = __ldg(swb + i); h = __ldg(shb + i); }
        if (h & P83_LIVE)
            p83_ctr_increase(arena, p83_key(w, h));
    }
    __syncthreads();

    // The census is complete: the low bank is dead (verdicts live in the high
    // bank only), so hist mode overlays its destination histogram on it. The
    // barrier above orders every census write before this zeroing.
    u32 *const hist = arena;   // low 4096 words, the overlay
    if (mode == P83_MODE_HIST) {
#pragma unroll
        for (int k = 0; k < P83_NBKTS / P83_TPB; k++)
            hist[tid + k * P83_TPB] = 0;
        __syncthreads();
    }

    if (mode != P83_MODE_HIST) {
        // ---- WA scatter (production p81_RoundWA form, verbatim shape) ----
        const int lane = tid & 31;
        const unsigned fullmask = 0xFFFFFFFFu;
        for (int l = 0; l < nloop; l++) {
            const int i = l * P83_TPB + tid;
            u32 w = 0u; u16 h = 0u;
            bool alive = i < eib;
            if (alive) { w = __ldg(swb + i); h = __ldg(shb + i); if (!(h & P83_LIVE)) alive = false; }
            int bucket = -1;
            if (alive && p83_ctr_seen_twice(arena, p83_key(w, h)))
                bucket = (int)(w & P83_BKTMASK);
            const unsigned peers = __match_any_sync(fullmask, bucket);
            const int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == leader && bucket >= 0)
                base = atomicAdd(didx + bucket, __popc(peers));
            base = __shfl_sync(fullmask, base, leader);
            if (bucket < 0) continue;
            const int rank = __popc(peers & ((1u << lane) - 1u));
            const int slot = min(base + rank, bktOutSize - 1);
            // survivor record: first' = s = w & EDGEMASK, second' = f
            const u32 s = w & P83_EDGEMASK;
            const u32 f = (p83_key(w, h) << P83_KEYSHIFT) | (u32)group;
            dstW[(size_t)bucket * (size_t)bktOutSize + slot] =
                f | ((s >> 26) << 29);
            dstH[(size_t)bucket * (size_t)bktOutSize + slot] =
                (u16)(((s >> P83_KEYSHIFT) & 0x3FFFu) | P83_LIVE);
        }
    } else {
        // ---- hist scatter (CTA x sub-bucket shape) -------------------------
        // Pass 2a: filter + per-destination histogram (smem ATOMS.ADD).
        for (int l = 0; l < nloop; l++) {
            const int i = l * P83_TPB + tid;
            u32 w = 0u; u16 h = 0u;
            if (i < eib) { w = __ldg(swb + i); h = __ldg(shb + i); }
            if ((h & P83_LIVE) && p83_ctr_seen_twice(arena, p83_key(w, h)))
                atomicAdd(&hist[w & P83_BKTMASK], 1u);
        }
        __syncthreads();
        // Reservation: ONE global ATOMG per CTA per NON-EMPTY destination
        // bucket (edge-count-independent, the decoded schedule's win).
        // Each hist[d] is then RE-BASED to the CTA's reservation base, so the
        // same word serves as the running fill counter in pass 2b: the first
        // edge to atomicAdd(&hist[d],1) gets exactly base[d] = the old
        // slot base + 0, the n-th gets base[d] + n. (bases and counters were
        // two arrays before; one suffices, c == 0 buckets are never touched
        // by pass 2b, since it processes exactly the records pass 2a counted.)
        for (int d = tid; d < P83_NBKTS; d += P83_TPB) {
            const u32 c = hist[d];
            if (c != 0u)
                hist[d] = (u32)atomicAdd(didx + d, (int)c);
        }
        __syncthreads();
        // Pass 2b: rank within the CTA's reservation, clamped scatter
        // (normative loss class, identical to WA wherever no clamp fires).
        for (int l = 0; l < nloop; l++) {
            const int i = l * P83_TPB + tid;
            u32 w = 0u; u16 h = 0u;
            if (i < eib) { w = __ldg(swb + i); h = __ldg(shb + i); }
            if (!((h & P83_LIVE) && p83_ctr_seen_twice(arena, p83_key(w, h))))
                continue;
            const int d = (int)(w & P83_BKTMASK);
            const u32 rank = atomicAdd(&hist[d], 1u);
            const int slot = min((int)rank, bktOutSize - 1);
            const u32 s = w & P83_EDGEMASK;
            const u32 f = (p83_key(w, h) << P83_KEYSHIFT) | (u32)group;
            dstW[(size_t)d * (size_t)bktOutSize + slot] = f | ((s >> 26) << 29);
            dstH[(size_t)d * (size_t)bktOutSize + slot] =
                (u16)(((s >> P83_KEYSHIFT) & 0x3FFFu) | P83_LIVE);
        }
    }

    if (zeroSrc && tid == 0)
        ((int *)sidx)[group] = 0;   // C29_SELFZERO
}

// =========================================================================
// p83_Recon8B: 6-B -> 8-B full-endpoint reconstruction before p81_Tail
// =========================================================================
extern "C" __global__ void p83_Recon8B(const u32 *srcW, const u16 *srcH,
    uint2 *dst, const int *sidx, const int bktCap)
{
    const int group = blockIdx.x;
    const int eib = min(sidx[group], bktCap);
    const u32 *wb = srcW + (size_t)group * (size_t)bktCap;
    const u16 *hb = srcH + (size_t)group * (size_t)bktCap;
    uint2 *db = dst + (size_t)group * (size_t)bktCap;
    for (int i = threadIdx.x; i < eib; i += P83_TPB) {
        const u32 w = __ldg(wb + i);
        const u16 h = __ldg(hb + i);
        if (!(h & P83_LIVE)) {
            db[i] = make_uint2(0u, 0u);   // the 8-B null encoding
        } else {
            const u32 f = (p83_key(w, h) << P83_KEYSHIFT) | (u32)group;
            db[i] = make_uint2(f, w & P83_EDGEMASK);
        }
    }
}

// =========================================================================
// p83_Digest6B: canonical SUM/XOR over the 6-B image (p81_Digest semantics)
// =========================================================================
__global__ void p83_Digest6B(const u32 *words, const u16 *halves,
    const int *counts, u64 *out, const int bktCap)
{
    const int b = blockIdx.x;
    const int n = min(counts[b], bktCap);
    const u32 *wb = words + (size_t)b * (size_t)bktCap;
    const u16 *hb = halves + (size_t)b * (size_t)bktCap;
    u64 sum = 0, xr = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const u32 w = wb[i];
        const u16 h = hb[i];
        u64 rec = 0;
        if (h & P83_LIVE) {
            const u32 f = (p83_key(w, h) << P83_KEYSHIFT) | (u32)b;
            rec = (u64)f | ((u64)(w & P83_EDGEMASK) << 32);
        }
        sum += rec;
        xr ^= rec;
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

// =========================================================================
// p83_parity_dump: per-stage boundary records for the 6-B images
// =========================================================================
// Prints the same {"type":"p81parity",...} JSON record as p81_parity_dump
// ("orig":1 is the 8-B production arm's default value, so the
// canonical lines compare byte-for-byte across arms). No-op unless
// C29_TRIM_PARITY_DUMP is set. Main-thread only.

void p83_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const uint32_t *words, const uint16_t *halves, const unsigned *counts,
    int nbkts)
{
    static const bool on = [] {
        const char *e = getenv("C29_TRIM_PARITY_DUMP");
        return e && *e;
    }();
    if (!on) return;
    if (nbkts <= 0 || nbkts > 8192) return;

    static u64 *d_out = nullptr;
    static unsigned *h_cnt = nullptr;
    static u64 *h_out = nullptr;
    if (!d_out) {
        if (cudaMalloc(&d_out, (size_t)8192 * 2 * sizeof(u64)) != cudaSuccess) {
            d_out = nullptr;
            fprintf(stderr, "[p83parity] digest scratch alloc failed; dumping disabled\n");
            return;
        }
        h_cnt = (unsigned *)malloc((size_t)8192 * sizeof(unsigned));
        h_out = (u64 *)malloc((size_t)8192 * 2 * sizeof(u64));
        if (!h_cnt || !h_out) return;
    }

    p83_Digest6B<<<nbkts, 256, 0, stream>>>(words, halves, (const int *)counts,
                                            d_out, (int)bktCap);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "[p83parity] digest launch failed: %s\n", cudaGetErrorString(e));
        return;
    }
    cudaMemcpyAsync(h_cnt, counts, (size_t)nbkts * sizeof(unsigned),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out, d_out, (size_t)nbkts * 2 * sizeof(u64),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);   // stream-ordered partial sync (p81 form)

    printf("{\"type\":\"p81parity\",\"nonce\":%llu,\"stage\":\"%s\",\"cap\":%u,"
           "\"nbkts\":%d,\"orig\":1,\"cnt\":[",
           nonce, stage, bktCap, nbkts);
    for (int i = 0; i < nbkts; i++) printf("%u%s", h_cnt[i], i + 1 < nbkts ? "," : "");
    printf("],\"sum\":[");
    for (int i = 0; i < nbkts; i++) printf("%llu%s", (unsigned long long)h_out[2 * i], i + 1 < nbkts ? "," : "");
    printf("],\"xor\":[");
    for (int i = 0; i < nbkts; i++) printf("%llu%s", (unsigned long long)h_out[2 * i + 1], i + 1 < nbkts ? "," : "");
    printf("]}\n");
    fflush(stdout);
}
