// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier-Identifier: BSD-3-Clause
// p84_zarr.cu: zarr/yarr 8->6 B split-payload rounds restructure.

//
// Clean-room, p81 house style: the round semantics are p81_RoundWA's,
// transcribed from solver/p81/p81_trim.cu (the default arm) with only
// the record encoding changed (8-B uint2 -> 6-B w/h split, layout in
// p84_zarr.h). The 6-B payload split is the p83-proven encoding
// (solver/p83/p83_rounds.cu, cross-arm canonical, byte-identical) minus
// the carried-key LIVE-bit machinery: p84 records stay fully explicit and
// the null convention is exactly representable without a flag bit.

//
// Semantics contract vs the 8-B production arm (p81_RoundWA): the parity
// gate is BYTE-IDENTICAL survivor multisets at every stage boundary:
//   - census key (x & EDGEMASK) >> 12 (17-bit, exact in-bucket;
//     one CTA owns the whole source bucket, load-bearing invariant)
//   - null test (x|y)==0 == (w|h)==0 && group==0
//   - filter seen-twice, reversal (y, x), dest bucket y & 4095
//   - counts accumulate past cap; slot clamp min(., bktOut-1) (normative
//     loss class, identical to WA wherever the clamp does not fire)
//   - zeroSrc (C29_SELFZERO) count zeroing, identical.
// Every launch site in the driver is cudaGetLastError-checked.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#include "p84_zarr.h"

// ---- census arena primitives (p81 / p83, verbatim semantics) ----------
// key is the 17-bit census key: word = key >> 5, bit = key & 31;
// low half = "seen once", high half (offset +4096) = "seen >= 2".

__device__ __forceinline__ void p84_ctr_increase(u32 *arena, const u32 key)
{
    const u32 mask = 1u << (key & 31u);
    const u32 word = key >> 5;
    const u32 old = atomicOr(&arena[word], mask) & mask;
    if (old != 0u)
        atomicOr(&arena[word + 4096u], mask);
}

__device__ __forceinline__ bool p84_ctr_seen_twice(const u32 *arena, const u32 key)
{
    return (arena[(key >> 5) + 4096u] & (1u << (key & 31u))) != 0u;
}

// The carried 17-bit key from the 6-B split record (p84_zarr.h layout).
__device__ __forceinline__ u32 p84_key(const u32 w, const u16 h)
{
    return ((w >> 29) << 14) | ((u32)h & 0x3FFFu);
}

// =========================================================================
// p84_RoundWA8to6: the r1 boundary converter (8-B image -> 6-B set)
// =========================================================================
// p81_RoundWA verbatim on the source side (full 8-B reads, (x|y)==0 null skip,
// 17-bit census over the CTA's whole bucket), warp_bucket_slot scatter; the
// survivor (y, x) is emitted in the 6-B split encoding into the destination
// set at the FIXED P84_ROWSTRIDE row stride (slot clamp at bktOutSize-1).
extern "C" __global__ void __launch_bounds__(P84_TPB)
p84_RoundWA8to6(const uint2 * __restrict__ source,
    uint32_t * __restrict__ dstW, uint16_t * __restrict__ dstH,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc)
{
    __shared__ u32 arena[P84_ARENA_WORDS];
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    // Arena zero: 8192/512 = 16 stores per thread.
#pragma unroll
    for (int k = 0; k < P84_ARENA_WORDS / P84_TPB; k++)
        arena[tid + k * P84_TPB] = 0;
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int nloop = (eib + P84_TPB - 1) / P84_TPB;
    const uint2 *src = source + (size_t)group * (size_t)bktInSize;

    // Pass 1: degree census (identical to p81_RoundWA).
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P84_TPB + tid;
        uint2 e = make_uint2(0u, 0u);
        if (idx < eib) e = __ldg(src + idx);
        if ((e.x | e.y) != 0u)
            p84_ctr_increase(arena, (e.x & P84_EDGEMASK) >> P84_KEYSHIFT);
    }
    __syncthreads();

    // Pass 2: warp-aggregated bucket-slot claim (p81 WA), 6-B emit.
    const unsigned fullmask = 0xFFFFFFFFu;
    for (int l = 0; l < nloop; l++) {
        const int idx = l * P84_TPB + tid;
        uint2 e = make_uint2(0u, 0u);
        bool alive = idx < eib;
        if (alive) { e = __ldg(src + idx); if ((e.x | e.y) == 0u) alive = false; }
        int bucket = -1;
        if (alive && p84_ctr_seen_twice(arena, (e.x & P84_EDGEMASK) >> P84_KEYSHIFT))
            bucket = (int)(e.y & P84_BKTMASK);

        const unsigned peers = __match_any_sync(fullmask, bucket);
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader && bucket >= 0)
            base = atomicAdd(destinationIndexes + bucket, __popc(peers));
        base = __shfl_sync(fullmask, base, leader);
        if (bucket < 0) continue;
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int slot = min(base + rank, bktOutSize - 1);
        // survivor record (first, second) = (e.y, e.x); 6-B split, w/h fields:
        //   key' = e.y >> 12, second' = e.x
        const u32 s = e.x & P84_EDGEMASK;
        dstW[(size_t)bucket * (size_t)P84_ROWSTRIDE + slot] =
            s | ((e.y >> 26) << 29);
        dstH[(size_t)bucket * (size_t)P84_ROWSTRIDE + slot] =
            (u16)((e.y >> P84_KEYSHIFT) & 0x3FFFu);
    }

    if (zeroSrc && tid == 0)
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO
}

// =========================================================================
// p84_RoundWA6B: the 6-B round (r2 / r3 / trim)
// =========================================================================
extern "C" __global__ void __launch_bounds__(P84_TPB)
p84_RoundWA6B(const uint32_t * __restrict__ srcW, const uint16_t * __restrict__ srcH,
    uint32_t * __restrict__ dstW, uint16_t * __restrict__ dstH,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc)
{
    __shared__ u32 arena[P84_ARENA_WORDS];
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
#pragma unroll
    for (int k = 0; k < P84_ARENA_WORDS / P84_TPB; k++)
        arena[tid + k * P84_TPB] = 0;
    __syncthreads();

    const int eib = min(sourceIndexes[group], bktInSize);
    const int nloop = (eib + P84_TPB - 1) / P84_TPB;
    const u32 *swb = srcW + (size_t)group * (size_t)P84_ROWSTRIDE;
    const u16 *shb = srcH + (size_t)group * (size_t)P84_ROWSTRIDE;

    // Pass 1: degree census. Null test (w|h)==0 && group==0 == the 8-B
    // (x|y)==0 (x==0 forces bucket 0 and key 0). For
    // group != 0 every live-slot record is non-null by construction, but the
    // test is kept in the p81 verbatim form (dead defense stays dead).
    for (int l = 0; l < nloop; l++) {
        const int i = l * P84_TPB + tid;
        if (i >= eib) continue;   // out-of-range threads must not census-mark
        u32 w = __ldg(swb + i); u16 h = __ldg(shb + i);
        if ((group == 0) && ((w | h) == 0u)) continue;   // null record
        p84_ctr_increase(arena, p84_key(w, h));
    }
    __syncthreads();

    // Pass 2: warp-aggregated bucket-slot claim (p81 WA), 6-B emit.
    const unsigned fullmask = 0xFFFFFFFFu;
    for (int l = 0; l < nloop; l++) {
        const int i = l * P84_TPB + tid;
        u32 w = 0u; u16 h = 0u;
        bool alive = i < eib;
        if (alive) { w = __ldg(swb + i); h = __ldg(shb + i);
                     if (group == 0 && (w | h) == 0u) alive = false; }
        int bucket = -1;
        if (alive && p84_ctr_seen_twice(arena, p84_key(w, h)))
            bucket = (int)(w & P84_BKTMASK);

        const unsigned peers = __match_any_sync(fullmask, bucket);
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader && bucket >= 0)
            base = atomicAdd(destinationIndexes + bucket, __popc(peers));
        base = __shfl_sync(fullmask, base, leader);
        if (bucket < 0) continue;
        const int rank = __popc(peers & ((1u << lane) - 1u));
        const int slot = min(base + rank, bktOutSize - 1);
        // survivor record (first, second) = (second, first); key' = second>>12:
        const u32 s = w & P84_EDGEMASK;         // old second -> new first
        const u32 f = (p84_key(w, h) << P84_KEYSHIFT) | (u32)group;  // old first
        dstW[(size_t)bucket * (size_t)P84_ROWSTRIDE + slot] =
            f | ((s >> 26) << 29);
        dstH[(size_t)bucket * (size_t)P84_ROWSTRIDE + slot] =
            (u16)((s >> P84_KEYSHIFT) & 0x3FFFu);
    }

    if (zeroSrc && tid == 0)
        ((int *)sourceIndexes)[group] = 0;   // C29_SELFZERO
}

// =========================================================================
// p84_Tail6B: fused 6-B read + 8-B reconstruction tail (p81_Tail semantics)
// =========================================================================
// Launch 4096 x 1024 (the TPB is the copy clamp, normative).
// Reads the live 6-B set at the fixed P84_ROWSTRIDE; writes full-endpoint
// uint2 records to the contiguous destination prefix (the walk/readback
// contract, the tail/walk never sees fragments). Count semantics verbatim:
// myEdges is not clamped on read (clamped scatter built it), the running
// prefix accumulates the FULL myEdges, destinationIndexes[0] is the total.
extern "C" __global__ void __launch_bounds__(1024)
p84_Tail6B(const uint32_t * __restrict__ srcW, const uint16_t * __restrict__ srcH,
    uint2 * __restrict__ destination,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes)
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
        const u32 w = __ldg(srcW + (size_t)group * (size_t)P84_ROWSTRIDE + tid);
        const u16 h = __ldg(srcH + (size_t)group * (size_t)P84_ROWSTRIDE + tid);
        const u32 x = (p84_key(w, h) << P84_KEYSHIFT) | (u32)group;
        destination[(size_t)destIdx + (size_t)tid] = make_uint2(x, w & P84_EDGEMASK);
    }
}

// =========================================================================
// p84_Digest6B: canonical SUM/XOR over the 6-B image (p81_Digest semantics)
// =========================================================================
__global__ void p84_Digest6B(const uint32_t *words, const uint16_t *halves,
    const int *counts, u64 *out, const int bktCap)
{
    const int b = blockIdx.x;
    const int n = min(counts[b], bktCap);
    const u32 *wb = words + (size_t)b * (size_t)P84_ROWSTRIDE;
    const u16 *hb = halves + (size_t)b * (size_t)P84_ROWSTRIDE;
    u64 sum = 0, xr = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const u32 w = wb[i];
        const u16 h = hb[i];
        u64 rec = 0;
        // null (b==0 && w==0 && h==0) reconstructs to rec == 0 exactly.
        if (!((b == 0) && ((w | h) == 0u))) {
            const u32 f = (p84_key(w, h) << P84_KEYSHIFT) | (u32)b;
            rec = (u64)f | ((u64)(w & P84_EDGEMASK) << 32);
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
// p84_parity_dump: per-stage boundary records for the 6-B sets
// =========================================================================
// Prints the same {"type":"p81parity",...} JSON record as p81_parity_dump
// ("orig":1 is the 8-B production arm's default value, so the canonical lines
// compare byte-for-byte across arms). No-op unless C29_TRIM_PARITY_DUMP is
// set. Main-thread only.

void p84_parity_dump(cudaStream_t stream, unsigned long long nonce,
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
            fprintf(stderr, "[p84parity] digest scratch alloc failed; dumping disabled\n");
            return;
        }
        h_cnt = (unsigned *)malloc((size_t)8192 * sizeof(unsigned));
        h_out = (u64 *)malloc((size_t)8192 * 2 * sizeof(u64));
        if (!h_cnt || !h_out) return;
    }

    p84_Digest6B<<<nbkts, 256, 0, stream>>>(words, halves, (const int *)counts,
                                            d_out, (int)bktCap);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "[p84parity] digest launch failed: %s\n", cudaGetErrorString(e));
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
