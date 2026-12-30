// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier-Identifier: BSD-3-Clause
// p84_zarr.h: zarr/yarr 8->6 B split-payload rounds restructure. Env gate
// C29_ROUNDS_6B, default OFF. Plain byte cut: NO re-derivation ALU, NO
// schedule change, records stay explicit (same census key, same filter, same
// reversal, same 12-bit dest keying, same clamps), only the per-slot
// encoding shrinks.
//
// RECORD LAYOUT (constants by symbol from p81_trim.cu):
//   A rounds-space record (x, y) lives in bucket b == x & 4095 (the invariant
//   every post-join producer maintains). 6-B split arrays w (u32) + h (u16):
//     u32 w : bits  0..28 = y            (second endpoint, full 29 bits)
//             bits 29..31 = key >> 14    (top 3 of the 17-bit census key)
//     u16 h : bits  0..13 = key & 0x3FFF (low 14 of the 17-bit key)
//             bits 14..15 = 0           (unused, no flag bit)
//   key = x >> 12 (17 bits);  x = (key << 12) | b, lossless by construction.
//   NULL RULE: the 8-B rounds null test (x|y)==0 maps EXACTLY to
//   b == 0 && w == 0 && h == 0 (x==0 forces b==0 and key==0). No LIVE bit is
//   needed (records stay fully explicit; contrast p83's carried-key LIVE bit).
//
// SETS: both 6-B sets are carved IN PLACE from the existing 8-B image regions
// SETS: both 6-B sets are carved IN PLACE from the existing 8-B image regions:
// region (d_bufferB). Fixed row stride P84_ROWSTRIDE = DUCK_EDGES_B/2 slots for
// every stage (r1/r2 at cap /2; r3/trim at cap /4 using the row prefix); the
// driver computes w = region base, h = region base + P84_ROWS*4. VRAM delta 0.
#ifndef P84_ZARR_H
#define P84_ZARR_H

#include <cuda_runtime.h>
#include <stdint.h>
#include "../c29_shared.h"   // u64/uint2 shared types

#ifdef __cplusplus
extern "C" {
#endif

// ---- layout constants (p81 rounds semantics, by symbol) ----------------------
#define P84_EDGEMASK   0x1FFFFFFFu  // 2^29 - 1 (P81_EDGEMASK)
#define P84_BKTMASK    4095u        // 12-bit destination bucket (P81_BKTMASK4K)
#define P84_KEYSHIFT   12           // census key = x >> 12 (P81_KEYSHIFT)
#define P84_TPB        512          // threads per round CTA (P81_CTHREADS)
#define P84_ARENA_WORDS 8192       // census arena, u32 (P81_ARENA_WORDS)
#define P84_NBKTS      4096
#define P84_ROWSTRIDE  41984       // DUCK_EDGES_B/2: fixed slot stride of a set
#define P84_ROWS       ((size_t)P84_NBKTS * (size_t)P84_ROWSTRIDE)  // 171,966,464

// r1 boundary converter: 8-B uint2 source image -> 6-B set. One CTA per source
// bucket, p81_RoundWA's exact census + filter + warp_bucket_slot scatter; the
// only change is the emitted encoding. Source records (x, y): census key
// (x & EDGEMASK) >> 12, dest bucket y & 4095, survivor (y, x) -> w/h above.
// bktIn/bktOut in SLOT units (driver passes DUCK_EDGES_B/2); dst stride is
// P84_ROWSTRIDE (fixed). zeroSrc = C29_SELFZERO, verbatim.
__global__ void p84_RoundWA8to6(const uint2 * __restrict__ source,
    uint32_t * __restrict__ dstW, uint16_t * __restrict__ dstH,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc);

// 6-B -> 6-B round: p81_RoundWA verbatim on split arrays (same two passes, same
// warp_bucket_slot scatter, same clamps, same zeroSrc). Null test
// (w|h)==0 && group==0 == the 8-B (x|y)==0. Used at r2, r3, and every trim.
__global__ void p84_RoundWA6B(const uint32_t * __restrict__ srcW,
    const uint16_t * __restrict__ srcH,
    uint32_t * __restrict__ dstW, uint16_t * __restrict__ dstH,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc);

// Fused tail (p81_Tail semantics): reads the live 6-B set at the
// fixed P84_ROWSTRIDE, reconstructs full 8-B endpoints (x = (key<<12)|group,
// y = w & EDGEMASK), and writes the contiguous uint2 prefix the walk/readback
// consumes, the tail/walk contract never sees fragments (p83_Recon8B pattern,
// fused into the tail: no separate recon pass). Launch 4096 x 1024; the TPB IS
// the copy clamp (normative, do not "fix" into a loop).
__global__ void p84_Tail6B(const uint32_t * __restrict__ srcW,
    const uint16_t * __restrict__ srcH,
    uint2 * __restrict__ destination,
    const int * __restrict__ sourceIndexes, int * __restrict__ destinationIndexes);
#ifdef __cplusplus
}
#endif

// Canonical per-bucket SUM/XOR digest over the 6-B image, reconstructing the
// 8-B u64 record words (x | y<<32; null records contribute 0), the same digest
// semantics as p81_Digest, so p84_parity_dump JSON lines compare line-for-line
// against the default arm's p81parity records. C++ linkage: only
// p84_parity_dump (same TU) launches it.
__global__ void p84_Digest6B(const uint32_t *words, const uint16_t *halves,
    const int *counts, uint64_t *out, const int bktCap);

#ifdef __cplusplus
extern "C" {
#endif

// Host-side per-stage boundary record for a 6-B set (prints the same
// {"type":"p81parity",...} JSON as p81_parity_dump, "orig":1, the 8-B arm's
// default, so cross-arm canonical diffs are byte-identical on parity). No-op
// unless C29_TRIM_PARITY_DUMP is set. Main-thread only. bktCap is the STAGE cap
// (may be < P84_ROWSTRIDE); the set's physical stride is always P84_ROWSTRIDE.
void p84_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const uint32_t *words, const uint16_t *halves, const unsigned *counts,
    int nbkts);
#ifdef __cplusplus
}
#endif

#endif  // P84_ZARR_H
