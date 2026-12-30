// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p83_rounds.h: exact-granularity 6-byte split-array carried-key rounds.
// Only the survivor-set-identical exact reparameterization is implemented;
// the aliased granularities of the decoded schedule are not. Env gate
// C29_ROUNDS_P83, default OFF.
//
// RECORD LAYOUT (the exact-granularity mapping of the decoded 6-B split
// arrays onto this geometry):
//   A round consumes records (first f, second s) bucketed by f & 4095
//   (12-bit bucket position implicit, the 8-B uint2 arm's invariant).
//   Verdict key Kf = f >> 12 (17 bits), exact census inside the bucket
//   (12 + 17 = 29, byte-identical cores at this granularity).
//   Split global arrays, 6 B/edge:
//     u32 word : bits  0..28 = s (second endpoint, full 29 bits)
//                bits 29..31 = Kf >> 14 (top 3 of the 17-bit key)
//     u16 half : bits  0..13 = Kf & 0x3FFF (low 14 of the 17-bit key)
//                bit  14    = LIVE (0x4000; the 0xC000 "kill flag" family
//                            of the decoded schedule, repurposed as the null-edge
//                            encoding: the 8-B arm's (x|y)==0 test maps to
//                            live clear, an explicit bit, so live records
//                            with a zero endpoint can never alias null)
//                bit  15    = 0 (unused)
//   Kf = ((word >> 29) << 14) | (half & 0x3FFF), carried, never re-derived;
//   no siphash anywhere past the seed.
//
// scatter (CTA x sub-bucket, adapted to the 4096-bucket
//   destination space): per-CTA smem destination histogram -> ONE global
//   reservation (ATOMG.ADD on the counts array) per CTA per non-empty
//   destination bucket (edge-count-independent, the CTA x sub-bucket
//   mechanism; the "sub-bucket" is the 12-bit destination bucket), then
//   per-edge smem-rank writes into the reserved slots. bktOut clamp
//   min(slot, cap-1) and counts-past-cap accumulation are the 8-B arm's
//   NORMATIVE semantics of the 8-B arm, kept verbatim. mode "wa" A/B-selects the
//   production warp-aggregated claim instead (C29_ROUNDS_P83=wa).
#ifndef P83_ROUNDS_H
#define P83_ROUNDS_H

#include <cuda_runtime.h>
#include <stdint.h>
#include "../c29_shared.h"   // u64/uint2 shared types

#ifdef __cplusplus
extern "C" {
#endif

// ---- layout constants (project geometry; p81 rounds semantics) ---------
#define P83_EDGEMASK   0x1FFFFFFFu  // 2^29 - 1
#define P83_BKTMASK    4095u        // 12-bit destination bucket
#define P83_KEYSHIFT   12           // Kf = f >> 12 (17-bit exact verdict key)
#define P83_LIVE       0x4000u      // half bit 14: live record (kill-flag family)
#define P83_TPB        512          // threads per round CTA
#define P83_ARENA_WORDS 8192        // census arena, u32 (2^17 keys)
#define P83_NBKTS      4096
#define P83_MODE_HIST  0            // CTA x dest-bucket reservation
#define P83_MODE_WA    1            // production warp_bucket_slot claim

// 8-B -> 6-B adapter: one CTA per source bucket, 1:1 slot map; (x|y)==0 maps
// to LIVE clear (word = 0, half = 0). Counts untouched.
__global__ void p83_Adapt6B(const uint2 *src, uint32_t *dstW, uint16_t *dstH,
    const int *sidx, const int bktCap);

// The 6-B round. One CTA per source bucket (the design invariant:
// the census CTA owns the whole bucket, an exact 17-bit verdict over a full
// bucket is order-free; any split census breaks survivor identity). mode:
// P83_MODE_HIST (default) or P83_MODE_WA. Multiset semantics
// byte-identical to p81_RoundWA:
// same census key, same seen-twice filter, same reversal (s, f), same dest
// bucket s & 4095, same counts accumulation, same normative clamp.
__global__ void p83_Round6B(const uint32_t *srcW, const uint16_t *srcH,
    uint32_t *dstW, uint16_t *dstH,
    const int *sidx, int *didx,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int mode);

// 6-B -> 8-B reconstruction before p81_Tail (the p81_Tail/walk FULL-endpoint
// contract): f = (Kf << 12) | bucket, record (f, s); LIVE-clear
// records reconstruct to (0,0), the 8-B null encoding. 1:1 slot map.
__global__ void p83_Recon8B(const uint32_t *srcW, const uint16_t *srcH,
    uint2 *dst, const int *sidx, const int bktCap);

#ifdef __cplusplus
}
#endif

// Canonical per-bucket SUM/XOR digest over the 6-B image, reconstructing the
// 8-B u64 record words (f | s << 32; null records contribute 0), the same
// digest semantics as p81_Digest, so p83_parity_dump JSON lines compare
// line-for-line against the 8-B arm's p81parity records. C++ linkage: only
// p83_parity_dump (same TU) launches it.
__global__ void p83_Digest6B(const uint32_t *words, const uint16_t *halves,
    const int *counts, uint64_t *out, const int bktCap);

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
}

// Host-side per-stage boundary record for the 6-B images (prints the
// same {"type":"p81parity",...} JSON as p81_parity_dump, "orig":1, the
// 8-B arm's default, so cross-arm canonical diffs are byte-identical on
// parity). No-op unless C29_TRIM_PARITY_DUMP is set. Main-thread only.
void p83_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const uint32_t *words, const uint16_t *halves, const unsigned *counts,
    int nbkts);
#endif

#endif  // P83_ROUNDS_H
