// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_trim.h: clean-room Cuckaroo29 trim-rounds back-end.
//
// Written from this project's mechanism notes alone: the GPL-licensed solver sources
// it corresponds to were not read (two-person clean-room rule). Provenance
// record: THIRD_PARTY_NOTICES.md.
//
// Kernel mapping:
//   p81_Round    baseline per-edge atomicAdd scatter
//   p81_RoundWA  warp_bucket_slot scatter (the default wide-slot form)
//   p81_RoundW4  16B uint4 loads (r2a/r2b sites)
//   p81_Round_J  round-1 join of the two round-0 images
//   p81_Tail     final compaction
// The seed pair lives in p81_seed.{h,cu}; recovery in p81_recovery.{h,cu}.
//
// Driver gate (solver/c29_solver.cu): the p81_ round family is the only trim
// implementation.
//   C29_TRIM_PARITY_DUMP=1  emit the S0-S6 stage-boundary records (count array
//                           + per-bucket SUM/XOR multiset digest).
//                           Arm-independent.

#ifndef P81_TRIM_H
#define P81_TRIM_H

#include <cuda_runtime.h>
#include <stdint.h>
#include "../c29_shared.h"   // u64/uint2 shared types

#ifdef __cplusplus
extern "C" {
#endif

// Round kernel, baseline form: pass-2 scatter is the per-lane
// atomicAdd clamped to bktOutSize-1 (accepted bounded overflow loss).
// One block per source bucket, 512 threads. bktBegin/bktEnd
// is the driver's multipass bucket window: blocks outside exit early;
// (0, INT_MAX) = full range.
__global__ void p81_Round(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// Round kernel, warp-aggregated form: identical filter; pass-2
// scatter uses warp_bucket_slot (warp-aggregated claim, exact multiset).
__global__ void p81_RoundWA(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// C29_ROUNDS_V2 prototype CTA width (launch geometry is pinned to this via
// __launch_bounds__; the FR() launch in c29_solver.cu uses the same macro).
#define P81_V2_TPB 1024

// Round kernel, C29_ROUNDS_V2 prototype (default OFF):
// coalesced pair-unroll of the WA form, one 16B uint4 load per record
// pair, 4 pair-steps in flight per lane, 1024-thread CTAs
// (__launch_bounds__-pinned). Same filter, same warp_bucket_slot scatter,
// same B=15 schedule as p81_RoundWA, load-path change only. Handles odd
// live counts (odd tail record guarded off).
__global__ void p81_RoundWAv2(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// Round kernel, wide-load form (W4): 16-byte uint4 loads (two edges
// per load), r2a/r2b sites. Requires EVEN live counts (the shipping seed's
// padded drain guarantees them).
__global__ void p81_RoundW4(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int p2oracle,
    uint32_t *degtable, const int degmode);

// Align probe (C29_W4_ALIGNPROBE=1, default OFF): same census, reads,
// atomic claims, store count and size as p81_RoundW4, only the store address
// becomes linear warp-contiguous. GARBAGE graph, timing only, never a parity arm.
__global__ void p81_RoundW4_tilepack(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);
// Tile-scoped census step (C29_W4_TILESCOPE=<pairs per tile>, 0 = OFF): a TILE-SCOPED census over
// unchanged storage and an unchanged consumer. Not a garbage probe, a candidate production
// path whose output is verifiable.
__global__ void p81_RoundW4_tilescope(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int tilePairs, const int keyshift);
__global__ void p81_RoundW4_alignprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// Atom-free probe (C29_W4_ATOMFREE=1, default OFF): real destination bucket
// and real atomic traffic, but the slot comes from a per-thread counter instead
// of the atomic's return, separating "the scatter costs sectors" from "every
// store waits on an atomic round-trip". GARBAGE graph, timing only.
__global__ void p81_RoundW4_atomfreeprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// Dependency probe (C29_W4_DEPPROBE=1, default OFF): the orthogonal half of
// the atom-free probe. Keeps the real per-edge atomic claim AND the store's
// dependence on its return, linearises the destination address. ATOMFREE =
// sectors only, DEPPROBE = dependency only, ALIGNPROBE = neither, baseline =
// both. GARBAGE graph, timing only.
__global__ void p81_RoundW4_depprobe(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);

// Round-1 join (_J): census over the UNION of the two
// round-0 images (sourceA = B-half0, sourceB = B-half1, counts at
// sourceIndexes[group] and sourceIndexes[group+4096]), scatter into the
// single destination with plain per-edge atomicAdd. Launch 4096 x 512.
__global__ void p81_Round_J(const uint2 *sourceA, const uint2 *sourceB,
    uint2 *destination, const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc);

// Final compaction. Launch 4096 x 1024 (note the different TPB).
// One edge per thread, no loop: the 1024-thread TPB is the copy clamp;
// edges 1024.. of a bucket are counted but not copied (bounded loss class;
// the CLAMP is normative). Source stride is the hardcoded trim-stage
// DUCK_B_EDGES/4 = 20,992 slots per bucket.
__global__ void p81_Tail(const uint2 *source, uint2 *destination,
    const int *sourceIndexes, int *destinationIndexes);

// ---- SoA(x,y) split-record rounds (C29_SOA=1, default OFF) ---------------
// Record layout: two parallel u32 arrays per image region (x-array at the
// region base, y-array at base + region_bytes/2), bucket-major
// [bkt * bktOutSize + slot], same caps/counters/total bytes as the AoS spans.
// A stored record (first, second) = (y_src, x_src), the x-array holds the
// stored FIRST component, so the next round's census reads it densely at
// 4 B/edge. Seed output stays AoS; the tail re-emits AoS for the finder.
__global__ void p81_RoundW4_soa(const uint2 *source,   // AoS in (seed quarters)
    uint32_t *dstX, uint32_t *dstY,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd, const int p2oracle);
__global__ void p81_RoundWA_soa(const uint32_t *srcX, const uint32_t *srcY,
    uint32_t *dstX, uint32_t *dstY,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc,
    const int bktBegin, const int bktEnd);
__global__ void p81_Round_J_soa(const uint32_t *srcAX, const uint32_t *srcAY,
    const uint32_t *srcBX, const uint32_t *srcBY,
    uint32_t *dstX, uint32_t *dstY,
    const int *sourceIndexes, int *destinationIndexes,
    const int bktInSize, const int bktOutSize, const int zeroSrc);
__global__ void p81_Tail_soa(const uint32_t *srcX, const uint32_t *srcY,
    uint2 *destination, const int *sourceIndexes, int *destinationIndexes);
__global__ void p81_Digest_soa(const uint32_t *dataX, const uint32_t *dataY,
    const int *counts, uint64_t *out, const int bktCap);

// C29_TRIM_PARITY_DUMP emitter for the SoA arm, identical JSON records to
// p81_parity_dump (each split record packed back into the AoS u64 word), so
// the canonical 2x2 parity diff works across AoS/SoA arms.
void p81_parity_dump_soa(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *dataX0, const void *dataY0, const unsigned *counts0, int nbkts0,
    const void *dataX1, const void *dataY1, const unsigned *counts1, int nbkts1);

// Parity-digest helper (canonical recipe): per bucket b, over the
// used prefix min(counts[b], bktCap), out[2*b] = SUM and out[2*b+1] = XOR
// of the packed u64 edge words. One block per bucket.
__global__ void p81_Digest(const u64 *data, const int *counts, u64 *out,
    const int bktCap);

#ifdef __cplusplus
}
#endif

// Stage-boundary parity record (C29_TRIM_PARITY_DUMP=1):
// emits one JSON line per boundary:
//   {"type":"p81parity","nonce":N,"stage":TAG,"cap":C,"nbkts":n,
//    "cnt":[...],"sum":[...],"xor":[...]}
// cnt is the RAW count array (exact); sum/xor are the multiset
// digests over the used prefix (loss-class discipline).
// Two data segments may be given (S2 = B image-0 + B image-1); their
// buckets are concatenated in that order. seg1 = nullptr/0 for one-segment
// boundaries. Internally gated: no-op when the env var is unset. Syncs the
// stream (diagnostic mode, same tradeoff as the other dump instruments).
void p81_parity_dump(cudaStream_t stream, unsigned long long nonce,
    const char *stage, unsigned bktCap,
    const void *data0, const unsigned *counts0, int nbkts0,
    const void *data1, const unsigned *counts1, int nbkts1);

#endif // P81_TRIM_H
