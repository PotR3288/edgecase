// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p145_t1p.h: T1′ dense region-major seed emit + exact
// round 0 over an 8-bucket region. Replaces SeedPacked* and RoundR0Orig on cc >= 8.9 only.
//
// The contract: the output is byte-identical, per destination bucket, to the shipped
// [SeedPacked* -> RoundR0Orig x2] pair. Verified against two independent
// implementations: no count/sum/xor mismatch over any of the 32,768
// destination buckets. Nothing downstream of bufferB changes.
//
// Geometry: KREG = 2048 regions, each holding BPR = 8 consecutive R0 buckets (fb = node0 >> 15),
// so region = (node0 >> 18) & 2047, a prefix of the 14-bit bucket key. Round 0's exact 2-bit
// census arena is 8 x (4 KB seen + 4 KB dup) = 64 KB, which fits the 101,376 B smem limit; that
// pairing (k >= 2048) is the reason TILE (and lambda = TILE/k >= 3) is what it is.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

struct siphash_keys;

namespace p145 {

constexpr int      KREG  = 2048;                    // regions
constexpr int      BPR   = 8;                       // R0 buckets per region (16384 / 2048)
constexpr int      RBITS = 18;                      // region = (node0 >> RBITS) & (KREG-1)
constexpr uint32_t REGION_CAP = 279856;             // measured max 274,368 (mean 258,048) x 1.02
constexpr int      TILE  = 6144;                    // records staged per tile (96 x 64)
constexpr int      TPB   = 256;                     // threads per CTA (best of 96/128/256, measured)
constexpr int      GRID  = 4096;                    // CTAs; 4096 x 2048 blocks == 2^29 / 64 exactly
constexpr int      BLKPERCTA = 2048;                // 64-edge blocks per CTA
constexpr int      ARENA_BUCKET  = 8192;            // 2 x 32768 bits
constexpr int      ARENA_REGION  = BPR * ARENA_BUCKET;   // 64 KB

// --- C29_T1P_ALIAS: alias the region array inside bufferA with a bounded spill ---------------
// sizeA / (KREG * 8) = 272,384 slots per region fits bufferA exactly, and the worst measured region
// exceeds it by 1,984 records. Under C29_T1P_ALIAS the region array IS bufferA (zero new VRAM per
// context, which is what lets a 24 GB card keep its second context) and the overflow goes to a 2 MB
// per-context spill. Sharing is not possible: C29_SEED_TWIN fuses both graphs'
// seed launches, so two contexts' emits are concurrent by construction.
constexpr uint32_t ALIAS_CAP     = 272384;
constexpr int      SPILL_REGS    = 64;              // regions allowed to overflow
constexpr int      SPILL_CAP     = 4096;            // records per spilling region (worst seen: 1,984)
constexpr int      SPILL_NONE    = -1;

inline size_t spill_bytes() { return (size_t)SPILL_REGS * SPILL_CAP * 8ull; }   // 2 MB

// Region array bytes (replaces bufferA's role; bufferA itself is untouched and unused on this path).

inline size_t region_bytes() { return (size_t)KREG * (size_t)REGION_CAP * 8ull; }

// Env C29_T1P: 0 forces OFF, 1 forces ON, unset = compile default (OFF).
bool enabled(int cc);

// Emit: fills rgn (KREG x cap uint2 records) and rgnIdx (KREG u32 claim totals).
// ovf is a single u32 device word; the kernel sets it to 1 (cap exceeded) or 2 (spill exhausted) if
// any record could not be stored. Silent loss is the one failure mode this path must never have.
// Under C29_T1P_ALIAS pass rgn = bufferA, cap = ALIAS_CAP, and a 2 MB spill +
// spillSlot/spillNext; pass spill = nullptr for the plain (non-alias) layout.
int emit(const siphash_keys &keys, void *rgn, uint32_t *rgnIdx, uint32_t *ovf, cudaStream_t s,
         void *spill, uint32_t *spillSlot, uint32_t *spillNext, uint32_t cap);

// Round 0: reads rgn/rgnCnt (+ any spilled tail), writes the same bufferB layout as RoundR0Orig x NB.
int round0(const void *rgn, const uint32_t *rgnCnt, void *bufferB, uint32_t *idx0, cudaStream_t s,
           const void *spill, const uint32_t *spillSlot, uint32_t cap);

// C29_T1P_ALIAS=1 selects the bufferA-aliased layout (no new VRAM per context).
bool alias_enabled(int cc);

// Copies the 4-byte overflow flag back and fails loudly. One stream sync per graph (~0.1 % of a
// 33 ms graph); the alternative is silent data loss, which is not acceptable.
int check_overflow(const uint32_t *ovf, const char *tag);

// Debug (C29_T1P_DBG=1): write the exact per-(part,bucket) count/sum/xor fingerprint of bufferB to
// ./t1p_digest_<tag>.txt. Called from both the shipped and the T1' path so the two files can be
// diffed, this is the full-scale identity check, and it costs nothing when the env is unset.
int digest_bufferB(const void *bufferB, const uint32_t *idx0, const char *tag);

}  // namespace p145
