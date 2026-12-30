// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// c29_v3_layout.h: layout constants + device helpers for the coupler TU
// (solver/c29_v3.cu). The vendored solver/v3/ tree is gone; this header
// re-declares only what the coupler kernels (SeedPackedK, the p80 coupler
// R0 glue, RoundToA/CouplerToA, the carried-key arm) need. No vendored code
// is reproduced here: every constant is pinned by the documented geometry
// and the layout facts recorded in c29_v3.cu's coupler comments; the edge
// derivation is this project's BSD-3-Clause siphash (solver/c29_siphash.cuh,
// bit-identical to the vendored dipblock chain).
//
// Geometry (coupler unit build: XBITS=YBITS=7, IDXSHIFT=9):
//   EDGEBITS 29, NEDGES 2^29, EDGEMASK 2^29-1
//   NX=NY=128, NX2=16384, ZBITS=15, NZ=2^15, ZMASK=2^15-1
//   EDGES_A=34048 (NZ*133/128), EDGES_B=22528 (NZ*88/128)
//   NA=4, NB=2, EDGE_BLOCK_SIZE=64, PROOFSIZE=42
#ifndef C29_V3_LAYOUT_H
#define C29_V3_LAYOUT_H

#include <stdint.h>

#include "c29_siphash.cuh"

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

// --- Geometry constants -----------------------------------------------
static constexpr u32 NX = 128;
static constexpr u32 NY = 128;
static constexpr u32 NX2 = NX * NX;             // 16384
static constexpr u32 ZBITS = 15;                // node bits below the bucket key
static constexpr u32 NZ = 1u << ZBITS;          // 32768 z-values per bucket
static constexpr u32 ZMASK = NZ - 1;
static constexpr u32 EDGES_A = NZ * 133 / 128;  // 34048 in-capacity
static constexpr u32 EDGES_B = NZ * 88 / 128;   // 22528 out-capacity
static constexpr u32 ROW_EDGES_A = EDGES_A * NY;
static constexpr u32 ROW_EDGES_B = EDGES_B * NY;
static constexpr u32 NA = 4;                    // SeedB quarters
static constexpr u32 NB = 2;                    // bufferB parts
static constexpr u64 NEDGES = (u64)1 << 29;     // Cuckaroo29 edge count
static constexpr u64 EDGEMASK = NEDGES - 1;
static constexpr int EDGE_BLOCK_SIZE = 64;      // dipblock width
static constexpr int PROOFSIZE = 42;

// Per-CTA smem counter arena for the round kernels: NZ/16+1 u32 words; the
// "seen twice" bitmap lives at word offset NZ/32+1 (the mechanism: a
// node seen once sets its bit in the low bitmap; seen again promotes it into
// the dup bitmap, 2-bit saturating counter).
static constexpr int ROUND_COUNTER_WORDS = NZ / 16 + 1;
static constexpr int V3_DUP_OFFSET = NZ / 32 + 1;

// Compile defaults that the vendored TU supplied (flag-file macros
// for the vendored kernels are not carried over; the kernels use the defaults).
#ifndef SKIP_LATE_NULL_CHECKS
#define SKIP_LATE_NULL_CHECKS 1
#endif
#ifndef WARP_DST_ATOMICS
#define WARP_DST_ATOMICS 1
#endif
#ifndef ROUND0_TPB
#define ROUND0_TPB 1024
#endif
#ifndef ROUND1_TPB
#define ROUND1_TPB 1024
#endif
#ifndef ROUND23_TPB
#define ROUND23_TPB 1024
#endif
#ifndef ROUND1_COUNT_NORMAL_LOAD
#define ROUND1_COUNT_NORMAL_LOAD 0
#endif

struct siphash_keys {
  u64 k0, k1, k2, k3;
};

// 64-edge block derivation, same call contract as the vendored dipblock:
// fills buf[0..62] with the block's siphash values, zeroes
// buf[63], and returns the 63rd value; the caller computes edge =
// buf[e] ^ last (so e=63 yields the raw last value). Bit-identical edge
// values come from the clean-room siphash chain in c29_siphash.cuh.
__device__ __forceinline__ u64 dipblock(const siphash_keys &keys, u64 edge, u64 *buf) {
  u64 v0 = keys.k0, v1 = keys.k1, v2 = keys.k2, v3 = keys.k3;
  const u64 edge0 = edge & ~((u64)EDGE_BLOCK_SIZE - 1);
  for (int i = 0; i < EDGE_BLOCK_SIZE - 1; i++)
    buf[i] = c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)i);
  buf[EDGE_BLOCK_SIZE - 1] = 0;
  return c29_siphash::siphash_step(v0, v1, v2, v3, edge0 + (u64)(EDGE_BLOCK_SIZE - 1));
}

__device__ __forceinline__ bool null(u32 nonce) { return nonce == 0; }
__device__ __forceinline__ bool null(uint2 nodes) { return nodes.x == 0 && nodes.y == 0; }

// 2-bit saturating counter on the smem arena: first sighting
// sets the bit in the low bitmap; a second sighting promotes it into the
// dup bitmap at V3_DUP_OFFSET; Read returns "seen at least twice".
__device__ __forceinline__ void Increase2bCounter(u32 *ecounters, const int bucket) {
  const u32 mask = 1u << (bucket & 31);
  const u32 old = atomicOr(&ecounters[bucket >> 5], mask) & mask;
  if (old) atomicOr(&ecounters[(bucket >> 5) + V3_DUP_OFFSET], mask);
}

__device__ __forceinline__ bool Read2bCounter(const u32 *ecounters, const int bucket) {
  return (ecounters[(bucket >> 5) + V3_DUP_OFFSET] >> (bucket & 31)) & 1;
}

// Edge loads/stores: uint2 records accessed as one 8-byte unit (the store
// keeps the u64 record layout the round kernels are compiled for).
__device__ __forceinline__ uint2 LoadRoundEdge(const uint2 *src, const int index) {
  const u64 raw = __ldg(reinterpret_cast<const u64 *>(src) + index);
  return make_uint2((u32)raw, (u32)(raw >> 32));
}

__device__ __forceinline__ void StoreRoundEdge(uint2 *dst, const int index, const uint2 edge) {
  reinterpret_cast<u64 *>(dst)[index] = ((u64)edge.y << 32) | edge.x;
}

#endif  // C29_V3_LAYOUT_H
