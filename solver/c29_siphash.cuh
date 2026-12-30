// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//
// c29_siphash.cuh: device-side Tari C29 edge derivation, implemented from the
// normative specification only (the C29 edge semantics in
// solver/cleanroom/tari_c29_cleanroom.h and solver/cleanroom/reference_edge.py). This is an
// independent re-derivation: the Grin/Tari round order with rot_e = 21, the
// siphash_2_4 step structure, and the 64-edge sipblock chaining with
// words[0..62] ^= words[63]. Shared by the coupler unit (c29_v3.cu via
// c29_v3_layout.h) and the p74 trim engine.
//
// The chain is fully sequential per 64-edge block (verified during S0: no
// dipblock structure exists in the Tari sipblock), so one warp/block
// computes the chain and emits 64 edges.
#pragma once

#include <stdint.h>

#define C29_SIPHASH_EDGEBITS 29
#define C29_SIPHASH_EDGEMASK ((1u << C29_SIPHASH_EDGEBITS) - 1)
#define C29_SIPHASH_EDGE_BLOCK 64

namespace c29_siphash {

__device__ __forceinline__ uint64_t rotl64(uint64_t x, unsigned b) {
    return (x << b) | (x >> (64 - b));
}

// One Grin/Tari siphash round (rot_e = 21).
__device__ __forceinline__ void sipround(uint64_t &v0, uint64_t &v1,
                                         uint64_t &v2, uint64_t &v3) {
    v0 += v1;
    v2 += v3;
    v1 = rotl64(v1, 13);
    v3 = rotl64(v3, 16);
    v1 ^= v0;
    v3 ^= v2;
    v0 = rotl64(v0, 32);
    v2 += v1;
    v0 += v3;
    v1 = rotl64(v1, 17);
    v3 = rotl64(v3, 21);
    v1 ^= v2;
    v3 ^= v0;
    v2 = rotl64(v2, 32);
}

// One siphash_2_4 step: v3 ^= n; 2 rounds; v0 ^= n; v2 ^= 0xff; 4 rounds.
__device__ __forceinline__ uint64_t siphash_step(uint64_t &v0, uint64_t &v1,
                                                 uint64_t &v2, uint64_t &v3,
                                                 uint64_t nonce) {
    v3 ^= nonce;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= nonce;
    v2 ^= 0xffull;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

// Full 64-edge sipblock for the block starting at edge0: runs the chain once
// into out[64] (post XOR of words[63]); the caller takes out[i & 63].
__device__ __forceinline__ void sipblock(uint64_t k0, uint64_t k1,
                                         uint64_t k2, uint64_t k3,
                                         uint64_t edge0, uint64_t out[64]) {
    uint64_t v0 = k0, v1 = k1, v2 = k2, v3 = k3;
    for (int j = 0; j < C29_SIPHASH_EDGE_BLOCK; j++)
        out[j] = siphash_step(v0, v1, v2, v3, edge0 + (uint64_t)j);
    const uint64_t last = out[63];
    for (int j = 0; j < C29_SIPHASH_EDGE_BLOCK - 1; j++) out[j] ^= last;
}

} // namespace c29_siphash
