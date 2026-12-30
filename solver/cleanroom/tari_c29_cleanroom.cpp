// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//
// Clean-room Tari C29 oracle implementation. Ported line-by-line from the
// normative Python references:
//   - solver/cleanroom/reference.py      (SipHash-2-4, BLAKE2b key derivation)
//   - solver/cleanroom/reference_edge.py (Tari/Grin siphash round order,
//     64-edge sipblock construction, edge endpoint extraction)
// and from the C29 oracle specification. Equivalence with the previous GPL oracle is
// proven by solver/cleanroom/parity.py (differential black-box fuzzing).
#include "tari_c29_cleanroom.h"
#include "../blake2b.h"

#include <string.h>

static const uint32_t TARI_C29_EDGE_MASK = (1u << TARI_C29_EDGEBITS) - 1;

// ---------------------------------------------------------------------------
// SipHash with the Grin/Tari round order (rot_e = 21), per reference_edge.py.
// ---------------------------------------------------------------------------

static inline uint64_t rotl64(uint64_t x, unsigned b) {
    return (x << b) | (x >> (64 - b));
}

// One Grin/Tari siphash round; the operation order differs from the
// standard SipRound (reference_edge.py: grin_round).
static void tari_sipround(uint64_t v[4]) {
    uint64_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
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
    v3 = rotl64(v3, 21);           // rot_e = 21, per the Tari spec
    v1 ^= v2;
    v3 ^= v0;
    v2 = rotl64(v2, 32);
    v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
}

// One siphash_2_4 step: v3 ^= n; 2 rounds; v0 ^= n; v2 ^= 0xff; 4 rounds.
// The state MUTATES and carries across the 64 words of a block.
static uint64_t tari_siphash_step(uint64_t v[4], uint64_t nonce) {
    v[3] ^= nonce;
    tari_sipround(v); tari_sipround(v);
    v[0] ^= nonce;
    v[2] ^= 0xff;
    tari_sipround(v); tari_sipround(v); tari_sipround(v); tari_sipround(v);
    return v[0] ^ v[1] ^ v[2] ^ v[3];
}

// 64-edge sipblock (reference_edge.py: siphash_block): edge0 = i & !63, one
// fresh state for the whole block, 64 chained hashes, words 0..62 ^= word[63],
// return word[i & 63].
static void tari_siphash_block_full(const uint64_t keys[4], uint64_t edge0,
                                    uint64_t words[TARI_C29_EDGE_BLOCK]) {
    uint64_t st[4] = { keys[0], keys[1], keys[2], keys[3] };
    for (int j = 0; j < TARI_C29_EDGE_BLOCK; j++)
        words[j] = tari_siphash_step(st, edge0 + (uint64_t)j);
    const uint64_t last = words[63];
    for (int j = 0; j < 63; j++)
        words[j] ^= last;
}

static uint64_t tari_siphash_block(const uint64_t keys[4], uint32_t edge_index) {
    uint64_t words[TARI_C29_EDGE_BLOCK];
    tari_siphash_block_full(keys, edge_index & ~63u, words);
    return words[edge_index & 63];
}

// Exported block-chain form (used by the S1 digest reference in dump_tool):
// edge0 must be 64-aligned. Same semantics as tari_c29_edge, one chain pass.
void tari_c29_sipblock(const tari_siphash_keys *keys, uint64_t edge0,
                       uint64_t out[TARI_C29_EDGE_BLOCK]) {
    const uint64_t k[4] = { keys->k0, keys->k1, keys->k2, keys->k3 };
    tari_siphash_block_full(k, edge0, out);
}

// ---------------------------------------------------------------------------
// (1) Key derivation: BLAKE2b-256( nonce_be8 || mining_hash ) -> 4 LE u64.
// ---------------------------------------------------------------------------

static uint64_t load_le64(const uint8_t *p) {
    uint64_t x = 0;
    for (int i = 7; i >= 0; i--) x = (x << 8) | p[i];
    return x;
}

void tari_c29_derive_keys(uint64_t header_nonce,
                          const uint8_t mining_hash[32],
                          tari_siphash_keys *out_keys) {
    uint8_t preimage[8 + 32], digest[32];
    for (int i = 0; i < 8; i++)                 // nonce.to_be_bytes()[8]
        preimage[i] = (uint8_t)(header_nonce >> (56 - 8 * i));
    memcpy(preimage + 8, mining_hash, 32);
    blake2b(digest, 32, preimage, sizeof preimage, NULL, 0);
    out_keys->k0 = load_le64(digest + 0);
    out_keys->k1 = load_le64(digest + 8);
    out_keys->k2 = load_le64(digest + 16);
    out_keys->k3 = load_le64(digest + 24);
}

// ---------------------------------------------------------------------------
// (2) Edge construction.
// ---------------------------------------------------------------------------

void tari_c29_edge(const tari_siphash_keys *keys, uint32_t edge_index,
                   uint32_t *u, uint32_t *v) {
    uint64_t k[4] = { keys->k0, keys->k1, keys->k2, keys->k3 };
    uint64_t h = tari_siphash_block(k, edge_index);
    *u = (uint32_t)(h & TARI_C29_EDGE_MASK);
    *v = (uint32_t)((h >> 32) & TARI_C29_EDGE_MASK);
}

// ---------------------------------------------------------------------------
// (3) Packing: 42 x 29 bits, LSB-first bit stream; final 6 padding bits zero.
// ---------------------------------------------------------------------------

void tari_c29_pack(const uint32_t edge_nonces[TARI_C29_PROOFSIZE],
                   uint8_t packed[TARI_C29_PACKED_BYTES]) {
    memset(packed, 0, TARI_C29_PACKED_BYTES);
    for (int j = 0; j < TARI_C29_PROOFSIZE; j++) {
        uint32_t e = edge_nonces[j];
        for (int b = 0; b < TARI_C29_EDGEBITS; b++) {
            size_t bit = (size_t)j * TARI_C29_EDGEBITS + (size_t)b;
            if ((e >> b) & 1u)
                packed[bit >> 3] |= (uint8_t)(1u << (bit & 7));
        }
    }
}

void tari_c29_unpack(const uint8_t packed[TARI_C29_PACKED_BYTES],
                     uint32_t edge_nonces[TARI_C29_PROOFSIZE]) {
    for (int j = 0; j < TARI_C29_PROOFSIZE; j++) {
        uint32_t e = 0;
        for (int b = 0; b < TARI_C29_EDGEBITS; b++) {
            size_t bit = (size_t)j * TARI_C29_EDGEBITS + (size_t)b;
            e |= (uint32_t)(((packed[bit >> 3] >> (bit & 7)) & 1u) << b);
        }
        edge_nonces[j] = e;
    }
}

// ---------------------------------------------------------------------------
// (4) Difficulty: floor( (2^256 - 1) / H_be ), capped to u64 max.
//     Implemented as bit-by-bit long division of the all-ones numerator.
// ---------------------------------------------------------------------------

static int u256_cmp(const uint64_t a[4], const uint64_t b[4]) {
    for (int i = 3; i >= 0; i--) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

static void u256_sub(uint64_t a[4], const uint64_t b[4]) {
    uint64_t borrow = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t t = a[i] - b[i] - borrow;
        borrow = (a[i] < b[i]) || (borrow && a[i] == b[i]) ? 1 : 0;
        a[i] = t;
    }
}

static inline uint64_t be64(const uint8_t *p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x = (x << 8) | p[i];
    return x;
}

uint64_t tari_c29_difficulty_from_hash(const uint8_t hash[32]) {
    // hash[0..7] is the MOST significant 64 bits of the big-endian U256.
    uint64_t H[4] = { be64(hash + 24), be64(hash + 16), be64(hash + 8), be64(hash + 0) };
    if ((H[0] | H[1] | H[2] | H[3]) == 0)
        return UINT64_MAX;   // spec decision: zero hash -> maximum difficulty
    uint64_t R[4] = { 0, 0, 0, 0 };
    uint64_t Q[4] = { 0, 0, 0, 0 };
    // numerator N = 2^256 - 1: every bit is 1, so each shift brings in a 1.
    for (int bit = 255; bit >= 0; bit--) {
        R[3] = (R[3] << 1) | (R[2] >> 63);
        R[2] = (R[2] << 1) | (R[1] >> 63);
        R[1] = (R[1] << 1) | (R[0] >> 63);
        R[0] <<= 1;
        R[0] |= 1;
        if (u256_cmp(R, H) >= 0) {
            u256_sub(R, H);
            Q[bit >> 6] |= (uint64_t)1 << (bit & 63);
        }
    }
    if (Q[1] | Q[2] | Q[3])
        return UINT64_MAX;   // quotient exceeds u64 range -> cap
    return Q[0];
}

uint64_t tari_c29_difficulty(const uint8_t packed[TARI_C29_PACKED_BYTES]) {
    uint8_t hash[32];
    blake2b(hash, 32, packed, TARI_C29_PACKED_BYTES, NULL, 0);
    return tari_c29_difficulty_from_hash(hash);
}

// ---------------------------------------------------------------------------
// (5) 42-cycle verification.
// ---------------------------------------------------------------------------

int tari_c29_verify(uint64_t header_nonce,
                    const uint8_t mining_hash[32],
                    const uint32_t edge_nonces[TARI_C29_PROOFSIZE]) {
    uint32_t us[TARI_C29_PROOFSIZE], vs[TARI_C29_PROOFSIZE];

    for (int n = 0; n < TARI_C29_PROOFSIZE; n++) {
        if (edge_nonces[n] > TARI_C29_EDGE_MASK)
            return TARI_C29_ERR_TOO_BIG;
        if (n && edge_nonces[n] <= edge_nonces[n - 1])
            return TARI_C29_ERR_NOT_ASC;
    }

    tari_siphash_keys keys;
    tari_c29_derive_keys(header_nonce, mining_hash, &keys);
    uint32_t xoru = 0, xorv = 0;
    for (int n = 0; n < TARI_C29_PROOFSIZE; n++) {
        tari_c29_edge(&keys, edge_nonces[n], &us[n], &vs[n]);
        xoru ^= us[n];
        xorv ^= vs[n];
    }
    if (xoru | xorv)
        return TARI_C29_ERR_ENDPOINTS;

    // Walk the cycle: start at edge 0's U endpoint, target edge 0's v
    // endpoint. Each step looks for the next unused edge incident to the
    // current node: none -> DEAD_END, more than one -> BRANCH (a node with
    // degree > 2 makes the cycle ambiguous), exactly one -> follow it.
    // Closure before the last step means a shorter cycle (SHORT). The walk
    // direction and branch semantics were pinned against the oracle by
    // the differential harness (see parity.py's crafted adversarial corpus).
    uint8_t used[TARI_C29_PROOFSIZE] = { 0 };
    used[0] = 1;
    uint32_t target = vs[0], cur = us[0];
    for (int step = 1; step < TARI_C29_PROOFSIZE; step++) {
        int j = -1, cnt = 0;
        for (int t = 1; t < TARI_C29_PROOFSIZE; t++) {
            if (!used[t] && (us[t] == cur || vs[t] == cur)) {
                cnt++;
                if (cnt > 1) break;
                j = t;
            }
        }
        if (cnt == 0)
            return TARI_C29_ERR_DEAD_END;
        if (cnt > 1)
            return TARI_C29_ERR_BRANCH;
        used[j] = 1;
        cur = (us[j] == cur) ? vs[j] : us[j];
        if (cur == target && step < TARI_C29_PROOFSIZE - 1)
            return TARI_C29_ERR_SHORT;
    }
    if (cur != target)
        return TARI_C29_ERR_DEAD_END;
    return TARI_C29_OK;
}

uint64_t tari_c29_check(uint64_t header_nonce,
                        const uint8_t mining_hash[32],
                        const uint32_t edge_nonces[TARI_C29_PROOFSIZE]) {
    if (tari_c29_verify(header_nonce, mining_hash, edge_nonces) != TARI_C29_OK)
        return 0;
    uint8_t packed[TARI_C29_PACKED_BYTES];
    tari_c29_pack(edge_nonces, packed);
    return tari_c29_difficulty(packed);
}
