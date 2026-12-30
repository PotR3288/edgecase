// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//
// tari_c29_cleanroom.h: clean-room Tari (XTM) Cuckaroo29 proof-of-work oracle.
//
// Written from the normative specification only (the C29 oracle specification, the
// Python references solver/cleanroom/reference.py and reference_edge.py, and
// the interface documentation of the header it replaces). No tromp/cuckoo
// code was consulted; equivalence with the previous oracle is proven by the
// differential parity harness (solver/cleanroom/parity.py), which treats the
// old oracle strictly as a black box.
//
// Semantics (identical to the interface being replaced):
//   (1) Key derivation preimage:
//          keys = BLAKE2b-256( nonce.to_be_bytes()[8] || mining_hash[32] )
//          split into four little-endian u64 lanes (k0..k3).
//   (2) Edge construction (Tari siphash.rs, Grin round order, rot_e=21):
//          64-edge sipblock; u = h & MASK29, v = (h >> 32) & MASK29.
//   (3) Proof packing: 42 edge nonces, strictly ascending, each < 2^29,
//          bit-packed LSB-first at 29 bits each => 153 bytes.
//   (4) Difficulty: h = BLAKE2b-256(packed_proof); achieved =
//          floor( (2^256 - 1) / h_be ), capped to u64 max.
//   (5) Verification: rebuild the 42 edges, require ascending nonces below
//          2^29, endpoint XOR of zero, and a single closed 42-cycle walk.
//
// ASSUMPTION: little-endian host (Linux x64 / Windows x64), same as the
// previous oracle: BLAKE2b digest words and SipHash state are little-endian.
#pragma once

#include <stdint.h>
#include <stddef.h>

#define TARI_C29_EDGEBITS    29
#define TARI_C29_PROOFSIZE   42
#define TARI_C29_EDGE_BLOCK  64
#define TARI_C29_PACKED_BYTES 153  // ceil(42 * 29 / 8)

// verify() result codes (negative on failure, 0 on success)
#define TARI_C29_OK             0
#define TARI_C29_ERR_TOO_BIG   -1   // an edge nonce >= 2^29
#define TARI_C29_ERR_NOT_ASC   -2   // edge nonces not strictly ascending
#define TARI_C29_ERR_ENDPOINTS -3   // endpoints don't XOR to zero (not a cycle)
#define TARI_C29_ERR_BRANCH    -4   // node has degree > 2
#define TARI_C29_ERR_DEAD_END  -5   // walk dead-ends before closing
#define TARI_C29_ERR_SHORT     -6   // closes early: shorter than 42-cycle

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t k0, k1, k2, k3; } tari_siphash_keys;

// (1) Derive the four SipHash key lanes for a given header nonce + mining_hash.
//     mining_hash is the 32-byte pre-PoW hash supplied by the pool/template.
void tari_c29_derive_keys(uint64_t header_nonce,
                          const uint8_t mining_hash[32],
                          tari_siphash_keys *out_keys);

// (2) Cuckaroo29 edge endpoints (u,v) for one edge index, using the 64-edge
//     sipblock construction. Each endpoint is a 29-bit node value.
void tari_c29_edge(const tari_siphash_keys *keys, uint32_t edge_index,
                   uint32_t *u, uint32_t *v);

// (2b) Full 64-edge sipblock chain for the block starting at 64-aligned edge0.
//       Same derivation as tari_c29_edge; exposed for whole-graph reference
//       tools (digest mode) that must not re-run the chain per edge.
void tari_c29_sipblock(const tari_siphash_keys *keys, uint64_t edge0,
                       uint64_t out[TARI_C29_EDGE_BLOCK]);

// (3) Pack / unpack the 42-nonce proof. `edge_nonces` are the cycle's edge
//     indices, ascending, each < 2^29. `packed` is exactly 153 bytes; the six
//     padding bits of the final byte are zero. Unpack ignores those padding
//     bits and never yields a nonce >= 2^29.
void tari_c29_pack(const uint32_t edge_nonces[TARI_C29_PROOFSIZE],
                   uint8_t packed[TARI_C29_PACKED_BYTES]);
void tari_c29_unpack(const uint8_t packed[TARI_C29_PACKED_BYTES],
                     uint32_t edge_nonces[TARI_C29_PROOFSIZE]);

// (4) Difficulty. `tari_c29_difficulty` hashes the already-packed 153-byte
//     proof; `tari_c29_difficulty_from_hash` exposes the U256 division
//     directly (hash is the 32-byte BLAKE2b digest, interpreted big-endian).
//     A zero hash (unreachable for BLAKE2b) is defined as maximum difficulty.
uint64_t tari_c29_difficulty(const uint8_t packed[TARI_C29_PACKED_BYTES]);
uint64_t tari_c29_difficulty_from_hash(const uint8_t hash[32]);

// (5) Full 42-cycle verification: derive keys from (nonce, mining_hash),
//     rebuild edges, and check the proof is a single 42-cycle. Returns
//     TARI_C29_OK or a negative TARI_C29_ERR_* code.
int tari_c29_verify(uint64_t header_nonce,
                    const uint8_t mining_hash[32],
                    const uint32_t edge_nonces[TARI_C29_PROOFSIZE]);

// Convenience end-to-end check used by a solver before submitting a share:
// verifies the cycle AND returns its achieved difficulty (0 if the cycle is
// invalid). A share is a block iff the return value >= target.
uint64_t tari_c29_check(uint64_t header_nonce,
                        const uint8_t mining_hash[32],
                        const uint32_t edge_nonces[TARI_C29_PROOFSIZE]);

#ifdef __cplusplus
}
#endif
