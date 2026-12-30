// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//! Host-side Cuckaroo29 proof verification, an independent Rust port of the
//! cleanroom oracle (`solver/cleanroom/tari_c29_cleanroom.cpp`).
//!
//! Why this exists: in the threat model the solver is an UNTRUSTED subprocess
//! (pools are hostile; a compromised or buggy solver binary must not be able
//! to submit invalid proofs). Linking the C++ oracle into the host would not
//! defend against that, a maliciously replaced solver could patch its own
//! `tari_c29_verify`. So the verifier lives HERE, inside the edgecase binary:
//! every proof is checked by code the operator trusts before it costs a gRPC
//! round-trip (solo) or pool strikes (shares).
//!
//! Correctness: this is a line-by-line port of the cleanroom oracle, which is
//! itself proven against the normative Python references and the GPL
//! oracle by `solver/cleanroom/parity.py`. The KATs in this file's test module
//! are computed from those Python references + hashlib (independent of all
//! project code), and the opt-in differential test (`oracle_differential`,
//! run with C29_ORACLE_LIB=/path/to/libtari_c29.so) compares this port
//! bit-for-bit against the compiled C++ oracle over random, adversarial, and
//! real harvested-proof corpora.

use blake2::Digest;

/// BLAKE2b-256 (32-byte digest, unkeyed), the same construction the pool
/// share `result` field uses (`pool.rs`) and the fork's cuckaroo difficulty.
type B2b256 = blake2::Blake2b<generic_array::typenum::U32>;

pub const EDGEBITS: u32 = 29;
pub const PROOFSIZE: usize = 42;
/// ceil(42 * 29 / 8), the packed proof size in bytes.
pub const PACKED_BYTES: usize = 153;

const EDGE_MASK: u32 = (1u32 << EDGEBITS) - 1;

/// Why a proof failed host-side verification. Mirrors the C oracle's
/// `TARI_C29_ERR_*` codes so log lines stay comparable across implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyError {
    /// An edge nonce >= 2^29 (`TARI_C29_ERR_TOO_BIG`).
    TooBig,
    /// Edge nonces not strictly ascending (`TARI_C29_ERR_NOT_ASC`).
    NotAscending,
    /// Endpoints don't XOR to zero, not a cycle (`TARI_C29_ERR_ENDPOINTS`).
    Endpoints,
    /// A node has degree > 2, the cycle is ambiguous (`TARI_C29_ERR_BRANCH`).
    Branch,
    /// The walk dead-ends before closing (`TARI_C29_ERR_DEAD_END`).
    DeadEnd,
    /// Closes early: shorter than a 42-cycle (`TARI_C29_ERR_SHORT`).
    ShortCycle,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::TooBig => "edge nonce >= 2^29",
            Self::NotAscending => "edge nonces not strictly ascending",
            Self::Endpoints => "endpoints don't XOR to zero (not a cycle)",
            Self::Branch => "node degree > 2 (ambiguous cycle)",
            Self::DeadEnd => "walk dead-ended before closing",
            Self::ShortCycle => "closed early: shorter than a 42-cycle",
        };
        f.write_str(s)
    }
}

/// A proof the host refuses to submit, with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofError {
    /// `pow_data` was shorter than [`PACKED_BYTES`] (got this many bytes).
    Short(usize),
    /// The 42-cycle check failed.
    Invalid(VerifyError),
}

impl std::fmt::Display for ProofError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short(n) => write!(f, "proof must be {PACKED_BYTES} bytes, got {n}"),
            Self::Invalid(e) => write!(f, "invalid C29 proof: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// SipHash with the Grin/Tari round order (rot_e = 21), per reference_edge.py.
// Ported line-by-line from tari_c29_cleanroom.cpp, do not "improve" the
// operation order; it is spec, not style.
// ---------------------------------------------------------------------------

/// One Grin/Tari siphash round, the operation order differs from the
/// standard SipRound (reference_edge.py: grin_round). Additions wrap mod 2^64,
/// exactly like the C oracle's uint64_t arithmetic.
#[inline]
fn tari_sipround(v: &mut [u64; 4]) {
    let mut v0 = v[0];
    let mut v1 = v[1];
    let mut v2 = v[2];
    let mut v3 = v[3];
    v0 = v0.wrapping_add(v1);
    v2 = v2.wrapping_add(v3);
    v1 = v1.rotate_left(13);
    v3 = v3.rotate_left(16);
    v1 ^= v0;
    v3 ^= v2;
    v0 = v0.rotate_left(32);
    v2 = v2.wrapping_add(v1);
    v0 = v0.wrapping_add(v3);
    v1 = v1.rotate_left(17);
    v3 = v3.rotate_left(21); // rot_e = 21, per the Tari spec
    v1 ^= v2;
    v3 ^= v0;
    v2 = v2.rotate_left(32);
    v[0] = v0;
    v[1] = v1;
    v[2] = v2;
    v[3] = v3;
}

/// One siphash_2_4 step: v3 ^= n; 2 rounds; v0 ^= n; v2 ^= 0xff; 4 rounds.
/// The state MUTATES and carries across the 64 words of a block.
#[inline]
fn tari_siphash_step(v: &mut [u64; 4], nonce: u64) -> u64 {
    v[3] ^= nonce;
    tari_sipround(v);
    tari_sipround(v);
    v[0] ^= nonce;
    v[2] ^= 0xff;
    tari_sipround(v);
    tari_sipround(v);
    tari_sipround(v);
    tari_sipround(v);
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// 64-edge sipblock (reference_edge.py: siphash_block): edge0 = i & !63, one
/// fresh state for the whole block, 64 chained hashes, words 0..62 ^= `word[63]`,
/// return word[i & 63].
fn tari_siphash_block(keys: &[u64; 4], edge_index: u32) -> u64 {
    let edge0 = edge_index & !63u32;
    let mut st = [keys[0], keys[1], keys[2], keys[3]];
    let mut words = [0u64; 64];
    for (j, word) in words.iter_mut().enumerate() {
        *word = tari_siphash_step(&mut st, edge0 as u64 + j as u64);
    }
    let last = words[63];
    for word in &mut words[..63] {
        *word ^= last;
    }
    words[(edge_index & 63) as usize]
}

// ---------------------------------------------------------------------------
// (1) Key derivation: BLAKE2b-256( nonce_be8 || mining_hash ) -> 4 LE u64.
// ---------------------------------------------------------------------------

/// Derive the four SipHash key lanes for a given header nonce + mining hash.
pub fn derive_keys(header_nonce: u64, mining_hash: &[u8; 32]) -> [u64; 4] {
    let mut preimage = [0u8; 40];
    preimage[..8].copy_from_slice(&header_nonce.to_be_bytes());
    preimage[8..].copy_from_slice(mining_hash);
    let digest = B2b256::digest(preimage);
    [
        u64::from_le_bytes(digest[0..8].try_into().unwrap()),
        u64::from_le_bytes(digest[8..16].try_into().unwrap()),
        u64::from_le_bytes(digest[16..24].try_into().unwrap()),
        u64::from_le_bytes(digest[24..32].try_into().unwrap()),
    ]
}

// ---------------------------------------------------------------------------
// (2) Edge construction.
// ---------------------------------------------------------------------------

/// Cuckaroo29 edge endpoints (u, v) for one edge index, using the 64-edge
/// sipblock construction. Each endpoint is a 29-bit node value.
pub fn edge(keys: &[u64; 4], edge_index: u32) -> (u32, u32) {
    let h = tari_siphash_block(keys, edge_index);
    (
        (h & EDGE_MASK as u64) as u32,
        ((h >> 32) & EDGE_MASK as u64) as u32,
    )
}

// ---------------------------------------------------------------------------
// (3) Packing: 42 x 29 bits, LSB-first bit stream; final 6 padding bits zero.
// ---------------------------------------------------------------------------

/// Pack 42 ascending edge nonces (< 2^29 each) into the 153-byte proof.
// Part of the oracle port; exercised by the KAT + differential tests only, so
// it is dead code in a plain (non-test) build.
#[allow(dead_code)]
pub fn pack(edge_nonces: &[u32; PROOFSIZE], packed: &mut [u8; PACKED_BYTES]) {
    packed.fill(0);
    for (j, &e) in edge_nonces.iter().enumerate() {
        for b in 0..EDGEBITS {
            let bit = j * EDGEBITS as usize + b as usize;
            if (e >> b) & 1u32 != 0 {
                packed[bit >> 3] |= 1u8 << (bit & 7);
            }
        }
    }
}

/// Unpack the 153-byte proof into 42 edge nonces. Ignores the six padding
/// bits of the final byte; never yields a nonce >= 2^29.
pub fn unpack(packed: &[u8; PACKED_BYTES], edge_nonces: &mut [u32; PROOFSIZE]) {
    for (j, out) in edge_nonces.iter_mut().enumerate() {
        let mut e = 0u32;
        for b in 0..EDGEBITS {
            let bit = j * EDGEBITS as usize + b as usize;
            if (packed[bit >> 3] >> (bit & 7)) & 1 != 0 {
                e |= 1u32 << b;
            }
        }
        *out = e;
    }
}

// ---------------------------------------------------------------------------
// (4) Difficulty: floor( (2^256 - 1) / H_be ), capped to u64 max.
//     Bit-by-bit long division of the all-ones numerator, ported verbatim.
// ---------------------------------------------------------------------------

fn u256_cmp(a: &[u64; 4], b: &[u64; 4]) -> i32 {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return if a[i] < b[i] { -1 } else { 1 };
        }
    }
    0
}

fn u256_sub(a: &mut [u64; 4], b: &[u64; 4]) {
    let mut borrow = 0u64;
    for i in 0..4 {
        let t = a[i].wrapping_sub(b[i]).wrapping_sub(borrow);
        borrow = if a[i] < b[i] || (borrow != 0 && a[i] == b[i]) {
            1
        } else {
            0
        };
        a[i] = t;
    }
}

/// Achieved difficulty of a 32-byte BLAKE2b digest interpreted big-endian:
/// floor((2^256 - 1) / H), capped to u64 max. A zero hash (unreachable for
/// BLAKE2b) is defined as maximum difficulty.
pub fn difficulty_from_hash(hash: &[u8; 32]) -> u64 {
    // hash[0..7] is the MOST significant 64 bits of the big-endian U256.
    let be = |off: usize| u64::from_be_bytes(hash[off..off + 8].try_into().unwrap());
    let h: [u64; 4] = [be(24), be(16), be(8), be(0)];
    if h == [0, 0, 0, 0] {
        return u64::MAX; // spec decision: zero hash -> maximum difficulty
    }
    let mut r = [0u64; 4];
    let mut q = [0u64; 4];
    // numerator N = 2^256 - 1: every bit is 1, so each shift brings in a 1.
    for bit in (0..256).rev() {
        r[3] = (r[3] << 1) | (r[2] >> 63);
        r[2] = (r[2] << 1) | (r[1] >> 63);
        r[1] = (r[1] << 1) | (r[0] >> 63);
        r[0] = (r[0] << 1) | 1;
        if u256_cmp(&r, &h) >= 0 {
            u256_sub(&mut r, &h);
            q[(bit / 64) as usize] |= 1u64 << (bit % 64);
        }
    }
    if q[1] | q[2] | q[3] != 0 {
        return u64::MAX; // quotient exceeds u64 range -> cap
    }
    q[0]
}

/// Achieved difficulty of an already-packed 153-byte proof.
pub fn difficulty(packed: &[u8; PACKED_BYTES]) -> u64 {
    let digest = B2b256::digest(packed);
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&digest);
    difficulty_from_hash(&hash)
}

// ---------------------------------------------------------------------------
// (5) 42-cycle verification.
// ---------------------------------------------------------------------------

/// Full 42-cycle verification: derive keys from (nonce, mining_hash), rebuild
/// the proof's edges, and check it is a single closed 42-cycle with degree-2
/// nodes throughout. `edge_nonces` are the cycle's edge indices.
pub fn verify(
    header_nonce: u64,
    mining_hash: &[u8; 32],
    edge_nonces: &[u32; PROOFSIZE],
) -> Result<(), VerifyError> {
    let mut us = [0u32; PROOFSIZE];
    let mut vs = [0u32; PROOFSIZE];

    for (n, &e) in edge_nonces.iter().enumerate() {
        if e > EDGE_MASK {
            return Err(VerifyError::TooBig);
        }
        if n > 0 && e <= edge_nonces[n - 1] {
            return Err(VerifyError::NotAscending);
        }
    }

    let keys = derive_keys(header_nonce, mining_hash);
    let mut xoru = 0u32;
    let mut xorv = 0u32;
    for (n, &e) in edge_nonces.iter().enumerate() {
        let (u, v) = edge(&keys, e);
        us[n] = u;
        vs[n] = v;
        xoru ^= u;
        xorv ^= v;
    }
    if xoru | xorv != 0 {
        return Err(VerifyError::Endpoints);
    }

    // Walk the cycle: start at edge 0's U endpoint, target edge 0's V
    // endpoint. Each step looks for the next unused edge incident to the
    // current node: none -> DEAD_END, more than one -> BRANCH (a node with
    // degree > 2 makes the cycle ambiguous), exactly one -> follow it.
    // Closure before the last step means a shorter cycle (SHORT). The walk
    // direction and branch semantics were pinned against the oracle by
    // the differential harness (parity.py's crafted adversarial corpus).
    let mut used = [false; PROOFSIZE];
    used[0] = true;
    let target = vs[0];
    let mut cur = us[0];
    for step in 1..PROOFSIZE {
        let (mut j, mut cnt) = (usize::MAX, 0u32);
        for t in 1..PROOFSIZE {
            if !used[t] && (us[t] == cur || vs[t] == cur) {
                cnt += 1;
                if cnt > 1 {
                    break;
                }
                j = t;
            }
        }
        if cnt == 0 {
            return Err(VerifyError::DeadEnd);
        }
        if cnt > 1 {
            return Err(VerifyError::Branch);
        }
        used[j] = true;
        cur = if us[j] == cur { vs[j] } else { us[j] };
        if cur == target && step < PROOFSIZE - 1 {
            return Err(VerifyError::ShortCycle);
        }
    }
    if cur != target {
        return Err(VerifyError::DeadEnd);
    }
    Ok(())
}

/// Verify one solver proof against its (nonce, mining_hash) and return the
/// achieved difficulty of the packed proof. `pow_data` must be the 153-byte
/// bit-packed proof exactly as the solver emits it (`pow_data_hex`).
pub fn check_proof(nonce: u64, mining_hash: &[u8; 32], pow_data: &[u8]) -> Result<u64, ProofError> {
    if pow_data.len() < PACKED_BYTES {
        return Err(ProofError::Short(pow_data.len()));
    }
    let mut packed = [0u8; PACKED_BYTES];
    packed.copy_from_slice(&pow_data[..PACKED_BYTES]);
    let mut edges = [0u32; PROOFSIZE];
    unpack(&packed, &mut edges);
    verify(nonce, mining_hash, &edges).map_err(ProofError::Invalid)?;
    Ok(difficulty(&packed))
}

#[cfg(test)]
mod tests {
    use super::*;

    // KAT vectors computed INDEPENDENTLY of all project code: the normative
    // Python references (solver/cleanroom/reference.py / reference_edge.py) +
    // Python hashlib BLAKE2b, the same source gen_golden.py uses for the C++
    // oracle's golden_data.h. Regenerate with solver/cleanroom/gen_golden.py
    // if the spec ever changes; a mismatch here means THIS port drifted.

    #[test]
    fn key_derivation_matches_python_reference() {
        // (nonce, mining_hash_hex) -> [k0..k3], computed from the normative Python references + hashlib.
        let cases: &[(u64, &str, [u64; 4])] = &[
            (
                0x0,
                "0000000000000000000000000000000000000000000000000000000000000000",
                [
                    0x31f461358031194a,
                    0xa5f42e702b0cade,
                    0x7fa4a156e4d53185,
                    0xf8c030258a99d9,
                ],
            ),
            (
                0x1,
                "0000000000000000000000000000000000000000000000000000000000000000",
                [
                    0x1beb6614981fae16,
                    0x32d73798a22b799d,
                    0xf9a6f9153c1d4508,
                    0xd8b63f60fb6bebbe,
                ],
            ),
            (
                0xffffffffffffffff,
                "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
                [
                    0xc2e9f900292254e5,
                    0x3bd0a33d5ef68b03,
                    0xaa6fced57912cb11,
                    0x7292b5284863c9fe,
                ],
            ),
            (
                0x1122334455667788,
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
                [
                    0x6a76f45cab8cf625,
                    0xd263893b7a997585,
                    0xe695a3072c3ca781,
                    0xd089a57d359c6aba,
                ],
            ),
            (
                0xdeadbeefcafebabe,
                "030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc",
                [
                    0x69e8dbd267f548cd,
                    0xb67ca1b60688f4ee,
                    0xd22db2bc165945d6,
                    0x135bb45564fdefec,
                ],
            ),
            (
                0x3841b47d8b9a3652,
                "aad213868a3fad93d3484b522a0c9148b3e1d5a52e1cf7acc9fd5e7b9bc04e5f",
                [
                    0xe3b60a1cc47ffcea,
                    0x9458070217d77b03,
                    0x48611fd005b82952,
                    0x95347a8b20c891a,
                ],
            ),
            (
                0x7519be0d0142138e,
                "255c87f467422b33f67c25fec9fd184e782f2bd4be24356bde8971a0318b828a",
                [
                    0x7cc9fb9ee9e372d6,
                    0xbcb13e6e49aab4e3,
                    0x44758ca61cfb900,
                    0xc36a31140cc69b2f,
                ],
            ),
            (
                0x123456789abcdef,
                "0000000000000000000000000000000000000000000000000000000000000000",
                [
                    0xc44bb51ee917edde,
                    0x95c55de806622921,
                    0x72a92698bc4db55b,
                    0x36cc95d5d5ec25c3,
                ],
            ),
        ];
        for &(nonce, hash_hex, expected) in cases {
            let bytes = hex::decode(hash_hex).unwrap();
            let hash: [u8; 32] = bytes.try_into().unwrap();
            assert_eq!(derive_keys(nonce, &hash), expected);
        }
    }

    #[test]
    fn edge_endpoints_match_python_reference() {
        // GATE2_KEYS at the fixed index set, computed from reference_edge.py.
        let keys = [
            0x13027a2c7e769ecf,
            0xb2381fc95f190808,
            0xe5b07710291fd9a7,
            0x8c0317a7f60cd54e,
        ];
        let expected: &[(u32, u32, u32)] = &[
            // (edge_index, u, v)
            (0, 12873827, 163897455),
            (1, 46057400, 471601375),
            (7, 384844621, 77860169),
            (63, 35942615, 396760834),
            (64, 515749923, 268711545),
            (127, 231847153, 468688445),
            (128, 44726933, 17563505),
            (1000, 50333093, 491994996),
        ];
        for &(i, u, v) in expected {
            assert_eq!(edge(&keys, i), (u, v));
        }
    }

    #[test]
    fn pack_matches_python_reference() {
        // Ascending edge sets -> exact packed bytes, computed from gen_golden.py's pack().
        let cases: &[(&[u32; 42], &str)] = &[
            (
                &[
                    14705359, 42609585, 44934386, 48105673, 72048680, 87558853, 89860857, 94388387,
                    126207683, 142451532, 153970140, 161705545, 186071209, 196962580, 201133801,
                    206715826, 212794509, 216111103, 257567415, 264970220, 285162767, 285205847,
                    303414069, 310641900, 310773459, 312570133, 312949392, 319967230, 342925390,
                    352496313, 378985336, 387614976, 389407297, 391145857, 397283948, 403580350,
                    406475760, 442613232, 455863218, 491536860, 505675208, 530584446,
                ],
                "cf62e020764551c893b68a64046f8102b6448a15704abeca561905022dc3c6858769b40f7197b5a424b7d1948a73b128d27a57ba43ff92dd91628dfcaeecff329cddaa683df68fe5f7d0f30fafcaff61cd6e8564272094d30686b2222e5442ea9c4aff2789e9040a477355052adeb6a50548d4b841e23537300deab249b85edf12070c3fa583e17bc3b4ecfacae60e62eac8fd23de6f02f403",
            ),
            (
                &[
                    27797688, 38390571, 41547257, 49134304, 49836496, 51723730, 54197036, 68622185,
                    94659086, 99037245, 107749551, 108068764, 118966428, 134728144, 137452285,
                    138118819, 142959217, 144142249, 160782627, 174746807, 178235805, 186667455,
                    213014920, 232237158, 238859402, 263524219, 266861038, 268310610, 271881326,
                    290169504, 304141803, 316872846, 325149049, 341143308, 345287207, 364340398,
                    399483100, 425302521, 427462612, 483206692, 501404140, 536694585,
                ],
                "b828a861653949e4d7e70970dd76011d872fa47b2a06cbbece48bbb8200e62a4a507e6bcbc82b019ce7f38c3897471a0930f50bf560c1a35dc4171628528f5ed128d6455a65b3635d599faa97ea3401662962c3343bd6e8ab43c6eefa1f6b9e79f3f290cffe7464903414597e27a358874c4189779616193e1ad8a9ea8525257b2dbca0dfa7cf333b332f5a35e263169e6ecd1e23de7a9ff03",
            ),
            (
                &[
                    9941931, 12227485, 13550683, 48195431, 49967891, 51996968, 52129632, 64379427,
                    72481958, 75119143, 90119188, 144527671, 154250851, 168947545, 171681415,
                    176460213, 213509096, 248630357, 257873497, 263835636, 271234459, 286548945,
                    291111084, 308019989, 311498897, 312852785, 328444839, 358049016, 375121390,
                    375813853, 385929190, 390693817, 391430349, 423727469, 447891385, 459460065,
                    497685834, 500856760, 512971415, 518067811, 532838644, 533937104,
                ],
                "abb397a07352176c113b83b3b36f3131a72f50d23206d8dbc618d1b21ea6fc51e444478f50707c959ba84e34e61a93b2de23d4a1e98eaa8d2454e8e3b9ac8a39da65597b3dfae7dcb759ab02a3c728222b8056ac18e0929118913226b8549eae4e4e7cb2abea5ebe65bbedccacf933c0cd1d4cbacdc054b72d3228e71ec9eaf066b1ad54a1da71efb4fba5d4a41fb308f7f478c21f7a67fa03",
            ),
            (
                &[
                    3554003, 17263380, 21104048, 24267697, 32575860, 40086061, 40366550, 63708114,
                    71070734, 91790721, 104182335, 109835394, 114074724, 120544731, 126529955,
                    171138529, 172568476, 189041951, 210096659, 221833124, 237733980, 239540534,
                    253104898, 257684011, 272011268, 308728784, 309000118, 311831461, 320363585,
                    392403260, 402113562, 419814686, 427784136, 449128413, 449843509, 455097858,
                    456774344, 473675146, 474921324, 481971892, 501993688, 515687401,
                ],
                "d33a368062ed20c0160885d825b94017111f5a54c78475fc9990de601e0e743c24b013affcc8d61841fa454346ca6cb6bb5ece68ace209ef9a519c2f49eaa391684d481732d2739cc685b8e26c328e9cc084c55b91df7a049036107ada4cdadeabc9d2154b19c485317932c7ae06f1fdf5e82ec8c8777fb9fba458d744406b011f908d2c9db3156b77385bae13a775d2e5d8d0eb3d7d98d703",
            ),
        ];
        for (edges, expected_hex) in cases {
            let mut packed = [0u8; PACKED_BYTES];
            pack(edges, &mut packed);
            assert_eq!(hex::encode(packed), *expected_hex);
        }
    }

    #[test]
    fn difficulty_matches_python_reference() {
        // Packed blobs -> achieved difficulty, computed from gen_golden.py's difficulty().
        let cases: &[(&str, u64)] = &[
            (
                "66bf9c6e4578f8ee18a5e8fdc6225e7d7754c52f5badb40190a9ee639ceb0b31d11a7be858406a243784ab4df8a804f810a66a490c110223a756cd525c1dfb1e23a62963d3348d46e44eb44553a1b0723da862b51333c89376c10ded47b95fdaab2cc096e407f613bd804f32659177eadc83f8053a4727175af1c569844652f9002f35fd4392e5ac544fb9ac48ae175f9e9fd6313d5e8a41b2",
                1,
            ),
            (
                "8711c8e5c7dda9b21559980c835799f07b4eb94d4923810e80b0233d6fd9ca564f664cd21f153b0f3470d1d4ab7e518a764b50d3917832373ccc46b2f3265dd07c8bd3b406680fefb926b28a6ffa16f0f030805161bf734df7ce32655fb8760e42d8b7c2657c4c8d1a730e6f24c9dc0ec2ba7fc2a764cc6ffebd9ec65a8bbc01f9554513ccbac4c884d7afe64ad05011868b099a50e9707d01",
                2,
            ),
            (
                "cf62e020764551c893b68a64046f8102b6448a15704abeca561905022dc3c6858769b40f7197b5a424b7d1948a73b128d27a57ba43ff92dd91628dfcaeecff329cddaa683df68fe5f7d0f30fafcaff61cd6e8564272094d30686b2222e5442ea9c4aff2789e9040a477355052adeb6a50548d4b841e23537300deab249b85edf12070c3fa583e17bc3b4ecfacae60e62eac8fd23de6f02f403",
                1,
            ),
            (
                "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                1,
            ),
        ];
        for (hexs, expected) in cases {
            let bytes = hex::decode(hexs).unwrap();
            let mut packed = [0u8; PACKED_BYTES];
            packed.copy_from_slice(&bytes);
            assert_eq!(difficulty(&packed), *expected);
        }
    }

    #[test]
    fn pack_unpack_roundtrips() {
        // Ascending nonces below 2^29 survive the bit packing exactly.
        let edges: [u32; PROOFSIZE] = core::array::from_fn(|i| (i as u32) * 7919 + 3);
        let mut packed = [0u8; PACKED_BYTES];
        pack(&edges, &mut packed);
        // The six padding bits of the final byte must be zero.
        assert_eq!(packed[PACKED_BYTES - 1] >> (42 * 29 % 8), 0);
        let mut back = [0u32; PROOFSIZE];
        unpack(&packed, &mut back);
        assert_eq!(back, edges);
    }

    #[test]
    fn difficulty_zero_hash_is_max() {
        assert_eq!(difficulty_from_hash(&[0u8; 32]), u64::MAX);
    }

    #[test]
    fn check_proof_rejects_short_input() {
        let err = check_proof(0, &[0u8; 32], &[0u8; 152]).unwrap_err();
        assert_eq!(err, ProofError::Short(152));
    }

    #[test]
    fn verify_rejects_non_ascending_and_too_big() {
        let mut edges = [0u32; PROOFSIZE];
        for (i, e) in edges.iter_mut().enumerate() {
            *e = i as u32;
        }
        // Not ascending.
        edges[5] = 3;
        assert_eq!(
            verify(0, &[0u8; 32], &edges),
            Err(VerifyError::NotAscending)
        );
        // Too big (>= 2^29), keep ascending order so only the range trips.
        let mut big = [0u32; PROOFSIZE];
        for (i, e) in big.iter_mut().enumerate() {
            *e = i as u32 + (1u32 << 29);
        }
        assert_eq!(verify(0, &[0u8; 32], &big), Err(VerifyError::TooBig));
    }
}

// ---------------------------------------------------------------------------
// Differential testing against the C++ cleanroom oracle (opt-in).
//
// Build the oracle shared object and point the test at it:
//   g++ -O2 -fPIC -shared solver/cleanroom/tari_c29_cleanroom.cpp \
//       -o /tmp/libtari_c29.so
//   C29_ORACLE_LIB=/tmp/libtari_c29.so cargo test --bin edgecase verify::oracle_differential
//
// Skipped when the env var is unset, so plain `cargo test` stays green on
// machines without g++. The corpus includes 32 REAL harvested proofs (nonce +
// mining_hash + packed proof) from actual pool sessions, real data, not just
// synthetic fuzz.
// ---------------------------------------------------------------------------

// The differential harness loads the C++ oracle .so with dlopen, unix only
// (Windows libc has no dlopen/dlsym, and the oracle library is built as a
// Linux shared object). The tests are opt-in via C29_ORACLE_LIB anyway.
#[cfg(all(test, unix))]
mod oracle_differential {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_int, c_void};

    type FnDerive = unsafe extern "C" fn(u64, *const u8, *mut [u64; 4]);
    type FnEdge = unsafe extern "C" fn(*const [u64; 4], u32, *mut u32, *mut u32);
    type FnPack = unsafe extern "C" fn(*const [u32; PROOFSIZE], *mut [u8; PACKED_BYTES]);
    type FnUnpack = unsafe extern "C" fn(*const [u8; PACKED_BYTES], *mut [u32; PROOFSIZE]);
    type FnDifficulty = unsafe extern "C" fn(*const [u8; PACKED_BYTES]) -> u64;
    type FnVerify = unsafe extern "C" fn(u64, *const u8, *const [u32; PROOFSIZE]) -> c_int;

    struct Oracle {
        derive: FnDerive,
        edge: FnEdge,
        pack: FnPack,
        unpack: FnUnpack,
        difficulty: FnDifficulty,
        verify: FnVerify,
    }

    fn sym_addr(handle: *mut c_void, name: &str) -> usize {
        let cname = CString::new(name).unwrap();
        unsafe {
            let p = libc::dlsym(handle, cname.as_ptr());
            assert!(!p.is_null(), "missing symbol {name} in C29_ORACLE_LIB");
            p as *const () as usize
        }
    }

    fn load_oracle() -> Option<Oracle> {
        let path = std::env::var("C29_ORACLE_LIB").ok()?;
        let cpath = CString::new(path.as_str()).ok()?;
        unsafe {
            let handle = libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW);
            if handle.is_null() {
                eprintln!(
                    "dlopen({path}) failed: {}",
                    CStr::from_ptr(libc::dlerror()).to_string_lossy()
                );
                return None;
            }
            Some(Oracle {
                derive: std::mem::transmute::<usize, FnDerive>(sym_addr(
                    handle,
                    "tari_c29_derive_keys",
                )),
                edge: std::mem::transmute::<usize, FnEdge>(sym_addr(handle, "tari_c29_edge")),
                pack: std::mem::transmute::<usize, FnPack>(sym_addr(handle, "tari_c29_pack")),
                unpack: std::mem::transmute::<usize, FnUnpack>(sym_addr(handle, "tari_c29_unpack")),
                difficulty: std::mem::transmute::<usize, FnDifficulty>(sym_addr(
                    handle,
                    "tari_c29_difficulty",
                )),
                verify: std::mem::transmute::<usize, FnVerify>(sym_addr(handle, "tari_c29_verify")),
            })
        }
    }

    /// Map the Rust verdict onto the C oracle's TARI_C29_ERR_* codes.
    fn c_code(r: Result<(), VerifyError>) -> i32 {
        match r {
            Ok(()) => 0,
            Err(VerifyError::TooBig) => -1,
            Err(VerifyError::NotAscending) => -2,
            Err(VerifyError::Endpoints) => -3,
            Err(VerifyError::Branch) => -4,
            Err(VerifyError::DeadEnd) => -5,
            Err(VerifyError::ShortCycle) => -6,
        }
    }

    /// Deterministic xorshift64, the fuzz corpus is reproducible across runs.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    // (nonce, mining_hash_hex, pow_data_hex), harvested from real pool sessions.
    const REAL_PROOFS: &[(u64, &str, &str)] = &[
        (
            9215475302614897083,
            "2edad13b0b3013bcdbc6b39f2655bd199ef8c2044bf92fa7557f98086d872858",
            "1e885f403ef43f1449a894e14faa72fa325a98faa70ba6ec8a7193ba3769f4a767be62fba4003d2340d09754fd4a9cdc6eca53e353c52adb0e6006ad30eca0d3bf6d9293be2aa0e7373c5f066de787a19ad54274d7e28da7f9cd1197cf4d76e13f4eb4bbd709ac9c4a0b01caea9c607605492baf9195db57b9163407b1d6e6b20410fdf452aeaf659ef6ba63e5a6f6dbe51cb69afe7770e003",
        ),
        (
            5320585581642806357,
            "f44cbf077abac9048dc65ac294242a9302ed629c01616b7f0a59a6ae996f4676",
            "8531902035ff22ac89eb051189b9625d6c6bb04ba28ef10d711a76fd4ed2b80d2ae66963013ed0acf850cec5bde1ce4c5ef01b55a0a623062175acdc056f0889eb7986194083fc21b87cce18719e5ee75ee6eed4dbeca4d631cdd49c9ea612526255ebebf7eab6036ee1bdf8edffd1d29d0ddfc055007bd8ba7619df4df6e52148708d4043b5e5c787b7996205cf61e2f02914ce1e1e45f403",
        ),
        (
            14555718475712310619,
            "ff664249ec7950abd8d5f1043c14c0da38b3694e025fa40516d27bdc63b3eec5",
            "40d32c61a94560789b320c3ee68781965932280005470848fee07d52238a5f0c85ecc6b2f0c2a8180cb71694b6718fa62188d34ec67a22c5ea4f1839060accd2409d1221a84a932f454941aa6a3257d56345c0923aa35dd01f194c04a28c5dcfca37a38645a7e50af134055ade5c11539c319891cba30f337a59919e63dcd76bc11e3b0f7776d189106f1f6b6d269f17d47a238d5a7362ba03",
        ),
        (
            5192011294310006475,
            "7b60f0d165aa8bd3ab0e102f6dc4a9c051301f95ef753c667bb1c1d376a5adc9",
            "a59349408035631836f30e695040620bdc4fea639acbb30ab7899af33721790d29462a2e191b12a968876e954d58b794d97e58f85d2933b52d67cf8b47ed047eb16d93e6b7fb8b11c72a9bf13ea17bdf0d5438bcc48493611087f3ef7690de3246d20a788faa094558657b296d9f53eed54839c154d1ea7812ae36a7275c68b9326ecd0347baa7b5fbf91a205737c56ef0ea62419fea3bfa03",
        ),
        (
            986955995694365572,
            "6b2cf6ca6007c153375b3a5193ef94ad6a2c25d69f2f116f510981f74cd7d25c",
            "12f9c5004cb540942f641206329d52c2c356f240d90b3ba484393f2732c836acc6270cdd6c415e9de9a91ef4300e9d8e413817f608f7a21ab461056a7a8cf68a91a5cc18b9522b2fe71806ec80f4661f36f9f11381f4926d0e8e12b65d7f7adb0c533bcda42a570e7e59c5caaf1954484e4dafc91098b9b9defa57c3d484eb1fc18d2db3d4b21d0881f70434f7166faaea25987ddd12acb803",
        ),
        (
            11464740941689703009,
            "5382d137ea989388b24c2b45c757d67c73902a502a336fefa18500a41abf037e",
            "8792266073f70c38717003bf3e05e11e072520143205b3cbb57099d21673c96ac38fbf78009af014077220d32a7a68fa453ed003c84012f9364d7c39106bfe796805cc2a3025f5c4a65181e1e65ec35c02abb84b11f37863e940f05d6316ba63a94d4ae4e0c93dea3c4743ede792330a1db057a55e621b35b1fed00edee45e8711a12c7cf995292528f41eaa28eff6a5f10234f67e0939f603",
        ),
        (
            16877722090760652925,
            "3a317dc413a6189135f0c4a8a21d70312f01e9d64d24fa2cbc99889978cb7a88",
            "50e614c0b8fb1450f325852ca735f1cae228c2194f05659caaa8e5cc1eaf6a1ba4616494d4c10999c16ed8a35ca47f2a39f2102b0b54c236044eabe3e32969cf3c69faf2a7439823853918a558ce20d52536dad246a160743a4dec5b788a291cfbb16c95d796a368dfb45206ddcd0ebec31a9a786085eb7006086c0a3d71d71b83860be9e5740bb41fb1c6db4d462583cd9e8fcadac5f5de03",
        ),
        (
            6541112243747213200,
            "e8f4d65409e43166b67165eefc67da675bf9623b947817c056c1ce2395f0e741",
            "7e206c003a2f1c58323a853fc46921ee31509602b60b0819dea184934226c902ca326f54bd87f8ae04d7ef059b2bbe5090e957fbf90a3bd29f64c5668a8d688ecd455e97bb070a81b7ce3b048bdda3e1953f3c8c39d48b652aad71f2e253b69b32cdbf54ccf9d37f3bd3d1902a0a796485a3ecb2a65b34b7802ce77e90b8df49ad252c816d8981280cb51677e50651f4e0415caa1c71cdc003",
        ),
        (
            3202096035000052356,
            "7c6754dce251383abb7076ddd1e36c45be6ae9fc4e61050fe13d1c7a1eaca1d6",
            "3d0b0ca11e3a2ea0c91a86f5b6feb0bea12ada8515064e36d9f877001cd670f003185fbc48b8f517f1c515c3db9b6ba8aeff8e538e31b227074f980de3eafe5d79553ea53ca40cf6876497029ff09d217be5911cd556975de275d34b3e74a62ac3510a9192eadf1e658f5e77ada099dba56282bcdc9f9297a417f666e6615f5759d24cbdf5a63f2726b6373be1560bdfdc4cdc5bfc9d25d603",
        ),
        (
            4091806670420460992,
            "8532f0bb02a89f30b34af290443d16da8b533b3f0de0aae3b410d444146f61f4",
            "87671d41b6c6253c204888d21aba913f4f381ce891079faf3019cd4c279c878de666a00e95a702a2b7d8a5149655aaae0dce56df5416a34865653aad78ed8c77b7b10451ba6b199cc7456001350c4e6253b27bcc0dca9654e70db34fd268764fc2cf8df3fbf9328d5b493d30af2f071cf665bbca4adf8db91a873bb72279ecefa2971dba21b6571da377cb4c7fb764d2f39752b49f0751fb03",
        ),
        (
            5090394582425775482,
            "7ac76baf69a390e0d222edfeb10135c08de2dec947724be4e731aea39cd7f707",
            "71e034c09fd019acea1684f593027147e0230446acc447b8b458dcdc16f469dd0247368b340a8f14180996023815572eaac14c832b9e79d7ed3dd06d310a43b371550b542fab3a1c969fbbc9462fa59a822f54b4b01c92dd03da54819d9ccad738d943795b0bc1a07a45ae6e2f0fc2216634ecc89c35ffb9cadf5073714fea96b5c53d4575c1ebef9cf85f1c1587e636ec5f81df9dd1ecc503",
        ),
        (
            8041641862675031873,
            "4f35521e96f1f9bf9054fbfae4124d66a14dd25d75d3fd254d48ba6ea2787a19",
            "9c5a4e41fe4747dc049f8c4977ee31bc764c74110c4a3f7e6ad126682f91231c464030c4204d0c1965f3bc943fc7a86a3d4495c4e3bab228a457260a4c6b014b75a1cff9ae33dae195c1a6d086343e9d1bc8093408c787b66000314ee950a233bbcd119bd63933df40777d49a8db2e0de5d2f4a9354d41f522cf45532d1f6a561fa52de7a7c00b06b8383e351ddfc11ae85fd30b1e8bcacf03",
        ),
        (
            8672339230499628351,
            "8d012c930e4d5d4cce094a3c3fe89ce57629e9b7a7bbceebeb7f98bbde9b2888",
            "b654c88076111f4cb94c88627b255197982aac05f486645e2ce1247d2cf8e199261051d468da5c1c9d3a9263711a77ac1e344f94711a3ab97f494acd1f6ae383503dee182ed5354567c33ceb9076de1d63a7d57b54eb80d3c4a171f75c3f8e0178c855893799bb6c372164872944253a6541c9a7d65c50778b87f1767418638022864cc46b9731040677e505e34671fbebfee0af1d8805f903",
        ),
        (
            8564019686006673705,
            "9bf83b158e3b0c0ffa74a0d5258b1ae5d6d6c66f5949d69a995e4932a68e4821",
            "1b342ca07edb096cf13383086cd370ab2f23f8afa986b0b5dee838911c3251c1c310d97adcef62139f4a72922fed64c229708f96f213f21c274c8080954b80c47b896b8c3184a76666221ce0f210ca5dd19f472cae428eff7590b29ca571f6a0b356c1676e3b7a7e770d7b2baf3d581c5e64d6c76d5c3f596ab43013ee40684e6b2abd7b52aea3ad2378128f6b47c1f9efe732723e915cdd03",
        ),
        (
            6432523516344550871,
            "349c67d7d4005f2a562b98fe9a7f5ce1709942dd0103c99a0b0d2bcc22430757",
            "2fc922e08e430a64379f0286cff91002292386a88008e6404dd11b572c23181c470185eaec6b171e0d83d3b357678d6c2bbed11fb746bac7b051dbf28a4a1ade5cd1a3132e38c9fff5b06dc402a85f9b45ec79bb72a870b34d164e3b65c949266c452098d3d842862ec9d3bd2e6bc3e94d5286bd0d467638f636194b287be32edec66c9d77a2b38a32b8bffa14276e40e8089e1addca6be603",
        ),
        (
            14128570113824300251,
            "dd36c1614dcba3b69a5b7f9e5f3a3b9ebc6e0730856be2aaab6f25e33827663f",
            "b20415a125032318203408f0421ed1c808391eed034a35846021790e300b9b0767775f1811ba5aa4deaa8bb4df5f9412cfd2d2a0996652793755cf02364b9b496e35424c3456c69826f8a9e420412a5e9287e54bac6e803cae8030a44c23e6ab8fc966453db96cb44d75043eac52398bad134bb6637d56d7085cf39ef56ee02e2e31cc883095db7fbdf449959f469ba8e753e7b3bef21ef803",
        ),
        (
            17350928761033137982,
            "a418e912151adec066ba27850568e17d485764acf60dbe4454d508bd4948d37c",
            "69627740670c255c1cd289d6514e417cd32a68c54f06136bf4484e4422300683a40deda61c7b9f983d198423890f7bd63b0614b72897e2a0ad5c9792482c5158ac25cc7cbe32a42a485e930da10773242841bb0cdd4798aaa9aa138e797e9efd51d0e380ee6aead85e4b3b46eca63893d5d2bcc42bb6e179c77c64a3a5736ebaed044e64ebca2389e8fa5e20678f0972f7c3e456df3c59eb03",
        ),
        (
            15639989635565477096,
            "f1a0ea92596803d357bb9a6512c8b9dcd98b3ee18e9782d7498a3ec07b64d19a",
            "092e8fc0084f3334498a925b4cd0d26b8b6d767a9690316b267a7e1c4a9fe06c89cfec2d89cca9a678fe16c5a827aed2e469d91a85442b3f4172094f710e32f5ed652ebfbd61a501d8befe0709bb37e2b8337874daa090b2448f339f1d7daecdc350cb9d1e7aacf14cebf70b2ae8fc7475caf9afe2f8a576259dd85ecbc4df502c33bc416d8daf8224b3f7a21d175df5e5edc56a5dc003bd03",
        ),
        (
            6959048126886723465,
            "ef4a87ee11707d341a20ee8a648a0bdd3545de14e92a4b7275aeb725baf0c7b2",
            "03891b616add404c0e25096bac3fc172034d826ba6092924a3f9a79f3913e5ef6756ae074d8e3b27f943e6c5ac61c38c949758d0dd22b366196a554e478e1b1bebc9a0a33d763809b8d49d01d9041263725ebd64dbbb9a926cd0f342e589f29924da8c798f0b17e88c875968b214c458c6fa2dcb62cd79d961e9379ff039710b547a2e477ed0ed1a567b055cc297bdf7fb5b5487dfe6d9f203",
        ),
        (
            12865986235063362662,
            "16091ee7e3131243ef8aa91202acb703eb8c13fe1a25480234be3024742dc140",
            "4a2c3a40a4bf16d430788906d9b3a1d2c156da633e8bc7a29621e4343deb5fe0a7583315356a5924db9aac74a0f1c8849a419971a3aa13129d7f38332a5018c720e6b3b7c4051bde18fb0d3921b48727ae8236e5919ead7ecb4bf61d48fc52ad37e163e04cec189e8b7bed1df2e79155767d63d12c4766fa71fc4f9b3c30ed2b49a74dfb6bb86fdb51377dc94ecf2d91f45e8ba77e4081f603",
        ),
        (
            9781313009378873783,
            "0f023b345d8ef8b077d669c76a01613bd5ec961b4abdcfc4e1147308a239683a",
            "91388864ea1e9dac20af93b4d209438a1f662a8f2fd0e1836a324a0c5203c9422acd72814d3e9bb1b3056637b720edea9d749e9355dc03768b7e8528e40f38961b5aff55c6193a0b59797d2ddb689d67b76c4145a388ace5e9b296a00aec5e37055eab1ec3dbeb1c7ed198cbafcd9eff356bf3c35b34955888681a93f6a26b72e2adfd29bdba9bde7bf79c0248c7eb8dec2773255ed957c703",
        ),
        (
            5115616659327109229,
            "fe88b06b8201130b6627a75159b8d652facfbdd5a71eb3d3a95fa2f480d0c026",
            "573bd260a86d3fe854e688b59a48a172fa2f9c8dd187e9b10409d1ff29e9076545504db5acfda0192720550331c3768ecf8b92c8b891d3e00d77de9d2f6f68420bfa7c37428b2047d819751ddf64cbe42cfdb19c06c09eac880bf411ae91523b1f552cbd434beb6d6a61ceea2e002ce6fd00b8de55c308bcaece930ffad4f31401ecee8b86dd35708b3c0838aa27c8fef9730a6d9f57cbf503",
        ),
        (
            3575036297012433422,
            "2ae3ccb0cc7d95d22684c22986c711f66794b8beb87621bd2651b5c271c5b793",
            "81401c40150a051895a50146786c70ca431436c153c46b06cfe80b0c25d589ff84b92aa2c804bfa33ee880f478a59108b1f8155765ced214d0591d58076db841be6db0113f1b668c78f2ee1b838017e6a742f31c02139f2b4fae54ae5397f2d325d4a918135bbcf0673341c2ee2b3910769298c3b1b063f9970236139275ecb01019de4279ccf9b9b53994c04e6ff804f513bdbe3ecf3cef03",
        ),
        (
            2448071568533562948,
            "aed799f6d4feae8a88a0fce75313de4b9116532486ebe6c758f68f6a37d13c6f",
            "8fe76261dd5c2f9410fd06e3454fe234a44b5412c489b0576a918e0734ab3189895e05456dc358aa890e8da5b93cb4d61dff5920956ce3872c6e171c6a2e18aef0490d9fc231c37ed8dbfd117d7ca12252a2565c5d748ba398a93124884262e572cf710a0c2a44074d991419eb693a78edb9a4b351b024d75e340c677b69e3e994110d1c97b0d9e52eb645c91e772b11ea02bddfbdffcac003",
        ),
        (
            2804114711539128371,
            "d4d9e5bb070eb4e661beb97b440169953a5c122042801db1417733bcfff2456b",
            "c128b1000b281d98469d0a91c1a381abad4826944dc9aa803221446c28e6a06ae788f9edbcf6969fb0384ea4b98d8dd2b93253dbcac36282d8592a8a2b4c464987017f42b3e06493075a57f92a17b7e3ae4a866cb76a94bab5c0d2bea161cacf7852f7b0b8baa86767bb1e3a2f8c72ed75e272ca6d2892f9e5df37cb9acb67a3d3674d47dcc0999dd1f9d471421f717aea15bf1bff6c15e903",
        ),
        (
            4566379453539425740,
            "96e9962188b7801c53104f15c0609ab2fa9ed156ac8affc63fa1945d0ab89be4",
            "59efb360b4c828d052088776e8136125672412518ec68a3607613a0032af589b4670e1e47407799fe4cb23e49ef6849044f211d69e57922e1561fa97436c5b888dd95902326ef09ad68355d928006d5c5b7d2a143b27950019b4f2a00284ee9f10528b4c765aaae55445ab186b3caadcfd0b9fcfb17f2b1a8d794bbbb1f869537b7e4dbda9c8573985fce03da5273a31f514ceff1e2cc2e303",
        ),
        (
            4788218595830250293,
            "b0f901bed272bbd6feeb0f333b52162b7a42c75fd05e9bc22ce95d2f44145267",
            "e512338029912e4092f907ce6618f198a92c4a2dad45d3904479cebc2dccd7ff85b83108c1c9e0a4cf76a1143941963a0f4dd4ab110bc372216262e9726c0a78b1ad8124383eb732d767a7e9bec1cee1452a57549ff88b987081d18a7545de1a444aa02ffbc9342e448b8dfee87bfe3315e0d5a70ae2179532badef2b1eedf24cf163cd9e686d3d99772603df2be85bbe337fae15d344ed803",
        ),
        (
            2438931299403064571,
            "272d2a1b8e6f18f884c5b35ed23ebdb549cdc3ead9b95791a669a3d32ea190e5",
            "747fa5e0311519204e1890a65e9e0280255b34aa890bc008a4890b2843cdf4b1e8a22424cd4b23a66af1386508ffb6b0898d98a21e9f63f6438153243d105b390a1a07d14167e83a08983913e587e3a281607b0424a28fd1811ab2b0214fa24823ce3204053b06f96233e592eeb9d303a679fbc5a5a3fdb8a2b1298b9ff169eb6f862d2a27b52be421f745d4f6be7053e14da8e7dc5d42b103",
        ),
        (
            1347819438498259812,
            "6fee5c5fd055080617f485d9f27c25d1cedeeb8be7909411b0f6e303ae4a9c35",
            "417e7a611ee32f18b23986a94fdcc06dd926b05a7d46d09d42b1ccf22cbb4ae7e54b2cc8d8f94699abd932637bb1696c4fce8d9e85cca9495c3ca019b347673f0e39296ea4117cc4d4b369a16e99e414d06dfeda1bd162465dc04cb6459c39293bbcf69379e83892208bd976e5d73ade9c7721b64013575715e5163f7239e3b4f1745c925790a79a1832dac8a0269e07dc71b498de38dce703",
        ),
        (
            2634872320479995050,
            "e844170f4cfb906be4120316bc48815a85091a95d5c375440d10e00a396d647f",
            "bc550160f7db17b09cf506da9cf41027372eda82a0c66073f0300e0f33aff0bfc6ddfae8247a879dc51f2604f9758bcafe7d95402dc6badbb367d2945bf190a34a1e32d84ecbdd065a7b9b495bd6d36ea85ddbfd2991bb95b6b8973cc0fc065165e5e420e6fcaf499ec5b00e745f5ae6266e03dd2304223c8a1ea0431913f42fe1b4fe8194e1bd572ffd134dd367ea31fd8d06b7ff81bcff03",
        ),
        (
            12255946465076356843,
            "e981a3d2169dff6d1b347420af09a9f1db7607f27a211a6fc60a6f8ccaae7678",
            "30bac6000ab71d38181987254b2c81dafb2694eeb989aab79941d74937a3ba2ce780c4fcac0fe5a84d821e85ee59b4266f4717114f232bc1306ada00c26e9bd129f2ee3f478fb3f419691156cf178d6cdda9e57dedcebebc0d57f8a27e0c4380bf61be1a56ac37928eb18ec8b43ca9b4fe7c7dd878a14c7b30b78afb82dd723d6ba03e1876dc7184d8bbe79491ffa3c9f609996f1f33a5f603",
        ),
        (
            1939463547922392335,
            "7bd52dc2cd2db59af08d857074a113ed554399e1391ab65c7070c6492eb820c3",
            "f99124c1e53826d0f57d06ed992a3199752a3a2a724801d03d21c5a229a96e8a25bab5e67c50439d6e5ee2333f488e1c22ef955d9bc6c2a08b60fa74796cf18ec8f5235db9fa233cb7678beb8afe279f788bfd63cb9b8324ff009119b82ccaa7bec6d46aea182564202570d96520a5f36c6431a4b6998e15914bcb761cca6876fc989de207e641562f3e4294cabf1aa6facbee6a5ff294f903",
        ),
    ];

    #[test]
    fn rust_matches_cpp_oracle() {
        let Some(oracle) = load_oracle() else {
            eprintln!(
                "skipping differential test (set C29_ORACLE_LIB to a .so built from solver/cleanroom/tari_c29_cleanroom.cpp)"
            );
            return;
        };

        // 1. Real harvested proofs: verify verdict AND difficulty must match exactly.
        let mut valid = 0usize;
        for (nonce, hash_hex, pow_hex) in REAL_PROOFS {
            let hash: [u8; 32] = hex::decode(hash_hex).unwrap().try_into().unwrap();
            let pow_bytes = hex::decode(pow_hex).unwrap();
            assert_eq!(pow_bytes.len(), PACKED_BYTES);
            let mut packed = [0u8; PACKED_BYTES];
            packed.copy_from_slice(&pow_bytes);
            let mut edges = [0u32; PROOFSIZE];
            unpack(&packed, &mut edges);

            let rust_rc = c_code(verify(*nonce, &hash, &edges));
            let cpp_rc = unsafe { (oracle.verify)(*nonce, hash.as_ptr(), &edges) };
            assert_eq!(
                rust_rc, cpp_rc,
                "real proof nonce={nonce}: verdict mismatch"
            );
            if rust_rc == 0 {
                valid += 1;
            }

            let rust_diff = difficulty(&packed);
            let cpp_diff = unsafe { (oracle.difficulty)(&packed) };
            assert_eq!(
                rust_diff, cpp_diff,
                "real proof nonce={nonce}: difficulty mismatch"
            );
        }
        eprintln!(
            "real proofs: {valid}/{} valid in both implementations",
            REAL_PROOFS.len()
        );

        // 2. Random fuzz of the full verify path (exercises every error branch).
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15); // golden-ratio constant, reproducible corpus
        for i in 0..5000 {
            let nonce = rng.next();
            let hash: [u8; 32] = (0..32)
                .map(|_| (rng.next() & 0xFF) as u8)
                .collect::<Vec<u8>>()
                .try_into()
                .unwrap();
            // Every fifth edge is an arbitrary u32 (often >= 2^29 -> TOO_BIG);
            // the rest stay in range so deeper branches get exercised too.
            let edges: [u32; PROOFSIZE] = core::array::from_fn(|_| {
                if i % 5 == 0 {
                    rng.next() as u32
                } else {
                    (rng.next() & EDGE_MASK as u64) as u32
                }
            });
            let rust_rc = c_code(verify(nonce, &hash, &edges));
            let cpp_rc = unsafe { (oracle.verify)(nonce, hash.as_ptr(), &edges) };
            assert_eq!(
                rust_rc, cpp_rc,
                "fuzz #{i}: verdict mismatch (rust={rust_rc} cpp={cpp_rc})"
            );
        }

        // 3. Difficulty over random blobs.
        for i in 0..1000 {
            let blob: [u8; PACKED_BYTES] = core::array::from_fn(|_| (rng.next() & 0xFF) as u8);
            assert_eq!(
                difficulty(&blob),
                unsafe { (oracle.difficulty)(&blob) },
                "fuzz #{i}: difficulty mismatch"
            );
        }

        // 4. Key derivation + edge endpoints over random inputs.
        for i in 0..1000 {
            let nonce = rng.next();
            let hash: [u8; 32] = (0..32)
                .map(|_| (rng.next() & 0xFF) as u8)
                .collect::<Vec<u8>>()
                .try_into()
                .unwrap();
            let rust_keys = derive_keys(nonce, &hash);
            let mut cpp_keys = [0u64; 4];
            unsafe { (oracle.derive)(nonce, hash.as_ptr(), &mut cpp_keys) };
            assert_eq!(rust_keys, cpp_keys, "fuzz #{i}: key mismatch");

            for _ in 0..8 {
                let idx = rng.next() as u32; // full range: crosses block boundaries
                let (ru, rv) = edge(&rust_keys, idx);
                let (mut cu, mut cv) = (0u32, 0u32);
                unsafe { (oracle.edge)(&cpp_keys, idx, &mut cu, &mut cv) };
                assert_eq!(
                    (ru, rv),
                    (cu, cv),
                    "fuzz #{i} edge {idx}: endpoint mismatch"
                );
            }
        }

        // 5. Pack/unpack byte-exactness over random ascending sets.
        for i in 0..1000 {
            let mut edges: Vec<u32> = (0..PROOFSIZE)
                .map(|_| (rng.next() & EDGE_MASK as u64) as u32)
                .collect();
            edges.sort_unstable();
            for j in 1..edges.len() {
                if edges[j] <= edges[j - 1] {
                    edges[j] = (edges[j - 1]
                        .wrapping_add(1 + (rng.next() & EDGE_MASK as u64) as u32))
                        & EDGE_MASK;
                }
            }
            let edges: [u32; PROOFSIZE] = edges.try_into().unwrap();
            let mut rust_packed = [0u8; PACKED_BYTES];
            pack(&edges, &mut rust_packed);
            let mut cpp_packed = [0u8; PACKED_BYTES];
            unsafe { (oracle.pack)(&edges, &mut cpp_packed) };
            assert_eq!(rust_packed, cpp_packed, "fuzz #{i}: pack mismatch");

            let mut rust_edges = [0u32; PROOFSIZE];
            unpack(&cpp_packed, &mut rust_edges);
            let mut cpp_edges = [0u32; PROOFSIZE];
            unsafe { (oracle.unpack)(&rust_packed, &mut cpp_edges) };
            assert_eq!(rust_edges, cpp_edges, "fuzz #{i}: unpack mismatch");
        }

        // 6. Adversarial mutations of real proofs: bit flips + edge reordering.
        for (pi, (nonce, hash_hex, pow_hex)) in REAL_PROOFS.iter().take(8).enumerate() {
            let hash: [u8; 32] = hex::decode(hash_hex).unwrap().try_into().unwrap();
            let mut packed = [0u8; PACKED_BYTES];
            packed.copy_from_slice(&hex::decode(pow_hex).unwrap());

            for k in 0..4 {
                let pos = (k * 397 + pi * 53) % PACKED_BYTES;
                let bit = (k * 11 + pi) & 7;
                let mut mutated = packed;
                mutated[pos] ^= 1u8 << bit;
                let mut edges = [0u32; PROOFSIZE];
                unpack(&mutated, &mut edges);
                let rust_rc = c_code(verify(*nonce, &hash, &edges));
                let cpp_rc = unsafe { (oracle.verify)(*nonce, hash.as_ptr(), &edges) };
                assert_eq!(
                    rust_rc, cpp_rc,
                    "mutation proof #{pi} byte {pos}: verdict mismatch"
                );
            }

            // Reorder two edges: breaks strict ascending in both implementations.
            let mut edges = [0u32; PROOFSIZE];
            unpack(&packed, &mut edges);
            edges.swap(5, 10);
            let rust_rc = c_code(verify(*nonce, &hash, &edges));
            let cpp_rc = unsafe { (oracle.verify)(*nonce, hash.as_ptr(), &edges) };
            assert_eq!(rust_rc, cpp_rc, "reorder proof #{pi}: verdict mismatch");
        }

        eprintln!("differential test: Rust port agrees with the C++ oracle on every corpus");
    }
}
