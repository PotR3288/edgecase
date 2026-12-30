# reference_edge.py: clean-room edge construction from Tari's normative spec
# (base_layer/core/src/proof_of_work/siphash.rs, v6.1.0-pre.1, Apache-2.0).
# The Rust tests embedded in the spec file serve as the first gate; the old
# oracle's black-box outputs serve as the second.
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause
M = (1 << 64) - 1

def rotl(x, b):
    return ((x << b) | (x >> (64 - b))) & M

def grin_round(v, rot_e=21):
    """Grin/Tari siphash round, order differs from standard SipRound.
    Spec (siphash.rs:99-114): see reference_edge.spec-notes.md."""
    v0, v1, v2, v3 = v
    v0 = (v0 + v1) & M
    v2 = (v2 + v3) & M
    v1 = rotl(v1, 13)
    v3 = rotl(v3, 16)
    v1 ^= v0
    v3 ^= v2
    v0 = rotl(v0, 32)
    v2 = (v2 + v1) & M
    v0 = (v0 + v3) & M
    v1 = rotl(v1, 17)
    v3 = rotl(v3, rot_e)
    v1 ^= v2
    v3 ^= v0
    v2 = rotl(v2, 32)
    return [v0, v1, v2, v3]

def siphash_step(v, nonce, rot_e=21):
    """One siphash24 hash: v3 ^= n; 2 rounds; v0 ^= n; v2 ^= 0xff; 4 rounds.
    State MUTATES (carries across the 64 words of a block)."""
    v = list(v)
    v[3] ^= nonce & M
    v = grin_round(v, rot_e)
    v = grin_round(v, rot_e)
    v[0] ^= nonce & M
    v[2] ^= 0xff
    for _ in range(4):
        v = grin_round(v, rot_e)
    return v

def digest(v):
    return (v[0] ^ v[1]) ^ (v[2] ^ v[3])

def siphash24(v, nonce):
    return digest(siphash_step(v, nonce, 21))

def siphash_block(v, nonce, rot_e=21):
    """Spec (siphash.rs:41-60): block of 64; edge0 = nonce & !63; one fresh
    state for the whole block; 64 chained hashes; words 0..62 ^= word[63];
    return word[nonce & 63]."""
    edge0 = nonce & ~63
    words = []
    st = list(v)          # fresh state per block
    for i in range(64):
        st = siphash_step(st, edge0 + i, rot_e)
        words.append(digest(st))
    last = words[63]
    for j in range(63):
        words[j] ^= last
    return words[nonce & 63]

MASK29 = (1 << 29) - 1

def edge(keys, i):
    h = siphash_block(keys, i, 21)
    return h & MASK29, (h >> 32) & MASK29

if __name__ == "__main__":
    # Gate 1: Rust consensus tests (siphash.rs:121-134)
    assert siphash24([1, 2, 3, 4], 10) == 928382149599306901
    assert siphash24([1, 2, 3, 4], 111) == 10524991083049122233
    assert siphash24([9, 7, 6, 7], 12) == 1305683875471634734
    assert siphash24([9, 7, 6, 7], 10) == 11589833042187638814
    assert siphash_block([1, 2, 3, 4], 10, 21) == 1182162244994096396
    assert siphash_block([1, 2, 3, 4], 123, 21) == 11303676240481718781
    assert siphash_block([9, 7, 6, 7], 12, 21) == 4886136884237259030
    print("Gate 1: Rust consensus tests 7/7 PASS")

    # Gate 2: old-oracle black-box observations
    K0, K1, K2, K3 = 0x13027a2c7e769ecf, 0xb2381fc95f190808, 0xe5b07710291fd9a7, 0x8c0317a7f60cd54e
    OBS = {0: (12873827, 163897455), 1: (46057400, 471601375), 2: (23396857, 468661539),
           3: (97485893, 379308779), 4: (146259963, 344220676), 5: (54748513, 350044002),
           6: (87819087, 523813695), 7: (384844621, 77860169)}
    for i in sorted(OBS):
        u, v = edge([K0, K1, K2, K3], i)
        ok = (u == OBS[i][0] and v == OBS[i][1])
        print(f"i={i}: u={u} v={v} obs={OBS[i]} match={ok}")
        assert ok, f"mismatch at i={i}"
    print("Gate 2: old-oracle edge observations 8/8 PASS")
