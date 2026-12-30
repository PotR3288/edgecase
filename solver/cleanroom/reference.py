# reference.py: clean-room SipHash-2-4 + Tari C29 oracle reference, written
# from the SipHash paper (Aumasson & Bernstein, 2012) and Tari's PoW spec.
# This is the independent differential reference for the C++ implementation.
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause
import struct

M = (1 << 64) - 1

def rotl(x, b):
    return ((x << b) | (x >> (64 - b))) & M

def sipround(v):
    v0, v1, v2, v3 = v
    v0 = (v0 + v1) & M
    v1 = rotl(v1, 13) ^ v0
    v0 = rotl(v0, 32)
    v2 = (v2 + v3) & M
    v3 = rotl(v3, 16) ^ v2
    v0 = (v0 + v3) & M
    v3 = rotl(v3, 21) ^ v0
    v2 = (v2 + v1) & M
    v1 = rotl(v1, 17) ^ v2
    v2 = rotl(v2, 32)
    return [v0, v1, v2, v3]

def siphash_2_4(k0, k1, msg):
    """SipHash-2-4, 64-bit tag. msg = bytes, any length."""
    v = [k0 ^ 0x736f6d6570736575,   # "somepseu"
         k1 ^ 0x646f72616e646f6d,   # "dorandom"
         k0 ^ 0x6c7967656e657261,   # "lygenera"
         k1 ^ 0x7465646279746573]   # "tedbytes"
    n = len(msg)
    for i in range(n // 8):
        m = struct.unpack_from("<Q", msg, i * 8)[0]
        v[3] ^= m
        v = sipround(v)
        v = sipround(v)
        v[0] ^= m
    b = (n << 56) & M
    tail = msg[8 * (n // 8):]
    for j in range(len(tail)):
        b |= tail[j] << (8 * j)
    v[3] ^= b
    v = sipround(v); v = sipround(v)
    v[0] ^= b
    v[2] ^= 0xff
    for _ in range(4):
        v = sipround(v)
    return v[0] ^ v[1] ^ v[2] ^ v[3]

def uiphash(k0, k1, i, c):
    """Cuckoo's uiphash: SipHash variant with c compression rounds,
    message = 8-byte LE edge index, return value xor-folded.
    From the cuckoo paper: uiphash(k0,k1,i) = siphash_c(k0^i, k1^i, i)??,
    resolved by differential testing against the old oracle (see plan)."""
    # v1/v2 xor with the nonce-derived constants per cuckoo's description
    raise NotImplementedError("pin from spec/differential test")

if __name__ == "__main__":
    # Canonical vectors (verified against veorq/SipHash CC0 reference build):
    # k = 00..0f (LE k0=0706050403020100, k1=0f0e0d0c0b0a0908)
    #   m = 00..0e (15 bytes)  -> 0xa129ca6149be45e5   (the famous Appendix A vector)
    #   m = 00..0d (14 bytes)  -> 0xf723ca908e7af2ee
    #   m = 00..7d (126 bytes) -> 0x6a43c28c63b4b403
    k0 = int.from_bytes(bytes(range(8)), "little")
    k1 = int.from_bytes(bytes(range(8, 16)), "little")
    cases = [(bytes(range(0x0f)), 0xa129ca6149be45e5),   # 15 bytes: 00..0e
             (bytes(range(0x0e)), 0xf723ca908e7af2ee),   # 14 bytes: 00..0d
             (bytes(range(0x7e)), 0x6a43c28c63b4b403)]   # 126 bytes: 00..7d
    for m, want in cases:
        got = siphash_2_4(k0, k1, m)
        assert got == want, (len(m), hex(got), hex(want))
    print("SipHash-2-4 canonical vectors (3/3): PASS")
