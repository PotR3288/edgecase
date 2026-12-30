// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// ============================================================================
// --job-stream protocol (plan .hermes/plans/2026-11-06_persistent-solver-job-stream.md).
//
// Persistent re-keyable solver mode: the host spawns the solver ONCE per pool
// session and feeds it jobs over stdin as JSONL, one line per job:
//
//   {"type":"job","seq":<u64>,"mining_hash":"<64 hex>","nonce_prefix":"<hex>"}
//
// On a job line the solver finishes its in-flight graph (a cycle found on the
// old job is still a valid share for that job, it is emitted with the old
// seq), then swaps mining hash + nonce prefix and restarts the nonce counter
// inside the new job's prefix space. No mid-graph cancellation: switch latency
// is bounded by one graph (~0.25 s at 3060 rates). EOF on stdin = graceful
// exit (host teardown). Every cycle line gains "seq" so the host maps each
// share back to the job it was mined against.
//
// This header is pure C++ (no CUDA) so the C++ jobstream test suite can exercise
// the protocol without a GPU. The solver includes it from c29_solver.cu;
// nothing else does.
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>

/// One parsed job line: the mining hash to switch to plus the nonce-space
/// constraint (base carries the xn prefix in its high bytes; mask selects the
/// free low bits, same encoding as --nonce-prefix).
struct JobLine {
    unsigned long long seq = 0;
    uint8_t mining_hash[32] = {0};
    uint64_t nonce_base = 0;
    uint64_t nonce_mask = ~0ULL;   // no constraint by default
};

/// Parse a pool job "xn" field: hex bytes that must equal the nonce's high
/// bytes. "5d26" → base=0x5d26_0000_0000_0000, mask=0x0000_FFFF_FFFF_FFFF.
/// Empty string = no constraint (base 0, full mask). Returns false on bad hex
/// or an odd/over-long length (>8 bytes would leave zero free bits to mine,
/// the argv path rejects it too; a fully-pinned nonce is not a job).
inline bool parse_nonce_prefix(const char *xn, uint64_t &base, uint64_t &mask) {
    size_t n = strlen(xn);
    if (n % 2 || n > 16) return false;
    // Empty prefix = no constraint. Must be handled before the shift below:
    // free_bits would be 64 and `1ULL << 64` is undefined behavior, on x86-64
    // the shift count is masked mod 64, so it silently yields mask=0 (a fully
    // pinned nonce) instead of ~0. That made every job with "nonce_prefix":""
    // mine nonce_base forever and find zero cycles: the key derivation must include the height.
    if (n == 0) { base = 0; mask = ~0ULL; return true; }
    uint64_t prefix = 0;
    for (size_t b = 0; b < n / 2; b++) {
        unsigned v;
        if (sscanf(xn + 2 * b, "%2x", &v) != 1 || v > 255) return false;
        prefix = (prefix << 8) | v;
    }
    int free_bits = 64 - 8 * (int)(n / 2);   // n in [2,16] → free_bits in [1,63]: shifts defined
    if (free_bits <= 0) return false;   // fully-pinned nonce: nothing to mine
    base = (prefix << free_bits);
    mask = ((1ULL << free_bits) - 1ULL);
    return true;
}

/// Parse a 64-char hex string into 32 bytes. Returns false on bad length/hex.
inline bool parse_hex32(const char *s, uint8_t out[32]) {
    if (!s || strlen(s) != 64) return false;
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (int i = 0; i < 32; i++) {
        int hi = hv(s[2 * i]), lo = hv(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

namespace jobstream {

/// Locate `"key"` in a JSON line and return a pointer just past its value's
/// colon (whitespace skipped), or nullptr when the key is absent. The protocol
/// lines are written by the host, so this deliberately stays a small hand-rolled
/// scanner instead of pulling a JSON dependency into the solver TU.
inline const char *value_ptr(const std::string &s, const char *key) {
    size_t klen = strlen(key);
    for (size_t i = 0; i + klen + 2 <= s.size(); i++) {
        if (s[i] == '"' && s.compare(i + 1, klen, key) == 0 && s[i + klen + 1] == '"') {
            const char *p = s.c_str() + i + klen + 2;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            if (*p != ':') return nullptr;
            ++p;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            return p;
        }
    }
    return nullptr;
}

/// Parse one stdin line as a job. Returns false (and leaves `out` untouched)
/// on any malformed input: wrong/missing type, missing seq or mining_hash,
/// non-hex hash, bad nonce_prefix. A MISSING nonce_prefix key is legal and
/// means "no constraint"; a present-but-non-string value is not.
inline bool parse_job_line(const std::string &line, JobLine &out) {
    const char *v = value_ptr(line, "type");
    if (!v || *v != '"') return false;
    // type must be exactly "job" (the only line kind on this stream).
    size_t tlen = 0;
    while (v[tlen + 1] && v[tlen + 1] != '"') tlen++;
    if (tlen != 3 || memcmp(v, "\"job\"", 5) != 0) return false;

    JobLine j;   // parse into a local; commit only on full success
    v = value_ptr(line, "seq");
    if (!v || !(*v >= '0' && *v <= '9')) return false;
    char *endp = nullptr;
    j.seq = strtoull(v, &endp, 10);
    if (endp == v) return false;

    v = value_ptr(line, "mining_hash");
    if (!v || *v != '"') return false;
    const char *q = v + 1;
    if (strlen(q) < 65) return false;   // need 64 hex chars + closing quote
    char buf[65];
    memcpy(buf, q, 64);
    buf[64] = 0;
    if (!parse_hex32(buf, j.mining_hash)) return false;

    v = value_ptr(line, "nonce_prefix");
    if (v) {
        // Key present: must be a string. Empty string = no constraint.
        if (*v != '"') return false;
        const char *pq = v + 1;
        size_t n = strcspn(pq, "\"");
        if (n > 16) return false;
        char pbuf[17];
        memcpy(pbuf, pq, n);
        pbuf[n] = 0;
        if (!parse_nonce_prefix(pbuf, j.nonce_base, j.nonce_mask)) return false;
    }
    // else: absent → defaults (base 0, full mask) already in place.

    out = j;
    return true;
}

}   // namespace jobstream
