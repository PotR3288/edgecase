// dump_tool.cpp: standalone CLI/batch dump tool around the clean-room C29
// oracle, used by parity.py for differential testing against the oracle's
// equivalent dump tool. Wire format (identical on both sides):
//   argv mode: dump_tool keys <nonce16hex> <hash64hex>
//              dump_tool edge <k0> <k1> <k2> <k3> <i_dec>
//              dump_tool verify <nonce16hex> <hash64hex> <e0,e1,...,e41>
//              dump_tool diff <packed306hex>
//   batch mode (stdin, one command per line, one result line per command):
//              K <nonce16hex> <hash64hex>          -> k0 k1 k2 k3
//              E <k0> <k1> <k2> <k3> <i_dec>        -> u v
//              V <nonce16hex> <hash64hex> <e,...>   -> rc check_difficulty
//              D <packed306hex>                     -> difficulty
//              P <e0,e1,...,e41>                   -> packed306hex   (new only)
// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
#include "tari_c29_cleanroom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int unhex(const char *s, uint8_t *out, size_t max) {
    size_t n = 0;
    while (s[0] && s[1] && n < max) {
        int hi = hexval(s[0]), lo = hexval(s[1]);
        if (hi < 0 || lo < 0) return -1;
        out[n++] = (uint8_t)(hi * 16 + lo);
        s += 2;
    }
    return (int)n;
}

static int parse_edges(const char *csv, uint32_t edges[TARI_C29_PROOFSIZE]) {
    int n = 0;
    const char *p = csv;
    while (n < TARI_C29_PROOFSIZE) {
        char *end;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        edges[n++] = (uint32_t)v;
        p = end;
        if (*p == ',') p++;
    }
    return n;
}

static void do_keys(const char *nonce_hex, const char *hash_hex) {
    uint64_t nonce = strtoull(nonce_hex, NULL, 16);
    uint8_t mh[32];
    if (unhex(hash_hex, mh, 32) != 32) { printf("ERR\n"); return; }
    tari_siphash_keys k;
    tari_c29_derive_keys(nonce, mh, &k);
    printf("%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64 "\n",
           k.k0, k.k1, k.k2, k.k3);
}

static void do_edge(const char *k0s, const char *k1s, const char *k2s,
                    const char *k3s, const char *is) {
    tari_siphash_keys k;
    k.k0 = strtoull(k0s, NULL, 16);
    k.k1 = strtoull(k1s, NULL, 16);
    k.k2 = strtoull(k2s, NULL, 16);
    k.k3 = strtoull(k3s, NULL, 16);
    uint32_t i = (uint32_t)strtoul(is, NULL, 10), u, v;
    tari_c29_edge(&k, i, &u, &v);
    printf("%u %u\n", u, v);
}

static void do_verify(const char *nonce_hex, const char *hash_hex,
                      const char *edges_csv) {
    uint64_t nonce = strtoull(nonce_hex, NULL, 16);
    uint8_t mh[32];
    uint32_t edges[TARI_C29_PROOFSIZE];
    if (unhex(hash_hex, mh, 32) != 32 ||
        parse_edges(edges_csv, edges) != TARI_C29_PROOFSIZE) {
        printf("ERR\n");
        return;
    }
    int rc = tari_c29_verify(nonce, mh, edges);
    uint64_t diff = tari_c29_check(nonce, mh, edges);
    printf("%d %" PRIu64 "\n", rc, diff);
}

static void do_diff(const char *packed_hex) {
    uint8_t packed[TARI_C29_PACKED_BYTES];
    if (unhex(packed_hex, packed, TARI_C29_PACKED_BYTES) != TARI_C29_PACKED_BYTES) {
        printf("ERR\n");
        return;
    }
    printf("%" PRIu64 "\n", tari_c29_difficulty(packed));
}

static void do_pack(const char *edges_csv) {
    uint32_t edges[TARI_C29_PROOFSIZE];
    if (parse_edges(edges_csv, edges) != TARI_C29_PROOFSIZE) { printf("ERR\n"); return; }
    uint8_t packed[TARI_C29_PACKED_BYTES];
    tari_c29_pack(edges, packed);
    for (int i = 0; i < TARI_C29_PACKED_BYTES; i++) printf("%02x", packed[i]);
    printf("\n");
}

// FNV-1a 64 full-graph digest over the edge multiset in edge-index order:
// per edge, fold (u, v) as two bytes-wide-except-32-bit chunks (matching the
// seed kernel's digest fold exactly: basis 0xcbf29ce484222325, prime
// 0x100000001b3, one fold per 29-bit endpoint); per-sipblock partial is the
// plain u64 sum of the 64 per-edge thread digests (u64 add is associative, so
// the kernel's warp-reduce order is irrelevant); the host folds partials in
// block order into a running FNV-1a. Reference path for the S1 seed gate.
static void do_digest(const char *k0s, const char *k1s, const char *k2s,
                      const char *k3s) {
    tari_siphash_keys k;
    k.k0 = strtoull(k0s, NULL, 16);
    k.k1 = strtoull(k1s, NULL, 16);
    k.k2 = strtoull(k2s, NULL, 16);
    k.k3 = strtoull(k3s, NULL, 16);
    const uint64_t nb = 1ull << (TARI_C29_EDGEBITS - 6);
    const uint64_t mask = (1ull << TARI_C29_EDGEBITS) - 1;
    const uint64_t basis = 0xcbf29ce484222325ull, prime = 0x100000001b3ull;
    uint64_t *partials = (uint64_t *)malloc((size_t)nb * sizeof(uint64_t));
    if (!partials) { printf("ERR\n"); return; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t b = 0; b < (int64_t)nb; b++) {
        uint64_t words[TARI_C29_EDGE_BLOCK];
        tari_c29_sipblock(&k, (uint64_t)b * 64, words);
        uint64_t part = 0;
        for (int j = 0; j < TARI_C29_EDGE_BLOCK; j++) {
            uint64_t t = basis;
            t = (t ^ (uint64_t)(words[j] & mask)) * prime;
            t = (t ^ (uint64_t)((words[j] >> 32) & mask)) * prime;
            part += t;
        }
        partials[b] = part;
    }
    uint64_t fnv = basis;
    for (uint64_t b = 0; b < nb; b++)
        fnv = (fnv ^ partials[b]) * prime;
    // second, ORDER-INVARIANT digest: plain u64 sum of splitmix64((u<<32)|v)
    // over the full edge multiset (the placement-gate digest form)
    uint64_t smin = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:smin) schedule(static)
#endif
    for (int64_t b = 0; b < (int64_t)nb; b++) {
        uint64_t words[TARI_C29_EDGE_BLOCK];
        tari_c29_sipblock(&k, (uint64_t)b * 64, words);
        for (int j = 0; j < TARI_C29_EDGE_BLOCK; j++) {
            uint64_t x = ((uint64_t)(words[j] & mask) << 32)
                       | (uint64_t)((words[j] >> 32) & mask);
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            smin += x ^ (x >> 31);
        }
    }
    free(partials);
    printf("%016" PRIx64 " %016" PRIx64 "\n", fnv, smin);
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "keys")) {
        do_keys(argv[2], argv[3]);
        return 0;
    }
    if (argc == 7 && !strcmp(argv[1], "edge")) {
        do_edge(argv[2], argv[3], argv[4], argv[5], argv[6]);
        return 0;
    }
    if (argc == 5 && !strcmp(argv[1], "verify")) {
        do_verify(argv[2], argv[3], argv[4]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "diff")) {
        do_diff(argv[2]);
        return 0;
    }
    if (argc == 6 && !strcmp(argv[1], "digest")) {
        do_digest(argv[2], argv[3], argv[4], argv[5]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "pack")) {
        do_pack(argv[2]);
        return 0;
    }
    if (argc == 1) {                       // batch mode on stdin
        char line[8192];
        while (fgets(line, sizeof line, stdin)) {
            char *sp = strchr(line, '\n');
            if (sp) *sp = 0;
            char *tok[8] = {0};
            int nt = 0;
            char *t = strtok(line, " \t");
            while (t && nt < 8) { tok[nt++] = t; t = strtok(NULL, " \t"); }
            if (nt < 2) continue;
            switch (tok[0][0]) {
            case 'K': if (nt >= 3) do_keys(tok[1], tok[2]); else printf("ERR\n"); break;
            case 'E': if (nt >= 6) do_edge(tok[1], tok[2], tok[3], tok[4], tok[5]); else printf("ERR\n"); break;
            case 'V': if (nt >= 4) do_verify(tok[1], tok[2], tok[3]); else printf("ERR\n"); break;
            case 'D': do_diff(tok[1]); break;
            case 'F': if (nt >= 5) do_digest(tok[1], tok[2], tok[3], tok[4]); else printf("ERR\n"); break;
            case 'P': do_pack(tok[1]); break;
            default: printf("ERR\n");
            }
        }
        return 0;
    }
    fprintf(stderr, "usage: dump_tool keys|edge|verify|diff|pack|digest ...\n"
                    "       (no args = batch mode on stdin)\n");
    return 2;
}
