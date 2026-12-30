// verify_oracle.cpp: CLI wrapper around the clean-room C29 verify oracle
// (solver/cleanroom/tari_c29_cleanroom.h) for the oracle-pool referee.
//
// Usage:
//   verify_oracle <mining_hash_hex64> <nonce> <edge_csv_42>
//     mining_hash_hex64 : 64 hex chars, the job's pre-PoW mining hash (blob)
//     nonce             : decimal or 0x-prefixed u64 (the header nonce)
//     edge_csv_42       : 42 comma-separated decimal u32 edge nonces
//
// Output (single line on stdout):
//   "OK <difficulty>": the proof is a valid 42-cycle; number = achieved
//                         difficulty (BLAKE2b-256 over the packed proof).
//   "ERR <code>": verification failed with the oracle's negative
//                         TARI_C29_ERR_* code.
// Exit status: 0 valid, 1 invalid, 2 usage.
//
// Clean-room mandate: links only this project's oracle (tari_c29_cleanroom.cpp); no
// vendored/miner code. Build from the repo root via tools/oracle_pool/build.sh:
//   g++ -O3 -I solver/cleanroom -I solver \
//       tools/oracle_pool/verify_oracle.cpp solver/cleanroom/tari_c29_cleanroom.cpp \
//       -o tools/oracle_pool/verify_oracle
//
// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
#include "tari_c29_cleanroom.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s <mining_hash_hex64> <nonce> <edge_csv_42>\n"
            "  mining_hash : 64 hex chars (job blob / pre-PoW mining hash)\n"
            "  nonce       : decimal or 0x-hex u64\n"
            "  edge_csv    : 42 comma-separated decimal u32 edge nonces\n",
            argv0);
    return 2;
}

static bool parse_hex32(const char *hex, uint8_t out[32]) {
    if (strlen(hex) != 64) return false;
    for (int i = 0; i < 32; i++) {
        unsigned b;
        if (sscanf(hex + 2 * i, "%2x", &b) != 1) return false;
        out[i] = (uint8_t)b;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4) return usage(argv[0]);

    uint8_t mining_hash[32];
    if (!parse_hex32(argv[1], mining_hash)) {
        fprintf(stderr, "bad mining hash (need 64 hex chars)\n");
        return 2;
    }

    const char *nonce_s = argv[2];
    char *endp = nullptr;
    uint64_t nonce = strtoull(nonce_s, &endp, (nonce_s[0] == '0' && nonce_s[1] == 'x') ? 16 : 10);
    if (endp == nonce_s || *endp != '\0') {
        fprintf(stderr, "bad nonce '%s'\n", nonce_s);
        return 2;
    }

    // 42 decimal edge nonces, comma-separated.
    uint32_t edges[TARI_C29_PROOFSIZE];
    {
        const char *p = argv[3];
        for (int i = 0; i < TARI_C29_PROOFSIZE; i++) {
            char *e;
            unsigned long v = strtoul(p, &e, 10);
            if (e == p) {
                fprintf(stderr, "bad edge csv at index %d\n", i);
                return 2;
            }
            edges[i] = (uint32_t)v;
            p = e;
            if (i < TARI_C29_PROOFSIZE - 1) {
                if (*p != ',') {
                    fprintf(stderr, "expected ',' at index %d\n", i);
                    return 2;
                }
                p++;
            }
        }
        if (*p != '\0') {
            fprintf(stderr, "trailing junk after 42nd edge\n");
            return 2;
        }
    }

    int rc = tari_c29_verify(nonce, mining_hash, edges);
    if (rc != TARI_C29_OK) {
        printf("ERR %d\n", rc);
        return 1;
    }

    // Achieved difficulty over the canonically packed proof, same packing
    // the miner uses (42 × 29 bits, LSB-first, 153 bytes).
    uint8_t packed[TARI_C29_PACKED_BYTES];
    memset(packed, 0, sizeof(packed));
    tari_c29_pack(edges, packed);
    uint64_t diff = tari_c29_difficulty(packed);
    printf("OK %llu\n", (unsigned long long)diff);
    return 0;
}
