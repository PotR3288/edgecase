// trim_tool.cpp: clean-room CPU reference trimmer (the survivor-multiset
// authority the GPU trim output is checked against).
//
// Implements the degree-based leaf-peeling predicate exactly: round r
// counts the FULL count node (u on even rounds, v on odd) over the current
// subgraph and keeps edges whose count node occurs >= 2 times. Because
// buckets key on the count node's top bits, every edge incident to a node
// shares that node's bucket, the bucket width cannot change the
// predicate, only the GPU-side counter layout, so the reference uses the
// plain degree form. This is the black-box semantics the GPU rounds
// must match (S2-P0: survivor multiset parity at every round boundary).
//
// Modes:
//   trim_tool <k0hex> <k1hex> <k2hex> <k3hex> <rounds>            counts+digest
//   trim_tool <k0hex> <k1hex> <k2hex> <k3hex> <rounds> dump       + "u v" lines
//
// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
#include "tari_c29_cleanroom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <vector>
#include <atomic>

#ifdef _OPENMP
#include <omp.h>
#endif

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

#define MASK29 ((1u << 29) - 1)

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s <k0hex> <k1hex> <k2hex> <k3hex> <rounds> [dump]\n",
                argv[0]);
        return 2;
    }
    tari_siphash_keys k;
    k.k0 = strtoull(argv[1], NULL, 16);
    k.k1 = strtoull(argv[2], NULL, 16);
    k.k2 = strtoull(argv[3], NULL, 16);
    k.k3 = strtoull(argv[4], NULL, 16);
    const int rounds = atoi(argv[5]);
    const int dump = (argc == 7 && !strcmp(argv[6], "dump"));

    const uint64_t nEdges = 1ull << 29;
    const uint64_t nb = nEdges / 64;
    // full graph, packed (u << 32) | v in edge-index order
    std::vector<uint64_t> cur(nEdges);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t b = 0; b < (int64_t)nb; b++) {
        uint64_t words[64];
        tari_c29_sipblock(&k, (uint64_t)b * 64, words);
        for (int j = 0; j < 64; j++) {
            const uint64_t hw = words[j];
            cur[(size_t)b * 64 + j] = ((uint64_t)(hw & MASK29) << 32)
                                    | (uint64_t)((hw >> 32) & MASK29);
        }
    }

    uint32_t *deg = (uint32_t *)malloc((size_t)nEdges * 4);   // 2^29 counters
    std::vector<uint64_t> nxt(nEdges);
    for (int r = 0; r < rounds; r++) {
        memset(deg, 0, (size_t)nEdges * 4);
        const int countU = (r % 2) == 0;
        const size_t n = cur.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < (int64_t)n; i++) {
            const uint64_t e = cur[i];
            const uint32_t node = (uint32_t)(countU ? (e >> 32) : (e & MASK29));
#ifdef _OPENMP
#pragma omp atomic
#endif
            deg[node]++;
        }
        size_t w = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < (int64_t)n; i++) {
            const uint64_t e = cur[i];
            const uint32_t node = (uint32_t)(countU ? (e >> 32) : (e & MASK29));
            if (deg[node] >= 2) {
                size_t slot;
#ifdef _OPENMP
#pragma omp atomic capture
#endif
                slot = w++;
                nxt[slot] = e;
            }
        }
        cur.swap(nxt);
        cur.resize(w);
        uint64_t dsum = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:dsum) schedule(static)
#endif
        for (int64_t i = 0; i < (int64_t)w; i++)
            dsum += splitmix64(cur[i]);
        printf("round %d: survivors %zu digest %016" PRIx64 "\n",
               r, w, dsum);
        fflush(stdout);
    }

    if (dump) {
        for (size_t i = 0; i < cur.size(); i++)
            printf("%u %u\n", (uint32_t)(cur[i] >> 32), (uint32_t)(cur[i] & MASK29));
    }
    free(deg);
    return 0;
}
