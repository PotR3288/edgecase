// cyclefind.cpp: Cuckaroo29 cycle search over full 2^29-edge graphs, using
// only the clean-room oracle's edge function. Purpose (parity.py Phase 4):
//   1. find real 42-cycles (valid proofs) for verify/difficulty parity;
//   2. harvest short cycles (xor-zero sub-structures) to craft adversarial
//      multi-cycle inputs that exercise the DEAD_END/BRANCH/SHORT walk paths.
//
// Per key set: nonce = splitmix64(seed + j), mining_hash = BLAKE2b-256(seed
// || j). Two passes over the edge space (count degrees, then keep edges whose
// endpoints both have degree >= 2), then in-RAM peeling rounds until the
// 2-core is isolated, then walk-based cycle enumeration.
//
// Output (stdout), one line per cycle:
//   CYCLE <nonce16hex> <hash64hex> <len> <e0,e1,...,e{len-1}> <n0,n1,...>
// Progress on stderr.
// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
#include "tari_c29_cleanroom.h"
#include "../blake2b.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <algorithm>
#include <functional>
#include <set>
#include <unordered_map>
#include <vector>

static const uint32_t NEDGES = 1u << TARI_C29_EDGEBITS;   // 2^29
static const uint32_t NNODES = 1u << TARI_C29_EDGEBITS;

struct E { uint32_t u, v, idx; };

// Block-wise edge computation: one sipblock yields all 64 edges of the block
// (the public tari_c29_edge() recomputes the block per edge, fine for single
// lookups, 64x too slow for a full-graph scan). This is the same own-code
// round/block logic as tari_c29_cleanroom.cpp, copied here so the oracle's
// frozen 8-function interface stays untouched.
static inline uint64_t rotl64(uint64_t x, unsigned b) {
    return (x << b) | (x >> (64 - b));
}

static void cf_sipround(uint64_t v[4]) {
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
    v3 = rotl64(v3, 21);
    v1 ^= v2;
    v3 ^= v0;
    v2 = rotl64(v2, 32);
    v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
}

// Compute the 64 (u,v) pairs of the block starting at edge index b0.
static void cf_edges64(const tari_siphash_keys *keys, uint32_t b0,
                       uint32_t us[64], uint32_t vs[64]) {
    uint64_t st[4] = { keys->k0, keys->k1, keys->k2, keys->k3 };
    uint64_t words[64];
    for (int j = 0; j < 64; j++) {
        st[3] ^= b0 + (uint64_t)j;
        cf_sipround(st); cf_sipround(st);
        st[0] ^= b0 + (uint64_t)j;
        st[2] ^= 0xff;
        cf_sipround(st); cf_sipround(st); cf_sipround(st); cf_sipround(st);
        words[j] = st[0] ^ st[1] ^ st[2] ^ st[3];
    }
    uint64_t last = words[63];
    for (int j = 0; j < 63; j++) words[j] ^= last;
    for (int j = 0; j < 64; j++) {
        us[j] = (uint32_t)(words[j] & 0x1FFFFFFFull);
        vs[j] = (uint32_t)((words[j] >> 32) & 0x1FFFFFFFull);
    }
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// peel_and_enumerate: shared by the full-graph mode and the file mode.
// Peels the given edge list to its 2-core (idempotent - an already-trimmed
// list converges to the same core) and enumerates simple cycles up to
// PROOFSIZE. anon != 0 prints "-" for nonce/hash (file mode, where the
// key derivation happened externally).
static void peel_and_enumerate(std::vector<E> list, uint64_t nonce,
                               const char *hash_hex, int anon) {
    uint8_t *degU = (uint8_t *)malloc(NNODES);
    uint8_t *degV = (uint8_t *)malloc(NNODES);
    if (!degU || !degV) { fprintf(stderr, "oom\n"); exit(1); }
// ---- peeling rounds until the 2-core is isolated
size_t rounds = 0;
while (true) {
    memset(degU, 0, NNODES);
    memset(degV, 0, NNODES);
    for (const E &e : list) {
        degU[e.u] += (degU[e.u] < 255);
        degV[e.v] += (degV[e.v] < 255);
    }
    size_t w = 0;
    for (const E &e : list)
        if (degU[e.u] >= 2 && degV[e.v] >= 2)
            list[w++] = e;
    rounds++;
    if (w == list.size()) break;
    list.resize(w);
    if (w == 0) break;
}
fprintf(stderr, "  2-core after %zu rounds: %zu edges\n",
        rounds, list.size());
if (list.empty()) return;
if (getenv("CF_DUMP_CORE")) {
    char fn[256];
    snprintf(fn, sizeof fn, "/tmp/parity/core_%016" PRIx64 ".txt", nonce);
    FILE *cf = fopen(fn, "w");
    if (cf) {
        for (const E &e : list)
            fprintf(cf, "%u %u %u\n", e.u, e.v, e.idx);
        fclose(cf);
    }
}

// ---- cycle enumeration: for each edge s=(a,b), BFS shortest path from
// b back to a that avoids s; the path plus s is a simple cycle. This
// extracts cycles even from complex multi-cyclic 2-cores (where a pure
// degree-2 walk dead-ends). Dedupe by sorted edge-index set.
std::sort(list.begin(), list.end(),
          [](const E &a, const E &b) { return a.idx < b.idx; });
const size_t M = list.size();
// adjacency: node -> (edge position, other node)
std::vector<std::pair<uint32_t, uint32_t>> pairs;   // (node, edge pos)
pairs.reserve(2 * M);
for (size_t t = 0; t < M; t++) {
    pairs.push_back({ list[t].u, (uint32_t)t });
    pairs.push_back({ list[t].v, (uint32_t)t });
}
std::sort(pairs.begin(), pairs.end());
std::vector<uint32_t> adj_start;                     // node -> range
uint32_t maxnode = 0;
for (auto &p : pairs) if (p.first > maxnode) maxnode = p.first;
// map node values to ranks (dense)
std::unordered_map<uint32_t, uint32_t> rank;
rank.reserve(2 * M);
for (auto &p : pairs)
    if (!rank.count(p.first)) rank[p.first] = (uint32_t)rank.size();
adj_start.assign(rank.size() + 1, 0);
for (auto &p : pairs) adj_start[rank[p.first] + 1]++;
for (size_t t = 0; t < rank.size(); t++) adj_start[t + 1] += adj_start[t];
std::vector<uint32_t> adj_edge(2 * M);
std::vector<uint32_t> node_of_rank(rank.size());
{
    std::vector<uint32_t> fill = adj_start;
    for (auto &p : pairs) adj_edge[fill[rank[p.first]]++] = p.second;
    for (auto &kv : rank) node_of_rank[kv.second] = kv.first;
}
// DFS-based simple-cycle enumeration: for each edge s=(a,b), enumerate
// simple paths b->a (excluding s) up to length PROOFSIZE-1. Unlike a
// shortest-path approach this finds LONG cycles even when shorter ones
// coexist in a complex 2-core (theta/dumbbell structures). Work-capped.
std::vector<uint32_t> onpath(rank.size(), 0);
std::vector<uint32_t> cyc_edges;
std::set<std::vector<uint32_t>> seen_cycles;
long budget = 40000000;            // DFS node-visit budget per keyset
int ncyc = 0;

// recursive lambda: enumerate simple paths from rank rb to rank ra
std::function<void(uint32_t)> dfs = [&](uint32_t n) {
    if (budget-- <= 0) return;
    if (n == rank[list[cyc_edges[0]].u]) {  // reached a: cycle complete
        size_t len = cyc_edges.size();
        if (len >= 4 && len <= TARI_C29_PROOFSIZE && !(len & 1)) {
            std::vector<uint32_t> canon;
            for (uint32_t t : cyc_edges) canon.push_back(list[t].idx);
            std::sort(canon.begin(), canon.end());
            if (seen_cycles.insert(canon).second) {
                std::set<uint32_t> nset;
                for (uint32_t t : cyc_edges) {
                    nset.insert(list[t].u);
                    nset.insert(list[t].v);
                }
                ncyc++;
                if (anon)
                    printf("CYCLE - - %zu ", len);
                else
                    printf("CYCLE %016" PRIx64 " %s %zu ",
                           nonce, hash_hex, len);
                for (size_t t = 0; t < len; t++)
                    printf("%s%u", t ? "," : "",
                           list[cyc_edges[t]].idx);
                printf(" ");
                size_t tn = 0;
                for (uint32_t v : nset)
                    printf("%s%u", tn++ ? "," : "", v);
                printf("\n");
            }
        }
        return;
    }
    if (cyc_edges.size() >= (size_t)TARI_C29_PROOFSIZE) return;
    uint32_t nv = node_of_rank[n];
    for (uint32_t t = adj_start[n]; t < adj_start[n + 1]; t++) {
        uint32_t ep = adj_edge[t];
        if (ep == cyc_edges[0]) continue;             // exclude s
        const E &e = list[ep];
        uint32_t onode = (e.u == nv) ? e.v : e.u;
        uint32_t orank = rank[onode];
        if (onpath[orank]) continue;
        onpath[orank] = 1;
        cyc_edges.push_back(ep);
        dfs(orank);
        cyc_edges.pop_back();
        onpath[orank] = 0;
        if (budget <= 0) return;
    }
};

for (size_t s = 0; s < M && budget > 0; s++) {
    uint32_t a = list[s].u, bc = list[s].v;
    if (a == bc) continue;
    cyc_edges.clear();
    cyc_edges.push_back((uint32_t)s);
    onpath.assign(rank.size(), 0);
    onpath[rank[bc]] = 1;
    dfs(rank[bc]);
}
fprintf(stderr, "  cycles enumerated: %d (budget %ld)\n", ncyc, budget);    free(degU);
    free(degV);
}

int main(int argc, char **argv) {
    if ((argc == 5 && !strcmp(argv[1], "dumpu")) ||
        (argc == 6 && !strcmp(argv[1], "dumpu") && argv[5][0] == 'v')) {
        // dumpu <nonce_hex64> <hash_hex64> <ubits> [v]: print "u v idx" for
        // every edge whose u endpoint (or v endpoint, with the 'v' flag) is
        // < 2^ubits. Used by parity.py to craft xor-zero adversarial
        // structures.
        uint64_t nonce = strtoull(argv[2], NULL, 16);
        uint8_t mh[32];
        const char *hx = argv[3];
        for (int b = 0; b < 32; b++) {
            unsigned v = 0;
            for (int k = 0; k < 2; k++) {
                char c = hx[2 * b + k];
                v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
            }
            mh[b] = (uint8_t)v;
        }
        int ubits = atoi(argv[4]);
        uint32_t umax = (ubits >= 32) ? 0xFFFFFFFFu : ((1u << ubits) - 1);
        int side_v = (argc == 6);
        tari_siphash_keys keys;
        tari_c29_derive_keys(nonce, mh, &keys);
        uint32_t us[64], vs[64];
        for (uint32_t b = 0; b < NEDGES; b += 64) {
            cf_edges64(&keys, b, us, vs);
            for (int j = 0; j < 64; j++) {
                if ((side_v ? vs[j] : us[j]) <= umax)
                    printf("%u %u %u\n", us[j], vs[j], b + (uint32_t)j);
            }
        }
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "file")) {
        // file mode: edge list "u v [idx]" lines (survivor dump);
        // peel (idempotent) + enumerate, anon output. Synthetic edge ids
        // (line numbers) serve the dedupe; cross-tool comparison is by
        // node set.
        std::vector<E> list;
        FILE *f = fopen(argv[2], "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
        char line[256];
        unsigned long lnno = 0;
        uint32_t a, b, c;
        while (fgets(line, sizeof line, f)) {
            const int n = sscanf(line, "%u %u %u", &a, &b, &c);
            if (n >= 2) list.push_back({ a, b, (uint32_t)lnno });
            lnno++;
        }
        fclose(f);
        fprintf(stderr, "file mode: %zu edges\n", list.size());
        peel_and_enumerate(list, 0, "-", 1);
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: cyclefind <seed_hex64> <max_keysets>\n"
                        "       cyclefind file <edgelist_file>\n"
                        "       cyclefind dumpu <nonce_hex64> <hash_hex64> "
                        "<ubits> [v]\n");
        return 2;
    }
    uint64_t seed = strtoull(argv[1], NULL, 16);
    int max_keysets = atoi(argv[2]);

    // degree counters: saturating uint8
    uint8_t *degU = (uint8_t *)malloc(NNODES);
    uint8_t *degV = (uint8_t *)malloc(NNODES);
    if (!degU || !degV) { fprintf(stderr, "oom\n"); return 1; }

    for (int j = 0; j < max_keysets; j++) {
        uint64_t nonce = splitmix64(seed + 0x9E3779B97F4A7C15ull * (uint64_t)j);
        uint8_t mh[32], pre[16];
        memcpy(pre, &seed, 8);
        uint64_t jj = (uint64_t)j;
        memcpy(pre + 8, &jj, 8);
        blake2b(mh, 32, pre, 16, NULL, 0);
        tari_siphash_keys keys;
        tari_c29_derive_keys(nonce, mh, &keys);
        fprintf(stderr, "keyset %d nonce=%016" PRIx64 " ...\n", j, nonce);

        // ---- pass 1: degree counts (saturating at 255; >=2 is all that is needed)
        memset(degU, 0, NNODES);
        memset(degV, 0, NNODES);
        uint32_t us[64], vs[64];
        for (uint32_t b = 0; b < NEDGES; b += 64) {
            cf_edges64(&keys, b, us, vs);
            for (int j = 0; j < 64; j++) {
                degU[us[j]] += (degU[us[j]] < 255);
                degV[vs[j]] += (degV[vs[j]] < 255);
            }
        }

        // ---- pass 2: keep edges with both endpoints degree >= 2
        std::vector<E> list;
        list.reserve(240000000);   // ~2.9 GB; round-0 survivors are ~40% of NEDGES
        for (uint32_t b = 0; b < NEDGES; b += 64) {
            cf_edges64(&keys, b, us, vs);
            for (int j = 0; j < 64; j++)
                if (degU[us[j]] >= 2 && degV[vs[j]] >= 2)
                    list.push_back({ us[j], vs[j], b + (uint32_t)j });
        }
        fprintf(stderr, "  round0 survivors: %zu\n", list.size());

        char hash_hex[65];
        for (int b = 0; b < 32; b++) sprintf(hash_hex + 2 * b, "%02x", mh[b]);
        peel_and_enumerate(list, nonce, hash_hex, 0);
        fflush(stdout);
    }
    free(degU);
    free(degV);
    return 0;
}
