// keys_tool.cpp: print the cleanroom-derived siphash keys for
// <nonce> <mining-hash-hex> (one line: "k0 k1 k2 k3" in hex). Gate plumbing
// for the P3 trajectory/cycle-inventory oracle (trim_tool takes raw keys).
// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
#include "tari_c29_cleanroom.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <nonce> <mining-hash-64hex>\n", argv[0]);
        return 2;
    }
    uint8_t mh[32];
    const char *hx = argv[2];
    if (strlen(hx) != 64) { fprintf(stderr, "bad hash\n"); return 2; }
    for (int i = 0; i < 32; i++) {
        unsigned v;
        if (sscanf(hx + 2 * i, "%2x", &v) != 1) return 2;
        mh[i] = (uint8_t)v;
    }
    tari_siphash_keys k;
    tari_c29_derive_keys(strtoull(argv[1], NULL, 0), mh, &k);
    printf("%016llx %016llx %016llx %016llx\n",
           (unsigned long long)k.k0, (unsigned long long)k.k1,
           (unsigned long long)k.k2, (unsigned long long)k.k3);
    return 0;
}
