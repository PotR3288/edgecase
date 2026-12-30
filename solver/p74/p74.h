// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p74.h - host API for the p74 clean-room C29 trim engine
// (solver/p74/p74_engine.cu). Derived from our own mechanism notes; the
// vendored solver/v3/ unit was not read (spec-first protocol).
//
// Selected by C29_LAYOUT_P74=1 in c29_solver.cu. The trim runs on the calling
// thread's default stream and is fully synchronous on return; survivors are
// packed u64 records (slot0 | slot1<<32, the production edge encoding).

#ifndef P74_H
#define P74_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p74_ctx p74_ctx;   // opaque handle over the device buffers

// Create a solver context on `device` (~6.7 GB VRAM: 5.94 GB trim buffer +
// 0.74 GB survivor staging). Returns NULL on init failure.
p74_ctx *p74_create(int device);

void p74_destroy(p74_ctx *ctx);

// One full trim (seed -> R0 x NB -> R1 -> R2 -> R3 -> late -> fused final) for
// nonce||mining_hash; ntrims in [5,64] (out-of-range falls back to the
// parity default 50). Survivors are delivered into edges_out by a SINGLE
// device-to-host copy of the fused-final compacted output, pass a pinned
// buffer, as the production flow does (it mirrors the baseline's
// h_edges_pinned handoff; no intermediate host vector or extra copies).
// Returns the count written (clamped to max_edges with a warning above it,
// mirroring the production MAX_TRIMMED clamp), or -1 on bad arguments.
// CUDA errors abort the process (production check() semantics).
int p74_trim(p74_ctx *ctx, uint64_t nonce, const uint8_t mining_hash[32], int ntrims,
             uint64_t *edges_out, uint32_t max_edges);

#ifdef __cplusplus
}   // extern "C"
#endif

#endif   // P74_H
