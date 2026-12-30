// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// c29_v3.h - C29 coupler host API. This covers only this project's own
// front-end lineage: the packed seed, the clean-room coupler R0 and the
// fused join.
// The vendored TARI.Miner unit behind C29_LAYOUT_V3 was removed; setting
// that variable is now a startup error.
//
// Only ONE path runs per invocation, so the CUDA stream conventions of the
// coupler and the baseline never interact within a solve loop.

#ifndef C29_V3_H
#define C29_V3_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct coupler_ctx coupler_ctx;   // opaque handle over the ~5.6 GB region

// Allocate the front-end buffers on `device`. Returns NULL on failure.
coupler_ctx *coupler_create(int device);
void coupler_destroy(coupler_ctx *ctx);

// Phase 1 ("seed" stage): SeedPackedK. k0..k3 = Tari siphash keys, same
// derivation as the baseline seed (clean-room oracle). Returns 0 on success.
int coupler_phase_seed(coupler_ctx *ctx, uint64_t k0, uint64_t k1, uint64_t k2, uint64_t k3, void *stream);

// Phase 2 ("r2ab" stage): RoundR0Orig ×NB (p80 clean-room R0 front-end,
// solver/p80/p80_r0.cu). Returns 0 on success.
int coupler_phase_r0(coupler_ctx *ctx, void *stream);

// Phase 3 ("join" stage): RoundToA fused R1 + re-bucket into the A-space
// format: dst_aspace = d_buffer (A-space), dst_counts = d_indexesA[0..4096)
// which the caller must pre-zero; bktOutSize = DUCK_EDGES_B/2. Returns 0 on
// success.
int coupler_phase_r1_adapter(coupler_ctx *ctx, void *dst_aspace, unsigned *dst_counts, int bktOutSize, void *stream);

#ifdef __cplusplus
}   // extern "C"
#endif

#endif   // C29_V3_H
