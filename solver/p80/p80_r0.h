// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p80_r0.h: coupler R0 front-end, clean-room reimplementation.
// Derived from our own mechanism notes only (geometry, kernel/host
// schedule).
//
// Self-contained: no includes from solver/v3 or c29_v3.cu. All geometry
// constants hardcoded from the geometry notes (coupler unit build:
// XBITS=7, IDXSHIFT=9).
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Coupler R0 phase: NB=2 launches of RoundR0Orig in REVERSE part order
// (part 1 first, then part 0; order is load-bearing).
//
// bufferA/idx0 layout and sizes are the coupler_ctx allocation.
// Caller must have zeroed idxE[1] and idxE[2] (dstIdx arrays) beforehand;
// this function does not memset any count array.
//
// Returns 0 on success, -1 on any launch error (cudaGetLastError checked
// after each launch). Returns -1 if qA or qB is zero.
int p80_r0_phase(void *bufferA, void *bufferB, unsigned *idx0,
                 size_t sizeA, size_t sizeB, void *stream);

#ifdef __cplusplus
}
#endif
