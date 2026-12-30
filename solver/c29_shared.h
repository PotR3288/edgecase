// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// c29_shared.h - types shared between the solver TUs (driver, clean-room
// kernels, coupler units). It declares no kernel symbols: every GPU kernel in
// this build is defined in its own TU (see THIRD_PARTY_NOTICES.md for the
// provenance record).
#ifndef C29_SHARED_H
#define C29_SHARED_H

#include <cuda_runtime.h>
#include <stdint.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
// On Linux x86_64, uint64_t is `unsigned long`, but CUDA's device atomicExch
// overloads only cover `unsigned long long` (the original Windows build
// assumed the two coincide). Use ull explicitly so device atomics resolve.
typedef unsigned long long u64;

#ifndef RECOVERY_SLOTS
#define RECOVERY_SLOTS 42   // Tari Cuckaroo29 proofs are 42-cycles
#endif

// Default context count for C29_CONTEXTS. Per-arch behaviour switches live in
// the flag files, not in compute-capability branches: a single-arch build picks
// up -DC29_CONTEXTS_DEFAULT=<n> from solver/build_flags/<arch>.flags, all of
// which currently set 2. The multi-arch fatbin is compiled without those files
// and therefore runs at the 1 below; that is the only reason this default
// differs from the per-arch binaries. The C29_CONTEXTS env var always overrides
// either (explicit wins; same pattern as the other gates).
#ifndef C29_CONTEXTS_DEFAULT
#define C29_CONTEXTS_DEFAULT 1
#endif

#endif // C29_SHARED_H
