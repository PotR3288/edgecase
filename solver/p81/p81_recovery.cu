// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_recovery.cu: clean-room re-derivation of the GGM recovery trio
// (FluffyRecovery + the __constant__ candidate array + its two host upload
// helpers), written from this project's own mechanism notes only. The GPL
// sources (solver/c29_kernels.cu, solver/ggm_reference_kernel.cu, GGM
// upstream) were not read for this implementation; constants are transcribed
// from those notes, which pin them exactly (two-person clean-room rule: the
// notes were transcribed from those sources, the implementer may not read
// them). See p81_recovery.h for the kernel mapping and driver gate.
//
// Mechanism pins:
//   -    Constants: RECOVERY_SLOTS = 42 (TARI C29 proof size; GGM shipped 32
//        (the recorded Tari-specific delta); EDGEBITS = 29; NEDGES = 2^29;
//        EDGEMASK = 2^29-1; SENTINEL = 0xFFFFFFFF (u32); upload size
//        42*8 = 336 B, offset 0; launch 1024 x 512, dynamic smem 0.
//   -    Edge derivation (normative): SipHash-2-4 64-edge block chain,
//        state initialized from the four key lanes at the start of each
//        64-edge block, carried sequentially over the 64 indices; per index b:
//        v3 ^= b; 2 SIPROUNDs; v0 ^= b; v2 ^= 0xFF; 4 SIPROUNDs; out =
//        (v0^v1)^(v2^v3). lookup = sipblock[s] ^ sipblock[63] (s < 63), the
//        XOR-with-last chain (per-edge SipHash over the raw index does not
//        give the same u,v; the block chain is normative). u = lookup &
//        EDGEMASK, v = (lookup >> 32) & EDGEMASK.
//   -    Work partition: contiguous per-thread chunking, not grid-stride,
//        chunkSize = 2^29/numThreads; start = min(gid*chunkSize, totalEdges);
//        end = (gid == last) ? totalEdges : min(start+chunkSize, totalEdges)
//        (the LAST thread absorbs the remainder; geometry-proof). Tail clamp
//        sMax = min(63, end-1-blockBase), only in-range indices checked.
//        both orientations a = u|v<<32, b = v|u<<32 vs all 42 slots;
//        nonces[i] = (u32)(blockBase+s)+1 (+1 sentinel encoding, index 0 is a
//        legal match); writeback writes only resolved slots, -1 decode.
//        Plain shared writes, NO atomics (each index visited by exactly one
//        thread; the duplicate-endpoint corner case is ~2^-29 per slot,
//        do not "harden" with atomics).
//   -    Exactly TWO __syncthreads per block (post-init, pre-writeback),
//        OUTSIDE conditionals, hit by all 512 threads. Static smem 168 B
//        (u32 nonces[42]); per-thread local u64 sipblock[64] = 512 B.
//   -    TU-ownership rule: the __constant__ AND both helpers live in THIS TU
//        (same TU as the kernel, a cross-TU cudaMemcpyToSymbol lookup fails
//        with "invalid device symbol" without -rdc=true); the constant stays
//        TU-private, only the two extern-"C" helpers are exported.
//   -    Linux u64 discipline (u64 = unsigned long long via c29_shared.h).

#include <cuda_runtime.h>
#include "p81_recovery.h"

// ---- constants (transcribed from the mechanism notes; exact) --------------
#define P81R_EDGEBITS     29
#define P81R_NEDGES       (1ull << P81R_EDGEBITS)   // 536,870,912
#define P81R_EDGEMASK    0x1FFFFFFFull                // 2^29 - 1
#define P81R_SENTINEL    0xFFFFFFFFu                  // u32; 0xFF memset = -1
// RECOVERY_SLOTS (= 42) comes from c29_shared.h, the driver sizes buffers by
// TARI_C29_PROOFSIZE and the kernel by RECOVERY_SLOTS; all three must stay
// equal.

// ---- SipHash-2-4 block chain (normative) --------------------------------

__device__ __forceinline__ u64 p81r_rotl64(const u64 x, const unsigned b)
{
    return (x << b) | (x >> (64 - b));
}

// One SIPROUND (the Grin/Tari rotation order, rot_e = 21):
__device__ __forceinline__ void p81r_sipround(u64 &v0, u64 &v1, u64 &v2, u64 &v3)
{
    v0 += v1;
    v2 += v3;
    v1 = p81r_rotl64(v1, 13);
    v3 = p81r_rotl64(v3, 16);
    v1 ^= v0;
    v3 ^= v2;
    v0 = p81r_rotl64(v0, 32);
    v2 += v1;
    v0 += v3;
    v1 = p81r_rotl64(v1, 17);
    v3 = p81r_rotl64(v3, 21);
    v1 ^= v2;
    v3 ^= v0;
    v2 = p81r_rotl64(v2, 32);
}

// One chain step over index b (state CARRIES between steps within the block;
// initialized from the keys once per 64-edge block):
// v3 ^= b; 2 rounds; v0 ^= b; v2 ^= 0xFF; 4 rounds; out = (v0^v1)^(v2^v3).
__device__ __forceinline__ u64 p81r_sipstep(u64 &v0, u64 &v1, u64 &v2, u64 &v3, const u64 b)
{
    v3 ^= b;
    p81r_sipround(v0, v1, v2, v3);
    p81r_sipround(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xFFull;
    p81r_sipround(v0, v1, v2, v3);
    p81r_sipround(v0, v1, v2, v3);
    p81r_sipround(v0, v1, v2, v3);
    p81r_sipround(v0, v1, v2, v3);
    return (v0 ^ v1) ^ (v2 ^ v3);
}

__device__ __forceinline__ u64 p81r_min64(const u64 a, const u64 b)
{
    return a < b ? a : b;
}

// ---- TU-private device constant (TU-ownership rule) ---------------------
// The only device global the kernel reads: 42 packed candidate edges
// (u | v<<32), 336 B, uploaded per job by the helpers below. Single-flight
// invariant: one global array, worker-serialized.

static __constant__ u64 p81_recovery[RECOVERY_SLOTS];

// ---- host upload helpers (normative) ------------------------------------
// 42 * 8 = 336 bytes, offset 0. `const void *` to avoid u64/uint64_t friction
// across TUs on Linux x86_64. The async form is THE correct primitive for a
// cudaStreamNonBlocking consumer stream; the blocking form
// lands on the default stream (blocking-upload race class, kept for
// byte-identical GPL-arm semantics, not routed on the p81 arm).

extern "C" cudaError_t p81_recovery_set(const void *edges)
{
    return cudaMemcpyToSymbol(p81_recovery, edges, RECOVERY_SLOTS * sizeof(u64));
}

extern "C" cudaError_t p81_recovery_set_async(const void *edges, cudaStream_t stream)
{
    return cudaMemcpyToSymbolAsync(p81_recovery, edges, RECOVERY_SLOTS * sizeof(u64),
                                  0 /* offset */, cudaMemcpyHostToDevice, stream);
}

// ---- the recovery scan kernel (normative) -------------------------------

// __launch_bounds__(512) pins the launch geometry (1024 x 512) into ptxas'
// register budget. Root cause of the sm_120 launch failure: WITHOUT it,
// nvcc-13.0.88 ptxas allocates 164 registers/thread for THIS kernel at
// sm_120 (vs 126 at sm_86/89, arch-dependent allocation heuristics, no
// source-level arch branch). A 512-thread block needs 512 x 164 = 83,968
// registers but an sm_120 SM has 65,536, so cudaLaunchKernel REJECTS the
// launch with "too many resources requested for launch". The worker's
// <<<>>> return value is unchecked and the launch error is
// sticky-but-unread (cudaGetLastError), so cudaStreamSynchronize on the
// now-EMPTY stream returns cudaSuccess and d_idx keeps its 0xFF memset,
// every slot reads -1: the failure masqueraded as "kernel ran the full
// 2^29 scan but recorded no match". Evidence: the byte-identical kernel at
// 1024x512 fails to launch on the 5090 while the same kernel at 8192x64
// resolves cleanly; with __launch_bounds__(512) ptxas caps at REG:128
// (512x128 = 65,536 = the SM budget exactly) and the pinned 1024x512 launch
// resolves cleanly on sm_120. sm_86/89 are unaffected (126/128 regs,
// within budget before and after). An earlier #pragma unroll 1 on the
// 42-slot compare loop was dropped: the UR-promotion shuffle it eliminated
// was real sm_120-only codegen but not the defect (fixed and pre-fix
// binaries failed identically, both over-budget); it also doubled
// recovery time. __launch_bounds__ is a pure constraint: same source
// semantics, same launch geometry, byte-identical RECOVDUMP output.
extern "C" __global__ void __launch_bounds__(512)
p81_Recovery(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    int *indexes)
{
    __shared__ u32 nonces[RECOVERY_SLOTS];   // 168 B static smem

    const int lid = threadIdx.x;

    // Init: threads 0..41 sentinel the shared slots; barrier 1 of 2, outside
    // conditionals, hit by all 512 threads.
    if (lid < RECOVERY_SLOTS) nonces[lid] = P81R_SENTINEL;
    __syncthreads();

    // Work partition: contiguous per-thread chunking, not
    // grid-stride. The LAST thread absorbs the remainder so every edge index
    // is covered exactly once for any launch geometry (at the pinned 1024x512
    // geometry chunks are exact 1024-edge multiples of 64; remainder and tail
    // clamp are no-ops there; they keep arbitrary geometries correct).
    const u64 numThreads = (u64)gridDim.x * (u64)blockDim.x;
    const u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)lid;
    const u64 chunkSize = P81R_NEDGES / numThreads;
    const u64 start = p81r_min64(gid * chunkSize, P81R_NEDGES);
    const u64 end = (gid == numThreads - 1)
        ? P81R_NEDGES
        : p81r_min64(start + chunkSize, P81R_NEDGES);

    for (u64 blockBase = start; blockBase < end; blockBase += 64) {
        // Rebuild the 64-edge sipblock: state re-initialized from
        // the keys at the start of each block, chain carried over the 64
        // indices; then the XOR-with-last lookup is pre-applied (w[s] already
        // XORed with last for s < 63, identical to the per-lookup
        // form, same arithmetic as p81_seed.cu).
        u64 w[64];   // 512 B local per thread
        u64 v0 = v0i, v1 = v1i, v2 = v2i, v3 = v3i;
#pragma unroll
        for (int j = 0; j < 64; j++)
            w[j] = p81r_sipstep(v0, v1, v2, v3, blockBase + (u64)j);
        const u64 last = w[63];
#pragma unroll
        for (int j = 0; j < 63; j++)
            w[j] ^= last;

        // Tail clamp: only check in-range edge indices within this
        // thread's chunk, no out-of-range index can match.
        const int sMax = (int)p81r_min64((u64)63, end - 1 - blockBase);

        // s DESCENDING is the GPL iteration order; any order is
        // order is contract-legal, the duplicate-endpoint tie-break it
        // affects is unreachable in practice (~2^-29 per slot).
        for (int s = sMax; s >= 0; s--) {
            const u64 lookup = w[s];
            const u64 u = lookup & P81R_EDGEMASK;
            const u64 v = (lookup >> 32) & P81R_EDGEMASK;
            // Both orientations, the cycle walk's packed edge may have
            // either endpoint order.
            const u64 a = u | (v << 32);
            const u64 b = v | (u << 32);
#pragma unroll
            for (int i = 0; i < RECOVERY_SLOTS; i++) {
                if (p81_recovery[i] == a || p81_recovery[i] == b)
                    nonces[i] = (u32)(blockBase + (u64)s) + 1u;   // +1 sentinel encoding
            }
        }
    }

    // Barrier 2 of 2, outside conditionals, hit by all 512 threads: writeback
    // may read another thread's match.
    __syncthreads();

    // Writeback: threads 0..41 write only resolved slots, decoding
    // the +1 encoding. Unresolved slots stay untouched, the host's 0xFF
    // memset is what makes them read -1.
    if (lid < RECOVERY_SLOTS) {
        const u32 n = nonces[lid];
        if (n != P81R_SENTINEL)
            indexes[lid] = (int)(n - 1u);
    }
}
