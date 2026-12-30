// p74_engine.cu: clean-room C29 trim engine (spec-first).
//
// Original implementation, derived from our own mechanism notes only.
// (spec-first protocol: solver/v3/* and c29_v3.cu were not read). Edge
// derivation reuses the repo's S0-validated clean-room primitives:
//   - host key derivation: cleanroom/tari_c29_cleanroom (BLAKE2b preimage)
//   - device 64-edge sipblock chain: c29_siphash.cuh (same graph)
//
// Mechanism:
//   Node = 29 bits, x:y:z = 6:6:17; edge record = uint2{slot0, slot1}.
//   bufferA: 4096 groups, cap EDGES_A; bufferB: 4096 groups, cap EDGES_B,
//   NB=2 parts. Rounds alternate the counted slot (UORV = r&1), keep edges
//   whose counted node appears >= 2 times in the group (2-bit smem degree
//   filter), and scatter survivors by the partner's top-12 bits with a
//   warp-aggregated ticket + min-clamp overflow.
//
//   Group-key invariant: the group's 12 implicit bits are the
//   top-12 of the slot counted THIS round, so the 2^17-bit z-bitmap makes the
//   filter exact over all 2^29 node identities.
//
//   Schedule (ntrims=50): seed -> R0 x NB parts (plain-round fallback;
//   dst-hash variant is a fast-follow) -> R1 join (NP=2) -> R2 -> R3 ->
//   late pairs r4..r(n-2) -> fused final round (FusedFinalTail):
//   same degree filter, survivors compacted DIRECTLY into the packed-u64
//   output array -> ONE D2H copy into the caller's (pinned) host buffer.
//
// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 PotR3288

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

#include <cuda_runtime.h>

#include "cleanroom/tari_c29_cleanroom.h"  // host key derivation (oracle lineage)
#include "c29_siphash.cuh"         // device dipblock chain (S0-validated)

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t _e = (call);                                            \
        if (_e != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                    cudaGetErrorString(_e), __FILE__, __LINE__);            \
            exit(2);                                                        \
        }                                                                   \
    } while (0)

// ---------------------------------------------------------------------------
// constants (geometry and buffer allocation)
// ---------------------------------------------------------------------------
static const u32 NX = 64, NY = 64;
static const u32 XBITS = 6, YBITS = 6, ZBITS = 17;
static const u32 NZ = 1u << ZBITS;              // 131072
static const u32 ZMASK = NZ - 1;
static const u32 XMASK = NX - 1;
static const u32 NEDGES = 1u << 29;             // 2^29 edges
static const u32 EDGE_BLOCK = 64;
static const u64 N_BLOCKS = NEDGES / EDGE_BLOCK; // 2^23 dipblocks

static const u32 EDGES_A = 136128;              // NZ*133/128
static const u32 EDGES_B = 90112;               // NZ*88/128
static const u32 NB = 2;
static const u32 EDGES_B_NPB = EDGES_B / NB;    // 45056  R0 part cap
static const u32 EDGES_B_H = EDGES_B / 2;       // 45056  R1/R2 in-out caps
static const u32 EDGES_A_Q = EDGES_A / 4;       // 34032
static const u32 EDGES_B_Q = EDGES_B / 4;       // 22528

static const u64 ROW_EDGES_A = (u64)EDGES_A * NY;
static const u64 ROW_EDGES_B = (u64)EDGES_B * NY;
static const u64 sizeA = ROW_EDGES_A * NX * 8;  // 4,460,642,304 B
static const u64 sizeB = ROW_EDGES_B * NX * 8;  // 2,960,794,624 B
static const u64 qB = sizeB / NB;               // 1,480,397,312 B
static const u64 bufferSize = sizeA + qB;       // single malloc
static const u64 bufferB_off = sizeA - qB;      // bufferB = tail of alloc
static const u64 PART_EDGES = qB / 8;           // 184,549,376 edges per part

// smem counter arena: seen-once bitmap (4096 words) +
// seen-twice bitmap at word offset NZ/32+1; arena = NZ/16+1 words (~32 KB).
static const u32 DUP_OFF = NZ / 32 + 1;          // 4097
static const u32 ROUND_WORDS = NZ / 16 + 1;      // 8193
#define SENTINEL_BUCKET 4096u  // not a real bucket (< 4096 real)

// ---------------------------------------------------------------------------
// device: 2-bit degree filter
// ---------------------------------------------------------------------------
__device__ __forceinline__ void increase2b(u32 *ec, u32 z) {
    const u32 w = z >> 5, b = 1u << (z & 31);
    const u32 old = atomicOr(ec + w, b);
    if (old & b) atomicOr(ec + DUP_OFF + w, b);
}
__device__ __forceinline__ bool dup_set(const u32 *ec, u32 z) {
    return (ec[DUP_OFF + (z >> 5)] >> (z & 31)) & 1u;
}

// warp-aggregated ticket scatter with min-clamp overflow:
// one atomicAdd per (warp, dest bucket); lanes ranked via popc; positions
// >= maxOut are dropped (deterministic per-group kept = min(arrivals, cap)).
__device__ __forceinline__ void warp_ticket(uint2 *dst, u32 *dstIdx,
                                            int maxOut, uint2 e, u32 bucket) {
    const unsigned m = __match_any_sync(0xffffffffu, bucket);
    const int lane = threadIdx.x & 31;
    const int leader = __ffs((int)m) - 1;
    u32 base = 0;
    if (lane == leader && bucket != SENTINEL_BUCKET)
        base = atomicAdd(&dstIdx[bucket], (u32)__popc(m));
    base = __shfl_sync(m, base, leader);
    if (bucket == SENTINEL_BUCKET) return;
    const u32 rank = (u32)__popc(m & ((1u << lane) - 1u));
    const u32 pos = base + rank;
    if (pos < (u32)maxOut) dst[(size_t)bucket * maxOut + pos] = e;
}

// ---------------------------------------------------------------------------
// seed: direct warp-scatter into bufferA groups keyed by the top-12 of slot0
// (lean-seed substitution; same edge set / grid / caps as the
// SeedA(spill)->SeedB pair, clamps sit at ~14 sigma and do not fire, so
// trajectory parity holds from R0's input on).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512)
p74_seed_kernel(const u64 k0, const u64 k1, const u64 k2, const u64 k3,
            uint2 *__restrict__ dst, u32 *__restrict__ dstIdx,
            const int side_v) {
    const u64 blk = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= N_BLOCKS) return;   // grid covers N_BLOCKS exactly
    u64 w[EDGE_BLOCK];
    c29_siphash::sipblock(k0, k1, k2, k3, blk * EDGE_BLOCK, w);
    const u32 MASK29 = (1u << 29) - 1;
    for (int j = 0; j < EDGE_BLOCK; j++) {
        const u32 u = (u32)(w[j] & MASK29);
        const u32 v = (u32)((w[j] >> 32) & MASK29);
        // group key = top-12 of slot0 (see header note). --side v stores the
        // V endpoint in slot0 (V-side trimmed first), a structural variant
        // for trajectory-parity diagnosis.
        const uint2 e = side_v ? make_uint2(v, u) : make_uint2(u, v);
        const u32 b0 = side_v ? v : u;
        warp_ticket(dst, dstIdx, (int)EDGES_A, e, b0 >> ZBITS);
    }
}

// ---------------------------------------------------------------------------
// staged-smem seed (env C29_SEED_SMEM=1, default off),
// gen+count in shared memory, ONE global reservation per (CTA, nonzero
// bucket), then a single global write pass with bucket-major runs.
// Derived from our own mechanism notes only (clean-room rules unchanged).
//
// Parity contract vs the default lean seed (p74_seed_kernel):
//   - identical edge set and group keys (top-12 of slot0);
//   - dstIdx[b] accumulates all arrivals (clamped or not), exactly as
//     warp_ticket does; positions >= EDGES_A are dropped with the same
//     min-clamp semantics (arrivals sit ~14 sigma under the cap, so the
//     clamp never fires on this schedule, but the rule is reproduced);
//   - within-bucket arrival order is scheduler-dependent in both arms, so
//     the seed-dump parity harness canonicalizes per-group multisets
//     (order-independent digests).
//
// packed[b] (u32): low 18 bits = this CTA's reserved global run base (the
// value returned by the reserve atomicAdd on dstIdx[b]); high 14 bits =
// per-CTA rank counter. Count pass packs the per-bucket count the same way
// (TILE=16384 edges/CTA => count/rank < 2^14; base < 2^18 with >= 2x
// headroom over the worst observed arrivals ~136K). The reserve pass
// overwrites the word with the base, so the emit pass re-ranks from zero,
// ranks 0..cnt-1 give the same distinct positions the count pass saw.
// ---------------------------------------------------------------------------
static const u32 P77_TPB = 256;
static const u32 P77_TILE = P77_TPB * EDGE_BLOCK;   // 16384 edges per CTA
static const u32 P77_PACKED_BASE_BITS = 18;
static const u32 P77_PACKED_BASE_MASK = (1u << 18) - 1;
static const u32 P77_RANK_STEP = 1u << 18;

__global__ void __launch_bounds__(256)
p74_seed_smem_kernel(const u64 k0, const u64 k1, const u64 k2, const u64 k3,
                     uint2 *__restrict__ dst, u32 *__restrict__ dstIdx,
                     const int side_v) {
    __shared__ u32 packed[NX * NY];
    const u64 blk = (u64)blockIdx.x * P77_TPB + threadIdx.x;
    if (blk >= N_BLOCKS) return;   // grid covers N_BLOCKS exactly
    for (u32 i = threadIdx.x; i < NX * NY; i += P77_TPB) packed[i] = 0;
    __syncthreads();

    u64 w[EDGE_BLOCK];
    c29_siphash::sipblock(k0, k1, k2, k3, blk * EDGE_BLOCK, w);
    const u32 MASK29 = (1u << 29) - 1;

    // pass 1: gen (local w, single gen, no re-derivation) + smem count
    for (int j = 0; j < EDGE_BLOCK; j++) {
        const u32 u = (u32)(w[j] & MASK29);
        const u32 v = (u32)((w[j] >> 32) & MASK29);
        atomicAdd(&packed[(side_v ? v : u) >> ZBITS], P77_RANK_STEP);
    }
    __syncthreads();

    // pass 2: reserve, one global atomic per (CTA, nonzero bucket); the
    // word becomes base | 0 (rank restarts at zero for the emit pass).
    for (u32 b = threadIdx.x; b < NX * NY; b += P77_TPB) {
        const u32 c = packed[b] >> P77_PACKED_BASE_BITS;
        if (c) packed[b] = atomicAdd(&dstIdx[b], c);
    }
    __syncthreads();

    // pass 3: emit once, single global write pass, bucket-major runs
    for (int j = 0; j < EDGE_BLOCK; j++) {
        const u32 u = (u32)(w[j] & MASK29);
        const u32 v = (u32)((w[j] >> 32) & MASK29);
        const uint2 e = side_v ? make_uint2(v, u) : make_uint2(u, v);
        const u32 b = (side_v ? v : u) >> ZBITS;
        const u32 old = atomicAdd(&packed[b], P77_RANK_STEP);
        const u32 pos = (old & P77_PACKED_BASE_MASK) + (old >> P77_PACKED_BASE_BITS);
        if (pos < EDGES_A) dst[(size_t)b * EDGES_A + pos] = e;
    }
}

// gen-only component kernel (Amdahl split): runs the full dipblock chain
// and folds w into one word; the store almost never fires (DCE guard only).
__global__ void __launch_bounds__(512)
p74_seed_gen_kernel(const u64 k0, const u64 k1, const u64 k2, const u64 k3,
                    u64 *__restrict__ sink) {
    const u64 blk = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= N_BLOCKS) return;
    u64 w[EDGE_BLOCK];
    c29_siphash::sipblock(k0, k1, k2, k3, blk * EDGE_BLOCK, w);
    u64 acc = 0;
    for (int j = 0; j < EDGE_BLOCK; j++) acc ^= w[j] + (u64)j;
    if (acc == 0x1eadbeefcafebabbull) sink[blk] = acc;
}

// ---------------------------------------------------------------------------
// round kernel family: one 1024-thread CTA per source group;
// count pass -> __syncthreads -> filter+scatter pass (re-read) ->
// optional self-zero of the source count.
// Source stride == maxIn, dest stride == maxOut in this schedule.
// ---------------------------------------------------------------------------
template <int MAXIN, int MAXOUT, int UORV>
__global__ void __launch_bounds__(1024)
p74_round1_kernel(const uint2 *__restrict__ src, u32 *__restrict__ srcIdx,
              uint2 *__restrict__ dst, u32 *__restrict__ dstIdx) {
    __shared__ u32 ec[ROUND_WORDS];
    for (u32 i = threadIdx.x; i < ROUND_WORDS; i += blockDim.x) ec[i] = 0;
    __syncthreads();

    const u32 group = blockIdx.x;
    const u32 n = min(srcIdx[group], (u32)MAXIN);
    const uint2 *p = src + (size_t)group * MAXIN;

    // pass 1: count, node = UORV ? slot1 : slot0
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const uint2 e = p[i];
        const u32 node = UORV ? e.y : e.x;
        increase2b(ec, node & ZMASK);
    }
    __syncthreads();

    // pass 2: filter + scatter, dest = partner >> ZBITS.
    // Uniform chunk loop keeps all lanes of a warp converged for match_any.
    for (u32 base = 0; base < n; base += blockDim.x) {
        const u32 i = base + threadIdx.x;
        uint2 e = make_uint2(0, 0);
        u32 bucket = SENTINEL_BUCKET;
        if (i < n) {
            e = p[i];
            const u32 node = UORV ? e.y : e.x;
            if (dup_set(ec, node & ZMASK))
                bucket = (UORV ? e.x : e.y) >> ZBITS;   // record not swapped
        }
        warp_ticket(dst, dstIdx, MAXOUT, e, bucket);
    }
    __syncthreads();
    // self-zero: buffer pre-cleaned for its next use as destination
    if (threadIdx.x == 0) srcIdx[group] = 0;
}

// R1 join: NP=2 part loop, both bufferB parts feed one CTA's
// degree filter; survivors scatter into the joined bufferA groups.
template <int MAXIN, int MAXOUT, int UORV>
__global__ void __launch_bounds__(1024)
p74_round2_kernel(const uint2 *__restrict__ srcA, u32 *__restrict__ srcIdxA,
              const uint2 *__restrict__ srcB, u32 *__restrict__ srcIdxB,
              uint2 *__restrict__ dst, u32 *__restrict__ dstIdx) {
    __shared__ u32 ec[ROUND_WORDS];
    for (u32 i = threadIdx.x; i < ROUND_WORDS; i += blockDim.x) ec[i] = 0;
    __syncthreads();

    const u32 group = blockIdx.x;
    const u32 nA = min(srcIdxA[group], (u32)MAXIN);
    const u32 nB = min(srcIdxB[group], (u32)MAXIN);
    const uint2 *pA = srcA + (size_t)group * MAXIN;
    const uint2 *pB = srcB + (size_t)group * MAXIN;

    for (u32 i = threadIdx.x; i < nA; i += blockDim.x) {
        const uint2 e = pA[i];
        increase2b(ec, (UORV ? e.y : e.x) & ZMASK);
    }
    for (u32 i = threadIdx.x; i < nB; i += blockDim.x) {
        const uint2 e = pB[i];
        increase2b(ec, (UORV ? e.y : e.x) & ZMASK);
    }
    __syncthreads();

    for (u32 base = 0; base < nA; base += blockDim.x) {
        const u32 i = base + threadIdx.x;
        uint2 e = make_uint2(0, 0);
        u32 bucket = SENTINEL_BUCKET;
        if (i < nA) {
            e = pA[i];
            if (dup_set(ec, (UORV ? e.y : e.x) & ZMASK))
                bucket = (UORV ? e.x : e.y) >> ZBITS;
        }
        warp_ticket(dst, dstIdx, MAXOUT, e, bucket);
    }
    for (u32 base = 0; base < nB; base += blockDim.x) {
        const u32 i = base + threadIdx.x;
        uint2 e = make_uint2(0, 0);
        u32 bucket = SENTINEL_BUCKET;
        if (i < nB) {
            e = pB[i];
            if (dup_set(ec, (UORV ? e.y : e.x) & ZMASK))
                bucket = (UORV ? e.x : e.y) >> ZBITS;
        }
        warp_ticket(dst, dstIdx, MAXOUT, e, bucket);
    }
    __syncthreads();
    if (threadIdx.x == 0) { srcIdxA[group] = 0; srcIdxB[group] = 0; }
}

// ---------------------------------------------------------------------------
// Merged single-config Round<1>: the R2/R3 pair
// (p74_round1_kernel<45056,34032,0> and <34032,22528,1>) differ only in the
// maxIn/maxOut/UORV config, so ONE compiled instantiation with runtime caps
// covers both (template constants become kernel arguments; warp_ticket and
// the 2-bit filter already take them at runtime). Launched for R2+R3 when
// C29_P78=1 (default OFF). Keep/drop semantics are IDENTICAL by
// construction: same count pass, same dup-bit filter, same warp ticket with
// the same min-clamp, same self-zero. R2 and R3 themselves remain two
// sequential launches (R3 reads R2's output, a one-launch fusion is
// impossible without breaking the data dependency); the merge removes only
// the second compiled config.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(1024)
p74_round_rt_kernel(const uint2 *__restrict__ src, u32 *__restrict__ srcIdx,
              uint2 *__restrict__ dst, u32 *__restrict__ dstIdx,
              const int maxIn, const int maxOut, const int uorv) {
    __shared__ u32 ec[ROUND_WORDS];
    for (u32 i = threadIdx.x; i < ROUND_WORDS; i += blockDim.x) ec[i] = 0;
    __syncthreads();

    const u32 group = blockIdx.x;
    const u32 n = min(srcIdx[group], (u32)maxIn);
    const uint2 *p = src + (size_t)group * maxIn;

    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const uint2 e = p[i];
        const u32 node = uorv ? e.y : e.x;
        increase2b(ec, node & ZMASK);
    }
    __syncthreads();

    for (u32 base = 0; base < n; base += blockDim.x) {
        const u32 i = base + threadIdx.x;
        uint2 e = make_uint2(0, 0);
        u32 bucket = SENTINEL_BUCKET;
        if (i < n) {
            e = p[i];
            const u32 node = uorv ? e.y : e.x;
            if (dup_set(ec, node & ZMASK))
                bucket = (uorv ? e.x : e.y) >> ZBITS;
        }
        warp_ticket(dst, dstIdx, maxOut, e, bucket);
    }
    __syncthreads();
    if (threadIdx.x == 0) srcIdx[group] = 0;
}

// fused final round + tail compaction (FusedFinalTail). Same 2-bit
// degree filter as a late round (same counted slot, same read clamp MAXIN),
// but instead of scattering into 4096 buckets, survivors are compacted
// DIRECTLY into the packed-u64 output array: one
// global atomic ticket per CTA (thread 0 reserves min(survivors, CAP) slots),
// survivors then rank via a smem counter and write at base+rank. Records are
// packed slot0 | slot1<<32, the production edge encoding. Per-group cap CAP
// (= the late-round maxOut) and the rank >= CAP drop preserve the late-round
// keep/drop semantics exactly; compaction order is CTA-atomic arrival order,
// which the consumers (multiset digest, host walk) are insensitive to.
template <int MAXIN, int CAP, int UORV>
__global__ void __launch_bounds__(1024)
p74_final_kernel(const uint2 *__restrict__ src, u32 *__restrict__ srcIdx,
                 u64 *__restrict__ out, u32 *__restrict__ total) {
    __shared__ u32 ec[ROUND_WORDS];
    __shared__ u32 scnt, sbase;
    for (u32 i = threadIdx.x; i < ROUND_WORDS; i += blockDim.x) ec[i] = 0;
    if (threadIdx.x == 0) scnt = 0;
    __syncthreads();

    const u32 group = blockIdx.x;
    const u32 n = min(srcIdx[group], (u32)MAXIN);
    const uint2 *p = src + (size_t)group * MAXIN;

    // pass 1: degree count
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const uint2 e = p[i];
        increase2b(ec, (UORV ? e.y : e.x) & ZMASK);
    }
    __syncthreads();

    // pass 2: survivor count (per-CTA aggregate -> ONE global atomic/CTA)
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const uint2 e = p[i];
        if (dup_set(ec, (UORV ? e.y : e.x) & ZMASK)) atomicAdd(&scnt, 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sbase = atomicAdd(total, min(scnt, (u32)CAP));
        scnt = 0;   // reused as the rank counter for pass 3
    }
    __syncthreads();

    // pass 3: rank + direct compacted write (drops preserve the per-group cap)
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const uint2 e = p[i];
        if (dup_set(ec, (UORV ? e.y : e.x) & ZMASK)) {
            const u32 rank = atomicAdd(&scnt, 1u);
            if (rank < (u32)CAP)
                out[(size_t)sbase + rank] = (u64)e.x | ((u64)e.y << 32);
        }
    }
    __syncthreads();
    // self-zero: buffer pre-cleaned for its next use as destination
    if (threadIdx.x == 0) srcIdx[group] = 0;
}

// ---------------------------------------------------------------------------
// canonical seed dump digests (order-independent per-group
// multiset signatures), the parity harness for the staged-smem seed.
// Per group g: [clamped count | sum(splitmix(e)) | xor(splitmix(e^SALT))]
// over the packed-u64 edge records; identical signature across arms iff the
// emitted multisets are identical (probabilistic, splitmix64 64+64 bits per
// group). Kernel is DRAM-bound: one pass over the seeded bufferA groups.
// ---------------------------------------------------------------------------
__device__ __forceinline__ u64 p77_splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__global__ void __launch_bounds__(1024)
p74_seed_digest_kernel(const uint2 *__restrict__ src, const u32 *__restrict__ idx,
                       u64 *__restrict__ dig) {
    __shared__ u64 sh[32 * 3];
    const u32 g = blockIdx.x;
    const u32 n = min(idx[g], EDGES_A);
    const uint2 *p = src + (size_t)g * EDGES_A;
    u64 s = 0, x = 0;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const u64 e = (u64)p[i].x | ((u64)p[i].y << 32);
        s += p77_splitmix64(e);
        x ^= p77_splitmix64(e ^ 0xd1b54a32d192ed03ull);
    }
    // warp reduce
    for (int o = 16; o; o >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, o);
        x ^= __shfl_down_sync(0xffffffffu, x, o);
    }
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (lane == 0) {
        sh[warp] = s;
        sh[32 + warp] = x;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 ts = 0, tx = 0;
        for (u32 w = 0; w < nw; w++) { ts += sh[w]; tx ^= sh[32 + w]; }
        dig[g] = n;
        dig[NX * NY + g] = ts;
        dig[2 * NX * NY + g] = tx;
    }
}

// ---------------------------------------------------------------------------
// host
// ---------------------------------------------------------------------------
static u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static void parse_hash(const char *hex, u8 out[32]) {
    if (strlen(hex) != 64) { fprintf(stderr, "bad --hash (need 64 hex)\n"); exit(2); }
    for (int i = 0; i < 32; i++) {
        unsigned v;
        if (sscanf(hex + 2 * i, "%2x", &v) != 1) { fprintf(stderr, "bad hex\n"); exit(2); }
        out[i] = (u8)v;
    }
}

struct RunResult {
    std::vector<u64> round_totals;   // kept edges after each round (clamped)
    u64 final_nedges = 0;
    u64 digest = 0;                  // order-independent multiset digest
    bool seed_smem = false;          // arm used for the seed
    double seed_ms = 0, r0_ms = 0, r1_ms = 0, r2_ms = 0, r3_ms = 0,
           late_ms = 0, tail_ms = 0;
};

// Persistent device state (single allocation + counter slices).
// Owns the whole trim schedule; reusable across nonces (counter arrays are
// re-zeroed at the start of every run()).
static const u64 OUT_CAP_EDGES = (u64)NX * NY * EDGES_B_Q;   // 92.3M slots max
static const u64 STAGE_CAP_EDGES = 8ull << 20;   // standalone staging cap
                                                // (mirrors production MAX_TRIMMED)

struct P74HostCtx {
    u8 *d_base = nullptr;
    uint2 *A = nullptr, *B = nullptr;
    u32 *d_idx = nullptr, *idxA = nullptr, *idxB1 = nullptr, *idxB2 = nullptr;
    u64 *d_out = nullptr;
    u32 *d_total = nullptr;        // fused-final survivor total (device)
    u32 *h_total = nullptr;       // pinned 4-byte count readback
    u64 *h_stage = nullptr;       // pinned staging (standalone tool runs)
    std::vector<u32> h_cnt;
    int seed_smem_ovr = -1;       // -1 = follow C29_SEED_SMEM env (default OFF)

    // staged-smem seed selection gate. Default OFF: without
    // the env var (or with any value other than "1") the trim is byte-for
    // byte the default arm. The standalone driver can override with
    // --seed-smem 0|1 for same-process A/B benches.
    bool seed_smem_on() const {
        if (seed_smem_ovr >= 0) return seed_smem_ovr != 0;
        const char *e = getenv("C29_SEED_SMEM");
        return e && strcmp(e, "1") == 0;
    }

    // p78 arm gate (default off): C29_P78=1 selects the p78 arm,
    // the merged single-config Round<1> pair (p74_round_rt_kernel for
    // R2+R3). Without the env (or any value other than "1") the trim is
    // byte-for-byte the default arm. R0 folding and SeedB dedup are
    // not applicable here: the R0 degree filter is a global-per-group
    // property, so any fold shape costs at least the pass it eliminates,
    // and the lean seed is already a single launch, so the vendored
    // multi-launch SeedB staging does not exist here.
    int p78_ovr = -1;               // -1 = follow C29_P78 env (default OFF)
    bool p78_on() const {
        if (p78_ovr >= 0) return p78_ovr != 0;
        const char *e = getenv("C29_P78");
        return e && strcmp(e, "1") == 0;
    }

    bool init(int device) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
        if (cudaMalloc(&d_base, bufferSize) != cudaSuccess) return false;
        A = (uint2 *)d_base;
        B = (uint2 *)(d_base + bufferB_off);
        if (cudaMalloc(&d_idx, (size_t)(NB + 1) * NX * NY * 4) != cudaSuccess) return false;
        idxA = d_idx; idxB1 = d_idx + NX * NY; idxB2 = d_idx + 2 * NX * NY;
        if (cudaMalloc(&d_out, OUT_CAP_EDGES * 8) != cudaSuccess) return false;
        if (cudaMalloc(&d_total, 4) != cudaSuccess) return false;
        if (cudaHostAlloc((void **)&h_total, 4, cudaHostAllocDefault) != cudaSuccess) return false;
        if (cudaHostAlloc((void **)&h_stage, STAGE_CAP_EDGES * 8, cudaHostAllocDefault) != cudaSuccess)
            return false;
        h_cnt.resize(NX * NY);
        return true;
    }

    void destroy() {
        if (d_base) cudaFree(d_base);
        if (d_idx) cudaFree(d_idx);
        if (d_out) cudaFree(d_out);
        if (d_total) cudaFree(d_total);
        if (h_total) cudaFreeHost(h_total);
        if (h_stage) cudaFreeHost(h_stage);
        d_base = nullptr; d_idx = nullptr; d_out = nullptr;
        d_total = nullptr; h_total = nullptr; h_stage = nullptr;
    }

    u64 slice_total(u32 *slice, u32 cap) {
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), slice, NX * NY * 4, cudaMemcpyDeviceToHost));
        u64 s = 0;
        for (u32 d = 0; d < NX * NY; d++) s += min(h_cnt[d], cap);
        return s;
    }

    // One full trim. Survivors are delivered to
    // `out_host` (>= max_edges slots, pinned recommended) by a SINGLE D2H
    // copy of the fused-final compacted output, the reference handoff shape
    // (no compaction kernel, no host prefix pass, no intermediate vector or
    // extra host-side copies; the 4-byte total readback is the same
    // copy_count step the reference performs). Records are packed u64
    // (slot0 | slot1<<32, the production edge encoding). When `R` is
    // non-NULL the run is instrumented: per-stage event timing, per-round
    // kept totals and stdout traces (the standalone trajectory tool);
    // production callers pass NULL for the zero-overhead path (the trailing
    // survivor D2H is the only sync). Returns the survivor count clamped to
    // max_edges (warning printed above the cap, mirroring the production
    // MAX_TRIMMED clamp).
    u64 run(u64 k0, u64 k1, u64 k2, u64 k3, int ntrims, int side_v, RunResult *R,
            u64 *out_host, u64 max_out) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        double stage_ms = 0;
        if (R) { CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1)); }
        auto timed = [&](auto &&fn) {
            if (!R) { fn(); return; }
            CUDA_CHECK(cudaEventRecord(ev0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaGetLastError());
            float f = 0;
            CUDA_CHECK(cudaEventElapsedTime(&f, ev0, ev1));
            stage_ms = f;
        };

        CUDA_CHECK(cudaMemset(d_idx, 0, (size_t)(NB + 1) * NX * NY * 4));
        CUDA_CHECK(cudaMemset(d_total, 0, 4));

        // ---- seed (C29_SEED_SMEM=1 selects the staged-smem
        // seed; default arm unchanged) ----
        timed([&] {
            if (seed_smem_on())
                p74_seed_smem_kernel<<<(int)(N_BLOCKS / P77_TPB), P77_TPB>>>(
                    k0, k1, k2, k3, A, idxA, side_v);
            else
                p74_seed_kernel<<<(int)(N_BLOCKS / 512), 512>>>(
                    k0, k1, k2, k3, A, idxA, side_v);
        });
        if (R) {
            R->seed_ms = stage_ms;
            R->seed_smem = seed_smem_on();
            const u64 kept = slice_total(idxA, EDGES_A);
            printf("run seed: %.1f ms kept=%llu (dropped %llu)\n", R->seed_ms,
                   (unsigned long long)kept, (unsigned long long)((u64)NEDGES - kept));
            fflush(stdout);
        }

        // ---- R0 x NB parts (plain-round fallback) ----
        // Launch the tail-source part FIRST: B's part-0 region overlaps
        // bufferA's last qB bytes, so A-groups [~2739,4096) must be consumed
        // before part 0's writes land there (overlap geometry).
        timed([&] {
            for (int p = (int)NB - 1; p >= 0; p--)
                p74_round1_kernel<EDGES_A, (int)EDGES_B_NPB, 0><<<NX * NY / NB, 1024>>>(
                    A + (size_t)p * (NX * NY / NB) * EDGES_A,
                    idxA + p * (NX * NY / NB),
                    B + (size_t)p * PART_EDGES,
                    p ? idxB2 : idxB1);
        });
        if (R) {
            R->r0_ms = stage_ms;
            R->round_totals.push_back(slice_total(idxB1, EDGES_B_NPB) +
                                      slice_total(idxB2, EDGES_B_NPB));
            printf("run R0:   %.1f ms kept=%llu\n", R->r0_ms,
                   (unsigned long long)R->round_totals.back());
            fflush(stdout);
        }

        // ---- R1 join ----
        timed([&] {
            p74_round2_kernel<(int)EDGES_B_NPB, (int)EDGES_B_H, 1><<<NX * NY, 1024>>>(
                B, idxB1, B + PART_EDGES, idxB2, A, idxA);
        });
        if (R) {
            R->r1_ms = stage_ms;
            R->round_totals.push_back(slice_total(idxA, EDGES_B_H));
            printf("run R1:   %.1f ms kept=%llu\n", R->r1_ms,
                   (unsigned long long)R->round_totals.back());
            fflush(stdout);
        }

        // ---- R2 (C29_P78=1 merges the R2/R3 pair onto the
        // single-config p74_round_rt_kernel; default arm byte-untouched) ----
        timed([&] {
            if (p78_on())
                p74_round_rt_kernel<<<NX * NY, 1024>>>(
                    A, idxA, B, idxB1, (int)EDGES_B_H, (int)EDGES_A_Q, 0);
            else
                p74_round1_kernel<(int)EDGES_B_H, (int)EDGES_A_Q, 0><<<NX * NY, 1024>>>(
                    A, idxA, B, idxB1);
        });
        if (R) {
            R->r2_ms = stage_ms;
            R->round_totals.push_back(slice_total(idxB1, EDGES_A_Q));
            printf("run R2:   %.1f ms kept=%llu\n", R->r2_ms,
                   (unsigned long long)R->round_totals.back());
            fflush(stdout);
        }

        // ---- R3 (second half of the merged pair; see R2 note) ----
        timed([&] {
            if (p78_on())
                p74_round_rt_kernel<<<NX * NY, 1024>>>(
                    B, idxB1, A, idxA, (int)EDGES_A_Q, (int)EDGES_B_Q, 1);
            else
                p74_round1_kernel<(int)EDGES_A_Q, (int)EDGES_B_Q, 1><<<NX * NY, 1024>>>(
                    B, idxB1, A, idxA);
        });
        if (R) {
            R->r3_ms = stage_ms;
            R->round_totals.push_back(slice_total(idxA, EDGES_B_Q));
            printf("run R3:   %.1f ms kept=%llu\n", R->r3_ms,
                   (unsigned long long)R->round_totals.back());
            fflush(stdout);
        }

        // ---- late rounds r4..r(n-2) (r(n-1) is the fused final below) ----
        for (int r = 4; r < ntrims - 1; r++) {
            const bool even = (r & 1) == 0;
            uint2 *src = even ? A : B;
            u32 *sidx = even ? idxA : idxB1;
            uint2 *dst = even ? B : A;
            u32 *didx = even ? idxB1 : idxA;
            timed([&] {
                if (r & 1)
                    p74_round1_kernel<(int)EDGES_B_Q, (int)EDGES_B_Q, 1>
                        <<<NX * NY, 1024>>>(src, sidx, dst, didx);
                else
                    p74_round1_kernel<(int)EDGES_B_Q, (int)EDGES_B_Q, 0>
                        <<<NX * NY, 1024>>>(src, sidx, dst, didx);
            });
            if (R) {
                if (r == 4) R->late_ms = stage_ms;
                else R->late_ms += stage_ms;
                R->round_totals.push_back(slice_total(didx, EDGES_B_Q));
                printf("run r%d:  %.2f ms kept=%llu\n", r, stage_ms,
                       (unsigned long long)R->round_totals.back());
                fflush(stdout);
            }
        }

        // ---- fused final round + tail (FusedFinalTail): the last
        // round keeps the same degree filter / UORV / caps, but compacts
        // survivors directly into d_out; the host then receives them via a
        // single D2H copy into the caller's buffer (4-byte count readback
        // first, mirroring the reference copy_count -> EdgeCopy pair).
        u64 tot = 0;
        timed([&] {
            const bool odd = ((ntrims - 1) & 1) != 0;
            u32 *sidx = odd ? idxB1 : idxA;
            uint2 *src = odd ? B : A;
            if (odd)
                p74_final_kernel<(int)EDGES_B_Q, (int)EDGES_B_Q, 1>
                    <<<NX * NY, 1024>>>(src, sidx, d_out, d_total);
            else
                p74_final_kernel<(int)EDGES_B_Q, (int)EDGES_B_Q, 0>
                    <<<NX * NY, 1024>>>(src, sidx, d_out, d_total);
            CUDA_CHECK(cudaMemcpy(h_total, d_total, 4, cudaMemcpyDeviceToHost));
            tot = h_total[0];
            const u64 copy = tot < max_out ? tot : max_out;
            if (copy) CUDA_CHECK(cudaMemcpy(out_host, d_out, copy * 8,
                                            cudaMemcpyDeviceToHost));
        });
        CUDA_CHECK(cudaGetLastError());
        if (tot > max_out)
            fprintf(stderr, "warning: trimmed edge count %llu exceeds cap %llu\n",
                    (unsigned long long)tot, (unsigned long long)max_out);
        if (R) {
            R->tail_ms = stage_ms;
            R->round_totals.push_back(tot);
            R->final_nedges = tot < max_out ? tot : max_out;
            for (u64 i = 0; i < R->final_nedges; i++)
                R->digest += splitmix64(out_host[i]);
            printf("run FINAL nedges=%llu tail=%.2f ms digest=%016llx\n",
                   (unsigned long long)R->final_nedges, R->tail_ms,
                   (unsigned long long)R->digest);
            printf("run stages: seed %.1f | R0 %.1f | R1 %.1f | R2 %.1f | "
                   "R3 %.1f | late(r4-%d) %.1f | tail %.2f\n",
                   R->seed_ms, R->r0_ms, R->r1_ms, R->r2_ms, R->r3_ms, ntrims - 2,
                   R->late_ms, R->tail_ms);
            fflush(stdout);
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        return tot < max_out ? tot : max_out;
    }
};

// ---------------------------------------------------------------------------
// extern "C" production API, consumed by solver/c29_solver.cu behind
// C29_LAYOUT_P74=1 (declarations: solver/p74/p74.h). The trim runs on the
// calling thread's default stream and is fully synchronous on return.
// ---------------------------------------------------------------------------
extern "C" {

struct p74_ctx { P74HostCtx c; };

p74_ctx *p74_create(int device) {
    p74_ctx *p = new (std::nothrow) p74_ctx;
    if (!p) return nullptr;
    if (!p->c.init(device)) { delete p; return nullptr; }
    return p;
}

void p74_destroy(p74_ctx *p) {
    if (!p) return;
    p->c.destroy();
    delete p;
}

// One full trim for nonce||mining_hash (keys via the clean-room oracle).
// Survivors (packed u64 records, slot0 | slot1<<32, the production edge
// encoding) are written into edges_out by a SINGLE device-to-host copy of the
// fused-final compacted output; pass a pinned buffer, as the production flow
// does (it mirrors the baseline's h_edges_pinned handoff). Returns the
// survivor count (<= max_edges; counts above the cap are clamped with a
// warning, mirroring the production MAX_TRIMMED clamp), or -1 on bad
// arguments. CUDA errors abort the process (CUDA_CHECK), matching the
// production host's check() semantics.
int p74_trim(p74_ctx *p, uint64_t nonce, const uint8_t mining_hash[32], int ntrims,
             uint64_t *edges_out, uint32_t max_edges) {
    if (!p || !mining_hash || !edges_out || max_edges == 0) return -1;
    if (ntrims < 5 || ntrims > 64) ntrims = 50;   // G2 parity schedule default
    tari_siphash_keys keys;
    tari_c29_derive_keys(nonce, mining_hash, &keys);
    return (int)p->c.run(keys.k0, keys.k1, keys.k2, keys.k3, ntrims, 0, nullptr,
                         edges_out, max_edges);
}

}   // extern "C"

// ---------------------------------------------------------------------------
// standalone driver (trajectory/determinism tool), excluded when the TU
// is compiled into the production solver (-DP74_NO_MAIN, build.sh).
// ---------------------------------------------------------------------------
#ifndef P74_NO_MAIN
// standalone-driver arm override (--seed-smem 0|1); -1 = env.
static int g_p77_seed_smem_flag = -1;
// --p78 0|1 override (-1 = C29_P78 env, default OFF);
// --bench-stages N (interleaved A/B full-trim stage bench),
// --parity N (canonical full-trim parity dump, nonces nonce..nonce+N-1).
static int g_p78_flag = -1;
static int g_p78_bench_stages = 0;
static int g_p78_parity = 0;

int main(int argc, char **argv) {
    u64 nonce = 44;
    const char *hash_hex = "15daf9f8d67648872d2775a6a0c1957bc8418c1fae39d19078b1e46a84ea6d99";
    int ntrims = 50, det = 2, side_v = 0;
    int bench_seed = 0;             // --bench-seed <reps>
    const char *seed_dump = nullptr;   // --seed-dump <pfx>
    int seed_count = 18;            // dump nonce range size (>=18 parity bar)
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--nonce") && i + 1 < argc) nonce = strtoull(argv[++i], nullptr, 0);
        else if (!strcmp(argv[i], "--hash") && i + 1 < argc) hash_hex = argv[++i];
        else if (!strcmp(argv[i], "--ntrims") && i + 1 < argc) ntrims = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--det") && i + 1 < argc) det = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) side_v = !strcmp(argv[++i], "v");
        else if (!strcmp(argv[i], "--bench-seed") && i + 1 < argc) bench_seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed-dump") && i + 1 < argc) seed_dump = argv[++i];
        else if (!strcmp(argv[i], "--seed-count") && i + 1 < argc) seed_count = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed-smem") && i + 1 < argc) g_p77_seed_smem_flag = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--p78") && i + 1 < argc) g_p78_flag = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench-stages") && i + 1 < argc) g_p78_bench_stages = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--parity") && i + 1 < argc) g_p78_parity = atoi(argv[++i]);
    }
    if (ntrims < 5 || ntrims > 64) { fprintf(stderr, "--ntrims in [5,64]\n"); return 2; }
    if (det < 1) det = 1;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device=%s sm_%d%d SMs=%d\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount);
    printf("nonce=%llu ntrims=%d det=%d side=%s\n", (unsigned long long)nonce,
           ntrims, det, side_v ? "v" : "u");
    printf("sizes: sizeA=%llu sizeB=%llu qB=%llu alloc=%llu (%.2f GiB)\n",
           (unsigned long long)sizeA, (unsigned long long)sizeB,
           (unsigned long long)qB, (unsigned long long)bufferSize,
           bufferSize / 1073741824.0);
    fflush(stdout);

    u8 mining_hash[32];
    parse_hash(hash_hex, mining_hash);
    tari_siphash_keys keys;
    tari_c29_derive_keys(nonce, mining_hash, &keys);
    printf("keys=%016llx %016llx %016llx %016llx\n",
           (unsigned long long)keys.k0, (unsigned long long)keys.k1,
           (unsigned long long)keys.k2, (unsigned long long)keys.k3);
    fflush(stdout);

    P74HostCtx c;
    if (!c.init(0)) { fprintf(stderr, "device init failed\n"); return 1; }
    c.seed_smem_ovr = g_p77_seed_smem_flag;
    c.p78_ovr = g_p78_flag;

    // ---- interleaved A/B full-trim stage bench
    // (--bench-stages N): per rep, one instrumented full trim of the same
    // load window in each arm (A = default, B = C29_P78), cudaEvent
    // per-stage timing. Extends the --bench-seed convention to the
    // R0/round stages. Targeted stages = seed + R0 + round trio
    // (R1+R2+R3).
    if (g_p78_bench_stages > 0) {
        const int reps = g_p78_bench_stages;
        std::vector<double> ta(reps), tb(reps);   // targeted sums
        std::vector<std::vector<double>> sa(reps), sb(reps);
        for (int r = 0; r < reps; r++) {
            for (int arm = 0; arm < 2; arm++) {
                RunResult R;
                c.p78_ovr = arm;
                c.run(keys.k0, keys.k1, keys.k2, keys.k3, ntrims, side_v, &R,
                      c.h_stage, STAGE_CAP_EDGES);
                std::vector<double> st = { R.seed_ms, R.r0_ms, R.r1_ms,
                                           R.r2_ms, R.r3_ms };
                const double targ = R.seed_ms + R.r0_ms + R.r1_ms + R.r2_ms + R.r3_ms;
                (arm ? ta : tb)[r] = targ;
                (arm ? sa : sb)[r] = st;
                printf("[p78-bench] rep %d/%d arm=%s seed=%.2f R0=%.2f R1=%.2f "
                       "R2=%.2f R3=%.2f late=%.2f tail=%.2f targeted=%.2f\n",
                       r + 1, reps, arm ? "C29_P78" : "default",
                       R.seed_ms, R.r0_ms, R.r1_ms, R.r2_ms, R.r3_ms,
                       R.late_ms, R.tail_ms, targ);
                fflush(stdout);
            }
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::vector<double> ma, mb, ta2 = ta, tb2 = tb;
        for (int s = 0; s < 5; s++) {
            std::vector<double> a(reps), b(reps);
            for (int r = 0; r < reps; r++) { a[r] = sa[r][s]; b[r] = sb[r][s]; }
            ma.push_back(med(a)); mb.push_back(med(b));
        }
        printf("[p78-bench] MEDIAN stages: default seed=%.2f R0=%.2f R1=%.2f R2=%.2f R3=%.2f\n",
               ma[0], ma[1], ma[2], ma[3], ma[4]);
        printf("[p78-bench] MEDIAN stages: p78    seed=%.2f R0=%.2f R1=%.2f R2=%.2f R3=%.2f\n",
               mb[0], mb[1], mb[2], mb[3], mb[4]);
        printf("[p78-bench] MEDIAN targeted: default %.2f ms | C29_P78 %.2f ms | "
               "combined cut %.1f%%\n", med(ta2), med(tb2),
               100.0 * (med(ta2) - med(tb2)) / med(ta2));
        c.destroy();
        return 0;
    }

    // ---- canonical full-trim parity dump (--parity N):
    // for nonces nonce..nonce+N-1, two full trims per nonce (det x2),
    // printing one canonical line per nonce: per-round kept totals
    // (order-independent sums), final nedges, and the order-independent
    // survivor multiset digest. Byte-identical PARITY lines across arms
    // (and across re-runs) = identical trajectory + identical survivor
    // multisets, the canonical-multiset convention extended past the
    // seed to the touched round stages.
    if (g_p78_parity > 0) {
        for (u64 n = nonce; n < nonce + (u64)g_p78_parity; n++) {
            tari_siphash_keys nk;
            tari_c29_derive_keys(n, mining_hash, &nk);
            RunResult R[2];
            for (int i = 0; i < 2; i++)
                c.run(nk.k0, nk.k1, nk.k2, nk.k3, ntrims, side_v, &R[i],
                      c.h_stage, STAGE_CAP_EDGES);
            const bool det_ok = R[0].round_totals == R[1].round_totals &&
                                R[0].final_nedges == R[1].final_nedges &&
                                R[0].digest == R[1].digest;
            printf("PARITY arm=%s nonce=%llu ntrims=%d totals=",
                   c.p78_on() ? "C29_P78" : "default",
                   (unsigned long long)n, ntrims);
            for (size_t i = 0; i < R[0].round_totals.size(); i++)
                printf("%s%llu", i ? "," : "",
                       (unsigned long long)R[0].round_totals[i]);
            printf(" nedges=%llu digest=%016llx det=%s\n",
                   (unsigned long long)R[0].final_nedges,
                   (unsigned long long)R[0].digest,
                   det_ok ? "OK" : "MISMATCH");
            fflush(stdout);
        }
        c.destroy();
        return 0;
    }

    // ---- standalone seed-stage bench (--bench-seed N) ----
    // Interleaved A/B/A/B reps of the same load window: per rep, event-time
    // the default lean seed, the staged-smem seed, and the gen-only chain
    // (Amdahl split). Each rep is a fresh seed (memset idxA), one seed
    // invocation per graph. Excludes R0 by construction (seed kernels only).
    if (bench_seed > 0) {
        u64 *d_sink = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sink, N_BLOCKS * 8));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        auto tseed = [&](auto &&launch) -> float {
            CUDA_CHECK(cudaMemset(c.idxA, 0, NX * NY * 4));
            CUDA_CHECK(cudaEventRecord(e0));
            launch();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaGetLastError());
            float f = 0;
            CUDA_CHECK(cudaEventElapsedTime(&f, e0, e1));
            return f;
        };
        std::vector<float> bd(bench_seed), bs(bench_seed), bg(bench_seed);
        for (int r = 0; r < bench_seed; r++) {
            bd[r] = tseed([&] {
                p74_seed_kernel<<<(int)(N_BLOCKS / 512), 512>>>(
                    keys.k0, keys.k1, keys.k2, keys.k3, c.A, c.idxA, side_v);
            });
            bs[r] = tseed([&] {
                p74_seed_smem_kernel<<<(int)(N_BLOCKS / P77_TPB), P77_TPB>>>(
                    keys.k0, keys.k1, keys.k2, keys.k3, c.A, c.idxA, side_v);
            });
            bg[r] = tseed([&] {
                p74_seed_gen_kernel<<<(int)(N_BLOCKS / 512), 512>>>(
                    keys.k0, keys.k1, keys.k2, keys.k3, d_sink);
            });
            printf("[p77-bench] rep %d/%d: default %.2f ms | smem %.2f ms | gen-only %.2f ms\n",
                   r + 1, bench_seed, bd[r], bs[r], bg[r]);
            fflush(stdout);
        }
        auto med = [](std::vector<float> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const float md = med(bd), ms2 = med(bs), mg = med(bg);
        printf("[p77-bench] MEDIAN over %d reps: default(seed) %.2f ms | smem(seed) %.2f ms | gen %.2f ms\n",
               bench_seed, md, ms2, mg);
        printf("[p77-bench] stage cut (gen+re-bucket, excl R0): %.1f%% (%.2f -> %.2f ms)\n",
               100.0 * (md - ms2) / md, md, ms2);
        cudaFree(d_sink);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        c.destroy();
        return 0;
    }

    // ---- canonical seed-dump parity harness (--seed-dump
    // <pfx>): for nonces nonce..nonce+seed_count-1, run only the seed stage
    // (fresh memset per nonce), reduce each of the 4096 groups to an
    // order-independent multiset signature, and write one flat
    // <pfx>_<nonce>.bin. Byte-identical files across arms (and across det
    // re-runs) = identical emitted edge multisets per group.
    if (seed_dump) {
        u64 *d_dig = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dig, 3ull * NX * NY * 8));
        std::vector<u64> h_dig(3ull * NX * NY);
        for (u64 n = nonce; n < nonce + (u64)seed_count; n++) {
            tari_siphash_keys nk;
            tari_c29_derive_keys(n, mining_hash, &nk);
            CUDA_CHECK(cudaMemset(c.idxA, 0, NX * NY * 4));
            if (c.seed_smem_on())
                p74_seed_smem_kernel<<<(int)(N_BLOCKS / P77_TPB), P77_TPB>>>(
                    nk.k0, nk.k1, nk.k2, nk.k3, c.A, c.idxA, side_v);
            else
                p74_seed_kernel<<<(int)(N_BLOCKS / 512), 512>>>(
                    nk.k0, nk.k1, nk.k2, nk.k3, c.A, c.idxA, side_v);
            p74_seed_digest_kernel<<<NX * NY, 1024>>>(c.A, c.idxA, d_dig);
            CUDA_CHECK(cudaMemcpy(h_dig.data(), d_dig, h_dig.size() * 8,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaGetLastError());
            char path[4096];
            snprintf(path, sizeof path, "%s_%llu.bin", seed_dump,
                     (unsigned long long)n);
            FILE *f = fopen(path, "wb");
            if (!f) { fprintf(stderr, "seed-dump: open %s failed\n", path); return 1; }
            const u64 magic = 0x7037375345454431ull;   // 'p77' seed-dump v1
            fwrite(&magic, 8, 1, f);
            fwrite(&n, 8, 1, f);
            const u64 ng = NX * NY;
            fwrite(&ng, 8, 1, f);
            fwrite(h_dig.data(), 8, h_dig.size(), f);
            fclose(f);
            printf("[p77-dump] nonce %llu -> %s (arm=%s)\n",
                   (unsigned long long)n, path, c.seed_smem_on() ? "smem" : "default");
            fflush(stdout);
        }
        cudaFree(d_dig);
        c.destroy();
        return 0;
    }

    std::vector<RunResult> runs(det);
    for (int run_i = 0; run_i < det; run_i++) {
        printf("=== run %d/%d ===\n", run_i + 1, det);
        fflush(stdout);
        c.run(keys.k0, keys.k1, keys.k2, keys.k3, ntrims, side_v, &runs[run_i],
              c.h_stage, STAGE_CAP_EDGES);
    }

    // ---- determinism check ----
    bool det_ok = true;
    for (int run_i = 1; run_i < det; run_i++) {
        if (runs[run_i].round_totals != runs[0].round_totals ||
            runs[run_i].final_nedges != runs[0].final_nedges ||
            runs[run_i].digest != runs[0].digest)
            det_ok = false;
    }
    printf("determinism x%d: %s\n", det,
           det_ok ? "BYTE-IDENTICAL (totals + final nedges + survivor digest)"
                  : "MISMATCH");
    printf("=== %s ===\n", det_ok ? "SMOKE OK" : "SMOKE FAIL");
    c.destroy();
    return det_ok ? 0 : 1;
}
#endif   // P74_NO_MAIN
