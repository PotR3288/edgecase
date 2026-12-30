// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p80_r0.cu: coupler R0 front-end, clean-room reimplementation of the
// vendored `Round<1, EDGES_A, EDGES_B/NB, 0, 1>` launch.
//
// Derived from our own mechanism notes only (geometry, input contract,
// kernel + host schedule, output contract). Self-contained TU: no
// includes from solver/v3 or c29_v3.cu; constants hardcoded from the
// geometry notes.
//
// Semantics: R0 counts node0 occurrences (UORV=0) per source bucket and
// keeps every edge whose node0 occurs >= 2 times inside its source bucket,
// scattering survivors into bufferB buckets keyed by node1 >> ZBITS.

#include "p80_r0.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>   // getenv/atoi for the p106 R0 occupancy A/B

#include <cuda_runtime.h>

typedef uint32_t u32;
typedef uint64_t u64;

// --- Geometry constants (coupler build XBITS=YBITS=7) --------------------
namespace p80 {

constexpr u32 NX = 128;         // x buckets
constexpr u32 NY = 128;         // y buckets
constexpr u32 NX2 = 16384;      // NX*NY total buckets
constexpr u32 ZBITS = 15;       // low bits identifying node0 within bucket
constexpr u32 ZMASK = 0x7FFF;   // (1u<<ZBITS)-1
[[maybe_unused]] constexpr u32 NZ = 32768;  // 1u<<ZBITS z-values
constexpr u32 EDGES_A = 34048;  // NZ*133/128, per-bucket input capacity
constexpr u32 EDGES_B = 22528;  // NZ*88/128, per-bucket output capacity
constexpr u32 MAXOUT = 11264;   // EDGES_B/NB, per-bucket live output cap
constexpr u32 NB = 2;           // part count
constexpr u32 QE = 8192;        // NX2/NB, buckets per part

// Per-CTA smem counter arena: COUNTER_WORDS u32 words; the
// "seen-twice" bitmap is the same arena viewed at word offset DUP_OFFSET.
constexpr u32 COUNTER_WORDS = 2049;  // NZ/16 + 1
constexpr u32 DUP_OFFSET = 1025;     // NZ/32 + 1

static_assert(NX * NY == NX2, "NX * NY must equal NX2");
static_assert(EDGES_B / NB == MAXOUT, "EDGES_B / NB must equal MAXOUT");
static_assert(NX2 / NB == QE, "NX2 / NB must equal QE");

}  // namespace p80

// --- Kernel --------------------------------------------------------------
//
// One CTA per source bucket within part i: group = blockIdx.x handles source
// bucket i*8192 + group. dim = 1024 threads. src/dst/srcIdx/dstIdx are the
// per-part pointers computed by p80_r0_phase (srcIdx = idxE[0]+i*qE, etc).
__global__ void __launch_bounds__(1024)
RoundR0Orig(const u64 *__restrict__ src, u64 *__restrict__ dst,
            const u32 *__restrict__ srcIdx, u32 *__restrict__ dstIdx) {
  using namespace p80;

  __shared__ u32 ecounters[COUNTER_WORDS];  // seen-once | seen-twice bitmaps

  const u32 group = blockIdx.x;
  const u32 dim = blockDim.x;
  const u32 lid = threadIdx.x;

  // cooperative zero of the whole arena, then barrier.
  for (u32 w = lid; w < COUNTER_WORDS; w += dim) ecounters[w] = 0;
  __syncthreads();

  // count pass: n = live edge count, clamped to input capacity maxIn.
  const u32 n = min(srcIdx[group], EDGES_A);

  for (u32 e = lid; e < n; e += dim) {
    // ONE 8-byte load: node0 = low 32, node1 = high 32.
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;  // CHECK_NULL: skip null edge
    const u32 z = node0 & ZMASK;
    const u32 bit = 1u << (z & 31);
    const u32 old = atomicOr(ecounters + (z >> 5), bit) & bit;
    if (old != 0u)  // already seen once → mark seen-twice
      atomicOr(ecounters + DUP_OFFSET + (z >> 5), bit);
  }

  __syncthreads();

  // filter+scatter pass: re-read the same n records (same 8-byte loads,
  // same null skip).
  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    // keep iff z is marked in the seen-twice bitmap (plain smem read)
    if (((ecounters[DUP_OFFSET + (z >> 5)] >> (z & 31)) & 1u) == 0u) continue;
    // Destination bucket = node1 >> ZBITS (top 14 bits, [0,16384)).
    const u32 bucket = node1 >> ZBITS;
    // Warp-aggregated ticket. rank/leader use the lane index within
    // the warp (mask is a 32-bit warp mask).
    const u32 lane = lid & 31u;
    const unsigned active = __activemask();
    const unsigned mask = __match_any_sync(active, bucket);
    const u32 count = __popc(mask);
    const u32 leader = __ffs(mask) - 1u;
    const u32 rank = __popc(mask & ((1u << lane) - 1u));
    u32 base = 0;
    // Leader test is on the WARP lane index: one
    // atomicAdd per warp, `lid == leader` would arm only warp 0 and leave
    // warps 1..31 scattering from base 0.
    if (lane == leader) base = atomicAdd(dstIdx + bucket, count);
    base = __shfl_sync(mask, base, leader);
    // Drop semantics: over-cap edges collapse onto slot MAXOUT-1
    // (last-writer-wins), they do not vanish.
    const u32 slot = min(base + rank, MAXOUT - 1u);
    dst[(size_t)MAXOUT * bucket + slot] = rec;  // ONE 8-byte store,
    // {node0,node1} orientation UNCHANGED.
  }
}

// --- warp-aggregated census (C29_R0_WAGCENSUS=1, default OFF) -----------
//
// Same semantics as RoundR0Orig, same passes, same output. Pass 1 differs: lanes
// that hash to the same node0 within a warp are collapsed first (__match_any_sync
// on z), so the shared-arena atomicOr runs once per distinct z per warp instead of
// once per edge: pass 1 is bound by short_scoreboard and mio_throttle from the
// per-edge shared atomicOr.
//
// Correctness: cnt>1 means two lanes of this iteration share z -> the node is seen
// twice regardless of what the arena already holds; `old` covers sightings from
// earlier iterations. Identical 2-bit semantics to the original.
__global__ void __launch_bounds__(1024)
RoundR0WarpCensusK(const u64 *__restrict__ src, u64 *__restrict__ dst,
                   const u32 *__restrict__ srcIdx, u32 *__restrict__ dstIdx) {
  using namespace p80;

  __shared__ u32 ecounters[COUNTER_WORDS];
  const u32 group = blockIdx.x;
  const u32 dim = blockDim.x;
  const u32 lid = threadIdx.x;
  const u32 lane = lid & 31u;

  for (u32 w = lid; w < COUNTER_WORDS; w += dim) ecounters[w] = 0;
  __syncthreads();

  const u32 n = min(srcIdx[group], EDGES_A);

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    const unsigned active = __activemask();
    const unsigned mask = __match_any_sync(active, z);
    const u32 cnt = __popc(mask);
    const u32 leader = __ffs(mask) - 1u;
    if (lane == leader) {
      const u32 bit = 1u << (z & 31);
      const u32 old = atomicOr(ecounters + (z >> 5), bit) & bit;
      if (old != 0u || cnt > 1u) atomicOr(ecounters + DUP_OFFSET + (z >> 5), bit);
    }
  }
  __syncthreads();

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    if (((ecounters[DUP_OFFSET + (z >> 5)] >> (z & 31)) & 1u) == 0u) continue;
    const u32 bucket = node1 >> ZBITS;
    const unsigned active = __activemask();
    const unsigned mask = __match_any_sync(active, bucket);
    const u32 count = __popc(mask);
    const u32 leader = __ffs(mask) - 1u;
    const u32 rank = __popc(mask & ((1u << lane) - 1u));
    u32 base = 0;
    if (lane == leader) base = atomicAdd(dstIdx + bucket, count);
    base = __shfl_sync(mask, base, leader);
    const u32 slot = min(base + rank, MAXOUT - 1u);
    dst[(size_t)MAXOUT * bucket + slot] = rec;
  }
}

// --- no warp aggregation (C29_R0_NOAGG=1, default OFF) ------------------
//
// Same census pass, same filter, same output geometry as RoundR0Orig. The only
// difference is the pass-2 claim: RoundR0Orig aggregates peers with
// __match_any_sync, which is one instruction on NVIDIA and a 32-step
// ds_bpermute/v_cmp ladder on gfx11 (RDNA3 has no native match-any), so on that
// card the aggregation can cost more than the atomic traffic it saves. This arm
// claims one slot per edge, with the same atomicAdd and the same MAXOUT-1 clamp
// that p81_Round (the trim stage) has always used.
//
// Ordering: slots inside a bucket land in arrival order rather than live-prefix
// order, exactly like the p81 tail. Count cells and the per-bucket multiset are
// identical, so the parity gate applies to counts + multiset, not to order.
// Under the cap the two forms hold the same edges; at the cap both keep the
// first MAXOUT claims and drop the rest, so which edges survive a capped bucket
// differs by arrival order in both forms.
__global__ void __launch_bounds__(1024)
RoundR0NoAgg(const u64 *__restrict__ src, u64 *__restrict__ dst,
             const u32 *__restrict__ srcIdx, u32 *__restrict__ dstIdx) {
  using namespace p80;

  __shared__ u32 ecounters[COUNTER_WORDS];

  const u32 group = blockIdx.x;
  const u32 dim = blockDim.x;
  const u32 lid = threadIdx.x;

  for (u32 w = lid; w < COUNTER_WORDS; w += dim) ecounters[w] = 0;
  __syncthreads();

  const u32 n = min(srcIdx[group], EDGES_A);

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    const u32 bit = 1u << (z & 31);
    const u32 old = atomicOr(ecounters + (z >> 5), bit) & bit;
    if (old != 0u)
      atomicOr(ecounters + DUP_OFFSET + (z >> 5), bit);
  }
  __syncthreads();

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    if (((ecounters[DUP_OFFSET + (z >> 5)] >> (z & 31)) & 1u) == 0u) continue;
    const u32 bucket = node1 >> ZBITS;
    const u32 slot = min(atomicAdd(dstIdx + bucket, 1u), MAXOUT - 1u);
    dst[(size_t)MAXOUT * bucket + slot] = rec;
  }
}

// --- align probe (C29_R0_ALIGNPROBE=1, default OFF) --------------------
//
// Upper bound for "how much of r2ab is the scatter?". Identical census pass,
// identical per-edge atomicAdd into dstIdx (same atomic traffic, same reads, same
// store COUNT and size), but the edge store goes to a LINEAR warp-contiguous
// address inside the CTA's own window instead of dst[MAXOUT*bucket + slot].
//
// The graph is not valid downstream (bufferB gets the wrong edges), timing only.
// Precedent: SeedAlignProbeK (solver/c29_v3.cu) and the earlier gather probe.
__global__ void __launch_bounds__(1024)
RoundR0AlignProbeK(const u64 *__restrict__ src, u64 *__restrict__ dst,
                   const u32 *__restrict__ srcIdx, u32 *__restrict__ dstIdx) {
  using namespace p80;

  __shared__ u32 ecounters[COUNTER_WORDS];
  const u32 group = blockIdx.x;
  const u32 dim = blockDim.x;
  const u32 lid = threadIdx.x;

  for (u32 w = lid; w < COUNTER_WORDS; w += dim) ecounters[w] = 0;
  __syncthreads();

  const u32 n = min(srcIdx[group], EDGES_A);

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    const u32 bit = 1u << (z & 31);
    const u32 old = atomicOr(ecounters + (z >> 5), bit) & bit;
    if (old != 0u) atomicOr(ecounters + DUP_OFFSET + (z >> 5), bit);
  }
  __syncthreads();

  for (u32 e = lid; e < n; e += dim) {
    const u64 rec = src[(size_t)EDGES_A * group + e];
    const u32 node0 = (u32)(rec & 0xFFFFFFFFull);
    const u32 node1 = (u32)(rec >> 32);
    if (node0 == 0u && node1 == 0u) continue;
    const u32 z = node0 & ZMASK;
    if (((ecounters[DUP_OFFSET + (z >> 5)] >> (z & 31)) & 1u) == 0u) continue;
    const u32 bucket = node1 >> ZBITS;
    const u32 lane = lid & 31u;
    const unsigned active = __activemask();
    const unsigned mask = __match_any_sync(active, bucket);
    const u32 count = __popc(mask);
    const u32 leader = __ffs(mask) - 1u;
    const u32 rank = __popc(mask & ((1u << lane) - 1u));
    u32 base = 0;
    if (lane == leader) base = atomicAdd(dstIdx + bucket, count);  // same atomics
    base = __shfl_sync(mask, base, leader);
    (void)base;
    (void)rank;
    // LINEAR destination: lanes write consecutive u64 inside the CTA's window.
    const u32 slot_lin = e % MAXOUT;
    dst[(size_t)MAXOUT * group + slot_lin] = rec;
  }
}

// --- Host schedule ------------------------------------------------------
//
// NB=2 launches in REVERSE part order (part 1 first, then part 0) on the
// shared stream. REVERSE order is load-bearing: part 0's destination region
// overlaps bufferA's tail bytes, part 0 must not write before part 1's
// sources are consumed.
//
// Does not memset the count arrays (caller's job). Returns 0 on success,
// -1 on launch error or zero qA/qB.
extern "C" int p80_r0_phase(void *bufferA, void *bufferB, unsigned *idx0,
                            size_t sizeA, size_t sizeB, void *stream) {
  using namespace p80;

  const size_t qA = sizeA / NB;  // per-part bytes of bufferA region
  const size_t qB = sizeB / NB;  // per-part bytes of bufferB region
  if (qA == 0 || qB == 0) return -1;

  cudaStream_t s = (cudaStream_t)stream;
  // occupancy A/B. Default 1024 = production unchanged.
  // ncu: block 1024 caps this part at 32 of 48 warps because the SM holds
  // because the SM holds 1536 threads, and the driver's 16 KB shared-memory
  // configuration admits only one block. 512 threads x 3 blocks reaches the
  // thread ceiling; three blocks need 3*(8196+1024) B, so the carveout is raised
  // with it. L1 is useless here, so trading L1 for smem is free.
  static int r0_threads = -1;
  if (r0_threads < 0) {
    const char *e = getenv("C29_R0_THREADS");
    int v = e ? atoi(e) : 0;
    if (v < 128 || v > 1024 || (v & (v - 1)) != 0) v = 1024;
    r0_threads = v;
  }
  const u32 THREADS = (u32)r0_threads;
  if (THREADS != 1024) {
    if (cudaFuncSetAttribute((const void *)RoundR0Orig,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
      return -1;
  }

  static int r0_wag = -1;
  if (r0_wag < 0) {
    const char *e = getenv("C29_R0_WAGCENSUS");
    r0_wag = (e && atoi(e)) ? 1 : 0;
  }
  static int r0_probe = -1;
  if (r0_probe < 0) {
    const char *e = getenv("C29_R0_ALIGNPROBE");
    r0_probe = (e && atoi(e)) ? 1 : 0;
  }
  // per-edge claim instead of a __match_any_sync aggregate.
  //
  // Default is per toolchain, decided at compile time rather than at runtime: the
  // aggregation is a measured win on NVIDIA (one MATCH.ANY) and a measured loss on
  // gfx11 (a 32-step ds_bpermute ladder), and this TU is the only place that knows
  // which toolchain is compiling it. The CUDA build therefore keeps RoundR0Orig
  // byte-for-byte, and the HIP build (which targets gfx10xx/gfx11xx only) defaults
  // to the per-edge claim. Env C29_R0_NOAGG wins in both directions.
  static int r0_noagg = -1;
  if (r0_noagg < 0) {
    const char *e = getenv("C29_R0_NOAGG");
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    r0_noagg = (e && *e) ? (atoi(e) ? 1 : 0) : 1;
#else
    // Keep the expression byte-identical: the CUDA build must not change.
    r0_noagg = (e && atoi(e)) ? 1 : 0;
#endif
  }
  if (r0_probe) {
    static bool warned = false;
    if (!warned) {
      fprintf(stderr, "[p106probe] C29_R0_ALIGNPROBE=1; linear destination, "
                      "GARBAGE graph, timing only\n");
      warned = true;
    }
  }

  for (int step = NB - 1; step >= 0; --step) {  // reverse: part 1, then 0
    const u32 i = (u32)step;
    const u64 *src = (const u64 *)((const char *)bufferA + (size_t)i * qA);
    u64 *dst = (u64 *)((char *)bufferB + (size_t)i * qB);
    const u32 *srcIdx = idx0 + (size_t)i * QE;         // idxE[0] + i*qE
    u32 *dstIdx = idx0 + (size_t)(1 + i) * NX2;       // idxE[1+i]
    if (r0_probe)
      RoundR0AlignProbeK<<<QE, THREADS, 0, s>>>(src, dst, srcIdx, dstIdx);
    else if (r0_noagg) {
      static bool said = false;
      if (!said) {
        fprintf(stderr, "C29_R0_NOAGG=1; R0 pass-2 claims one slot per edge "
                        "(no __match_any_sync); counts and per-bucket multiset unchanged\n");
        said = true;
      }
      RoundR0NoAgg<<<QE, THREADS, 0, s>>>(src, dst, srcIdx, dstIdx);
    } else if (r0_wag)
      RoundR0WarpCensusK<<<QE, THREADS, 0, s>>>(src, dst, srcIdx, dstIdx);
    else
      RoundR0Orig<<<QE, THREADS, 0, s>>>(src, dst, srcIdx, dstIdx);
    if (cudaGetLastError() != cudaSuccess) return -1;
  }
  return 0;
}
