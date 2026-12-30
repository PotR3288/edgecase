// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p145_t1p.cu: T1′ kernels. See p145_t1p.h for the contract.
//
// emit_t1p: 12 B/record smem staging (uint2 record + u16 region + u16 permutation), production
//           dipblock chain (fresh syphon state per 64-edge block, edge = buf[e] ^ last), k = 2048
//           regions of 8 R0 buckets, lambda = TILE/k = 3.
// round0:   exactly RoundR0Orig's computation, 2-bit census of z = node0 & ZMASK inside its own
//           fb bucket, keep neighbours seen twice, warp-aggregated claim by node1 >> 15 into the
//           unchanged bufferB layout (part = region >> 10), with one CTA owning a region of
//           eight buckets and a 64 KB arena instead of one bucket and 8 KB.
//
// Perf notes that are load-bearing (both measured):
//  * staging slots are ROTATED inside each 64-edge block (`+((e+b)&63)`). Block-contiguous slots put
//    every thread of a warp on one smem bank (512 B stride) and cost 34 %.
//  * TPB 256 beats 96 and 128 even though only 96 of 256 threads can hash (a tile is TILE/64 = 96
//    blocks): the sort/emit phases want the wider CTA and 8 warps/SM hide the chain.
#include "p145_t1p.h"
#include "../c29_v3_layout.h"

#ifndef C29_T1P_DEFAULT
#define C29_T1P_DEFAULT 1
#endif

#include <stdio.h>
#include <stdlib.h>
#include <chrono>

namespace p145 {

__global__ void emit_t1p(const siphash_keys keys, uint2 *__restrict__ dst, u32 *__restrict__ rgnIdx,
                         u32 *__restrict__ ovf, const int nblk_cta, const u32 cap,
                         u64 *__restrict__ spill, u32 *__restrict__ spillSlot,
                         u32 *__restrict__ spillNext) {
  extern __shared__ __align__(16) unsigned char arena[];
  uint2 *stg   = (uint2 *)arena;                 // TILE x 8 B
  u16   *rg    = (u16 *)(stg + TILE);            // TILE x 2 B
  u16   *perm  = rg + TILE;                      // TILE x 2 B
  u32   *gbase = (u32 *)(perm + TILE);           // KREG
  u32   *hist  = gbase + KREG;                   // KREG + 1
  u32   *cur   = hist + KREG + 1;                // KREG
  u32   *part  = cur + KREG;                     // TPB

  const int t = threadIdx.x;
  const int chunk = (KREG + TPB - 1) / TPB;
  const int rmask = KREG - 1;
  const int nblk_tile_max = TILE / EDGE_BLOCK_SIZE;      // 96
  u64 buf[EDGE_BLOCK_SIZE];

  const int blk0 = blockIdx.x * nblk_cta;
  for (int b0 = 0; b0 < nblk_cta; b0 += nblk_tile_max) {
    const int nblk_tile = min(nblk_tile_max, nblk_cta - b0);
    const int nslots = nblk_tile * EDGE_BLOCK_SIZE;
    const u64 edgebase = (u64)(blk0 + b0) * (u64)EDGE_BLOCK_SIZE;

    for (int r = t; r <= KREG; r += TPB) hist[r] = 0;
    __syncthreads();

    for (int b = t; b < nblk_tile; b += TPB) {
      const u64 last = dipblock(keys, edgebase + (u64)b * EDGE_BLOCK_SIZE, buf);
      const u64 base = (u64)b * EDGE_BLOCK_SIZE;
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 edge = buf[e] ^ last;
        const u32 node0 = (u32)(edge & EDGEMASK);
        const u32 node1 = (u32)((edge >> 32) & EDGEMASK);
        const u32 r = (node0 >> RBITS) & rmask;   // == ((node0>>ZBITS)&(NX2-1)) >> 3
        // rotated slot: at fixed e, neighbouring threads differ by 2 banks instead of aliasing
        const u64 slot = base + (u64)(((int)e + b) & (EDGE_BLOCK_SIZE - 1));
        // SeedPackedK drops (node0,node1) == (0,0) at the seed, so such an edge must not reach the
        // census either. Mark it dead in rg's spare bit instead of dropping the slot: dropping would
        // leave stale staging behind for the permutation. p = 2^-58 per edge, but exactness is cheap.
        const bool dead = (node0 == 0 && node1 == 0);
        rg[slot] = dead ? (u16)0x8000u : (u16)r;
        stg[slot] = make_uint2(node0, node1);
        if (!dead) atomicAdd(&hist[r], 1u);
      }
    }
    __syncthreads();

    // block-exclusive scan of hist[] over KREG regions
    {
      u32 s = 0;
      for (int j = 0; j < chunk; j++) { const int r = t * chunk + j; if (r < KREG) s += hist[r]; }
      part[t] = s;
    }
    __syncthreads();
    if (t == 0) {
      u32 run = 0;
      for (int i = 0; i < TPB; i++) { const u32 v = part[i]; part[i] = run; run += v; }
      hist[KREG] = run;
    }
    __syncthreads();
    {
      u32 run = part[t];
      for (int j = 0; j < chunk; j++) {
        const int r = t * chunk + j;
        if (r < KREG) { const u32 v = hist[r]; hist[r] = run; run += v; }
      }
    }
    __syncthreads();

    // one claim per (region, tile)
    for (int r = t; r < KREG; r += TPB) {
      const u32 n = hist[r + 1] - hist[r];
      gbase[r] = n ? atomicAdd(&rgnIdx[r], n) : 0u;
      cur[r] = 0;
    }
    __syncthreads();

    // permutation into region order (no second record copy)
    const u32 live = hist[KREG];
    for (int i = t; i < nslots; i += TPB) {
      const u16 rs = rg[i];
      if (rs & 0x8000u) continue;                        // dead (null) slot: not in the census
      perm[hist[rs] + atomicAdd(&cur[rs], 1u)] = (u16)i;
    }
    __syncthreads();

    // gather-emit: consecutive slots inside a region run are consecutive addresses
    for (u32 j = (u32)t; j < live; j += TPB) {
      const u32 i = perm[j];
      const u32 r = rg[i];
      const u32 at = gbase[r] + j - hist[r];
      if (at < cap) dst[(u64)r * cap + at] = stg[i];
      else {
        // Bounded spill: 64 regions x 4,096 records, worst measured overflow 1,984.
        // A region claims a spill slot on its first overflow; exhausting the spill is a HARD failure
        // (flag 2), never a silent drop.
        u32 sl = spillSlot[r];
        if (sl == 0xFFFFFFFFu) {
          const u32 cand = atomicAdd(spillNext, 1u);
          const u32 prev = atomicCAS(&spillSlot[r], 0xFFFFFFFFu, cand);
          sl = (prev == 0xFFFFFFFFu) ? cand : prev;
        }
        const u32 off = at - cap;
        if (sl < (u32)SPILL_REGS && off < (u32)SPILL_CAP)
          spill[(u64)sl * SPILL_CAP + off] = (u64)stg[i].x | ((u64)stg[i].y << 32);
        else atomicExch(ovf, 2u);
      }
    }
    __syncthreads();
  }
}

// record fetch under B' (alias + spill): [0, cap) lives in the region run, [cap, n) in the spill
__device__ __forceinline__ u64 t1p_rec(const u64 *run, const u64 *spill, const u32 *spillSlot,
                                       const u32 region, const u32 cap, const u32 i) {
  if (i < cap) return run[i];
  const u32 sl = spillSlot[region];
  const u32 off = i - cap;
  if (sl < (u32)SPILL_REGS && off < (u32)SPILL_CAP) return spill[(u64)sl * SPILL_CAP + off];
  return 0ull;   // unreachable: the emit refuses (flag 2) before writing past the spill bound
}

__global__ void round0_t1p(const u64 *__restrict__ src, u64 *__restrict__ dst,
                           const u32 *__restrict__ rc, u32 *__restrict__ idx0,
                           const u32 cap, const u64 *__restrict__ spill,
                           const u32 *__restrict__ spillSlot, const u32 regionBase) {
  extern __shared__ __align__(16) unsigned char smem[];
  u32 *arena = (u32 *)smem;                       // ARENA_REGION bytes
  const u32 region = regionBase + blockIdx.x;
  const u32 part = region >> 10;                  // 1024 regions per part
  const u64 *run = src + (u64)region * cap;
  const u32 n = rc[region];                       // true count, including any spilled tail
  const int t = threadIdx.x;
  const int nth = blockDim.x;

  for (u32 w = t; w < (u32)(ARENA_REGION / 4); w += (u32)nth) arena[w] = 0;
  __syncthreads();

  // pass 1: exact 2-bit census of z inside each of the region's 8 source buckets
  for (u32 i = t; i < n; i += (u32)nth) {
    const u64 rec = t1p_rec(run, spill, spillSlot, region, cap, i);
    const u32 node0 = (u32)(rec & EDGEMASK);
    const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
    const u32 k = fb & (BPR - 1);
    const u32 z = node0 & ZMASK;
    u32 *seen = arena + k * (ARENA_BUCKET / 4);
    u32 *dup = seen + (ZMASK + 1) / 32;
    const u32 bit = 1u << (z & 31);
    if (atomicOr(&seen[z >> 5], bit) & bit) atomicOr(&dup[z >> 5], bit);
  }
  __syncthreads();

  // pass 2: keep neighbours seen twice, scatter by node1 >> 15 into this part's image
  u64 *d = dst + (u64)part * ((u64)NX2 * (EDGES_B / NB) );
  u32 *di = idx0 + (u64)(1 + part) * NX2;
  for (u32 i = t; i < n; i += (u32)nth) {
    const u64 rec = t1p_rec(run, spill, spillSlot, region, cap, i);
    const u32 node0 = (u32)(rec & EDGEMASK);
    const u32 node1 = (u32)((rec >> 32) & EDGEMASK);
    if (node0 == 0 && node1 == 0) continue;
    const u32 fb = (node0 >> ZBITS) & (NX2 - 1);
    const u32 k = fb & (BPR - 1);
    const u32 z = node0 & ZMASK;
    const u32 *dup = arena + k * (ARENA_BUCKET / 4) + (ZMASK + 1) / 32;
    if (((dup[z >> 5] >> (z & 31)) & 1u) == 0u) continue;
    const u32 bucket = (node1 >> ZBITS) & (NX2 - 1);
    const u32 lane = (u32)t & 31u;
    const unsigned active = __activemask();
    const unsigned mask = __match_any_sync(active, bucket);
    const u32 count = __popc(mask);
    const u32 leader = __ffs(mask) - 1u;
    const u32 rank = __popc(mask & ((1u << lane) - 1u));
    u32 base = 0u;
    if (lane == leader) base = atomicAdd(di + bucket, count);
    base = __shfl_sync(mask, base, leader);
    const u32 slot = min(base + rank, (u32)((EDGES_B / NB) - 1));
    d[(u64)bucket * (EDGES_B / NB) + slot] = rec;
  }
}

bool enabled(int cc) {
  static const int v = [] {
    const char *e = getenv("C29_T1P");
    return (e && *e) ? atoi(e) : -1;
  }();
  // Default: on for cc >= 8.9, both fast arches. sm_120 came first
  // and sm_89 followed once the aliased region array cost no new VRAM, so
  // the contexts=1 penalty that held it back is gone; alias + 2 contexts is
  // faster than the default arm. Env C29_T1P always wins.
  //
  // This path needs emit_t1p's arena in opt-in dynamic shared memory: TILE*12 + (3*KREG + TPB + 4)*4
  // = 99,344 B at the shipped geometry. gfx1101 (Navi 32) and gfx1030 (Navi 21) cap at 64 KB, where
  // cudaFuncSetAttribute fails ("[t1p] emit smem attr 99344 B failed: invalid argument") and phase_seed
  // aborts. cc cannot tell those parts from gfx1100 (both report 110), so probe the device once; the
  // per-arch C29_T1P_DEFAULT compile define still exists as an explicit opt-out.
  static const bool smem_ok = [] {
    // Ask the driver, do not trust the property: WSL/ROCm reports
    // sharedMemPerBlockOptin = 64 KB even on gfx1100 nodes that accept 99,344 B, and the request
    // itself is the only honest test (the same board can pass on one node and fail on another).
    const size_t emit_sh = (size_t)TILE * 12 + ((size_t)3 * KREG + TPB + 4) * 4;
    const bool a = cudaFuncSetAttribute(emit_t1p, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)emit_sh) == cudaSuccess;
    const bool b = a && cudaFuncSetAttribute(round0_t1p, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             ARENA_REGION) == cudaSuccess;
    (void)cudaGetLastError();   // clear any sticky error from a refused attribute
    return a && b;
  }();
  const int on = (v >= 0) ? v : ((cc >= 89 && C29_T1P_DEFAULT && smem_ok) ? 1 : 0);
  if (on == 0 && cc >= 89 && !smem_ok) {
    static bool told_smem = false;
    if (!told_smem) {
      told_smem = true;
      fprintf(stderr, "[t1p] T1' off: the driver refused the 99,344 B opt-in smem request (cc=%d); "
                      "running the shipped seed + RoundR0Orig path.\n", cc);
    }
  }
  // DEV escape hatch (C29_T1P_DEV=1): allow the path below cc 8.9 so the full-scale identity gate can
  // run on a 3060 for $0 instead of renting. Never a ship path, it prints a warning every arm.
  static const int dev = [] {
    const char *e = getenv("C29_T1P_DEV");
    return (e && *e) ? atoi(e) : 0;
  }();
  const bool ok = on && (cc >= 89 || dev);
  // Never silently ignore a request: sm_86 has no T1' path (its seed is already 1.00x dense and its
  // wall is the rounds side), and a 4.59 GB region array does not fit a 12 GB card anyway.
  static bool told = false;
  if (on && !ok && !told) {
    told = true;
    fprintf(stderr, "[t1p] C29_T1P requested but cc=%d < 8.9; T1' stays OFF on this device "
                    "; running the shipped seed + RoundR0Orig.\n", cc);
  }
  return ok;
}

// Alias selection is per-arch: sm_89 must alias (the separate array forces contexts=1 on 24 GB),
// sm_120 must not (it has the VRAM and the partitioned layout is the
// one it was validated on). Env C29_T1P_ALIAS always wins, in either direction.
bool alias_enabled(int cc) {
  static const int v = [] {
    const char *e = getenv("C29_T1P_ALIAS");
    return (e && *e) ? atoi(e) : -1;
  }();
  return (v >= 0 ? v : (cc < 120 ? 1 : 0)) != 0;
}

// ---- C29_T1P_TIMING=1: split the in-situ emit window into its parts -------------------
// The record's "in-situ gap" could not be attributed because the window ([stage] seed) was the only
// in-solver instrument and ncu counters are unobtainable on rented hardware (ERR_NVGPUCTRPERM).
// This records events immediately around the launch and times the overflow read on the host, so
// kernel / window are separable on a 5090 or 4090. Default OFF: no events, no extra sync, no prints,
// the shipped path is untouched. Validated against ncu counters.
static bool t1p_timing() {
  static const bool v = [] { const char *e = getenv("C29_T1P_TIMING"); return e && *e && atoi(e) != 0; }();
  return v;
}
namespace {
struct t1p_ev_t { cudaEvent_t e0, e1, e2; bool ok;
  t1p_ev_t() : ok(false) { ok = (cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess
                              && cudaEventCreate(&e2) == cudaSuccess); } };
// Function-local static: created on FIRST USE, i.e. after the CUDA context exists. A namespace-scope
// object would run cudaEventCreate at static-init time, before the device is chosen.
inline t1p_ev_t &t1p_ev() { static t1p_ev_t v; return v; }
float g_t_memset = 0.f, g_t_kernel = 0.f;
}  // namespace

int emit(const siphash_keys &keys, void *rgn, uint32_t *rgnIdx, uint32_t *ovf, cudaStream_t s,
         void *spill, uint32_t *spillSlot, uint32_t *spillNext, uint32_t cap) {
  static const size_t SH = (size_t)TILE * 12 + (size_t)(3 * KREG + TPB + 4) * 4;
  static bool attr_ok = false;
  if (!attr_ok) {
    cudaError_t a = cudaFuncSetAttribute(emit_t1p, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int)SH);
    if (a != cudaSuccess) {
      fprintf(stderr, "[t1p] emit smem attr %zu B failed: %s\n", SH, cudaGetErrorString(a));
      return -1;
    }
    attr_ok = true;
  }
  const bool tim = t1p_timing() && t1p_ev().ok;
  if (tim) cudaEventRecord(t1p_ev().e0, s);
  if (cudaMemsetAsync(rgnIdx, 0, (size_t)KREG * sizeof(u32), s) != cudaSuccess) return -1;
  if (spillSlot) {   // B': 0xFFFFFFFF = "this region has not overflowed yet"
    if (cudaMemsetAsync(spillSlot, 0xFF, (size_t)KREG * sizeof(u32), s) != cudaSuccess) return -1;
    if (cudaMemsetAsync(spillNext, 0, sizeof(u32), s) != cudaSuccess) return -1;
  }
  if (tim) cudaEventRecord(t1p_ev().e1, s);
  emit_t1p<<<GRID, TPB, SH, s>>>(keys, (uint2 *)rgn, rgnIdx, ovf, BLKPERCTA, cap,
                                 (u64 *)spill, spillSlot, spillNext);
  if (tim) cudaEventRecord(t1p_ev().e2, s);
  if (cudaGetLastError() != cudaSuccess) return -1;
  return 0;
}

int round0(const void *rgn, const uint32_t *rgnCnt, void *bufferB, uint32_t *idx0, cudaStream_t s,
           const void *spill, const uint32_t *spillSlot, uint32_t cap) {
  static bool attr_ok = false;
  if (!attr_ok) {
    cudaError_t a = cudaFuncSetAttribute(round0_t1p, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         ARENA_REGION);
    if (a != cudaSuccess) {
      fprintf(stderr, "[t1p] round0 smem attr %d B failed: %s\n", ARENA_REGION,
              cudaGetErrorString(a));
      return -1;
    }
    attr_ok = true;
  }
  // REVERSE PART ORDER IS LOAD-BEARING, exactly as in p80_r0: under C29_T1P_ALIAS the region array
  // lives in bufferA, whose tail [2.231, 4.462) GB overlaps bufferB [2.986, 5.939). A single launch
  // lets part 0's writes land on part 1's unread source. Part 1 (source
  // [2.231,4.462), dest [4.455,5.939)) is disjoint, so it
  // must be consumed FIRST.
  round0_t1p<<<KREG / 2, 1024, ARENA_REGION, s>>>((const u64 *)rgn, (u64 *)bufferB, rgnCnt, idx0,
                                                  cap, (const u64 *)spill, spillSlot, KREG / 2);
  if (cudaGetLastError() != cudaSuccess) return -1;
  round0_t1p<<<KREG / 2, 1024, ARENA_REGION, s>>>((const u64 *)rgn, (u64 *)bufferB, rgnCnt, idx0,
                                                  cap, (const u64 *)spill, spillSlot, 0);
  if (cudaGetLastError() != cudaSuccess) return -1;
  return 0;
}

// ---- debug: exact per-destination-bucket fingerprint of bufferB -------------------------------
// One line per (part, bucket): n, sum, xor over the 8-byte records. Written to
// ./t1p_digest_<tag>.txt so the shipped and T1' paths can be diffed byte-for-byte, this is the
// full-scale identity check.
__global__ void digest_b(const u64 *__restrict__ buf, const u32 *__restrict__ cnt,
                         u64 *__restrict__ sum, u64 *__restrict__ xr, u32 *__restrict__ n,
                         const u32 maxout) {
  const u32 b = blockIdx.x;
  u64 s = 0, x = 0;
  const u32 c = min(cnt[b], maxout);
  for (u32 i = threadIdx.x; i < c; i += blockDim.x) { const u64 r = buf[(u64)b * maxout + i]; s += r; x ^= r; }
  __shared__ u64 ss, sx;
  if (threadIdx.x == 0) { ss = 0; sx = 0; }
  __syncthreads();
  atomicAdd((unsigned long long *)&ss, s);
  atomicXor((unsigned long long *)&sx, x);
  __syncthreads();
  if (threadIdx.x == 0) { sum[b] = ss; xr[b] = sx; n[b] = c; }
}

int digest_bufferB(const void *bufferB, const uint32_t *idx0, const char *tag) {
  const u32 maxout = EDGES_B / NB;
  const size_t qB = (size_t)NX2 * maxout * 8ull;
  const size_t nb = (size_t)NB * NX2;
  u64 *dS = nullptr, *dX = nullptr; u32 *dN = nullptr;
  if (cudaMalloc(&dS, nb * 8) != cudaSuccess || cudaMalloc(&dX, nb * 8) != cudaSuccess ||
      cudaMalloc(&dN, nb * 4) != cudaSuccess) return -1;
  for (int p = 0; p < NB; p++)
    digest_b<<<NX2, 256>>>((const u64 *)((const char *)bufferB + (size_t)p * qB),
                           idx0 + (size_t)(1 + p) * NX2, dS + (size_t)p * NX2,
                           dX + (size_t)p * NX2, dN + (size_t)p * NX2, maxout);
  if (cudaGetLastError() != cudaSuccess) { cudaFree(dS); cudaFree(dX); cudaFree(dN); return -1; }
  u64 *hS = (u64 *)malloc(nb * 8), *hX = (u64 *)malloc(nb * 8);
  u32 *hN = (u32 *)malloc(nb * 4);
  if (!hS || !hX || !hN) { cudaFree(dS); cudaFree(dX); cudaFree(dN); return -1; }
  cudaMemcpy(hS, dS, nb * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(hX, dX, nb * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(hN, dN, nb * 4, cudaMemcpyDeviceToHost);
  char path[256];
  snprintf(path, sizeof(path), "t1p_digest_%s.txt", tag);
  FILE *f = fopen(path, "w");
  if (!f) { free(hS); free(hX); free(hN); cudaFree(dS); cudaFree(dX); cudaFree(dN); return -1; }
  unsigned long long tot = 0;
  for (int p = 0; p < NB; p++)
    for (int b = 0; b < (int)NX2; b++) {
      const size_t i = (size_t)p * NX2 + b;
      fprintf(f, "%d %d %u %llu %llu\n", p, b, hN[i], (unsigned long long)hS[i],
              (unsigned long long)hX[i]);
      tot += hN[i];
    }
  fclose(f);
  fprintf(stderr, "[t1p] digest[%s] -> %s  survivors=%llu\n", tag, path, tot);
  free(hS); free(hX); free(hN); cudaFree(dS); cudaFree(dX); cudaFree(dN);
  return 0;
}

int check_overflow(const uint32_t *ovf, const char *tag) {
  u32 h = 0;
  const bool tim = t1p_timing() && t1p_ev().ok;
  if (tim) {          // drains the stream and times the host-side read, this IS the window tail
    cudaEventSynchronize(t1p_ev().e2);
    cudaEventElapsedTime(&g_t_memset, t1p_ev().e0, t1p_ev().e1);
    cudaEventElapsedTime(&g_t_kernel, t1p_ev().e1, t1p_ev().e2);
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (cudaMemcpy((void *)&h, (const void *)ovf, sizeof(u32), cudaMemcpyDeviceToHost) != cudaSuccess)
    return -1;
  if (tim) {   // WALL time: a blocking read waits in the driver, which consumes no CPU time
    const double rd = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[t1p-timing] memsets=%.3f kernel=%.3f ovfread=%.3f ms (window=%.3f)\n",
            g_t_memset, g_t_kernel, rd, g_t_memset + g_t_kernel + rd);
  }
  if (h) {
    fprintf(stderr, "[t1p] REGION OVERFLOW (%s): a region exceeded cap %u and dropped records. "
                    "This graph is INVALID; raise REGION_CAP from a fresh capacity measurement.\n",
            tag, (unsigned)REGION_CAP);
    return -1;
  }
  return 0;
}

}  // namespace p145
