// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p107b: stage B: rebucket the dense 64-region array back into the 16,384-key bucket-major
// layout the rounds consume (C29_SEED_REBUCKET=1, requires C29_SEED_COARSE=1, PROBE).
//
// This is the half of p107 that was priced by model and never measured. The destination
// addressing is byte-for-byte SeedPackedK's (c29_v3.cu:150-171):
//     fb = (node0 >> ZBITS) & (NX2-1);  quarter = fb >> 12;  lb = fb & 0xFFF
//     qdst[lb * EDGES_A + min(atomicAdd(&qidx[lb],1), EDGES_A-1)] = edge
// so a successful run reproduces exactly what the rounds already read.
//
// PROBE semantics: the destination is a scratch buffer, not bufferA, because source and
// destination cannot both be 4.46 GB inside one buffer. The TIMING is unaffected by where the
// scratch lives; the graph downstream is garbage either way.
__global__ void SeedRebucketK(const uint2 *__restrict__ src, uint2 *dst, u32 *dstIdx,
                              const u32 regionCap, const u32 nregions,
                              const size_t qA, const int qE, const int maxOut) {
  const size_t total = (size_t)nregions * regionCap;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += stride) {
    const uint2 e = src[i];
    if ((e.x | e.y) == 0u) continue;                 // padding slot or the dropped (0,0) edge
    const u32 fb = (e.x >> ZBITS) & (NX2 - 1);
    const int quarter = fb >> 12;
    const int lb = fb & 0xFFF;
    uint2 *qdst = dst + (size_t)quarter * (qA / sizeof(uint2));
    u32 *qidx = dstIdx + quarter * qE;
    const u32 idx = atomicAdd(qidx + lb, 1u);
    qdst[(u64)lb * maxOut + min(idx, (u32)(maxOut - 1))] = e;
  }
}

static inline int seed_rebucket(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("C29_SEED_REBUCKET"); v = (e && atoi(e)) ? 1 : 0; }
  return v;
}
