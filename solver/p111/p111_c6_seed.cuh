// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// 6-byte sector-interleaved seed writer (C29_SEED_C6=1, default off, probe).
//
// Writes the seed in the documented SECTOR_LATE layout instead of 8-byte records:
//   record = 6 B: u (23 bits) | v (23 bits) << 23, 2 spare bits (kill flags, unused)
//   tile   = 32 records = 192 B = six aligned 32-byte sectors
//   sector k = 5 records' low32 (bytes 0..20) + their high16 (bytes 20..30) + a 2-byte tail
//   records 30 and 31 live in the six 2-byte tails (sectors 0-2 -> rec30, 3-5 -> rec31)
// Layout math is CPU-verified by a standalone script before this ever runs.

//
// Regions stay 64 (bit-for-bit the region function and the 6-bit prefix). What changes is the
// UNIT: a tile of 32 records is claimed and stored as one 192-byte run, so run length is
// guaranteed by the tile rather than hoped for from arrival order.
//
// Design: per-edge atomicAdd distribution against 64 shared counters is
// compute/serialisation bound, not bandwidth bound. This version uses the
// histogram + prefix + sort path and emits whole tiles from the sorted
// runs, so there is no per-edge atomic anywhere: 64 claims per sub-tile
// on GLOBAL tile cursors only.
//
// PROBE SEMANTICS (S1): bufferA holds the interleaved layout, so the rounds read garbage.
// Only `seed=` from [stage] is a valid reading.
#define C6_REGS_P111   64
#define C6_TILE_REC    32
#define C6_TILE_BYTES  192
#define C6_STAGE       8192        // staged edges per round (64 KB)
#define C6_SUBTILE     2048        // sorted copy per sub-tile (16 KB)
#define C6_TPB         512
#define C6_BLOCKS_PER_CTA 256      // 16,384 edges per CTA, 2 rounds of 128 blocks

__device__ __forceinline__ void c6_pack_rec(unsigned char *tile, const int slot,
                                            const u32 u, const u32 v) {
  const unsigned long long r = (unsigned long long)(u & 0x7FFFFFu)
                             | ((unsigned long long)(v & 0x7FFFFFu) << 23);
  if (slot < 30) {
    const int k = slot / 5, j = slot % 5;
    *(u32 *)(tile + k * 32 + 4 * j) = (u32)r;
    *(u16 *)(tile + k * 32 + 20 + 2 * j) = (u16)(r >> 32);
  } else {
    for (int jj = 0; jj < 3; jj++) {
      const int k = (slot - 30) * 3 + jj;
      *(u16 *)(tile + k * 32 + 30) = (u16)(r >> (16 * jj));
    }
  }
}

// Build one 192-byte tile from up to 32 consecutive sorted records and store it: one warp per
// tile, one lane per record, no barriers. (Calling this from every thread with internal
// __syncthreads serialised 256 tiles per sub-tile.)
__device__ __forceinline__ void c6_pack_rec_g(unsigned char *dst, const u32 slot,
                                              const u32 u, const u32 v) {
  const unsigned long long r = (unsigned long long)(u & 0x7FFFFFu)
                             | ((unsigned long long)(v & 0x7FFFFFu) << 23);
  if (slot < 30) {
    const int k = (int)slot / 5, j = (int)slot % 5;
    *(u32 *)(dst + k * 32 + 4 * j) = (u32)r;
    *(u16 *)(dst + k * 32 + 20 + 2 * j) = (u16)(r >> 32);
  } else {
    for (int jj = 0; jj < 3; jj++) {
      const int k = ((int)slot - 30) * 3 + jj;
      *(u16 *)(dst + k * 32 + 30) = (u16)(r >> (16 * jj));
    }
  }
}

__global__ void SeedC6DenseK(const siphash_keys sipkeys, unsigned char *dst, u32 *tileCursor,
                             const u32 tileCap) {
  extern __shared__ uint2 sh[];
  uint2 *stg = sh;                          // C6_STAGE
  uint2 *srt = sh + C6_STAGE;               // C6_SUBTILE
  __shared__ u32 hist[C6_REGS_P111 + 1];
  __shared__ u32 gbase[C6_REGS_P111];       // first tile index claimed for this sub-tile
  __shared__ unsigned char reg[C6_SUBTILE];
  __shared__ unsigned char srtReg[C6_SUBTILE];
  __shared__ unsigned char wtile[C6_TPB / 32][C6_TILE_BYTES];   // per-warp tile assembly

  const int t = threadIdx.x;
  u64 buf[EDGE_BLOCK_SIZE];
  constexpr int gen_threads = C6_STAGE / EDGE_BLOCK_SIZE;   // 128 blocks per round

  for (int rnd = 0; rnd < C6_BLOCKS_PER_CTA / gen_threads; rnd++) {
    if (t < gen_threads) {
      const u64 blk = (u64)blockIdx.x * C6_BLOCKS_PER_CTA + (u64)rnd * gen_threads + (u64)t;
      const u64 last = dipblock(sipkeys, blk * EDGE_BLOCK_SIZE, buf);
      uint2 *mine = stg + (size_t)t * EDGE_BLOCK_SIZE;
      for (int e = 0; e < EDGE_BLOCK_SIZE; e++) {
        const u64 edge = buf[e] ^ last;
        mine[e] = make_uint2((u32)(edge & EDGEMASK), (u32)((edge >> 32) & EDGEMASK));
      }
    }
    __syncthreads();

    for (int sub = 0; sub < C6_STAGE / C6_SUBTILE; sub++) {
      const uint2 *tile_src = stg + (size_t)sub * C6_SUBTILE;
      if (t <= C6_REGS_P111) hist[t] = 0;
      __syncthreads();
      for (int i = t; i < C6_SUBTILE; i += C6_TPB) {
        const uint2 e = tile_src[i];
        if ((e.x | e.y) == 0u) { reg[i] = 0xFFu; continue; }
        const u32 r = (e.x >> 23) & (C6_REGS_P111 - 1);
        reg[i] = (unsigned char)r;
        atomicAdd(&hist[r], 1u);
      }
      __syncthreads();
      if (t == 0) {
        u32 run = 0;
        for (int r = 0; r < C6_REGS_P111; r++) { const u32 v = hist[r]; hist[r] = run; run += v; }
        hist[C6_REGS_P111] = run;
      }
      __syncthreads();
      // one claim per region per sub-tile, in TILES (32 records), so a region's run in the
      // destination is tile-aligned and every store is a whole 192-byte tile
      for (int r = t; r < C6_REGS_P111; r += C6_TPB) {
        const u32 n = hist[r + 1] - hist[r];
        const u32 tneed = (n + C6_TILE_REC - 1) / C6_TILE_REC;
        gbase[r] = tneed ? atomicAdd(&tileCursor[r], tneed) : 0u;
        hist[r] = n ? hist[r] : hist[r];    // keep prefix in hist[] for the sort below
      }
      __syncthreads();
      // sort into region-contiguous order (arrival order within a region)
      __shared__ u32 cur[C6_REGS_P111];
      for (int r = t; r < C6_REGS_P111; r += C6_TPB) cur[r] = 0;
      __syncthreads();
      for (int i = t; i < C6_SUBTILE; i += C6_TPB) {
        const u32 r = reg[i];
        if (r == 0xFFu) continue;
        const u32 pos = hist[r] + atomicAdd(&cur[r], 1u);
        srt[pos] = tile_src[i];
        srtReg[pos] = (unsigned char)r;
      }
      __syncthreads();
      // emit whole tiles from each region's contiguous run: one warp per tile, one lane per
      // record, no block-wide barriers inside the loop
      __shared__ u32 tilePre[C6_REGS_P111 + 1];
      if (t == 0) {
        u32 acc = 0;
        for (int r = 0; r < C6_REGS_P111; r++) {
          const u32 n = hist[r + 1] - hist[r];
          tilePre[r] = acc;
          acc += (n + C6_TILE_REC - 1) / C6_TILE_REC;
        }
        tilePre[C6_REGS_P111] = acc;
      }
      __syncthreads();
      {
        const int lane = t & 31, nwarps = C6_TPB / 32;
        const int warp = t >> 5;
        const u32 total = tilePre[C6_REGS_P111];
        for (u32 tid = (u32)warp; tid < total; tid += (u32)nwarps) {
          int r = 0;
          while (r < C6_REGS_P111 - 1 && tilePre[r + 1] <= tid) r++;
          const u32 tt = tid - tilePre[r];
          const u32 n = hist[r + 1] - hist[r];
          const u32 done = tt * C6_TILE_REC;
          const u32 take = (n - done < C6_TILE_REC) ? (n - done) : C6_TILE_REC;
          const u32 slot = gbase[r] + tt;
          if (slot >= tileCap) continue;
          // assemble the whole tile in this warp's shared buffer, then flush it as 48
          // coalesced words - the point of the 6-byte layout is that the tile, not the
          // record, is the store unit. Writing records straight to global fragments the
          // sectors (2-5 partial stores per record).
          if ((u32)lane < take) {
            const uint2 e = srt[hist[r] + done + lane];
            c6_pack_rec(wtile[warp], lane, e.x, e.y);
          }
          __syncwarp();
          u32 *d = (u32 *)(dst + (size_t)((size_t)r * tileCap + slot) * C6_TILE_BYTES);
          const u32 *s = (const u32 *)wtile[warp];
          for (int i = lane; i < 48; i += 32) d[i] = s[i];
          __syncwarp();
        }
      }
      __syncthreads();
    }
  }
}

static inline int seed_c6_dense(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("C29_SEED_C6"); v = (e && atoi(e)) ? 1 : 0; }
  return v;
}
