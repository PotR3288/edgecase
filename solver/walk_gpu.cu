// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// walk_gpu.cu - GPU kernels for the WS-C walk's comp / deg / uf / seg phases.
// Own code, from our own mechanism notes and the host WS-C walk in
// c29_solver.cu only (vendored walk sources not read).
// WS-C walk in c29_solver.cu only (vendored walk sources not read).
//
// Phase design (all deterministic functions of the graph):
//  comp: key = (endpoint << 24 | occurrence-tag), thrust radix sort, a
//        distinct-endpoint flag scan assigns dense ids = sorted-endpoint
//        ranks (any bijection works; the walk is set-invariant).
//  deg : two atomicAdds per edge (self-loops count 2), like the host pass.
//  uf  : min-label propagation union-find (hook smaller label under larger
//        with atomicMin + min-aggregate pointer jumping) iterated to
//        fixpoint, then canonicalized to "label = min node id per set" so
//        the labels are schedule-independent. Same algorithm for connected
//        components (all edges) and chain segments (deg2-deg2 edges only).
//  seg : per-segment internal/boundary/oid CSR built with atomic counts and
//        offset-claimed fills; boundary entries within a segment are sorted
//        so the pair order is deterministic.
//
// VRAM: ~150 MB of device scratch at the production E~760K / N~1.5M (well
// inside the ~5 GB left beside the p74 trim engine's 6.7 GB on a 12 GB card).
#include "walk_gpu.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <chrono>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>

#define WG_WLOG(...) do { fprintf(stderr, "[wgpu] " __VA_ARGS__); } while (0)

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------
static constexpr int WG_TPB = 256;

__global__ void wg_build_keys(const uint64_t *edges, size_t n, uint64_t *keys) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t e = edges[i];
    // tag = 2*i + side; n <= MAX_TRIMMED (8M) so tag < 2^24 and key < 2^53.
    keys[2 * i]     = ((uint64_t)(uint32_t)(e & 0xFFFFFFFFu) << 24) | (uint64_t)(2 * i);
    keys[2 * i + 1] = ((uint64_t)(uint32_t)(e >> 32) << 24) | (uint64_t)(2 * i + 1);
}

__global__ void wg_flags(const uint64_t *keys, size_t m, uint32_t *flags) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= m) return;
    flags[j] = (j == 0 || (keys[j] >> 24) != (keys[j - 1] >> 24)) ? 1u : 0u;
}

__global__ void wg_scatter(const uint64_t *keys, const uint32_t *inc, size_t m,
                           uint32_t *ea, uint32_t *eb) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j >= m) return;
    uint32_t tag = (uint32_t)(keys[j] & 0xFFFFFFu);
    uint32_t id = inc[j] - 1;
    if (tag & 1u) eb[tag >> 1] = id;
    else           ea[tag >> 1] = id;
}

__global__ void wg_deg(const uint32_t *ea, const uint32_t *eb, size_t n, uint32_t *deg) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&deg[ea[i]], 1u);
    atomicAdd(&deg[eb[i]], 1u);
}

__global__ void wg_init_label(uint32_t *L, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    L[i] = i;
}

// Union-find by min-label propagation: hook the larger label's slot down to
// the smaller (atomicMin, monotone decrease, so the loop terminates), then
// aggregate-jump L[v] = min(L[v], L[L[v]]] three times per round.
__global__ void wg_hook(const uint32_t *ea, const uint32_t *eb, size_t m,
                        uint32_t *L, uint32_t *changed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= m) return;
    uint32_t a = ea[i], b = eb[i];
    uint32_t la = L[a], lb = L[b];
    if (la == lb) return;
    if (la > lb) { uint32_t old = atomicMin(&L[la], lb); if (old > lb) *changed = 1u; }
    else         { uint32_t old = atomicMin(&L[lb], la); if (old > la) *changed = 1u; }
}

__global__ void wg_jump(uint32_t *L, uint32_t N, uint32_t *changed) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t cur = L[i];
    uint32_t par = L[cur];
    if (par < cur) { L[i] = par; *changed = 1u; }
}

__global__ void wg_starcheck(const uint32_t *L, uint32_t N, uint32_t *changed) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t v = L[i];
    if (L[v] != v) *changed = 1u;
}

__global__ void wg_edgecheck(const uint32_t *ea, const uint32_t *eb, size_t m,
                             const uint32_t *L, uint32_t *changed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= m) return;
    if (L[L[ea[i]]] != L[L[eb[i]]]) *changed = 1u;
}

// Canonicalize: every set's label becomes its minimum node id (schedule-
// independent: min over the whole set).
__global__ void wg_canon_min(const uint32_t *L, uint32_t N, uint32_t *M) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    atomicMin(&M[L[i]], i);
}
__global__ void wg_canon_apply(uint32_t *L, const uint32_t *M, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    L[i] = M[L[i]];
}
// Segment variant: only deg-2 nodes participate; others get 0xFFFFFFFF.
__global__ void wg_canon_min_d2(const uint32_t *L, const uint32_t *deg, uint32_t N, uint32_t *M) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (deg[i] != 2) return;
    atomicMin(&M[L[i]], i);
}
__global__ void wg_seg_finalize(const uint32_t *M, const uint32_t *deg, uint32_t N, uint32_t *L) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    L[i] = (deg[i] == 2) ? M[L[i]] : 0xFFFFFFFFu;
}

__global__ void wg_comp_ncnt(const uint32_t *L, uint32_t N, uint32_t *cnt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    atomicAdd(&cnt[L[i]], 1u);
}
__global__ void wg_comp_ecnt(const uint32_t *ea, const uint32_t *L, size_t n, uint32_t *cnt) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&cnt[L[ea[i]]], 1u);
}

__global__ void wg_comp_of_kernel(const uint32_t *labels, uint32_t K, const uint32_t *L,
                                  uint32_t *out, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t x = L[i], lo = 0, hi = K;
    while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (labels[mid] < x) lo = mid + 1; else hi = mid; }
    out[i] = lo;
}
__global__ void wg_seg_of_kernel(const uint32_t *labels, uint32_t S, const uint32_t *L2,
                                  const uint32_t *deg, uint32_t *out, uint32_t N) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (deg[i] != 2) { out[i] = 0xFFFFFFFFu; return; }
    uint32_t x = L2[i], lo = 0, hi = S;
    while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (labels[mid] < x) lo = mid + 1; else hi = mid; }
    out[i] = lo;
}

__global__ void wg_sub2(const uint32_t *ea, const uint32_t *eb, const uint32_t *deg, size_t n,
                        uint32_t *sa, uint32_t *sb, uint32_t *cnt) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = ea[i], b = eb[i];
    if (deg[a] == 2 && deg[b] == 2) {
        uint32_t t = atomicAdd(cnt, 1u);
        sa[t] = a;
        sb[t] = b;
    }
}

// Per-edge segment bookkeeping, keyed by the segment's canonical label.
__global__ void wg_seg_count(const uint32_t *ea, const uint32_t *eb, const uint32_t *deg,
                             const uint32_t *L2, size_t n,
                             uint32_t *li, uint32_t *lbc, uint32_t *lbp, uint32_t *loc,
                             uint64_t *bstore, uint32_t *bad) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = ea[i], b = eb[i];
    bool da = deg[a] == 2, db = deg[b] == 2;
    if (!da && !db) return;
    uint32_t l = da ? L2[a] : L2[b];
    if (da && db) {
        atomicAdd(&li[l], 1u);
    } else {
        uint32_t p = atomicAdd(&lbp[l], 1u);
        if (p < 2) bstore[2 * (size_t)l + p] = ((uint64_t)(da ? b : a) << 32) | (uint64_t)(uint32_t)i;
        else *bad = 1;   // >2 boundary edges on one segment: host invariant violated
        atomicAdd(&lbc[l], 1u);
    }
    atomicAdd(&loc[l], 1u);
}

__global__ void wg_seg_fill(const uint32_t *ea, const uint32_t *eb, const uint32_t *deg,
                            const uint32_t *L2, size_t n,
                            const uint32_t *loff, uint32_t *lofill, uint32_t *oids) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = ea[i], b = eb[i];
    bool da = deg[a] == 2, db = deg[b] == 2;
    if (!da && !db) return;
    uint32_t l = da ? L2[a] : L2[b];
    uint32_t pos = loff[l] + atomicAdd(&lofill[l], 1u);
    oids[pos] = (uint32_t)i;
}

__global__ void wg_seg_gather(const uint32_t *seg_label, uint32_t S,                              const uint32_t *li, const uint32_t *lbc, const uint64_t *bstore,
                              const uint32_t *loff, const uint32_t *loc, uint32_t N,
                              uint32_t *out_int, uint32_t *out_bc, uint64_t *out_bnd,
                              uint32_t *out_off) {
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s > S) return;   // s == S writes the CSR tail (total oids)
    if (s == S) { out_off[S] = loff[N - 1] + loc[N - 1]; return; }
    uint32_t l = seg_label[s];
    out_int[s] = li[l];
    out_bc[s]  = lbc[l];
    uint64_t b0 = bstore[2 * (size_t)l], b1 = bstore[2 * (size_t)l + 1];
    if (b1 < b0) { uint64_t t = b0; b0 = b1; b1 = t; }   // deterministic pair order
    out_bnd[2 * (size_t)s] = b0;
    out_bnd[2 * (size_t)s + 1] = b1;
    out_off[s] = loff[l];
}

// Gather per-component node/edge counts at their canonical labels (the
// counters are label-indexed; the compact output is component-indexed).
__global__ void wg_comp_gather(const uint32_t *comp_label, uint32_t K,
                               const uint32_t *ncnt, const uint32_t *ecnt,
                               uint32_t *out_n, uint32_t *out_e) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    uint32_t l = comp_label[c];
    out_n[c] = ncnt[l];
    out_e[c] = ecnt[l];
}

// thrust predicates (device-side, capture raw device pointers)
struct WgCompRoot { const uint32_t *L; __host__ __device__ bool operator()(uint32_t v) const { return L[v] == v; } };
struct WgSegRoot  { const uint32_t *L2; const uint32_t *deg; __host__ __device__ bool operator()(uint32_t v) const { return deg[v] == 2 && L2[v] == v; } };

// ---------------------------------------------------------------------------
// impl
// ---------------------------------------------------------------------------
struct WalkGpuBuf {   // grow-only device scratch
    void *p = nullptr; size_t cap = 0;
};
struct WalkGpuImpl {
    cudaStream_t stream = nullptr;
    uint32_t *h_scratch = nullptr;      // pinned u32[4]: changed / N / counts
    cudaEvent_t ev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    bool ev_ok = false;

    WalkGpuBuf keys, flags, inc, ea, eb, deg, L, M, L2, M2,
               sub_a, sub_b, subn, changed, bad,
               li, lbc, lbp, loc, loff, lofill, bstore, oids,
               comp_label, cncnt, cecnt, comp_of, seg_label, seg_of,
               seg_int, seg_bc, seg_off, seg_bnd, cg_n, cg_e, stage, edge;
    uint64_t *h_stage = nullptr;   // pinned download staging
    size_t stage_cap = 0;

    ~WalkGpuImpl() {
        if (stream) cudaStreamDestroy(stream);
        if (h_scratch) cudaFreeHost(h_scratch);
        if (h_stage) cudaFreeHost(h_stage);
        for (int i = 0; i < 5; i++) if (ev[i]) cudaEventDestroy(ev[i]);
    }
};

WalkGpu::~WalkGpu() { delete impl; impl = nullptr; }

static bool wg_ensure(WalkGpuBuf &b, size_t bytes) {
    if (b.p && b.cap >= bytes) return true;
    if (b.p) { cudaFree(b.p); b.p = nullptr; b.cap = 0; }
    cudaError_t e = cudaMalloc(&b.p, bytes ? bytes : 4);
    if (e != cudaSuccess) { WG_WLOG("cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); return false; }
    b.cap = bytes;
    return true;
}

// min-label-propagation union-find to fixpoint. Returns false if it does not
// converge within maxit rounds (caller falls back to the host walk).
static bool wg_fast_sv(WalkGpuImpl *g, const uint32_t *d_a, const uint32_t *d_b, size_t m,
                       uint32_t *d_L, uint32_t N, int maxit, unsigned *iters_out) {
    cudaStream_t s = g->stream;
    uint32_t *changed = (uint32_t *)g->changed.p;
    uint32_t *h = g->h_scratch;
    auto gridn = [](size_t n) { return (unsigned)((n + WG_TPB - 1) / WG_TPB); };

    wg_init_label<<<gridn(N), WG_TPB, 0, s>>>(d_L, N);
    unsigned it = 0;
    if (m > 0) {
        for (it = 1; it <= (unsigned)maxit; it++) {
            cudaMemsetAsync(changed, 0, 4, s);
            wg_hook<<<gridn(m), WG_TPB, 0, s>>>(d_a, d_b, m, d_L, changed);
            for (int j = 0; j < 3; j++) wg_jump<<<gridn(N), WG_TPB, 0, s>>>(d_L, N, changed);
            wg_starcheck<<<gridn(N), WG_TPB, 0, s>>>(d_L, N, changed);
            wg_edgecheck<<<gridn(m), WG_TPB, 0, s>>>(d_a, d_b, m, d_L, changed);
            cudaMemcpyAsync(h, changed, 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            if (!*h) break;
        }
        if (it > (unsigned)maxit && *h) { WG_WLOG("union-find did not converge in %d rounds\n", maxit); return false; }
    }
    *iters_out = it;
    return true;
}

bool WalkGpu::run(const uint64_t *edges, size_t n, WalkGpuResult &out) {
    if (n == 0) return false;
    if (!impl) impl = new WalkGpuImpl();
    WalkGpuImpl *g = impl;
    cudaStream_t &s = g->stream;
    if (!s) {
        if (cudaStreamCreate(&s) != cudaSuccess) { WG_WLOG("stream create failed\n"); return false; }
        if (cudaHostAlloc(&g->h_scratch, 16, cudaHostAllocDefault) != cudaSuccess) { WG_WLOG("pinned alloc failed\n"); return false; }
        for (int i = 0; i < 5; i++) cudaEventCreate(&g->ev[i]);
    }
    uint32_t *h = g->h_scratch;
    const size_t m2n = 2 * n;                     // endpoint occurrences
    auto gridn = [](size_t n_) { return (unsigned)((n_ + WG_TPB - 1) / WG_TPB); };
    cudaEvent_t *ev = g->ev;

    // N is not known until comp finishes; size all node-indexed scratch at
    // 2n upper bound (unique endpoints <= 2n; grows on later calls if needed).
    const size_t NCAP = m2n;
    if (!wg_ensure(g->keys, m2n * 8)) return false;
    if (!wg_ensure(g->edge, n * 8)) return false;   // build_keys reads input
    // while writing 2n keys, a separate input buffer avoids the in-place race
    // (writes to keys[2i]/keys[2i+1] would clobber unread edges[j], j > i).
    if (!wg_ensure(g->flags, m2n * 4)) return false;
    if (!wg_ensure(g->inc, m2n * 4)) return false;
    if (!wg_ensure(g->ea, n * 4)) return false;
    if (!wg_ensure(g->eb, n * 4)) return false;
    if (!wg_ensure(g->deg, NCAP * 4)) return false;
    if (!wg_ensure(g->L, NCAP * 4)) return false;
    if (!wg_ensure(g->M, NCAP * 4)) return false;
    if (!wg_ensure(g->L2, NCAP * 4)) return false;
    if (!wg_ensure(g->M2, NCAP * 4)) return false;
    if (!wg_ensure(g->sub_a, n * 4)) return false;
    if (!wg_ensure(g->sub_b, n * 4)) return false;
    if (!wg_ensure(g->subn, 4)) return false;
    if (!wg_ensure(g->changed, 4)) return false;
    if (!wg_ensure(g->bad, 4)) return false;
    if (!wg_ensure(g->li, NCAP * 4)) return false;
    if (!wg_ensure(g->lbc, NCAP * 4)) return false;
    if (!wg_ensure(g->lbp, NCAP * 4)) return false;
    if (!wg_ensure(g->loc, NCAP * 4)) return false;
    if (!wg_ensure(g->loff, NCAP * 4)) return false;
    if (!wg_ensure(g->lofill, NCAP * 4)) return false;
    if (!wg_ensure(g->bstore, NCAP * 2 * 8)) return false;
    if (!wg_ensure(g->oids, n * 4)) return false;
    if (!wg_ensure(g->comp_label, NCAP * 4)) return false;
    if (!wg_ensure(g->cncnt, NCAP * 4)) return false;
    if (!wg_ensure(g->cecnt, NCAP * 4)) return false;
    if (!wg_ensure(g->comp_of, NCAP * 4)) return false;
    if (!wg_ensure(g->seg_label, NCAP * 4)) return false;
    if (!wg_ensure(g->seg_of, NCAP * 4)) return false;
    if (!wg_ensure(g->seg_int, NCAP * 4)) return false;
    if (!wg_ensure(g->seg_bc, NCAP * 4)) return false;
    if (!wg_ensure(g->seg_off, (NCAP + 1) * 4)) return false;
    if (!wg_ensure(g->seg_bnd, NCAP * 2 * 8)) return false;
    if (!wg_ensure(g->cg_n, NCAP * 4)) return false;
    if (!wg_ensure(g->cg_e, NCAP * 4)) return false;

    uint64_t *d_keys = (uint64_t *)g->keys.p;
    uint64_t *d_edge = (uint64_t *)g->edge.p;
    uint32_t *d_flags = (uint32_t *)g->flags.p, *d_inc = (uint32_t *)g->inc.p;
    uint32_t *d_ea = (uint32_t *)g->ea.p, *d_eb = (uint32_t *)g->eb.p;
    uint32_t *d_deg = (uint32_t *)g->deg.p;
    uint32_t *d_L = (uint32_t *)g->L.p, *d_M = (uint32_t *)g->M.p;
    uint32_t *d_L2 = (uint32_t *)g->L2.p, *d_M2 = (uint32_t *)g->M2.p;
    uint32_t *d_sub_a = (uint32_t *)g->sub_a.p, *d_sub_b = (uint32_t *)g->sub_b.p;
    uint32_t *d_subn = (uint32_t *)g->subn.p;
    uint32_t *d_li = (uint32_t *)g->li.p, *d_lbc = (uint32_t *)g->lbc.p,
             *d_lbp = (uint32_t *)g->lbp.p, *d_loc = (uint32_t *)g->loc.p,
             *d_loff = (uint32_t *)g->loff.p, *d_lofill = (uint32_t *)g->lofill.p;
    uint64_t *d_bstore = (uint64_t *)g->bstore.p;
    uint32_t *d_oids = (uint32_t *)g->oids.p;
    uint32_t *d_comp_label = (uint32_t *)g->comp_label.p;
    uint32_t *d_cncnt = (uint32_t *)g->cncnt.p, *d_cecnt = (uint32_t *)g->cecnt.p;
    uint32_t *d_comp_of = (uint32_t *)g->comp_of.p, *d_seg_of = (uint32_t *)g->seg_of.p,
             *d_seg_label = (uint32_t *)g->seg_label.p;
    uint32_t *d_bad = (uint32_t *)g->bad.p;

    auto pol = thrust::cuda::par.on(s);
    cudaEventRecord(ev[0], s);

    // ---- phase comp: sorted-endpoint dense ids ---------------------------
    cudaMemcpyAsync(d_edge, edges, n * 8, cudaMemcpyHostToDevice, s);
    wg_build_keys<<<gridn(n), WG_TPB, 0, s>>>(d_edge, n, d_keys);
    thrust::sort(pol, d_keys, d_keys + m2n);
    wg_flags<<<gridn(m2n), WG_TPB, 0, s>>>(d_keys, m2n, d_flags);
    thrust::inclusive_scan(pol, d_flags, d_flags + m2n, d_inc);
    wg_scatter<<<gridn(m2n), WG_TPB, 0, s>>>(d_keys, d_inc, m2n, d_ea, d_eb);
    cudaMemcpyAsync(h, d_inc + (m2n - 1), 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const uint32_t N = *h;
    if (N == 0 || N > NCAP) { WG_WLOG("bad N=%u\n", N); return false; }
    cudaEventRecord(ev[1], s);

    // ---- phase deg -------------------------------------------------------
    cudaMemsetAsync(d_deg, 0, (size_t)N * 4, s);
    wg_deg<<<gridn(n), WG_TPB, 0, s>>>(d_ea, d_eb, n, d_deg);
    cudaEventRecord(ev[2], s);

    // ---- phase uf: connected components ----------------------------------
    if (!wg_fast_sv(g, d_ea, d_eb, n, d_L, N, 200, &out.uf_iters)) return false;
    cudaMemsetAsync(d_M, 0xFF, (size_t)N * 4, s);
    wg_canon_min<<<gridn(N), WG_TPB, 0, s>>>(d_L, N, d_M);
    wg_canon_apply<<<gridn(N), WG_TPB, 0, s>>>(d_L, d_M, N);
    cudaMemsetAsync(d_cncnt, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_cecnt, 0, (size_t)N * 4, s);
    wg_comp_ncnt<<<gridn(N), WG_TPB, 0, s>>>(d_L, N, d_cncnt);
    wg_comp_ecnt<<<gridn(n), WG_TPB, 0, s>>>(d_ea, d_L, n, d_cecnt);
    auto cnt_it = thrust::make_counting_iterator<uint32_t>(0);
    auto kre = thrust::copy_if(pol, cnt_it, cnt_it + N, thrust::device_pointer_cast(d_comp_label),
                               WgCompRoot{d_L});
    const uint32_t K = (uint32_t)(kre - thrust::device_pointer_cast(d_comp_label));
    wg_comp_gather<<<(unsigned)((K + WG_TPB - 1) / WG_TPB), WG_TPB, 0, s>>>(
        d_comp_label, K, d_cncnt, d_cecnt,
        (uint32_t *)g->cg_n.p, (uint32_t *)g->cg_e.p);
    wg_comp_of_kernel<<<gridn(N), WG_TPB, 0, s>>>(d_comp_label, K, d_L, d_comp_of, N);
    cudaEventRecord(ev[3], s);

    // ---- phase seg: chain segments over deg-2 nodes ----------------------
    cudaMemsetAsync(d_subn, 0, 4, s);
    wg_sub2<<<gridn(n), WG_TPB, 0, s>>>(d_ea, d_eb, d_deg, n, d_sub_a, d_sub_b, d_subn);
    cudaMemcpyAsync(h, d_subn, 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const uint32_t m2 = *h;
    if (!wg_fast_sv(g, d_sub_a, d_sub_b, m2, d_L2, N, 200, &out.seg_iters)) return false;
    cudaMemsetAsync(d_M2, 0xFF, (size_t)N * 4, s);
    wg_canon_min_d2<<<gridn(N), WG_TPB, 0, s>>>(d_L2, d_deg, N, d_M2);
    wg_seg_finalize<<<gridn(N), WG_TPB, 0, s>>>(d_M2, d_deg, N, d_L2);

    cudaMemsetAsync(d_li, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_lbc, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_lbp, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_loc, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_lofill, 0, (size_t)N * 4, s);
    cudaMemsetAsync(d_bad, 0, 4, s);
    wg_seg_count<<<gridn(n), WG_TPB, 0, s>>>(d_ea, d_eb, d_deg, d_L2, n,
                                             d_li, d_lbc, d_lbp, d_loc, d_bstore, d_bad);
    thrust::exclusive_scan(pol, d_loc, d_loc + N, d_loff, (uint32_t)0);
    auto sre = thrust::copy_if(pol, cnt_it, cnt_it + N, thrust::device_pointer_cast(d_seg_label),
                               WgSegRoot{d_L2, d_deg});
    const uint32_t S = (uint32_t)(sre - thrust::device_pointer_cast(d_seg_label));
    wg_seg_of_kernel<<<gridn(N), WG_TPB, 0, s>>>(d_seg_label, S, d_L2, d_deg, d_seg_of, N);
    wg_seg_fill<<<gridn(n), WG_TPB, 0, s>>>(d_ea, d_eb, d_deg, d_L2, n,
                                            d_loff, d_lofill, d_oids);
    wg_seg_gather<<<(unsigned)((S + 1 + WG_TPB - 1) / WG_TPB), WG_TPB, 0, s>>>(
        d_seg_label, S, d_li, d_lbc, d_bstore, d_loff, d_loc, N,
        (uint32_t *)g->seg_int.p, (uint32_t *)g->seg_bc.p,
        (uint64_t *)g->seg_bnd.p, (uint32_t *)g->seg_off.p);
    cudaMemcpyAsync(h, (uint32_t *)g->seg_off.p + S, 4, cudaMemcpyDeviceToHost, s);   // T
    cudaMemcpyAsync(h + 1, d_bad, 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const uint32_t T = h[0];
    if (h[1]) { WG_WLOG("segment with >2 boundary edges (S=%u); host invariant violated\n", S); return false; }
    cudaEventRecord(ev[4], s);
    cudaStreamSynchronize(s);

    float c01 = 0, c12 = 0, c23 = 0, c34 = 0;
    cudaEventElapsedTime(&c01, ev[0], ev[1]);
    cudaEventElapsedTime(&c12, ev[1], ev[2]);
    cudaEventElapsedTime(&c23, ev[2], ev[3]);
    cudaEventElapsedTime(&c34, ev[3], ev[4]);
    out.ms.comp = c01; out.ms.deg = c12; out.ms.uf = c23; out.ms.seg = c34;

    // ---- D2H: one contiguous staged pinned copy (many small pageable async
    // copies of ~25 MB each; D2D-pack + a single pinned download
    // is the fix).
    auto t0 = std::chrono::steady_clock::now();
    out.N = N;
    const size_t w_ea = n, w_eb = n, w_deg = N, w_cof = N, w_sof = N;
    const size_t w_cl = K, w_cn = K, w_ce = K, w_sl = S, w_si = S, w_sb = S;
    const size_t w_so = (size_t)S + 1;
    const size_t bnd_words = 2 * (size_t)S * 2;   // u64 as u32 words
    const size_t total_words = w_ea + w_eb + w_deg + w_cof + w_sof + w_cl + w_cn + w_ce
                             + w_sl + w_si + w_sb + w_so + T + bnd_words;
    if (!wg_ensure(g->stage, total_words * 4)) return false;
    {
        // Round the pinned staging up to 32 MiB granularity: N varies slightly
        // per graph, so exact-size reallocs would cudaFreeHost/cudaHostAlloc on
        // nearly every call (dominating d2h).
        const size_t need = ((total_words * 4 + (32u << 20) - 1) / (32u << 20)) * (size_t)(32u << 20);
        if (!g->h_stage || g->stage_cap < need) {
            if (g->h_stage) cudaFreeHost(g->h_stage);
            if (cudaHostAlloc(&g->h_stage, need, cudaHostAllocDefault) != cudaSuccess) {
                g->h_stage = nullptr; g->stage_cap = 0;
                WG_WLOG("pinned staging alloc (%zu B) failed\n", need);
                return false;
            }
            g->stage_cap = need;
        }
    }
    uint32_t *st = (uint32_t *)g->stage.p;
    uint32_t *p = st;
    auto stage32 = [&](const void *src, size_t words) {
        cudaMemcpyAsync(p, src, words * 4, cudaMemcpyDeviceToDevice, s);
        p += words;
    };
    stage32(d_ea, w_ea);
    stage32(d_eb, w_eb);
    stage32(d_deg, w_deg);
    stage32(d_comp_of, w_cof);
    stage32(d_seg_of, w_sof);
    stage32(d_comp_label, w_cl);
    stage32(g->cg_n.p, w_cn);
    stage32(g->cg_e.p, w_ce);
    stage32(d_seg_label, w_sl);
    stage32(g->seg_int.p, w_si);
    stage32(g->seg_bc.p, w_sb);
    stage32(g->seg_bnd.p, bnd_words);
    stage32(g->seg_off.p, w_so);
    stage32(d_oids, T);
    cudaMemcpyAsync(g->h_stage, st, total_words * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const uint32_t *hs = (const uint32_t *)g->h_stage;
    size_t o = 0;
    auto take32 = [&](std::vector<uint32_t> &dst, size_t words) {
        dst.resize(words);
        if (words) memcpy(dst.data(), hs + o, words * 4);
        o += words;
    };
    take32(out.ea, w_ea);
    take32(out.eb, w_eb);
    take32(out.deg, w_deg);
    take32(out.comp_of, w_cof);
    take32(out.seg_of, w_sof);
    take32(out.comp_label, w_cl);
    take32(out.comp_ncnt, w_cn);
    take32(out.comp_ecnt, w_ce);
    take32(out.seg_label, w_sl);
    take32(out.seg_internal, w_si);
    take32(out.seg_bndcnt, w_sb);
    out.S = S;
    out.seg_bnd.resize(2 * (size_t)S);
    if (S) memcpy(out.seg_bnd.data(), hs + o, 2 * (size_t)S * 8);
    o += bnd_words;
    take32(out.seg_oid_off, w_so);
    take32(out.seg_oids, T);
    out.ms.d2h = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // sanity: EA/EB ids in range, deg totals
    uint64_t dsum = 0;
    for (size_t i = 0; i < n; i++) {
        if (out.ea[i] >= N || out.eb[i] >= N) { WG_WLOG("dense id out of range\n"); return false; }
    }
    for (uint32_t i = 0; i < N; i++) dsum += out.deg[i];
    if (dsum != 2 * n) { WG_WLOG("deg sum %llu != %zu\n", (unsigned long long)dsum, 2 * n); return false; }
    return true;
}
