// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// walk_gpu.h - GPU offload of the WS-C walk's heavy phases
// (comp / deg / uf / seg).
//

// Written from our own mechanism notes and the existing host WS-C walk in
// solver/c29_solver.cu only (clean-room rule: solver/v3/ walk sources and c29_v3.cu
// were not read).
// Determinism contract: dense-id assignment differs from the host walk (ids
// are sorted-endpoint ranks; components/segments carry canonical min-node-id
// labels), but every output array is a deterministic function of the graph,
// and the WS-C cycle inventory is a graph property (the walk is order-
// independent as a set), so the emitted
// solution SET is identical to the host walk's. Parity is enforced by the
// C29_WALKDUMP canonical signature/inventory dumps + det x2.
#ifndef WALK_GPU_H
#define WALK_GPU_H

#include <stdint.h>
#include <stddef.h>
#include <vector>

struct WalkGpuPhaseMs {
    double comp = 0, deg = 0, uf = 0, seg = 0, d2h = 0;   // milliseconds
};

struct WalkGpuResult {
    uint32_t N = 0;                     // dense node count
    std::vector<uint32_t> ea, eb;       // per-edge dense endpoints (size n)
    std::vector<uint32_t> deg;          // per-node degree (size N)
    std::vector<uint32_t> comp_of;      // per-node component index (size N)
    std::vector<uint32_t> seg_of;      // per-node segment index, 0xFFFFFFFF if deg!=2
    // components, compact, in ascending canonical-label order:
    std::vector<uint32_t> comp_label;   // canonical label = min node id in comp
    std::vector<uint32_t> comp_ncnt;    // nodes per component
    std::vector<uint32_t> comp_ecnt;    // edges per component
    // segments, compact, in ascending canonical-label order:
    uint32_t S = 0;
    std::vector<uint32_t> seg_label;
    std::vector<uint32_t> seg_internal;   // internal (deg2-deg2) edge count
    std::vector<uint32_t> seg_bndcnt;     // boundary edge count (0 or 2)
    std::vector<uint64_t> seg_bnd;        // 2 per segment: (branch_node<<32)|eid
    std::vector<uint32_t> seg_oid_off;    // CSR offsets, size S+1
    std::vector<uint32_t> seg_oids;       // original edge ids, CSR order
    WalkGpuPhaseMs ms;
    unsigned uf_iters = 0, seg_iters = 0;
};

struct WalkGpuImpl;

class WalkGpu {
public:
    WalkGpu() {}
    ~WalkGpu();
    // Runs comp/deg/uf/seg on the GPU for a packed edge list (u64: u | v<<32).
    // Returns false on any CUDA error or invariant violation; the caller must
    // fall back to the pure host walk. Not thread-safe (production walks are
    // single-threaded per process; the p74 seam walks on the main thread).
    bool run(const uint64_t *edges, size_t n, WalkGpuResult &out);

private:
    WalkGpuImpl *impl = nullptr;
    friend struct WalkGpuImpl;
};

#endif   // WALK_GPU_H
