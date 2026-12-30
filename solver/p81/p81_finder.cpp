// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_finder.cpp: clean-room GGM host 42-cycle finder walk.
//
// Re-derived SOLELY from this project's own mechanism notes. The GPL sources
// (solver/c29_solver.cu's CycleFinder substrate: the GGM walk port ggm_path /
// path / reverse / find_solutions and FlatMap32; its git history; GGM
// upstream; the TARI.Miner fork) were not read for this implementation (two-person
// clean-room rule: the notes were transcribed from the GPL sources, the
// implementer may not read them. If this code ever conflicts with the
// notes, the notes win; never "fix" a disagreement by consulting a banned
// source).
//
// Pure host C++: no CUDA, no extern "C", no process-global mutable state
// (scripts/check_no_globals.sh; WalkPool workers call
// set_edges concurrently). All walk state below is per-call.

#include "p81_finder.h"

#include <algorithm>
#include <climits>
#include <cstddef>

namespace {

// Empty marker for graphU/graphV neighbor slots (EXACT: UINT32_MAX).
constexpr uint32_t kEmpty = UINT32_MAX;
// mark[] free value (EXACT: -1, int32).
constexpr int32_t kMarkFree = -1;
// MAX_PATH (EXACT: 8192): hard cap on path length. LOAD-BEARING: without it
// a self-loop or corrupt forest loops forever. GGM's maxlength cap is
// required here, breaking BEFORE the next hop lookup.
constexpr size_t kMaxPath = 8192;

// path(startInGraphU, key, out): side-alternating
// walk over the stored-forest side maps; the side flips per hop because the
// forest stores each edge keyed by exactly one endpoint side.
// The kMaxPath cap breaks BEFORE the next hop lookup (the loop hazard).
inline void p81_path_walk(const std::vector<uint32_t> &graphU,
                          const std::vector<uint32_t> &graphV,
                          bool startInGraphU, uint32_t key,
                          std::vector<uint32_t> &out) {
    out.clear();
    out.push_back(key);
    bool inU = startInGraphU;
    const uint32_t *g = inU ? graphU.data() : graphV.data();
    for (;;) {
        if (out.size() >= kMaxPath) break;          // MAX_PATH
        const uint32_t nb = g[key];
        if (nb == kEmpty) break;
        key = nb;
        inU = !inU;
        g = inU ? graphU.data() : graphV.data();
        out.push_back(key);
    }
}

// reverse(path, startsInGraphU): flip every edge
// along `path` so it points toward the far end (path merge). Edge
// (path[j], path[j+1]) is stored keyed by path[j]'s side, which alternates
// with j exactly as path() alternates, hence the parity rule.
// The DOWNWARD iteration order (i from size-1 to 1) is deliberate.
inline void p81_path_reverse(std::vector<uint32_t> &graphU,
                             std::vector<uint32_t> &graphV,
                             const std::vector<uint32_t> &path,
                             bool startsInGraphU) {
    if (path.size() < 2) return;
    for (size_t i = path.size() - 1; i >= 1; i--) {   // j = i - 1
        const size_t j = i - 1;
        const uint32_t a = path[j];
        const uint32_t b = path[j + 1];
        if (startsInGraphU) {
            if ((j & 1) == 0) { graphU[a] = kEmpty; graphV[b] = a; }
            else              { graphV[a] = kEmpty; graphU[b] = a; }
        } else {
            if ((j & 1) == 0) { graphV[a] = kEmpty; graphU[b] = a; }
            else              { graphU[a] = kEmpty; graphV[b] = a; }
        }
    }
}

}  // namespace

// The GGM path-forest walk (normative; every decision rule below is
// fixed and must be preserved exactly, step by step).
void p81_ggm_walk(const std::vector<uint64_t> &edges, std::vector<p81_Solution> &out) {
    // Dense compression: nodes = all endpoints, sorted ascending,
    // deduplicated; dense id = the rank in sorted order. Output is
    // bijection-invariant (proven), every walk decision is keyed
    // on node identity, never the id value, but the bijection is fixed here
    // (sorted order) so replay determinism holds.
    std::vector<uint32_t> nodes;
    nodes.reserve(edges.size() * 2);
    for (const uint64_t e : edges) {
        nodes.push_back(static_cast<uint32_t>(e & 0xFFFFFFFFu));
        nodes.push_back(static_cast<uint32_t>(e >> 32));
    }
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    const size_t n = nodes.size();

    // idmap: raw endpoint -> dense id (any DETERMINISTIC u32->u32
    // map is legal; sorted array + binary search here. FlatMap32 is part of
    // the GPL region and must not be copied).
    const auto idmap = [&nodes](uint32_t raw) -> uint32_t {
        return static_cast<uint32_t>(
            std::lower_bound(nodes.begin(), nodes.end(), raw) - nodes.begin());
    };

    // Forest state, per call: graphU/graphV empty marker
    // UINT32_MAX; mark free value -1 (EXACT). Per-call scratch
    // initialized to -1 is an accepted alternative to exact cleanup;
    // this walk does both (init + exact cleanup after each join scan).
    std::vector<uint32_t> graphU(n, kEmpty);
    std::vector<uint32_t> graphV(n, kEmpty);
    std::vector<int32_t> mark(n, kMarkFree);
    std::vector<uint32_t> path1, path2;   // per-call path scratch
    uint64_t dupes = 0;                   // internal, not gated

    // Per edge, in arrival order, with dense ids via idmap.
    for (const uint64_t e : edges) {
        const uint32_t raw_u = static_cast<uint32_t>(e & 0xFFFFFFFFu);
        const uint32_t raw_v = static_cast<uint32_t>(e >> 32);
        const uint32_t u = idmap(raw_u);
        const uint32_t v = idmap(raw_v);

        // Duplicate test, exact match, per side. A same-endpoints
        // edge stored on the other side is not caught here and flows on as a
        // normal edge (it can even be recorded again; duplicate Solutions
        // are possible and are submitted twice downstream). Keep this
        // wrong-looking rule as it is, do not "fix" it.
        if (graphU[u] != kEmpty && graphU[u] == v) { dupes++; continue; }
        if (graphV[v] != kEmpty && graphV[v] == u) { dupes++; continue; }

        // Path walks: path1 from u starting in graphU, path2 from v
        // starting in graphV.
        p81_path_walk(graphU, graphV, true, u, path1);
        p81_path_walk(graphU, graphV, false, v, path2);

        // Join scan, min-i, tiebreak-min-j (provably unique): record the
        // EARLIEST position of each path1 node, take the
        // min over path2 of the marked positions, then the FIRST j hitting
        // that min. (a node can appear twice at different parities; the
        // earliest position wins.)
        for (size_t i = 0; i < path1.size(); i++) {
            const int32_t m = mark[path1[i]];
            if (m == kMarkFree || static_cast<int32_t>(i) < m)
                mark[path1[i]] = static_cast<int32_t>(i);
        }
        int32_t best_i = INT_MAX;
        for (size_t j = 0; j < path2.size(); j++) {
            const int32_t m = mark[path2[j]];
            if (m != kMarkFree && m < best_i) best_i = m;
        }
        int64_t joinA = -1, joinB = -1;
        if (best_i != INT_MAX) {
            joinA = best_i;
            for (size_t j = 0; j < path2.size(); j++) {
                if (mark[path2[j]] == best_i) { joinB = static_cast<int64_t>(j); break; }
            }
        }
        // mark[] cleanup must be EXACT: every path1 node is
        // reset to -1 after the join scan; path2-only nodes were never
        // marked. A stale mark leaks into the NEXT edge's scan and can
        // fabricate joins.
        for (size_t i = 0; i < path1.size(); i++) mark[path1[i]] = kMarkFree;

        // Cycle test: total length 1 + joinA + joinB when a join
        // exists, else 0.
        const int64_t cycle = (joinA != -1) ? 1 + joinA + joinB : 0;

        if (cycle == P81_FINDER_CYCLEN) {
            // Record (cycle == 42): build the Solution.
            // The closing edge is not inserted into the forest, the
            // recorded union is dropped from the path structure (the walk
            // keeps the forest acyclic). Keep this rule as it is, do not
            // "fix" it by inserting the closing edge.
            p81_Solution sol;
            size_t w = 0;
            sol.packed[w++] = (static_cast<uint64_t>(raw_v) << 32) | raw_u;
            for (int64_t i = 0; i < joinA; i++) {
                const uint64_t a = nodes[path1[static_cast<size_t>(i)]];
                const uint64_t b = nodes[path1[static_cast<size_t>(i) + 1]];
                sol.packed[w++] = (b << 32) | a;
            }
            for (int64_t j = 0; j < joinB; j++) {
                const uint64_t a = nodes[path2[static_cast<size_t>(j)]];
                const uint64_t b = nodes[path2[static_cast<size_t>(j) + 1]];
                sol.packed[w++] = (b << 32) | a;
            }
            // n must equal 42 (defensive skip, unreachable given the
            // cycle test).
            if (w != P81_FINDER_CYCLEN) continue;
            out.push_back(sol);   // APPEND semantics
            // record-no-insert: fall through to the next edge WITHOUT merge.
        } else {
            // Merge: strict size comparison; the TIE case belongs to
            // the graphU branch. The new edge is always keyed on the
            // shorter-or-equal path's start side. Keep this exactly:
            // off-by-one here silently changes inventories on tie-heavy
            // cores.
            if (path1.size() > path2.size()) {
                p81_path_reverse(graphU, graphV, path2, false);
                graphV[v] = u;
            } else {
                p81_path_reverse(graphU, graphV, path1, true);
                graphU[u] = v;
            }
        }
    }
    (void)dupes;   // diagnostic-only counter, no consumer, not gated
}
