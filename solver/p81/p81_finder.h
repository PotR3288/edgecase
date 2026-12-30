// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_finder.h: clean-room Cuckaroo29 host 42-cycle finder walk.
//
// Written from this project's mechanism notes alone: the GPL-licensed sources it
// corresponds to (the GGM path-forest walk port, its FlatMap32 substrate, and
// the vendored fork's copy of it) were not read (two-person clean-room rule,
// the spec writer read them to transcribe the mechanism, the implementer may
// not). Provenance record: THIRD_PARTY_NOTICES.md.
//
// What it does, in order:
//   - compress endpoints to dense ids = rank in sorted endpoint order (a
//     bijection; fixed so replays are deterministic)
//   - walk each endpoint's path side-alternating, capped at MAX_PATH hops; the
//     cap breaks before the next hop lookup, load-bearing: without it a
//     self-loop or corrupt forest loops forever
//   - reverse the paths (parity-keyed flips, j = i-1 pairing, downward order)
//   - per-edge decision core: exact-per-side duplicate test, min-i /
//     tiebreak-min-j join (provably unique), cycle == 42 records without
//     inserting, strict-size merge with ties going to the graphU branch
//   - emit each 42-cycle as a p81_Solution (closing edge first, then the path1
//     and path2 prefixes, the deterministic slot order is part of the parity
//     contract)
// Data structures: any deterministic u32->u32 map is legal, so this
// implementation uses a sorted-nodes array + binary search rather than a hash
// table; lookups are identity-based, so no probe or capacity semantics can
// leak into the output.
//
// The dupes counter is internal and not gated: diagnostic only, no consumer.
// No process-global mutable state, no statics, reentrant, WalkPool workers
// call set_edges concurrently on separate CycleFinder instances.
//
// Driver routing (solver/c29_solver.cu): the former GGM walk arm in the driver
// has been deleted, so this walk is the only finder fallback, the WS-C mu-cap
// route in set_edges_impl is the only primary finder. A one-shot [finderorig]
// banner is printed on the p81 arm ("orig" naming is historical, kept so the
// log reads the same way as the trim/seed/recovery arms). C29_FINDER_REPLAY is
// driver-side (input replacement at the top of set_edges) and does not interact
// with this TU.

#ifndef P81_FINDER_H
#define P81_FINDER_H

#include <stdint.h>
#include <vector>

// CYCLEN = 42, the Tari Cuckaroo29 proof size, the same constant as
// RECOVERY_SLOTS in ../c29_shared.h and TARI_C29_PROOFSIZE in the clean-room
// oracle. Everything downstream (Solution size, recovery slots, verify) is
// sized by it.
#define P81_FINDER_CYCLEN 42

// One discovered 42-cycle: 42 packed raw-endpoint edges, `u | (v << 32)`.
// Slot 0 is the closing edge, (raw_v << 32) | raw_u; then the path1 prefix and
// the path2 prefix, each (b << 32) | a. The driver static_asserts this layout
// against CycleFinder::Solution.
struct p81_Solution {
    uint64_t packed[P81_FINDER_CYCLEN];
};

// The path-forest walk: a pure, serial, deterministic function of the input
// edge SEQUENCE, two faithful implementations on the same input sequence are
// byte-identical as a theorem. APPEND semantics: `out` is extended, never
// cleared (the caller, set_edges_impl, owns the driver-side vector and has
// already cleared it, this also covers the WS-C defensive mid-loop fallback
// append).
void p81_ggm_walk(const std::vector<uint64_t> &edges, std::vector<p81_Solution> &out);

#endif // P81_FINDER_H
