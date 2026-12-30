// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
// p81_recovery.h: clean-room Cuckaroo29 recovery trio.
//
// Written from this project's own mechanism notes alone: the GPL-licensed solver sources
// they correspond to were not read (two-person clean-room rule; the spec
// writer read them to transcribe the mechanism, the implementer may not). If a
// note here and the behaviour of the code ever disagree, treat the discrepancy
// as a bug to resolve on its own terms, never as a licence to consult a banned
// source. Provenance record: THIRD_PARTY_NOTICES.md.
//
// Contents:
//   p81_Recovery        recompute-and-match scan over all 2^29 edge indices;
//                       drop-in signature for the previous recovery kernel
//   p81_recovery[42]    TU-private __constant__ candidate slot array
//   p81_recovery_set         blocking upload of the candidate set
//   p81_recovery_set_async   stream-ordered upload
//
// TU-ownership rule: without -rdc=true, cudaMemcpyToSymbol resolves only
// symbols defined in the calling TU, so the device constant and both host
// helpers live in p81_recovery.cu, the same TU as the kernel; the constant
// stays TU-private and only the two extern-"C" host functions are exported.
// The single-flight invariant is unchanged: one global device array,
// worker-serialized.
//
// Call sites: RecoveryWorker loop steps 3-5 (also the p74-layout worker) and
// the inline fallback, where the async helper on the Ctx stream also fixes the
// blocking-upload race. One-shot [recovorig] banner on first use.

#ifndef P81_RECOVERY_H
#define P81_RECOVERY_H

#include <cuda_runtime.h>
#include <stdint.h>
#include "../c29_shared.h"   // u64 shared type + RECOVERY_SLOTS (42)

#ifdef __cplusplus
extern "C" {
#endif

// The recovery scan (normative). Recomputes every edge index
// 0..2^29-1 via the SipHash-2-4 64-edge block chain (state from the
// four key lanes, XOR-with-last lookup), computes both packed orientations
// a = u|v<<32, b = v|u<<32 of each edge, and compares them against all 42
// candidate edges in the TU-private __constant__ p81_recovery[42]. Slot i
// records edge_index+1 on match (+1 sentinel encoding: edge index 0 is a
// legal match); writeback (threads 0..41) writes only
// resolved slots, decoding with -1, the driver's 0xFF memset makes
// unresolved slots read -1.
// Work partition: contiguous per-thread chunking (not grid-stride;
// last thread absorbs the remainder, tail clamp sMax keeps out-of-range
// indices unchecked), each edge index is visited by exactly one thread, so
// plain shared writes, no atomics. Exactly TWO __syncthreads (init +
// writeback), hit by all 512 threads outside conditionals.
// Launch: <<<1024, 512, 0, stream>>> at both call sites; static
// smem 168 B (u32 nonces[42]), local u64 sipblock[64] = 512 B/thread.
__global__ void p81_Recovery(const u64 v0i, const u64 v1i, const u64 v2i, const u64 v3i,
    int *indexes);

// Host upload of the 42 packed candidate edges into the TU-private device
// constant (normative). 42 * 8 = 336 bytes, offset 0.
// Blocking form: cudaMemcpyToSymbol, lands on the calling thread's default
// default stream, the blocking-upload race class; the driver's p81 arm uses
// the async variant wherever the consumer stream is non-blocking.
extern "C" cudaError_t p81_recovery_set(const void *edges);

// Stream-ordered form: cudaMemcpyToSymbolAsync(..., 0,
// cudaMemcpyHostToDevice, stream). THE correct primitive for a
// cudaStreamNonBlocking consumer; the caller's thread must
// ALSO have the right device current (cudaSetDevice) or this writes ANOTHER
// device's symbol.
extern "C" cudaError_t p81_recovery_set_async(const void *edges, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif // P81_RECOVERY_H
