#pragma once
/* HIP compatibility shim for edgecase's CUDA-shaped solver TUs.
 *
 * When build.sh is invoked with the hip branch (./build.sh hip gfx1100), it
 * adds -Isolver/hip_compat ahead of every other include path, so each TU's
 * `#include <cuda_runtime.h>` resolves to THIS file instead of NVIDIA's
 * header. The CUDA build never passes this include dir and is untouched.
 *
 * Order matters: the HIP runtime headers are included FIRST, then the cuda*
 * names are mapped onto them with #define. Kernel-side constructs
 * (__global__, <<<>>>, __shared__, __constant__, warp intrinsics) need no
 * mapping, hipcc/clang accepts them natively on wave32 targets (gfx10xx /
 * gfx11xx). CDNA wave64 is not a supported target: the kernels use hardcoded
 * 0xffffffff lane masks.
 *
 * Keep this list in sync with the CUDA API surface of the production TUs: a
 * new cuda* call added to a shipped TU must get its line here, or the hip
 * build breaks at compile time (loud, not silent, that is the point).
 */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include <hip/hip_runtime.h>

/* --- Thrust execution policy ------------------------------------------- */
/* walk_gpu.cu uses CUDA's `thrust::cuda::par.on(stream)`. ROCm's Thrust
 * (rocthrust) puts the equivalent stream-bound policy at
 * thrust::hip_rocprim::par; the alias below makes the CUDA-shaped spelling
 * resolve to it. The alias must target the REAL namespace: pre-declaring an
 * empty `namespace hip_rocprim {}` here breaks rocThrust 7.x's own headers
 * under ROCm >= 7 clang (cross_system.h loses thrust::system::hip::execution_policy;
 * execution_policy.h's using-decls hit 'reference to hip_rocprim is ambiguous').
 * Pull the real definitions in and alias that instead. */
#include <thrust/system/hip/detail/execution_policy.h>  /* thrust::hip_rocprim::{tag, execution_policy} */
#include <thrust/system/hip/detail/par.h>               /* thrust::hip_rocprim::par_t par (+ execute_on_stream) */

namespace thrust { namespace cuda = hip_rocprim; }

/* --- types ------------------------------------------------------------- */
#define cudaError_t                 hipError_t
#define cudaStream_t                hipStream_t
#define cudaEvent_t                 hipEvent_t
#define cudaDeviceProp              hipDeviceProp_t
#define cudaGraph_t                 hipGraph_t
#define cudaGraphExec_t             hipGraphExec_t

/* --- memory ------------------------------------------------------------ */
#define cudaMalloc                  hipMalloc
#define cudaFree                    hipFree
#define cudaMemcpy                  hipMemcpy
#define cudaMemcpyAsync             hipMemcpyAsync
#define cudaMemcpyHostToDevice      hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost      hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice    hipMemcpyDeviceToDevice
#define cudaMemcpyToSymbol          hipMemcpyToSymbol
#define cudaMemcpyToSymbolAsync     hipMemcpyToSymbolAsync
#define cudaMemset                  hipMemset
#define cudaMemsetAsync             hipMemsetAsync
#define cudaHostAlloc               hipHostMalloc
#define cudaFreeHost                hipHostFree
#define cudaHostAllocDefault        hipHostMallocDefault
#define cudaMemGetInfo              hipMemGetInfo

/* --- streams ----------------------------------------------------------- */
#define cudaStreamCreate            hipStreamCreate
#define cudaStreamCreateWithFlags   hipStreamCreateWithFlags
#define cudaStreamDestroy           hipStreamDestroy
#define cudaStreamSynchronize       hipStreamSynchronize
#define cudaStreamWaitEvent         hipStreamWaitEvent
#define cudaStreamNonBlocking       hipStreamNonBlocking
#define cudaStreamBeginCapture      hipStreamBeginCapture
#define cudaStreamEndCapture        hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal

/* --- events ------------------------------------------------------------ */
#define cudaEventCreate             hipEventCreate
#define cudaEventCreateWithFlags    hipEventCreateWithFlags
#define cudaEventDestroy            hipEventDestroy
#define cudaEventRecord             hipEventRecord
#define cudaEventSynchronize        hipEventSynchronize
#define cudaEventElapsedTime        hipEventElapsedTime
#define cudaEventQuery              hipEventQuery
#define cudaEventDisableTiming      hipEventDisableTiming

/* --- device / error ---------------------------------------------------- */
#define cudaSetDevice               hipSetDevice
#define cudaGetDevice               hipGetDevice
#define cudaGetDeviceProperties     hipGetDeviceProperties
#define cudaDeviceGetAttribute      hipDeviceGetAttribute
#define cudaDeviceSynchronize       hipDeviceSynchronize
#define cudaGetLastError            hipGetLastError
#define cudaGetErrorString          hipGetErrorString

/* --- function attributes ----------------------------------------------- */
/* Kernel symbols don't implicitly convert to const void* under clang/HIP
 * (nvcc gives CUDA kernels a special conversion), and even the implicit
 * function-pointer-to-void* standard conversion is rejected in this mode;
 * only an explicit reinterpret_cast works. Call sites use three shapes:
 * bare kernel symbol, explicit (const void*)kernel cast, or a pointer
 * variable. Pass-by-value handles all of them: a function lvalue decays to
 * its own address (exactly what hipFuncSetAttribute wants), and anything
 * already a pointer casts through unchanged. */
template <typename F>
static inline hipError_t hip_compat_func_set_attribute(F func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
#define cudaFuncSetAttribute(f, a, v) \
    hip_compat_func_set_attribute((f), (a), (v))
#define cudaFuncAttributeMaxDynamicSharedMemorySize \
    hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout \
    hipFuncAttributePreferredSharedMemoryCarveout

/* --- graphs (stream-capture path in c29_solver.cu) ---------------------- */
#define cudaGraphLaunch             hipGraphLaunch
#define cudaGraphDestroy            hipGraphDestroy
#define cudaGraphExecDestroy        hipGraphExecDestroy
/* Signature mismatch, not a rename: CUDA 11+ cudaGraphInstantiate(exec, graph,
 * flags) is named hipGraphInstantiateWithFlags in HIP (plain hipGraphInstantiate
 * keeps the pErrorNode/logBuffer form). The wrapper covers both the
 * 2-arg and 3-arg call shapes. */
static inline hipError_t cudaGraphInstantiate(hipGraphExec_t* pGraphExec,
                                              hipGraph_t graph,
                                              unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
}

/* --- enum constants ------------------------------------------------------ */
#define cudaSuccess                 hipSuccess
#define cudaErrorNotReady           hipErrorNotReady
/* name mismatches: CUDA and HIP spell these differently */
#define cudaErrorMemoryAllocation   hipErrorOutOfMemory
#define cudaDevAttrMultiProcessorCount \
    hipDeviceAttributePhysicalMultiProcessorCount /* RDNA3: physical == logical CUs */
#define cudaDevAttrComputeCapabilityMajor \
    hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor \
    hipDeviceAttributeComputeCapabilityMinor

/* --- warp intrinsics ------------------------------------------------------ */
/* ROCm does not provide CUDA's _sync-form warp intrinsics for AMD targets;
 * warp operations are implicitly synchronized across the whole wavefront.
 * The mask argument is ignored, lanes outside a partial mask get defined
 * values instead of undefined ones (strictly safer). Every call site in this
 * tree uses full-mask or __activemask() masks with default width 32, so these
 * mappings are bit-identical on wave32 targets. */
#define __shfl_sync(mask, var, lane)   __shfl((var), (lane))
#define __shfl_down_sync(mask, var, delta)  __shfl_down((var), (delta))
#define __shfl_up_sync(mask, var, delta)    __shfl_up((var), (delta))
#define __shfl_xor_sync(mask, var, laneMask) __shfl_xor((var), (laneMask))
#define __ballot_sync(mask, pred)      ((unsigned)__ballot((pred)))
#define __activemask()                 ((unsigned)__ballot(1))
/* No hardware match instruction on gfx1100: v_match_any_u32 is rejected by
 * the assembler, so a 32-lane shuffle scan gives bit-identical semantics.
 * The perf cost is a tuning target, not a correctness issue. */
template <typename T>
static inline __device__ unsigned hip_compat_match_any_sync(unsigned mask, T value) {
    (void)mask;
    unsigned m = 0u;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        if (__shfl(value, i) == value) m |= (1u << i);
    }
    return m;
}
#define __match_any_sync(mask, value)  hip_compat_match_any_sync((mask), (value))

/* --- streaming cache hint intrinsics ------------------------------------- */
/* CUDA's __stcs/__ldcs are evict-first/streaming L2 hints. ROCm declares
 * __ldcs overloads for __half/__half2 only (in an anonymous namespace in
 * amd_hip_fp16.h), no integer/float forms, and a #define would mangle
 * ROCm's own declarations. Template overloads coexist with those: exact
 * half matches still prefer ROCm's non-templates, everything else lands
 * here as plain loads/stores. Semantics identical; the lost cache policy is
 * a Phase 3 tuning target, not a correctness issue. (__ldg exists natively
 * in HIP, hip_ldg.h covers all scalar/vector types.) */
template <typename T>
static inline __device__ void __stcs(T* p, const T& v) { *p = v; }
template <typename T>
static inline __device__ T __ldcs(const T* p) { return *p; }

/* --- CUDA-only macros with no HIP equivalent ------------------------------ */
#ifndef __forceinline__
#define __forceinline__ inline
#endif
/* AMDGPU waves execute in lockstep (SIMT masking), so a full-wave
 * __syncwarp is already guaranteed by the hardware, map to nothing.
 * Variadic: CUDA allows both __syncwarp() and __syncwarp(mask). */
#define __syncwarp(...) ((void)0)

#else
/* Not a HIP build: fall through to the real NVIDIA header so this include
 * dir can never silently shadow CUDA's own cuda_runtime.h. */
#include_next <cuda_runtime.h>
#endif
