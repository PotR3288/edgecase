#!/usr/bin/env bash
# Build the edge-case C29 solver (fresh CUDA, GGM-derived kernels).
#
# Usage:
#   ./build.sh                 # ship set: fatbin + every per-arch tuned binary
#                              #   -> bin/c29_solver + bin/c29_solver_sm_{86,89,120}
#                              # (exactly what release.yml builds and packages)
#   ./build.sh sm_86           # single arch -> bin/c29_solver_sm_86
#   ./build.sh fatbin          # multi-arch fatbin only (fast iteration)
#   ./build.sh fatbin sm_86,sm_89   # custom arch list (fatbin)
#   ./build.sh all             # per-arch binaries only (backward compat)
#   ./build.sh hip gfx1100     # AMD/HIP build -> bin/c29_solver_gfx1100
#                              #   (ROCm required; CUDA path untouched, see
#                              #    the HIP section below for details)
#   ./build.sh tools           # host-only: build the clean-room dev tools and
#                              #   run their golden KAT (no CUDA needed; run it
#                              #   before a tag)
#
# The fatbin embeds SASS for each listed arch plus PTX for the highest one, so
# one binary runs on any supported GPU (and future ones via JIT from PTX). The
# solver picks nothing at runtime by arch: kernels are arch-agnostic, so the
# driver simply selects the best-fitting cubin. No edgecase config change is
# needed: point solver.path at bin/c29_solver.
#
# The trim/seed/recovery/finder kernels are this project's own clean-room implementations
# (solver/p81/); c29_v3.cu carries only the coupler lineage. The coupler
# TU and the p80 R0 TU still compile as SEPARATE objects with an isolated flag
# set: their codegen options (-maxrregcount=96, -Xptxas -flcm=cg) are what the
# kernels in them were tuned and validated against, so they stay pinned.
#
# Per-arch behavior defaults (-DC29_*_DEFAULT=) live in this project's own
# solver/build_flags/<arch>.flags and are fed to the BASELINE TUs
# (c29_solver.cu consumes them, e.g. C29_CONTEXTS_DEFAULT=2). Single-arch
# builds (-arch=sm_XX) pick up their file; the fatbin compiles once with the
# base flags only; the gap is closed by shipping per-arch binaries
# alongside the fatbin (src/config.rs SolverConfig::auto_select_arch).
set -euo pipefail
cd "$(dirname "$0")"

NVCC="${NVCC:-nvcc}"
# -fopenmp joins the host flags for the WS-C walk's O(E)/O(N) passes in
# c29_solver.cu (env-gated C29_WSC_OMP=0 disables at runtime). Kernel TUs are
# unaffected.
CXXFLAGS="-O3 --std=c++17 -Xcompiler -fno-strict-aliasing -Xcompiler -fopenmp -diag-suppress 1444 -diag-suppress 3287 -diag-suppress 550 -diag-suppress 177"
# The clean-room kernels below are the only solver implementations. The
# cleanroom oracle (BSD-3) stays in the build; candidate solutions must still
# verify. Provenance record: THIRD_PARTY_NOTICES.md.
BASE_SOURCES=(solver/cleanroom/tari_c29_cleanroom.cpp solver/c29_solver.cu)
# GPU offload of the WS-C walk's comp/deg/uf/seg phases (env-gated C29_WALK_GPU,
# default off). Standalone TU, own code.
BASE_SOURCES+=(solver/walk_gpu.cu)
# Clean-room GGM trim-rounds back-end (round family + join + tail), written from
# this project's own notes. This is the only trim path; the TU also hosts
# the C29_TRIM_PARITY_DUMP=1 S0-S6 stage-boundary instrumentation.
BASE_SOURCES+=(solver/p81/p81_trim.cu)
# Clean-room seed pair (Seed2A_v2 / Seed2B_v2). The p81 seed pair is the only
# seed path; the TU also hosts the C29_SEED_PARITY_DUMP=1 S0/S1 records.
BASE_SOURCES+=(solver/p81/p81_seed.cu)
# Clean-room recovery trio (recovery kernel + the __constant__ candidate array +
# its host upload helpers). The only recovery path.
BASE_SOURCES+=(solver/p81/p81_recovery.cu)
# Clean-room host 42-cycle walk. The GGM walk arm is not in c29_solver.cu, so
# this is the only finder fallback (the WS-C mu-cap route is the
# only primary finder). C29_FINDER_REPLAY is the fixed-input replay instrument.
# Plain host C++ (no CUDA): the same nvcc compile line as the other
# BASE_SOURCES TUs is fine.
BASE_SOURCES+=(solver/p81/p81_finder.cpp)
# Exact-granularity 6-B split-array carried-key rounds. Env gate C29_ROUNDS_P83,
# default off; with the gate unset the production arm is byte-identical (the
# driver only adds p83 branches). Only the exact reparameterization is
# implemented: the aliased granularities of the decoded schedule change the
# survivor set and are not part of this kernel.
BASE_SOURCES+=(solver/p83/p83_rounds.cu)
# zarr/yarr 8->6 B split-payload rounds restructure, same TU family as p83
# (device kernels + host parity dump), so identical compile treatment. Default
# OFF (C29_ROUNDS_6B): gate-unset builds and runs are byte-identical to the p81
# production arm (the driver only adds p84 branches).
BASE_SOURCES+=(solver/p84/p84_zarr.cu)

# Isolated codegen flags for the coupler TUs (c29_v3.cu, p80_r0.cu, p145_t1p.cu):
# the options their kernels were tuned and validated against.
COUPLER_FLAGS="-maxrregcount=96 -Xptxas -flcm=cg"

# Default fatbin set: Ampere 30-series, Ada 40-series, Blackwell 50-series.
FATBIN_ARCHS="${C29_FATBIN_ARCHS:-sm_86 sm_89 sm_120}"

# --- HIP/AMD backend (opt-in; the CUDA path above is untouched) -------------
# `./build.sh hip <gfx>` builds a per-gfx binary (bin/c29_solver_<gfx>) from
# the same sources via hipcc. The compat shim solver/hip_compat/cuda_runtime.h
# maps the CUDA API surface to HIP with zero source edits; it is force-included
# into every TU (-include) so individual files' include order can't matter, and
# -Isolver/hip_compat puts it ahead of NVIDIA's real cuda_runtime.h. Requires
# ROCm (Ubuntu noble: apt install hipcc librocthrust-dev libomp-17-dev).
HIPCC="${HIPCC:-hipcc}"
# clang -fopenmp links against LLVM's libomp; on Ubuntu noble that lives in
# /usr/lib/llvm-<N>/lib (not a default linker search path). Derive it from
# hipcc's own location so the link line can pass -L.
OMP_LIBDIR="$(dirname "$(readlink -f "$(command -v "$HIPCC")")")/../lib"
CXXFLAGS_HIP="-O3 --std=c++17 -Xcompiler -fno-strict-aliasing -Xcompiler -fopenmp -include cuda_runtime.h"

# build_one_hip OUT <offload flags...>: HIP mirror of build_one, same sources,
# hipcc instead of nvcc, --offload-arch=gfxNNN instead of -arch=sm_XX. The
# nvcc-only COUPLER_FLAGS (-maxrregcount/-Xptxas) are dropped: register-pressure
# continuity on AMD is a tuning question (solver/build_flags/<gfx>.flags), not
# a compile gate. Objects go to bin/obj-hip so CUDA and HIP builds never share
# an object dir.
build_one_hip() {
    local out="$1"; shift
    local gfx="" a
    for a in "$@"; do case "$a" in --offload-arch=*) gfx="${a#--offload-arch=}";; esac; done
    # Per-gfx behavior defaults (solver/build_flags/<gfx>.flags), same convention
    # as the CUDA per-arch flag files.
    local base_extra=""
    if [ -n "$gfx" ] && [ -f "solver/build_flags/${gfx}.flags" ]; then
        base_extra="$(grep -vE '^[[:space:]]*(#|$)' "solver/build_flags/${gfx}.flags" | tr '\n' ' ')" || base_extra=""
        [ -n "$base_extra" ] && echo "  base-TU defaults: $base_extra"
    fi
    rm -rf bin/obj-hip && mkdir -p bin/obj-hip
    # Compat shim FIRST so <cuda_runtime.h> resolves to solver/hip_compat/.
    local HIPINC="-Isolver/hip_compat"
    for src in "${BASE_SOURCES[@]}"; do
        echo "  hipcc $(basename "$src")"
        # shellcheck disable=SC2086
        HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP $base_extra "$@" $HIPINC -c "$src" -o "bin/obj-hip/$(basename "${src%.*}").o"
    done
    local coupler_extra="-DC29_P140_SEED_DEFAULT=-1"
    echo "  hipcc solver/c29_v3.cu (coupler unit; nvcc-only COUPLER_FLAGS dropped)"
    # shellcheck disable=SC2086
    HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP $coupler_extra "$@" $HIPINC -Isolver -c solver/c29_v3.cu -o bin/obj-hip/c29_v3.o
    echo "  hipcc solver/p80/p80_r0.cu (nvcc-only COUPLER_FLAGS dropped)"
    # shellcheck disable=SC2086
    HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP "$@" $HIPINC -Isolver -c solver/p80/p80_r0.cu -o bin/obj-hip/p80_r0.o
    echo "  hipcc solver/p145/p145_t1p.cu (nvcc-only COUPLER_FLAGS dropped)"
    # shellcheck disable=SC2086
    HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP "$@" $HIPINC -Isolver -c solver/p145/p145_t1p.cu -o bin/obj-hip/p145_t1p.o
    echo "  hipcc solver/p74/p74_engine.cu (P74_NO_MAIN)"
    # shellcheck disable=SC2086
    HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP "$@" $HIPINC -Isolver -DP74_NO_MAIN -c solver/p74/p74_engine.cu -o bin/obj-hip/p74_engine.o
    echo "  link $out"
    # shellcheck disable=SC2086
    HIP_PLATFORM=amd "$HIPCC" $CXXFLAGS_HIP -L"$OMP_LIBDIR" bin/obj-hip/*.o -o "$out"
}

# build_one OUT <arch flags...>: fresh objects (baseline TUs + coupler TUs), link.
build_one() {
    local out="$1"; shift
    local arch="" a
    for a in "$@"; do case "$a" in -arch=*) arch="${a#-arch=}";; esac; done
    # Per-arch behavior defaults (solver/build_flags/<arch>.flags, from this repo).
    # Only -DC29_*_DEFAULT= lines belong there; they reach the BASELINE TUs
    # (c29_solver.cu consumes C29_CONTEXTS_DEFAULT).
    local base_extra=""
    if [ -n "$arch" ] && [ -f "solver/build_flags/${arch}.flags" ]; then
        # grep exits 1 when every line is a comment or blank, so under
        # set -euo pipefail that would kill the build silently here.
        base_extra="$(grep -vE '^[[:space:]]*(#|$)' "solver/build_flags/${arch}.flags" | tr '\n' ' ')" || base_extra=""
        [ -n "$base_extra" ] && echo "  base-TU defaults: $base_extra"
    fi
    rm -rf bin/obj && mkdir -p bin/obj
    for src in "${BASE_SOURCES[@]}"; do
        echo "  cc $(basename "$src")"
        # shellcheck disable=SC2086
        "$NVCC" $CXXFLAGS $base_extra "$@" -c "$src" -o "bin/obj/$(basename "${src%.*}").o"
    done
    echo "  cc solver/c29_v3.cu (coupler unit, isolated codegen flags)"
    # Coupler seed default: a runtime rule in all builds; -1 tells
    # coupler_phase_seed to resolve cc >= 8.9 -> two-walk, cc < 8.9 -> shipped
    # SeedPackedK. Compile-time 0/1 remain available as reproducible overrides
    # (edit this line); the env C29_P140_SEED always wins.
    local coupler_extra="-DC29_P140_SEED_DEFAULT=-1"
    echo "  coupler seed default: $coupler_extra"
    # shellcheck disable=SC2086
    "$NVCC" $CXXFLAGS $COUPLER_FLAGS $coupler_extra "$@" -Isolver -c solver/c29_v3.cu -o bin/obj/c29_v3.o
    # Coupler R0 front-end, called from c29_v3.cu. Constants are hardcoded from
    # the R0 geometry notes; keeps the coupler codegen flag set for continuity
    # with the c29_v3.cu kernels.
    echo "  cc solver/p80/p80_r0.cu (coupler R0, isolated flags)"
    # shellcheck disable=SC2086
    "$NVCC" $CXXFLAGS $COUPLER_FLAGS "$@" -Isolver -c solver/p80/p80_r0.cu -o bin/obj/p80_r0.o
    # T1' dense region-major emit + region round 0. Same isolated codegen flag
    # set as the other coupler TUs; linked into c29_v3.o's calls.
    echo "  cc solver/p145/p145_t1p.cu (T1′, isolated flags)"
    # shellcheck disable=SC2086
    "$NVCC" $CXXFLAGS $COUPLER_FLAGS "$@" -Isolver -c solver/p145/p145_t1p.cu -o bin/obj/p145_t1p.o
    echo "  cc solver/p74/p74_engine.cu (p74 clean-room trim, P74_NO_MAIN)"
    # The clean-room p74 trim TU joins the production build behind C29_LAYOUT_P74.
    # Its quoted includes (cleanroom/, c29_siphash.cuh) resolve from solver/, so -Isolver;
    # -DP74_NO_MAIN drops the standalone trajectory tool's main() (still built
    # separately by solver/p74/build_p74.sh). Kernel symbols carry the p74_
    # prefix, so nothing leaks into the other TUs.
    # shellcheck disable=SC2086
    "$NVCC" $CXXFLAGS "$@" -Isolver -DP74_NO_MAIN -c solver/p74/p74_engine.cu -o bin/obj/p74_engine.o
    echo "  link $out"
    # shellcheck disable=SC2086
    # Carry the arch flags through the link too: without them nvcc links with
    # its default arch (sm_75 on CUDA 13) and quietly adds a Turing cubin that
    # docs/supported-gpus.md says is excluded by policy.
    "$NVCC" $CXXFLAGS "$@" bin/obj/*.o -o "$out"
}

# build_fatbin <arch...>: one multi-gencode binary (SASS per arch; the highest
# also emits PTX so future GPUs (sm_XX > last listed) JIT from embedded PTX
# at first load).
build_fatbin() {
    local a HIGHEST OUT="bin/c29_solver"
    local FLAGS=()
    for a in "$@"; do FLAGS+=(-gencode "arch=compute_${a#sm_},code=${a}"); done
    HIGHEST="${@: -1}"
    FLAGS+=(-gencode "arch=compute_${HIGHEST#sm_},code=compute_${HIGHEST#sm_}")
    echo "building $OUT (fatbin: $* + PTX@$HIGHEST) ..."
    build_one "$OUT" "${FLAGS[@]}"
    echo "built: $OUT"
    echo "arches embedded:"
    cuobjdump --list-elf "$OUT" | sed 's/^/  /'
    cuobjdump --list-ptx "$OUT" | sed 's/^/  /'
}

# build_per_arch <arch...>: one tuned single-arch binary each, these pick up
# the per-arch behavior-default flag files (see build_one), which a
# multi-gencode fatbin cannot express.
build_per_arch() {
    local a OUT
    for a in "$@"; do
        OUT="bin/c29_solver_${a}"
        echo "building $OUT (arch=$a) ..."
        build_one "$OUT" -arch="$a"
        echo "built: $OUT"
    done
}

# build_tools: compile the standalone clean-room dev tools in solver/cleanroom/
# and run their golden KAT. They are host C++ (no CUDA) and none of them ship,
# but nothing else in the tree builds them, so this target is what keeps them
# from rotting: run it before a tag.
build_tools() {
    local CXX="${CXX:-g++}" OUT=bin/tools t
    mkdir -p "$OUT"
    for t in cyclefind dump_tool keys_tool trim_tool cleanroom_test; do
        echo "  $CXX solver/cleanroom/$t.cpp"
        "$CXX" -O2 -std=c++17 -Isolver -Isolver/cleanroom \
            -o "$OUT/$t" "solver/cleanroom/$t.cpp" solver/cleanroom/tari_c29_cleanroom.cpp
    done
    echo "  run $OUT/cleanroom_test (golden KAT)"
    "$OUT/cleanroom_test"
}

# Default (no args): the full ship set (fatbin + every per-arch tuned binary),
# exactly what release.yml builds and packages. Source-build users get the same
# artifacts as download-and-run users; edgecase auto-selects the per-arch one
# at startup when the rig is single-arch (src/config.rs auto_select_arch).
if [ $# -eq 0 ]; then
    read -r -a ARCHS <<< "$FATBIN_ARCHS"
    build_fatbin "${ARCHS[@]}"
    build_per_arch "${ARCHS[@]}"
    exit 0
fi

case "$1" in
    fatbin)
        if [ $# -gt 1 ]; then
            IFS=',' read -r -a ARCHS <<< "${2// /}"
        else
            read -r -a ARCHS <<< "$FATBIN_ARCHS"
        fi
        build_fatbin "${ARCHS[@]}"
        ;;
    all)
        # One separate binary per arch (classic layout, bin/c29_solver_sm_XX).
        if [ $# -gt 1 ]; then
            IFS=',' read -r -a ARCHS <<< "${2// /}"
        else
            read -r -a ARCHS <<< "$FATBIN_ARCHS"
        fi
        build_per_arch "${ARCHS[@]}"
        ;;
    hip)
        # AMD/HIP per-gfx build: ./build.sh hip gfx1100 -> bin/c29_solver_gfx1100.
        [ $# -ge 2 ] || { echo "usage: ./build.sh hip <gfx arch, e.g. gfx1100>" >&2; exit 2; }
        OUT="bin/c29_solver_${2}"
        echo "building $OUT (gfx=$2, HIP/ROCm) ..."
        build_one_hip "$OUT" --offload-arch="$2"
        echo "built: $OUT"
        ;;
    tools)
        build_tools
        ;;
    *)
        # Single-arch build (classic path).
        OUT="bin/c29_solver_${1}"
        echo "building $OUT (arch=$1) ..."
        build_one "$OUT" -arch="$1"
        echo "built: $OUT"
        ;;
esac
