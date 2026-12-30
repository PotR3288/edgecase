#!/bin/bash
# build_p74.sh: build the p74 clean-room trim engine (sm_86 first target).
# Standalone: does not touch the main build.sh. Run from anywhere:
#   bash p74/build_p74.sh [--arch sm_86|sm_89|sm_120]
# Produces ../../bin/p74_engine (relative to solver/).
set -uo pipefail
cd "$(dirname "$0")/.."   # -> solver/

ARCH="${1:-sm_86}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
mkdir -p ../bin

echo "[build-p74] arch=$ARCH nvcc=$($NVCC --version | tail -1)"
$NVCC -O3 -std=c++17 -arch=$ARCH \
    -I. \
    -o ../bin/p74_engine \
    p74/p74_engine.cu \
    cleanroom/tari_c29_cleanroom.cpp \
    2>&1 | tee p74/build_p74.log
rc=${PIPESTATUS[0]}
echo "[build-p74] nvcc exit=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[build-p74] FAIL (see p74/build_p74.log)"
    exit $rc
fi
if ! file ../bin/p74_engine | grep -q "ELF"; then
    echo "[build-p74] FAIL (no ELF binary produced)"
    exit 1
fi
echo "[build-p74] OK"
file ../bin/p74_engine | sed 's/^/[build-p74] /'
