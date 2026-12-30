#!/bin/sh
# Build the oracle-pool verify CLI (clean-room oracle wrapper).
# Run from the repo root (or tools/oracle_pool): paths are resolved so both work.
set -e
cd "$(dirname "$0")/../.."   # repo root

g++ -O3 -fopenmp \
    -I solver/cleanroom -I solver \
    tools/oracle_pool/verify_oracle.cpp \
    solver/cleanroom/tari_c29_cleanroom.cpp \
    -o tools/oracle_pool/verify_oracle

echo "built tools/oracle_pool/verify_oracle"
