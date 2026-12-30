#!/usr/bin/env bash
# =============================================================================
# Fail on new mutable device globals in the solver sources.
#
# Allowed __constant__ definitions:
#   - p81/p81_recovery.cu   static __constant__ u64 p81_recovery[RECOVERY_SLOTS]
#         Per-recovery-job constant; written only via the
#         p81_recovery_set_async host helper on the owning worker stream,
#         single-flight under C29_CONTEXTS=2 by construction. Documented at
#         that TU.
#
# Flags:
#   (1) any file-scope __device__ VARIABLE definition (functions excluded,
#       the codebase's device functions carry __forceinline__/(__ signatures);
#   (2) any __managed__ definition;
#   (3) any __constant__ definition outside the allowlist above.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

FILES=$(ls solver/*.cu solver/*.h solver/p81/*.cu solver/p81/*.h 2>/dev/null)
fail=0

# (1) file-scope __device__ variable definitions: a __device__ line without a
# '(' is a variable (or an extern prototype without parens, also flaggable).
# Comment lines are ignored.
while IFS= read -r line; do
    [ -z "$line" ] && continue
    echo "FAIL: __device__ variable definition: $line"
    fail=1
done < <(grep -nE '(^|[^_a-zA-Z])__device__' $FILES 2>/dev/null \
         | grep -v '__forceinline__' \
         | grep -v '__host__ __device__' \
         | grep -v '(' \
         | grep -vE ':[0-9]+:\s*(//|\*|#)')

# (2) managed memory: never allowed in the solver.
while IFS= read -r line; do
    [ -z "$line" ] && continue
    echo "FAIL: __managed__ definition: $line"
    fail=1
done < <(grep -nE '__managed__' $FILES 2>/dev/null)

# (3) __constant__ allowlist.
ALLOWED='
solver/p81/p81_recovery.cu:static __constant__ u64 p81_recovery[RECOVERY_SLOTS];
'
while IFS= read -r line; do
    [ -z "$line" ] && continue
    file=$(echo "$line" | cut -d: -f1)
    text=$(echo "$line" | cut -d: -f2- | sed 's/^[0-9]*://' | sed 's/^\s*//' | sed 's/\s*$//')
    norm="$file:$text"
    norm=$(echo "$norm" | sed 's/\t/ /g' | sed 's/  */ /g')
    matched=0
    while IFS= read -r a; do
        [ -z "$a" ] && continue
        a_norm=$(echo "$a" | sed 's/\t/ /g' | sed 's/  */ /g')
        if [ "$norm" = "$a_norm" ]; then matched=1; break; fi
    done <<< "$ALLOWED"
    if [ "$matched" != "1" ]; then
        echo "FAIL: __constant__ outside allowlist: $line"
        fail=1
    fi
done < <(grep -nE '__constant__' $FILES 2>/dev/null | grep -vE ':[0-9]+:\s*(//|\*|#)')

if [ "$fail" != "0" ]; then
    echo "check_no_globals: FAIL; a mutable __constant__ global was added"
    exit 1
fi
echo "check_no_globals: PASS (no new mutable device globals)"
