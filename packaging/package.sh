#!/usr/bin/env bash
# Assemble a public release tarball for edgecase (Linux x86_64).
#
# Usage:
#   ./packaging/package.sh            # uses target/release/edgecase + bin/c29_solver
#   EDGE_CASE_SOLVER=/path/to/solver ./packaging/package.sh   # override solver source
#
# Prerequisites (build first, see README):
#   cargo build --release             # -> target/release/edgecase
#   ./build.sh fatbin                 # -> bin/c29_solver  (sm_86+sm_89+sm_120 + PTX)
#   ./build.sh hip gfx1100 && ./build.sh hip gfx1101
#                                     # -> bin/c29_solver_gfx1100/_gfx1101 (AMD, provisional)
#
# Output: dist/edgecase-v<VERSION>-linux-x86_64.tar.gz (+ .sha256, SHA256SUMS).
set -euo pipefail
cd "$(dirname "$0")/.."

HOST_BIN="target/release/edgecase"
SOLVER="${EDGE_CASE_SOLVER:-bin/c29_solver}"
VERSION="$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)"
DIST="dist"
STAGE="$DIST/edgecase-v${VERSION}-linux-x86_64"

[ -x "$HOST_BIN" ] || { echo "ERROR: $HOST_BIN not found; run 'cargo build --release' first." >&2; exit 1; }
[ -x "$SOLVER" ]   || { echo "ERROR: solver '$SOLVER' not found or not executable; run './build.sh fatbin' first (or set EDGE_CASE_SOLVER)." >&2; exit 1; }

# The shipped solver must be the multi-arch fatbin, not a single-arch build.
if cuobjdump --list-elf "$SOLVER" 2>/dev/null | grep -q "sm_86\|sm_89\|sm_120"; then
    echo "solver arches: $(cuobjdump --list-elf "$SOLVER" | tr '\n' ' ')"
else
    echo "WARNING: '$SOLVER' does not look like the multi-arch fatbin (no sm_86/89/120 ELF sections)." >&2
    echo "         Build it with './build.sh fatbin', or confirm this is intentional." >&2
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/bin"
install -m 755 "$HOST_BIN"      "$STAGE/edgecase"
install -m 755 "$SOLVER"        "$STAGE/bin/c29_solver"
# Per-arch tuned builds (build.sh sm_XX): carry arch-specific flags the fatbin
# cannot express; edgecase auto-selects one matching the GPU's compute
# capability at startup (falls back to the fatbin when absent).
# bin/ also collects hand-made backups (c29_solver_sm_86.base, _stage, .bak); ship
# only names that are exactly c29_solver_sm_<digits>.
for f in bin/c29_solver_sm_*; do
    [ -e "$f" ] || continue
    printf '%s' "${f##*/}" | grep -Eq '^c29_solver_sm_[0-9]+$' || continue
    install -m 755 "$f" "$STAGE/bin/"
done
# AMD (HIP) per-gfx builds: ./build.sh hip gfx<NNNN> -> bin/c29_solver_gfx<NNNN>.
# Provisional: shipped as-is for early testing, with no AMD-specific tuning and no
# performance claim. edgecase selects one by the card's gfx target (rocminfo) when it
# sits beside the fatbin. EDGE_CASE_AMD_GFX overrides the list ("" to skip) and
# EDGE_CASE_REQUIRE_AMD=1 makes a missing binary a packaging error.
AMD_GFX="${EDGE_CASE_AMD_GFX-gfx1100 gfx1101}"
for g in $AMD_GFX; do
    f="bin/c29_solver_$g"
    printf '%s' "$g" | grep -Eq '^gfx[0-9a-z]+$' || { echo "NOTE: ignoring bogus AMD target '$g'." >&2; continue; }
    if [ -x "$f" ]; then
        install -m 755 "$f" "$STAGE/bin/"
    elif [ "${EDGE_CASE_REQUIRE_AMD:-0}" = "1" ]; then
        echo "ERROR: AMD binary '$f' missing; build it with './build.sh hip $g'." >&2
        exit 1
    else
        echo "NOTE: no AMD binary for $g (build with './build.sh hip $g'); not packaged." >&2
    fi
done
install -m 644 config-sample.toml "$STAGE/config-sample.toml"
install -m 755 packaging/install.sh "$STAGE/install.sh"
# A tarball assembled without the real license file would ship the wrong terms
# for a BSD-3-Clause product, so this is a hard stop rather than a stub.
[ -f LICENSE ] || { echo "ERROR: LICENSE missing at repo root; refusing to package." >&2; exit 1; }
install -m 644 LICENSE "$STAGE/LICENSE"
install -m 644 THIRD_PARTY_NOTICES.md "$STAGE/THIRD_PARTY_NOTICES.md"
install -m 644 README.md "$STAGE/README.md"
echo "v${VERSION}" > "$STAGE/VERSION"

# Strip debug info from the host binary (the solver is already release-built).
if command -v strip >/dev/null; then
    cp "$HOST_BIN" "$STAGE/.edgecase.strip-tmp" && strip --strip-unneeded "$STAGE/.edgecase.strip-tmp" \
        && mv "$STAGE/.edgecase.strip-tmp" "$STAGE/edgecase" || rm -f "$STAGE/.edgecase.strip-tmp"
fi

cd "$DIST"
tar czf "edgecase-v${VERSION}-linux-x86_64.tar.gz" "$(basename "$STAGE")"
sha256sum "edgecase-v${VERSION}-linux-x86_64.tar.gz" > SHA256SUMS
cd ..

echo
echo "Packaged: $DIST/edgecase-v${VERSION}-linux-x86_64.tar.gz"
ls -lh "$DIST"/edgecase-v${VERSION}* 2>/dev/null | sed 's/^/  /'
cat "$DIST/SHA256SUMS" 2>/dev/null | sed 's/^/  sha256: /'
