#!/usr/bin/env bash
# edgecase installer: run from inside an extracted release tarball:
#   tar xzf edgecase-vX.Y.Z-linux-x86_64.tar.gz && cd edgecase-vX.Y.Z-linux-x86_64
#   ./install.sh
#
# What it does (and nothing else):
#   1. checks the platform + runtime dependencies, with per-distro fix hints;
#   2. copies edgecase + bin/c29_solver into $PREFIX (default: ~/edgecase);
#   3. copies config-sample.toml next to the binaries as a reference; it is not
#      installed as config.toml, which the wizard writes (a pre-seeded file
#      makes `--wizard` refuse to run and leaves the miner with a config no
#      pool can use);
#   4. links `edgecase` into ~/.local/bin when that directory is on PATH.
#
# Uninstall: rm -rf ~/edgecase (your config lives in $PREFIX/config.toml).
set -euo pipefail

PREFIX="${EDGE_CASE_PREFIX:-$HOME/edgecase}"
SRC="$(cd "$(dirname "$0")" && pwd)"

fail() { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }

# ── Platform checks ─────────────────────────────────────────────────────────
[ "$(uname -s)" = "Linux" ] || fail "edgecase is a Linux miner (got $(uname -s))"
ARCH="$(uname -m)"
[ "$ARCH" = "x86_64" ] || fail "this tarball is for x86_64 (your machine reports $ARCH)"

# The CUDA solver links libstdc++ dynamically; the host binary does not.
# (No grep -q: under `set -o pipefail`, -q's early exit can SIGPIPE ldconfig.)
if ! ldconfig -p 2>/dev/null | grep -F 'libstdc++.so.6' >/dev/null; then
    case "$(command -v apt-get >/dev/null && echo apt || command -v dnf >/dev/null && echo dnf || command -v pacman >/dev/null && echo pacman)" in
        apt)    fail "libstdc++6 not found; install it: sudo apt-get install libstdc++6" ;;
        dnf)    fail "libstdc++ not found; install it: sudo dnf install libstdc++" ;;
        pacman) fail "libcxxabi/libstdc++ not found; install it: sudo pacman -S libstdc++" ;;
        *)      fail "libstdc++.so.6 not found in the linker cache; install your distro's libstdc++ package" ;;
    esac
fi

# Both binaries in this package are built with a pinned glibc 2.28 floor
# (host: cargo-zigbuild .2.28, solver: CUDA 12.8 UBI8 container). Anything
# older glibc-wise is not covered; verify the dynamic loader can version.
GLIBC_OK="$(ldd --version 2>/dev/null | head -1 | grep -o '[0-9]*\.[0-9]*$' || true)"
if [ -n "$GLIBC_OK" ]; then
    if ! awk 'BEGIN{exit !(ARGV[1] >= ARGV[2])}' "$GLIBC_OK" 2.28; then
        fail "glibc >= 2.28 required (this system reports $GLIBC_OK). Upgrade the distro, or build from source: cargo build --release && ./build.sh fatbin"
    fi
    echo "glibc floor check: $GLIBC_OK >= 2.28 OK"
else
    warn "could not determine glibc version from 'ldd --version'; proceeding anyway."
fi

# The NVIDIA driver is needed at RUN time, not install time; warn only.
if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi not found; the CUDA solver will need an NVIDIA driver before mining."
elif ! nvidia-smi -L >/dev/null 2>&1; then
    warn "nvidia-smi is present but could not enumerate GPUs (driver problem?)."
else
    echo "GPUs detected:"
    nvidia-smi -L | sed 's/^/  /'
fi

# ── Install files ───────────────────────────────────────────────────────────
[ -f "$SRC/edgecase" ] || fail "'$SRC/edgecase' not found; run install.sh from inside the extracted tarball"
[ -x "$SRC/bin/c29_solver" ] || fail "'$SRC/bin/c29_solver' missing or not executable"

mkdir -p "$PREFIX/bin"
install -m 755 "$SRC/edgecase"      "$PREFIX/edgecase"
install -m 755 "$SRC/bin/c29_solver" "$PREFIX/bin/c29_solver"

# Per-arch solvers sit beside the fatbin and are selected by compute capability
# (c29_solver_sm_XX) or gfx target (c29_solver_gfxNNNN); copy whichever the
# tarball carries. The AMD ones are provisional (see docs/supported-gpus.md).
for f in "$SRC"/bin/c29_solver_sm_* "$SRC"/bin/c29_solver_gfx*; do
    [ -x "$f" ] && install -m 755 "$f" "$PREFIX/bin/"
done

# Copy the commented sample alongside the binaries as a reference. It is not
# installed as config.toml: the wizard writes that, and a pre-seeded file
# would make `--wizard` refuse to run ("already exists") and leave the miner
# with a config no pool can use. An existing config.toml is never touched.
install -m 644 "$SRC/config-sample.toml" "$PREFIX/config-sample.toml"

# Attribution that must accompany the binaries (BSD-3-Clause and
# Apache-2.0). The tarball always carries both, so a missing one is an
# error rather than a silent install without them.
for f in LICENSE THIRD_PARTY_NOTICES.md; do
    [ -f "$SRC/$f" ] || fail "'$SRC/$f' missing from the tarball; refusing to install without it"
    install -m 644 "$SRC/$f" "$PREFIX/$f"
done

# Convenience link so `edgecase` works from any directory.
LOCAL_BIN="$HOME/.local/bin"
if [ -d "$LOCAL_BIN" ] && case ":$PATH:" in *":$LOCAL_BIN:"*) true;; *) false;; esac; then
    ln -sf "$PREFIX/edgecase" "$LOCAL_BIN/edgecase"
    echo "linked: $LOCAL_BIN/edgecase -> $PREFIX/edgecase"
fi

echo
echo "Installed to $PREFIX. Next steps:"
echo "  1. cd $PREFIX && ./edgecase --wizard   # asks pool/node + wallet, writes config.toml here"
echo "  2. ./edgecase --check                  # verify driver, GPUs, solver and endpoint are ready"
echo "  3. ./edgecase                          # mine (first start offers an ntrims benchmark; --bench forces it any time)"
echo "     Prefer to edit a file? cp config-sample.toml config.toml and set wallet_address."
echo "     Logs land in $PREFIX/logs/miner.log."
