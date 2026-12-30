#!/usr/bin/env bash
# edgecase bootstrap: one-liner installer. Run directly from the web:
#
#   curl -fsSL https://raw.githubusercontent.com/PotR3288/edgecase/main/packaging/bootstrap.sh | bash
#
# What it does (and nothing else):
#   1. verifies the platform (Linux x86_64, glibc >= 2.28);
#   2. downloads the LATEST release tarball from GitHub Releases;
#   3. verifies the published SHA256SUMS checksum;
#   4. extracts it and runs the tarball's own install.sh (platform checks,
#      seed-once config, ~/.local/bin link);
#   5. prints the --wizard / --check next steps.
#
# edgecase is BSD-3-Clause; the tarball ships its LICENSE, and this repository
# is the complete source (see THIRD_PARTY_NOTICES.md). Piping curl to bash is
# trust-on-first-use for anything; the checksum step only proves the download
# matches the release the GitHub API named, not that the release itself is
# honest. Pin a version instead by setting EDGE_CASE_VERSION:
#   EDGE_CASE_VERSION=v0.2.1 bash bootstrap.sh
set -euo pipefail

REPO="${EDGE_CASE_REPO:-PotR3288/edgecase}"
VERSION="${EDGE_CASE_VERSION:-latest}"

fail() { echo "ERROR: $*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] || fail "edgecase is a Linux miner (got $(uname -s))"
ARCH="$(uname -m)"
[ "$ARCH" = "x86_64" ] || fail "no prebuilt binary for $ARCH; build from source (see README §Build)"
command -v curl >/dev/null 2>&1 || fail "curl is required (install it, then re-run)"

GLIBC_OK="$(ldd --version 2>/dev/null | head -1 | grep -o '[0-9]*\.[0-9]*$' || true)"
if [ -n "$GLIBC_OK" ]; then
    awk 'BEGIN{exit !(ARGV[1] >= ARGV[2])}' "$GLIBC_OK" 2.28 \
        || fail "glibc >= 2.28 required (this system reports $GLIBC_OK). Upgrade the distro, or build from source."
fi

# ── Resolve the release to download ─────────────────────────────────────────
API="https://api.github.com/repos/$REPO/releases"
if [ "$VERSION" = "latest" ]; then
    META="$(curl -fsSL "$API/latest")" || fail "cannot reach GitHub Releases; check your connection"
else
    META="$(curl -fsSL "$API/tags/$VERSION")" || fail "release $VERSION not found in $REPO"
fi
TAG="$(printf '%s' "$META" | grep -o '"tag_name": *"[^"]*"' | head -1 | sed 's/.*"\(.*\)"$/\1/')"
[ -n "$TAG" ] || fail "could not parse the release tag from the GitHub API response"

URL="https://github.com/$REPO/releases/download/$TAG/edgecase-$TAG-linux-x86_64.tar.gz"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "Downloading edgecase $TAG ..."
curl -fsSL -o "$TMP/edgecase.tar.gz" "$URL" || fail "download failed: $URL"

# ── Checksum verification (SHA256SUMS: "<hash>  <tarball name>") ────────────
SHA_URL="https://github.com/$REPO/releases/download/$TAG/SHA256SUMS"
if curl -fsSL -o "$TMP/SHA256SUMS" "$SHA_URL"; then
    TARBALL_NAME="edgecase-$TAG-linux-x86_64.tar.gz"
    EXPECTED="$(grep "$TARBALL_NAME" "$TMP/SHA256SUMS" | awk '{print $1}')"
    [ -n "$EXPECTED" ] || fail "SHA256SUMS does not list $TARBALL_NAME"
    ACTUAL="$(sha256sum "$TMP/edgecase.tar.gz" | awk '{print $1}')"
    [ "$EXPECTED" = "$ACTUAL" ] || fail "checksum mismatch (expected $EXPECTED, got $ACTUAL); do not install this download"
    echo "checksum verified: $ACTUAL"
else
    fail "no SHA256SUMS published for $TAG; refusing to install unverified binaries"
fi

# ── Extract + run the tarball's own installer ───────────────────────────────
tar xzf "$TMP/edgecase.tar.gz" -C "$TMP"
DIR="$(find "$TMP" -maxdepth 1 -type d -name 'edgecase-*' | head -1)"
[ -n "$DIR" ] || DIR="$TMP"
"$DIR/install.sh"
