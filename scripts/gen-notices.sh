#!/usr/bin/env bash
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause
# Regenerate the crate sections of THIRD_PARTY_NOTICES.md from the resolved
# dependency graph. The non-crate appendix is packaging/notices-appendix.md and
# is maintained by hand.
#
#   ./scripts/gen-notices.sh
#
# Requires cargo-about with its CLI feature:
#   cargo install cargo-about --locked --features cli
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo-about >/dev/null 2>&1 || {
    echo "ERROR: cargo-about not found. Install it with:" >&2
    echo "  cargo install cargo-about --locked --features cli" >&2
    exit 1
}
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required." >&2; exit 1; }

# cargo-about reads licence files from the local registry/checkout copies.
cargo fetch --locked >/dev/null

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

cargo about generate --format json --locked -o "$tmp/licenses.json"
python3 scripts/gen_notices.py "$tmp/licenses.json" THIRD_PARTY_NOTICES.md packaging/notices-appendix.md
