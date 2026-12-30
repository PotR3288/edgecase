#!/usr/bin/env python3
"""Render THIRD_PARTY_NOTICES.md from `cargo about --format json` output.

Usage: gen_notices.py <licenses.json> <output.md> [appendix.md]

Crates come from the resolved dependency graph. Components that are not crates
(vendored protos, reproduced upstream routines, the CUDA runtime the user
installs, the system libstdc++/glibc) are maintained by hand in the appendix
file and appended verbatim.
"""
import json
import os
import re
import sys
from collections import OrderedDict

LICENSE_ORDER = [
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "0BSD",
    "WTFPL",
    "Unicode-3.0",
    "CDLA-Permissive-2.0",
]
ID_NAMES = {
    "Apache-2.0": "Apache License 2.0",
    "MIT": "MIT License",
    "BSD-3-Clause": 'BSD 3-Clause "New" or "Revised" License',
    "BSD-2-Clause": 'BSD 2-Clause "Simplified" License',
    "ISC": "ISC License",
    "0BSD": "Zero-Clause BSD",
    "WTFPL": "Do What The F*ck You Want To Public License",
    "Unicode-3.0": "Unicode License v3",
    "CDLA-Permissive-2.0": "Community Data License Agreement - Permissive - Version 2.0",
}
# Licenses with one canonical text; per-crate copies differ only in whitespace,
# so the text is printed once and the covered crates are listed.
CANONICAL = {"Apache-2.0", "Unicode-3.0", "CDLA-Permissive-2.0", "0BSD", "WTFPL"}


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: gen_notices.py <licenses.json> <output.md> [appendix.md]")
    json_path, out_path = sys.argv[1], sys.argv[2]
    appendix_path = sys.argv[3] if len(sys.argv) > 3 else None

    d = json.load(open(json_path))
    crates = sorted(d["crates"], key=lambda c: c["package"]["name"].lower())

    lines = []
    w = lines.append

    w("# Third-Party Notices: edgecase")
    w("")
    w("edgecase is distributed under the BSD 3-Clause License (see `LICENSE`,")
    w("Copyright (c) 2026 PotR3288).")
    w("")
    w("This file lists the third-party components in the binaries and reproduces the")
    w("license text for each. Versions are the ones resolved in `Cargo.lock` for this")
    w("release. Regenerate the crate sections with `scripts/gen-notices.sh` after any")
    w("dependency change; the non-crate components at the end are maintained by hand.")
    w("")

    w("## Components")
    w("")
    w("Every crate in the resolved dependency graph, including build-time only crates.")
    w("")
    w("| Component | Version | License |")
    w("|---|---|---|")
    for c in crates:
        p = c["package"]
        lic = c.get("license") or p.get("license") or "see crate"
        w("| `%s` | %s | %s |" % (p["name"], p["version"], lic))
    w("")

    w("## License texts")
    w("")
    w("Where a crate offers a choice of licenses, the permissive option is elected and")
    w("the alternative text is not reproduced. No crate in this graph is GPL, AGPL,")
    w("MPL or SSPL licensed.")
    w("")
    w("Where several crates ship the same license with different copyright lines, each")
    w("distinct text is reproduced and the crates it covers are named.")
    w("")

    by_id = OrderedDict((i, []) for i in LICENSE_ORDER)
    for e in d["licenses"]:
        by_id.setdefault(e["id"], []).append(e)
    overview = {o["id"]: o for o in d["overview"]}

    for lid, entries in by_id.items():
        if not entries:
            continue
        w("### " + ID_NAMES.get(lid, lid) + " (`%s`)" % lid)
        w("")
        names = sorted({u["crate"]["name"] for e in entries for u in e.get("used_by", [])})
        if lid in CANONICAL:
            w("Applies to: " + ", ".join("`%s`" % n for n in names))
            w("")
            w("```text")
            w(overview[lid]["text"].strip("\n"))
            w("```")
            w("")
            continue
        variants = OrderedDict()
        for e in entries:
            key = norm(e["text"])
            variants.setdefault(key, {"text": e["text"].strip("\n"), "crates": set()})
            for u in e.get("used_by", []):
                variants[key]["crates"].add(u["crate"]["name"])
        for idx, v in enumerate(variants.values(), 1):
            if len(variants) > 1:
                w("**Text %d of %d** — %s" % (idx, len(variants), ", ".join("`%s`" % n for n in sorted(v["crates"]))))
                w("")
            w("```text")
            w(v["text"])
            w("```")
            w("")

    if appendix_path and os.path.exists(appendix_path):
        w(open(appendix_path, encoding="utf-8").read().strip())
        w("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).replace("\n\n\n", "\n\n") + "\n")
    print("wrote %s (%d lines)" % (out_path, len(lines)))


if __name__ == "__main__":
    main()
