#!/usr/bin/env python3
"""Regenerate the "Complete inventory" table in solver/FLAGS.md from source.

The curated table above it is hand-maintained (semantics); this table is
MACHINE-extracted (flag -> every getenv/env_set read site) so the two cannot
drift apart silently.

    python3 scripts/flags_ledger.py            # check: report drift, exit 1
    python3 scripts/flags_ledger.py --update   # rewrite the table in place

The "Default (unset)" column is human judgement and is PRESERVED from the
existing table: a flag that is new in the source gets a `?` default and is
listed in the report so the author fills it in. Sites are always rewritten.
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "solver", "FLAGS.md")
SRC_DIRS = (os.path.join(ROOT, "solver"), os.path.join(ROOT, "src"))
# standard/OS variables, not product knobs
NOISE = {"HOME", "USERPROFILE", "NO_COLOR", "RUST_LOG", "PATH", "TMPDIR", "TERM", "PWD",
       # process plumbing in src/work.rs (ROCm child launch), not a product knob
       "LD_LIBRARY_PATH"}
EXTS = (".cu", ".cuh", ".h", ".hpp", ".cpp", ".c", ".rs")
SYM = re.compile(r'(?:getenv|env_set)\s*\(\s*"([A-Za-z0-9_]+)"')
RS_SYM = re.compile(r'env::var(?:_os)?\s*\(\s*"([A-Za-z0-9_]+)"')
ROW = re.compile(r'^\| `([A-Za-z0-9_]+)` \| ([^|]*) \| ([^|]*) \| *$')
HDR = "## Complete inventory"
END = "\n## "


def sites():
    found = {}
    for SRC_DIR in SRC_DIRS:
        for dirpath, dirnames, filenames in os.walk(SRC_DIR):
            dirnames[:] = sorted(d for d in dirnames if d not in (".git", "build", "target"))
            for fn in sorted(filenames):
                if not fn.endswith(EXTS):
                    continue
                path = os.path.join(dirpath, fn)
                # solver files keep a solver-relative form; host
                # files are prefixed so a bare `verify.rs:684` stays unambiguous.
                rel = (os.path.relpath(path, SRC_DIR) if os.path.basename(SRC_DIR) == "solver"
                       else os.path.relpath(path, ROOT))
                with open(path, encoding="utf-8", errors="replace") as fh:
                    for n, line in enumerate(fh, 1):
                        for m in SYM.finditer(line):
                            if m.group(1) not in NOISE:
                                found.setdefault(m.group(1), []).append(f"{rel}:{n}")
                        for m in RS_SYM.finditer(line):
                            if m.group(1) not in NOISE:
                                found.setdefault(m.group(1), []).append(f"{rel}:{n}")
    return found


def parse_doc(text):
    start = text.index(HDR)
    # anchor on the table header, not the heading: the intro paragraph between
    # them is hand-written prose and must survive a --update.
    body_start = text.index("| Flag | Default (unset) | Read site(s) |", start)
    end = text.find(END, body_start)
    if end < 0:
        end = len(text)
    block = text[body_start:end]
    defaults, order = {}, []
    for line in block.splitlines():
        m = ROW.match(line)
        if m:
            name, default = m.group(1), m.group(2).strip()
            defaults[name] = default
            order.append(name)
    return defaults, order, body_start, end


def render(found, defaults, order):
    names = [n for n in order if n in found]
    names += sorted(n for n in found if n not in defaults)
    # No leading blank line: the prose above the table already ends with the
    # separator, and a leading "" here added one more on every --update.
    out = ["| Flag | Default (unset) | Read site(s) |",
           "|------|-----------------|--------------|"]
    for n in names:
        out.append(f"| `{n}` | {defaults.get(n, '?')} | {'; '.join(sorted(set(found[n]), key=lambda s: (s.split(':')[0], int(s.split(':')[1]))))} |")
    out.append("")
    return names, "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="rewrite the table in place")
    args = ap.parse_args()

    with open(DOC, encoding="utf-8") as fh:
        text = fh.read()
    found = sites()
    defaults, order, body_start, end = parse_doc(text)
    names, table = render(found, defaults, order)

    missing = sorted(set(found) - set(defaults))
    phantom = sorted(set(defaults) - set(found))
    unknown_def = [n for n in missing]
    print(f"source flags: {len(found)}   table rows: {len(defaults)}")
    if missing:
        print("in source, not in table:", ", ".join(missing))
    if phantom:
        print("in table, not in source:", ", ".join(phantom))
    if unknown_def:
        print("NEEDS A HUMAN DEFAULT:", ", ".join(unknown_def))

    # current table text, for a precise drift report
    cur = text[body_start:end]
    cur_rows = {m.group(1): m.group(3).strip() for m in map(ROW.match, cur.splitlines()) if m}
    stale = [n for n in names if n in cur_rows and cur_rows[n] != "; ".join(sorted(set(found[n]), key=lambda s: (s.split(':')[0], int(s.split(':')[1]))))]
    if stale:
        print(f"rows with drifted site lists: {len(stale)}  -> {', '.join(stale)}")

    if args.update:
        new = text[:body_start] + table + text[end:]
        with open(DOC, "w", encoding="utf-8") as fh:
            fh.write(new)
        print("updated", os.path.relpath(DOC, ROOT))
        return 0

    return 1 if (missing or phantom or stale) else 0


if __name__ == "__main__":
    sys.exit(main())
