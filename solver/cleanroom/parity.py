#!/usr/bin/env python3
# parity.py: Phase 4 differential parity harness, clean-room C29 oracle vs
# the GPL oracle, strictly as a black box.
#
#   1. Builds both oracles as standalone dump tools (old in /tmp/oldoracle,
#      new in /tmp/neworacle; build artifacts are never committed).
#   2. Runs >= 100k seeded-random differential cases through both tools via a
#      line-based batch protocol: derive_keys, edge (u,v), difficulty, verify
#      rc + check difficulty.
#   3. Generates real 42-cycles with the new oracle itself (cyclefind.cpp over
#      full 2^29-edge graphs) and adds: valid-proof cases, mutated-proof
#      cases, and same-keyset multi-cycle combos (xor-zero adversarial inputs
#      that exercise the DEAD_END / BRANCH / SHORT verify paths).
#   4. Asserts bit-exact agreement; prints corpus size and mismatch count.
#
# Usage:
#   python3 solver/cleanroom/parity.py                # fuzz + any existing corpus
#   python3 solver/cleanroom/parity.py --find-cycles  # run the cycle search first
#
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause
import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLEANROOM = os.path.join(REPO, "solver", "cleanroom")
SOLVER = os.path.join(REPO, "solver")
OLD_DIR = "/tmp/oldoracle"
NEW_DIR = "/tmp/neworacle"
PARITY_DIR = "/tmp/parity"
CYCLES_FILE = os.path.join(PARITY_DIR, "allcycles.txt")
PROOFSIZE = 42
EDGEMAX = 1 << 29

# ---------------------------------------------------------------------------
# Old-oracle dump wrapper: scratch-only, never committed to the repo. It links
# the retired GPL oracle TU (black-box, no longer in the tree) and speaks the
# same batch protocol as the new dump_tool.cpp. This file contains no oracle
# code; it is a thin main() around the frozen public interface.
# ---------------------------------------------------------------------------
OLD_DUMP_C = r'''
// GPL scratch dump tool for differential testing ONLY. Never commit.
// Batch protocol on stdin (one command per line, one result line each):
//   K <nonce16hex> <hash64hex>        -> k0 k1 k2 k3
//   E <k0> <k1> <k2> <k3> <i_dec>     -> u v
//   V <nonce16hex> <hash64hex> <e0,e1,...,e41> -> rc check_difficulty
//   D <packed306hex>                  -> difficulty
#include "oracle_tari_c29.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <inttypes.h>

static int hexval(char c){ if(c>='0'&&c<='9')return c-'0'; if(c>='a'&&c<='f')return c-'a'+10; if(c>='A'&&c<='F')return c-'A'+10; return -1; }
static size_t unhex(const char*s, unsigned char*out, size_t max){ size_t n=0; while(s[0]&&s[1]&&n<max){ int hi=hexval(*s++); int lo=hexval(*s++); if(hi<0||lo<0) break; out[n++]=(unsigned char)(hi*16+lo);} return n; }

static void do_keys(const char*nonce_hex,const char*hash_hex){
    uint64_t nonce = strtoull(nonce_hex,NULL,16);
    unsigned char hash[32];
    if(unhex(hash_hex,hash,32)!=32){ printf("ERR\n"); return; }
    tari_siphash_keys k; tari_c29_derive_keys(nonce,hash,&k);
    printf("%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64 "\n",k.k0,k.k1,k.k2,k.k3);
}
static void do_edge(const char*a,const char*b,const char*c,const char*d,const char*e){
    tari_siphash_keys k;
    k.k0=strtoull(a,NULL,16); k.k1=strtoull(b,NULL,16); k.k2=strtoull(c,NULL,16); k.k3=strtoull(d,NULL,16);
    uint32_t i=(uint32_t)strtoul(e,NULL,10),u,v;
    tari_c29_edge(&k,i,&u,&v);
    printf("%u %u\n",u,v);
}
static int parse_edges(const char*csv, uint32_t*edges){
    int n=0; const char*p=csv;
    while(n<42){ char*end; unsigned long v=strtoul(p,&end,10); if(end==p) break; edges[n++]=(uint32_t)v; p=end; if(*p==',')p++; }
    return n;
}
static void do_verify(const char*nonce_hex,const char*hash_hex,const char*csv){
    uint64_t nonce=strtoull(nonce_hex,NULL,16);
    unsigned char hash[32]; uint32_t edges[42];
    if(unhex(hash_hex,hash,32)!=32||parse_edges(csv,edges)!=42){ printf("ERR\n"); return; }
    int rc=tari_c29_verify(nonce,hash,edges);
    uint64_t diff=tari_c29_check(nonce,hash,edges);
    printf("%d %" PRIu64 "\n",rc,diff);
}
static void do_diff(const char*hex){
    unsigned char packed[153];
    if(unhex(hex,packed,153)!=153){ printf("ERR\n"); return; }
    printf("%" PRIu64 "\n", tari_c29_difficulty(packed));
}
int main(void){
    char line[8192];
    while(fgets(line,sizeof line,stdin)){
        char*sp=strchr(line,'\n'); if(sp)*sp=0;
        char*tok[8]={0}; int nt=0; char*t=strtok(line," \t");
        while(t&&nt<8){tok[nt++]=t;t=strtok(NULL," \t");}
        if(nt<2) continue;
        switch(tok[0][0]){
        case 'K': if(nt>=3) do_keys(tok[1],tok[2]); else printf("ERR\n"); break;
        case 'E': if(nt>=6) do_edge(tok[1],tok[2],tok[3],tok[4],tok[5]); else printf("ERR\n"); break;
        case 'V': if(nt>=4) do_verify(tok[1],tok[2],tok[3]); else printf("ERR\n"); break;
        case 'D': do_diff(tok[1]); break;
        default: printf("ERR\n");
        }
    }
    return 0;
}
'''


def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit(f"command failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def build_tools():
    os.makedirs(OLD_DIR, exist_ok=True)
    os.makedirs(NEW_DIR, exist_ok=True)
    os.makedirs(PARITY_DIR, exist_ok=True)
    old_src = os.path.join(OLD_DIR, "dump.c")
    with open(old_src, "w") as f:
        f.write(OLD_DUMP_C)
    sh(f"gcc -O1 -I {SOLVER} -o {OLD_DIR}/dump {old_src} {SOLVER}/oracle_tari_c29.cpp")
    sh(f"g++ -O2 -std=c++17 -I {SOLVER} -o {NEW_DIR}/dump_new "
       f"{CLEANROOM}/dump_tool.cpp {CLEANROOM}/tari_c29_cleanroom.cpp")
    sh(f"g++ -O2 -std=c++17 -I {SOLVER} -o {NEW_DIR}/cyclefind "
       f"{CLEANROOM}/cyclefind.cpp {CLEANROOM}/tari_c29_cleanroom.cpp")
    print("[build] old dump + new dump + cyclefind: OK")


def run_batch(tool, lines, chunk=50000):
    out = []
    for i in range(0, len(lines), chunk):
        part = lines[i:i + chunk]
        r = subprocess.run([tool], input="\n".join(part) + "\n",
                           capture_output=True, text=True)
        res = r.stdout.splitlines()
        if len(res) != len(part):
            sys.exit(f"batch protocol error: {len(part)} lines in, "
                     f"{len(res)} out ({tool})\n{r.stderr[:400]}")
        out.extend(res)
    return out


def pack_bytes(edges):
    buf = bytearray(153)
    for j, e in enumerate(edges):
        for b in range(29):
            if (e >> b) & 1:
                bit = j * 29 + b
                buf[bit >> 3] |= 1 << (bit & 7)
    return bytes(buf)


def gen_fuzz_lines(rng):
    """Seeded fuzz corpus for K/E/D/V through both oracles."""
    keys_lines, edge_lines, diff_lines, verify_lines = [], [], [], []
    specials = [b"\x00" * 32, b"\xff" * 32, bytes(range(32))]
    for _ in range(30000):
        nonce = rng.choice([rng.getrandbits(64), 0, 1, 0xFFFFFFFFFFFFFFFF])
        mh = rng.choice(specials) if rng.random() < 0.1 else bytes(rng.randrange(256) for _ in range(32))
        keys_lines.append(f"K {nonce:016x} {mh.hex()}")
    for _ in range(55000):
        k = [rng.getrandbits(64) for _ in range(4)]
        r = rng.random()
        if r < 0.35:
            i = rng.randrange(128)
        elif r < 0.90:
            i = rng.randrange(EDGEMAX)
        else:
            i = EDGEMAX - 1 - rng.randrange(70)
        edge_lines.append(f"E {k[0]:016x} {k[1]:016x} {k[2]:016x} {k[3]:016x} {i}")
    for _ in range(20000):
        blob = bytearray(rng.randrange(256) for _ in range(153))
        if rng.random() < 0.2:                     # small-hash blobs -> uncapped difficulty
            n = rng.randrange(1, 20)
            for t in range(n):
                blob[t] = 0
        diff_lines.append(f"D {bytes(blob).hex()}")
    for _ in range(5000):
        nonce = rng.getrandbits(64)
        mh = bytes(rng.randrange(256) for _ in range(32))
        if rng.random() < 0.1:
            mh = rng.choice(specials)
        mode = rng.random()
        if mode < 0.35:                            # sorted random ascending
            xs = sorted(rng.randrange(EDGEMAX) for _ in range(42))
            while any(xs[i] == xs[i - 1] for i in range(1, 42)):
                xs = sorted(rng.randrange(EDGEMAX) for _ in range(42))
        elif mode < 0.7:                           # unsorted
            xs = [rng.randrange(EDGEMAX) for _ in range(42)]
        elif mode < 0.85:                          # contains too-big nonces
            xs = sorted(rng.randrange(EDGEMAX) for _ in range(40))
            xs.insert(rng.randrange(41), EDGEMAX + rng.randrange(1000))
            xs.insert(rng.randrange(42), 0xFFFFFFFF if rng.random() < 0.5 else EDGEMAX)
        else:                                      # all sorts of duplicates
            base = rng.randrange(EDGEMAX)
            xs = [base] * 42
        verify_lines.append(f"V {nonce:016x} {mh.hex()} {','.join(map(str, xs))}")
    return {"keys": keys_lines, "edge": edge_lines,
            "diff": diff_lines, "verify": verify_lines}


def load_cycles(path=CYCLES_FILE):
    """Parse cyclefind output: CYCLE <nonce16> <hash64> <len> <edges> <nodes>."""
    cycles = []
    if not os.path.exists(path):
        return cycles
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) not in (5, 6) or p[0] != "CYCLE":
                continue
            if len(p) == 6:                     # clean format: len + edges
                length = int(p[3])
                edges = [int(x) for x in p[4].split(",")]
            else:                               # legacy format: the length
                etok = p[3]                     # was printed without a space
                items = etok.split(",")         # before the edge csv; the
                length = len(items)             # item count IS the length
                lstr = str(length)              # (see cyclefind.cpp history)
                assert items[0].startswith(lstr), etok
                edges = [int(items[0][len(lstr):])] + \
                        [int(x) for x in items[1:]]
            cycles.append({
                "nonce": int(p[1], 16), "hash": bytes.fromhex(p[2]),
                "len": length,
                "edges": sorted(edges),
                "nodes": set(int(x) for x in p[-1].split(",")),
            })
    return cycles


def structural_combos(cycles, rng, limit=200):
    """Same-keyset cycles whose lengths sum to exactly 42.
    Two classes, both xor-zero inputs (each cycle xors to zero) that are NOT a
    single 42-cycle; they exercise the DEAD_END/BRANCH/SHORT walk paths:
      - node-disjoint combos  -> walk closes early (SHORT) or dead-ends
      - node-sharing combos   -> branch nodes (degree > 2)
    """
    by_key = {}
    for c in cycles:
        if c["len"] == 42:
            continue
        by_key.setdefault((c["nonce"], c["hash"]), []).append(c)
    combos = []
    for keyset, cs in by_key.items():
        for mode in ("disjoint", "sharing"):
            found = []

            def search(idx, remaining, acc, nodes, shared):
                if len(found) >= 8:
                    return
                if remaining == 0:
                    if mode == "disjoint" or shared:
                        found.append(list(acc))
                    return
                for t in range(idx, len(cs)):
                    c = cs[t]
                    if c["len"] > remaining:
                        continue
                    overlap = len(c["nodes"] & nodes)
                    if mode == "disjoint" and overlap:
                        continue
                    if mode == "sharing" and overlap != 1:
                        continue       # exactly one shared node (figure-8)
                    search(t + 1, remaining - c["len"], acc + [c],
                           nodes | c["nodes"], shared or overlap > 0)
            search(0, 42, [], set(), False)
            for combo in found:
                edges = sorted(e for c in combo for e in c["edges"])
                combos.append((keyset, edges, mode, len(combo)))
    rng.shuffle(combos)
    return combos[:limit]


# ---------------------------------------------------------------------------
# Delta-pair adversarial crafting. A "delta-pair" is two edges sharing their u
# endpoint: xorU = 0, xorV = va ^ vb = d. Two delta-pairs from different u
# buckets with equal d form a 4-edge xor-zero set (if their v-sets match it is
# a 4-cycle; otherwise two paths -> the verify walk DEAD_ENDs / closes early).
# A u-bucket with >= 4 edges split into two delta-matched pairs gives an 8-edge
# xor-zero set with a degree-4 node -> BRANCH. These are padded to exactly 42
# edges with more 4-sets and same-keyset corpus cycles.
# ---------------------------------------------------------------------------

def dumpu_edges(nonce, mh, ubits=22, side="u"):
    args = [f"{NEW_DIR}/cyclefind", "dumpu",
            f"{nonce:016x}", mh.hex(), str(ubits)]
    if side == "v":
        args.append("v")
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    edges = []
    for line in r.stdout.splitlines():
        u, v, i = map(int, line.split())
        edges.append((u, v, i))
    return edges


def delta_maps(edges, key_side="u"):
    """Bucket by key_side endpoint; delta-map pairs by the other endpoint."""
    by_k = {}
    for u, v, i in edges:
        k = u if key_side == "u" else v
        o = v if key_side == "u" else u
        by_k.setdefault(k, []).append((o, i))
    by_d = {}
    for k, lst in by_k.items():
        if len(lst) > 16:
            lst = lst[:16]
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                by_d.setdefault(lst[x][0] ^ lst[y][0], []).append(
                    (k, lst[x][1], lst[y][1]))
    return by_k, by_d


def branch8_sets(by_k, by_d, used, limit=12):
    """8-edge xor-zero sets with a degree-4 node: two disjoint pairs from one
    key-side bucket, each delta-matched to a pair from another bucket."""
    import itertools
    out = []
    for k, lst in by_k.items():
        if len(lst) < 4:
            continue
        lst = lst[:8]
        n = len(lst)
        for p1 in itertools.combinations(range(n), 2):
            for p2 in itertools.combinations(range(n), 2):
                if set(p1) & set(p2):
                    continue
                d1 = lst[p1[0]][0] ^ lst[p1[1]][0]
                d2 = lst[p2[0]][0] ^ lst[p2[1]][0]
                if d1 not in by_d or d2 not in by_d or not d1 or not d2:
                    continue
                for c in by_d[d1]:
                    if c[0] == k:
                        continue
                    for dd in by_d[d2]:
                        if dd[0] == k:
                            continue
                        idxs = {lst[p1[0]][1], lst[p1[1]][1],
                                lst[p2[0]][1], lst[p2[1]][1],
                                c[1], c[2], dd[1], dd[2]}
                        if len(idxs) == 8 and not (idxs & used):
                            out.append(sorted(idxs))
                            if len(out) >= limit:
                                return out
    return out


def four_sets(by_d, used, limit=4000):
    """4-edge xor-zero sets (two delta-matched pairs from different buckets)."""
    out = []
    for d, lst in by_d.items():
        if d == 0 or len(lst) < 2:
            continue
        for x in range(min(len(lst), 6)):
            for y in range(x + 1, min(len(lst), 6)):
                if lst[x][0] == lst[y][0]:
                    continue
                idxs = {lst[x][1], lst[x][2], lst[y][1], lst[y][2]}
                if len(idxs) == 4 and not (idxs & used):
                    out.append(sorted(idxs))
                    if len(out) >= limit:
                        return out
    return out


def craft_adversarial(cycles, rng, keysets_cap=4):
    """Return a list of (tag, nonce, hash, 42 ascending edges) adversarial
    xor-zero non-cycle inputs, crafted with dumpu + delta pairs:
      - delta-dead-end: 4-edge structures + padding
      - branch-deg4:    degree-4 u node (walk may reach it)
      - vbranch-deg4:   degree-4 v node containing edge[0] (walk starts there)
    """
    by_key = {}
    for c in cycles:
        by_key.setdefault((c["nonce"], c["hash"]), []).append(c)
    candidates = []
    for k, cs in by_key.items():
        lens = [c["len"] for c in cs if c["len"] < 42]
        if any((42 - L) % 4 == 0 and 42 - L >= 4 for L in lens):
            candidates.append(k)
    rng.shuffle(candidates)
    out = []

    def assemble(nonce, mh, cs, pool, base, base_len, tag):
        for c in cs:
            need = 42 - base_len - c["len"]
            if need < 0 or need % 4:
                continue
            k = need // 4
            taken, tn = [], set(base)
            for f in pool:
                if len(taken) == k:
                    break
                if not (set(f) & tn) and not (set(f) & set(c["edges"])):
                    taken.append(f)
                    tn |= set(f)
            if len(taken) != k:
                continue
            all_e = sorted(base + [e for f in taken for e in f] + c["edges"])
            if len(all_e) == 42 and len(set(all_e)) == 42:
                bset = set(base)
                if tag == "vbranch-deg4" and all_e[0] not in bset:
                    continue     # walk must START at the branch node
                out.append((tag, nonce, mh, all_e))
                return

    for (nonce, mh) in candidates[:keysets_cap]:
        cs = [c for c in by_key[(nonce, mh)] if c["len"] < 42]
        used = set(e for c in cs for e in c["edges"])
        # u-side
        edges = dumpu_edges(nonce, mh, 22, "u")
        by_k, by_d = delta_maps(edges, "u")
        fs = four_sets(by_d, used)
        bs = branch8_sets(by_k, by_d, used)
        rng.shuffle(fs)
        for b in bs:
            assemble(nonce, mh, cs, fs, b, 8, "branch-deg4")
        for _ in range(6):
            if fs:
                assemble(nonce, mh, cs, fs[1:], fs[0], 4, "delta-dead-end")
                fs = fs[1:]
        # v-side (walk-start branch)
        edges = dumpu_edges(nonce, mh, 22, "v")
        by_k, by_d = delta_maps(edges, "v")
        vs = four_sets(by_d, used)
        vbs = branch8_sets(by_k, by_d, used)
        for b in vbs:
            assemble(nonce, mh, cs, vs + fs, b, 8, "vbranch-deg4")
    return out


def mutated_cases(proofs, rng):
    """Mutations of real valid proofs."""
    cases = []
    for pr in proofs:
        edges = pr["edges"]
        nonce, mh = pr["nonce"], pr["hash"]
        for _ in range(120):
            xs = list(edges)
            m = rng.randrange(9)
            if m == 0:                                 # shuffle
                rng.shuffle(xs)
            elif m == 1:                               # adjacent swap / dup
                i = rng.randrange(41)
                xs[i], xs[i + 1] = xs[i + 1], xs[i]
            elif m == 2:                               # too big
                i = rng.randrange(42)
                xs[i] = EDGEMAX + rng.randrange(1 << 20)
            elif m == 3:                               # reversed
                xs = list(reversed(xs))
            elif m == 4:                               # random replacement
                i = rng.randrange(42)
                xs[i] = rng.randrange(EDGEMAX)
            elif m == 5:                               # bit flip in one edge
                i = rng.randrange(42)
                xs[i] ^= 1 << rng.randrange(29)
            elif m == 6:                               # random unsorted mix
                xs = [rng.randrange(EDGEMAX) for _ in range(42)]
                xs[0:3] = sorted(edges[0:3])
            elif m == 7:                               # ascending but random
                xs = sorted(rng.randrange(EDGEMAX) for _ in range(42))
                i = 1
                while i < 42:
                    if xs[i] == xs[i - 1]:
                        xs[i] = (xs[i] + 1 + rng.randrange(1 << 28)) % EDGEMAX
                        xs.sort()
                    i += 1
            else:                                      # valid, unmutated
                pass
            cases.append((nonce, mh, xs))
    return cases


def find_cycles(nprocs, max_keysets):
    """Run cyclefind instances in parallel; aggregate into CYCLES_FILE."""
    build_tools()
    seeds = [f"{i:016x}" for i in range(nprocs)]
    per = max(1, max_keysets // nprocs)
    env = dict(os.environ)

    def run(seed):
        out = os.path.join(PARITY_DIR, f"cycles_{seed}.txt")
        log = os.path.join(PARITY_DIR, f"cycles_{seed}.log")
        with open(out, "w") as fo, open(log, "w") as fe:
            subprocess.run([f"{NEW_DIR}/cyclefind", seed, str(per)],
                           stdout=fo, stderr=fe, check=True)
        return out

    with ThreadPoolExecutor(nprocs) as ex:
        outs = list(ex.map(run, seeds))
    n = 0
    with open(CYCLES_FILE, "w") as allf:
        for o in outs:
            with open(o) as f:
                for line in f:
                    if line.startswith("CYCLE"):
                        allf.write(line)
                        n += 1
    n42 = sum(1 for c in load_cycles() if c["len"] == 42)
    print(f"[cycles] {n} cycles collected, {n42} of length 42 "
          f"-> {CYCLES_FILE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find-cycles", action="store_true",
                    help="run the parallel cycle search first")
    ap.add_argument("--nprocs", type=int, default=8)
    ap.add_argument("--max-keysets", type=int, default=48,
                    help="total key sets to scan across all cyclefind procs")
    ap.add_argument("--seed", type=int, default=20261030)
    args = ap.parse_args()

    if args.find_cycles:
        find_cycles(args.nprocs, args.max_keysets)

    build_tools()
    rng = random.Random(args.seed)
    total, mismatches = 0, 0

    # ---- fuzz categories through both oracles
    corpora = gen_fuzz_lines(rng)
    for name, lines in corpora.items():
        old = run_batch(f"{OLD_DIR}/dump", lines)
        new = run_batch(f"{NEW_DIR}/dump_new", lines)
        bad = [(l, o, n) for l, o, n in zip(lines, old, new) if o != n]
        mismatches += len(bad)
        total += len(lines)
        print(f"[{name}] {len(lines)} cases, {len(bad)} mismatches")
        for l, o, n in bad[:5]:
            print(f"    MISMATCH: {l[:120]}\n      old: {o}\n      new: {n}")

    # ---- real proofs + structures (needs the cycle corpus)
    cycles = load_cycles()
    proofs = [c for c in cycles if c["len"] == 42]
    print(f"[corpus] real 42-cycle proofs available: {len(proofs)}")
    if proofs:
        vlines = []
        meta = []
        for pr in proofs:
            mh = pr["hash"]
            for xs in [pr["edges"]] * 5:      # unmutated, several times
                vlines.append(f"V {pr['nonce']:016x} {mh.hex()} "
                              f"{','.join(map(str, xs))}")
                meta.append(("real-valid", pr, xs))
        for nonce, mh, xs in mutated_cases(proofs, rng):
            vlines.append(f"V {nonce:016x} {mh.hex()} {','.join(map(str, xs))}")
            meta.append(("mutated", None, xs))
        old = run_batch(f"{OLD_DIR}/dump", vlines)
        new = run_batch(f"{NEW_DIR}/dump_new", vlines)
        bad = 0
        for (tag, pr, xs), o, n in zip(meta, old, new):
            if o != n:
                bad += 1
                if bad <= 5:
                    print(f"    VERIFY MISMATCH ({tag}) edges={xs}\n"
                          f"      old: {o}  new: {n}")
        mismatches += bad
        total += len(vlines)
        print(f"[verify-real/mutated] {len(vlines)} cases, {bad} mismatches")

        # ---- pack parity chain: new pack -> difficulty must equal old check()
        plines = [f"P {','.join(map(str, pr['edges']))}" for pr in proofs]
        packed = run_batch(f"{NEW_DIR}/dump_new", plines)
        dlines = [f"D {p}" for p in packed]
        dnew = run_batch(f"{NEW_DIR}/dump_new", dlines)
        vlines = [f"V {pr['nonce']:016x} {pr['hash'].hex()} "
                  f"{','.join(map(str, pr['edges']))}" for pr in proofs]
        oldchk = run_batch(f"{OLD_DIR}/dump", vlines)
        chain_bad = sum(1 for o, d in zip(oldchk, dnew)
                        if o.split()[0] != "0" or o.split()[1] != d)
        mismatches += chain_bad
        total += len(dlines) + len(vlines)
        print(f"[pack-chain] {len(dlines)} real proofs: new pack->difficulty "
              f"vs old check() -> {chain_bad} mismatches "
              f"(byte-exact packing proof)")

    # ---- structural multi-cycle combos (xor-zero, not a single cycle)
    combos = structural_combos(cycles, rng)
    if combos:
        vlines, meta = [], []
        for keyset, edges, mode, nparts in combos:
            vlines.append(f"V {keyset[0]:016x} {keyset[1].hex()} "
                          f"{','.join(map(str, edges))}")
            meta.append((mode, nparts, edges))
        old = run_batch(f"{OLD_DIR}/dump", vlines)
        new = run_batch(f"{NEW_DIR}/dump_new", vlines)
        bad = 0
        rc_hist = {}
        for (mode_, np_, xs), o, n in zip(meta, old, new):
            key = (mode_, o.split()[0])
            rc_hist[key] = rc_hist.get(key, 0) + 1
            if o != n:
                bad += 1
                if bad <= 5:
                    print(f"    STRUCT MISMATCH ({mode_}, {np_} cycles): "
                          f"old: {o}  new: {n}\n      edges={xs}")
        mismatches += bad
        total += len(vlines)
        print(f"[verify-structural] {len(vlines)} multi-cycle combos, "
              f"{bad} mismatches, old rc distribution: {rc_hist}")
    else:
        print("[verify-structural] no same-keyset combos found in corpus "
              "(walk-error paths covered only by fuzz ENDPOINTS/NOT_ASC cases)")

    # ---- crafted adversarial inputs (delta-pair constructions)
    if cycles:
        adv = craft_adversarial(cycles, rng)
        if adv:
            vlines, meta = [], []
            for tag, nonce, mh, xs in adv:
                vlines.append(f"V {nonce:016x} {mh.hex()} "
                              f"{','.join(map(str, xs))}")
                meta.append(tag)
            old = run_batch(f"{OLD_DIR}/dump", vlines)
            new = run_batch(f"{NEW_DIR}/dump_new", vlines)
            bad = 0
            rc_hist = {}
            for tag, o, n in zip(meta, old, new):
                key = (tag, o.split()[0])
                rc_hist[key] = rc_hist.get(key, 0) + 1
                if o != n:
                    bad += 1
                    if bad <= 5:
                        print(f"    ADVERSARIAL MISMATCH ({tag}): "
                              f"old: {o}  new: {n}")
            mismatches += bad
            total += len(vlines)
            print(f"[verify-adversarial] {len(vlines)} crafted "
                  f"DEAD_END/SHORT/BRANCH cases, {bad} mismatches, "
                  f"old rc distribution: {rc_hist}")
        else:
            print("[verify-adversarial] no craftable cases in corpus")

    print(f"\nPARITY RESULT: {total} cases, {mismatches} mismatches "
          f"-> {'PASS' if mismatches == 0 else 'FAIL'}")
    sys.exit(0 if mismatches == 0 else 1)


if __name__ == "__main__":
    main()
