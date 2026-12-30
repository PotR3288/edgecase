#!/usr/bin/env python3
"""edge_shim.py; the missing HOST RELAY between edgecase `--shares` and oracle_pool.

`bin/solver --shares --job-stream` is deliberately not a stratum client: it
prints {"type":"cycle","nonce":N,"difficulty":D,"pow_data_hex":...} on stdout
and its own documentation says "the host submits each line to the pool as a
share". Nothing in the repo did that, so a referee run submitted zero shares.
This program is that host.

    pool <--stratum/TCP--> edge_shim.py --job JSONL--> solver stdin
                                ^                         |
                                +------cycle JSONL--------+   (solver stdout)

Responsibilities, in order:
  1. login (object-form) -> session id + first job
  2. hand the job to the solver as {"type":"job","seq":N,"mining_hash":<blob>,
     "nonce_prefix":<xn or "">}
  3. on a pool job push: bump seq, re-key the solver (it restarts its nonce
     counter inside the new job; the pool's leg-window semantics)
  4. on a cycle line: unpack the 153-byte proof to 42 edges, blake2b-256 it, and
     submit {id:session, job_id, nonce:"%016x", pow, result}
  5. count every reply by the pool's own accept/reject rules and, on exit, write
     stats so a leg killed at the window boundary still yields a number

G5 (the gate this exists for): cycles_seen == accepted + rejected_total, or the
leg is reported as having lost shares rather than silently under-reporting.

It does not mine, does not verify (the pool verifies), and never chooses work.
"""
import argparse
import hashlib
import json
import os
import queue
import select
import signal
import socket
import subprocess
import sys
import threading
import time

REJECT_CLASSES = ["bad_session", "bad_job_id", "malformed", "replayed",
                  "invalid_cycle", "low_diff", "bad_result_hash"]


def unpack_packed(packed_hex):
    """42 edge nonces from the packed proof (42 x 29 bits, LSB-first)."""
    packed = bytes.fromhex(packed_hex)
    if len(packed) != 153:
        raise ValueError(f"packed proof must be 153 bytes, got {len(packed)}")
    edges, bit = [], 0
    for _ in range(42):
        val = 0
        for b in range(29):
            if (packed[bit >> 3] >> (bit & 7)) & 1:
                val |= 1 << b
            bit += 1
        edges.append(val)
    return edges


def result_hash(packed_hex):
    return hashlib.blake2b(bytes.fromhex(packed_hex), digest_size=32).hexdigest()


def is_accept(reply):
    """Mirrors edgecase's accept rule: result true and error absent/null."""
    return (reply.get("result") in (True, {"status": "OK"})
            and reply.get("error") is None)


def reject_class(reply):
    err = reply.get("error")
    if isinstance(err, dict):
        cls = str(err.get("message", "")).split()
        return cls[0] if cls else "unknown"
    if err is None:
        return "accept"
    return str(err).split()[0] if str(err).split() else "unknown"


class Pool:
    """Scripted stratum client, one JSON object per line (dialect: the oracle-pool README)."""

    def __init__(self, host, port, timeout=20):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.buf = b""
        self.next_id = 1
        self.q = queue.Queue()
        self.closed = False
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        try:
            while True:
                data = self.sock.recv(65536)
                if not data:
                    break
                self.buf += data
                while b"\n" in self.buf:
                    line, self.buf = self.buf.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.q.put(json.loads(line))
                    except Exception:
                        self.q.put({"error": {"message": "malformed_reply "
                                              + line[:80].decode("utf8", "replace")}})
        except OSError:
            pass
        finally:
            self.closed = True
            self.q.put(None)          # sentinel

    def send(self, obj):
        self.sock.sendall((json.dumps(obj) + "\n").encode())

    def rpc(self, method, params, timeout=20):
        rid = self.next_id
        self.next_id += 1
        self.send({"id": rid, "jsonrpc": "2.0", "method": method, "params": params})
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                obj = self.q.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                break
            if obj is None:
                raise ConnectionError("pool closed")
            if obj.get("id") == rid and "method" not in obj:
                return obj
            self._stash.append(obj)   # unsolicited (job push); keep it
        raise TimeoutError(f"no reply to {method} within {timeout}s")

    _stash = []

    def login(self, wallet, worker, agent="edge-shim/1"):
        return self.rpc("login", {"agent": agent,
                                  "login": f"{wallet}.{worker}",
                                  "pass": ""})

    def submit(self, session, job_id, nonce, pow_list, result):
        return self.rpc("submit", {"id": session, "job_id": job_id,
                                   "nonce": format(nonce, "016x"),
                                   "pow": pow_list, "result": result})

    def drain_pushes(self):
        """Unconsumed unsolicited messages (job pushes)."""
        out, self._stash = self._stash, []
        while True:
            try:
                obj = self.q.get_nowait()
            except queue.Empty:
                break
            if obj is not None:
                out.append(obj)
        return out

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", required=True, help="path to bin/c29_solver_*")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--pool-host", default="127.0.0.1")
    ap.add_argument("--pool-port", type=int, required=True)
    ap.add_argument("--wallet", required=True)
    ap.add_argument("--worker", default="p108edge")
    ap.add_argument("--stats", required=True, help="stats JSON output path")
    ap.add_argument("--cycles", default="", help="per-cycle JSONL capture")
    ap.add_argument("--leg-secs", type=float, default=0, help="0 = until solver EOF")
    ap.add_argument("--solver-arg", action="append", default=[],
                    help="extra solver argument (repeatable)")
    ap.add_argument("--solver-count", default="0",
                    help="--count for the solver: 0 = unlimited (the ONLY correct value "
                         "for a timed leg; the solver default of 512 mines ~23 s at "
                         "22 g/s and then idles, which silently truncates a 900 s leg)")
    ap.add_argument("--progress-secs", default="30",
                    help="solver --progress-interval; gives a low-noise rate estimate "
                         "independent of the Poisson share count")
    args = ap.parse_args()

    t_start = time.time()
    stats = {"accepted": 0, "rejected_total": 0, "cycles_seen": 0, "submits": 0,
             "rejects": {c: 0 for c in REJECT_CLASSES}, "unknown_rejects": 0,
             "pushes": 0, "logins": 0, "solver_eof": False, "leg_secs": 0.0,
             "error": None}
    cfl = open(args.cycles, "w") if args.cycles else None
    samples = []                      # (t_since_start, cumulative graphs) from --progress

    def finish(code=0):
        stats["leg_secs"] = round(time.time() - t_start, 3)
        # G5: every cycle the solver emitted must be accounted for at the pool.
        stats["g5_balanced"] = (stats["cycles_seen"]
                                == stats["accepted"] + stats["rejected_total"])
        stats["accept_rate"] = (round(stats["accepted"] / stats["cycles_seen"], 4)
                                if stats["cycles_seen"] else 0.0)
        # Rate from the solver's own graph counter: no Poisson noise, and it exposes a
        # truncated leg (a leg that mined 23 s of a 900 s window shows up as
        # progress_secs << leg_secs instead of hiding behind a plausible share count).
        if len(samples) >= 2:
            (t0, g0), (t1, g1) = samples[0], samples[-1]
            stats["progress_secs"] = round(t1 - t0, 1)
            stats["progress_gps"] = round((g1 - g0) / (t1 - t0), 3) if t1 > t0 else None
            stats["graph_share_rate"] = (round(stats["cycles_seen"] / (g1 - g0), 5)
                                         if g1 > g0 else None)
        stats["share_gps"] = (round(42.0 * stats["accepted"] / stats["leg_secs"], 3)
                              if stats["leg_secs"] else None)
        try:
            with open(args.stats, "w") as f:
                json.dump(stats, f, indent=1)
        except OSError as e:
            print(f"[shim] stats write failed: {e}", file=sys.stderr)
        if cfl:
            cfl.close()
        print(f"[shim] accepted={stats['accepted']} "
              f"rejected={stats['rejected_total']} "
              f"cycles_seen={stats['cycles_seen']} "
              f"pushes={stats['pushes']} g5_balanced={stats['g5_balanced']}",
              file=sys.stderr)
        sys.exit(code)

    def on_signal(signum, _frm):
        print(f"[shim] signal {signum}; flushing stats", file=sys.stderr)
        finish(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    pool = Pool(args.pool_host, args.pool_port)
    try:
        rep = pool.login(args.wallet, args.worker)
    except Exception as e:
        stats["error"] = f"login failed: {e}"
        finish(2)
    if not isinstance(rep.get("result"), dict) or rep.get("error") is not None:
        stats["error"] = f"login rejected: {json.dumps(rep)[:200]}"
        finish(2)
    session = rep["result"]["id"]
    job = rep["result"].get("job") or {}
    stats["logins"] = 1
    if (job.get("target") or "").lower() not in ("ffffffffffffffff", ""):
        # The shim only supports the fixed diff-1 template. Say so instead of
        # submitting shares the pool would reject as low_diff.
        stats["error"] = f"unsupported target {job.get('target')!r} (diff-1 only)"
        finish(2)

    seq = 0
    solver = subprocess.Popen(
        [args.solver, "--device", str(args.device), "--count", str(args.solver_count),
         "--progress-interval", str(args.progress_secs),
         "--shares", "--job-stream"]
        + args.solver_arg,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
        text=True, bufsize=1)

    def rekey(j):
        nonlocal seq
        seq += 1
        line = {"type": "job", "seq": seq, "mining_hash": j.get("blob", ""),
                "nonce_prefix": j.get("xn", "") or ""}
        solver.stdin.write(json.dumps(line) + "\n")
        solver.stdin.flush()

    def apply_job(j):
        nonlocal job
        job = j
        stats["pushes"] += 1
        rekey(j)

    apply_job(job)
    print(f"[shim] logged in session={session} job_id={job.get('job_id')} "
          f"blob={str(job.get('blob'))[:16]}…", file=sys.stderr)

    idle_until = time.time() + args.leg_secs if args.leg_secs else None
    while True:
        if idle_until and time.time() >= idle_until:
            break
        # pool side: job pushes / server close
        for obj in pool.drain_pushes():
            if obj.get("method") == "job":
                apply_job(obj.get("params") or {})
            elif obj is not None and obj.get("error") is not None and "result" not in obj:
                print(f"[shim] pool notice: {json.dumps(obj)[:160]}", file=sys.stderr)
        # solver side
        r, _, _ = select.select([solver.stdout], [], [], 0.25)
        if not r:
            if solver.poll() is not None:
                stats["solver_eof"] = True
                break
            continue
        line = solver.stdout.readline()
        if not line:
            stats["solver_eof"] = True
            break
        line = line.strip()
        if not line.startswith("{"):
            continue                       # solver chatter on stdout
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "progress":
            g = ev.get("graphs")
            if isinstance(g, int):
                stats["graphs"] = g
                samples.append((time.time() - t_start, g))
            continue
        if ev.get("type") != "cycle":
            continue
        stats["cycles_seen"] += 1
        if cfl:
            cfl.write(json.dumps(ev) + "\n")
            cfl.flush()
        hexproof = ev.get("pow_data_hex")
        if not hexproof:
            stats["rejected_total"] += 1
            stats["unknown_rejects"] += 1
            continue
        try:
            pow_list = unpack_packed(hexproof)
            res = result_hash(hexproof)
        except Exception as e:
            stats["rejected_total"] += 1
            stats["unknown_rejects"] += 1
            print(f"[shim] bad proof from solver: {e}", file=sys.stderr)
            continue
        try:
            reply = pool.submit(session, job.get("job_id"), ev.get("nonce", 0),
                                pow_list, res)
            stats["submits"] += 1
        except Exception as e:
            stats["rejected_total"] += 1
            stats["unknown_rejects"] += 1
            print(f"[shim] submit failed: {e}", file=sys.stderr)
            continue
        if is_accept(reply):
            stats["accepted"] += 1
        else:
            stats["rejected_total"] += 1
            cls = reject_class(reply)
            if cls in stats["rejects"]:
                stats["rejects"][cls] += 1
            else:
                stats["unknown_rejects"] += 1
            print(f"[shim] reject {cls}", file=sys.stderr)

    try:
        solver.stdin.close()
    except Exception:
        pass
    try:
        solver.wait(timeout=10)
    except subprocess.TimeoutExpired:
        solver.kill()
    pool.close()
    finish(0)


if __name__ == "__main__":
    main()
