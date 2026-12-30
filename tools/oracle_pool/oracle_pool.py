#!/usr/bin/env python3
"""oracle_pool.py: the neutral referee, a host-side stratum pool.

Speak the verified C29 wire dialect (stratum login, difficulty target, status codes):
  login  (object-form params) -> reply carries session id + the first job
  job    pushes on a fixed cadence, {"method":"job","params":{...}} form
  submit (id-correlated)      -> accept/reject reply, Kryptex-style
                                 "error":null tolerated on success

The server is the SOLE source of truth:
  * one FIXED job template: fixed blob (mining hash), fixed height,
    fixed job_id, target = difficulty 1 (every valid 42-cycle is a
    share), NO xn field (full nonce space);
  * SERVER wall-clock timestamp on every event, client-reported
    hashrate/counts are ignored entirely;
  * every submit verified server-side by the clean-room oracle
    (tools/oracle_pool/verify_oracle, wrapping solver/cleanroom
    tari_c29_verify) + a difficulty check;
  * rejection classes, each counted: bad_session, bad_job_id,
    malformed, replayed, invalid_cycle, low_diff, bad_result_hash;
  * accepted shares/s -> implied graphs/s = 42 x shares/s
    (expected 42-cycles per graph = 1/42), Poisson CI on the count.

Leg windows: edgecase's job-stream re-key RESTARTS the solver's nonce
counter on every job application (push or relogin), so with a fixed
template the miner re-mines nonce 0.. after each re-apply and every
share in that tail is a replay. The server therefore records every
job application (login/push, server-side clock) and reports BOTH the
full-leg rate and per-window rates; the FIRST window after each login
([login, first re-apply)) is the fresh-work window with no possible
replays and is the headline number for the +/-5% validation bar.

Stdlib only (asyncio). No client-supplied data is trusted beyond the
share payload itself.

Usage:
  oracle_pool.py --port 18333 [--events F] [--stats-file F] [--leg-secs S]
See --help for all knobs.
"""
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import asyncio
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

# ---- fixed template defaults -------------------------------------------------

# The anchor mining hash (nonce 147: a 42-cycle at difficulty 10, taken
# from a captured job): lets unit tests replay a KNOWN-valid share.
ANCHOR_BLOB = ("15daf9f8d67648872d2775a6a0c1957bc8418c1f"
               "ae39d19078b1e46a84ea6d99")
# 16-hex target, LITTLE-ENDIAN bytes (pool dialect): "ffff...ff" LE = 2^64-1
# -> difficulty 1 (every valid 42-cycle is a share).
DIFF1_TARGET = "ffffffffffffffff"
PROOFSIZE = 42
PACKED_BYTES = 153
U64_MAX = 2**64 - 1

REJECT_ORDER = ["bad_session", "bad_job_id", "malformed", "replayed",
                "invalid_cycle", "low_diff", "bad_result_hash"]


def target_difficulty(target_hex):
    """floor((2^64-1)/target) with target parsed LITTLE-ENDIAN, the pool
    dialect verified against a live pool and a real share submission."""
    b = bytes.fromhex(target_hex.strip())
    if len(b) != 8:
        return 0
    target = int.from_bytes(b, "little")
    if target == 0:
        return 0
    return max(1, U64_MAX // target)


def pack_edges(pow_list):
    """42 ascending u32 edge nonces -> the canonically packed 153-byte proof
    (42 x 29 bits, LSB-first, same as solver/cleanroom tari_c29_pack)."""
    packed = bytearray(PACKED_BYTES)
    bit = 0
    for val in pow_list:
        for b in range(29):
            if (val >> b) & 1:
                packed[bit >> 3] |= 1 << (bit & 7)
            bit += 1
    return bytes(packed)


def result_hash_hex(packed):
    return hashlib.blake2b(packed, digest_size=32).hexdigest()


# ---- chi-square quantile (stdlib-only, for Poisson CIs) ----------------------
# Exact Poisson CI for a count N over window T: the rate CI is
#   [qchi2(0.025, 2N)/(2T), qchi2(0.975, 2N+2)/(2T)].
# qchi2(p, df) = 2 * gammainc_p(df/2, x/2) solved by bisection on the
# regularized lower incomplete gamma P(a,x) (series + continued fraction,
# Numerical Recipes gammp/gser/gcf). Accurate to ~1e-10, no scipy needed.


def _gammp_series(a, x):
    # P(a,x) for x < a+1
    ap, total, term = a, 1.0 / a, 1.0 / a
    for _ in range(1000):
        ap += 1
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammq_cf(a, x):
    # Q(a,x) = 1-P for x >= a+1 (modified Lentz continued fraction)
    tiny = 1e-300
    b, c, d = x + 1 - a, 1 / tiny, 1 / (x + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gammp(a, x):
    if x < 0 or a <= 0:
        return 0.0
    if x == 0:
        return 0.0
    return _gammp_series(a, x) if x < a + 1 else 1.0 - _gammq_cf(a, x)


def qchi2(p, df):
    """Quantile of the chi-square distribution with df degrees of freedom."""
    a, lo, hi = df / 2.0, 1e-12, 1.0
    while gammp(a, hi) < p:          # grow the bracket
        hi *= 2
        if hi > 1e18:
            break
    for _ in range(300):             # bisection to ~1e-12 rel
        mid = 0.5 * (lo + hi)
        if gammp(a, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * hi:
            break
    return lo + hi                   # x ~ chi2/2, so chi2 = 2x


def poisson_rate_ci(count, seconds, z=0.95):
    """(lo, hi) rate confidence interval for a Poisson event count."""
    if count <= 0 or seconds <= 0:
        return (0.0, float("inf"))
    alpha = 1 - z
    lo = qchi2(alpha / 2, 2 * count) / (2 * seconds)
    hi = qchi2(1 - alpha / 2, 2 * count + 2) / (2 * seconds)
    return (lo, hi)


# ---- the server ---------------------------------------------------------------

class Stats:
    def __init__(self):
        self.t0_wall = time.time()
        self.t0_mono = time.monotonic()
        self.events = []            # every submit, login, push, apply
        self.counts = {c: 0 for c in REJECT_ORDER}
        self.accepted = 0
        self.rejects = 0
        self.logins = 0
        self.pushes = 0
        self.job_applies = []       # (mono_ts, kind), window boundaries
        self.replay_keys = set()    # (nonce, pow-tuple), global across runs
        self.verify_calls = 0
        self.verify_secs = 0.0

    def summary(self, now_mono, now_wall):
        dur = now_mono - self.t0_mono
        out = {
            "t_end_wall": now_wall,
            "leg_wall_start": self.t0_wall,
            "leg_secs": dur,
            "logins": self.logins,
            "pushes": self.pushes,
            "job_applies": len(self.job_applies),
            "accepted": self.accepted,
            "rejected_total": self.rejects,
            "rejects": self.counts,
            "verify_calls": self.verify_calls,
            "verify_secs_total": self.verify_secs,
        }

        def rate_block(name, n, secs, t0=None, t1=None):
            rate = n / secs if secs > 0 else 0.0
            lo, hi = poisson_rate_ci(n, secs)
            blk = {
                "window": name,
                "seconds": secs,
                "accepted": n,
                "shares_per_s": rate,
                "shares_per_s_ci95": [lo, hi],
                "implied_graphs_per_s": 42 * rate,
                "implied_graphs_per_s_ci95": [42 * lo, 42 * hi],
            }
            # Poisson sanity: inter-arrivals of accepted shares inside this
            # window (a Poisson process has inter-arrival CV ~ 1).
            if t0 is not None and t1 is not None:
                ts = [e["mono"] for e in self.events
                      if e["ev"] == "accept" and t0 <= e["mono"] < t1]
                if len(ts) >= 3:
                    d = [b - a for a, b in zip(ts, ts[1:])]
                    mean = sum(d) / len(d)
                    var = sum((x - mean) ** 2 for x in d) / len(d)
                    blk["interarrival_mean_s"] = mean
                    blk["interarrival_cv"] = (var ** 0.5) / mean if mean else None
            return blk

        blocks = [rate_block("full_leg", self.accepted, dur,
                            self.t0_mono, now_mono)]
        # Per-window rates: window i = [apply_i, apply_{i+1}) (last ends now).
        # The fresh-work window (first after a login, before any re-apply of
        # the same template) is where no replay is possible, headline.
        boundaries = [(t, k) for (t, k) in self.job_applies] + [(now_mono, "end")]
        for i in range(len(boundaries) - 1):
            t0, k0 = boundaries[i]
            t1, _ = boundaries[i + 1]
            n = sum(1 for e in self.events
                    if e["ev"] == "accept" and t0 <= e["mono"] < t1)
            kind = ("fresh_work" if k0 == "login"
                    else "rekeyed_replay_tail" if k0 == "push"
                    else k0)
            blocks.append(rate_block(f"w{i+1}_{kind}", n, t1 - t0, t0, t1))
        out["rates"] = blocks
        fresh = [b for b in blocks if b["window"].startswith("w1_fresh_work")]
        if fresh:
            out["headline"] = fresh[0]
        else:
            out["headline"] = blocks[0]
        return out


class OraclePoolServer:
    def __init__(self, args):
        self.args = args
        self.stats = Stats()
        self.blob = args.blob
        self.height = args.height
        self.job_id = args.job_id
        self.target = args.target
        self.job_diff = target_difficulty(self.target)
        if self.job_diff < 1:
            sys.exit(f"bad target {self.target!r}: difficulty {self.job_diff}")
        self.events_f = open(args.events, "a") if args.events else None
        self.t_end = None                       # asyncio handle
        self.stopped = asyncio.Event()

    # -- helpers --

    def log_event(self, ev, **kw):
        rec = {"t": time.time(), "mono": time.monotonic(), "ev": ev}
        rec.update(kw)
        self.stats.events.append(rec)
        if self.events_f:
            self.events_f.write(json.dumps(rec) + "\n")
            self.events_f.flush()

    def job_dict(self):
        # No "xn" key, full nonce space, identical for all miners (scope).
        return {"algo": "cuckaroo", "blob": self.blob, "height": self.height,
                "job_id": self.job_id, "target": self.target}

    def send_line(self, writer, obj):
        writer.write((json.dumps(obj) + "\n").encode())

    async def verify_share(self, nonce, pow_list):
        """Run the clean-room oracle CLI. Returns (ok, difficulty, err_code)."""
        csv = ",".join(str(e) for e in pow_list)
        t0 = time.monotonic()
        try:
            p = await asyncio.create_subprocess_exec(
                self.args.verify, self.blob, str(nonce), csv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            out, _ = await p.communicate()
        except Exception as e:                      # pragma: no cover
            return (False, 0, f"oracle_spawn_error:{e}")
        dt = time.monotonic() - t0
        self.stats.verify_calls += 1
        self.stats.verify_secs += dt
        line = out.decode().strip()
        if p.returncode == 0 and line.startswith("OK "):
            try:
                return (True, int(line[3:]), 0)
            except ValueError:
                return (False, 0, "oracle_bad_output")
        if line.startswith("ERR "):
            return (False, 0, int(line[4:]))
        return (False, 0, f"oracle_exit{p.returncode}")

    # -- one connection --

    async def handle_conn(self, reader, writer):
        peer = writer.get_extra_info("peername")
        session_id = None
        worker = None
        push_task = None
        try:
            # --- login handshake (bounded) ---
            try:
                line = await asyncio.wait_for(reader.readline(), 60)
            except asyncio.TimeoutError:
                return
            try:
                req = json.loads(line)
            except Exception:
                self.send_line(writer, {"error": "not json", "result": False})
                await writer.drain()
                return
            params = req.get("params")
            if (req.get("method") != "login"
                    or not isinstance(params, dict)
                    or not str(params.get("login") or "").strip()):
                # Array-form login is rejected, same as the live pool.
                self.send_line(writer, {"error": "Wallet is missing",
                                        "result": False,
                                        "id": req.get("id")})
                await writer.drain()
                return
            worker = str(params.get("login"))
            session_id = os.urandom(8).hex()
            self.stats.logins += 1
            # The login reply carries the first job (dialect, verified live).
            self.log_event("login", worker=worker, session=session_id)
            self.log_event("job_apply", kind="login", worker=worker)
            self.stats.job_applies.append((time.monotonic(), "login"))
            self.send_line(writer, {
                "id": req.get("id", 1), "jsonrpc": "2.0",
                "result": {"id": session_id, "job": self.job_dict(),
                           "status": "OK"}})
            await writer.drain()

            # --- fixed-cadence job pushes (same fixed template) ---
            # The pusher writes directly: cancelling a queue.get() can lose a
            # dequeued item, and a lost push would desync the window record.
            async def pusher():
                while True:
                    await asyncio.sleep(self.args.push_secs)
                    self.stats.pushes += 1
                    self.log_event("push", job_id=self.job_id)
                    self.log_event("job_apply", kind="push", worker=worker)
                    self.stats.job_applies.append((time.monotonic(), "push"))
                    self.send_line(writer, {"jsonrpc": "2.0",
                                            "method": "job",
                                            "params": self.job_dict()})
                    try:
                        await writer.drain()
                    except ConnectionError:
                        return

            push_task = asyncio.create_task(pusher())

            # --- main loop: one line at a time ---
            while True:
                line = await reader.readline()
                if not line:
                    self.log_event("disconnect", worker=worker,
                                   session=session_id)
                    return
                try:
                    msg = json.loads(line)
                except Exception:
                    self.log_event("non_json", worker=worker)
                    continue
                if msg.get("method") == "submit":
                    await self.handle_submit(msg, writer, session_id, worker)
                elif msg.get("method") == "login":
                    # relogin on a live session: refresh id + job
                    session_id = os.urandom(8).hex()
                    self.stats.logins += 1
                    self.log_event("login", worker=worker,
                                   session=session_id, relogin=True)
                    self.log_event("job_apply", kind="login", worker=worker)
                    self.stats.job_applies.append((time.monotonic(), "login"))
                    self.send_line(writer, {
                        "id": msg.get("id", 1), "jsonrpc": "2.0",
                        "result": {"id": session_id,
                                   "job": self.job_dict(),
                                   "status": "OK"}})
                    await writer.drain()
                else:
                    self.send_line(writer, {"id": msg.get("id"),
                                            "jsonrpc": "2.0",
                                            "error": "Unknown method",
                                            "result": None})
                    await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as e:                       # pragma: no cover
            self.log_event("conn_error", err=repr(e), worker=worker)
        finally:
            if push_task:
                push_task.cancel()
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def handle_submit(self, msg, writer, session_id, worker):
        t_wall = time.time()
        t_mono = time.monotonic()
        rid = msg.get("id")
        params = msg.get("params") or {}
        base = {"id": rid, "jsonrpc": "2.0"}

        def reject(cls, detail=""):
            self.stats.counts[cls] += 1
            self.stats.rejects += 1
            self.log_event("reject", cls=cls, t=t_wall, mono=t_mono,
                           detail=detail, worker=worker)
            self.send_line(writer, {**base, "result": None,
                                    "error": {"code": -1,
                                              "message": f"{cls} {detail}".strip()}})
            return None

        # 1. malformed
        nonce_s = params.get("nonce")
        pow_list = params.get("pow")
        result_s = params.get("result")
        try:
            if not isinstance(nonce_s, str) or len(nonce_s) != 16:
                raise ValueError("nonce must be 16 hex chars")
            nonce = int(nonce_s, 16)
            if (not isinstance(pow_list, list) or len(pow_list) != 42
                    or any((not isinstance(e, int) or e < 0 or e >= 2**29)
                           for e in pow_list)):
                raise ValueError("pow must be 42 u32s < 2^29")
            if not isinstance(result_s, str) or len(result_s) != 64:
                raise ValueError("result must be 64 hex chars")
            int(result_s, 16)
        except (ValueError, TypeError) as e:
            reject("malformed", str(e))
            await writer.drain()
            return

        # 2. bad_session
        if params.get("id") != session_id:
            reject("bad_session", f"got {params.get('id')!r}")
            await writer.drain()
            return
        # 3. bad_job_id
        if params.get("job_id") != self.job_id:
            reject("bad_job_id", f"got {params.get('job_id')!r}")
            await writer.drain()
            return
        # 4. replayed (nonce, cycle), global, across sessions/relogins
        key = (nonce, tuple(pow_list))
        if key in self.stats.replay_keys:
            reject("replayed")
            await writer.drain()
            return

        # 5. clean-room oracle verification
        ok, diff, err = await self.verify_share(nonce, pow_list)
        if not ok:
            reject("invalid_cycle", f"oracle rc={err}")
            await writer.drain()
            return
        # 6. low diff (never fires at the diff-1 default; class still counted)
        if diff < self.job_diff:
            reject("low_diff", f"{diff} < {self.job_diff}")
            await writer.drain()
            return
        # 7. result hash must equal BLAKE2b-256(canonical packing)
        packed = pack_edges(pow_list)
        if result_hash_hex(packed) != result_s.lower():
            reject("bad_result_hash")
            await writer.drain()
            return

        # accept
        self.stats.replay_keys.add(key)
        self.stats.accepted += 1
        window = None
        for t0, _k in self.stats.job_applies:
            if t0 <= t_mono:
                window = t0
        self.log_event("accept", t=t_wall, mono=t_mono, nonce=nonce,
                        difficulty=diff, job_id=params.get("job_id"),
                        worker=worker, window_start=window,
                        verify_err=None)
        self.send_line(writer, {**base, "result": True, "error": None})
        await writer.drain()
    # -- lifecycle --

    async def finish(self, write_stats=True):
        now_mono, now_wall = time.monotonic(), time.time()
        summary = self.stats.summary(now_mono, now_wall)
        summary["config"] = {
            "blob": self.blob, "height": self.height,
            "job_id": self.job_id, "target": self.target,
            "job_difficulty": self.job_diff,
            "push_secs": self.args.push_secs,
        }
        text = json.dumps(summary, indent=2, default=str)
        if self.args.stats_file:
            with open(self.args.stats_file, "w") as f:
                f.write(text + "\n")
        if write_stats:
            print("\n==== oracle-pool leg summary ====")
            print(text)
        return summary

    async def run(self):
        server = await asyncio.start_server(
            self.handle_conn, self.args.listen, self.args.port)
        addr = server.sockets[0].getsockname()
        print(f"oracle-pool listening on {addr[0]}:{addr[1]} "
              f"job_diff={self.job_diff} blob={self.blob[:16]}… "
              f"push every {self.args.push_secs}s", flush=True)
        stop = asyncio.Event()

        def _sig(*_):
            stop.set()

        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(s, _sig)
            except NotImplementedError:            # pragma: no cover
                pass
        self.log_event("listen", addr=f"{addr[0]}:{addr[1]}",
                             job_diff=self.job_diff)

        async def leg_timer():
            if self.args.leg_secs > 0:
                await asyncio.sleep(self.args.leg_secs)
                stop.set()

        timer = asyncio.create_task(leg_timer())
        await stop.wait()
        timer.cancel()
        server.close()
        await server.wait_closed()
        # give in-flight submits a moment to land
        await asyncio.sleep(1.0)
        await self.finish()
        if self.events_f:
            self.events_f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--listen", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--blob", default=ANCHOR_BLOB,
                    help="fixed 64-hex pre-PoW mining hash (job template)")
    ap.add_argument("--height", type=int, default=361338)
    ap.add_argument("--job-id", default="oracle00000001")
    ap.add_argument("--target", default=DIFF1_TARGET,
                    help="16-hex LE target; default = difficulty 1")
    ap.add_argument("--push-secs", type=float, default=590.0,
                    help="job push cadence in s (default 590: one re-apply "
                         "per 900s leg, just before the client's 600s "
                         "job-stale relogin)")
    ap.add_argument("--leg-secs", type=float, default=0,
                    help="auto-stop the leg after N seconds (0 = until "
                         "SIGINT/SIGTERM)")
    ap.add_argument("--events", help="append every event as JSONL here")
    ap.add_argument("--stats-file", help="write the leg summary JSON here")
    ap.add_argument("--verify", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "verify_oracle"),
        help="path to the clean-room verify CLI")
    args = ap.parse_args()

    if len(args.blob) != 64 or not all(c in "0123456789abcdefABCDEF"
                                        for c in args.blob):
        sys.exit("--blob must be 64 hex chars")
    if not os.path.exists(args.verify):
        sys.exit(f"verify CLI not found: {args.verify} "
                 f"(run tools/oracle_pool/build.sh)")

    srv = OraclePoolServer(args)
    try:
        asyncio.run(srv.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
