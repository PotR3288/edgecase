#!/usr/bin/env python3
"""fake_miner_test.py; R1 unit tests for the oracle-pool referee.

A scripted fake miner exercises the full stratum dialect against a real
oracle_pool.py server process (subprocess) with the real clean-room verify
CLI (tools/oracle_pool/verify_oracle):

  login (object form)  -> session id + first job (fixed template, NO xn,
                          diff-1 target)
  array-form login     -> rejected ("Wallet is missing"), as live pools do
  submit good          -> accepted (result true, Kryptex-style error:null)
  submit replay        -> rejected "replayed"
  submit invalid cycle -> rejected "invalid_cycle" (oracle ERR)
  submit bad job_id    -> rejected "bad_job_id"
  submit bad session   -> rejected "bad_session"
  submit malformed     -> rejected "malformed"
  submit bad result    -> rejected "bad_result_hash" (second server
                          instance; fresh replay set)
  low_diff             -> rejected on a diff-20 instance (share difficulty
                          10 < 20; third server instance)
  job push             -> params-form push on the fixed cadence, no xn
  shutdown             -> stats file with counts + Poisson CI windows

The known-good share is the anchor job: blob 15daf9f8…a6d99, nonce 147,
the 42-cycle packed proof from a captured job (clean-room verified,
difficulty 10).

Exit code 0 = all checks passed. Stdlib only.
"""
# Copyright (c) 2026 PotR3288
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "oracle_pool.py")
VERIFY = os.path.join(HERE, "verify_oracle")

BLOB = ("15daf9f8d67648872d2775a6a0c1957bc8418c1f"
        "ae39d19078b1e46a84ea6d99")
GOOD_NONCE = 147
# 153-byte packed 42-cycle proof at nonce 147 for BLOB (difficulty 10),
# from a captured job (clean-room verified there).
GOOD_PACKED_HEX = (
    "b2c4590006fa407c5be688840e72d188c331589c5289bd702f51d0d22763c026"
    "252bd7a7c41b54155408f9126cbe706c42a74f692c3b129e5b4b131c4a2b617a"
    "82e9c7b2310dfac03617bcd912c6815b4cbedb5ba7d47d643c10b0781209921d"
    "054b32c3dee98681427d2c71e8e2077b1d7774b7a117ed374d6a2bdfd1ace570"
    "03e77c0c4bac9b5761396a7c4c076942ee35e0115f3325e803")


def unpack_packed(packed_hex):
    """42 edge nonces from the packed proof (42 x 29 bits, LSB-first)."""
    packed = bytes.fromhex(packed_hex)
    assert len(packed) == 153
    edges, bit = [], 0
    for _ in range(42):
        val = 0
        for b in range(29):
            if (packed[bit >> 3] >> (bit & 7)) & 1:
                val |= 1 << b
            bit += 1
        edges.append(val)
    return edges


GOOD_POW = unpack_packed(GOOD_PACKED_HEX)
GOOD_RESULT = hashlib.blake2b(bytes.fromhex(GOOD_PACKED_HEX),
                              digest_size=32).hexdigest()


class Miner:
    """Tiny scripted stratum client: one JSON object per line."""

    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        self.buf = b""
        self.next_id = 1

    def send(self, obj):
        self.sock.sendall((json.dumps(obj) + "\n").encode())

    def recv(self, timeout=10):
        self.sock.settimeout(timeout)
        while b"\n" not in self.buf:
            data = self.sock.recv(4096)
            if not data:
                raise EOFError("server closed")
            self.buf += data
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def rpc(self, method, params):
        rid = self.next_id
        self.next_id += 1
        self.send({"id": rid, "jsonrpc": "2.0",
                   "method": method, "params": params})
        return self.recv()

    def submit(self, nonce, pow_list, job_id="oracle00000001",
               session="PLACEHOLDER", result=GOOD_RESULT):
        return self.rpc("submit", {
            "id": session, "job_id": job_id,
            "nonce": format(nonce, "016x"), "pow": pow_list,
            "result": result})

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(extra_args):
    """Spawn oracle_pool.py; return (proc, port, events, stats)."""
    port = free_port()
    tmp = tempfile.mkdtemp(prefix="oracle_pool_test_")
    events = os.path.join(tmp, "events.jsonl")
    stats = os.path.join(tmp, "stats.json")
    proc = subprocess.Popen(
        [sys.executable, SERVER, "--port", str(port), "--push-secs", "2",
         "--events", events, "--stats-file", stats] + extra_args,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    # wait for the listen banner
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=1)
            s.close()
            return proc, port, events, stats
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(
                    "server died: " + proc.stdout.read().decode())
            time.sleep(0.1)
    raise RuntimeError("server did not come up")


def stop_server(proc):
    proc.send_signal(signal.SIGTERM)
    try:
        out = proc.communicate(timeout=15)[0].decode()
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError("server ignored SIGTERM")
    return out


PASS = 0


def check(name, cond, detail=""):
    global PASS
    if not cond:
        print(f"FAIL  {name}  {detail}")
        sys.exit(1)
    PASS += 1
    print(f"ok    {name}")


def is_accept(reply):
    """Pool accept rule (mirrors edgecase): error absent or null."""
    return (reply.get("result") in (True, {"status": "OK"})
            and (reply.get("error") is None))


def reject_class(reply):
    err = reply.get("error")
    if isinstance(err, dict):
        return str(err.get("message", "")).split()[0]
    return str(err)


def main():
    if not os.path.exists(VERIFY):
        sys.exit("verify_oracle missing; run tools/oracle_pool/build.sh")

    # ---------- instance 1: diff-1 default template, 2s pushes ----------
    proc, port, events, stats = start_server([])
    try:
        m = Miner(port)

        # 1. object-form login: reply carries session id + first job
        m.send({"id": 1, "jsonrpc": "2.0", "method": "login",
                "params": {"agent": "fakeminer/1", "login": "WALLET.w1",
                           "pass": ""}})
        reply = m.recv()
        check("login reply has session id",
              isinstance(reply.get("result"), dict)
              and isinstance(reply["result"].get("id"), str))
        check("login reply error-free (LuckyPool omits the key)",
              reply.get("error") is None)
        job = reply["result"]["job"]
        check("login job: fixed blob", job.get("blob") == BLOB)
        check("login job: diff-1 LE target",
              job.get("target") == "ffffffffffffffff")
        check("login job: NO xn field (full nonce space)", "xn" not in job)
        check("login job: fixed job_id",
              job.get("job_id") == "oracle00000001")
        check("login status OK", reply["result"].get("status") == "OK")
        sess = reply["result"]["id"]

        # 2. good submit -> accept (result true, Kryptex-style error:null)
        r = m.submit(GOOD_NONCE, GOOD_POW, session=sess)
        check("good share accepted", is_accept(r), json.dumps(r))
        check("accept carries error:null (Kryptex shape)",
              "error" in r and r["error"] is None)

        # 3. replayed (nonce, cycle)
        r = m.submit(GOOD_NONCE, GOOD_POW, session=sess)
        check("replayed share rejected", reject_class(r) == "replayed",
              json.dumps(r))

        # 4. invalid cycle: bump the last edge by 1 (stays ascending, <2^29)
        bad_pow = list(GOOD_POW)
        bad_pow[-1] += 1
        if bad_pow[-1] >= 2**29:
            bad_pow[-1] -= 2
        r = m.submit(GOOD_NONCE + 1, bad_pow, session=sess)
        cls = reject_class(r)
        check("invalid cycle rejected by the clean-room oracle",
              cls == "invalid_cycle", json.dumps(r))

        # 5. bad job_id (checked before replay/verify)
        r = m.submit(GOOD_NONCE, GOOD_POW, job_id="deadbeefdeadbe10",
                     session=sess)
        check("bad job_id rejected", reject_class(r) == "bad_job_id",
              json.dumps(r))

        # 6. bad session id
        r = m.submit(GOOD_NONCE, GOOD_POW, session="not-my-session")
        check("bad session rejected", reject_class(r) == "bad_session",
              json.dumps(r))

        # 7. malformed: 41 edges
        r = m.submit(GOOD_NONCE, GOOD_POW[:41], session=sess)
        check("41-edge pow rejected as malformed",
              reject_class(r) == "malformed", json.dumps(r))

        # 8. params-form job push on the fixed cadence, no xn
        push = m.recv(timeout=6)
        check("job push is method:job",
              push.get("method") == "job" and "params" in push)
        pj = push["params"]
        check("pushed job under params (not top-level)",
              pj.get("blob") == BLOB and pj.get("job_id"))
        check("pushed job has no xn", "xn" not in pj)

        # 9. array-form login on a fresh connection -> rejected
        m2 = Miner(port)
        m2.send({"id": 1, "jsonrpc": "2.0", "method": "login",
                 "params": ["WALLET.w1", "", ""]})
        r2 = m2.recv()
        check("array-form login rejected (Wallet is missing)",
              r2.get("error") == "Wallet is missing", json.dumps(r2))
        m2.close()
        m.close()

        # 10. replay detection is GLOBAL across sessions (fresh connection,
        #     same server): the anchor share is still a replay.
        m3 = Miner(port)
        m3.send({"id": 1, "jsonrpc": "2.0", "method": "login",
                 "params": {"agent": "fakeminer/1", "login": "WALLET.w2",
                            "pass": ""}})
        rep = m3.recv()
        check("relogin on the same server gets a fresh session id",
              isinstance(rep["result"]["id"], str)
              and rep["result"]["id"] != sess)
        sess3 = rep["result"]["id"]
        r = m3.submit(GOOD_NONCE, GOOD_POW, session=sess3)
        check("replay is GLOBAL across sessions", reject_class(r) == "replayed",
              json.dumps(r))
        m3.close()
    finally:
        out = stop_server(proc)

    # 11. shutdown stats: counts, windows, Poisson CI
    with open(stats) as f:
        st = json.load(f)
    check("stats: accepted == 1", st["accepted"] == 1, json.dumps(st))
    check("stats: replayed == 2", st["rejects"]["replayed"] == 2,
          json.dumps(st["rejects"]))
    check("stats: invalid_cycle == 1", st["rejects"]["invalid_cycle"] == 1)
    check("stats: bad_job_id == 1", st["rejects"]["bad_job_id"] == 1)
    check("stats: bad_session == 1", st["rejects"]["bad_session"] == 1)
    check("stats: malformed == 1", st["rejects"]["malformed"] == 1)
    check("stats: verify ran once per non-replay candidate share",
          st["verify_calls"] == 2, f"verify_calls={st['verify_calls']}")
    check("stats: headline is a fresh_work window with CI",
          st["headline"]["window"].endswith("fresh_work")
          and st["headline"]["shares_per_s_ci95"][0] > 0)
    check("stats: full-leg window present",
          any(b["window"] == "full_leg" for b in st["rates"]))

    # ---------- instance 2: fresh replay set, wrong result hash ----------
    proc, port, events, stats = start_server([])
    try:
        m = Miner(port)
        m.send({"id": 1, "jsonrpc": "2.0", "method": "login",
                "params": {"agent": "fakeminer/1", "login": "W", "pass": ""}})
        sess = m.recv()["result"]["id"]
        r = m.submit(GOOD_NONCE, GOOD_POW, session=sess, result="00" * 32)
        check("wrong result hash rejected", reject_class(r) == "bad_result_hash",
              json.dumps(r))
        # and the same share with the RIGHT hash still accepts
        r = m.submit(GOOD_NONCE, GOOD_POW, session=sess)
        check("same share with correct hash accepted", is_accept(r),
              json.dumps(r))
        m.close()
    finally:
        stop_server(proc)

    # ---------- instance 3: diff-20 target (low_diff path) ----------
    proc, port, events, stats = start_server(["--target", "cccccccccccccc0c"])
    try:
        m = Miner(port)
        m.send({"id": 1, "jsonrpc": "2.0", "method": "login",
                "params": {"agent": "fakeminer/1", "login": "W", "pass": ""}})
        rep = m.recv()
        check("diff-20 job target propagated",
              rep["result"]["job"]["target"] == "cccccccccccccc0c")
        sess = rep["result"]["id"]
        # anchor share difficulty is 10 < 20 -> low_diff
        r = m.submit(GOOD_NONCE, GOOD_POW, session=sess)
        check("diff-10 share rejected at job diff 20",
              reject_class(r) == "low_diff", json.dumps(r))
        m.close()
    finally:
        stop_server(proc)

    print(f"\nR1: all {PASS} checks passed")


if __name__ == "__main__":
    main()
