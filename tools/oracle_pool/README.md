# oracle_pool: a neutral referee harness

A host-side stratum pool that measures C29 hashrate independently of anything a
miner reports. Every banked competitive number is otherwise miner-self-reported
hashrate; this harness is the neutral referee.

The server is the only source of truth:

1. Controlled work: one fixed job template (fixed blob and pre-PoW mining hash,
   fixed height, fixed job id), target at difficulty 1 so every valid 42-cycle
   is a share, no `xn` field so the nonce space is the full range and identical
   for every miner, and a fixed push cadence.
2. Neutral clock: the server wall-clock-timestamps every login, push, job apply
   and submit. Client-reported hashrate and counts are never read.
3. Neutral verifier: every submit is verified server-side by the clean-room
   oracle (`verify_oracle` calls `tari_c29_verify` and the difficulty check from
   `solver/cleanroom`). Clean-room mandate: no vendored or miner code is
   imported or read.
4. Inference: accepted shares per second become implied graphs per second as
   42 × shares/s (expected 42-cycles per C29 graph is 1/42), with a Poisson
   confidence interval from the event count (exact chi-square method, stdlib
   implementation).

## Wire dialect

The dialect as reverse-engineered against a live pool: JSON-RPC 2.0 over TCP,
one object per line.

- login (object-form params, since the array form is rejected with "Wallet is
  missing") and the reply carries the session id and the first job:
  `{"result":{"id":...,"job":{...},"status":"OK"}}`.
- job pushes every `--push-secs` (default 590) as
  `{"jsonrpc":"2.0","method":"job","params":{...}}`.
- submit, with an id-correlated reply. Accepts are Kryptex-style:
  `{"id":N,"jsonrpc":"2.0","result":true,"error":null}`. Rejects:
  `{"error":{"code":-1,"message":"<class> ..."},"result":null}`.

## Rejection classes (all counted)

| class | trigger |
|---|---|
| `bad_session` | submit `id` does not match the session id |
| `bad_job_id` | submit `job_id` is not the fixed job id |
| `malformed` | nonce, pow or result shape wrong (42 u32s < 2^29, 16/64 hex, …) |
| `replayed` | (nonce, cycle) pair already accepted, global across sessions |
| `invalid_cycle` | clean-room oracle rejects it (not a 42-cycle) |
| `low_diff` | achieved difficulty below the job difficulty (unreachable at diff 1) |
| `bad_result_hash` | `result` is not BLAKE2b-256 of the canonical 153-byte packing |

## Leg windows (read before comparing rates)

edgecase's `--job-stream` re-key restarts the solver's nonce counter on every
job application, whether a push or a relogin. With a fixed template the miner
therefore re-mines nonce 0.. after each re-apply, and every share in that tail is
a replay: honest data, but not fresh work. The server records every job
application on its own clock and reports three windows:

- `full_leg`: rate over the whole leg, with tail replays counted as rejects;
- `w1_fresh_work`: the window [login, first re-apply), the only window where no
  replay is possible. This is the headline number for the ±5% validation bar
  against count mode;
- `wN_rekeyed_replay_tail`: each post-re-key window, which expects ~100% replays
  under a fixed template.

The default 590 s push cadence places exactly one re-apply inside a 900 s leg,
just before edgecase's 600 s job-stale relogin would tear the session down (a
push re-keys without respawning the solvers).

## Usage

```sh
# 1. build the clean-room verify CLI (g++ -O3 -fopenmp, no CUDA needed)
./tools/oracle_pool/build.sh

# 2. run the fake-miner unit tests (R1): 33 checks, ~10 s
python3 tools/oracle_pool/fake_miner_test.py

# 3. run the pool (server clock, fixed template, diff 1)
./tools/oracle_pool/oracle_pool.py --port 18333 \
  --events results/leg1_events.jsonl \
  --stats-file results/leg1_stats.json \
  --leg-secs 900          # 0 = run until SIGTERM
```

Point a miner at it, for example edgecase:

```sh
./edgecase --wallet-address oracle --worker-id gpu0 \
  --pool-url 127.0.0.1:18333 --device 0 --donation-percent 0
```

On SIGTERM or `--leg-secs` expiry the server prints and writes the leg summary
JSON: acceptance and rejection counts, per-window rates with exact Poisson 95%
confidence intervals, implied graphs per second (42 × shares/s), inter-arrival
CV (a Poisson process gives ≈1), verify-call accounting and the template
configuration.

## Known-good share for tests

The default template blob is the p74 oracle anchor (`15daf9f8…a6d99`): nonce 147
carries a clean-room-verified 42-cycle (difficulty 10), harvested from a live
capture and embedded in `fake_miner_test.py`. The test suite replays it as a
known-good share, mutates it for every rejection class, and checks the stats
file.

## Files

- `oracle_pool.py`: the stratum server (Python stdlib, asyncio).
- `verify_oracle.cpp`: CLI wrapper around the clean-room C29 oracle.
- `build.sh`: builds `verify_oracle` from the repo root.
- `fake_miner_test.py`: R1 scripted fake miner (login, job, good, bad and
  replayed submits, across three server instances including a diff-20 one for
  the `low_diff` path).
