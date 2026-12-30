# edgecase

edgecase is a Cuckaroo29 GPU miner for Tari (NVIDIA/CUDA; provisional AMD/HIP
build). A Rust host handles pool or base-node communication and drives a
clean-room CUDA solver on NVIDIA RTX 30/40/50-series cards. The product is BSD-3-Clause. xtminer is the project's
RandomX CPU miner for the same network.

## Quick start

Requirements: Linux x86_64 (or Windows x64), glibc >= 2.28, and an NVIDIA RTX
30/40/50-series GPU with a working driver; AMD GPUs are covered by a
provisional HIP build (Linux only). There is no CPU mining. See
[Hardware](#hardware) for what to pick and why.

> **AMD (ROCm/HIP) users: build from source.** Release archives contain
> NVIDIA/CUDA binaries only. The one-line install below would give you a
> CUDA build that cannot run on an AMD card; follow
> [AMD (HIP, provisional)](#amd-hip-provisional) instead.

1. Install (downloads the latest release, verifies its checksum, installs to
   `~/edgecase`):

```bash
curl -fsSL https://raw.githubusercontent.com/PotR3288/edgecase/main/packaging/bootstrap.sh | bash
```

To stay on or drop back to a specific release, pin it. Re-running without a pin
always takes the latest:

```bash
EDGE_CASE_VERSION=vX.Y.Z bash -c "$(curl -fsSL https://raw.githubusercontent.com/PotR3288/edgecase/main/packaging/bootstrap.sh)"
```

2. Configure. The wizard asks only what it must (pool or solo base node, the
   payout wallet, and the rig name) and writes `./config.toml`:

```bash
~/edgecase/edgecase --wizard
```

The pool questions default to a live C29 pool (`ca.lproute.com:3111`), so
Enter through them and the wallet is the only answer required from the user.

3. Verify the machine is ready:

```bash
~/edgecase/edgecase --check
```

Every check mark is fine; fix any cross (the line below it says how). A ! is
a warning. Mining still starts; the pool or node decides
at login.

4. Mine:

```bash
cd ~/edgecase && ./edgecase
```

The first start offers an ntrims benchmark for the GPU. If it's accepted it pins the
fastest cycle-finder width for that hardware, and `--bench` re-runs it at any
time.

### Windows

Releases ship a zip with the same layout plus an installer. Download
`edgecase-vX.Y.Z-windows-x86_64.zip` from the releases page, expand it, and run
the installer:

```powershell
Expand-Archive .\edgecase-vX.Y.Z-windows-x86_64.zip
cd .\edgecase-vX.Y.Z-windows-x86_64
.\install.cmd
```

`install.cmd` runs `install.ps1` with the execution policy bypassed for that one
process, because a default Windows box blocks unsigned scripts. It copies
`edgecase.exe`, `bin\`, the sample and both licence files to
`%USERPROFILE%\edgecase`; set `EDGECASE_PREFIX` to install elsewhere. Then:

```powershell
%USERPROFILE%\edgecase\edgecase.exe --wizard
%USERPROFILE%\edgecase\edgecase.exe --check
```

Run elevated (Run as administrator) if you want large pages; without it mining
works at a lower rate.

How to tell it is working: three things in the output mean a healthy miner.

- A connection line naming the pool or node. The failover chain switches
  automatically if an endpoint dies, and takes about 30 s to notice.
- graphs/s window lines every 10 s.
- An accepted-share line. The first one can take 2–20 minutes depending on the
  pool's difficulty, so live graphs/s with no accepted shares for a few minutes
  is normal rather than a fault.

Pools pay out when your balance reaches their minimum, so a zero balance
during the first days on a single consumer card is also normal and not a
fault. Check the pool's minimum payout for details

The status API (default port 18090) serves machine-readable JSON events at
`GET /1/events`, so a dashboard or script can poll it; `logging.hashrate_only`
and the `h` key quiet the console without touching the API.

Common first-run problems:

| Symptom | Cause | Fix |
|---|---|---|
| `✗ NVIDIA driver; nvidia-smi not found` | driver not installed or module not loaded | install the driver, reboot, re-run `--check` |
| `✗ CUDA solver; solver binary not found` | tarball incomplete or custom solver path | re-install the release tarball, or build via `./build.sh` and set `solver.path` |
| `✗ stratum pool; ... did not accept a connection` | wrong endpoint, or it blocks you | re-check the host:port; solo mode needs the node's gRPC port (18142), not the HTTP one |
| `✗ wallet; mining.wallet_address is empty` | wizard skipped or config edited | set a base58 wallet in `config.toml` or re-run `--wizard` |
| `! wallet; the checksum does not match` | the address was mistyped or truncated | re-copy it from the wallet; one wrong character breaks it |
| `! wallet; a Tari address on esmeralda, and this rig is set to mainnet` | the address belongs to another Tari network | use the address your wallet shows for `[node].network`; the two networks do not pay each other |
| `glibc` error on install | distro too old | upgrade the distro, or build from source |

More detail is below, and [`llms.txt`](llms.txt) is a plain index of this
documentation written for AI assistants, so an assistant can read the repo
directly.

## Hardware

edgecase mines on one or more NVIDIA RTX 30/40/50-series cards. There is no CPU
mining, though a faster CPU host can help with the walk. Per-card detail, including the arch policy for older generations, is in
[`docs/supported-gpus.md`](docs/supported-gpus.md).

An AMD build is included for early testing only. It is a per-architecture HIP
binary (`bin/c29_solver_gfx1100`, `bin/c29_solver_gfx1101`) with no AMD-specific
optimization and no performance claim, and it needs more testing on real cards
before it can be called supported. The builds target RX 7900 XTX/XT/GRE
(`gfx1100`) and RX 7800 XT (`gfx1101`); RDNA2 `gfx1030` compiles but has not run
on hardware, and Intel GPUs are not supported. The binaries need a current AMD
GPU driver plus the ROCm user-space libraries at runtime (they link against
`libamdhip64.so.7` and `libomp`; the [AMD build section](#amd-hip-provisional)
pins ROCm 7.2 on Ubuntu 24.04). The fast seed pass also needs a driver that grants
more than 64 KB of opt-in dynamic shared memory; hosts that refuse it run
the shipped seed path instead, with a banner.

| | Minimum | Recommended |
|---|---|---|
| GPU | one RTX 30-series or newer card (`sm_86`/`sm_89`/`sm_120`) | a 12 GB-or-larger card: RTX 3060 12 GB, 4070 Ti Super 16 GB, 4080 16 GB, 4090 24 GB, 5090 32 GB |
| Free VRAM | 4.6 GB. The solver probes at startup and switches to a chunked 4-pass layout (`[chunkalloc]` banner, about a third of the full rate) | 5.7 GB for the full-rate layout; ~11.9 GB to also let the solver grant its second pipelined context, which overlaps the host walk with GPU work (worth the memory on a CPU-bound host, close to neutral on a fast one) |
| CPU | any x86_64 that keeps the card fed | 8 or more effective cores (cgroup quota, not just core count). The edge walk runs on the host, so a CPU-starved or heavily shared host is walk-bound: the solver detects it and raises trim depth automatically, and throughput follows the CPU rather than the GPU |
| Driver | a driver that supports the card and CUDA 12.8 | the current release branch (580-series or newer) |
| OS | Linux x86_64, glibc >= 2.28, or Windows x64 | a normal desktop or headless Linux install |
| Multi-GPU | none | `--device 0,1,…` runs one solver process per card on disjoint nonce shards, first cycle found wins; each card needs its own free-VRAM budget, so two cards on one 12 GB-class box are not interchangeable with one big card |

Notes on the VRAM figures:

- A contended card is not a failure. Below 5.7 GB free the solver picks the
  chunked 4-pass layout and says so; below 4.6 GB it prints the reason and exits
  cleanly instead of crashing. `[solver] memory-plan = K` overrides either way.
- The solver inits context A,
  reads the freed-VRAM delta, and only starts context B when another full
  footprint plus 512 MB of margin is left. A 12 GB card with a desktop on it
  usually gets one context; a 16 GB card or better gets two.
- "It doesn't fit" is almost always something else holding memory: a compositor,
  WDDM overhead, an AI model or a second miner, rather than a card that is too
  small.

## Running

### Configuration

Copy `config-sample.toml` to `./config.toml`, set `mining.wallet_address`, then:

```sh
./target/release/edgecase                 # reads ./config.toml
# or point at a specific file / override keys (CLI wins over the file):
./target/release/edgecase -c my.toml --device 1 --ntrims 50
```

Every key except the wallet has a built-in default, so a bare run loads the
defaults (with a warning) but stops at validation until
`mining.wallet_address` is set in config.toml or passed as `--wallet-address`:
`Error: mining.wallet_address is empty`. `--check` and `--bench` work without a
wallet. Precedence is defaults, then config.toml, then CLI flags, and an
explicit CLI flag keeps winning over the file for the whole process lifetime.

### Config hot-reload

With a `config.toml` present, the miner watches it (2 s mtime poll) and swaps in
reloaded values, the same design as xtminer:

- Live (applied on the next template or cycle): `solver.ntrims`,
  `mining.wallet_address`, `mining.coinbase_extra`,
  `mining.hashrate_report_secs`, `mining.hashrate_windows`,
  `mining.status_report_secs`, `logging.level`, `logging.hashrate_only`.
- Restart required: `node.base_node`, `node.network`, `solver.path`,
  `solver.device` / `solver.devices`, `[api]`. A reload that changes these logs
  a loud "restart required" line naming the keys.

### Hashrate-only stdout

The console carries only curated output: the periodic solution-rate window lines
(graphs/s plus cycles/s) and block submission, acceptance and rejection notices.
Verbose log lines go to `logs/miner.log`, tailed with `GET /log?lines=N`, never
to stdout, so a quiet screen is normal in every mode.

Hashrate-only mode is on by default: the full log goes to `logs/miner.log`. It additionally:

- forces the tracing filter to `warn`, thinning the file log to warnings and
  errors only (pool reconnects, node outages and rejected blocks stay visible);
- drops the cycles/s columns from the solution-rate line, which then carries
  only the graphs/s windows. That omission is what makes the mode visibly
  different on screen; toggling back restores them.

To turn it off:

- press `h` while running in a terminal, which toggles it at runtime (the toggle
  prints one confirmation line and does not touch config.toml). This is the
  intended quick escape hatch;
- `--no-hashrate-only` on the command line, which wins over the file for the
  whole run;
- `logging.hashrate_only = false` in config.toml, live-reloadable, no restart.
  (`--hashrate-only` still exists and forces the default back on over a file
  that disabled it.)

Block submission, acceptance and rejection notices are printed directly and stay
visible in every mode - a found block or an accepted share is never hidden by the quiet display. Pool share submit/accept lines print to the
console in every mode too, and solver VRAM degradation notices (`[chunkalloc]`,
the chunked layout that costs about a third of the rate) reach the console even
when solver stderr is otherwise silenced.
Set `mining.hashrate_report_secs = 0` to silence the rate line too.

### Work sources (`[[pool]]`): solo nodes and pools in one chain

Work sources are an ordered xmrig-style failover chain, with `[[pool]]` entries
of two kinds in one list. An absent or empty list is a bare solo run against
`[node].base_node`. At least one entry must be enabled or startup fails validation.

```toml
[[pool]]
work_source = "stratum"               # node (solo gRPC) | stratum (pool shares)
url = "ca.lproute.com:3111"          # node: base-node gRPC address; stratum: host:port (a stratum+tcp:// prefix is accepted and stripped); empty on a node entry = [node].base_node
wallet_address = ""                   # empty = [mining].wallet_address; set per pool to pay each pool a different address
enabled = true                        # false keeps the entry defined but never selected (standby)
worker_id = ""                        # stratum only: login is <mining.wallet_address>.<worker_id>; no dots allowed; empty = bare wallet
pass = ""                             # stratum only: pool password (empty works on LuckyPool C29; TARI.Miner defaults to "x")
```

- `wallet_address` on an entry overrides the global `mining.wallet_address` for that
  work source, both for the stratum login and for the coinbase of a node entry; empty
  falls back to the global one. The whole chain can therefore pay different pools.
- `work_source = "node"` is solo gRPC mining against that entry's base node.
- `work_source = "stratum"` is pool mode: the pool builds blocks server-side and
  pushes jobs over stratum, and edgecase never touches coinbase or GetNewBlock.
  Each job carries a difficulty target, so cycles below it are filtered locally
  and only cycles that clear it are submitted as shares. In stratum mode no base
  node is contacted.

Chain edits (add, remove, reorder, `enabled`, `url`) apply live through the
shared failover manager, the same machinery xtminer runs: failure thresholds,
cooldowns, verified revert, no restart required. The session lifecycle in stratum
mode is login (the reply carries the first job), mine each pushed job until a new
one arrives, reconnect with backoff on failure, and relogin if the pool goes
silent for more than 120 s. Share accounting is id-correlated: only replies
matching an outstanding submit id count as accepted or rejected shares, so
keepalive noise never touches the counters. The API reports `shares_found` and
`shares_rejected` in `/2/summary`. CLI: `--pool-url`, `--worker-id`,
`--pool-pass` (these win over the file for the run).

### Multi-GPU mining

Set `solver.devices = [0, 1, 2]` (or run with `--device 0,1,2`) and the miner
spawns one solver process per GPU, each mining a disjoint nonce shard: device k
solves nonces k, k+N, k+2N, … where N is the GPU count. No work is duplicated
across GPUs, the first cycle meeting the target wins, and the remaining solver
processes are killed before the block is submitted. Each device binds hardware
at spawn, so changing the list requires a restart; it is reported in the
"restart required" log line. The API (`/2/backend` → `cuda_devices`) shows
the active list.

### Device inventory (`--list-devices`)

`edgecase --list-devices` prints the GPU inventory as JSON and exits without
mining. It needs no config file, so a supervisor can ask a fresh box what it has
before writing one:

```json
{
  "schema": "edgecase.devices/1",
  "miner": "edgecase",
  "source": "nvidia-smi",
  "count": 1,
  "devices": [
    {
      "device_id": 0,
      "name": "NVIDIA GeForce RTX 3060",
      "vendor": "nvidia",
      "memory_mb": 12288,
      "compute_capability": "8.6",
      "pci_bus_id": "00000000:01:00.0",
      "uuid": "GPU-…",
      "c29_supported": true,
      "unsupported_reason": null
    }
  ]
}
```

`c29_supported` applies the hardware floor (Ampere `sm_86` and newer, at least 6
GiB VRAM) and `unsupported_reason` details why. Unknown
values never mark a card unsupported. Exit status is 0 whenever the probe
ran (an empty `devices` list means the driver sees no GPUs) and 1 only when the
probe itself failed, with the reason in `error`.

### C29 capability probe (`--probe-c29`)

`edgecase --probe-c29` runs the solver for one graph on each selected device,
prints the verdict as JSON, and exits. It answers what a VRAM number cannot:

```json
{ "schema": "edgecase.c29probe/1", "all_ok": true, "ntrims": -1,
  "devices": [{ "device_id": 0, "ok": true, "layout": "static",
                "alloc_bytes": 5704253440, "free_bytes": 947453952,
                "total_bytes": 12490440704, "graphs_per_sec": 2.976,
                "error": null, "elapsed_ms": 1026 }] }
```

`layout` is `static` for the full ~5.3 GiB layout, and `chunked` when free VRAM
was below that need and the solver degraded instead of refusing. Such a card
still mines, at a measured speed penalty. `ok: false` with `layout: unknown` means it refused, and
`error` carries the solver's own line, e.g. *free VRAM 3.00 GiB is below even
the chunked k=4 need (4.58 GiB), refusing cleanly*.

Exit status is 0 only when every probed device initialised and solved a graph.
Devices come from `--device` / `solver.devices`, and `C29_VRAM_LIMIT` is honoured,
so the refusal path can be exercised on a healthy card.

Callers should trust this over any VRAM constant they ship with. A flat "6 GiB
required" rule refuses cards that mine fine in the chunked layout, and a card
that reports plenty of memory can still fail to initialise.

### Block notifications

edgecase itself sends no email and has no mailer config. It emits unified events
(block found, accepted or rejected; base-node connection lost or restored per
outage episode; periodic status report; every rate an honest windowed estimate
with `Soon` while a window is still filling) to its status API and event feed.
Whatever consumes those events is up to the operator. The
`mining.status_report_secs` key sets the periodic report cadence (0 disables).
`[email]` blocks are rejected at load time.

### Status API (xmrig-compatible)

```toml
[api]
enabled = true
port = 18090          # loopback-only; token optional for remote access
token = ""
```

Or from the command line (wins over the file for the whole run): `--api` enables
it, and `--api-port PORT` and `--api-token TOKEN` configure without enabling.

- `GET /2/summary`: uptime, Cuckaroo rate in graphs/s over the configured
  `mining.hashrate_windows` (default 30 s / 5 m / 15 m / 1 h, null until a
  window has fully elapsed), blocks found and rejected, current template height
  and target difficulty, and the donation disclosure `"donation": {"percent":
  1.0, "enabled": true}` read live, so a supervisor's dial shows what the miner
  is actually donating after a hot reload. `0` means opted out.
- `POST /json_rpc`: `pause`, `resume`, `stop`.

Cuckaroo throughput is measured in graphs/s (cycles per second), not H/s.

## Public releases (no-build install for users)

Release tarballs ship `edgecase`, the multi-arch solver fatbin and a config
sample, so users never compile anything:

```sh
./packaging/package.sh     # -> dist/edgecase-v<ver>-linux-x86_64.tar.gz (+ SHA256SUMS)
```

Tarball layout (a relative `solver.path = "bin/c29_solver"` resolves against the
`edgecase` executable's own directory, so it works from any CWD):

```
edgecase-vX.Y.Z-linux-x86_64/
├── edgecase            # host binary (cargo build --release)
├── bin/c29_solver      # multi-arch fatbin, sm_86 + sm_89 + sm_120 (+PTX@sm_120)
├── config-sample.toml  # reference copy; the wizard writes config.toml
├── install.sh          # dep checks; installs the binary, solver, sample and both licence files
└── LICENSE / THIRD_PARTY_NOTICES.md / README.md / VERSION
```

Users run `./install.sh` from the extracted directory, or just untar and run.
Upgrades never overwrite an existing `config.toml`.

Runtime floor: glibc >= 2.28, libstdc++6, and a current NVIDIA driver. Both
binaries are built with the glibc floor pinned at link time, so one tarball runs
on any distro from Ubuntu 18.04, Debian 10 or RHEL 8 onward:

- Host (Rust): `cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28`
- Solver (CUDA): nvcc runs in `nvidia/cuda:12.8.2-devel-ubi8` (glibc 2.28 base
  image); CUDA 12.8 is the minimum toolkit that can target sm_120 (Blackwell).

Verify with `objdump -T <binary> | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1`.

CI: `.github/workflows/release.yml` builds host (zigbuild) and fatbin (CUDA 12.8
container) and uploads the tarball to GitHub Releases on `v*` tags.

## Build from source

edgecase has two components built with different toolchains:

- Host (Rust): pulls work over gRPC or stratum, spawns the solver, handles
  config, CLI and hot-reload.
- Solver (CUDA C++): the clean-room C29 kernel set (`solver/p81/`), run as a
  child process.

The default solver build is the multi-arch fatbin (`sm_86 + sm_89 + sm_120` plus
PTX at the highest arch), so one binary runs on any Ampere, Ada or Blackwell GPU,
and on future ones via driver JIT of the embedded PTX. Override the arch set with
`C29_FATBIN_ARCHS="sm_86 sm_89"`.

Prerequisites: Rust (stable), a CUDA toolkit >= 12.8 (the minimum that can target sm_120/Blackwell), and `protoc`, used by `build.rs` for the host's gRPC codegen.

```sh
# Linux: Debian/Ubuntu/Pop!_OS:
sudo apt install protobuf-compiler
# Fedora/RHEL:
sudo dnf install protobuf-compiler
```

```bat
:: Windows: winget, or grab the win64 zip from
:: https://github.com/protocolbuffers/protobuf/releases and add bin\ to PATH:
winget install Google.Protobuf
```

If protoc lives outside PATH, point the build at it with `PROTOC` (Linux:
`export PROTOC=/path/to/protoc`; Windows: `$env:PROTOC = "C:\...\bin\protoc.exe"`).

### Linux

```sh
# solver: full ship set by default (same artifacts as release tarballs):
export PATH=/usr/local/cuda-13.0/bin:$PATH
./build.sh                 # -> bin/c29_solver (fatbin) + bin/c29_solver_sm_{86,89,120}
# ./build.sh fatbin        # multi-arch fatbin only (fast iteration)
# ./build.sh sm_86         # single arch -> bin/c29_solver_sm_86
# ./build.sh tools         # host-only: solver/cleanroom dev tools + golden KAT

# host:
cargo build --release      # -> target/release/edgecase
```

The per-arch binaries carry tuning flags a multi-gencode fatbin cannot express.
When every active GPU shares one architecture, edgecase auto-selects the matching
binary at startup, the same behaviour as release tarballs. Set `solver.path` to
override; if you built fatbin-only and are missing a tuned build, the startup
banner says what is given up and which command fixes it.

### AMD (HIP, provisional)

No release archive ships an AMD binary, and the one-line installer does not
apply: these are source builds, one per gfx target.

The AMD build uses `hipcc` from ROCm through the compatibility shim in
`solver/hip_compat/`, so the same sources build with no edits. Build one binary
per gfx target:

```sh
sudo apt install hipcc librocthrust-dev libomp-17-dev    # ROCm 7.2 on Ubuntu 24.04
./build.sh hip gfx1100     # -> bin/c29_solver_gfx1100  (RX 7900 XTX/XT/GRE)
./build.sh hip gfx1101     # -> bin/c29_solver_gfx1101  (RX 7800 XT)
./build.sh hip gfx1030     # -> bin/c29_solver_gfx1030  (RX 6800/6900/6700; compiles, untested)
```

`/opt/rocm`'s bundled Thrust can be missing from the dev image; if the build stops
on `thrust/system/hip`, install the matching `librocthrust-dev` (or point
`CPLUS_INCLUDE_PATH` at a ROCm 7.2 include tree). Then `cargo build --release` as
above, and `./packaging/package.sh` carries every `bin/c29_solver_gfx*` it finds
(`EDGE_CASE_REQUIRE_AMD=1` turns a missing one into an error).

These binaries are provisional: there is no AMD-specific tuning and no performance
claim, and more testing on real cards is needed. On hosts that refuse the fast seed pass's opt-in shared-memory request (over
64 KB; WSL2 commonly does), the solver says so and runs the shipped seed path
instead. Per-arch behaviour defaults
live in `solver/build_flags/gfx*.flags`.

All Tari crates are fetched anonymously from public upstream
(`tari-project/tari @ v6.3.0`), so no SSH keys or deploy keys are needed. If
the environment needs the git CLI for large fetches, prefix with
`CARGO_NET_GIT_FETCH_WITH_CLI=true`.

Tests: `cargo test` (host unit tests).
Solver verification happens on real hardware: `./bin/c29_solver --benchmark`
against a supported GPU.

### Windows

Requires the MSVC toolchain (Rust `x86_64-pc-windows-msvc` target, Visual Studio
2022 Build Tools with the C++ workload) and the CUDA toolkit with its Visual
Studio integration. All commands run from an x64 Native Tools Command Prompt, or
from PowerShell with `nvcc` and `cl.exe` on PATH:

```bat
rem solver: ship set by default, same artifacts as Linux:
build.bat                          rem -> bin\c29_solver.exe + bin\c29_solver_sm_{86,89,120}.exe
rem build.bat fatbin               rem fatbin only (fast iteration)
rem build.bat sm_86                rem single arch -> bin\c29_solver_sm_86.exe

rem host:
cargo build --release --target x86_64-pc-windows-msvc
rem -> target\x86_64-pc-windows-msvc\release\edgecase.exe
```

Other notes:

- The host is cross-platform, and `src/platform.rs` isolates the Windows-specific
  parts (stdin tty handling, `%USERPROFILE%` expansion, `.exe` solver suffix).
- The default config expects the solver at `bin/c29_solver.exe` next to
  `edgecase.exe` where `build.bat` writes it.
- `build.bat` has no `tools` mode: the clean-room dev tools in
  `solver/cleanroom/` and their golden KAT are g++-built host programs, so
  `./build.sh tools` is a Linux step.
- Packaging for distribution: `.\packaging\package.ps1` →
  `dist\edgecase-v<ver>-windows-x86_64.zip` (mirrors the Linux `package.sh`).

macOS is not supported: NVIDIA dropped CUDA for macOS after 10.2, so there is no
Ampere-or-newer driver or nvcc. The Rust host would build, but there is no solver
to mine with.

## License

edgecase is licensed under BSD-3-Clause, see [`LICENSE`](LICENSE). The CUDA
solver and the C29 oracle layer are clean-room implementations written for this
project; the third-party components are the Tari consensus crates, the vendored
protocol definitions and a small shared support crate, all BSD-3-Clause. Details are
in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Donations

edgecase donates a configurable portion of mining time (a fraction of solo
templates or of pool sessions) to two hard-coded addresses, split evenly:

- half to the xtminer/edgecase developers,
- half to the Tari development community.

Donations are enabled by default at 1%. The share is the only knob:
`[donations] percent = 1` donates 1% of mining units, and `0` opts out entirely.
Editing `donations.percent` in `config.toml` hot-reloads into the running miner,
since solo templates and pool logins resolve the share per unit of work from the
live config. `--donation-percent PERCENT` overrides the file (and later file
edits) for the whole run. The recipients are compile-time
constants in the binary, so config decides the amount and never the destination;
a build that alters them is visible by comparing the embedded strings
(`strings edgecase | grep -A1 donation`) or by reading the source.
